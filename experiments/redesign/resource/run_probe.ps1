# Windows PowerShell 7. Record the whole disk, including unrelated host traffic.
param(
    [string]$Distro = 'sglang-dev',
    [string]$Python = '/root/sglang-venv/bin/python',
    [string]$Scratch = '/mnt/e/brief2great/.cache/kv-resource-redesign'
)
$ErrorActionPreference = 'Stop'
$category = [System.Diagnostics.PerformanceCounterCategory]::new('PhysicalDisk')
$devices = @($category.GetInstanceNames() | Where-Object { $_ -match ' E:' })
if ($devices.Count -ne 1) { throw 'Cannot identify the physical disk for the E volume.' }
$folder = Join-Path $PSScriptRoot 'results/diagnostic'
[void][System.IO.Directory]::CreateDirectory($folder)
$csv = Join-Path $folder ('host_disk_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.csv')
$resource = (wsl.exe -d $Distro -u root --exec wslpath -a -u $PSScriptRoot.Replace('\', '/')).Trim()
$archive = "$resource/../../kv-replay/upstream/sglang/python"
$stop = [System.Threading.CancellationTokenSource]::new()
$sampler = Start-ThreadJob -ArgumentList $devices[0], $csv, $stop -ScriptBlock {
    param($device, $csv, $stop)
    $ErrorActionPreference = 'Stop'
    $read = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk', 'Disk Read Bytes/sec', $device, $true)
    $write = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk', 'Disk Write Bytes/sec', $device, $true)
    $file = [System.IO.StreamWriter]::new($csv, $false)
    try {
        $file.WriteLine('unix_ms,device,read_bytes,write_bytes')
        do {
            $before = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
            $file.WriteLine("$before,$device,$($read.RawValue),$($write.RawValue)")
            $file.Flush()
        } while (-not $stop.Token.WaitHandle.WaitOne(500))
    } finally {
        $file.Dispose()
        $read.Dispose()
        $write.Dispose()
    }
}
try {
    wsl.exe -d $Distro -u root --cd $resource -- env "PYTHONPATH=${archive}:/root/sglang_py" $Python -u -B paired_probe.py --scratch $Scratch
    if ($LASTEXITCODE -ne 0) { throw "P3a run failed with exit code $LASTEXITCODE" }
} finally {
    Start-Sleep -Seconds 2
    $stop.Cancel()
    Receive-Job -Job $sampler -Wait -AutoRemoveJob
    $stop.Dispose()
}
