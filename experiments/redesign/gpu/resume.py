"""Resume the local P3b workflow in WSL once its CUDA device is operational."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def check_device():
    # Exit the probe process before the engine sizes its host cache. A resident
    # PyTorch/CUDA context in the launcher can consume the remaining WSL margin.
    result = subprocess.run([sys.executable, "-B", "-c",
        "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"],
        text=True, capture_output=True, check=True)
    name = result.stdout.strip()
    if not name:
        raise SystemExit("A usable CUDA GPU is required to resume P3b.")
    if "4070 Ti SUPER" not in name:
        raise SystemExit(f"Unexpected GPU for the local P3b protocol: {name}")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkout',type=Path,required=True)
    cli.add_argument('--model',type=Path,required=True)
    cli.add_argument('--smoke-model',type=Path,default=Path('/root/models/qwen05b'))
    cli.add_argument('--engine-source',type=Path,default=Path('/var/tmp/agentic-kv-p3b-runtime-762106e-rows-v2'))
    cli.add_argument('--wsl-reserve', action='store_true',
                     help='Use a separate 8 GiB host-reserve runtime for placement and all formal runs')
    cli.add_argument('--port',type=int,default=31479)
    cli.add_argument('--storage-root',type=Path,default=Path('/mnt/e/tmp/agentic-kv-p3b-storage'))
    args=cli.parse_args()
    check_device()
    subprocess.run([sys.executable,'-B',str(HERE/'prepare_runtime.py'),str(args.checkout),
                    str(args.engine_source),'--observe-host'],check=True)
    def run(phase,model,*extra,source=args.engine_source):
        subprocess.run([sys.executable,'-u','-B',str(HERE/'run.py'),phase,'--model',str(model),
                        '--engine-source',str(source),'--port',str(args.port),
                        '--storage-root',str(args.storage_root),*extra],check=True)
    smoke=HERE/'runs/debug_debug_debug_Ours'
    if not any(json.loads(p.read_text())['status']=='finished' for p in smoke.glob('attempt-*/status.json')):
        run('probe',args.smoke_model)
    try:
        run('pair',args.model)
        run('pilot',args.model,'--only-policy','A')
        subprocess.run([sys.executable,'-B',str(HERE/'calibrate.py')],check=True)
        source = args.engine_source
        if args.wsl_reserve:
            source = source.with_name(source.name + '-reserve8')
            subprocess.run([sys.executable, '-B', str(HERE/'prepare_runtime.py'), str(args.checkout),
                            str(source), '--observe-host', '--wsl-reserve'], check=True)
        run('formal',args.model,'--config',str(HERE/'target_gpu.json'),source=source)
    finally:
        subprocess.run([sys.executable,'-B',str(HERE/'summarize.py')],check=True)


if __name__=='__main__':
    main()
