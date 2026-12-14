//! Equal-service prefix ordering and MDD. Exact fixed-order retention and
//! return-order guard are always evaluated by the original Python code.
//! For equal use times the earliest-ready and earliest-release nominees
//! coincide under the frozen tie rule. The suffix comparison is unreachable.
type Job = [i64; 4];
const INF: i64 = i64::MAX / 4;

#[derive(Default, Clone)]
struct Track {
    last: i64,
    events: Vec<(i64, i64)>,
}

struct Scan {
    rank: i64,
    at: i64,
    pos: usize,
}

impl Scan {
    fn new(cap: i64) -> Self {
        Self { rank: cap, at: 0, pos: 0 }
    }

    // Monotone targets. Do not consume a partially used release group.
    fn time(&mut self, t: &Track, target: i64, d: i64) -> i64 {
        while self.rank < target {
            let Some(&(end, count)) = t.events.get(self.pos) else { return INF };
            let start = self.at.max(end);
            if self.rank + count > target {
                return start + (target - self.rank) * d;
            }
            self.at = start + count * d;
            self.rank += count;
            self.pos += 1;
        }
        self.at
    }
}

impl Track {
    fn push(&mut self, at: i64, job: Job) {
        self.last = at;
        // Ordered starts and equal service imply nondecreasing releases.
        self.events.push((at + job[3], job[0]));
    }

    fn rank(&self, mut cap: i64, d: i64, deadline: i64) -> i64 {
        let mut time = 0;
        for &(end, count) in &self.events {
            time = time.max(end);
            let used = ((deadline - time).max(0) / d).min(count);
            cap += used;
            if used < count { break }
            time += count * d;
        }
        cap
    }
}

fn prefix(jobs: &[Job], cap: i64, d: i64, out: &mut [u32]) {
    let mut pending: Vec<_> = (0..jobs.len()).collect();
    pending.sort_by_key(|&i| jobs[i][0]);
    let (mut pages, mut hot, mut lower, mut ceiling) = (0, 0, 0, cap);
    let mut relaxed = Track::default();
    let mut tracks = [Some(Track::default()), None];
    for answer in out {
        let mut best = (INF, INF, INF, INF, usize::MAX);
        let mut scan = Scan::new(cap);
        let mut scans = [Scan::new(cap), Scan::new(cap)];
        for &i in &pending {
            let [n, r, due, _] = jobs[i];
            let total = pages + n;
            let ready = ((total - hot - r) * d).max(scan.time(&relaxed, total, d));
            let mut first = ready.max(relaxed.last).max(due);
            if lower.max(total - first / d) > ceiling {
                first = INF;
                for (j, item) in tracks.iter().enumerate() {
                    if let Some(t) = item {
                        let time = scans[j].time(t, total, d);
                        let lane = (total - ceiling - j as i64) * d;
                        first = first.min(t.last.max(due).max(lane).max(time));
                    }
                }
            }
            best = best.min((first, ready, due, n, i));
        }
        let i = best.4;
        *answer = i as u32;
        pending.retain(|&j| j != i);
        let [n, r, due, _] = jobs[i];
        pages += n;
        hot += r;
        let slots = Scan::new(cap).time(&relaxed, pages, d);
        let start = relaxed.last.max(due).max((pages - hot) * d).max(slots);
        let next = ceiling.min(hot + relaxed.rank(cap, d, start) - pages);
        lower = lower.max(pages - start / d);
        if next < ceiling {
            tracks = [Some(relaxed.clone()), Some(relaxed.clone())];
        }
        ceiling = next;
        for (j, base) in tracks.iter_mut().enumerate() {
            let kept = ceiling + j as i64;
            if let Some(t) = base {
                let target = pages + (kept - hot).max(0);
                let time = Scan::new(cap).time(t, target, d);
                if kept > cap || time == INF {
                    *base = None;
                } else {
                    t.push(t.last.max(due).max((target - kept) * d).max(time), jobs[i]);
                }
            }
        }
        relaxed.push(start, jobs[i]);
    }
}

fn mdd(jobs: &[Job], d: i64, out: &mut [u32]) {
    let mut pending: Vec<_> = (0..jobs.len()).collect();
    let mut clock = 0;
    for answer in out {
        let &i = pending.iter().min_by_key(|&&i| {
            let [n, r, due, _] = jobs[i];
            (due.max(clock + (n - r) * d), n - r, i)
        }).unwrap();
        clock += (jobs[i][0] - jobs[i][1]) * d;
        pending.retain(|&j| j != i);
        *answer = i as u32;
    }
}

/// # Safety
/// Caller supplies len bounded Job records and a disjoint writable output
/// of len u32 elements. The Python binding checks shape and numeric bounds.
#[no_mangle]
pub unsafe extern "C" fn kv_order(
    data: *const Job, len: usize, cap: i64, d: i64, kind: u32, output: *mut u32,
) -> i32 {
    if data.is_null() || output.is_null() || len == 0 || len > 4096 { return -1 }
    let jobs = std::slice::from_raw_parts(data, len);
    let out = std::slice::from_raw_parts_mut(output, len);
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if kind == 0 { prefix(jobs, cap, d, out) } else { mdd(jobs, d, out) }
    })) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}
