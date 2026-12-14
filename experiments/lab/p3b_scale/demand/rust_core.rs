//! Integer port of page.fixed, prefix_solver.PrefixEvaluator and MDD-Base.
//! At most 2^16 requests with fields <= 2^40, so cumulative page work
//! is <= 2^96. Cost sums, suffix bounds and release times fit signed i128.
use std::{cmp::Reverse, collections::BinaryHeap};

type T = i128;
type Event = (T, T); // release time, number of pages

#[derive(Clone, Copy)]
struct Job {
    size: T,
    hot: T,
    due: T,
    use_time: T,
}

impl Job {
    fn miss(&self) -> T {
        self.size - self.hot
    }
}

struct Wave {
    jobs: Vec<Job>,
    cap: T,
    d: T,
}

impl Wave {
    fn sorted(&self, key: impl Fn(Job) -> T) -> Vec<usize> {
        let mut ids: Vec<_> = (0..self.jobs.len()).collect();
        ids.sort_by_key(|&i| key(self.jobs[i]));
        ids
    }

    fn mdd(&self) -> Vec<usize> {
        let mut clock = 0;
        let mut pending: Vec<_> = (0..self.jobs.len()).collect();
        let mut order = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            let (pos, &i) = pending
                .iter()
                .enumerate()
                .min_by_key(|&(_, &i)| {
                    let j = self.jobs[i];
                    (j.due.max(clock + j.miss() * self.d), j.miss(), i)
                })
                .unwrap();
            clock += self.jobs[i].miss() * self.d;
            order.push(i);
            pending.swap_remove(pos);
        }
        order
    }

    // Ordered optimum. Use a heap for each monotone cursor, preserving
    // the O(n log n) zero-wait fast path when return order suffices.
    fn fixed(&self, order: &[usize]) -> (T, T) {
        let mut ranks = Slots::new(self.cap, self.d);
        let mut times = Slots::new(self.cap, self.d);
        let (mut pages, mut resident, mut last, mut lower, mut cost) = (0, 0, 0, 0, 0);
        let mut upper: T = self.jobs.iter().map(|j| j.hot).sum();
        for &i in order {
            let j = self.jobs[i];
            pages += j.size;
            resident += j.hot;
            last = last
                .max(j.due)
                .max((pages - resident) * self.d)
                .max(ranks.by_rank(pages).unwrap());
            lower = lower.max(pages - last / self.d);
            upper = upper.min(resident + times.by_time(last) - pages);
            cost += last - j.due;
            ranks.add(last, j);
            times.add(last, j);
        }
        if lower <= upper {
            return (cost, upper);
        }
        assert_eq!(lower, upper + 1);
        let low = self.at_k(order, upper).unwrap();
        if let Some(high) = self.at_k(order, lower) {
            if high <= low {
                return (high, lower);
            }
        }
        (low, upper)
    }

    fn at_k(&self, order: &[usize], k: T) -> Option<T> {
        let mut ranks = Slots::new(self.cap, self.d);
        let (mut pages, mut resident, mut last, mut cost) = (0, 0, 0, 0);
        for &i in order {
            let j = self.jobs[i];
            pages += j.size;
            resident += j.hot;
            let target = pages + (k - resident).max(0);
            last = last
                .max(j.due)
                .max((target - k) * self.d)
                .max(ranks.by_rank(target)?);
            cost += last - j.due;
            ranks.add(last, j);
        }
        Some(cost)
    }

    fn ours(&self) -> (Vec<usize>, T) {
        let due = self.sorted(|j| j.due);
        let (cost, k) = self.fixed(&due);
        if cost == 0 {
            return (due, k);
        }
        let mut state = Prefix::new(self);
        let mut order = Vec::with_capacity(self.jobs.len());
        for _ in &self.jobs {
            let i = state.choose();
            state.commit(i);
            order.push(i);
        }
        let (alternative, kept) = self.fixed(&order);
        if cost < alternative {
            (due, k)
        } else {
            (order, kept)
        }
    }
}

struct Slots {
    rank: T,
    time: T,
    d: T,
    heap: BinaryHeap<Reverse<Event>>,
}

impl Slots {
    fn new(cap: T, d: T) -> Self {
        Self {
            rank: cap,
            time: 0,
            d,
            heap: BinaryHeap::new(),
        }
    }

    fn add(&mut self, start: T, j: Job) {
        self.heap.push(Reverse((start + j.use_time, j.size)));
    }

    fn take(&mut self, amount: T) {
        let Reverse((release, count)) = self.heap.pop().unwrap();
        let used = amount.min(count);
        self.time = self.time.max(release) + used * self.d;
        self.rank += used;
        if used < count {
            self.heap.push(Reverse((release, count - used)));
        }
    }

    fn by_rank(&mut self, target: T) -> Option<T> {
        while self.rank < target {
            self.heap.peek()?;
            self.take(target - self.rank);
        }
        Some(self.time)
    }

    fn by_time(&mut self, deadline: T) -> T {
        while let Some(&Reverse((release, _))) = self.heap.peek() {
            let available = (deadline - self.time.max(release)) / self.d;
            if available <= 0 {
                break;
            }
            self.take(available);
        }
        self.rank
    }
}

#[derive(Default, Clone)]
struct Track {
    last: T,
    cost: T,
    events: Vec<Event>,
}

impl Track {
    fn appended(&self, start: T, j: Job) -> Self {
        let mut next = self.clone();
        next.last = start;
        next.cost += start - j.due;
        let e = (start + j.use_time, j.size);
        let index = next.events.partition_point(|v| *v <= e);
        next.events.insert(index, e);
        next
    }

    fn last_rank(&self, w: &Wave, deadline: T) -> T {
        let (mut rank, mut time) = (w.cap, 0);
        for &(release, count) in &self.events {
            let start = time.max(release);
            let available = (deadline - start).max(0) / w.d;
            if available < count {
                return rank + available;
            }
            time = start + count * w.d;
            rank += count;
        }
        rank
    }

    fn scan(&self, w: &Wave) -> Scan<'_> {
        Scan {
            events: &self.events,
            rank: w.cap,
            time: 0,
            d: w.d,
        }
    }
}

// Each scan consumes sorted, compressed releases once per candidate set.
// A partial release stays at the head for the next monotone rank query.
struct Scan<'a> {
    events: &'a [Event],
    rank: T,
    time: T,
    d: T,
}

impl Scan<'_> {
    fn at(&mut self, target: T) -> Option<T> {
        while target > self.rank {
            let &(release, count) = self.events.first()?;
            let start = self.time.max(release);
            if target < self.rank + count {
                return Some(start + (target - self.rank) * self.d);
            }
            self.time = start + count * self.d;
            self.rank += count;
            self.events = &self.events[1..];
        }
        Some(self.time)
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    index: usize,
    cost: T,
    optimistic: T,
    ready: (T, T, T, T, T, usize),
}

struct Prefix<'a> {
    w: &'a Wave,
    pending: Vec<bool>,
    // Stable orders by size, missing pages, solo start, use, solo release.
    indices: [Vec<usize>; 5],
    pages: T,
    resident: T,
    lower: T,
    ceiling: T,
    opt: Track,
    tracks: [Option<Track>; 2],
}

impl<'a> Prefix<'a> {
    fn new(w: &'a Wave) -> Self {
        let solo = |j: Job| j.due.max(j.miss() * w.d);
        Self {
            w,
            pending: vec![true; w.jobs.len()],
            indices: [
                w.sorted(|j| j.size),
                w.sorted(|j| j.miss()),
                w.sorted(solo),
                w.sorted(|j| j.use_time),
                w.sorted(|j| solo(j) + j.use_time),
            ],
            pages: 0,
            resident: 0,
            lower: 0,
            ceiling: w.cap,
            opt: Track::default(),
            tracks: [Some(Track::default()), None],
        }
    }

    fn choose(&self) -> usize {
        let w = self.w;
        let mut scan = self.opt.scan(w);
        let mut scans = self
            .tracks
            .each_ref()
            .map(|t| t.as_ref().map(|v| v.scan(w)));
        let mut first: Option<Candidate> = None;
        let mut release: Option<Candidate> = None;
        for &i in &self.indices[0] {
            if !self.pending[i] {
                continue;
            }
            let j = w.jobs[i];
            let demand = self.pages + j.size;
            let resource = ((demand - self.resident - j.hot) * w.d).max(scan.at(demand).unwrap());
            let optimistic = self.opt.last.max(j.due).max(resource);
            let mut earliest = optimistic;
            let mut cost = self.opt.cost + optimistic - j.due;
            if self.lower.max(demand - optimistic / w.d) > self.ceiling {
                earliest = T::MAX;
                cost = T::MAX;
                for (offset, cursor) in scans.iter_mut().enumerate() {
                    if let Some(cursor) = cursor {
                        let track = self.tracks[offset].as_ref().unwrap();
                        let kept = self.ceiling + offset as T;
                        let start = track
                            .last
                            .max(j.due)
                            .max((demand - kept) * w.d)
                            .max(cursor.at(demand).unwrap());
                        earliest = earliest.min(start);
                        cost = cost.min(track.cost + start - j.due);
                    }
                }
            }
            let ready = (earliest, earliest + j.use_time, resource, j.due, j.size, i);
            let candidate = Candidate {
                index: i,
                cost,
                optimistic,
                ready,
            };
            if first.map_or(true, |a| ready < a.ready) {
                first = Some(candidate)
            }
            if release.map_or(true, |b| (ready.1, ready) < (b.ready.1, b.ready)) {
                release = Some(candidate)
            }
        }
        let (a, b) = (first.unwrap(), release.unwrap());
        if a.index == b.index || (self.score(a), a.ready) <= (self.score(b), b.ready) {
            a.index
        } else {
            b.index
        }
    }

    fn commit(&mut self, i: usize) {
        let w = self.w;
        let j = w.jobs[i];
        self.pending[i] = false;
        self.pages += j.size;
        self.resident += j.hot;
        let optimistic = self
            .opt
            .last
            .max(j.due)
            .max((self.pages - self.resident) * w.d)
            .max(self.opt.scan(w).at(self.pages).unwrap());
        let ceiling = self
            .ceiling
            .min(self.resident + self.opt.last_rank(w, optimistic) - self.pages);
        self.lower = self.lower.max(self.pages - optimistic / w.d);
        self.tracks = std::array::from_fn(|offset| {
            let kept = ceiling + offset as T;
            if kept > w.cap {
                return None;
            }
            let base = if ceiling < self.ceiling {
                &self.opt
            } else {
                self.tracks[offset].as_ref()?
            };
            let target = self.pages + (kept - self.resident).max(0);
            let start = base
                .last
                .max(j.due)
                .max((target - kept) * w.d)
                .max(base.scan(w).at(target)?);
            Some(base.appended(start, j))
        });
        self.ceiling = ceiling;
        self.opt = self.opt.appended(optimistic, j);
    }

    fn score(&self, c: Candidate) -> T {
        let w = self.w;
        let chosen = w.jobs[c.index];
        let after = self.opt.appended(c.optimistic, chosen);
        let mut pages = self.pages + chosen.size;
        let mut budget = pages - self.resident - chosen.hot;
        let [sizes, miss, solo, uses, ends] = self.indices.each_ref().map(|ids| {
            ids.iter()
                .copied()
                .filter(|&i| self.pending[i] && i != c.index)
                .collect::<Vec<_>>()
        });
        let mut scan = after.scan(w);
        let individual: T = sizes
            .iter()
            .map(|&i| {
                let j = w.jobs[i];
                after
                    .last
                    .max(j.due)
                    .max((budget + j.miss()) * w.d)
                    .max(scan.at(pages + j.size).unwrap())
            })
            .sum();

        // Merge known and hypothetical releases, pairing smallest demands
        // with largest supply. Both bounds apply to the same suffix.
        let mut known = after.events.iter().copied().peekable();
        let mut future = std::collections::VecDeque::<Event>::new();
        let (mut rank, mut time, mut first, mut total) = (w.cap, 0, 0, 0);
        let single = |j: Job| j.due.max(j.miss() * w.d);
        for (p, &i) in sizes.iter().enumerate() {
            pages += w.jobs[i].size;
            budget += w.jobs[miss[p]].miss();
            while rank < pages {
                let (release, count) = match (known.peek(), future.front()) {
                    (Some(e), Some(f)) if e.0 > f.0 => future.pop_front().unwrap(),
                    (None, _) => future.pop_front().unwrap(),
                    _ => known.next().unwrap(),
                };
                rank += count;
                time = time.max(release) + count * w.d;
            }
            let cap = (time - (rank - pages) * w.d).max(0);
            let b = after
                .last
                .max(single(w.jobs[solo[p]]))
                .max(budget * w.d)
                .max(cap);
            total += b;
            if p == 0 {
                first = b;
            }
            let end = w.jobs[ends[p]];
            let release = (b + w.jobs[uses[0]].use_time)
                .max(first + w.jobs[uses[p]].use_time)
                .max(single(end) + end.use_time);
            future.push_back((release, w.jobs[sizes[sizes.len() - 1 - p]].size));
        }
        c.cost + chosen.due + individual.max(total)
    }
}

/// # Safety
/// Input and output are nonoverlapping, aligned arrays with lengths
/// 4*count and 2*count respectively and live for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn p3b_decide_v1(
    policy: u32,
    count: usize,
    capacity: i64,
    delta: i64,
    input: *const i64,
    output: *mut i64,
) -> i32 {
    const LIMIT: i64 = 1 << 40;
    if policy > 1
        || count > 65536
        || !(1..=LIMIT).contains(&capacity)
        || !(1..=LIMIT).contains(&delta)
        || input.is_null()
        || output.is_null()
    {
        return 1;
    }
    std::panic::catch_unwind(|| {
        let rows = std::slice::from_raw_parts(input, 4 * count);
        let out = std::slice::from_raw_parts_mut(output, 2 * count);
        let mut jobs = Vec::with_capacity(count);
        let mut hot = 0;
        for row in rows.chunks_exact(4) {
            if row.iter().any(|v| !(0..=LIMIT).contains(v))
                || row[0] == 0
                || row[0] > capacity
                || row[1] > row[0]
            {
                return 1;
            }
            hot += row[1];
            if hot > capacity {
                return 1;
            }
            jobs.push(Job {
                size: row[0] as T,
                hot: row[1] as T,
                due: row[2] as T,
                use_time: row[3] as T,
            });
        }
        let wave = Wave {
            jobs,
            cap: capacity as T,
            d: delta as T,
        };
        let (order, mut kept) = if policy == 0 {
            wave.ours()
        } else {
            (wave.mdd(), 0)
        };
        for (position, i) in order.into_iter().enumerate() {
            out[position] = i as i64;
            let take = kept.min(wave.jobs[i].hot);
            out[count + i] = take as i64;
            kept -= take;
        }
        assert_eq!(kept, 0);
        0
    })
    .unwrap_or(2)
}
