// Forward-backward service curves. Adapted from dual() in the supplied
// service.cpp. Proposals use frozen retention. Python reoptimizes and replays.
#include "slot_curve.hpp"

namespace kv_order {
namespace {
struct Read {
    Time pages, missing, due, hold;
};
struct Forward {
    Slots slots;
    Time wait = 0;
    bool append(Read j, Time d) {
        if (!j.missing) return true;
        if (!slots.take(j.missing, d)) return false;
        Time a = std::max(slots.clock, j.due);
        wait += a - j.due;
        slots.release(a + j.hold, j.pages, d);
        return true;
    }
};

struct Backward {
    Time first = inf;
    Curve needs;
};

// Latest starts that preserve incumbent deadlines. The request's release
// supplies at most its own page count to the later part of the curve.
Backward prepend(const Backward &next, Read job, Time start, Time d) {
    if (!job.missing) return next;
    Backward out;
    out.first = std::min(start, next.first) - job.missing * d;
    emit(out.needs, out.first, job.missing, d);
    Time release = start + job.hold, credit = job.pages;
    for (auto [at, count] : next.needs) {
        Time early = std::min(count, std::max(0LL, (release - at + d - 1) / d));
        emit(out.needs, at, early, d);
        at += early * d;
        count -= early;
        Time used = std::min(count, credit);
        credit -= used;
        emit(out.needs, at + used * d, count - used, d);
    }
    return out;
}

struct Move {
    int from = -1, to = -1;
    void apply(int *p) const {
        if (from < 0) return;
        if (from < to)
            std::rotate(p + from, p + from + 1, p + to + 1);
        else
            std::rotate(p + to, p + from, p + from + 1);
    }
};

int propose(const std::vector<Read> &jobs, Time free, Time d, int *single, int *batch) {
    int n = int(jobs.size());
    std::vector<Forward> prefix(n + 1);
    std::vector<Backward> suffix(n + 1);
    std::vector<Time> starts(n), wait(n), tail(n + 1), readers(n + 1);
    // Fully retained requests resume at their own tool return, even if they
    // appear later in the read order.
    auto &initial = prefix[0].slots;
    initial.release(0, free, d);
    for (auto j : jobs)
        if (!j.missing) initial.release(j.due + j.hold, j.pages, d);
    for (int i = 0; i < n; i++) {
        prefix[i + 1] = prefix[i];
        if (!prefix[i + 1].append(jobs[i], d)) throw std::logic_error("invalid incumbent");
        starts[i] =
            jobs[i].missing ? std::max(jobs[i].due, prefix[i + 1].slots.clock) : jobs[i].due;
        wait[i] = starts[i] - jobs[i].due;
    }
    for (int i = n - 1; i >= 0; i--) {
        suffix[i] = prepend(suffix[i + 1], jobs[i], starts[i], d);
        tail[i] = tail[i + 1] + wait[i];
        readers[i] = readers[i + 1] + (jobs[i].missing > 0);
    }
    Time cost = prefix[n].wait, best = cost;
    Move chosen;
    std::vector<Time> dp(n + 1);
    std::vector<int> pred(n + 1);
    std::vector<Move> move(n + 1);
    auto consider = [&](int i, int k, const Forward &before, const Backward &after, Time rest,
                        Time nr) {
        if (before.wait + rest >= cost) return;
        Forward trial = before;
        if (!trial.append(jobs[i], d)) return;
        Time bound = trial.wait + rest;
        if (bound >= cost) return;
        if (nr) {
            Time limit = (cost - 1 - bound) / nr;
            Time gap = std::max(trial.slots.clock - after.first,
                                drift(trial.slots.runs, after.needs, d, limit));
            if (gap > limit) return;
            bound += nr * gap;
        }
        if (bound < best || (bound == best && std::tie(i, k) < std::tie(chosen.from, chosen.to))) {
            best = bound;
            chosen = {i, k};
        }
        // Disjoint moves need not have additive true costs. The sum is used
        // only to nominate a second permutation for exact replay.
        int left = std::min(i, k), end = std::max(i, k) + 1;
        Time estimate = dp[left] + bound - cost;
        if (estimate < dp[end] || (estimate == dp[end] && move[end].from >= 0 &&
                                   std::tie(left, i) < std::tie(pred[end], move[end].from))) {
            dp[end] = estimate;
            pred[end] = left;
            move[end] = {i, k};
        }
    };

    std::vector<Forward> deleted(n);
    std::vector<bool> alive(n, false);
    for (int r = 0; r < n; r++) {
        dp[r + 1] = dp[r];
        pred[r + 1] = r;
        for (int l = 0; l < r; l++)
            if (alive[l]) {
                alive[l] = deleted[l].append(jobs[r], d);
                if (alive[l])
                    consider(l, r, deleted[l], suffix[r + 1], tail[r + 1], readers[r + 1]);
            }
        if (!jobs[r].missing) continue;
        if (wait[r] > 0) {
            auto need = suffix[r + 1];
            for (int l = r - 1; l >= 0; --l) {
                need = prepend(need, jobs[l], starts[l], d);
                consider(r, l, prefix[l], need, tail[l] - wait[r], readers[l] - 1);
            }
        }
        deleted[r] = prefix[r];
        alive[r] = true;
    }
    if (chosen.from < 0) return 0;
    std::iota(single, single + n, 0);
    std::iota(batch, batch + n, 0);
    chosen.apply(single);
    for (int end = n; end > 0; end = pred[end])
        move[end].apply(batch);
    return 1;
}
} // namespace

KV_EXPORT int kv_fbsc(const Time *data, int n, Time free, Time d, int *single, int *batch) {
    try {
        std::vector<Read> jobs;
        for (int i = 0; i < n; i++, data += 4)
            jobs.push_back({data[0], data[1], data[2], data[3]});
        return propose(jobs, free, d, single, batch);
    } catch (...) {
        return -1;
    }
}
} // namespace kv_order
