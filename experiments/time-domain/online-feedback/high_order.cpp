// Integer-only equivalent of prefix_solver.exact_order (no EDD shortcut).
// Each call owns its scratch space. Runtime O(N^2), auxiliary space O(N).
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#ifdef _WIN32
#define KV_EXPORT __declspec(dllexport)
#else
#define KV_EXPORT __attribute__((visibility("default")))
#endif

namespace {
using I = long long;
using Event = std::pair<I, I>;  // release time, pages
using Events = std::vector<Event>;
constexpr I INF = std::numeric_limits<I>::max();

struct Job {
    I n, r, w, u, missing, solo;
};

struct Track {
    I last = 0, cost = 0;
    Events events;
    bool valid = true;

    void append(I t, const Job& j) {
        last = t;
        cost += t - j.w;
        const Event e{t + j.u, j.n};
        events.insert(std::upper_bound(events.begin(), events.end(), e), e);
    }
};

// Consume only complete release groups. Queries must have nondecreasing ranks.
struct Scan {
    const Events& events;
    I rank, delta, time = 0;
    std::size_t index = 0;

    I at(I demand) {
        while (demand > rank) {
            if (index == events.size()) return INF;
            const auto [release, count] = events[index];
            const I start = std::max(time, release);
            if (demand < rank + count) return start + (demand - rank) * delta;
            time = start + count * delta;
            rank += count;
            ++index;
        }
        return time;
    }
};

struct Candidate {
    I optimistic, cost;
    std::array<I, 6> ready;
    int id() const { return static_cast<int>(ready[5]); }
};

class Planner {
    const std::vector<Job>& jobs;
    const I M, d;
    I pages = 0, resident = 0, lower = 0, ceiling;
    Track optimistic, low, high, after;
    std::array<std::vector<int>, 5> sorted;
    Events future;
    std::vector<I> sizes;

    I last_rank(I deadline) const {
        I z = M, t = 0;
        for (const auto& [release, count] : optimistic.events) {
            t = std::max(t, release);
            if (deadline <= t) break;
            if (deadline - t < count * d) return z + (deadline - t) / d;
            z += count;
            t += count * d;
        }
        return z;
    }

    // Both crossing extensions use the same target demand and the old C,C+1.
    void consider(const Track& track, Scan& scan, I k, I demand, I due,
                  I& earliest, I& cost) const {
        if (!track.valid) return;
        const I slots = scan.at(demand);
        if (slots == INF) return;
        const I start = std::max({track.last, due, (demand - k) * d, slots});
        earliest = std::min(earliest, start);
        cost = std::min(cost, track.cost + start - due);
    }

    // Equivalent to page._batch_bound, omitting the nominee from each list.
    I suffix_score(const Candidate& candidate) {
        const int skip = candidate.id();
        const auto& chosen = jobs[skip];
        after = optimistic;
        after.append(candidate.optimistic, chosen);
        const I P = pages + chosen.n, R = resident + chosen.r;
        Scan scan{after.events, M, d};
        I individual = 0;
        sizes.clear();
        for (const int i : sorted[0]) {
            if (i == skip) continue;
            const auto& j = jobs[i];
            const I target = P + j.n;
            individual += std::max({after.last, j.w, (target - R - j.r) * d, scan.at(target)});
            sizes.push_back(j.n);
        }

        std::array<std::size_t, 5> cursor{};
        auto next = [&](int key) -> const Job& {
            auto& pos = cursor[key];
            if (sorted[key][pos] == skip) ++pos;
            return jobs[sorted[key][pos++]];
        };
        I demand = P, budget = P - R, z = M, time = 0;
        I total = 0, first = 0, shortest = 0;
        std::size_t k = 0, l = 0;
        future.clear();
        for (std::size_t b = 0; b < sizes.size(); ++b) {
            demand += sizes[b];
            budget += next(1).missing;
            while (z < demand) {
                const bool real = k < after.events.size() &&
                    (l == future.size() || after.events[k].first <= future[l].first);
                const auto [release, count] = real ? after.events[k++] : future[l++];
                z += count;
                time = std::max(time, release) + count * d;
            }
            const I slots = std::max<I>(0, time - (z - demand) * d);
            const I ready = std::max({after.last, next(2).solo, budget * d, slots});
            total += ready;
            const I use = next(3).u;
            if (b == 0) {
                first = ready;
                shortest = use;
            }
            const auto& end = next(4);
            const I release = std::max({ready + shortest, first + use, end.solo + end.u});
            future.emplace_back(release, sizes[sizes.size() - 1 - b]);
        }
        return candidate.cost + chosen.w + std::max(individual, total);
    }

    Candidate choose() {
        Scan base{optimistic.events, M, d}, lo{low.events, M, d}, hi{high.events, M, d};
        Candidate first{}, release{};
        bool empty = true;
        for (const int i : sorted[0]) {
            const auto& j = jobs[i];
            const I demand = pages + j.n;
            const I resource = std::max((demand - resident - j.r) * d, base.at(demand));
            const I v = std::max({optimistic.last, j.w, resource});
            I earliest = v, cost = optimistic.cost + v - j.w;
            // Equivalent to max(L,demand-floor(v/d)) > C, without integer division.
            if (lower > ceiling || (demand - ceiling) * d > v) {
                earliest = cost = INF;
                consider(low, lo, ceiling, demand, j.w, earliest, cost);
                consider(high, hi, ceiling + 1, demand, j.w, earliest, cost);
            }
            const Candidate c{v, cost, {earliest, earliest + j.u, resource, j.w, j.n, i}};
            if (empty || c.ready < first.ready) first = c;
            if (empty || c.ready[1] < release.ready[1] ||
                (c.ready[1] == release.ready[1] && c.ready < release.ready)) release = c;
            empty = false;
        }
        // first already minimizes the ready key, hence wins a score tie.
        if (first.id() != release.id()) {
            const I first_score = suffix_score(first);
            if (suffix_score(release) < first_score) return release;
        }
        return first;
    }

    void commit(const Candidate& c) {
        const auto& j = jobs[c.id()];
        pages += j.n;
        resident += j.r;
        const I cap = resident + last_rank(c.optimistic) - pages;
        if (cap < ceiling) {
            // On a drop both new tracks inherit the old optimistic vector.
            ceiling = cap;
            low = optimistic;
            high = optimistic;
        }
        lower = std::max(lower, pages - c.optimistic / d);
        auto extend = [&](Track& t, I kept) {
            if (!t.valid || kept > M) {
                t.valid = false;
                return;
            }
            const I target = pages + std::max<I>(0, kept - resident);
            const I slots = Scan{t.events, M, d}.at(target);
            if (slots == INF) {
                t.valid = false;
                return;
            }
            t.append(std::max({t.last, j.w, (target - kept) * d, slots}), j);
        };
        extend(low, ceiling);
        extend(high, ceiling + 1);
        optimistic.append(c.optimistic, j);
        for (auto& ids : sorted) ids.erase(std::find(ids.begin(), ids.end(), c.id()));
    }

public:
    Planner(const std::vector<Job>& input, I capacity, I delta)
        : jobs(input), M(capacity), d(delta), ceiling(M) {
        high.valid = false;
        for (auto* t : {&optimistic, &low, &high, &after}) t->events.reserve(jobs.size());
        sizes.reserve(jobs.size());
        future.reserve(jobs.size());
        auto init = [&](int key, auto value) {
            auto& ids = sorted[key];
            ids.resize(jobs.size());
            std::iota(ids.begin(), ids.end(), 0);
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
                return value(jobs[a]) < value(jobs[b]);
            });
        };
        init(0, [](const Job& j) { return j.n; });
        init(1, [](const Job& j) { return j.missing; });
        init(2, [](const Job& j) { return j.solo; });
        init(3, [](const Job& j) { return j.u; });
        init(4, [](const Job& j) { return j.solo + j.u; });
    }

    void run(int* order) {
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const Candidate c = choose();
            order[i] = c.id();
            commit(c);
        }
    }
};
}  // namespace

// Status 1 invalid input, 2 conservative integer safety limit, 3 allocation failure.
// The caller can fall back to the unbounded Python implementation on nonzero status.
extern "C" KV_EXPORT int exact_order(int count, const long long* jobs,
                                     long long capacity, long long delta, int* order) {
    if (count < 0 || capacity <= 0 || delta <= 0 || (count && (!jobs || !order))) return 1;
    if (!count) return 0;
    try {
        const I limit = INF / (static_cast<I>(count) + 4);
        if (capacity > limit / delta) return 2;
        I bound = capacity * delta, max_due = 0, hot = 0;
        std::vector<Job> input;
        input.reserve(count);
        for (int i = 0; i < count; ++i, jobs += 4) {
            const I n = jobs[0], r = jobs[1], w = jobs[2], u = jobs[3];
            if (n <= 0 || n > capacity || r < 0 || r > n || w < 0 || u < 0 ||
                r > capacity - hot) return 1;
            hot += r;
            if (n > (limit - bound) / delta) return 2;
            bound += n * delta;
            if (u > limit - bound) return 2;
            bound += u;
            max_due = std::max(max_due, w);
            if (max_due > limit - bound) return 2;
            input.push_back({n, r, w, u, n - r, std::max(w, (n - r) * delta)});
        }
        Planner(input, capacity, delta).run(order);
        return 0;
    } catch (...) {
        return 3;
    }
}
