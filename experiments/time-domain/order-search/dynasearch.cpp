// Nonoverlapping one-position rotations, with a common DAG and two label types.
// Based on the supplied simple.cpp, block.cpp, chain.cpp and exact_chain.cpp.
#include "slot_curve.hpp"

namespace kv_order {
struct Job {
    Time n, r, w, u;
};
struct Track {
    Slots slots;
    Time last = 0, wait = 0;

    void resume(const Job &job, Time work, Time d) {
        last = std::max({last, job.w, work * d, slots.clock});
        wait += last - job.w;
        slots.release(last + job.u, job.n, d);
    }

    bool dominates(const Track &other, Time d) const {
        return wait <= other.wait && last <= other.last && slots.clock <= other.slots.clock &&
               drift(slots.runs, other.slots.runs, d, 0) == 0;
    }
};

struct Single {
    Track optimistic;
    Time missing = 0;

    Single(Time capacity, Time) { optimistic.slots.free = capacity; }
    void append(const Job &job, Time d) {
        if (!optimistic.slots.take(job.n, d)) throw std::logic_error("optimistic capacity");
        missing += job.n - job.r;
        optimistic.resume(job, missing, d);
    }
    Time cost() const { return optimistic.wait; }
    bool dominates(const Single &other, Time d) const {
        return optimistic.dominates(other.optimistic, d);
    }
};

struct Triple : Single {
    Time pages = 0, resident = 0, ceiling;
    std::array<Track, 2> endpoints;
    bool upper = false;

    Triple(Time capacity, Time hot) : Single(capacity, hot), ceiling(hot) {
        endpoints[0].slots.free = capacity - hot;
    }

    void append(const Job &job, Time d) {
        Track next = optimistic;
        if (!next.slots.take(job.n, d)) throw std::logic_error("optimistic capacity");
        missing += job.n - job.r;
        next.resume(job, missing, d);
        Time new_hot = resident + job.r;
        // The job's own release cannot fund a read completed by next.last.
        Time bound = new_hot + next.slots.extra(next.last, d);
        if (bound < ceiling) {
            // Both new endpoints were represented by the old optimistic prefix.
            ceiling = bound;
            upper = true;
            for (int i = 0; i < 2; ++i) {
                endpoints[i] = optimistic;
                if (!endpoints[i].slots.take(ceiling + i - resident, d))
                    throw std::logic_error("invalid endpoint rebase");
            }
        }
        for (int i = 0; i <= int(upper); ++i) {
            Time keep = ceiling + i;
            Time old_rank = pages + std::max(0LL, keep - resident);
            Time rank = pages + job.n + std::max(0LL, keep - new_hot);
            auto &track = endpoints[i];
            if (track.slots.take(rank - old_rank, d)) {
                track.resume(job, rank - keep, d);
            } else if (i) {
                upper = false;
            } else {
                throw std::logic_error("infeasible lower endpoint");
            }
        }
        pages += job.n;
        resident = new_hot;
        optimistic = std::move(next);
    }

    Time cost() const {
        return upper ? std::min(endpoints[0].wait, endpoints[1].wait) : endpoints[0].wait;
    }
    bool dominates(const Triple &other, Time d) const {
        if (ceiling != other.ceiling) return false;
        if (other.upper && (!upper || !endpoints[1].dominates(other.endpoints[1], d))) return false;
        return resident < ceiling ? optimistic.dominates(other.optimistic, d)
                                  : endpoints[0].dominates(other.endpoints[0], d);
    }
};

// A set relaxation grants releases at each job's earliest individual time.
// Store max(f_j - (j-1)*delta) for sorted page ranks j, without expanding pages.
class ReleaseTree {
    struct Node {
        Time pages = 0, missing = 0, earliest = 0, intercept = -inf;
    };
    int size = 1;
    Time d;
    std::vector<Node> tree, leaves;
    std::vector<int> rank;

    Node join(Node a, Node b) const {
        return {a.pages + b.pages, a.missing + b.missing, std::max(a.earliest, b.earliest),
                std::max(a.intercept, b.intercept - a.pages * d)};
    }

  public:
    ReleaseTree(const std::vector<Job> &jobs, Time delta) : d(delta), rank(jobs.size()) {
        while (size < int(jobs.size()))
            size *= 2;
        tree.resize(2 * size);
        for (auto j : jobs) {
            Time e = std::max(j.w, (j.n - j.r) * d);
            leaves.push_back({j.n, j.n - j.r, e, e + j.u});
        }
        std::vector<int> ids(jobs.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(),
                         [&](int a, int b) { return leaves[a].intercept < leaves[b].intercept; });
        for (int i = 0; i < int(ids.size()); i++)
            rank[ids[i]] = i;
    }
    void set(int i, bool active) {
        int v = size + rank[i];
        tree[v] = active ? leaves[i] : Node{};
        while ((v /= 2) > 0)
            tree[v] = join(tree[2 * v], tree[2 * v + 1]);
    }
    Time lower(Time capacity) const {
        const auto &root = tree[1];
        Time t = std::max(root.earliest, root.missing * d);
        Time q = root.pages - capacity;
        if (q <= 0) return t;
        Node left;
        int v = 1;
        while (v < size) {
            v *= 2;
            if (left.pages + tree[v].pages < q) {
                left = join(left, tree[v]);
                ++v;
            }
        }
        return std::max(t, q * d + join(left, tree[v]).intercept);
    }
};

struct Path {
    int prev, job;
};

// At depth k, node 0 is the original prefix [0,k). Node 1+i postpones i,
// node 1+N+i advances i. Every path reaching a node has the same served set.
class Neighborhood {
    const std::vector<Job> &jobs;
    const int *p;
    int n, stride;
    Time capacity, d;
    std::vector<Time> suffix, due;

    int id(int k, int node) const { return k * stride + node; }

    template <class Visit> void successors(int k, int node, Visit visit) const {
        if (!node) {
            visit(0, p[k]);
            if (k + 1 < n) visit(1 + k, p[k + 1]);
            for (int i = k + 1; i < n; i++)
                visit(1 + n + i, p[i]);
        } else if (node <= n) {
            visit(0, p[node - 1]);
            if (k + 1 < n) visit(node, p[k + 1]);
        } else {
            visit(node - n - 1 == k ? 0 : node, p[k - 1]);
        }
    }

    // Neighbors of the main node replace just one request. Compute all
    // relaxed finishing times by changing two leaves, then solve backwards.
    void bounds() {
        ReleaseTree tree(jobs, d);
        std::vector<Time> finish(suffix.size());
        for (int k = 1; k <= n; ++k) {
            tree.set(p[k - 1], true);
            finish[id(k, 0)] = tree.lower(capacity);
            if (k == n) break;
            tree.set(p[k], true);
            for (int i = 0; i < k; i++) {
                tree.set(p[i], false);
                finish[id(k, 1 + i)] = tree.lower(capacity);
                tree.set(p[i], true);
            }
            tree.set(p[k], false);
            tree.set(p[k - 1], false);
            for (int i = k; i < n; i++) {
                tree.set(p[i], true);
                finish[id(k, 1 + n + i)] = tree.lower(capacity);
                tree.set(p[i], false);
            }
            tree.set(p[k - 1], true);
        }
        for (int k = n - 1; k >= 0; k--) {
            auto relax = [&](int node) {
                Time b = inf;
                successors(k, node, [&](int dest, int j) {
                    int to = id(k + 1, dest);
                    b = std::min(b, finish[to] - jobs[j].w + suffix[to]);
                });
                suffix[id(k, node)] = b;
            };
            relax(0);
            if (k) {
                for (int i = 0; i < k; i++)
                    relax(1 + i);
                for (int i = k; i < n; i++)
                    relax(1 + n + i);
            }
        }
    }

    template <class Prefix> Time lower(const Prefix &s, int k, int node) const {
        Time remaining = due[k];
        if (node && node <= n) remaining += jobs[p[node - 1]].w - jobs[p[k]].w;
        if (node > n) remaining += jobs[p[k - 1]].w - jobs[p[node - 1 - n]].w;
        return s.cost() + std::max(suffix[id(k, node)], (n - k) * s.optimistic.last - remaining);
    }

  public:
    Neighborhood(const std::vector<Job> &data, const int *order, Time m, Time delta)
        : jobs(data), p(order), n(int(data.size())), stride(2 * n + 1), capacity(m), d(delta),
          suffix((n + 1) * stride), due(n + 1) {
        for (int k = n - 1; k >= 0; k--)
            due[k] = due[k + 1] + jobs[p[k]].w;
        bounds();
    }

    template <class Prefix> void search(int width, int *out, Time *stats) const {
        struct Label {
            Prefix state;
            Time bound;
            int path;
            auto key() const {
                const auto &b = state.optimistic;
                return std::make_tuple(bound, b.wait, b.last, b.slots.clock);
            }
        };
        Time hot = 0;
        for (auto job : jobs)
            hot += job.r;
        Prefix root(capacity, hot), seed = root;
        for (int i = 0; i < n; i++)
            seed.append(jobs[p[i]], d);
        Time upper = seed.cost(), lost = inf;
        std::copy(p, p + n, out);
        std::vector<Path> paths;
        std::vector<std::vector<Label>> current(stride), next(stride);
        current[0].push_back({root, lower(root, 0, 0), -1});
        Time expanded = 0, dropped = 0, dominated = 0;
        for (int k = 0; k < n; ++k) {
            for (int node = 0; node < stride; node++) {
                for (const auto &l : current[node]) {
                    if (l.bound >= upper) continue;
                    ++expanded;
                    successors(k, node, [&](int dest, int j) {
                        Prefix state = l.state;
                        state.append(jobs[j], d);
                        if (k + 1 == n) {
                            if (state.cost() < upper) {
                                upper = state.cost();
                                out[n - 1] = j;
                                int h = l.path;
                                for (int i = n - 2; i >= 0; i--) {
                                    out[i] = paths[h].job;
                                    h = paths[h].prev;
                                }
                            }
                            return;
                        }
                        Time bound = lower(state, k + 1, dest);
                        if (bound >= upper) return;
                        auto &bucket = next[dest];
                        for (const auto &old : bucket) {
                            if (old.state.dominates(state, d)) {
                                ++dominated;
                                return;
                            }
                        }
                        auto erase = [&](size_t h) {
                            if (h + 1 != bucket.size()) bucket[h] = std::move(bucket.back());
                            bucket.pop_back();
                        };
                        for (size_t h = 0; h < bucket.size();) {
                            if (state.dominates(bucket[h].state, d)) {
                                erase(h);
                                ++dominated;
                            } else
                                ++h;
                        }
                        Label candidate{std::move(state), bound, -1};
                        // Only width drops lose the replacement guarantee.
                        if (width && int(bucket.size()) >= width) {
                            auto worst = std::max_element(
                                bucket.begin(), bucket.end(),
                                [](const Label &a, const Label &b) { return a.key() < b.key(); });
                            ++dropped;
                            if (candidate.key() >= worst->key()) {
                                lost = std::min(lost, bound);
                                return;
                            }
                            lost = std::min(lost, worst->bound);
                            erase(worst - bucket.begin());
                        }
                        candidate.path = int(paths.size());
                        paths.push_back({l.path, j});
                        bucket.push_back(std::move(candidate));
                    });
                }
                current[node].clear();
            }
            current.swap(next);
        }
        stats[0] = upper;
        stats[1] = std::min(upper, lost);
        stats[2] = expanded;
        stats[3] = dropped;
        stats[4] = dominated;
    }
};

// Integer data, dimensions and permutations are checked in kv_order_search.py.
// No C++ exception may escape through ctypes.
KV_EXPORT int kv_neighborhood(const Time *data, int n, Time capacity, Time d, const int *order,
                              int width, int exact, int *out, Time *stats) {
    try {
        std::vector<Job> jobs;
        for (int i = 0; i < n; i++, data += 4)
            jobs.push_back({data[0], data[1], data[2], data[3]});
        Neighborhood problem(jobs, order, capacity, d);
        if (exact)
            problem.search<Triple>(width, out, stats);
        else
            problem.search<Single>(width, out, stats);
        return 0;
    } catch (...) {
        return -1;
    }
}
} // namespace kv_order
