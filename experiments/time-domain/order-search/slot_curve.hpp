// Grouped slot opportunities shared by the two Dynasearch variants and FBSC.
// Adapted from the supplied single-track and insertion Dynasearch experiments.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _WIN32
#define KV_EXPORT extern "C" __declspec(dllexport)
#else
#define KV_EXPORT extern "C"
#endif

namespace kv_order {
using Time = long long;
constexpr Time inf = 1LL << 60;
using Run = std::pair<Time, Time>; // first opportunity, number spaced by delta
using Curve = std::vector<Run>;

inline void emit(Curve &curve, Time start, Time count, Time d) {
    if (!count) return;
    if (!curve.empty() && curve.back().first + curve.back().second * d == start)
        curve.back().second += count;
    else
        curve.emplace_back(start, count);
}

// Maximum delay over the required prefix, with a common time shift per run.
// Used both to compare forward states and to match a backward requirement.
inline Time drift(const Curve &supply, const Curve &required, Time d, Time limit) {
    size_t i = 0;
    Time x = 0, left = 0, delay = 0;
    for (auto [y, count] : required) {
        while (count) {
            if (!left) {
                if (i == supply.size()) return inf;
                std::tie(x, left) = supply[i++];
            }
            delay = std::max(delay, x - y);
            if (delay > limit) return inf;
            Time k = std::min(left, count);
            x += k * d;
            y += k * d;
            left -= k;
            count -= k;
        }
    }
    return delay;
}

struct Slots {
    // Dynasearch's capacity-only clock grants M instantaneous reservations.
    // FBSC places even the initial free slots on the physical read lane.
    Time free = 0, clock = 0;
    Curve runs;

    bool take(Time pages, Time d) {
        Time initial = std::min(free, pages);
        free -= initial;
        pages -= initial;
        size_t i = 0;
        while (pages) {
            if (i == runs.size()) return false;
            auto &[start, count] = runs[i];
            Time k = std::min(count, pages);
            start += k * d;
            clock = start;
            count -= k;
            pages -= k;
            if (!count) ++i;
        }
        if (i) runs.erase(runs.begin(), runs.begin() + i);
        return true;
    }

    // Insert a release group and serialize the suffix on a single read lane.
    void release(Time at, Time pages, Time d) {
        Curve out;
        out.reserve(runs.size() + 2);
        Time end = clock;
        auto add = [&](Time start, Time count) {
            if (!count) return;
            start = std::max(start, end);
            emit(out, start, count, d);
            end = start + count * d;
        };
        for (auto [start, count] : runs) {
            if (pages && start + (count - 1) * d >= at) {
                Time before = std::max(0LL, (at - start + d - 1) / d);
                add(start, before);
                start += before * d;
                count -= before;
                add(at, pages);
                pages = 0;
            }
            add(start, count);
        }
        add(at, pages);
        runs.swap(out);
    }

    Time extra(Time deadline, Time d) const {
        Time count = free;
        for (auto [start, pages] : runs) {
            if (deadline < start + d) break;
            Time k = std::min(pages, (deadline - start) / d);
            count += k;
            if (k < pages) break;
        }
        return count;
    }
};
} // namespace kv_order
