// strata/core/ab_toggle.hpp - two values of a switch measured against each other inside one answer.
//
// STRATA_AB=NAME[,NAME...] (default: off, nothing changes): every STRATA_AB_WINDOWS decode windows (default 8) the named
// switches flip between off (side 0) and on (side 1).  Both sides then see the same text, the same experts in VRAM and the
// same clocks, which two separate runs do not.  At the end of each request one line gives the time per window of both sides,
// compared window size by window size.  For measuring only: the window graphs of a switch that is read while a graph is
// captured are kept twice.  After the NCX_AB switch of the Nemochonk engine (commit a23272e96).
//
// Switches that can be named: STRATA_IQ_SB (CPU rows), STRATA_KQ_SPLIT (graph), STRATA_HC_FAST (graph, 0 against 6),
// STRATA_DOORBELL_STORE (graph), STRATA_ADAPT_ASYNC_PATCH, STRATA_ADAPT_IN_DRAFT and STRATA_DF2_EARLY (the decode loop).
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

inline const std::string& ab_list() {
    static const std::string s = [] { const char* e = std::getenv("STRATA_AB"); return std::string(e != nullptr ? e : ""); }();
    return s;
}
inline bool ab_names(const char* name) { return ("," + ab_list() + ",").find("," + std::string(name) + ",") != std::string::npos; }
inline bool ab_on() { static const bool on = !ab_list().empty(); return on; }
/// a named switch is read while a window graph is captured: the verifier keeps one set of graphs a side
inline bool ab_graphs() { static const bool on = ab_names("STRATA_KQ_SPLIT") || ab_names("STRATA_HC_FAST") || ab_names("STRATA_DOORBELL_STORE"); return on; }
inline std::atomic<int>& ab_side() { static std::atomic<int> v{0}; return v; }

/// The rounds of one request.  add() after every decode window flips the side when its turn is over.
class AbRounds {
public:
    void add(int T, double ms) {
        // the first window after a flip still overlaps the other side's commit and may capture a graph
        if (in_block_ > 0 && T >= 0 && T < (int) v_[0].size()) v_[(size_t) ab_side().load()][(size_t) T].push_back(ms);
        static const int block = [] { const char* e = std::getenv("STRATA_AB_WINDOWS"); return std::max(2, e != nullptr ? std::atoi(e) : 8); }();
        if (++in_block_ >= block) { in_block_ = 0; ab_side().store(1 - ab_side().load()); }
    }
    void report() const {
        double wsum = 0, diff = 0, base = 0, var = 0;
        size_t n[2] = {};
        for (size_t T = 0; T < v_[0].size(); ++T) {
            double m[2], s2[2]; size_t c[2];
            for (size_t s = 0; s < 2; ++s) {
                std::vector<double> x = v_[s][T];
                c[s] = 0; m[s] = s2[s] = 0;
                if (x.size() < 4) continue;
                std::sort(x.begin(), x.end());
                const double lim = 2 * x[x.size() / 2];   // a captured graph or a stall is not the switch's time
                while (x.back() > lim) x.pop_back();
                c[s] = x.size();
                for (double d : x) m[s] += d / (double) x.size();
                for (double d : x) s2[s] += (d - m[s]) * (d - m[s]) / (double) std::max<size_t>(1, x.size() - 1);
            }
            if (c[0] < 3 || c[1] < 3) continue;
            const double w = (double) (c[0] + c[1]);
            wsum += w; base += w * m[0]; diff += w * (m[1] - m[0]);
            var += w * w * (s2[0] / (double) c[0] + s2[1] / (double) c[1]);
            n[0] += c[0]; n[1] += c[1];
        }
        if (wsum == 0) { std::fprintf(stderr, "strata ab: %s: too few windows\n", ab_list().c_str()); return; }
        std::fprintf(stderr, "strata ab: %s: off %.3f ms/window (%zu), on %.3f ms/window (%zu), on - off %+.3f +- %.3f ms (%+.2f %%)\n",
                     ab_list().c_str(), base / wsum, n[0], (base + diff) / wsum, n[1], diff / wsum, std::sqrt(var) / wsum, 100 * diff / base);
    }

private:
    std::vector<std::vector<double>> v_[2] = {std::vector<std::vector<double>>(33), std::vector<std::vector<double>>(33)};
    int in_block_ = 0;
};

}  // namespace strata::core
