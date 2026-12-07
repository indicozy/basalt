// src/model/multi_gpu.cpp - see include/basalt/model/multi_gpu.hpp.
#include "basalt/model/multi_gpu.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace basalt::model {

namespace {

std::vector<double> normalized(const std::vector<double>& w) {
    double sum = 0;
    bool known = !w.empty();
    for (double v : w) {
        known = known && v > 0;
        sum += v;
    }
    std::vector<double> out(w.size(), w.empty() ? 0.0 : 1.0 / (double) w.size());
    if (known)
        for (size_t i = 0; i < w.size(); ++i) out[i] = w[i] / sum;
    return out;
}

std::string share_text(double v) {
    char b[16];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
}

// "RTX 5060 Ti (nvidia-smi 1)"
std::string card_name(const GpuCards::Card& c) {
    return (c.info.name.empty() ? std::string("GPU") : c.info.name) +
           (c.info.smi >= 0 ? " (nvidia-smi " + std::to_string(c.info.smi) + ")" : std::string());
}

// The byte-share cut left a card short of room. `first` becomes the cut that fits whose boundaries sit nearest it. Every
// card still holds at least one layer. False when no cut fits (`first` is left as it was).
bool nearest_fit(int L, size_t n, const std::vector<uint64_t>& below, const std::vector<uint64_t>& fixed,
                 const std::vector<uint64_t>& room, const std::vector<int>& prefer, std::vector<int>& first) {
    const int64_t INF = std::numeric_limits<int64_t>::max() / 4;
    std::vector<std::vector<int64_t>> dp(n + 1, std::vector<int64_t>((size_t) L + 1, INF));
    std::vector<std::vector<int>> prev(n + 1, std::vector<int>((size_t) L + 1, -1));
    auto fits = [&](size_t card, int a, int e) {
        return fixed[card] + below[(size_t) e] - below[(size_t) a] <= room[card];
    };
    for (int end = 1; end <= L - (int) n + 1; ++end)
        if (fits(0, 0, end)) dp[1][(size_t) end] = 0;
    for (size_t k = 2; k <= n; ++k) {
        const int end_hi = k == n ? L : L - (int) (n - k);
        for (int end = (int) k; end <= end_hi; ++end) {
            if (k == n && end != L) continue;
            for (int start = (int) k - 1; start < end; ++start) {
                if (dp[k - 1][(size_t) start] >= INF || !fits(k - 1, start, end)) continue;
                const int d = start - prefer[k - 1];
                const int64_t cost = dp[k - 1][(size_t) start] + (d < 0 ? -d : d);
                if (cost < dp[k][(size_t) end]) {
                    dp[k][(size_t) end] = cost;
                    prev[k][(size_t) end] = start;
                }
            }
        }
    }
    if (dp[n][(size_t) L] >= INF) return false;
    std::vector<int> got(n, 0);
    for (size_t k = n, end = (size_t) L; k >= 2; --k) {
        const int start = prev[k][end];
        got[k - 1] = start;
        end = (size_t) start;
    }
    first = std::move(got);
    return true;
}

// the mode's name as the settings spell it (gpu_select.cpp's, which this library does not link)
const char* mode_name(program::GpuMode m) {
    return m == program::GpuMode::Peer ? "peer" : m == program::GpuMode::Split ? "split" : m == program::GpuMode::Tensor ? "tensor" : "";
}

}  // namespace

std::vector<int> GpuCards::peers() const {
    std::vector<int> out;
    for (size_t i = 1; i < cards.size(); ++i) out.push_back(cards[i].device);
    return out;
}

Shares shares_for(const GpuCards& c, ShareUse use) {
    Shares s;
    if (!c.given.empty() && c.given.size() == c.cards.size()) {
        s.of = c.given;
        s.from = "gpu-share";
        return s;
    }
    std::vector<double> w;
    for (const GpuCards::Card& k : c.cards) w.push_back(use == ShareUse::Stages ? k.info.mem_gbps : (double) k.free);
    bool known = !w.empty();
    for (double v : w) known = known && v > 0;
    s.of = normalized(w);
    s.from = !known ? "equal" : use == ShareUse::Stages ? "bandwidth" : "free VRAM";
    return s;
}

std::vector<double> peer_shares(const GpuCards& c, ShareUse use) {
    const Shares s = shares_for(c, use);
    if (s.of.size() < 2) return {};
    return normalized(std::vector<double>(s.of.begin() + 1, s.of.end()));
}

std::string gib(uint64_t bytes) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f GiB", (double) bytes / 1073741824.0);
    return b;
}

std::string cut_layers(const SplitCut& cut, size_t i, int n_layers) {
    const int a = cut.first[i], e = i + 1 < cut.first.size() ? cut.first[i + 1] : n_layers;
    return "layers " + std::to_string(a) + "-" + std::to_string(e - 1);
}

SplitCut split_cut(const GpuCards& c, const SplitSpec& s) {
    SplitCut cut;
    const size_t n = c.cards.size();
    const int L = (int) s.layer.size();
    auto fixed = [&](size_t i) { return i < s.fixed.size() ? s.fixed[i] : 0; };
    auto room = [&](size_t i) { return i < s.room.size() ? s.room[i] : 0; };
    if (n < 2 || L < (int) n) {
        cut.error = "gpu-mode split: " + std::to_string(L) + " layers over " + std::to_string(n) + " cards";
        return cut;
    }
    std::vector<uint64_t> below((size_t) L + 1, 0);
    for (int l = 0; l < L; ++l) below[(size_t) l + 1] = below[(size_t) l] + s.layer[(size_t) l];
    const Shares sh = shares_for(c, ShareUse::Split);
    cut.first.assign(n, 0);
    if (c.diag_cut > 0) {
        if (n != 2 || c.diag_cut >= L) {
            cut.error = "--diag-gpu-cut " + std::to_string(c.diag_cut) + ": expected a layer from 1 to " + std::to_string(L - 1) +
                        " with two cards";
            return cut;
        }
        cut.first[1] = c.diag_cut;
    } else {
        uint64_t total = below[(size_t) L];
        for (size_t i = 0; i < n; ++i) total += fixed(i);
        double want = 0;
        uint64_t fixed_upto = 0;
        auto nothing = [&](size_t i) {
            cut.error = "gpu-mode split: " + c.cards[i].label + " would hold nothing: its share " + share_text(sh.of[i]) + " (" +
                        sh.from + ") is less than a layer; raise its gpu-share or leave it out of gpu";
            return cut;
        };
        for (size_t i = 0; i + 1 < n; ++i) {
            // card i ends where cards 0..i come nearest their shares of every card's bytes, fixed included
            want += sh.of[i] * (double) total;
            fixed_upto += fixed(i);
            int best = cut.first[i];
            double best_off = -1;
            for (int b = cut.first[i]; b <= L; ++b) {
                const double off = std::fabs((double) (fixed_upto + below[(size_t) b]) - want);
                if (best_off < 0 || off < best_off) {
                    best_off = off;
                    best = b;
                }
            }
            if (best == cut.first[i]) return nothing(i);
            if (best == L) return nothing(i + 1);
            cut.first[i + 1] = best;
        }
        // the share's cut, the same one two cards already used. When a card's part does not fit, take the nearest cut
        // that does. gpu-share asked for its own division: a part that does not fit stays refused.
        if (sh.from != "gpu-share") {
            bool fits_now = true;
            for (size_t i = 0; i < n && fits_now; ++i) {
                const int e = i + 1 < n ? cut.first[i + 1] : L;
                if (fixed(i) + below[(size_t) e] - below[(size_t) cut.first[i]] > room(i)) fits_now = false;
            }
            if (!fits_now) {
                std::vector<uint64_t> fx(n), rm(n);
                for (size_t i = 0; i < n; ++i) {
                    fx[i] = fixed(i);
                    rm[i] = room(i);
                }
                std::vector<int> moved = cut.first;
                if (nearest_fit(L, n, below, fx, rm, cut.first, moved)) cut.first = std::move(moved);
            }
        }
    }
    // the bytes of card i under `first`, with `bel` the prefix sums of its layers' bytes and `fix` its fixed bytes
    auto part = [&](const std::vector<int>& first, size_t i, const std::vector<uint64_t>& bel, uint64_t fix) {
        const int e = i + 1 < n ? first[i + 1] : L;
        return fix + bel[(size_t) e] - bel[(size_t) first[i]];
    };
    // A card over its room on its full bytes may still fit on its floor, when its experts may spill to RAM. The floor
    // test takes the cut chosen above; when it does not fit, the nearest cut whose floors fit, as above.
    std::vector<uint64_t> fbelow, ffix;
    // the time rule's sizes (--split-pipeline), set in the floor block; the parts below use them (equal to the load's when unset)
    std::vector<uint64_t> tbelow, tfbelow, tfixed, tffix;
    bool over = false;
    for (size_t i = 0; i < n; ++i) over = over || part(cut.first, i, below, fixed(i)) > room(i);
    // --split-pipeline (full_cost > 0): the time rule chooses the cut, also when the byte cut fits on full bytes
    const bool timed = s.full_cost > 0 && n == 2 && c.diag_cut == 0 && sh.from != "gpu-share";
    if (timed && s.floor.empty())
        basalt::log::info("basalt", "split: pipeline cut choice: skipped, no floors (byte cut %d)", cut.first[1]);
    if ((over || timed) && !s.floor.empty()) {
        if (s.floor.size() != (size_t) L) {
            cut.error = "gpu-mode split: " + std::to_string(s.floor.size()) + " floors for " + std::to_string(L) + " layers";
            return cut;
        }
        fbelow.assign((size_t) L + 1, 0);
        for (int l = 0; l < L; ++l) fbelow[(size_t) l + 1] = fbelow[(size_t) l] + s.floor[(size_t) l];
        for (size_t i = 0; i < n; ++i) ffix.push_back(fixed(i) + (i < s.floor_fixed.size() ? s.floor_fixed[i] : 0));
        auto floor_fits = [&](const std::vector<int>& first) {
            for (size_t i = 0; i < n; ++i)
                if (part(first, i, fbelow, ffix[i]) > room(i)) return false;
            return true;
        };
        // the time rule's bytes: with --split-pipeline's one-session sizes when the spec gives them (the minimum the load runs),
        // else the load's. The byte rule and the refusals above keep the load's.
        const bool one = timed && !s.bytes_one.empty();
        tbelow = below;
        tfbelow = fbelow;
        tfixed.assign(n, 0);
        for (size_t i = 0; i < n; ++i) tfixed[i] = fixed(i);
        tffix = ffix;
        if (one) {
            if (s.bytes_one.size() != (size_t) L || (!s.floor_one.empty() && s.floor_one.size() != (size_t) L) ||
                (!s.fixed_one.empty() && s.fixed_one.size() != n)) {
                cut.error = "gpu-mode split: one-session sizes do not match " + std::to_string(L) + " layers and " + std::to_string(n) + " cards";
                return cut;
            }
            tbelow.assign((size_t) L + 1, 0);
            for (int l = 0; l < L; ++l) tbelow[(size_t) l + 1] = tbelow[(size_t) l] + s.bytes_one[(size_t) l];
            if (!s.floor_one.empty()) {
                tfbelow.assign((size_t) L + 1, 0);
                for (int l = 0; l < L; ++l) tfbelow[(size_t) l + 1] = tfbelow[(size_t) l] + s.floor_one[(size_t) l];
            }
            if (!s.fixed_one.empty())
                for (size_t i = 0; i < n; ++i) tfixed[i] = s.fixed_one[i];
            for (size_t i = 0; i < n; ++i) tffix[i] = tfixed[i] + (i < s.floor_fixed.size() ? s.floor_fixed[i] : 0);
        }
        // every card fits on its full bytes: no expert spills to RAM
        auto full_fits = [&](const std::vector<int>& first) {
            for (size_t i = 0; i < n; ++i)
                if (part(first, i, tbelow, tfixed[i]) > room(i)) return false;
            return true;
        };
        // the time rule's floor test: a card staged for its floor only when it is over room on full bytes (a card that fits
        // on full bytes spills nothing, so its staging is not needed)
        auto staged_floor_fits = [&](const std::vector<int>& first) {
            for (size_t i = 0; i < n; ++i) {
                if (part(first, i, tbelow, tfixed[i]) <= room(i)) continue;
                if (part(first, i, tfbelow, tffix[i]) > room(i)) return false;
            }
            return true;
        };
        bool timed_pick = false;
        if (timed) {
            if (s.visits.size() != (size_t) L || s.full_visits.size() != (size_t) L) {
                cut.error = "gpu-mode split: " + std::to_string(s.visits.size()) + " visits for " + std::to_string(L) + " layers";
                return cut;
            }
            // a layer's work: its visits, a full-attention visit counting full_cost more
            auto work = [&](int a, int e) {
                double w = 0;
                for (int l = a; l < e; ++l) w += s.visits[(size_t) l] + s.full_cost * s.full_visits[(size_t) l];
                return w;
            };
            const int b0 = cut.first[1];
            // the cut whose busier card has the least work among the cuts that fit (`full`: on full bytes, else by floor).
            // A tie goes to the cut nearest the byte rule's cut. Returns -1 when no cut fits.
            auto pick = [&](bool full) {
                int best = -1;
                double best_w = 0;
                for (int x = 1; x < L; ++x) {
                    if (!(full ? full_fits({0, x}) : staged_floor_fits({0, x}))) continue;
                    const double w = std::max(work(0, x), work(x, L));
                    if (best < 0 || w < best_w || (w == best_w && std::abs(x - b0) < std::abs(best - b0))) {
                        best = x;
                        best_w = w;
                    }
                }
                return best;
            };
            // tier 1: the cuts where no card spills. Tier 2, only when tier 1 is empty: the cuts whose floors fit (they spill).
            const int tier1 = pick(true);
            const int tier = tier1 > 0 ? 1 : 2;
            const int best = tier1 > 0 ? tier1 : pick(false);
            // one line per load: each cut's fit (F full bytes, f floor only, - neither) and its work, then the cards' room and fixed
            std::string cands, cards;
            char buf[96];
            for (int x = 1; x < L; ++x) {
                const char* flag = full_fits({0, x}) ? "F" : staged_floor_fits({0, x}) ? "f" : "-";
                std::snprintf(buf, sizeof buf, " %d:%s", x, flag);
                cands += buf;
                if (flag[0] != '-') {
                    std::snprintf(buf, sizeof buf, " %.0f:%.0f", work(0, x), work(x, L));
                    cands += buf;
                }
            }
            for (size_t i = 0; i < n; ++i) {
                std::snprintf(buf, sizeof buf, " card%zu room %.0f MiB fixed %.0f MiB;", i, (double) room(i) / 1048576.0,
                              (double) tfixed[i] / 1048576.0);
                cards += buf;
            }
            basalt::log::info("basalt", "split: pipeline cut choice%s: byte cut %d, tier %d, pipeline cut %d, candidates%s;%s",
                              one ? " (one session)" : "", b0, best > 0 ? tier : 0, best > 0 ? best : b0, cands.c_str(), cards.c_str());
            if (best > 0) {
                if (best != b0)
                    basalt::log::info("basalt", "split: pipeline cut %d (work %.1f:%.1f, tier %d) instead of %d", best, work(0, best),
                                      work(best, L), tier, b0);
                cut.first[1] = best;
                timed_pick = true;
            }
        } else if (over && n == 2 && c.diag_cut == 0 && sh.from != "gpu-share" && floor_fits(cut.first)) {
            // The cut b is compared with its neighbours b - 1 and b + 1, when they fit by floor. Each cut counts the bytes
            // over room on both cards, on their full bytes; the least total wins. On a tie, the cut with less over the
            // second card wins, so the overflow falls on the first card (the user lists it first).
            const int b = cut.first[1];
            auto over_of = [&](int x, size_t i) {
                const uint64_t need = i == 0 ? fixed(0) + below[(size_t) x] : fixed(1) + below[(size_t) L] - below[(size_t) x];
                return need > room(i) ? need - room(i) : (uint64_t) 0;
            };
            int best = b;
            uint64_t best_total = over_of(b, 0) + over_of(b, 1), best_over1 = over_of(b, 1);
            for (int x : {b - 1, b + 1}) {
                if (x < 1 || x >= L || !floor_fits({0, x})) continue;
                const uint64_t total = over_of(x, 0) + over_of(x, 1), over1 = over_of(x, 1);
                if (total < best_total || (total == best_total && over1 < best_over1)) {
                    best = x;
                    best_total = total;
                    best_over1 = over1;
                }
            }
            cut.first[1] = best;
        }
        if (!timed_pick && over && !floor_fits(cut.first) && c.diag_cut == 0 && sh.from != "gpu-share") {
            std::vector<uint64_t> rm(n);
            for (size_t i = 0; i < n; ++i) rm[i] = room(i);
            std::vector<int> moved = cut.first;
            if (nearest_fit(L, n, fbelow, ffix, rm, cut.first, moved)) cut.first = std::move(moved);
        }
    }
    // the parts as the time rule sized them (one session's bytes when given; the load's otherwise, as the byte rule)
    if (tbelow.empty()) {
        tbelow = below;
        tfbelow = fbelow;
        tfixed.resize(n);
        for (size_t i = 0; i < n; ++i) tfixed[i] = fixed(i);
        tffix = ffix;
    }
    for (size_t i = 0; i < n; ++i) cut.need.push_back(part(cut.first, i, tbelow, tfixed[i]));
    cut.spills.assign(n, 0);
    for (size_t i = 0; i < n; ++i)
        if (cut.need[i] > room(i)) {
            if (!tfbelow.empty() && part(cut.first, i, tfbelow, tffix[i]) <= room(i)) {
                cut.spills[i] = 1;
                continue;
            }
            // with floors, the part is refused when its floor does not fit: the refusal prints that floor
            const uint64_t need = tfbelow.empty() ? cut.need[i] : part(cut.first, i, tfbelow, tffix[i]);
            cut.error = "gpu-mode split: " + c.cards[i].label + " takes " + cut_layers(cut, i, L) +
                        (c.diag_cut > 0 ? " at --diag-gpu-cut " + std::to_string(c.diag_cut) : " at share " + share_text(sh.of[i])) +
                        " and needs " + (fbelow.empty() ? "" : "at least ") + gib(need) + ", " + gib(room(i)) +
                        " free; lower its gpu-share, max-context or parallel";
            return cut;
        }
    return cut;
}

std::vector<int> deal_experts(const std::vector<uint64_t>& bytes, const std::vector<uint64_t>& room,
                              const std::vector<double>& shares) {
    std::vector<int> owner(bytes.size(), -1);
    const size_t n = room.size();
    std::vector<uint64_t> used(n, 0);
    std::vector<int64_t> taken(n, 0);
    std::vector<bool> open(n, true);
    for (size_t i = 0; i < bytes.size(); ++i) {
        // the least loaded open peer for its share takes it; one it no longer fits closes, and the next is asked
        for (;;) {
            int best = -1;
            double best_load = 0;
            for (size_t t = 0; t < n; ++t) {
                if (!open[t]) continue;
                const double share = t < shares.size() && shares[t] > 0 ? shares[t] : 1.0 / (double) n;
                const double load = (double) taken[t] / share;
                if (best < 0 || load < best_load) {
                    best = (int) t;
                    best_load = load;
                }
            }
            if (best < 0) return owner;
            const size_t b = (size_t) best;
            if (used[b] + bytes[i] > room[b]) {
                open[b] = false;
                continue;
            }
            owner[i] = best;
            used[b] += bytes[i];
            ++taken[b];
            break;
        }
    }
    return owner;
}

std::string peer_holds_nothing(const GpuCards& c, size_t card, const std::string& why) {
    const std::string label = card < c.cards.size() ? c.cards[card].label : "GPU " + std::to_string(card);
    return "gpu-mode peer: " + label + " would hold nothing: " + why +
           (c.cards.size() == 2 ? "; use gpu " + std::to_string(c.cards[0].index) : std::string("; leave it out of gpu"));
}

std::vector<int> stage_cuts(const GpuCards& c, int n_layers, int lo) {
    const size_t n = c.cards.size();
    std::vector<int> first(n, 0);
    if (n < 2) return first;
    const Shares sh = shares_for(c, ShareUse::Stages);
    double cum = 0;
    for (size_t i = 1; i < n; ++i) {
        cum += sh.of[i - 1];
        const int floor = std::max(first[i - 1] + 1, i == 1 ? std::max(lo, 1) : 0);
        const int ceil = n_layers - (int) (n - i);
        first[i] = std::clamp((int) std::lround(cum * (double) n_layers), floor, std::max(floor, ceil));
    }
    return first;
}

std::string gpu_start_line(const GpuCards& c) {
    if (c.cards.empty()) return "gpus: none";
    if (c.cards.size() == 1) return "gpus: " + card_name(c.cards[0]);
    const char* mode = mode_name(c.mode);
    Shares sh;
    if (c.mode == program::GpuMode::Peer) sh = shares_for(c, ShareUse::Stages);
    else if (c.mode == program::GpuMode::Split) sh = shares_for(c, ShareUse::Split);
    else if (!c.given.empty()) sh = shares_for(c, ShareUse::Split);
    else sh = {std::vector<double>(c.cards.size(), 1.0 / (double) c.cards.size()), "equal"};
    std::string line = std::string("gpus: ") + mode;
    for (size_t i = 0; i < c.cards.size(); ++i)
        line += "; " + card_name(c.cards[i]) + (i == 0 ? " main" : std::string(" ") + mode) + ", share " + share_text(sh.of[i]);
    return line + " (" + sh.from + ")";
}

std::string gpu_parts_line(const GpuCards& c, const std::vector<std::string>& parts) {
    std::string line;
    for (size_t i = 0; i < c.cards.size() && i < parts.size(); ++i)
        if (!parts[i].empty())
            line += (line.empty() ? "gpus: " : "; ") + (c.cards[i].info.name.empty() ? std::string("GPU") : c.cards[i].info.name) + " " +
                    parts[i];
    return line;
}

}  // namespace basalt::model
