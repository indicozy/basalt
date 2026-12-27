// src/program/serve/console_stats.hpp - what the server's console shows per slot and of the experts, once it asks
// (`STATS`): each slot's decode windows, its drafts by position and the expert lookups of its windows, and the
// expert map's sample.  Counted on the host from figures the windows already have; written at most twice a second
// while windows run, and when a request ends.
//
//   XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> <accepted>/<offered>,... <peer>
//       the counts of the engine run of a request in that slot (the current one, or the last), from its start; the
//       accepted field has one entry per draft position (1, 2, ...) up to the last one offered, or "-" before any
//       draft; `peer` is the part of `offloaded` that a second card held
//   XMAP <kind> <total> <homes> <routed>,...
//       the map's 576 cells (fewer for fewer pairs; core/expert_map.hpp): kind "experts": each cell a slice of the
//       `total` (layer, expert) pairs, `homes` one digit per cell (core::ExpertHome, the slowest tier serving over a
//       quarter of its lookups), `routed` its lookups since the last XMAP line; kind "weights" (a dense model): each
//       cell a slice of the `total` bytes of the layers' weights, its home where most of them live, `routed` all 0
//   XEXP <layers> <experts> <homes> <cards> <counts>
//       the experts' grid, one entry per (layer, expert) pair, layer-major: `homes` one digit per pair (core::ExpertHome)
//       or "=" when the digits equal the last XEXP line's; `cards` one digit per pair, the index of the card that computes
//       it in the order of INFO cards= (a card past the 10th, or none, and RAM or file: ".") or "=" when unchanged;
//       `counts` the lookups since the last XEXP line, comma separated, a zero written as nothing, "-" when all are zero.
//       Sent only after `XEXP 1` (the server asks, and `XEXP 0` stops it: the server asks only while its expert view is
//       open), and only with `expert_grid=1` on the engine's INFO line. The first line after `XEXP 1` (grid_reset) sends
//       the digits in full.
//
// The expert counts are those of DONE: `lookups` the main card or the CPU served, `hits` the main card's share of
// them, `offloaded` what a bus copy or another card served (`peer` the second card's share of it, the rest crossed a
// bus), `files` the lookups read from the pack file.  A window
// several slots share (a batch round) counts its lookups for each of them.
#pragma once

#include "basalt/core/expert_map.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// The model's expert counts so far (ModelSession::ExpertCounts' fields).
struct LookupCounts {
    int64_t hits = 0, lookups = 0, offloaded = 0, files = 0, peer = 0;
};

struct SlotTally {
    static constexpr int kPositions = 64 - 1;   // a lookup window can hold 64 rows including the anchor
    int64_t windows = 0, tokens = 0;
    LookupCounts look;
    int64_t offered[kPositions] = {}, accepted[kPositions] = {};
    int positions = 0;   ///< draft positions offered so far
    bool changed = false;   ///< moved since its last XSLOT line
};

class ConsoleStats {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kEverySeconds = 0.5;

    bool on = false;

    /// A request's engine run starts in `slot`: its counts start from zero.
    void start(int slot) {
        if (slot < 0) slot = 0;
        SlotTally& t = at(slot);
        t = SlotTally{};
        t.changed = true;
    }
    /// One decode window of `slot`: `offered` drafts, the first `accepted` of them kept, `tokens` sent.
    void window(int slot, int offered, int accepted, int tokens) {
        if (slot < 0) slot = 0;
        SlotTally& t = at(slot);
        ++t.windows;
        t.tokens += tokens;
        if (offered > SlotTally::kPositions) offered = SlotTally::kPositions;
        if (accepted > offered) accepted = offered;
        for (int j = 0; j < offered; ++j) ++t.offered[j];
        for (int j = 0; j < accepted; ++j) ++t.accepted[j];
        if (offered > t.positions) t.positions = offered;
        t.changed = true;
        if (!in_round(slot)) round_.push_back(slot);
    }
    /// A window or round starts: the counts its lookups are measured from.
    void lookups_begin(const LookupCounts& c) {
        look0_ = c;
        round_.clear();
    }
    /// It ended: the lookups since lookups_begin go to every slot that had a window in it.
    void lookups_end(const LookupCounts& c) {
        const LookupCounts d{c.hits - look0_.hits, c.lookups - look0_.lookups, c.offloaded - look0_.offloaded,
                             c.files - look0_.files, c.peer - look0_.peer};
        for (const int b : round_) {
            LookupCounts& l = at(b).look;
            l.hits += d.hits;
            l.lookups += d.lookups;
            l.offloaded += d.offloaded;
            l.files += d.files;
            l.peer += d.peer;
        }
        round_.clear();
        look0_ = c;
    }
    /// Whether the lines are due now (half a second since the last ones), or `force`d.
    bool due(Clock::time_point now, bool force) {
        if (!on) return false;
        if (!force && std::chrono::duration<double>(now - last_).count() < kEverySeconds) return false;
        last_ = now;
        return true;
    }
    /// The XSLOT lines of the slots whose counts moved since the last call.
    std::string slot_lines() {
        std::string out;
        for (size_t b = 0; b < tally_.size(); ++b) {
            if (!tally_[b].changed) continue;
            tally_[b].changed = false;
            out += slot_line((int) b);
        }
        return out;
    }
    std::string slot_line(int slot) const {
        const SlotTally& t = tally_[(size_t) slot];
        std::string s = "XSLOT " + std::to_string(slot) + " " + std::to_string(t.windows) + " " + std::to_string(t.tokens) +
                        " " + std::to_string(t.look.hits) + " " + std::to_string(t.look.lookups) + " " +
                        std::to_string(t.look.offloaded) + " " + std::to_string(t.look.files) + " ";
        if (t.positions == 0) s += "-";
        for (int j = 0; j < t.positions; ++j)
            s += (j ? "," : "") + std::to_string(t.accepted[j]) + "/" + std::to_string(t.offered[j]);
        return s + " " + std::to_string(t.look.peer) + "\n";
    }
    /// The XEXP line of one take (see the header), or "" when the grid does not fit its layer and expert counts.
    /// `card_digit`: each card's CUDA ordinal to its digit (its index in card_facts(), as stats_tick builds it).
    std::string grid_line(const core::ExpertGrid& g, const std::map<int, int>& card_digit) {
        const size_t pairs = g.home.size();
        if (g.n_expert <= 0 || pairs == 0 || pairs % (size_t) g.n_expert != 0) return {};
        if (!g.lookups.empty() && g.lookups.size() != pairs) return {};
        std::string homes;
        homes.reserve(pairs);
        for (const uint8_t h : g.home) homes += (char) ('0' + std::min<int>(h, 3));
        std::string counts;
        bool any = false;
        for (size_t p = 0; p < pairs; ++p) {
            const uint32_t n = p < g.lookups.size() ? g.lookups[p] : 0u;
            if (p) counts += ',';
            if (n) counts += std::to_string(n), any = true;
        }
        std::string cards;
        cards.reserve(pairs);
        for (size_t p = 0; p < pairs; ++p) {
            const auto d = p < g.card.size() ? card_digit.find((int) g.card[p]) : card_digit.end();
            cards += d != card_digit.end() && d->second >= 0 && d->second <= 9 ? (char) ('0' + d->second) : '.';
        }
        const std::string layers = std::to_string(pairs / (size_t) g.n_expert);
        const std::string experts = std::to_string(g.n_expert);
        std::string out = "XEXP " + layers + " " + experts + " " + (homes == grid_homes_ ? std::string("=") : homes) + " " +
                          (cards == grid_cards_ ? std::string("=") : cards) + " " + (any ? counts : std::string("-")) + "\n";
        grid_homes_ = homes;
        grid_cards_ = cards;
        return out;
    }
    /// The next grid line sends its digits in full (the view was just opened).
    void grid_reset() { grid_homes_.clear(); grid_cards_.clear(); }

    const SlotTally* slot(int b) const { return b >= 0 && (size_t) b < tally_.size() ? &tally_[(size_t) b] : nullptr; }

    /// `kind`: "experts" (total pairs) or "weights" (total bytes of a dense model's layers).
    static std::string map_line(const char* kind, int64_t total, const std::vector<uint8_t>& homes, const std::vector<uint32_t>& routed) {
        std::string s = std::string("XMAP ") + kind + " " + std::to_string(total) + " ";
        for (const uint8_t h : homes) s += (char) ('0' + (h > 9 ? 9 : h));
        s += " ";
        for (size_t i = 0; i < routed.size(); ++i) s += (i ? "," : "") + std::to_string(routed[i]);
        return s + "\n";
    }

private:
    SlotTally& at(int slot) {
        if (slot < 0) slot = 0;
        if ((size_t) slot >= tally_.size()) tally_.resize((size_t) slot + 1);
        return tally_[(size_t) slot];
    }
    bool in_round(int slot) const {
        for (const int b : round_) if (b == slot) return true;
        return false;
    }
    std::vector<SlotTally> tally_;
    std::vector<int> round_;
    LookupCounts look0_;
    Clock::time_point last_{};
    std::string grid_homes_;   ///< the last XEXP line's digits
    std::string grid_cards_;   ///< the last XEXP line's card digits
};

}  // namespace basalt::program::serve
