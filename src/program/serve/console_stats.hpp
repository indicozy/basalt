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
//       the digits in full.  `counts` are the lookups since the last XMAP (every due tick folds the reads in between).
//   XHOT <layers> <experts> <pairs>
//       one read's non-zero pairs (sent after `XEXP 2`, on the engine's `expert_grid=2`): comma separated, each `<gap>`
//       or `<gap>:<count>` (count omitted when 1); gap = index - the previous index (the first from -1). A read with no
//       lookups sends no line, a silent read (the first after XEXP 2, or after more than 100 ms without one) none either.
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
#include <cstdio>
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
    static constexpr double kLiveGapSeconds = 0.005;    ///< a live tick reads no sooner than this after the last read
    static constexpr double kSilentGapSeconds = 0.100;  ///< a read after a longer gap (or the first) is silent
    static constexpr uint32_t kMaxCount = 1u << 31;     ///< a count above this is a failed buffer read: it drops out

    /// What one tick reads: none; silent (counts only, into the accumulator); live (counts, and XHOT when `hot`);
    /// due (counts with homes and cards, XMAP and XEXP fold the accumulator, XHOT when `hot`).
    enum class Read { none, silent, live, due };
    struct Plan {
        Read read = Read::none;
        bool hot = false;
    };

    bool on = false;

    ConsoleStats() { out_.reserve(kOutBytes); }   ///< the tick's output: reserved once, reused every tick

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
    /// Whether the lines are due now (half a second since the last ones), or `force`d. Call it once a tick: it moves
    /// the half-second clock.
    bool due(Clock::time_point now, bool force) {
        if (!on) return false;
        if (!force && std::chrono::duration<double>(now - last_).count() < kEverySeconds) return false;
        last_ = now;
        return true;
    }
    /// This tick's read, given `due()` and whether the live lines are on (XEXP 2 and the engine can show them). Call it
    /// once a tick, after due(). A non-due tick reads only while `live`, and not within kLiveGapSeconds of the last read.
    Plan plan(Clock::time_point now, bool due_now, bool live) {
        if (!live) fresh_ = true;   // the first live read after a turn-on is silent
        const bool have = have_read_;
        const double gap = have ? std::chrono::duration<double>(now - last_read_).count() : 0.0;
        const bool quiet = !have || fresh_ || gap > kSilentGapSeconds;
        Plan p;
        if (due_now) p.read = Read::due;
        else if (!live || (have && gap < kLiveGapSeconds)) return p;
        else p.read = quiet ? Read::silent : Read::live;
        p.hot = live && !quiet;
        last_read_ = now;
        have_read_ = true;
        if (live) fresh_ = false;
        return p;
    }
    /// One read's counts (per pair, layer-major) into the accumulator: a count above kMaxCount drops out, sums saturate.
    /// A change of pair count starts it again from zero.
    void add(const std::vector<uint32_t>& counts) {
        if (acc_.size() != counts.size()) acc_.assign(counts.size(), 0u);
        for (size_t i = 0; i < counts.size(); ++i) {
            const uint32_t n = counts[i] > kMaxCount ? 0u : counts[i];
            const uint32_t sum = acc_[i] + n;
            acc_[i] = sum < acc_[i] ? UINT32_MAX : sum;
        }
    }
    /// The lookups since the last due tick (XMAP and XEXP read it, then clear_acc()).
    const std::vector<uint32_t>& acc() const { return acc_; }
    void clear_acc() { std::fill(acc_.begin(), acc_.end(), 0u); }
    /// The tick's output buffer, emptied (its capacity is kept).
    std::string& begin_tick() { out_.clear(); return out_; }
    /// The XHOT line of one read onto `out` (see the header); nothing when no pair is non-zero.
    static void append_hot(std::string& out, const std::vector<uint32_t>& counts, int n_expert) {
        if (n_expert <= 0 || counts.empty() || counts.size() % (size_t) n_expert != 0) return;
        size_t first = 0;
        while (first < counts.size() && counts[first] == 0) ++first;
        if (first == counts.size()) return;
        out += "XHOT ";
        append_uint(out, counts.size() / (size_t) n_expert);
        out += ' ';
        append_uint(out, (uint64_t) n_expert);
        out += ' ';
        int64_t prev = -1;
        for (size_t i = first, shown = 0; i < counts.size(); ++i) {
            if (!counts[i]) continue;
            if (shown++) out += ',';
            append_uint(out, (uint64_t) ((int64_t) i - prev));
            if (counts[i] != 1) { out += ':'; append_uint(out, counts[i]); }
            prev = (int64_t) i;
        }
        out += '\n';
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
    /// The XEXP line of one due tick (see the header), or "" when the grid does not fit its layer and expert counts.
    /// `g` is that tick's read (homes and cards); `counts` the accumulator. `card_digit`: each card's CUDA ordinal to its
    /// digit (its index in card_facts(), as stats_tick builds it).
    std::string grid_line(const core::ExpertGrid& g, const std::vector<uint32_t>& counts, const std::map<int, int>& card_digit) {
        const size_t pairs = g.home.size();
        if (g.n_expert <= 0 || pairs == 0 || pairs % (size_t) g.n_expert != 0) return {};
        if (!counts.empty() && counts.size() != pairs) return {};
        std::string homes;
        homes.reserve(pairs);
        for (const uint8_t h : g.home) homes += (char) ('0' + std::min<int>(h, 3));
        std::string text;
        bool any = false;
        for (size_t p = 0; p < pairs; ++p) {
            const uint32_t n = p < counts.size() ? counts[p] : 0u;
            if (p) text += ',';
            if (n) text += std::to_string(n), any = true;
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
                          (cards == grid_cards_ ? std::string("=") : cards) + " " + (any ? text : std::string("-")) + "\n";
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
    static constexpr size_t kOutBytes = 256 * 1024;   ///< a tick's output at the largest grid (40 x 256 pairs)
    static void append_uint(std::string& out, uint64_t v) {
        char buf[24];
        const int n = std::snprintf(buf, sizeof buf, "%llu", (unsigned long long) v);
        out.append(buf, (size_t) n);
    }
    std::vector<SlotTally> tally_;
    std::vector<int> round_;
    std::vector<uint32_t> acc_;   ///< the reads' counts since the last due tick, per pair
    std::string out_;             ///< the tick's output, reused
    bool have_read_ = false;      ///< a read has happened (last_read_ is set)
    bool fresh_ = true;           ///< the next live read is silent (live was off, or nothing read yet)
    Clock::time_point last_read_{};
    LookupCounts look0_;
    Clock::time_point last_{};
    std::string grid_homes_;   ///< the last XEXP line's digits
    std::string grid_cards_;   ///< the last XEXP line's card digits
};

}  // namespace basalt::program::serve
