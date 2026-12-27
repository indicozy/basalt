// tests/program/console_stats_test.cpp - the console's per-slot counts (console_stats.hpp) and the expert map's sample
// (core/expert_map.hpp): windows and drafts by position per slot, a round's lookups to every slot in it, a request's
// start from zero, the lines' text; the sample's spread, determinism and counting.
#include "console_stats.hpp"
#include "basalt/core/expert_map.hpp"

#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

void slot_counts() {
    ConsoleStats s;
    s.on = true;
    // a solo window of slot 0: 3 drafts, 2 kept, 3 tokens sent; its lookups are its own
    s.lookups_begin({0, 0, 0, 0, 0});
    s.window(0, 3, 2, 3);
    s.lookups_end({8, 10, 2, 1, 1});
    // a round of slots 0 and 2: both get its lookups
    s.lookups_begin({8, 10, 2, 1, 1});
    s.window(0, 2, 2, 3);
    s.window(2, 1, 0, 1);
    s.lookups_end({14, 20, 5, 1, 4});
    const SlotTally* a = s.slot(0);
    const SlotTally* c = s.slot(2);
    CHECK(a && c && s.slot(1) && s.slot(1)->windows == 0);
    CHECK(a->windows == 2 && a->tokens == 6 && a->positions == 3);
    CHECK(a->offered[0] == 2 && a->offered[1] == 2 && a->offered[2] == 1);
    CHECK(a->accepted[0] == 2 && a->accepted[1] == 2 && a->accepted[2] == 0);
    CHECK(a->look.hits == 14 && a->look.lookups == 20 && a->look.offloaded == 5 && a->look.files == 1 && a->look.peer == 4);
    CHECK(c->look.hits == 6 && c->look.lookups == 10 && c->look.offloaded == 3 && c->look.peer == 3 && c->windows == 1);
    CHECK(s.slot_line(0) == "XSLOT 0 2 6 14 20 5 1 2/2,2/2,0/1 4\n");
    CHECK(s.slot_line(2) == "XSLOT 2 1 1 6 10 3 0 0/1 3\n");
    // the lines of the slots that moved, once
    const std::string lines = s.slot_lines();
    CHECK(lines == s.slot_line(0) + s.slot_line(1) + s.slot_line(2) || lines == s.slot_line(0) + s.slot_line(2));
    CHECK(s.slot_lines().empty());
    // a request starts in slot 0: from zero, and its line goes out
    s.start(0);
    CHECK(s.slot(0)->windows == 0 && s.slot(0)->positions == 0);
    CHECK(s.slot_lines() == "XSLOT 0 0 0 0 0 0 0 - 0\n");
    // accepted never above offered, positions past the table clipped
    s.window(0, 70, 80, 71);
    CHECK(s.slot(0)->positions == SlotTally::kPositions && s.slot(0)->accepted[SlotTally::kPositions - 1] == 1);
    // A shorter window adds to the first 15 positions without losing the rest of a wide lookup.
    for (int offered : {31, 63}) {
        s.start(0);
        s.window(0, offered, offered - 1, offered);
        s.window(0, 15, 15, 16);
        CHECK(s.slot(0)->positions == offered);
        std::string counts;
        for (int j = 0; j < offered - 1; ++j) counts += j < 15 ? "2/2," : "1/1,";
        CHECK(s.slot_line(0).find(counts + "0/1") != std::string::npos);
    }
    // a window outside any round adds no lookups
    s.window(1, 0, 0, 1);
    CHECK(s.slot(1)->look.lookups == 0);
}

void timing() {
    ConsoleStats s;
    const auto t0 = ConsoleStats::Clock::now();
    CHECK(!s.due(t0, true));   // off until STATS
    s.on = true;
    CHECK(s.due(t0, false));
    CHECK(!s.due(t0 + std::chrono::milliseconds(100), false));
    CHECK(s.due(t0 + std::chrono::milliseconds(100), true));
    CHECK(s.due(t0 + std::chrono::milliseconds(700), false));
}

void map_line() {
    CHECK(ConsoleStats::map_line("experts", 20480, {0, 1, 2, 3}, {5, 0, 1, 2}) == "XMAP experts 20480 0123 5,0,1,2\n");
    CHECK(ConsoleStats::map_line("weights", 900, {0, 1}, {0, 0}) == "XMAP weights 900 01 0,0\n");
}

void clusters() {
    using basalt::core::ExpertHome;
    using basalt::core::expert_map_begin;
    using basalt::core::expert_map_cells;
    // 576 cells over every pair, one per pair when fewer; cell c holds [floor(c T / cells), floor((c + 1) T / cells))
    CHECK(expert_map_cells(10240) == 576 && expert_map_cells(24576) == 576 && expert_map_cells(576) == 576);
    CHECK(expert_map_cells(24) == 24 && expert_map_cells(1) == 1 && expert_map_cells(0) == 0);
    CHECK(expert_map_begin(10240, 0) == 0 && expert_map_begin(10240, 1) == 17 && expert_map_begin(10240, 2) == 35);
    CHECK(expert_map_begin(10240, 576) == 10240 && expert_map_begin(24, 7) == 7);

    basalt::core::ExpertMapTally t;
    t.note(0, 16);   // before open: nothing
    CHECK(!t.is_open());
    t.open(40, 256);
    CHECK(t.total() == 10240);
    t.note(0, 16);
    t.note(0, 17);   // pairs 16 and 17: cell 0 holds [0, 17), cell 1 [17, 35)
    t.note(0, 31);
    t.note(0, 32);
    t.note(39, 255);
    std::vector<uint32_t> n;
    t.take(n);
    CHECK(n.size() == 10240 && n[16] == 1 && n[17] == 1 && n[31] == 1 && n[32] == 1 && n[10239] == 1);
    std::vector<uint8_t> h;
    std::vector<uint32_t> r;
    basalt::core::expert_map_build(std::vector<uint8_t>(10240, (uint8_t) ExpertHome::Vram), n, h, r);
    CHECK(h.size() == 576 && r.size() == 576);
    CHECK(r[0] == 1 && r[1] == 3 && r[2] == 0 && r[575] == 1);   // pair 16 | 17, 31, 32 | the last pair
    t.take(n);
    CHECK(n[17] == 0 && n[10239] == 0);   // counts start again

    // a cell's home: the slowest tier serving over a quarter of its lookups
    const uint8_t V = (uint8_t) ExpertHome::Vram, P = (uint8_t) ExpertHome::Peer, M = (uint8_t) ExpertHome::Ram,
                  F = (uint8_t) ExpertHome::File;
    {   // 4 pairs, one cell each: every pair in VRAM -> VRAM
        basalt::core::expert_map_build({V, V, V, V}, {5, 5, 5, 5}, h, r);
        CHECK(h.size() == 4 && h[0] == V && h[3] == V && r[1] == 5);
    }
    {   // 1152 pairs, two pairs a cell: cell 0 RAM serves 30% of its lookups -> RAM; cell 1 peer 40 + RAM 10 -> Peer
        std::vector<uint8_t> home(1152, V);
        std::vector<uint32_t> look(1152, 0);
        home[1] = M; look[0] = 70; look[1] = 30;
        home[2] = P; home[3] = M; look[2] = 40; look[3] = 10;
        basalt::core::expert_map_build(home, look, h, r);
        CHECK(h.size() == 576 && h[0] == M && r[0] == 100);
        CHECK(h[1] == P && r[1] == 50);   // 40 of 50 on the peer, 10 (20%) in RAM: RAM is not over a quarter
        look[0] = 76; look[1] = 24;      // 24% in RAM: still under a quarter
        basalt::core::expert_map_build(home, look, h, r);
        CHECK(h[0] == V);
        look[3] = 0; look[0] = 0; look[1] = 0; look[2] = 0;
        home[3] = F; look[3] = 1;        // one lookup of the file pair among nothing: all of the cell's lookups
        basalt::core::expert_map_build(home, look, h, r);
        CHECK(h[1] == F);
    }
    {   // an idle cell falls back to its experts' shares: 1 of 2 in RAM is over a quarter; 1 of 8 is not
        std::vector<uint8_t> home(576 * 8, V);
        home[0] = V; home[1] = M;          // cell 0: 1 RAM of 8 pairs
        for (int p = 8; p < 12; ++p) home[(size_t) p] = M;   // cell 1: 4 RAM of 8
        for (int p = 16; p < 24; ++p) home[(size_t) p] = (p < 20 ? V : F);   // cell 2: 4 VRAM, 4 file
        basalt::core::expert_map_build(home, {}, h, r);
        CHECK(h[0] == V && h[1] == M && h[2] == F);
        CHECK(r[0] == 0 && r[1] == 0);
    }
    {   // 1000 pairs: cell c is [floor(c * 1000 / 576), ...): cell 575 is [998, 1000)
        std::vector<uint8_t> home(1000, V);
        for (int p = 998; p < 1000; ++p) home[(size_t) p] = M;
        basalt::core::expert_map_build(home, {}, h, r);
        CHECK(h.size() == 576 && h[575] == M && h[574] == V && h[0] == V);
    }
}

void weight_slices() {
    using basalt::core::ExpertHome;
    std::vector<uint8_t> h;
    std::vector<uint32_t> r;
    // 3 layers of 1000, 1000, 1000 bytes, the last on a peer: cells of 3000 / 576 bytes
    basalt::core::weight_map_build({1000, 1000, 1000}, {0, 0, 1}, h, r);
    CHECK(h.size() == 576 && r.size() == 576);
    CHECK(h[0] == (uint8_t) ExpertHome::Vram && h[383] == (uint8_t) ExpertHome::Vram);   // byte 1998: still layer 1
    CHECK(h[575] == (uint8_t) ExpertHome::Peer && h[400] == (uint8_t) ExpertHome::Peer);
    for (const uint32_t n : r) CHECK(n == 0);
    // a cell over a boundary: most of its bytes decide, a tie goes to the slower tier
    basalt::core::weight_map_build({2, 2}, {0, 2}, h, r);   // 4 bytes: 4 cells of 1 byte each, none straddles
    CHECK(h.size() == 4 && h[1] == 0 && h[2] == 2);
    basalt::core::weight_map_build({1152, 576, 576}, {0, 0, 3}, h, r);   // cells of 4 bytes
    CHECK(h[0] == 0 && h[288] == 0 && h[287] == 0 && h[575] == 3);
    basalt::core::weight_map_build({3, 3}, {0, 2}, h, r);   // 6 bytes: 6 cells; no tie: cell 3 is the second layer's
    CHECK(h.size() == 6 && h[2] == 0 && h[3] == 2);
    basalt::core::weight_map_build({}, {}, h, r);
    CHECK(h.empty() && r.empty());
}

void grid_lines() {
    using basalt::core::ExpertGrid;
    ConsoleStats s;
    const std::map<int, int> cards = {{0, 0}, {1, 1}};   // CUDA 0 is the first card of INFO cards=, CUDA 1 the second
    ExpertGrid g;
    g.n_expert = 2;
    g.home = {0, 0, 2, 3};
    g.card = {0, 1, -1, -1};
    g.lookups = {0, 5, 0, 12};
    CHECK(s.grid_line(g, g.lookups, cards) == "XEXP 2 2 0023 01.. ,5,,12\n");
    CHECK(s.grid_line(g, g.lookups, cards) == "XEXP 2 2 = = ,5,,12\n");
    g.lookups = {0, 0, 0, 0};
    CHECK(s.grid_line(g, g.lookups, cards) == "XEXP 2 2 = = -\n");
    g.home = {0, 1, 2, 3};
    g.lookups = {1, 0, 0, 0};
    CHECK(s.grid_line(g, g.lookups, cards) == "XEXP 2 2 0123 = 1,,,\n");
    s.grid_reset();
    CHECK(s.grid_line(g, g.lookups, cards) == "XEXP 2 2 0123 01.. 1,,,\n");
    g.n_expert = 3;   // 4 pairs over 3 experts: the sizes disagree
    CHECK(s.grid_line(g, g.lookups, cards).empty());
    g.n_expert = 2;
    g.lookups = {1, 2, 3};   // lookups must match the pairs (or be empty)
    CHECK(s.grid_line(g, g.lookups, cards).empty());
    ExpertGrid none;
    CHECK(s.grid_line(none, {}, cards).empty());
    // the digit is the card's index in the map, not its ordinal; a card the map lacks writes "."
    ConsoleStats t;
    ExpertGrid h;
    h.n_expert = 2;
    h.home = {0, 0, 2, 3};
    h.card = {0, 1, -1, -1};
    CHECK(t.grid_line(h, {}, {{1, 0}, {0, 1}}) == "XEXP 2 2 0023 10.. -\n");
    h.card = {5, -1, -1, -1};
    CHECK(t.grid_line(h, {}, {{1, 0}, {0, 1}}) == "XEXP 2 2 = .... -\n");
}

void grid_routed_sum() {
    using basalt::core::ExpertGrid;
    ExpertGrid g;
    g.n_expert = 256;
    g.home.assign(40 * 256, (uint8_t) basalt::core::ExpertHome::Ram);
    g.lookups.assign(40 * 256, 0u);
    uint64_t sum = 0;
    for (size_t p = 0; p < g.lookups.size(); p += 7) {
        g.lookups[p] = (uint32_t) (p % 13 + 1);
        sum += g.lookups[p];
    }
    std::vector<uint8_t> h;
    std::vector<uint32_t> r;
    basalt::core::expert_map_build(g.home, g.lookups, h, r);
    uint64_t routed = 0;
    for (const uint32_t v : r) routed += v;
    CHECK(h.size() == 576 && routed == sum);
    CHECK(ConsoleStats().grid_line(g, g.lookups, {{0, 0}}).rfind("XEXP 40 256 ", 0) == 0);
}


using Read = ConsoleStats::Read;

std::vector<uint64_t> parse_hot(const std::string& text, size_t n) {   // the XHOT lines' counts per pair
    std::vector<uint64_t> sum(n, 0);
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        std::istringstream in(line);
        std::string tag, pairs;
        long layers = 0, experts = 0;
        in >> tag >> layers >> experts >> pairs;
        CHECK(tag == "XHOT");
        long idx = -1;
        std::istringstream items(pairs);
        std::string item;
        while (std::getline(items, item, ',')) {
            const size_t colon = item.find(':');
            idx += std::stol(item.substr(0, colon));
            sum[(size_t) idx] += colon == std::string::npos ? 1 : std::stoull(item.substr(colon + 1));
        }
    }
    return sum;
}

void hot_strings() {
    std::string o;
    ConsoleStats::append_hot(o, {0, 5, 0, 1}, 2);
    CHECK(o == "XHOT 2 2 2:5,2\n");
    o.clear();
    ConsoleStats::append_hot(o, {1, 0, 0, 0}, 2);
    CHECK(o == "XHOT 2 2 1\n");
    o.clear();
    ConsoleStats::append_hot(o, {0, 0, 0, 3}, 2);
    CHECK(o == "XHOT 2 2 4:3\n");
    o.clear();
    ConsoleStats::append_hot(o, {0, 0, 0, 0}, 2);
    CHECK(o.empty());
    ConsoleStats::append_hot(o, {1, 2, 3}, 2);   // not whole layers
    CHECK(o.empty());
}

void live_plan() {
    ConsoleStats s;
    const auto t0 = ConsoleStats::Clock::now();
    auto at = [&](int n) { return t0 + std::chrono::milliseconds(n); };
    CHECK(s.plan(at(0), false, false).read == Read::none);
    ConsoleStats::Plan p = s.plan(at(20), false, true);   // live turns on: the first read is silent
    CHECK(p.read == Read::silent && !p.hot);
    CHECK(s.plan(at(22), false, true).read == Read::none);   // within 5 ms of the last read
    p = s.plan(at(30), false, true);
    CHECK(p.read == Read::live && p.hot);
    p = s.plan(at(200), false, true);   // 170 ms gap
    CHECK(p.read == Read::silent && !p.hot);
    p = s.plan(at(210), false, true);
    CHECK(p.read == Read::live && p.hot);
    p = s.plan(at(300), true, true);   // due, 90 ms after the last read: not silent
    CHECK(p.read == Read::due && p.hot);
    CHECK(s.plan(at(400), false, false).read == Read::none);
    p = s.plan(at(410), false, true);   // turned on again after a gap: silent
    CHECK(p.read == Read::silent && !p.hot);
    p = s.plan(at(420), true, false);   // a due tick with live off: homes, no XHOT
    CHECK(p.read == Read::due && !p.hot);
    ConsoleStats a;
    a.add({5u, 0x80000001u});   // a count above 2^31 is a failed read: dropped
    CHECK(a.acc()[0] == 5 && a.acc()[1] == 0);
    a.add({1u, 1u});
    CHECK(a.acc()[0] == 6 && a.acc()[1] == 1);
}

struct SimRun {
    std::string xmap, hot;
    std::vector<uint64_t> silent, xexp;   // the silent reads' counts; the due ticks' accumulator sums
};

// 2 x 2 pairs, a tick every 10 ms for 2 s, the engine's tally read by each tick that reads it.
SimRun simulate(bool live) {
    const size_t n = 4;
    const std::vector<uint8_t> home = {0, 0, 2, 3};
    ConsoleStats s;
    s.on = true;
    const auto t0 = ConsoleStats::Clock::now();
    std::vector<uint32_t> tally(n, 0);
    SimRun r;
    r.silent.assign(n, 0);
    r.xexp.assign(n, 0);
    for (int t = 0; t <= 2000; t += 10) {
        for (size_t p = 0; p < n; ++p) tally[p] += ((t / 10) * 7 + (int) p * 3) % 5 == 0 ? 1u : 0u;
        if (t == 500) tally[3] += 2;
        const auto now = t0 + std::chrono::milliseconds(t);
        const bool due = s.due(now, false);
        const ConsoleStats::Plan p = s.plan(now, due, live);
        if (p.read == Read::none) continue;
        const std::vector<uint32_t> read = tally;
        std::fill(tally.begin(), tally.end(), 0u);
        s.add(read);
        if (!p.hot) for (size_t i = 0; i < n; ++i) r.silent[i] += read[i];
        if (p.hot) ConsoleStats::append_hot(r.hot, read, 2);
        if (p.read == Read::due) {
            std::vector<uint8_t> h;
            std::vector<uint32_t> routed;
            basalt::core::expert_map_build(home, s.acc(), h, routed);
            r.xmap += ConsoleStats::map_line("experts", (int64_t) n, h, routed);
            for (size_t i = 0; i < n; ++i) r.xexp[i] += s.acc()[i];
            s.clear_acc();
        }
    }
    return r;
}

void live_sums() {
    const SimRun off = simulate(false);
    const SimRun on = simulate(true);
    CHECK(off.hot.empty());
    CHECK(!on.hot.empty());
    CHECK(off.xmap == on.xmap);   // the XMAP text does not depend on the live lines
    CHECK(!on.xmap.empty());
    CHECK(on.xexp == off.xexp);
    const std::vector<uint64_t> hot = parse_hot(on.hot, 4);
    for (size_t i = 0; i < 4; ++i) CHECK(hot[i] + on.silent[i] == on.xexp[i]);   // XHOT plus silent reads = XEXP
    uint64_t total = 0;
    for (const uint64_t v : on.xexp) total += v;
    CHECK(total > 0 && on.xexp[3] >= 2);
}

}  // namespace

int main() {
    slot_counts();
    timing();
    map_line();
    clusters();
    weight_slices();
    grid_lines();
    grid_routed_sum();
    hot_strings();
    live_plan();
    live_sums();
    if (g_fail) return 1;
    std::printf("console_stats_test: ok\n");
    return 0;
}
