// tests/model/multi_gpu_test.cpp - the shared multi-GPU layer over fake card tables: the shares and their defaults, a split's
// cut from the shares, the expert deal and the prompt stages of a peer, the peer hooks' driver over a fake model, each
// refusal's text and the start line; the split hooks' driver the same way.
#include "basalt/model/multi_gpu.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/model/split_hooks.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::model;
using basalt::program::GpuMode;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CHECK_EQ(a, b)                                                                                   \
    do {                                                                                                 \
        if (!((a) == (b))) {                                                                             \
            std::printf("FAIL %s:%d: %s\n  got  %s\n  want %s\n", __FILE__, __LINE__, #a, std::string(a).c_str(), \
                        std::string(b).c_str());                                                         \
            ++g_fail;                                                                                    \
        }                                                                                                \
    } while (0)

static constexpr uint64_t GiB = 1ull << 30;

// an RTX 5090 (main) and an RTX 5060 Ti, as nvidia-smi 0 and 1, with their free memory at start
static GpuCards two(GpuMode mode, uint64_t free0 = 31 * GiB, uint64_t free1 = 15 * GiB) {
    GpuCards c;
    c.mode = mode;
    const char* names[2] = {"RTX 5090", "RTX 5060 Ti"};
    const double gbps[2] = {1792, 448};
    const uint64_t free[2] = {free0, free1};
    for (int i = 0; i < 2; ++i) {
        GpuCards::Card k;
        k.device = i;
        k.index = i;
        k.info.smi = i;
        k.info.name = names[i];
        k.info.mem_gbps = gbps[i];
        k.label = std::string("GPU ") + std::to_string(i) + " (" + names[i] + ")";
        k.free = free[i];
        c.cards.push_back(k);
    }
    return c;
}

static bool near(double a, double b) { return a > b - 1e-9 && a < b + 1e-9; }

// a model's peer as the driver sees it: each peer card's room, what it divides, and what it was dealt
struct FakePeer final : PeerHooks {
    std::vector<uint64_t> rooms;   // per card (the main card's unused)
    PeerSpec spec;
    std::vector<int> opened;       // the devices peer_card opened, in order
    PeerPlacement got;
    bool placed = false;
    bool peer_card(size_t, int device, std::string&) override {
        opened.push_back(device);
        return true;
    }
    uint64_t peer_room(size_t card) const override { return rooms[card]; }
    PeerSpec peer_spec() const override { return spec; }
    bool peer_place(const PeerPlacement& p, std::string&) override {
        got = p;
        placed = true;
        return true;
    }
    std::string peer_main() const override { return "dense, KV"; }
};

// a model's split as the driver sees it: its bytes, and the cut and devices it was given
struct FakeSplit final : SplitHooks {
    SplitSpec spec;
    SplitCut got;
    std::vector<int> devs;
    bool placed = false;
    SplitSpec split_spec(const GpuCards&) const override { return spec; }
    bool split_place(const SplitCut& cut, const std::vector<int>& devices, std::string&) override {
        got = cut;
        devs = devices;
        placed = true;
        return true;
    }
    std::string split_part(size_t card) const override { return card == 0 ? "8 experts" : ""; }
};

int main() {
    // ---- shares: gpu-share when given, else free VRAM for layers and experts, bandwidth for prompt stages
    {
        GpuCards c = two(GpuMode::Peer, 30 * GiB, 10 * GiB);
        Shares s = shares_for(c, ShareUse::Split);
        CHECK(s.from == "free VRAM" && near(s.of[0], 0.75) && near(s.of[1], 0.25));
        s = shares_for(c, ShareUse::Stages);
        CHECK(s.from == "bandwidth" && near(s.of[0], 0.8) && near(s.of[1], 0.2));
        c.given = {0.6, 0.4};
        s = shares_for(c, ShareUse::Stages);
        CHECK(s.from == "gpu-share" && near(s.of[1], 0.4));
        c.given.clear();
        c.cards[1].info.mem_gbps = 0;   // a figure unknown: equal
        s = shares_for(c, ShareUse::Stages);
        CHECK(s.from == "equal" && near(s.of[0], 0.5));
    }
    // the peers' shares among themselves: three cards, the main card's left out
    {
        GpuCards c = two(GpuMode::Peer, 30 * GiB, 10 * GiB);
        c.cards.push_back(c.cards[1]);
        c.cards[2].free = 30 * GiB;
        const std::vector<double> p = peer_shares(c, ShareUse::Experts);
        CHECK(p.size() == 2 && near(p[0], 0.25) && near(p[1], 0.75));
    }

    // ---- split: 48 even layers of 0.5 GiB, 2 GiB fixed on the main card and 1 GiB on the second
    SplitSpec spec;
    spec.layer.assign(48, GiB / 2);
    spec.fixed = {2 * GiB, 1 * GiB};
    spec.room = {30 * GiB, 14 * GiB};
    {
        // free VRAM 31 + 15 GiB: shares 0.674 / 0.326 of 27 GiB; the main card's 2 GiB + 32 layers is nearest 18.2 GiB
        const SplitCut cut = split_cut(two(GpuMode::Split), spec);
        CHECK(cut.error.empty());
        CHECK(cut.first.size() == 2 && cut.first[0] == 0 && cut.first[1] == 32);
        CHECK(cut.need[0] == 18 * GiB && cut.need[1] == 9 * GiB);
        CHECK_EQ(cut_layers(cut, 1, 48), "layers 32-47");
    }
    {
        // gpu-share moves it: 1,1 halves the bytes, 3,1 gives the second card a quarter
        GpuCards c = two(GpuMode::Split);
        c.given = {0.5, 0.5};
        CHECK(split_cut(c, spec).first[1] == 23);   // half of 27 GiB: the main card's 2 GiB and 23 layers
        c.given = {0.75, 0.25};
        CHECK(split_cut(c, spec).first[1] == 36);
    }
    {
        // --diag-gpu-cut takes the cut as given, and out of range is refused
        GpuCards c = two(GpuMode::Split);
        c.diag_cut = 40;
        CHECK(split_cut(c, spec).first[1] == 40);
        c.diag_cut = 48;
        CHECK_EQ(split_cut(c, spec).error, "--diag-gpu-cut 48: expected a layer from 1 to 47 with two cards");
    }
    {
        // a card whose share is less than a layer would hold nothing
        GpuCards c = two(GpuMode::Split);
        c.given = {0.99, 0.01};
        CHECK_EQ(split_cut(c, spec).error, "gpu-mode split: GPU 1 (RTX 5060 Ti) would hold nothing: its share 0.01 (gpu-share) is "
                                           "less than a layer; raise its gpu-share or leave it out of gpu");
        c.given = {0.001, 0.999};
        CHECK_EQ(split_cut(c, spec).error, "gpu-mode split: GPU 0 (RTX 5090) would hold nothing: its share 0.00 (gpu-share) is "
                                           "less than a layer; raise its gpu-share or leave it out of gpu");
    }
    {
        // a part that does not fit its card is refused with its numbers
        GpuCards c = two(GpuMode::Split);
        c.given = {0.4, 0.6};
        CHECK_EQ(split_cut(c, spec).error, "gpu-mode split: GPU 1 (RTX 5060 Ti) takes layers 18-47 at share 0.60 and needs 16.0 GiB, "
                                           "14.0 GiB free; lower its gpu-share, max-context or parallel");
    }
    {
        // a big main card and a small peer: with free-VRAM shares a third
        SplitSpec s = spec;
        s.layer.assign(24, GiB);
        s.fixed = {4 * GiB, 2 * GiB};
        s.room = {30 * GiB, 14 * GiB};
        const SplitCut cut = split_cut(two(GpuMode::Split), s);
        CHECK(cut.error.empty() && cut.first[1] > 12 && cut.first[1] < 23);
    }
    {
        // three equal cards, a heavy fixed cost on the main card: the byte share gives it fewer layers, and that cut fits,
        // so it stays. The same shares as gpu-share are the same cut. A tighter main card does not fit that cut, and the
        // nearest one that does moves layers off it; gpu-share is not moved.
        SplitSpec s = spec;
        s.fixed = {8 * GiB, GiB, GiB};
        s.room = {16 * GiB, 16 * GiB, 16 * GiB};
        GpuCards c = two(GpuMode::Split, 15 * GiB, 15 * GiB);
        c.cards.push_back(c.cards[1]);
        c.cards[2].device = 2;
        c.cards[2].index = 2;
        c.cards[2].info.smi = 2;
        c.cards[2].free = 15 * GiB;
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 7, 27}));
        c.given = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
        const SplitCut bytes = split_cut(c, s);
        CHECK(bytes.error.empty() && bytes.first == cut.first);
        c.given.clear();
        s.room[0] = 10 * GiB;
        const SplitCut moved = split_cut(c, s);
        CHECK(moved.error.empty());
        CHECK(moved.first == std::vector<int>({0, 4, 27}));
        c.given = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
        CHECK(!split_cut(c, s).error.empty());
    }
    {
        // free VRAM 2:1 puts three of six equal layers on the main card, and its fixed bytes then do not fit. The nearest
        // cut that does keeps one layer there. gpu-share is not moved, and a cut that still does not fit is refused.
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {25, 5};
        s.room = {40, 60};
        GpuCards c = two(GpuMode::Split, 2 * GiB, GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 1}));
        CHECK(cut.need[0] == 35 && cut.need[1] == 55);
        c.given = {2.0 / 3.0, 1.0 / 3.0};
        CHECK(!split_cut(c, s).error.empty());
        s.room = {30, 30};
        c.given.clear();
        const std::string refused = split_cut(c, s).error;
        CHECK(refused.find("layers 0-2") != std::string::npos);
    }
    {
        // three cards, free VRAM 2:1:1: the byte share puts two layers on the main card, which do not fit. The nearest
        // cut keeps one layer there.
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {20, 0, 0};
        s.room = {30, 40, 40};
        GpuCards c = two(GpuMode::Split, 2 * GiB, GiB);
        c.cards.push_back(c.cards[1]);
        c.cards[2].device = 2;
        c.cards[2].index = 2;
        c.cards[2].free = GiB;
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 1, 4}));
    }

    // ---- split floor: a card over its room on its full bytes fits when its floor does (its experts may spill)
    {
        // (a) no floor: the refusal above, and no card spills
        GpuCards c = two(GpuMode::Split);
        c.given = {0.4, 0.6};
        const SplitCut cut = split_cut(c, spec);
        CHECK(!cut.error.empty() && cut.spills == std::vector<uint8_t>({0, 0}));
    }
    {
        // (b) the floors of layers 18-47 (a quarter GiB each) fit card 1's room: no error, card 1 spills, the cut kept
        SplitSpec s = spec;
        s.floor.assign(48, GiB / 4);
        GpuCards c = two(GpuMode::Split);
        c.given = {0.4, 0.6};
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 18}));
        CHECK(cut.need[1] == 16 * GiB);
        CHECK(cut.spills == std::vector<uint8_t>({0, 1}));
    }
    {
        // (c) the floor fits nowhere at the share's cut but does one layer on: the cut moves there, and card 0 spills.
        // gpu-share is not moved, so the same spec is refused.
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {30, 20};
        s.floor = {1, 1, 1, 10, 10, 10};
        GpuCards c = two(GpuMode::Split, GiB, GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 4}));
        CHECK(cut.need == std::vector<uint64_t>({40, 20}));
        CHECK(cut.spills == std::vector<uint8_t>({1, 0}));
        c.given = {0.5, 0.5};
        CHECK(!split_cut(c, s).error.empty());
    }
    {
        // (d) the floor fits nowhere: the refusal names the card and its layers, and a floor list of the wrong length is refused
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {30, 20};
        s.floor.assign(6, 10);
        GpuCards c = two(GpuMode::Split, GiB, GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(!cut.error.empty() && cut.error.find("takes layers 3-5") != std::string::npos);
        s.floor.assign(2, 1);
        CHECK(split_cut(c, s).error == "gpu-mode split: 2 floors for 6 layers");
    }
    {
        // (e) a spec that fits today: with a floor the cut, the need and no spill are the same as without it
        SplitSpec s = spec;
        s.floor.assign(48, GiB / 4);
        const SplitCut with = split_cut(two(GpuMode::Split), s);
        const SplitCut without = split_cut(two(GpuMode::Split), spec);
        CHECK(with.error.empty() && with.first == without.first && with.need == without.need);
        CHECK(with.spills == std::vector<uint8_t>({0, 0}));
    }
    {
        // --split-pipeline: 24 layers of 1 GiB, layers 6-17 visited three times and the rest once, full-attention layers 5, 11,
        // 17 and 23 (full visits = visits there). Free VRAM 46:54 GiB: the byte rule's cut is 11. Work (visits + full visits):
        // cut 11 gives 22:34, cut 12 gives 28:28, cut 13 gives 31:25, so the time rule picks 12. Without full_cost the byte cut stays.
        SplitSpec s;
        s.layer.assign(24, GiB);
        s.fixed = {0, 0};
        s.room = {30 * GiB, 30 * GiB};
        s.floor.assign(24, GiB / 2);
        s.visits.assign(24, 1);
        s.full_visits.assign(24, 0);
        for (int l = 6; l < 18; ++l) s.visits[(size_t) l] = 3;
        for (int l : {5, 11, 17, 23}) s.full_visits[(size_t) l] = s.visits[(size_t) l];
        GpuCards c = two(GpuMode::Split, 46 * GiB, 54 * GiB);
        const SplitCut bytes = split_cut(c, s);
        CHECK(bytes.error.empty() && bytes.first == std::vector<int>({0, 11}));
        s.full_cost = 1.0;
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty() && cut.first == std::vector<int>({0, 12}));
        CHECK(cut.spills == std::vector<uint8_t>({0, 0}));
    }
    {
        // --split-pipeline's one-session sizes: the table above with card 0's room at 12 GiB and its fixed at 1 GiB for the
        // load's sessions. Cut 12 holds 13 GiB on card 0 with them, so the time rule takes 11 (card 0 12 GiB, 22:34). With the
        // one-session fixed (0) cut 12 holds 12 GiB and fits, so the time rule takes 12 (28:28).
        SplitSpec s;
        s.layer.assign(24, GiB);
        s.fixed = {GiB, 0};
        s.room = {12 * GiB, 30 * GiB};
        s.floor.assign(24, GiB / 2);
        s.visits.assign(24, 1);
        s.full_visits.assign(24, 0);
        for (int l = 6; l < 18; ++l) s.visits[(size_t) l] = 3;
        for (int l : {5, 11, 17, 23}) s.full_visits[(size_t) l] = s.visits[(size_t) l];
        s.full_cost = 1.0;
        GpuCards c = two(GpuMode::Split, 46 * GiB, 54 * GiB);
        const SplitCut with_sessions = split_cut(c, s);
        CHECK(with_sessions.error.empty() && with_sessions.first == std::vector<int>({0, 11}));
        s.bytes_one = s.layer;
        s.fixed_one = {0, 0};
        const SplitCut one = split_cut(c, s);
        CHECK(one.error.empty() && one.first == std::vector<int>({0, 12}));
        // the load's sizes (card 0 fixed 1 GiB) put cut 12 at 13 GiB on card 0: it spills to its floor (7 GiB), card 1 does not
        CHECK(one.spills == std::vector<uint8_t>({1, 0}));
        s.bytes_one.pop_back();
        CHECK(!split_cut(c, s).error.empty());
    }
    {
        // the same table with card 0's room at 5.75 GiB: tier 1 (fits on full bytes) is cuts 1 to 5 only, card 0 holding x GiB.
        // Among them the least work is cut 5 (card 0 5, card 1 51 of the 56 visits), so the time rule takes 5 and nothing
        // spills. Cut 11 (22:34), which spilled before, is no longer taken: a cut that fits beats a faster one that spills.
        SplitSpec s;
        s.layer.assign(24, GiB);
        s.fixed = {0, 0};
        s.room = {23 * GiB / 4, 30 * GiB};
        s.floor.assign(24, GiB / 2);
        s.visits.assign(24, 1);
        s.full_visits.assign(24, 0);
        for (int l = 6; l < 18; ++l) s.visits[(size_t) l] = 3;
        for (int l : {5, 11, 17, 23}) s.full_visits[(size_t) l] = s.visits[(size_t) l];
        s.full_cost = 1.0;
        GpuCards c = two(GpuMode::Split, 46 * GiB, 54 * GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty() && cut.first == std::vector<int>({0, 5}));
        CHECK(cut.spills == std::vector<uint8_t>({0, 0}));
        s.visits.pop_back();
        CHECK(!split_cut(c, s).error.empty());
    }
    {
        // tier 1 beats the balance: card 0 has 11 GiB, so the byte cut 11 holds 11 GiB on card 0 and 13 on card 1 (room 30), with
        // no spill. The balanced cut 12 (28:28) would spill card 0 (12 against 11), so it is not a tier-1 cut and the time rule
        // takes 11 (22:34). Without tier 1 it would take 12 and spill.
        SplitSpec s;
        s.layer.assign(24, GiB);
        s.fixed = {0, 0};
        s.room = {11 * GiB, 30 * GiB};
        s.floor.assign(24, GiB / 2);
        s.visits.assign(24, 1);
        s.full_visits.assign(24, 0);
        for (int l = 6; l < 18; ++l) s.visits[(size_t) l] = 3;
        for (int l : {5, 11, 17, 23}) s.full_visits[(size_t) l] = s.visits[(size_t) l];
        s.full_cost = 1.0;
        GpuCards c = two(GpuMode::Split, 46 * GiB, 54 * GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty() && cut.first == std::vector<int>({0, 11}));
        CHECK(cut.spills == std::vector<uint8_t>({0, 0}));
    }
    {
        // tier 2: card 0 has 5.75 GiB and card 1 has 6.5 GiB, so no cut fits on full bytes (cuts 1 to 5 leave card 1 over, 18 and
        // up leave card 0 over). By floor (half a GiB a layer) only cut 11 fits (card 0 5.5 of 5.75, card 1 6.5 of 6.5). It is taken
        // and both cards spill: 11 GiB against 5.75 on card 0, 13 GiB against 6.5 on card 1.
        SplitSpec s;
        s.layer.assign(24, GiB);
        s.fixed = {0, 0};
        s.room = {23 * GiB / 4, 13 * GiB / 2};
        s.floor.assign(24, GiB / 2);
        s.visits.assign(24, 1);
        s.full_visits.assign(24, 0);
        for (int l = 6; l < 18; ++l) s.visits[(size_t) l] = 3;
        for (int l : {5, 11, 17, 23}) s.full_visits[(size_t) l] = s.visits[(size_t) l];
        s.full_cost = 1.0;
        GpuCards c = two(GpuMode::Split, 46 * GiB, 54 * GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty() && cut.first == std::vector<int>({0, 11}));
        CHECK(cut.spills == std::vector<uint8_t>({1, 1}));
    }
    {
        // (f) no cut fits in full, and both cuts fit by floor (the share's cut 3, neighbour 4). Over room on both cards,
        // full bytes: cut 3 is 5 + 5 = 10 (card 0 has 30 against 25, card 1 has 30 against 25); cut 4 is 15 + 0 (card 0
        // has 40 against 25, card 1 has 20). The least total wins, so the share's cut stays: 10 bytes go to RAM, not 15,
        // and each card spills. gpu-share (given) and a diagnostic cut are not moved.
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {25, 25};
        s.floor.assign(6, 1);
        GpuCards c = two(GpuMode::Split, GiB, GiB);
        const SplitCut cut = split_cut(c, s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 3}));
        CHECK(cut.need == std::vector<uint64_t>({30, 30}));
        CHECK(cut.spills == std::vector<uint8_t>({1, 1}));
        c.given = {0.5, 0.5};
        const SplitCut given = split_cut(c, s);
        CHECK(given.first == std::vector<int>({0, 3}));
        CHECK(given.spills == std::vector<uint8_t>({1, 1}));
        c.given.clear();
        c.diag_cut = 3;
        const SplitCut diag = split_cut(c, s);
        CHECK(diag.first == std::vector<int>({0, 3}));
        CHECK(diag.spills == std::vector<uint8_t>({1, 1}));
    }
    {
        // (g) no cut fits in full, and the share's cut 3 leaves card 1 as far over as cut 4 does (both 0 over): the cut
        // stays at 3, the first card spills and card 1 does not
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {15, 30};
        s.floor.assign(6, 1);
        const SplitCut cut = split_cut(two(GpuMode::Split, GiB, GiB), s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 3}));
        CHECK(cut.need == std::vector<uint64_t>({30, 30}));
        CHECK(cut.spills == std::vector<uint8_t>({1, 0}));
    }
    {
        // (h) floor_fixed (the staging) counts in the floor test on its card: card 1's floor at cut 3 is 18 + 3 = 21 > 20,
        // so the cut moves to 4, the nearest that fits (18 + 2 = 20), and card 0 spills
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {30, 20};
        s.floor.assign(6, 1);
        s.floor_fixed = {0, 18};
        const SplitCut cut = split_cut(two(GpuMode::Split, GiB, GiB), s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 4}));
        CHECK(cut.need == std::vector<uint64_t>({40, 20}));
        CHECK(cut.spills == std::vector<uint8_t>({1, 0}));
    }
    {
        // (h2) a floor_fixed that leaves card 1 no cut: the refusal prints the floor at the cut (21 + 3 GiB), not the full
        // need (30 GiB)
        SplitSpec s;
        s.layer.assign(6, 10 * GiB);
        s.fixed = {0, 0};
        s.room = {30 * GiB, 20 * GiB};
        s.floor.assign(6, GiB);
        s.floor_fixed = {0, 21 * GiB};
        const SplitCut cut = split_cut(two(GpuMode::Split, GiB, GiB), s);
        CHECK(cut.error.find("GPU 1 (") != std::string::npos && cut.error.find("takes layers 3-5") != std::string::npos);
        CHECK(cut.error.find("needs at least 24.0 GiB, 20.0 GiB free") != std::string::npos);
    }
    {
        // (h3) a floor_fixed shorter than the cards counts 0 for the rest: {5} is {5, 0}, and the cut is 4 (see the tie
        // rule above: totals 10 for cut 3 and 10 for cut 4, the cut with less over card 1 wins)
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {30, 20};
        s.floor.assign(6, 1);
        s.floor_fixed = {5};
        const SplitCut one = split_cut(two(GpuMode::Split, GiB, GiB), s);
        s.floor_fixed = {5, 0};
        const SplitCut both = split_cut(two(GpuMode::Split, GiB, GiB), s);
        CHECK(one.error.empty() && one.first == both.first && one.first == std::vector<int>({0, 4}));
        CHECK(one.need == both.need && one.spills == both.spills);
    }
    {
        // (i) a tie of totals: cut 3 and cut 4 are both 5 over (cut 3: 5 on card 1; cut 4: 5 on card 0). The cut with less
        // over card 1 wins, so the overflow falls on card 0: the cut moves to 4
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {35, 25};
        s.floor.assign(6, 1);
        const SplitCut cut = split_cut(two(GpuMode::Split, GiB, GiB), s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 4}));
        CHECK(cut.need == std::vector<uint64_t>({40, 20}));
        CHECK(cut.spills == std::vector<uint8_t>({1, 0}));
    }
    {
        // (j) the neighbour lowers the total: cut 3 is 5 (card 1 over by 5), cut 4 is 4 (card 0 over by 4), so the cut
        // moves to 4
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {36, 25};
        s.floor.assign(6, 1);
        const SplitCut cut = split_cut(two(GpuMode::Split, GiB, GiB), s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 4}));
        CHECK(cut.need == std::vector<uint64_t>({40, 20}));
        CHECK(cut.spills == std::vector<uint8_t>({1, 0}));
    }
    {
        // (k) nearest_fit on the floors moves the cut two layers: at cut 3 card 0's floor is 20 + 11 = 31 > 25, at cut 2
        // it is 26, so only cut 1 fits (20 + 1). The full-byte cut does not fit anywhere, so it is not moved.
        SplitSpec s;
        s.layer.assign(6, 10);
        s.fixed = {0, 0};
        s.room = {25, 25};
        s.floor = {1, 5, 5, 1, 1, 1};
        s.floor_fixed = {20, 0};
        const SplitCut cut = split_cut(two(GpuMode::Split, GiB, GiB), s);
        CHECK(cut.error.empty());
        CHECK(cut.first == std::vector<int>({0, 1}));
        CHECK(cut.need == std::vector<uint64_t>({10, 50}));
        CHECK(cut.spills == std::vector<uint8_t>({0, 1}));
    }

    // ---- peer: the expert deal by share
    {
        // one peer takes what fits its room, hottest first, whatever its share
        const std::vector<uint64_t> bytes(10, 100);
        std::vector<int> owner = deal_experts(bytes, {450}, {1.0});
        CHECK(owner == std::vector<int>({0, 0, 0, 0, -1, -1, -1, -1, -1, -1}));
        // two peers at 3:1 take three for one; a full peer closes and the other keeps taking
        owner = deal_experts(bytes, {10000, 10000}, {0.75, 0.25});
        int a = 0;
        for (int i = 0; i < 8; ++i) a += owner[(size_t) i] == 0;
        CHECK(a == 6);
        owner = deal_experts(bytes, {200, 10000}, {0.75, 0.25});
        CHECK(owner[0] == 0 && owner[2] == 0 && owner[3] == 1 && owner[9] == 1);
        auto owners = [](const std::vector<int>& o) {
            std::string s;
            for (int x : o) s += x < 0 ? std::string("-") : std::to_string(x);
            return s;
        };
        const std::vector<uint64_t> eq(8, 10);
        CHECK_EQ(owners(deal_experts(eq, {40, 40}, {0.5, 0.5})), "01010101");
        CHECK_EQ(owners(deal_experts(eq, {80, 80}, {2.0 / 3, 1.0 / 3})), "01001001");
        CHECK_EQ(owners(deal_experts(eq, {20, 100}, {0.8, 0.2})), "01011111");
        CHECK_EQ(owners(deal_experts(eq, {0, 30}, {0.5, 0.5})), "111-----");
        CHECK_EQ(owners(deal_experts(eq, {0, 0, 0}, {0.3, 0.3, 0.4})), "--------");
    }
    {
        // the refusal of a peer that would hold nothing
        GpuCards c = two(GpuMode::Peer);
        CHECK_EQ(peer_holds_nothing(c, 1, "the main card holds every expert"),
                 "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: the main card holds every expert; use gpu 0");
        c.cards.push_back(c.cards[1]);
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        CHECK_EQ(peer_holds_nothing(c, 2, "no room for an expert"),
                 "gpu-mode peer: GPU 2 (RTX 5060 Ti) would hold nothing: no room for an expert; leave it out of gpu");
    }
    {
        // prompt stages: bandwidth 1792:448 gives the RTX 5060 Ti the last fifth of 48 layers; gpu-share moves it; a stage
        // stays within the layers its weights may hold, and every card reads one layer at least
        GpuCards c = two(GpuMode::Peer);
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 38}));
        CHECK(stage_cuts(c, 64, 44) == std::vector<int>({0, 51}));
        c.given = {0.5, 0.5};
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 24}));
        CHECK(stage_cuts(c, 64, 44) == std::vector<int>({0, 44}));
        c.given = {0.999, 0.001};
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 47}));
        c.cards.push_back(c.cards[1]);
        c.given = {0.5, 0.25, 0.25};
        CHECK(stage_cuts(c, 48, 2) == std::vector<int>({0, 24, 36}));
    }

    // ---- peer hooks: the deal by layer block, one by one, the stages, the refusals and each card's part
    {
        // blocks: one expert a layer of 10 layers is 100 bytes; a peer with room for 3 per layer past its reserve holds 3
        PeerSpec s;
        s.deal = PeerDeal::Blocks;
        s.unit.assign(10, 100);
        s.block_most = 8;
        s.reserve = 50;
        std::string err;
        GpuCards c = two(GpuMode::Peer);
        PeerPlacement p = deal_peers(c, s, {0, 50 + 3 * 1000 + 99}, err);
        CHECK(err.empty() && p.homes == 3 && p.first[1] == 0 && p.end[1] == 10);
        CHECK_EQ(peer_part(p, 1, 0), "30 experts, layers 0-9");
        // capped at the layer's experts
        p = deal_peers(c, s, {0, 1u << 30}, err);
        CHECK(err.empty() && p.homes == 8);
        // two peers: the blocks follow the rooms, or each peer's gpu-share of them
        c.cards.push_back(c.cards[1]);
        c.cards[2].label = "GPU 2 (RTX 5060 Ti)";
        p = deal_peers(c, s, {0, 50 + 2 * 700, 50 + 2 * 300}, err);
        CHECK(err.empty() && p.homes == 2 && p.end[1] == 7 && p.first[2] == 7 && p.end[2] == 10);
        CHECK_EQ(peer_part(p, 2, 0), "6 experts, layers 7-9");
        p = deal_peers(c, s, {0, 1450, 1450}, err);
        CHECK(err.empty() && p.homes == 2 && p.end[1] == 3 && p.first[2] == 3);
        c.given = {0.5, 0.375, 0.125};   // the peers 3:1 of their 2900 bytes: the second keeps 725
        p = deal_peers(c, s, {0, 1450, 1450}, err);
        CHECK(err.empty() && p.homes == 2 && p.end[1] == 7 && p.first[2] == 7);
        // a peer whose block cannot take one expert a layer is refused, named
        c.given.clear();
        p = deal_peers(c, s, {0, 50 + 2000, 40}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 2 (RTX 5060 Ti) would hold nothing: no room for an expert; leave it out of gpu");
        err.clear();
        s.main_holds_all = true;
        p = deal_peers(two(GpuMode::Peer), s, {0, 40}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: the main card holds every expert; use gpu 0");
    }
    {
        // one by one: the experts outside the main card dealt within each peer's room less its reserve; a peer dealt none
        // is refused
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.unit.assign(6, GiB);
        s.reserve = GiB / 2;
        std::string err;
        PeerPlacement p = deal_peers(two(GpuMode::Peer), s, {0, 4 * GiB}, err);
        CHECK(err.empty() && p.held[1] == 3 && p.owner == std::vector<int>({1, 1, 1, -1, -1, -1}));
        CHECK_EQ(peer_part(p, 1, 0), "3 experts (3.0 GiB)");
        s.unit.clear();
        p = deal_peers(two(GpuMode::Peer), s, {0, 4 * GiB}, err);
        CHECK_EQ(err, "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: the main card holds every expert; use gpu 0");
    }
    {
        // the driver: every peer card opened, then the rooms, the deal and the placement; each card's part after; stages
        FakePeer f;
        f.rooms = {0, 50 + 3 * 1000};
        f.spec.deal = PeerDeal::Blocks;
        f.spec.unit.assign(10, 100);
        f.spec.block_most = 8;
        f.spec.reserve = 50;
        f.spec.stage_layers = 48;
        f.spec.stage_lo = 2;
        std::string err;
        CHECK(f.peer_report(1).empty());
        CHECK(f.peer_open(two(GpuMode::Peer), err) && err.empty() && f.placed && f.opened == std::vector<int>({1}));
        CHECK(f.got.homes == 3 && f.got.stage_first == std::vector<int>({0, 38}));
        CHECK_EQ(f.peer_report(0), "dense, KV");
        CHECK_EQ(f.peer_report(1), "30 experts, layers 0-9, prompt layers 38-47");
        // one card, or another mode: nothing opens
        FakePeer one;
        GpuCards solo = two(GpuMode::One);
        solo.cards.pop_back();
        CHECK(one.peer_open(solo, err) && one.opened.empty() && !one.placed && one.peer_report(0).empty());
        // a refusal stops the open before the placement
        FakePeer none = f;
        none.placed = false;
        none.opened.clear();
        none.rooms = {0, 40};
        CHECK(!none.peer_open(two(GpuMode::Peer), err) && !none.placed &&
              err == "gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: no room for an expert; use gpu 0");
    }

    // ---- the split hooks' driver: the cut by the shares, --diag-gpu-same, a refusal, the parts
    {
        FakeSplit f;
        f.spec.layer.assign(48, 1 * GiB);
        f.spec.fixed = {0, 0};
        f.spec.room = {40 * GiB, 14 * GiB};
        GpuCards c = two(GpuMode::Split);
        c.given = {0.75, 0.25};
        std::string err;
        CHECK(f.split_open(c, err) && f.placed && f.got.first == std::vector<int>({0, 36}) && f.devs == std::vector<int>({0, 1}));
        CHECK_EQ(f.split_report(0), "layers 0-35, 8 experts");
        CHECK_EQ(f.split_report(1), "layers 36-47");
        // --diag-gpu-same: the cut as given, every part on the main card, no room checked (one card holds both)
        FakeSplit same = f;
        same.placed = false;
        c.given.clear();
        c.diag_cut = 20;
        c.diag_same = true;
        CHECK(same.split_open(c, err) && same.got.first == std::vector<int>({0, 20}) && same.devs == std::vector<int>({0, 0}));
        c.diag_cut = 0;
        CHECK(!same.split_open(c, err) &&
              err == "--diag-gpu-same needs two cards and --diag-gpu-cut L, the layer the second part starts at");
        // a part that does not fit is refused before the placement
        FakeSplit big = f;
        big.placed = false;
        GpuCards d = two(GpuMode::Split);
        d.given = {0.5, 0.5};
        CHECK(!big.split_open(d, err) && !big.placed &&
              err == "gpu-mode split: GPU 1 (RTX 5060 Ti) takes layers 24-47 at share 0.50 and needs 24.0 GiB, 14.0 GiB free; lower "
                     "its gpu-share, max-context or parallel");
        // not split mode: nothing happens
        FakeSplit idle;
        idle.spec = f.spec;
        CHECK(idle.split_open(two(GpuMode::Peer), err) && !idle.placed && idle.split_report(0).empty());
    }

    // ---- the start lines
    {
        GpuCards c = two(GpuMode::Peer);
        CHECK_EQ(gpu_start_line(c), "gpus: peer; RTX 5090 (nvidia-smi 0) main, share 0.80; RTX 5060 Ti (nvidia-smi 1) peer, share 0.20 "
                                    "(bandwidth)");
        c.mode = GpuMode::Split;
        c.given = {0.75, 0.25};
        CHECK_EQ(gpu_start_line(c), "gpus: split; RTX 5090 (nvidia-smi 0) main, share 0.75; RTX 5060 Ti (nvidia-smi 1) split, share 0.25 "
                                    "(gpu-share)");
        CHECK_EQ(gpu_parts_line(c, {"layers 0-35", "layers 36-47"}), "gpus: RTX 5090 layers 0-35; RTX 5060 Ti layers 36-47");
        CHECK_EQ(gpu_parts_line(c, {"", ""}), "");
        GpuCards one = two(GpuMode::One);
        one.cards.pop_back();
        CHECK_EQ(gpu_start_line(one), "gpus: RTX 5090 (nvidia-smi 0)");
        CHECK(one.peers().empty() && c.peers() == std::vector<int>({1}));
    }
    if (g_fail) return 1;
    std::printf("multi_gpu_test: ok\n");
    return 0;
}
