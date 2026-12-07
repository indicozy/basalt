// src/models/inkling2/walk.cpp - the row buffers of each visit of one forward (see walk.hpp).
#include "models/inkling2/walk.hpp"

#include <algorithm>

namespace basalt::models::inkling2 {

bool walk(const Geometry& g, Walk& w, std::string& err) {
    if (g.block <= 0 || g.loop_start != g.block || g.loop_end - g.loop_start != 2 * g.block ||
        g.n_layers - g.loop_end != g.block || g.loop_passes < 1) {
        err = "the forward takes a prelude of one block, a loop of two blocks and a coda of one block";
        return false;
    }
    w = Walk{};
    std::vector<Buf> blocks, pre_blocks;
    Buf hid = Buf::X0;
    const auto mid = [](int pass) { return pass % 2 ? Buf::I12b : Buf::I12a; };
    for (size_t i = 0; i < g.visits.size(); ++i) {
        const Visit& v = g.visits[i];
        const int l = v.layer;
        if (l == g.loop_start) {
            if (v.pass == 0) pre_blocks = blocks;   // every pass starts from the blocks the prelude finished
            else blocks = pre_blocks;
        }
        Step s;
        s.visit = (int) i;
        s.hid = hid;
        s.n_blocks = (int) blocks.size();
        std::copy(blocks.begin(), blocks.end(), s.blocks);
        if (v.pass > 0) {
            s.msgs = true;
            s.bank[0] = mid(v.pass - 1);
            s.bank[1] = Buf::BankOut;
        }
        // the output goes where the next visit keeps it
        const Visit* nx = i + 1 < g.visits.size() ? &g.visits[i + 1] : nullptr;
        if (nx && nx->layer == g.loop_start) s.out = nx->pass == 0 ? Buf::Pre : Buf::BankOut;
        else if (nx && nx->layer == g.loop_start + g.block) s.out = mid(nx->pass);
        else if (nx && nx->layer == g.loop_end) s.out = Buf::I18;
        else s.out = hid == Buf::H0 ? Buf::H1 : Buf::H0;
        w.steps.push_back(s);
        if (g.boundary(l)) blocks.push_back(hid);   // the layer's input joins the finished blocks
        // a later pass reads the prelude's output again, not the previous pass's
        hid = nx && nx->layer == g.loop_start ? Buf::Pre : s.out;
    }
    if (blocks.size() + 1 > (size_t) kMaxMix) {
        err = "more finished blocks than a mix reads";
        return false;
    }
    w.final_hid = hid;
    w.n_blocks = (int) blocks.size();
    std::copy(blocks.begin(), blocks.end(), w.blocks);
    return true;
}

std::vector<Segment> split_walk(const Geometry& g, const Walk& w, const std::vector<int>& card_of) {
    std::vector<Segment> segs;
    uint8_t valid[kBufs] = {};   // the cards holding each buffer's last write
    valid[(int) Buf::X0] = 1;    // the embedding, on the first card
    int msg_pass[2] = {-1, -1};  // the pass each card's messages were last mixed for
    auto need = [&](Segment& sg, Buf b) {
        if (!(valid[(int) b] & (1u << sg.card))) {
            sg.pull.push_back(b);
            valid[(int) b] |= (uint8_t) (1u << sg.card);
        }
    };
    for (size_t si = 0; si < w.steps.size(); ++si) {
        const Step& s = w.steps[si];
        const Visit& v = g.visits[(size_t) s.visit];
        const int card = card_of[(size_t) v.layer];
        if (segs.empty() || segs.back().card != card) segs.push_back(Segment{card, si, si, false, {}, {}});
        Segment& sg = segs.back();
        const bool mix = s.msgs && msg_pass[card] != v.pass;
        if (mix) {
            msg_pass[card] = v.pass;
            need(sg, s.bank[0]);
            need(sg, s.bank[1]);
        }
        need(sg, s.hid);
        for (int i = 0; i < s.n_blocks; ++i) need(sg, s.blocks[i]);
        sg.mix_msgs.push_back(mix ? 1 : 0);
        sg.s1 = si + 1;
        valid[(int) s.out] = (uint8_t) (1u << card);
    }
    if (segs.empty() || segs.back().card != 0) segs.push_back(Segment{0, w.steps.size(), w.steps.size(), false, {}, {}});
    Segment& hs = segs.back();
    hs.head = true;
    for (int i = 0; i < w.n_blocks; ++i) need(hs, w.blocks[i]);
    need(hs, w.final_hid);
    return segs;
}

int split_handoffs(const Geometry& g, int cut) {
    Walk w;
    std::string err;
    if (!walk(g, w, err)) return 0;
    std::vector<int> card_of((size_t) g.n_layers, 0);
    for (int l = cut > 0 ? cut : g.n_layers; l < g.n_layers; ++l) card_of[(size_t) l] = 1;
    return (int) split_walk(g, w, card_of).size() - 1;
}

uint8_t live_roles(const Walk& w, const std::vector<Segment>& segs, int card) {
    int wr[kBufs];   // the segment that last wrote each buffer on this card
    for (int& x : wr) x = -2;
    wr[(int) Buf::X0] = card == 0 ? -1 : -2;   // the embedding is written before the first segment (card 0)
    uint8_t mask = 0;
    auto read = [&](int gi, Buf b) {
        if (wr[(int) b] != gi) mask |= (uint8_t) (1u << (int) b);
    };
    for (int gi = 0; gi < (int) segs.size(); ++gi) {
        const Segment& sg = segs[(size_t) gi];
        if (sg.card != card) continue;
        for (Buf b : sg.pull) wr[(int) b] = gi;
        for (size_t si = sg.s0; si < sg.s1; ++si) {
            const Step& s = w.steps[si];
            read(gi, s.hid);
            for (int i = 0; i < s.n_blocks; ++i) read(gi, s.blocks[i]);
            if (s.msgs) {   // every step that mixes messages reads the bank, as layer() does
                read(gi, s.bank[0]);
                read(gi, s.bank[1]);
            }
            wr[(int) s.out] = gi;
        }
        if (sg.head) {
            for (int i = 0; i < w.n_blocks; ++i) read(gi, w.blocks[i]);
            read(gi, w.final_hid);
        }
        if (gi + 1 < (int) segs.size())   // the send at the segment's end reads the next segment's pulls
            for (Buf b : segs[(size_t) gi + 1].pull) read(gi, b);
    }
    return mask;
}

uint8_t split_roles(const Geometry& g, int cut, int card) {
    Walk w;
    std::string err;
    if (!walk(g, w, err)) return 0;
    std::vector<int> card_of((size_t) g.n_layers, 0);
    for (int l = cut > 0 ? cut : g.n_layers; l < g.n_layers; ++l) card_of[(size_t) l] = 1;
    return live_roles(w, split_walk(g, w, card_of), card);
}

uint8_t split_roles_max(const Geometry& g, int card) {
    uint8_t best = 0;
    int best_n = -1;
    for (int cut = 1; cut < g.n_layers; ++cut) {
        const uint8_t m = split_roles(g, cut, card);
        int n = 0;
        for (uint8_t x = m; x; x >>= 1) n += x & 1;
        if (n > best_n) {   // the first cut with the most buffers wins ties
            best = m;
            best_n = n;
        }
    }
    return best;
}

int roll_slot_seg(const std::vector<Segment>& segs, int visit) {
    if (visit < 0 || segs.empty()) return -1;
    for (size_t i = 0; i < segs.size(); ++i)
        if ((size_t) visit >= segs[i].s0 && (size_t) visit < segs[i].s1) return (int) i;
    const size_t L = segs.size() - 1;
    if (segs[L].head && (size_t) visit == segs[L].s0) return (int) L;
    return -1;
}

RollPlan roll_plan(const Geometry& g, const Walk& w, const std::vector<Segment>& segs, uint8_t dbl0, uint8_t dbl1,
                   const std::vector<int>& targets) {
    (void) g;
    RollPlan p;
    if (segs.size() < 3 || (!targets.empty() && targets.size() != 4)) return p;
    const int L = (int) segs.size() - 1;   // the head segment
    const Segment& hd = segs[(size_t) L];
    if (!hd.head || hd.s0 != hd.s1 || hd.card != 0 || segs[(size_t) L - 1].card != 1) return p;

    if (!targets.empty()) {
        auto add = [&](Buf b) {
            if (std::find(p.head.begin(), p.head.end(), b) == p.head.end()) p.head.push_back(b);
        };
        for (int i = 0; i < w.n_blocks; ++i) add(w.blocks[i]);
        add(w.final_hid);
    }

    // B3: card 1 must hold every head buffer at the head's pull, or its last pull or write there is in segment L-1
    const int card = segs[(size_t) L - 1].card;   // 1
    int last[kBufs];
    for (int& x : last) x = -1;
    for (int gi = 0; gi < L; ++gi) {
        const Segment& sg = segs[(size_t) gi];
        if (sg.card != card) continue;
        for (Buf b : sg.pull) last[(int) b] = gi;
        for (size_t si = sg.s0; si < sg.s1; ++si) last[(int) w.steps[si].out] = gi;
    }
    const uint8_t dblc = card == 0 ? dbl0 : dbl1;
    for (Buf b : p.head)
        if (!((dblc >> (int) b) & 1) && last[(int) b] != L - 1) return p;

    int slot_seg[4];
    for (int t = 0; t < 4; ++t) slot_seg[t] = targets.empty() ? -1 : roll_slot_seg(segs, targets[(size_t) t]);
    int taps = 0;
    for (int t = 0; t < 4; ++t) {
        const int s = slot_seg[t];
        p.tap_ring[t] = s == 0 ? 3 : (s > 0 && s < L && segs[(size_t) s].card == 0) ? 2 : 1;
        taps += p.tap_ring[t] - 1;
    }
    int free = 0;
    for (int r = 0; r < kBufs; ++r) free += ((dbl0 >> r) & 1) ? 0 : 1;
    p.head_new = std::max(0, (int) p.head.size() - free);
    p.extra = taps + p.head_new;
    p.ok = true;
    return p;
}

RollPlan roll_plan_at(const Geometry& g, int cut, const std::vector<int>& targets) {
    Walk w;
    std::string err;
    if (!walk(g, w, err)) return RollPlan{};
    std::vector<int> card_of((size_t) g.n_layers, 0);
    for (int l = cut > 0 ? cut : g.n_layers; l < g.n_layers; ++l) card_of[(size_t) l] = 1;
    const std::vector<Segment> segs = split_walk(g, w, card_of);
    return roll_plan(g, w, segs, live_roles(w, segs, 0), live_roles(w, segs, 1), targets);
}

int roll_extra_max(const Geometry& g, const std::vector<int>& targets) {
    Walk w;
    std::string err;
    if (!walk(g, w, err)) return 0;
    int best = 0;
    for (int cut = 1; cut < g.n_layers; ++cut) {
        std::vector<int> card_of((size_t) g.n_layers, 0);
        for (int l = cut; l < g.n_layers; ++l) card_of[(size_t) l] = 1;
        const std::vector<Segment> segs = split_walk(g, w, card_of);
        const RollPlan p = roll_plan(g, w, segs, live_roles(w, segs, 0), live_roles(w, segs, 1), targets);
        if (p.ok) best = std::max(best, p.extra);
    }
    return best;
}

}  // namespace basalt::models::inkling2
