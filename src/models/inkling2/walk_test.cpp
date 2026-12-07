// src/models/inkling2/walk_test.cpp - the walk against the forward it replaces: a forward that copies each kept input into
// a buffer of its own. Both are run over symbols (each visit's output a distinct value); every input, block and bank entry
// a step reads must hold the value that forward reads there.
#include "basalt/core/model_format.hpp"
#include "models/inkling2/pack.hpp"
#include "models/inkling2/walk.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt::models::inkling2;

namespace {

int failures = 0;
void expect(bool ok, const char* what, int visit) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s at visit %d\n", what, visit);
        ++failures;
    }
}

constexpr int kEmb = -1;   // the embedding's symbol; visit i's output is i

struct Reads {
    int hid = 0;
    std::vector<int> blocks;
    bool msgs = false;
    int bank[2] = {0, 0};
};

// The copying forward: the prelude's output in its own buffer, the bank's two entries, the kept inputs.
std::vector<Reads> reference(const Geometry& g, int& final_hid, std::vector<int>& final_blocks) {
    std::vector<Reads> out;
    std::vector<int> blocks, pre_blocks;
    int hid = kEmb, pre = 0, bank_out = 0, i12[2] = {0, 0}, bank = 0;
    for (size_t i = 0; i < g.visits.size(); ++i) {
        const Visit& v = g.visits[i];
        const int l = v.layer;
        if (l == g.loop_start) {
            if (v.pass == 0) {
                pre = hid;
                pre_blocks = blocks;
            } else {
                bank_out = hid;
                bank = i12[(v.pass - 1) % 2];
                blocks = pre_blocks;
            }
            hid = pre;
        }
        Reads r;
        r.hid = hid;
        r.blocks = blocks;
        if (v.pass > 0) {
            r.msgs = true;
            r.bank[0] = bank;
            r.bank[1] = bank_out;
        }
        out.push_back(r);
        if (g.boundary(l)) {
            if (g.looped(l) && l != g.loop_start) i12[v.pass % 2] = hid;
            blocks.push_back(hid);
        }
        hid = (int) i;
    }
    final_hid = hid;
    final_blocks = blocks;
    return out;
}

void check(int layers, int block, int passes) {
    Geometry g;
    g.n_layers = layers;
    g.block = block;
    g.loop_start = block;
    g.loop_end = 3 * block;
    g.loop_passes = passes;
    g.visits = loop_visits(layers, g.loop_start, g.loop_end, passes);
    Walk w;
    std::string err;
    if (!walk(g, w, err)) {
        std::fprintf(stderr, "FAIL walk: %s\n", err.c_str());
        ++failures;
        return;
    }
    int ref_final = 0;
    std::vector<int> ref_blocks;
    const std::vector<Reads> ref = reference(g, ref_final, ref_blocks);
    expect(w.steps.size() == g.visits.size(), "a step per visit", 0);
    int buf[kBufs];
    for (int& b : buf) b = -2;   // nothing written yet
    buf[(int) Buf::X0] = kEmb;
    for (size_t i = 0; i < w.steps.size() && i < ref.size(); ++i) {
        const Step& s = w.steps[i];
        const int vi = (int) i;
        expect(s.visit == vi, "visit order", vi);
        expect(buf[(int) s.hid] == ref[i].hid, "input", vi);
        expect(s.n_blocks == (int) ref[i].blocks.size(), "block count", vi);
        for (int j = 0; j < s.n_blocks && j < (int) ref[i].blocks.size(); ++j)
            expect(buf[(int) s.blocks[j]] == ref[i].blocks[(size_t) j], "block", vi);
        expect(s.msgs == ref[i].msgs, "messages", vi);
        if (s.msgs) {
            expect(buf[(int) s.bank[0]] == ref[i].bank[0], "bank entry 0", vi);
            expect(buf[(int) s.bank[1]] == ref[i].bank[1], "bank entry 1", vi);
        }
        expect(s.out != s.hid, "output over its own input", vi);
        buf[(int) s.out] = vi;
    }
    expect(buf[(int) w.final_hid] == ref_final, "the head's input", -1);
    expect(w.n_blocks == (int) ref_blocks.size(), "the head's block count", -1);
    for (int j = 0; j < w.n_blocks && j < (int) ref_blocks.size(); ++j)
        expect(buf[(int) w.blocks[j]] == ref_blocks[(size_t) j], "the head's block", -1);
}

// The split walk over two cards: each card's buffers hold what its own steps wrote and what its segments pulled; every
// read on a card must find the value the one-card walk reads, and a later pass's messages must be mixed on the card first.
void check_split(int cut) {
    Geometry g;
    g.n_layers = 24;
    g.block = 6;
    g.loop_start = 6;
    g.loop_end = 18;
    g.loop_passes = 3;
    g.visits = loop_visits(24, 6, 18, 3);
    Walk w;
    std::string err;
    if (!walk(g, w, err)) return;
    std::vector<int> card_of(24, 0);
    for (int l = cut; l < 24; ++l) card_of[(size_t) l] = 1;
    const std::vector<Segment> segs = split_walk(g, w, card_of);
    int one[kBufs], two[2][kBufs];
    for (int b = 0; b < kBufs; ++b) one[b] = two[0][b] = two[1][b] = -2;
    one[(int) Buf::X0] = two[0][(int) Buf::X0] = kEmb;
    int mixed[2] = {-1, -1};
    size_t next = 0;
    for (size_t k = 0; k < segs.size(); ++k) {
        const Segment& sg = segs[k];
        expect(sg.s0 == next && sg.s1 >= sg.s0, "segments in order", (int) k);
        expect(k + 1 == segs.size() ? sg.head && sg.card == 0 : !sg.head, "the head on the first card, last", (int) k);
        for (Buf b : sg.pull) two[sg.card][(int) b] = two[1 - sg.card][(int) b];
        int* mine = two[sg.card];
        for (size_t i = sg.s0; i < sg.s1; ++i) {
            const Step& s = w.steps[i];
            const int vi = (int) i, pass = g.visits[i].pass;
            expect(card_of[(size_t) g.visits[i].layer] == sg.card, "a step on its layer's card", vi);
            expect(mine[(int) s.hid] == one[(int) s.hid], "split input", vi);
            for (int j = 0; j < s.n_blocks; ++j) expect(mine[(int) s.blocks[j]] == one[(int) s.blocks[j]], "split block", vi);
            if (sg.mix_msgs[i - sg.s0]) {
                expect(s.msgs, "messages mixed on a step that takes them", vi);
                expect(mine[(int) s.bank[0]] == one[(int) s.bank[0]] && mine[(int) s.bank[1]] == one[(int) s.bank[1]], "split bank", vi);
                mixed[sg.card] = pass;
            }
            if (s.msgs) expect(mixed[sg.card] == pass, "this pass's messages on the card", vi);
            one[(int) s.out] = mine[(int) s.out] = vi;
        }
        next = sg.s1;
        if (sg.head) {
            expect(mine[(int) w.final_hid] == one[(int) w.final_hid], "split head input", -1);
            for (int j = 0; j < w.n_blocks; ++j) expect(mine[(int) w.blocks[j]] == one[(int) w.blocks[j]], "split head block", -1);
        }
    }
    expect(next == w.steps.size(), "every step in a segment", -1);
    // one card: one segment; a cut at a loop edge: there and back; inside the loop: three crossings a pass
    const int h = split_handoffs(g, cut);
    expect(h == (cut <= 6 || cut >= 18 ? 2 : 6), "hand-offs", cut);
}

bool write_pack_file(const std::filesystem::path& path, const std::string& meta, const std::string& layout) {
    namespace bc = basalt::core;
    const uint64_t off_meta = bc::kSectionAlign;
    const uint64_t off_layout = 2 * bc::kSectionAlign;
    const uint64_t file_bytes = off_layout + layout.size();
    std::vector<uint8_t> head((size_t) bc::kHeaderBytes, 0);
    bc::FileHeader fh{};
    std::memcpy(fh.magic, bc::kModelMagic, sizeof(bc::kModelMagic));
    fh.version = bc::kModelVersion;
    fh.n_sections = 4;
    fh.file_bytes = file_bytes;
    std::memcpy(head.data(), &fh, sizeof(fh));
    auto put_sec = [&](size_t idx, const char* name, uint64_t off, uint64_t bytes) {
        bc::SectionEntry se{};
        const size_t n = std::strlen(name);
        std::memcpy(se.name, name, n < sizeof(se.name) ? n : sizeof(se.name));
        se.offset = off;
        se.bytes = bytes;
        std::memcpy(head.data() + sizeof(bc::FileHeader) + idx * sizeof(bc::SectionEntry), &se, sizeof(se));
    };
    put_sec(0, "meta", off_meta, meta.size());
    put_sec(1, "experts.layout", off_layout, layout.size());
    put_sec(2, "experts", off_layout, 0);
    put_sec(3, "gguf", off_layout, 0);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(head.data()), (std::streamsize) head.size());
    out.seekp((std::streamoff) off_meta);
    out.write(meta.data(), (std::streamsize) meta.size());
    out.seekp((std::streamoff) off_layout);
    if (!layout.empty()) out.write(layout.data(), (std::streamsize) layout.size());
    return (bool) out;
}

std::string make_meta(int n_expert, int n_used, int n_ff_exp, const std::string& tensors_json) {
    return std::string("{\"arch\":\"inkling2\",\"gguf_kv\":{") +
           "\"inkling2.block_count\":8,"
           "\"inkling2.embedding_length\":2304,"
           "\"inkling2.attention.head_count\":24,"
           "\"inkling2.attention.head_count_kv\":8,"
           "\"inkling2.attention.key_length\":128,"
           "\"inkling2.attention.sliding_window\":1024,"
           "\"inkling2.attention.sliding_window_pattern\":[1,1,1,0,1,1,1,0],"
           "\"inkling2.attention.relative_length\":16,"
           "\"inkling2.attention.relative_extent\":1024,"
           "\"inkling2.shortconv.l_cache\":4,"
           "\"inkling2.attn_res.block_size\":2,"
           "\"inkling2.expert_count\":" + std::to_string(n_expert) + ","
           "\"inkling2.expert_used_count\":" + std::to_string(n_used) + ","
           "\"inkling2.expert_feed_forward_length\":" + std::to_string(n_ff_exp) + ","
           "\"inkling2.loop.start\":2,"
           "\"inkling2.loop.end\":6,"
           "\"inkling2.loop.count\":2,"
           "\"inkling2.loop.gate_rank\":64,"
           "\"tokenizer.ggml.tokens\":[\"a\",\"b\"]"
           "},\"tensors\":" + tensors_json + "}";
}

std::string make_layout(int layers, unsigned long long blob_bytes, int dup_layer = -1) {
    std::string s = "# experts v3\n";
    for (int l = 0; l < layers; ++l) {
        const int id = l == dup_layer ? 0 : l;
        s += std::to_string(id) + " 8 8 0 " + std::to_string(blob_bytes) + "\n";
    }
    return s;
}

void check_pack_validation() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / ("basalt_inkling2_pack_test_" + std::to_string(stamp) + ".basalt");
    struct Cleanup {
        const std::filesystem::path& p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp};

    const std::string good_tensors = "{\"token_embd.weight\":{\"type_id\":30,\"shape\":[2304,2],\"bytes\":9216,\"offset\":0}}";
    const std::string good_layout = make_layout(8, 128);
    const auto u8_path = tmp.u8string();
    const std::string path_str(reinterpret_cast<const char*>(u8_path.data()), u8_path.size());
    auto run = [&](const std::string& meta, const std::string& layout, bool want, const char* what) {
        expect(write_pack_file(tmp, meta, layout), "write synthetic pack", -1);
        Pack p;
        std::string err;
        const bool ok = open_pack(path_str, p, err);
        expect(ok == want && (want ? err.empty() && p.tensors.size() == 1 && p.experts.size() == 8 : !err.empty()), what, -1);
    };

    run(make_meta(32, 4, 256, good_tensors), good_layout, true, "accepts valid minimal pack");
    run(make_meta(0, 4, 256, good_tensors), good_layout, false, "rejects zero experts");
    run(make_meta(-32, 4, 256, good_tensors), good_layout, false, "rejects negative experts");
    run(make_meta(32, 0, 256, good_tensors), good_layout, false, "rejects zero used experts");
    run(make_meta(32, -1, 256, good_tensors), good_layout, false, "rejects negative used experts");
    run(make_meta(32, 4, 0, good_tensors), good_layout, false, "rejects zero expert ffn width");
    run(make_meta(32, 4, 256, "{\"bad\":{\"type_id\":0,\"bytes\":16}}"), good_layout, false, "rejects tensor missing offset");
    run(make_meta(32, 4, 256, "{\"bad\":{\"type_id\":0,\"bytes\":16,\"offset\":\"0\"}}"), good_layout, false, "rejects non-numeric tensor offset");
    run(make_meta(32, 4, 256, "{\"bad\":{\"type_id\":0,\"bytes\":16,\"offset\":-16}}"), good_layout, false, "rejects negative tensor offset");
    run(make_meta(32, 4, 256, "{\"bad\":42}"), good_layout, false, "rejects non-object tensor entry");
    run(make_meta(32, 4, 256, good_tensors), make_layout(8, 0), false, "rejects zero-byte expert blob");
    run(make_meta(32, 4, 256, good_tensors), make_layout(8, 128, 1), false, "rejects duplicate expert layer");
}

}  // namespace

// The role masks: Inkling 2 Mini at cut 12 (section 2 of the research note), and a hand-made walk over four segments
// (cards 0, 1, 0, 1) where H0 is written on card 0 and read again two segments later, one pulled role is read in its own
// segment, and BankOut is read only by the send at the end of segment 2.
void check_roles() {
    Geometry g;
    g.n_layers = 24;
    g.block = 6;
    g.loop_start = 6;
    g.loop_end = 18;
    g.loop_passes = 3;
    g.visits = loop_visits(24, 6, 18, 3);
    expect(split_roles(g, 12, 0) == 0x0F, "cut 12: card 0 keeps X0, Pre, I12a, I12b", -1);
    expect(split_roles(g, 12, 1) == 0x1F, "cut 12: card 1 keeps X0, Pre, I12a, I12b, BankOut", -1);
    auto popcount = [](uint8_t m) { int n = 0; for (; m; m >>= 1) n += m & 1; return n; };
    expect(popcount(split_roles_max(g, 0)) == 4 && popcount(split_roles_max(g, 1)) == 5, "the bound over cuts: 4 and 5 buffers", -1);
    Walk w;
    for (int i = 0; i < 5; ++i) {
        Step s;
        s.visit = i;
        w.steps.push_back(s);
    }
    w.steps[0].hid = Buf::X0;  w.steps[0].out = Buf::H0;
    w.steps[1].hid = Buf::H0;  w.steps[1].out = Buf::BankOut;
    w.steps[2].hid = Buf::H0;  w.steps[2].out = Buf::I18;
    w.steps[3].hid = Buf::H0;  w.steps[3].out = Buf::H1;
    w.steps[4].hid = Buf::BankOut; w.steps[4].out = Buf::I12a;
    const int cards[4] = {0, 1, 0, 1};
    const size_t first[5] = {0, 2, 3, 4, 5};
    std::vector<Segment> segs;
    const std::vector<std::vector<Buf>> pulls = {{}, {Buf::H0}, {Buf::I18}, {Buf::BankOut, Buf::H1}};
    for (int k = 0; k < 4; ++k) {
        Segment sg;
        sg.card = cards[k];
        sg.s0 = first[k];
        sg.s1 = first[k + 1];
        sg.pull = pulls[(size_t) k];
        sg.mix_msgs.assign(sg.s1 - sg.s0, 0);
        segs.push_back(sg);
    }
    // segment 0 holds steps 0-1 on card 0, segment 1 step 2, segment 2 step 3, segment 3 step 4
    expect(live_roles(w, segs, 0) == 0x51, "card 0 keeps X0, H0 (read two segments on) and BankOut (sent)", -1);
    expect(live_roles(w, segs, 1) == 0, "card 1 keeps nothing: every read follows its pull", -1);
}

// roll_plan at Inkling 2 Mini's cut 12 (targets {5, 23, 41, 48}: three taps and the visit count), with the drafter off, with
// the last layer on card 0, and roll_extra_max / roll_slot_seg.
void check_roll_plan() {
    Geometry g;
    g.n_layers = 24;
    g.block = 6;
    g.loop_start = 6;
    g.loop_end = 18;
    g.loop_passes = 3;
    g.visits = loop_visits(24, 6, 18, 3);
    Walk w;
    std::string err;
    expect(walk(g, w, err), "roll plan: the walk covers Mini", -1);
    auto cards_at = [&](int cut) {
        std::vector<int> card_of((size_t) g.n_layers, 0);
        for (int l = cut; l < g.n_layers; ++l) card_of[(size_t) l] = 1;
        return card_of;
    };
    const std::vector<int> targets = {5, 23, 41, 48};
    const std::vector<Segment> segs = split_walk(g, w, cards_at(12));
    const uint8_t dbl0 = live_roles(w, segs, 0), dbl1 = live_roles(w, segs, 1);
    const RollPlan p = roll_plan(g, w, segs, dbl0, dbl1, targets);
    std::printf("cut 12 RollPlan: ok=%d head=%zu head_new=%d ring={%d,%d,%d,%d} extra=%d dbl0=0x%02x dbl1=0x%02x\n", (int) p.ok,
                p.head.size(), p.head_new, p.tap_ring[0], p.tap_ring[1], p.tap_ring[2], p.tap_ring[3], p.extra, dbl0, dbl1);
    expect(p.ok, "cut 12: the plan holds", -1);
    const std::vector<Buf> want = {Buf::X0, Buf::Pre, Buf::I12a, Buf::I18, Buf::H1};
    bool same = p.head.size() == want.size();
    for (Buf b : want) same = same && std::find(p.head.begin(), p.head.end(), b) != p.head.end();
    expect(same, "cut 12: head {X0, Pre, I12a, I18, H1}", -1);
    expect(p.head_new == 1, "cut 12: one head buffer beyond the free ones", -1);
    expect(p.tap_ring[0] == 3 && p.tap_ring[1] == 2 && p.tap_ring[2] == 1 && p.tap_ring[3] == 1, "cut 12: ring {3,2,1,1}", -1);
    expect(p.extra == 4, "cut 12: extra 4", -1);

    const RollPlan off = roll_plan(g, w, segs, dbl0, dbl1, {});
    expect(off.ok && off.head.empty() && off.extra == 0 && off.tap_ring[0] == 1 && off.tap_ring[1] == 1 && off.tap_ring[2] == 1 && off.tap_ring[3] == 1,
           "drafter off: ring {1,1,1,1}, head empty, extra 0", -1);

    std::vector<int> card_bad = cards_at(12);
    card_bad[23] = 0;   // the last layer on card 0
    const std::vector<Segment> bad = split_walk(g, w, card_bad);
    expect(!roll_plan(g, w, bad, live_roles(w, bad, 0), live_roles(w, bad, 1), targets).ok, "ok is false when the last layer is on card 0", -1);

    expect(roll_extra_max(g, targets) >= 4, "roll_extra_max over the cuts is at least 4", -1);
    expect(roll_slot_seg(segs, 48) == (int) segs.size() - 1, "roll_slot_seg: the visit count is the head segment", -1);
}

int main() {
    for (int cut = 1; cut < 24; ++cut) check_split(cut);
    {
        Geometry g;
        g.n_layers = 24;
        g.block = 6;
        g.loop_start = 6;
        g.loop_end = 18;
        g.loop_passes = 3;
        g.visits = loop_visits(24, 6, 18, 3);
        Walk w;
        std::string err;
        walk(g, w, err);
        const std::vector<Segment> one = split_walk(g, w, std::vector<int>(24, 0));
        expect(one.size() == 1 && one[0].head && one[0].pull.empty() && split_handoffs(g, 0) == 0, "one card, one segment", -1);
        for (size_t i = 0; i < w.steps.size(); ++i)   // one card mixes a pass's messages at the loop's first layer, as before
            expect(one[0].mix_msgs[i] == (w.steps[i].msgs && g.visits[i].layer == g.loop_start), "one card's message mixes", (int) i);
    }
    check_roles();
    check_roll_plan();
    check(24, 6, 3);   // Inkling 2 Mini
    check(24, 6, 1);
    check(24, 6, 2);
    check(24, 6, 4);
    check(8, 2, 5);
    {   // a layout the walk does not cover
        Geometry g;
        g.n_layers = 24;
        g.block = 6;
        g.loop_start = 6;
        g.loop_end = 12;
        g.loop_passes = 2;
        g.visits = loop_visits(24, 6, 12, 2);
        Walk w;
        std::string err;
        expect(!walk(g, w, err), "refuses a loop of one block", -1);
    }
    check_pack_validation();
    if (failures) return 1;
    std::printf("inkling2 walk: ok\n");
    return 0;
}
