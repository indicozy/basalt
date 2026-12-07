// src/models/inkling2/kv_stripe_test.cpp - the two-card stripe on the CPU: the chain handoff (peer prefix over slices
// [0, 32), owner finish over [32, 64)) gives the one-card bits, and the mirror page layout is dense and in key order.
#include "basalt/models/inkling2/kv_stripe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::inkling2::kv_stripe;

namespace {
constexpr int kSlices = 64, kD = 128;

struct Chain {
    float mm, ll;
    float aa[kD];
};

// One card: the combine kernel's chain over all 64 slices, in order.
void one_pass(float t, const float* m, const float* l, const float (*acc)[kD], float& ll_out, float* aa_out) {
    float mm = t;
    for (int s = 0; s < kSlices; ++s) mm = std::fmax(mm, m[s]);
    float f[kSlices];
    for (int s = 0; s < kSlices; ++s) f[s] = std::exp(m[s] - mm);
    float ll = std::exp(t - mm);
    for (int d = 0; d < kD; ++d) aa_out[d] = 0.f;
    for (int s = 0; s < kSlices; ++s) {
        ll = std::fmaf(l[s], f[s], ll);
        for (int d = 0; d < kD; ++d) aa_out[d] = std::fmaf(acc[s][d], f[s], aa_out[d]);
    }
    ll_out = ll;
}

// Peer: slices [0, 32) with the owner's max.
Chain prefix(float t, float omax, const float* m, const float* l, const float (*acc)[kD]) {
    Chain h{};
    float mm = std::fmax(t, omax);
    for (int s = 0; s < 32; ++s) mm = std::fmax(mm, m[s]);
    float f[32];
    for (int s = 0; s < 32; ++s) f[s] = std::exp(m[s] - mm);
    float ll = std::exp(t - mm);
    for (int d = 0; d < kD; ++d) h.aa[d] = 0.f;
    for (int s = 0; s < 32; ++s) {
        ll = std::fmaf(l[s], f[s], ll);
        for (int d = 0; d < kD; ++d) h.aa[d] = std::fmaf(acc[s][d], f[s], h.aa[d]);
    }
    h.mm = mm;
    h.ll = ll;
    return h;
}

// Owner: slices [32, 64) continue the handed chain.
void finish(const Chain& h, const float* m, const float* l, const float (*acc)[kD], float& ll_out, float* aa_out) {
    float ll = h.ll;
    for (int d = 0; d < kD; ++d) aa_out[d] = h.aa[d];
    for (int s = 32; s < kSlices; ++s) {
        const float f = std::exp(m[s] - h.mm);
        ll = std::fmaf(l[s], f, ll);
        for (int d = 0; d < kD; ++d) aa_out[d] = std::fmaf(acc[s][d], f, aa_out[d]);
    }
    ll_out = ll;
}

bool chain_case(std::mt19937& rng, int kind) {
    std::uniform_real_distribution<float> u30(-30.f, 30.f), ul(0.5f, 64.f);
    std::normal_distribution<float> nd(0.f, 1.f);
    float m[kSlices], l[kSlices], acc[kSlices][kD];
    for (int s = 0; s < kSlices; ++s) m[s] = u30(rng);
    float t = u30(rng);
    for (int s = 0; s < kSlices; ++s) l[s] = ul(rng);
    for (int s = 0; s < kSlices; ++s)
        for (int d = 0; d < kD; ++d) acc[s][d] = nd(rng) * l[s];
    if (kind == 1) m[0] = 31.f;                                  // largest m at slice 0
    if (kind == 2) m[63] = 31.f;                                 // largest m at slice 63
    if (kind == 3) {                                             // sink above every m by 40
        float mx = m[0];
        for (int s = 1; s < kSlices; ++s) mx = std::fmax(mx, m[s]);
        t = mx + 40.f;
    }
    float omax = m[32];
    for (int s = 33; s < kSlices; ++s) omax = std::fmax(omax, m[s]);

    float ll1, aa1[kD], o1[kD];
    one_pass(t, m, l, acc, ll1, aa1);
    for (int d = 0; d < kD; ++d) o1[d] = aa1[d] / ll1;

    const Chain h = prefix(t, omax, m, l, acc);
    float ll2, aa2[kD], o2[kD];
    finish(h, m, l, acc, ll2, aa2);
    for (int d = 0; d < kD; ++d) o2[d] = aa2[d] / ll2;

    return std::memcmp(&ll1, &ll2, sizeof ll1) == 0 && std::memcmp(aa1, aa2, sizeof aa1) == 0 &&
           std::memcmp(o1, o2, sizeof o1) == 0;
}

bool page_layout() {
    bool ok = true;
    int64_t cnt = 0;
    for (int64_t key = 0; key < (1 << 20); ++key) {
        if (stripe_peer(key, 2048) != (((key / 64) & 63) < 32)) ok = false;
        if (stripe_peer_keys(key, 2048) != cnt) ok = false;
        if (stripe_peer(key, 2048)) {
            if (stripe_compact(key, 2048) != cnt) ok = false;
            ++cnt;
        }
    }
    const int64_t ctxs[] = {1, 2047, 2048, 2049, 4095, 4096, 4097, 12388, 65536, 175000, 500000, 1048576};
    for (int64_t c : ctxs) {
        if (stripe_cells(c, 2048) < stripe_peer_keys(c, 2048)) ok = false;
        if (stripe_cells(c, 2048) % 2048 != 0) ok = false;
    }
    if (stripe_cells(1048576, 2048) != 524288) ok = false;
    return ok;
}

// The 4.1 helpers: drop rule, peer runs (cover each key once, in order), watermark clamp, graph key bits.
bool helpers_ok(std::mt19937& rng) {
    bool ok = true;
    if (stripe_should_drop(10, 4, 6)) ok = false;
    if (!stripe_should_drop(9, 4, 6)) ok = false;
    if (stripe_should_drop(0, 0, 0)) ok = false;

    constexpr int64_t kMax = 300000;
    auto runs_case = [&](int64_t lo, int64_t hi) {
        std::vector<int> cover((size_t) kMax, 0);
        bool good = true;
        stripe_runs(lo, hi, 2048, [&](int64_t first, int64_t count) {
            if (count <= 0 || first < lo || first + count > hi) good = false;
            for (int64_t i = 0; i < count; ++i) {
                const int64_t k = first + i;
                if (k < 0 || k >= kMax) { good = false; continue; }
                ++cover[(size_t) k];
                if (stripe_compact(k, 2048) != stripe_compact(first, 2048) + i) good = false;
                if (stripe_compact(k, 2048) >= stripe_cells(hi, 2048)) good = false;
            }
        });
        for (int64_t k = std::max<int64_t>(lo, 0); k < hi; ++k)
            if (cover[(size_t) k] != (stripe_peer(k, 2048) ? 1 : 0)) good = false;
        return good;
    };
    const int64_t edges[][2] = {{0, 1}, {2047, 2049}, {2048, 4096}, {4095, 4097}, {0, kMax}};
    for (const auto& e : edges)
        if (!runs_case(e[0], e[1])) ok = false;
    for (int i = 0; i < 2000; ++i) {
        const int64_t a = (int64_t) (rng() % kMax), b = (int64_t) (rng() % kMax);
        const int64_t lo = std::min(a, b), hi = std::max(a, b) + 1;
        if (lo >= hi || hi > kMax) continue;
        if (!runs_case(lo, hi)) ok = false;
    }

    if (stripe_clamp(100, 40) != 40 || stripe_clamp(100, 400) != 100 || stripe_clamp(100, -5) != 0) ok = false;

    if (stripe_key_bits(3, false) != 0 || stripe_key_bits(0, true) != 0) ok = false;
    if (stripe_key_bits(1, true) != (1ull << 62) || stripe_key_bits(2, true) != (1ull << 63)) ok = false;
    if (stripe_key_bits(7, true) != (3ull << 62)) ok = false;
    return ok;
}

static_assert(stripe_compact(2047, 2048) == 2047, "compact");
static_assert(stripe_compact(4096, 2048) == 2048, "compact");
static_assert(!stripe_peer(2048, 2048), "peer");
static_assert(stripe_peer(4096, 2048), "peer");
static_assert(stripe_peer(4096 + 63, 64 * 8) && !stripe_peer(4096 + 512, 64 * 8), "peer, 8 slices");
static_assert(stripe_compact(4096 + 10, 512) == 512 + 10, "compact, 8 slices");
// The scatter kernel's index math (attn.cu attn_stripe_scatter_kernel) is the same expression as these helpers:
// the peer keys are the even pages (bit 11 clear), and a peer key's mirror cell drops bit 12 and keeps bits 0-10.
bool scatter_index_ok() {
    for (int64_t key = 0; key < (int64_t) 1 << 20; ++key) {
        const bool peer = ((key >> 11) & 1) == 0;
        const int64_t cell = ((key >> 12) << 11) | (key & 2047);
        if (stripe_peer(key, 2048) != peer) return false;
        if (peer && stripe_compact(key, 2048) != cell) return false;
    }
    return true;
}

// Every peer share in kStripeShares' range (w = 64 * n keys of each 4096-key page), up to a context of 3 * 4096 + 100 keys.
// The graph key's share fields: each live card's share index at its own 3 bits, nothing for a card not live.
bool share_bits_ok() {
    bool ok = true;
    for (int n : kStripeShares) ok = ok && stripe_share_index(n) >= 0 && kStripeShares[stripe_share_index(n)] == n;
    ok = ok && stripe_share_index(31) == -1;
    if (stripe_share_bits(0, 4, 3) != 0) ok = false;
    if (stripe_share_bits(1, 4, 3) != (uint64_t) 4 << 56) ok = false;
    if (stripe_share_bits(2, 4, 3) != (uint64_t) 3 << 59) ok = false;
    if (stripe_share_bits(3, 4, 3) != (((uint64_t) 4 << 56) | ((uint64_t) 3 << 59))) ok = false;
    if (stripe_share_bits(3, 8, 8) != 0) ok = false;   // 3 bits: 8 wraps to 0, nothing leaks into the next field
    // The share fields stay clear of the live mask (62-63) and of the window bits below them.
    if (stripe_share_bits(3, 7, 7) & (3ull << 62)) ok = false;
    return ok;
}

// The share choice: the largest share whose need + main grow + keep fits the room, 0 when none does.
bool stripe_choose_ok() {
    bool ok = true;
    // need grows with the share: 32 slices need the most, 8 the least.
    const uint64_t need[5] = {1000, 800, 600, 500, 400};   // shares 32, 24, 16, 12, 8
    if (stripe_choose(2000, 0, 0, need) != 32) ok = false;       // all fit -> 32
    if (stripe_choose(1000, 0, 0, need) != 32) ok = false;       // exactly fits -> 32
    if (stripe_choose(999, 0, 0, need) != 24) ok = false;        // 32 does not fit, 24 does
    if (stripe_choose(700, 0, 0, need) != 16) ok = false;
    if (stripe_choose(450, 0, 0, need) != 8) ok = false;
    if (stripe_choose(399, 0, 0, need) != 0) ok = false;         // none fits -> 0
    if (stripe_choose(0, 0, 0, need) != 0) ok = false;
    // keep and main_grow count against the room like the mirror's need does.
    if (stripe_choose(2000, 500, 0, need) != 32) ok = false;     // 1000 + 500 fits
    if (stripe_choose(2000, 1001, 0, need) != 24) ok = false;    // 1000 + 1001 > 2000, 800 + 1001 <= 2000
    if (stripe_choose(2000, 0, 1100, need) != 24) ok = false;    // 1000 + 1100 > 2000, 800 + 1100 <= 2000
    if (stripe_choose(2000, 0, 1300, need) != 16) ok = false;    // 800 + 1300 > 2000, 600 + 1300 <= 2000
    if (stripe_choose(2000, 0, 1601, need) != 0) ok = false;     // 400 + 1601 > 2000: main grow alone leaves no share
    // Non-monotone need: 32 does not fit but 24 does, and 24 is the answer.
    const uint64_t odd[5] = {900, 100, 100, 100, 100};
    if (stripe_choose(500, 0, 0, odd) != 24) ok = false;
    return ok;
}

bool width_shares_ok() {
    bool ok = true;
    constexpr int64_t kCtx = 3 * 4096 + 100;
    for (int n : {8, 12, 16, 24, 32}) {
        const int64_t w = 64 * n;
        bool listed = false;
        for (int s : kStripeShares) listed = listed || s == n;
        if (!listed) ok = false;
        // The peer keys map one-to-one, in key order, onto [0, peer_keys).
        int64_t next = 0;
        for (int64_t key = 0; key < kCtx; ++key) {
            if (!stripe_peer(key, w)) continue;
            if (stripe_compact(key, w) != next) ok = false;
            ++next;
        }
        if (next != stripe_peer_keys(kCtx, w)) ok = false;
        // Compact is monotonic over the peer keys (implied by the above, checked on its own too).
        int64_t last = -1;
        for (int64_t key = 0; key < kCtx; ++key) {
            if (!stripe_peer(key, w)) continue;
            if (stripe_compact(key, w) <= last) ok = false;
            last = stripe_compact(key, w);
        }
        // Cells cover the peer keys at every context, in whole pages of w.
        for (int64_t ctx = 0; ctx <= kCtx; ++ctx) {
            if (stripe_cells(ctx, w) < stripe_peer_keys(ctx, w)) ok = false;
            if (stripe_cells(ctx, w) % w != 0) ok = false;
        }
        // A run is contiguous in the mirror and covers exactly the peer keys.
        int64_t covered = 0;
        stripe_runs(0, kCtx, w, [&](int64_t first, int64_t count) {
            covered += count;
            for (int64_t i = 0; i < count; ++i) {
                if (!stripe_peer(first + i, w)) ok = false;
                if (stripe_compact(first + i, w) != stripe_compact(first, w) + i) ok = false;
            }
        });
        if (covered != stripe_peer_keys(kCtx, w)) ok = false;
    }
    // w = 2048 gives the old expressions: the peer bit and the cell of every peer key, the cells and the peer keys of every context.
    constexpr int64_t kW = 2048;
    for (int64_t key = 0; key < kCtx; ++key) {
        const bool old_peer = ((key >> 11) & 1) == 0;
        if (stripe_peer(key, kW) != old_peer) ok = false;
        if (old_peer && stripe_compact(key, kW) != (((key >> 12) << 11) | (key & 2047))) ok = false;
    }
    for (int64_t c = 0; c <= kCtx; ++c) {
        if (stripe_cells(c, kW) != (((c + 4095) >> 12) << 11)) ok = false;
        if (stripe_peer_keys(c, kW) != (((c >> 12) << 11) + ((c & 4095) < 2048 ? (c & 4095) : 2048))) ok = false;
    }
    return ok;
}
}  // namespace

int main() {
    int failures = 0;
    std::mt19937 rng(20261207u);
    int cases = 0, bad = 0;
    for (int i = 0; i < 2000; ++i, ++cases)
        if (!chain_case(rng, 0)) ++bad;
    for (int kind = 1; kind <= 3; ++kind)
        for (int i = 0; i < 100; ++i, ++cases)
            if (!chain_case(rng, kind)) ++bad;
    if (bad == 0) {
        std::printf("chain handoff: %d cases bitwise\n", cases);
    } else {
        std::printf("chain handoff: FAIL (%d of %d cases differ)\n", bad, cases);
        ++failures;
    }
    if (page_layout()) {
        std::printf("page layout: ok\n");
    } else {
        std::printf("page layout: FAIL\n");
        ++failures;
    }
    if (helpers_ok(rng)) {
        std::printf("kv_stripe helpers: ok\n");
    } else {
        std::printf("kv_stripe helpers: FAIL\n");
        ++failures;
    }
    if (scatter_index_ok()) {
        std::printf("scatter index math: ok\n");
    } else {
        std::printf("scatter index math: FAIL\n");
        ++failures;
    }
    if (width_shares_ok()) {
        std::printf("peer widths 8-32 slices: ok\n");
    } else {
        std::printf("peer widths 8-32 slices: FAIL\n");
        ++failures;
    }
    if (share_bits_ok()) {
        std::printf("graph key share bits: ok\n");
    } else {
        std::printf("graph key share bits: FAIL\n");
        ++failures;
    }
    if (stripe_choose_ok()) {
        std::printf("share choice: ok\n");
    } else {
        std::printf("share choice: FAIL\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}
