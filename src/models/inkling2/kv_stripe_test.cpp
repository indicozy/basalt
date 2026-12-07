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
        if (stripe_peer(key) != (((key / 64) & 63) < 32)) ok = false;
        if (stripe_peer_keys(key) != cnt) ok = false;
        if (stripe_peer(key)) {
            if (stripe_compact(key) != cnt) ok = false;
            ++cnt;
        }
    }
    const int64_t ctxs[] = {1, 2047, 2048, 2049, 4095, 4096, 4097, 65536, 175000, 500000, 1048576};
    for (int64_t c : ctxs) {
        if (stripe_cells(c) < stripe_peer_keys(c)) ok = false;
        if (stripe_cells(c) % 2048 != 0) ok = false;
    }
    if (stripe_cells(1048576) != 524288) ok = false;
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
        stripe_runs(lo, hi, [&](int64_t first, int64_t count) {
            if (count <= 0 || first < lo || first + count > hi) good = false;
            for (int64_t i = 0; i < count; ++i) {
                const int64_t k = first + i;
                if (k < 0 || k >= kMax) { good = false; continue; }
                ++cover[(size_t) k];
                if (stripe_compact(k) != stripe_compact(first) + i) good = false;
                if (stripe_compact(k) >= stripe_cells(hi)) good = false;
            }
        });
        for (int64_t k = std::max<int64_t>(lo, 0); k < hi; ++k)
            if (cover[(size_t) k] != (stripe_peer(k) ? 1 : 0)) good = false;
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

static_assert(stripe_compact(2047) == 2047, "compact");
static_assert(stripe_compact(4096) == 2048, "compact");
static_assert(!stripe_peer(2048), "peer");
static_assert(stripe_peer(4096), "peer");
// The scatter kernel's index math (attn.cu attn_stripe_scatter_kernel) is the same expression as these helpers:
// the peer keys are the even pages (bit 11 clear), and a peer key's mirror cell drops bit 12 and keeps bits 0-10.
bool scatter_index_ok() {
    for (int64_t key = 0; key < (int64_t) 1 << 20; ++key) {
        const bool peer = ((key >> 11) & 1) == 0;
        const int64_t cell = ((key >> 12) << 11) | (key & 2047);
        if (stripe_peer(key) != peer) return false;
        if (peer && stripe_compact(key) != cell) return false;
    }
    return true;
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
    return failures == 0 ? 0 : 1;
}
