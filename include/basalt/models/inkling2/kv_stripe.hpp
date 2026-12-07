// include/basalt/models/inkling2/kv_stripe.hpp - the two-card KV stripe: which keys each card holds and where they sit.
// Host-only; the kernels' constants stay in kernels.hpp.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::inkling2 {
namespace kv_stripe {

// The index math below is also called from the device (attn.cu's stripe scatter kernel): __host__ __device__ under nvcc.
#ifdef __CUDACC__
#define KV_STRIPE_HD __host__ __device__
#else
#define KV_STRIPE_HD
#endif

constexpr int kStripeSlices = 32;            ///< the peer scans slices [0, 32), the owner [32, 64)
constexpr int64_t kStripeMinKeys = 4096;     ///< below this a row does not have all 64 slices: never stripe
/// The peer's share of each 64-slice row, in slices: a peer of n slices holds w = 64 * n keys of every 4096.
constexpr int kStripeShares[] = {32, 24, 16, 12, 8};
/// True when the peer's mirror holds `key`: the first `w` keys of its 4096-key page (w = 2048: the even pages).
KV_STRIPE_HD constexpr bool stripe_peer(int64_t key, int64_t w) { return (key & 4095) < w; }
/// The mirror cell of a peer key: each page's w keys sit back to back. With w = 2048 it is the `a.compact` remap in attn.cu.
KV_STRIPE_HD constexpr int64_t stripe_compact(int64_t key, int64_t w) { return (key >> 12) * w + (key & 4095); }
/// Mirror cells that cover a context of `ctx` keys.
constexpr int64_t stripe_cells(int64_t ctx, int64_t w) { return ((ctx + 4095) >> 12) * w; }
/// Peer keys among [0, n): the mirror cells a cache of depth n uses.
constexpr int64_t stripe_peer_keys(int64_t n, int64_t w) { return (n >> 12) * w + std::min<int64_t>(n & 4095, w); }

// The mirror on a card goes when the normal grow would have to send expert copies back to RAM.
inline bool stripe_should_drop(uint64_t room, uint64_t need, uint64_t keep_free) { return room < need + keep_free; }

// The peer keys in [lo, hi) as runs: fn(first_key, count). A run stays inside one page's first w keys,
// so stripe_compact(first_key + i, w) == stripe_compact(first_key, w) + i for i < count.
template <class F> inline void stripe_runs(int64_t lo, int64_t hi, int64_t w, F&& fn) {
    if (lo < 0) lo = 0;
    for (int64_t page = lo >> 12; (page << 12) < hi; ++page) {
        const int64_t a = std::max(lo, page << 12), b = std::min(hi, (page << 12) + w);
        if (a < b) fn(a, b - a);
    }
}

// The watermark after a writer wrote owner positions from `a` on: nothing at or past `a` is known equal any more.
inline int64_t stripe_clamp(int64_t mirror_hi, int64_t a) { return std::min(mirror_hi, std::max<int64_t>(a, 0)); }

// The two key bits of a window's graph shape: the live mirrors when the window may stripe, else 0 (today's key).
inline uint64_t stripe_key_bits(unsigned live_mask, bool window_may_stripe) {
    return window_may_stripe ? (uint64_t) (live_mask & 3u) << 62 : 0;
}

/// The index of a peer share `n` (in slices) in kStripeShares, or -1 when it is not one of them.
inline int stripe_share_index(int n) {
    for (int i = 0; i < (int) (sizeof kStripeShares / sizeof kStripeShares[0]); ++i)
        if (kStripeShares[i] == n) return i;
    return -1;
}

/// The share indices of the live mirrors, 3 bits each: card 0 at bits 56-58, card 1 at bits 59-61 (0 for a card not live).
inline uint64_t stripe_share_bits(unsigned live_mask, unsigned idx0, unsigned idx1) {
    const uint64_t b0 = (live_mask & 1u) ? (uint64_t) (idx0 & 7u) << 56 : 0;
    const uint64_t b1 = (live_mask & 2u) ? (uint64_t) (idx1 & 7u) << 59 : 0;
    return b0 | b1;
}

// need[i]: the mirror bytes still to back for share kStripeShares[i] up to the horizon.
// Returns the largest share n with need[i] + main_grow + keep <= room, or 0 when none fits.
inline int stripe_choose(uint64_t room, uint64_t keep, uint64_t main_grow, const uint64_t need[5]) {
    int best = 0;
    for (int i = 0; i < (int) (sizeof kStripeShares / sizeof kStripeShares[0]); ++i)
        if (need[i] + main_grow + keep <= room && kStripeShares[i] > best) best = kStripeShares[i];
    return best;
}

}  // namespace kv_stripe
}  // namespace basalt::models::inkling2
