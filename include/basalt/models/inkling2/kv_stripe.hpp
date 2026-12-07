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
/// True when the peer's mirror holds `key`: bit 11 clear (the even 2048-key pages).
KV_STRIPE_HD constexpr bool stripe_peer(int64_t key) { return ((key >> 11) & 1) == 0; }
/// The mirror cell of a peer key. Same expression as the `a.compact` remap in attn.cu.
KV_STRIPE_HD constexpr int64_t stripe_compact(int64_t key) { return ((key >> 12) << 11) | (key & 2047); }
/// Mirror cells that cover a context of `ctx` keys.
constexpr int64_t stripe_cells(int64_t ctx) { return ((ctx + 4095) >> 12) << 11; }
/// Peer keys among [0, n): the mirror cells a cache of depth n uses.
constexpr int64_t stripe_peer_keys(int64_t n) { return ((n >> 12) << 11) + ((n & 4095) < 2048 ? (n & 4095) : 2048); }

// The mirror on a card goes when the normal grow would have to send expert copies back to RAM.
inline bool stripe_should_drop(uint64_t room, uint64_t need, uint64_t keep_free) { return room < need + keep_free; }

// The peer keys in [lo, hi) as runs: fn(first_key, count). A run stays inside one even page (2048 keys of every 4096),
// so stripe_compact(first_key + i) == stripe_compact(first_key) + i for i < count.
template <class F> inline void stripe_runs(int64_t lo, int64_t hi, F&& fn) {
    if (lo < 0) lo = 0;
    for (int64_t page = lo >> 12; (page << 12) < hi; ++page) {
        const int64_t a = std::max(lo, page << 12), b = std::min(hi, (page << 12) + 2048);
        if (a < b) fn(a, b - a);
    }
}

// The watermark after a writer wrote owner positions from `a` on: nothing at or past `a` is known equal any more.
inline int64_t stripe_clamp(int64_t mirror_hi, int64_t a) { return std::min(mirror_hi, std::max<int64_t>(a, 0)); }

// The two key bits of a window's graph shape: the live mirrors when the window may stripe, else 0 (today's key).
inline uint64_t stripe_key_bits(unsigned live_mask, bool window_may_stripe) {
    return window_may_stripe ? (uint64_t) (live_mask & 3u) << 62 : 0;
}

}  // namespace kv_stripe
}  // namespace basalt::models::inkling2
