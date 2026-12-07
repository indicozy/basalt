// include/basalt/models/inkling2/kv_stripe.hpp - the two-card KV stripe: which keys each card holds and where they sit.
// Host-only; the kernels' constants stay in kernels.hpp.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::inkling2 {
namespace kv_stripe {

constexpr int kStripeSlices = 32;            ///< the peer scans slices [0, 32), the owner [32, 64)
constexpr int64_t kStripeMinKeys = 4096;     ///< below this a row does not have all 64 slices: never stripe
/// True when the peer's mirror holds `key`: bit 11 clear (the even 2048-key pages).
constexpr bool stripe_peer(int64_t key) { return ((key >> 11) & 1) == 0; }
/// The mirror cell of a peer key. Same expression as the `a.compact` remap in attn.cu.
constexpr int64_t stripe_compact(int64_t key) { return ((key >> 12) << 11) | (key & 2047); }
/// Mirror cells that cover a context of `ctx` keys.
constexpr int64_t stripe_cells(int64_t ctx) { return ((ctx + 4095) >> 12) << 11; }
/// Peer keys among [0, n): the mirror cells a cache of depth n uses.
constexpr int64_t stripe_peer_keys(int64_t n) { return ((n >> 12) << 11) + ((n & 4095) < 2048 ? (n & 4095) : 2048); }

}  // namespace kv_stripe
}  // namespace basalt::models::inkling2
