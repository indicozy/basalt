// src/models/inkling2/prompt.cpp - the prompt path of an Inkling 2 session. A read of more rows than a decode window runs in
// chunks of up to kPromptChunk rows (kWidePromptChunk for a long read with room for it), each one forward through the visits of
// walk.hpp over chunk-wide row buffers: the Q8_0 projections and the experts are MMQ products on the int8 tensor cores (the
// experts grouped by expert and read in place), the router's scores and the loop controllers' products run on the tf32 tensor
// cores, the attention flash style over the caches (kernels/attn_prompt.cu), the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as the decode forward leaves them: a full visit's cells, a sliding-window visit's ring
// (the chunk's keys are staged, then its last positions moved in) and the convolution rings' last kConvRing positions.
#include "models/inkling2/prompt.hpp"

#include <cassert>

#include "basalt/core/diag.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/peer_prefill_arena.hpp"
#include "models/inkling2/walk.hpp"
#include "models/inkling2/wide_chunk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;
namespace mxfp8 = basalt::prefill::mxfp8;
namespace q8 = basalt::prefill::q8;

constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr int kTypeMxfp8 = 46;
constexpr int kOut = kHeads * kHeadDim;    // the attention output's width
constexpr uint64_t kMmqSpare = 32ull << 20;   // MMQ's stream-k fixup pool
constexpr int kRoutedRows = 1024;          // a chunk of at most this many rows stages only the RAM experts it routes to
static_assert(kRoutedRows >= 16, "the routed-rows bound must hold at least a small chunk");
constexpr size_t kBesideSteps = 4;         // a chunk read beside decode windows takes the step budget every this many visits

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T> T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

// The chunk-wide buffers. The arena holds the attention's buffers, then (over them, once they are spent) the experts':
// msg, mix, pair, hid and nrm keep their places into the MLP's input, the experts' rows start at the arena's base.
struct Bufs {
    float* role[kBufs] = {};
    float* resid = nullptr;
    float *msg = nullptr, *mix = nullptr, *hid = nullptr, *nrm = nullptr;
    float *yq = nullptr, *yk = nullptr, *yv = nullptr, *q = nullptr, *r = nullptr, *sink = nullptr, *attn = nullptr, *o = nullptr;
    void* xq = nullptr;          // the experts' q8_1 rows (their input, then H)
    void *a4h = nullptr, *a4x = nullptr;   // NVFP4 experts (inside xq): H's FP4 tiles, the input's FP4 token planes
    float *gsh = nullptr, *gsx = nullptr;  // their token scales
    int32_t *tile_off = nullptr, *blk_off = nullptr;
    float *gu = nullptr, *h = nullptr, *moe = nullptr;   // gu also holds the experts' outputs, h the sum
    void* xqd = nullptr;         // a dense product's q8_1 rows
    float* rlog = nullptr;
    float* rw = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr;
    void* sort_scr = nullptr;
    void *k_stage = nullptr, *v_stage = nullptr;
    float* tap = nullptr;        // DSpark prompt tap [4][chunk][E], carved inside the lane's arena (before ident)
    int32_t *pos = nullptr, *tokd = nullptr, *ident = nullptr, *dbounds = nullptr;
    // the chunk sets (--split-pipeline: two; rolling adds set 2, the head set): set j's role, tap, pos and dbounds. The fields
    // above are the set in use (use_set). Rolling: tap_slot[i][t] is tap ring i of tap t (ring 0 is the tap block itself).
    float* roles[3][kBufs] = {};
    float* taps[2] = {};         // not carved under rolling (the rings replace them)
    int32_t* poss[3] = {};
    int32_t* dbs[3] = {};
    float* tap_slot[3][4] = {};
    int tap_ring[4] = {1, 1, 1, 1};
};

// dbl: the roles (bit i = Buf i) the second set carries a copy of; the others share set 0's buffer (live_roles).
// roll: the rolling plan (walk.hpp roll_plan) of --split-pipeline=rolling: the tap rings, the head set and set 2's buffers,
// all taken after the paired layout; null (the default) keeps the paired layout exactly.
void carve(Carve& c, Bufs& b, const Geometry& g, int chunk, bool has_tap = false, int sets = 1, uint8_t dbl = 0,
           const RollPlan* roll = nullptr) {
    const size_t E = (size_t) g.n_embd, R = (size_t) chunk, P = R * (size_t) g.n_used;
    for (float*& p : b.role) p = c.take<float>(R * E);
    b.resid = c.take<float>(R * E);
    // the attention's buffers
    const size_t arena = c.at;
    b.msg = c.take<float>(4 * R * E);
    b.mix = c.take<float>(3 * R * E);
    b.hid = c.take<float>(R * (size_t) g.gate_rank);
    b.nrm = c.take<float>(3 * R * E);
    b.yq = c.take<float>(R * kProjQ);
    b.yk = c.take<float>(R * kProjKV);
    b.yv = c.take<float>(R * kProjKV);
    b.q = c.take<float>(R * kOut);
    b.r = c.take<float>(R * kHeads * kRel);
    b.sink = c.take<float>(R * kHeads);
    b.attn = c.take<float>(R * kOut);
    b.o = c.take<float>(R * E);
    const size_t end_a = c.at;
    // the experts' buffers, from the arena's base: the MLP's input (mix, its controller, nrm) is read before any is written
    Carve x = c;
    x.at = arena;
    b.xq = x.take<uint8_t>(mmq::q8_bytes((int64_t) P, (int64_t) E));
    b.gu = x.take<float>(P * 2 * (size_t) g.n_ff_exp);
    b.h = x.take<float>(P * (size_t) g.n_ff_exp);
    b.moe = b.h;
    // the NVFP4 experts' FP4 planes take xq's place (an NVFP4 layer has no q8_1 rows)
    const size_t a4h = fp4::a4_bytes((int64_t) P, 2 * g.n_ff_exp, (int) g.n_expert), a4x = fp4::token_bytes((int64_t) R, 2 * (int64_t) E);
    if (a4h + 256 + a4x > mmq::q8_bytes((int64_t) P, (int64_t) E)) throw std::logic_error("inkling2 prompt: the FP4 planes outgrow xq");
    b.a4h = b.xq;
    b.a4x = b.xq ? (uint8_t*) b.xq + ((a4h + 255) & ~(size_t) 255) : nullptr;
    // the experts' input rows are rounded from nrm while it is read, so they end before it
    if (c.base && (uint8_t*) b.xq + mmq::q8_bytes((int64_t) P, (int64_t) E) > (uint8_t*) b.nrm)
        throw std::logic_error("inkling2 prompt: the experts' input rows overlap the MLP's normed rows");
    c.at = std::max(end_a, x.at);
    b.xqd = c.take<uint8_t>(std::max(mmq::q8_bytes((int64_t) R, std::max<int64_t>((int64_t) E, kOut)), q8::act_bytes((int64_t) R, std::max<int64_t>((int64_t) E, kOut))));
    b.rlog = c.take<float>(R * (size_t) g.n_expert);
    b.rw = c.take<float>(P);
    b.ids = c.take<int32_t>(P);
    b.bounds = c.take<int32_t>((size_t) g.n_expert + 1);
    b.tok = c.take<int32_t>(P);
    b.dst = c.take<int32_t>(P);
    b.exp = c.take<int32_t>(P);
    b.sort_scr = c.take<uint8_t>(bk::moe_sort_scratch((int) P, g.n_expert));
    const size_t row_bytes = (size_t) std::max(std::max(kv_cache_row_bytes(false, false), kv_cache_row_bytes(false, false, true)),
                                               std::max(kv_cache_row_bytes(true, false), kv_cache_row_bytes(false, true)));
    const size_t stage = (size_t) kKvHeads * R * row_bytes;   // staging must fit the widest cache format
    b.k_stage = c.take<uint8_t>(stage);
    b.v_stage = c.take<uint8_t>(stage);
    b.tap = has_tap ? c.take<float>(4 * R * E) : nullptr;
    b.pos = c.take<int32_t>(R);
    b.tokd = c.take<int32_t>(R);
    b.ident = c.take<int32_t>(P);
    b.dbounds = c.take<int32_t>(2);
    b.gsh = c.take<float>(fp4::scale_count((int64_t) P, (int) g.n_expert));
    b.gsx = c.take<float>(R);
    b.tile_off = c.take<int32_t>((size_t) g.n_expert + 1);
    b.blk_off = c.take<int32_t>((size_t) g.n_expert + 1);
    // set 0 is the set in use; a second set (sets == 2) is carved after the layout above, so sets == 1 keeps the layout
    for (int i = 0; i < kBufs; ++i) b.roles[0][i] = b.role[i];
    b.taps[0] = b.tap;
    b.poss[0] = b.pos;
    b.dbs[0] = b.dbounds;
    if (sets == 2) {
        for (int i = 0; i < kBufs; ++i) b.roles[1][i] = (dbl >> i & 1) ? c.take<float>(R * E) : b.roles[0][i];
        b.taps[1] = has_tap && !roll ? c.take<float>(4 * R * E) : nullptr;
        b.poss[1] = c.take<int32_t>(R);
        b.dbs[1] = c.take<int32_t>(2);
    }
    if (roll) {
        // the tap rings: ring 0 of tap t is the tap block's t-th slot, the other rings are carved here
        for (int t = 0; t < 4; ++t) {
            b.tap_ring[t] = roll->tap_ring[t];
            for (int i = 0; i < 3; ++i) b.tap_slot[i][t] = nullptr;
            b.tap_slot[0][t] = has_tap ? b.tap + (size_t) t * R * E : nullptr;
            for (int i = 1; i < b.tap_ring[t]; ++i) b.tap_slot[i][t] = has_tap ? c.take<float>(R * E) : nullptr;
        }
        // the head set (set 2): the roles card 0 does not keep twice (ascending, dead during the head) first, then new buffers
        std::vector<float*> free_roles;
        for (int r = 0; r < kBufs; ++r)
            if (!((dbl >> r) & 1)) free_roles.push_back(b.roles[0][r]);
        for (int i = 0; i < kBufs; ++i) b.roles[2][i] = nullptr;
        size_t next = 0;
        for (Buf h : roll->head) {
            float* p = next < free_roles.size() ? free_roles[next] : c.take<float>(R * E);
            ++next;
            b.roles[2][(int) h] = p;
        }
        b.poss[2] = c.take<int32_t>(R);
        b.dbs[2] = c.take<int32_t>(2);
    }
}

// Makes chunk set j the one the chunk's code reads (role, tap, pos, dbounds).
inline void use_set(Bufs& b, int j) {
    for (int i = 0; i < kBufs; ++i) b.role[i] = b.roles[j][i];
    if (j < 2) b.tap = b.taps[j];   // set 2 (the head set) has no tap: the rings are bound by select_roll
    b.pos = b.poss[j];
    b.dbounds = b.dbs[j];
}

// One card's side of the prompt path: its chunk buffers, products and stream (the first card's: the reading session's).
struct Lane {
    int device = 0;
    Bufs b;
    void* mem = nullptr;
    mmq::Context mmq;
    cudaStream_t stream = nullptr;
    cudaEvent_t hand[3] = {};     // behind the card's half of a crossing: set j's crossing (hand[2] unused so far)
    // a spill's card: the staging's copies run on `copy` while the visit before computes; `freed` follows the last spilled
    // visit's products over the staging, `staged` the next one's copies
    cudaStream_t copy = nullptr;
    cudaEvent_t freed = nullptr, staged = nullptr;
};

class Prompt final : public PromptRunner {
public:
    Prompt(InklingModel& m, cudaStream_t s) : m_(m), g_(m.geo()) { lane_[0].stream = s; }
    ~Prompt() override {   // every read synced its streams before it returned
        // the copies decode keeps in the arena go back to RAM; an upload into it that may still run keeps the arena
        if (m_.has_spill() && m_.cards() == 1 && !m_.set_prompt_arena(nullptr, 0)) return;
        for (cudaEvent_t& e : done_)
            if (e) cudaEventDestroy(e);
        for (int i = 1; i >= 0; --i) {   // both lanes: a half-open lane (a failed open) is freed too
            Lane& k = lane_[i];
            cudaSetDevice(k.device);
            stage_pool_free(i);
            if (i == 1) for (auto& row : tap_ev_) for (cudaEvent_t& e : row) if (e) cudaEventDestroy(e);
            for (int h = 0; h < 3; ++h) if (k.hand[h]) cudaEventDestroy(k.hand[h]);
            if (k.freed) cudaEventDestroy(k.freed);
            if (k.staged) cudaEventDestroy(k.staged);
            if (k.copy) cudaStreamDestroy(k.copy);
            if (i > 0 && k.stream) cudaStreamDestroy(k.stream);
            if (i == 0 && wide_va_) {
                if (wide_h_) core::vmm::unmap(wide_va_ + narrow_bytes_, wide_bytes_ - narrow_bytes_, wide_h_);
                if (narrow_h_) core::vmm::unmap(wide_va_, narrow_bytes_, narrow_h_);
                core::vmm::release_range(wide_va_, wide_bytes_);
            } else if (k.mem) {
                cudaFree(k.mem);
            }
        }
        cudaSetDevice(lane_[0].device);   // the main card's allocations
        if (hand_) cudaFreeHost(hand_);
        if (tok_host_) cudaFreeHost(tok_host_);
        for (void* q : {(void*) px_nrm_, (void*) px_ids_, (void*) px_rw_, (void*) px_out_, (void*) px_cnt_})
            if (q) cudaFreeHost(q);
        if (row_ix_) cudaFree(row_ix_);
        if (routed_ids_) cudaFreeHost(routed_ids_);
        if (arena_ids_) cudaFreeHost(arena_ids_);
        if (arena_main_dev_) cudaFree(arena_main_dev_);
        cudaSetDevice(lane_[1].device);   // the second card's one
        if (arena_peer_dev_) cudaFree(arena_peer_dev_);
        cudaSetDevice(lane_[0].device);   // leave the main card current, as the lane loop does
    }

    bool init(std::string& err) {
        sets_ = m_.cards() > 1 && basalt::core::diagnostics().split_pipeline ? 2 : 1;
        if (!walk(g_, walk_, err)) return false;
        {   // the runs of visits on each card (walk.hpp)
            std::vector<int> card_of((size_t) g_.n_layers);
            for (int l = 0; l < g_.n_layers; ++l) card_of[(size_t) l] = m_.card_of(l);
            segs_ = split_walk(g_, walk_, card_of);
        }
        if (sets_ == 2)   // the roles each card keeps a second copy of across its stage gap (walk.hpp live_roles)
            for (int c = 0; c < 2; ++c) dbl_[c] = live_roles(walk_, segs_, c);
        if (sets_ == 2 && basalt::core::diagnostics().split_pipeline == 2) {   // rolling: the drafter's tap visits, none without one
            std::vector<int> targets;
            if (m_.dspark()) targets = m_.pack().dspark.present ? m_.pack().dspark.targets : m_.pack().dflash2.targets;
            roll_plan_ = roll_plan(g_, walk_, segs_, dbl_[0], targets);
            roll_ = roll_plan_.ok;
            if (!roll_) basalt::log::info("basalt inkling2", "prompt pipeline: rolling is not possible for this layer split, the paired order runs");
        }
        for (cudaEvent_t& e : done_)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the prompt path's events";
                return false;
            }
        for (int i = lanes() - 1; i >= 0; --i) {   // the first card's last: it stays current
            cur_ = i;
            lane_[i].device = lane_device(i);
            cudaSetDevice(lane_[i].device);
            if (i > 0 && cudaStreamCreateWithFlags(&lane_[i].stream, cudaStreamNonBlocking) != cudaSuccess) {
                err = "cannot create the prompt path's second stream";
                return false;
            }
            if (cudaEventCreateWithFlags(&lane_[i].hand[0], cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the prompt path's events";
                return false;
            }
            if (sets_ == 2 && cudaEventCreateWithFlags(&lane_[i].hand[1], cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the prompt path's events";
                return false;
            }
            if (roll_ && cudaEventCreateWithFlags(&lane_[i].hand[2], cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create the prompt path's events";
                return false;
            }
            if (sets_ == 2 && i == 1) {   // the tap crossing's per-set events, recorded on card 1 (set 2 under rolling)
                for (int j = 0; j < (roll_ ? 3 : 2); ++j)
                    for (cudaEvent_t& e : tap_ev_[j])
                        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                            err = "cannot create the prompt path's events";
                            return false;
                        }
            }
            if (!init_lane(err)) return false;
        }
        {   // the peer prefill arena's pairs' real expert ids, read back for the per-chunk take (gpu-mode peer only).
            // Sized for kPromptChunk-row chunks: the wide chunk needs one card and no peer (wide_possible), so a
            // peer-mode read never takes it and its pairs never exceed kPromptChunk * n_used.
            bool any_arena = false;
            for (int l = 0; l < g_.n_layers; ++l) any_arena = any_arena || m_.layer_arena(l);
            if (any_arena && m_.peer_device() >= 0) {
                if (cudaHostAlloc((void**) &arena_ids_, (size_t) kPromptChunk * g_.n_used * 4, cudaHostAllocPortable) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot pin the peer prefill arena's expert ids";
                    return false;
                }
            }
        }
        if (m_.spill().any()) {
            if (cudaHostAlloc((void**) &routed_ids_, (size_t) kRoutedRows * g_.n_used * 4, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin the prompt path's routed slots";
                return false;
            }
            routed_.assign((size_t) g_.n_expert, 0);
        }
        // the next spilled visit after each step
        next_spill_.assign(walk_.steps.size(), -1);
        for (int si = (int) walk_.steps.size() - 1; si >= 0; --si) {
            next_spill_[(size_t) si] = first_spill_;
            if (m_.layer(g_.visits[(size_t) walk_.steps[(size_t) si].visit].layer).slot_map) first_spill_ = si;
        }
        if (first_spill_ >= 0) {
            Lane& k = lane_[0];
            if (cudaStreamCreateWithFlags(&k.copy, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.freed, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&k.staged, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot create the prompt staging's stream";
                return false;
            }
        }
        if (m_.cards() > 1) {   // the crossings' page-locked slots, then one per drafter tap
            size_t pulls = 0;
            for (const Segment& sg : segs_) pulls = std::max(pulls, sg.pull.size());
            if (roll_) pulls = std::max(pulls, roll_plan_.head.size());   // the head set's crossing
            tap_slot0_ = (int) pulls;
            hand_stride_ = (pulls + kDsTargets) * (size_t) chunk_ * g_.n_embd;   // one set's floats
            const size_t bytes = (size_t) (roll_ ? 3 : sets_) * hand_stride_ * 4;
            if (cudaHostAlloc((void**) &hand_, bytes, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin " + std::to_string(bytes >> 20) + " MiB for the layer split's prompt hand-offs";
                return false;
            }
            // page-locked token slots: one set's chunk, or four slots for the pairs' chunks (k % 4)
            const size_t tok_bytes = (size_t) (sets_ == 2 ? 4 : 1) * (size_t) chunk_ * 4;
            if (cudaHostAlloc((void**) &tok_host_, tok_bytes, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin the prompt path's token slots";
                return false;
            }
            if (roll_)   // step 6: the rolling extras
                basalt::log::info("basalt inkling2", "prompt pipeline: rolling, tap rings %d/%d/%d/%d, head set +%d buffers, pinned host %.1f MiB",
                                  roll_plan_.tap_ring[0], roll_plan_.tap_ring[1], roll_plan_.tap_ring[2], roll_plan_.tap_ring[3],
                                  roll_plan_.head_new, (double) (bytes + tok_bytes) / (double) (1 << 20));
            else if (sets_ == 2)
                basalt::log::info("basalt inkling2", "prompt pipeline: pinned host %.1f MiB (hand-offs and token slots, 2 chunk sets)",
                                  (double) (bytes + tok_bytes) / (double) (1 << 20));
        }
        return true;
    }

    // The second lane (the gpu-mode peer's card): its page-locked rows, the take-aware table buffers, and the card's stream,
    // events and products. Opened once, at the first layer whose take is non-zero -- before that layer's routing is remapped -- and
    // never before; on failure, one warning line -- a layer the peer prefill arena holds runs on the peer prefill arena below, a layer the arena does not
    // cover cannot run, and fails the read. Never throws, never fails the load.
    bool open_peer_lane() {
        if (peer_lane_open_) return true;
        if (run_from_arena_) return false;   // already warned once
        // The second lane is pinned to its card before anything allocates on it: in the peer prefill arena configuration
        // (one card) init() never assigns lane 1, so its device would otherwise be the first card's.
        lane_[1].device = lane_device(1);
        // A failed attempt left its partial allocations live: free exactly the set the destructor walks for this lane,
        // under the device that owns each, and null them, so the retry neither overwrites them nor double-frees them.
        cudaSetDevice(lane_[0].device);
        for (void* q : {(void*) px_nrm_, (void*) px_ids_, (void*) px_rw_, (void*) px_cnt_, (void*) px_out_})
            if (q) cudaFreeHost(q);
        px_nrm_ = nullptr; px_ids_ = nullptr; px_rw_ = nullptr; px_cnt_ = nullptr; px_out_ = nullptr;
        if (row_ix_) { cudaFree(row_ix_); row_ix_ = nullptr; }
        if (arena_main_dev_) { cudaFree(arena_main_dev_); arena_main_dev_ = nullptr; }
        cudaSetDevice(lane_[1].device);
        if (arena_peer_dev_) { cudaFree(arena_peer_dev_); arena_peer_dev_ = nullptr; }
        stage_pool_free(1);
        if (lane_[1].stream) { cudaStreamDestroy(lane_[1].stream); lane_[1].stream = nullptr; }
        if (lane_[1].hand[0]) { cudaEventDestroy(lane_[1].hand[0]); lane_[1].hand[0] = nullptr; }
        if (lane_[1].hand[1]) { cudaEventDestroy(lane_[1].hand[1]); lane_[1].hand[1] = nullptr; }
        if (lane_[1].mem) { cudaFree(lane_[1].mem); lane_[1].mem = nullptr; }
        cudaSetDevice(lane_[0].device);
        const size_t R = (size_t) chunk_, E = (size_t) g_.n_embd, P = R * (size_t) g_.n_used;
        constexpr unsigned flags = cudaHostAllocPortable | cudaHostAllocMapped;   // the main card's kernels write the rows there
        if (cudaHostAlloc((void**) &px_nrm_, R * E * 4, flags) != cudaSuccess ||
            cudaHostAlloc((void**) &px_ids_, P * 4, flags) != cudaSuccess ||
            cudaHostAlloc((void**) &px_rw_, P * 4, flags) != cudaSuccess ||
            cudaHostAlloc((void**) &px_cnt_, 64, flags) != cudaSuccess ||
            cudaHostAlloc((void**) &px_out_, R * E * 4, cudaHostAllocPortable) != cudaSuccess ||
            cudaMalloc((void**) &row_ix_, R * 4) != cudaSuccess) {
            run_from_arena_ = true;
            const std::string e = cudaGetErrorString(cudaGetLastError());
            lane_open_why_ = "the second card's lane could not be opened" + (e.empty() ? "" : ": " + e);
            basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
            return false;
        }
        if (cudaSetDevice(lane_[0].device) != cudaSuccess ||
            cudaMalloc((void**) &arena_main_dev_, (size_t) g_.n_expert * 4) != cudaSuccess ||
            cudaSetDevice(lane_[1].device) != cudaSuccess ||
            cudaMalloc((void**) &arena_peer_dev_, (size_t) g_.n_expert * 4) != cudaSuccess) {
            run_from_arena_ = true;
            const std::string e = cudaGetErrorString(cudaGetLastError());
            lane_open_why_ = "the second card's tables could not be opened" + (e.empty() ? "" : ": " + e);
            basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
            cur_ = 0;
            cudaSetDevice(lane_[0].device);
            return false;
        }
        cur_ = 1;
        cudaSetDevice(lane_[1].device);
        if (cudaStreamCreateWithFlags(&lane_[1].stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&lane_[1].hand[0], cudaEventDisableTiming) != cudaSuccess) {
            run_from_arena_ = true;
            const std::string e = cudaGetErrorString(cudaGetLastError());
            lane_open_why_ = "the second card's stream could not be created" + (e.empty() ? "" : ": " + e);
            basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
            cur_ = 0;
            cudaSetDevice(lane_[0].device);
            return false;
        }
        std::string err;
        if (!init_lane(err)) {
            run_from_arena_ = true;
            lane_open_why_ = "the second card's lane could not be opened" + (err.empty() ? "" : ": " + err);
            basalt::log::warn("basalt inkling2", "%s", lane_open_why_.c_str());
            cur_ = 0;
            cudaSetDevice(lane_[0].device);
            return false;
        }
        cur_ = 0;
        cudaSetDevice(lane_[0].device);
        peer_lane_open_ = true;
        return true;
    }


    // The peer prefill arena's take for one layer: the routing-free staging verdict is fixed at load; the take is not -- it is the
    // price on this chunk's real routing rows. The main card runs the untaken run (from the peer prefill arena); the second card
    // takes the rest. The take-aware tables come out of this function; the caller serves the full run with the
    // load-time map instead. Returns false when the real rows could not be read back (the read fails cleanly). A layer
    // the main card already copies in full takes nothing, whatever the price says.
    bool arena_take(const LayerWeights& w, int l, int pairs, int& take, std::vector<int32_t>& main_table, PeerTable& peer_table) {
        const int n_expert = g_.n_expert, k = g_.n_used;
        std::vector<uint8_t> peer_held_v((size_t) n_expert, 0);
        for (int e = 0; e < n_expert; ++e) peer_held_v[(size_t) e] = m_.peer_held(l, e) ? 1 : 0;
        const std::vector<int> run = peer_run_order(peer_held_v);
        const std::vector<int32_t>& slots = m_.spill().slot[(size_t) l];
        if (m_.all_copied(l)) {   // the main card already holds every expert of the layer in a copy: it runs the whole
            take = 0;             // window itself, and the readback below would only cost a sync to prove it
            main_table = main_slots(slots, run, 0);   // every slot kept: the take is zero, nothing is the peer's
            peer_table = PeerTable{};
            return true;
        }
        // The price needs this chunk's real routing, so the host waits for the router once here.
        if (cudaMemcpyAsync(arena_ids_, b().ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, strm()) != cudaSuccess ||
            cudaStreamSynchronize(strm()) != cudaSuccess) {
            fail_why_ = "the peer prefill arena's expert ids could not be read back: " + std::string(cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        std::vector<int> expert_to_j((size_t) n_expert, -1);
        for (int j = 0; j < (int) run.size(); ++j) expert_to_j[(size_t) run[j]] = j;
        std::vector<int64_t> ram_rows(run.size(), 0);
        for (int i = 0; i < pairs; ++i) {
            const int32_t e = arena_ids_[i];
            if (e >= 0 && e < n_expert && expert_to_j[(size_t) e] >= 0) ram_rows[(size_t) expert_to_j[(size_t) e]] += 1;
        }
        const LayerArgs args = build_layer_args(ram_rows, pairs, m_.ram_n(l), w.expert_stride, g_.n_embd, k);
        take = layer_arena(args, m_.peer_rates()).take;
        main_table = main_slots(slots, run, take);
        peer_table = peer_slots(slots, run, take);
        return true;
    }

    // A long read's wider chunk: on the first card alone, with the card's copies to make room from.
    bool wide_possible() const {
        return m_.copies() && m_.cards() == 1 && m_.peer_device() < 0 && core::vmm::supported();
    }

    // The current card's buffers carved over its arena at chunk_ rows, and their fixed contents.
    void carve_lane() {
        Carve c;
        c.base = static_cast<uint8_t*>(lane().mem);
        carve(c, b(), g_, chunk_, cur_ == 0 && m_.dspark() != nullptr, sets_, sets_ == 2 ? dbl_[cur_] : 0,
              roll_ && cur_ == 0 ? &roll_plan_ : nullptr);
        mmq::iota(b().ident, (int64_t) chunk_ * g_.n_used, strm());
        // the sorted entries past the ones a chunk fills (pairs another card computes are left out) read as row 0 of expert 0
        const size_t pair_bytes = (size_t) chunk_ * g_.n_used * 4;
        cudaMemsetAsync(b().tok, 0, pair_bytes, strm());
        cudaMemsetAsync(b().dst, 0, pair_bytes, strm());
        cudaMemsetAsync(b().exp, 0, pair_bytes, strm());
    }

    // A read of more than kPromptChunk rows takes kWidePromptChunk-row chunks when the card's copies make room for the rest
    // of the arena (including the wider drafter tap inside wide_va_). Before the first chunk, after the prompt loan came back;
    // false leaves the read at kPromptChunk rows.
    struct WideOps {
        Prompt& p;
        bool short_ = false;   // the card had less free memory than counted
        Take take(uint64_t bytes) { return p.m_.take_room(bytes); }
        bool give(uint64_t bytes) { return p.m_.give_room(bytes); }
        WideStep map() {
            bool out_of_memory = false;
            p.wide_h_ = core::vmm::map(p.wide_va_ + p.narrow_bytes_, p.wide_bytes_ - p.narrow_bytes_, &out_of_memory);
            if (p.wide_h_) return WideStep::Done;
            cudaGetLastError();
            short_ = out_of_memory;
            return out_of_memory ? WideStep::Short : WideStep::Broken;
        }
        bool unmap() {
            if (!core::vmm::unmap(p.wide_va_ + p.narrow_bytes_, p.wide_bytes_ - p.narrow_bytes_, p.wide_h_)) return false;
            p.wide_h_ = 0;
            return true;
        }
        WideStep tap_on() { return WideStep::Done; }
        bool tap_off() { return true; }
    };
    WideOpen widen(int n) {
        if (!wide_va_ || n <= kPromptChunk || chunk_ != kPromptChunk || m_.loaned() > 0) return WideOpen::Narrow;
        const uint64_t extra = wide_bytes_ - narrow_bytes_;
        wide_ops_.short_ = false;
        const WideOpen w = wide_.open(extra, false);
        if (wide_.stuck()) {
            m_.wedge();
            basalt::log::error("basalt inkling2", "the wide prompt chunk's memory could not be released; restart the engine");
        }
        if (w == WideOpen::Narrow && wide_ops_.short_ && !std::exchange(wide_short_, true))
            basalt::log::warn("basalt inkling2", "a long prompt read found no memory for its wider chunk: %d rows at a time",
                              kPromptChunk);
        if (w != WideOpen::Wide) return w;
        chunk_ = kWidePromptChunk;
        carve_lane();
        return w;
    }

    // After a wide read: the narrow chunk's buffers again, the extra memory back to the copies. `drained`: the read's
    // streams are confirmed idle (when not, nothing is released or touched). False when the copies did not all come back
    // or the memory stays taken. Never throws.
    bool narrow(bool drained) noexcept {
        if (!wide_.wide()) return !wide_.stuck();
        const WideClose c = wide_.close(drained);
        if (c == WideClose::Stuck) {
            m_.wedge();
            quiet_error("the wide prompt chunk's memory could not be released; restart the engine");
            return false;
        }
        chunk_ = kPromptChunk;
        recarve_ = true;
        if (c == WideClose::RestoreFailed) {
            quiet_error("the copies a long prompt read lent did not all come back");
            return false;
        }
        return true;
    }
    static void quiet_error(const char* what) noexcept {
        try {
            basalt::log::error("basalt inkling2", "%s", what);
        } catch (...) {
        }
    }

    // The current card's chunk buffers and products.
    bool init_lane(std::string& err) {
        const bool has_tap = cur_ == 0 && m_.dspark() != nullptr;
        Carve c;
        carve(c, b(), g_, chunk_, has_tap, sets_, sets_ == 2 ? dbl_[cur_] : 0, roll_ && cur_ == 0 ? &roll_plan_ : nullptr);
        if (sets_ == 2) {   // the second chunk set's share of the lane's arena (--split-pipeline)
            Carve one;
            Bufs b1;
            carve(one, b1, g_, chunk_, has_tap, 1);
            basalt::log::info("basalt inkling2", "prompt pipeline: second chunk set %.1f MiB on card %d, doubled roles 0x%02x",
                              (double) (c.at - one.at) / (double) (1 << 20), lane_device(cur_), (unsigned) dbl_[cur_]);
        }
        if (cur_ == 0 && wide_possible()) {
            // the arena in a range of the wide chunk's size, backed as far as the chunk of kPromptChunk rows needs; a long
            // read backs the rest while it runs
            Carve w;
            Bufs wb;
            carve(w, wb, g_, kWidePromptChunk, has_tap, sets_, sets_ == 2 ? dbl_[cur_] : 0);
            const uint64_t gran = core::vmm::granularity();
            narrow_bytes_ = (c.at + gran - 1) / gran * gran;
            wide_bytes_ = (w.at + gran - 1) / gran * gran;
            if (!(wide_va_ = core::vmm::reserve(wide_bytes_)) || !(narrow_h_ = core::vmm::map(wide_va_, narrow_bytes_))) {
                cudaGetLastError();
                err = "out of device memory for the prompt path (" + std::to_string(c.at >> 20) + " MiB)";
                return false;
            }
            lane().mem = wide_va_;
        } else if (cudaMalloc(&lane().mem, c.at) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for the prompt path (" + std::to_string(c.at >> 20) + " MiB)";
            return false;
        }
        carve_lane();
        // the arena before `ident` (the one buffer set once) is scratch outside a prompt: decode may keep expert copies there
        // (InklingModel::set_prompt_arena); not under gpu-mode peer, which reads the zeros above
        if (cur_ == 0 && m_.has_spill() && m_.cards() == 1 && m_.peer_device() < 0)
            m_.set_prompt_arena(static_cast<uint8_t*>(lane().mem), (uint64_t) (reinterpret_cast<uint8_t*>(b().ident) - static_cast<uint8_t*>(lane().mem)));
        // the products' tiles
        const int E = g_.n_embd, F = g_.n_ff_exp;
        const auto ready = [&](int type, int64_t rows) {
            if (!mmq::fits(type, rows)) {
                err = "the prompt path's MMQ has no tile for type " + std::to_string(type) + " at " + std::to_string(rows) + " rows";
                return false;
            }
            mmq::load(type, rows);
            return true;
        };
        for (int l = 0; l < g_.n_layers; ++l) {
            const LayerWeights& w = m_.layer(l);
            if (!lane_runs(l)) continue;
            if (w.gu_type == kTypeMxfp8 && w.d_type == kTypeMxfp8 && mxfp8_shape()) continue;
            if (!ready(w.gu_type, 2 * (int64_t) F) || !ready(w.d_type, E)) {
                (void) cudaStreamSynchronize(strm());
                return false;
            }
        }
        if (cudaStreamSynchronize(strm()) != cudaSuccess) {
            err = "the prompt path's setup failed";
            return false;
        }
        return true;
    }

    model::Result read(const model::PrefillRequest& r, std::vector<int32_t>& hist, const std::vector<VisitCache>& caches,
                       DsparkHook& dspark, void* stream, const Prepare& prepare, int slot) override {
        bind(caches, dspark, stream);
        beside_ = r.beside;
        struct Alone {
            bool& b;
            ~Alone() { b = false; }
        } alone{beside_};
        return run(r.tokens, nullptr, r.n_tokens, r.pos, r, hist, 0, prepare, slot);
    }

    model::Result read_rows(const float* rows, int n, int64_t pos, int32_t pad, std::vector<int32_t>& hist,
                            const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream,
                            const Prepare& prepare, int slot) override {
        bind(caches, dspark, stream);
        model::PrefillRequest r;
        r.n_tokens = n;
        r.pos = pos;
        return run(nullptr, rows, n, pos, r, hist, pad, prepare, slot);
    }

private:
    // The second lane: the layer split's card, or gpu-mode peer's, which runs its experts' pairs of every layer that has some.
    int lanes() const { return m_.cards() > 1 ? 2 : (peer_lane_open_ ? 2 : 1); }
    int lane_device(int i) const { return i == 0 ? m_.card_device(0) : m_.cards() > 1 ? m_.card_device(1) : m_.peer_device(); }
    bool lane_runs(int l) const { return m_.cards() > 1 ? m_.card_of(l) == cur_ : cur_ == 0 || m_.peer_n(l) > 0; }
    Lane& lane() { return lane_[cur_]; }
    Bufs& b() { return lane_[cur_].b; }
    cudaStream_t strm() const { return lane_[cur_].stream; }
    float* buf(Buf x) { return b().role[(int) x]; }
    void bind(const std::vector<VisitCache>& caches, DsparkHook& dspark, void* stream) {
        run_from_arena_ = false;   // the latch is per-read: a later read may retry the lane
        lane_open_why_.clear();
        vc_ = &caches;
        ds_ = &dspark;
        cur_ = 0;
        lane_[0].stream = (cudaStream_t) stream;
        if (m_.cards() > 1) {   // the second card after whatever the session queued (its windows' second-card work)
            cudaEventRecord(lane_[0].hand[0], lane_[0].stream);
            cudaSetDevice(lane_[1].device);
            cudaStreamWaitEvent(lane_[1].stream, lane_[0].hand[0], 0);
            cudaSetDevice(lane_[0].device);
        }
    }
    // The layer split: the chunk crosses from card `from` to segment `next`'s card. send() copies the row buffers that
    // `next` reads off `from`, through the page-locked slots, and records the event the receiver waits on.
    void send(int from, const Segment& next, int rows, int j = 0) {
        Lane& a = lane_[from];
        const size_t n = (size_t) rows * g_.n_embd, slot = (size_t) chunk_ * g_.n_embd;
        float* hand = hand_ + (size_t) j * hand_stride_;   // set j's crossing
        cudaSetDevice(a.device);
        for (size_t i = 0; i < next.pull.size(); ++i)
            cudaMemcpyAsync(hand + i * slot, a.b.role[(int) next.pull[i]], n * 4, cudaMemcpyDeviceToHost, a.stream);
        cudaEventRecord(a.hand[j], a.stream);
    }
    // recv() is the other half: segment `sg`'s card waits for the chunk sent from card `from` and takes the row buffers it reads.
    void recv(int from, const Segment& sg, int rows, int j = 0) {
        Lane& a = lane_[from];
        Lane& k = lane_[sg.card];
        const size_t n = (size_t) rows * g_.n_embd, slot = (size_t) chunk_ * g_.n_embd;
        float* hand = hand_ + (size_t) j * hand_stride_;
        cudaSetDevice(k.device);
        cudaStreamWaitEvent(k.stream, a.hand[j], 0);
        for (size_t i = 0; i < sg.pull.size(); ++i)
            cudaMemcpyAsync(k.b.role[(int) sg.pull[i]], hand + i * slot, n * 4, cudaMemcpyHostToDevice, k.stream);
        cur_ = sg.card;
    }
    // DSPARK HOOK: a second-card visit's input rows to the drafter's tap on the first card
    // The event of set j's tap t: per set under two sets, the crossing's own event otherwise (one set: unchanged order).
    cudaEvent_t tap_event(int j, int t) { return sets_ == 2 ? tap_ev_[j][t] : lane_[1].hand[0]; }
    // tap_send: card 1 copies the rows to set j's tap slot t (host) and records the crossing; tap_recv: card 0 takes it.
    void tap_send(int t, const float* rows_dev, int rows, int j = 0) {
        Lane& a = lane_[1];
        const size_t n = (size_t) rows * g_.n_embd;
        float* slot = hand_ + (size_t) j * hand_stride_ + (size_t) (tap_slot0_ + t) * chunk_ * g_.n_embd;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(a.device);
        cudaMemcpyAsync(slot, rows_dev, n * 4, cudaMemcpyDeviceToHost, a.stream);
        cudaEventRecord(tap_event(j, t), a.stream);
        tap_pend_[j][t] = true;
        cudaSetDevice(prev);
    }
    void tap_recv(int t, int rows, int j = 0) {
        const size_t n = (size_t) rows * g_.n_embd;
        const float* slot = hand_ + (size_t) j * hand_stride_ + (size_t) (tap_slot0_ + t) * chunk_ * g_.n_embd;
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(lane_[0].device);
        cudaStreamWaitEvent(lane_[0].stream, tap_event(j, t), 0);
        cudaMemcpyAsync(ds_->tap(t), slot, n * 4, cudaMemcpyHostToDevice, lane_[0].stream);
        tap_pend_[j][t] = false;
        cudaSetDevice(prev);
    }

    // `n` rows (tokens, or host embedding rows) in chunks of about equal size; one chunk stays queued ahead of the host,
    // which reports a chunk once the card has run it. A read that ends any other way than its final wait (an error, an
    // exception) runs out its streams first (drain), then a wide read gives its memory back (narrow).
    model::Result run(const int32_t* tokens, const float* emb, int n, int64_t pos, const model::PrefillRequest& r,
                      std::vector<int32_t>& hist, int32_t pad, const Prepare& prepare, int slot) {
        struct TapBind {   // restores the decode tap after streams drain and narrow() completes
            Prompt* p;
            float* orig = nullptr;
            int orig_rows = 0;
            ~TapBind() {
                if (orig) p->ds_->use_tap(orig, orig_rows);
            }
        } tap_bind{this};
        struct Narrow {   // a read that ends any other way: after the drain, and only what the drain confirmed
            Prompt* p;
            ~Narrow() { (void) p->narrow(p->drained_); }
        } narrow_after{this};
        struct Guard {
            Prompt* p;
            bool armed = true;
            ~Guard() {
                if (armed) p->drained_ = p->drain();
            }
        } guard{this};
        drained_ = false;
        std::string err;
        int reported = 0, k = 0;
        prestaged_ = false;
        const bool go = !(r.stop && r.stop());
        if (go && prepare && (!prepare() || m_.wedged() || m_.loaned() > 0))
            return {model::Status::Error, "inkling2: the prompt path's memory could not be taken back"};
        if (go) {
            const WideOpen w = widen(n);
            if (w == WideOpen::Failed)
                return {model::Status::Error, "inkling2: the copies a long prompt read borrowed from could not be put back"};
            if (w == WideOpen::Wide) recarve_ = false;
            else if (std::exchange(recarve_, false)) carve_lane();
        }
        if (go && sets_ == 2) {   // the read starts on set 0 (its tap is bound below, after tap_bind saved the decode tap)
            use_set(lane_[0].b, 0);
            use_set(lane_[1].b, 0);
        }
        if (go && ds_->on() && lane_[0].b.tap) {
            tap_bind.orig = ds_->tap_base();
            assert(tap_bind.orig);   // the decode tap is bound in block form (spec 6.4)
            tap_bind.orig_rows = ds_->tap_rows();
            ds_->use_tap(lane_[0].b.tap, chunk_);
        }
        const int per = model::prefill_chunk_rows(n, chunk_, r.chunk_rows);
        // --diag-stage-timing: the split read's per-stage events (none with the flag off or one card); events are reused per read
        stage_timing_ = basalt::core::diagnostics().stage_timing && lanes() > 1;
        stage_recs_.clear();
        stage_used_[0] = stage_used_[1] = 0;
        ref_set_[0] = ref_set_[1] = false;
        host_q_ms_ = host_w_ms_ = 0.0;
        host_slow_.clear();
        if (stage_timing_) {   // each card's reference: queued first, synced, then the host clock is taken (the clocks then agree)
            int dev0 = 0;
            cudaGetDevice(&dev0);
            for (int card = 0; card < 2 && card < lanes(); ++card) {
                cudaEvent_t ref = nullptr;
                if (!stage_mark(card, ref, err)) return {model::Status::Error, "inkling2: " + err};
                const cudaError_t se = cudaEventSynchronize(ref);
                if (se != cudaSuccess) return {model::Status::Error, std::string("inkling2: stage timing reference: ") + cudaGetErrorString(se)};
                ref_ev_[card] = ref;
                t_ref_host_[card] = std::chrono::steady_clock::now();
                ref_set_[card] = true;
            }
            cudaSetDevice(dev0);
        }
        read_host_t0_ = std::chrono::steady_clock::now();
        // --prompt-timing: one log line per chunk and a tally for the read. Flag-only syncs; none when off.
        const bool timing = basalt::core::diagnostics().prompt_timing;
        int64_t lookups = 0, ram = 0, ram_bytes = 0, ahead = 0, ahead_bytes = 0;
        spilled_steps_ = 0;
        if (timing)
            for (const auto& s : walk_.steps)
                if (m_.layer(g_.visits[(size_t) s.visit].layer).slot_map) ++spilled_steps_;
        for (auto& t : line_tally_) t = {};
        for (auto& t : ahead_tally_) t = {};
        int paused = 0;
        // --split-pipeline: two chunks at a time (queue_pair) while both are long; an image read, the drafter's dump or a
        // short tail runs chunk by chunk on set 0. `u` counts queued units (a pair or a chunk), `k` chunks.
        const bool pipe = sets_ == 2 && segs_.size() > 1 && emb == nullptr && tokens != nullptr && !ds_->dumping();
        int u = 0;
        // --prompt-timing: when the last round wait returned, and the previous unit's rows (a rolling round's time is the gap between waits)
        auto t_wait_prev = std::chrono::steady_clock::now();
        int prev_unit = 0;
        for (auto& row : tap_pend_) for (bool& p : row) p = false;
        pend[0].c = pend[1].c = -1;
        for (int t0 = 0; go && t0 < n; ++u) {
            if (u > 0 && r.stop && r.stop()) break;
            if (t0 > 0 && r.yield && r.yield->requested && r.yield->requested(t0, per)) {
                paused = t0;
                break;
            }
            const int rows = std::min(per, n - t0);
            const int rows1 = std::min(per, n - t0 - rows);   // the chunk after (0: none)
            const bool pair = pipe && rows > kRoutedRows && rows1 > kRoutedRows;
            const bool roll_now = pair && roll_;   // rolling: the pair is a round (queue_round), its notes come a round later
            const int unit = rows + (pair ? rows1 : 0);
            const auto t_chunk = std::chrono::steady_clock::now();
            const int64_t copies0 = timing ? m_.card_copies() : 0;
            const int32_t* tk[2] = {tokens ? tokens + t0 : nullptr, tokens ? tokens + t0 + rows : nullptr};
            const int rr[2] = {rows, rows1};
            const int64_t pp[2] = {pos + t0, pos + t0 + rows};
            if (roll_now) {
                if (!host_timed(stage_timing_, host_q_ms_, [&] { return queue_round(tk, rr, pp, k, err); }))
                    return {model::Status::Error, "inkling2: " + err};
                for (int j = 0; j < 2; ++j) hist.insert(hist.end(), tk[j], tk[j] + rr[j]);
            } else if (pair) {
                if (!host_timed(stage_timing_, host_q_ms_, [&] { return drain_heads(err); }))
                    return {model::Status::Error, "inkling2: " + err};
                if (!host_timed(stage_timing_, host_q_ms_, [&] { return queue_pair(tk, rr, pp, k, err); }))
                    return {model::Status::Error, "inkling2: " + err};
                for (int j = 0; j < 2; ++j) {   // in chunk order, once both chunks' heads are queued
                    ds_->note(pp[j], rr[j]);
                    hist.insert(hist.end(), tk[j], tk[j] + rr[j]);
                }
            } else {
                if (!host_timed(stage_timing_, host_q_ms_, [&] { return drain_heads(err); }))
                    return {model::Status::Error, "inkling2: " + err};
                if (sets_ == 2) use_set0();
                next_long_ = t0 + per < n && std::min(per, n - t0 - per) > kRoutedRows;
                if (!host_timed(stage_timing_, host_q_ms_, [&] {
                        return chunk(tokens ? tokens + t0 : nullptr, emb ? emb + (size_t) t0 * g_.n_embd : nullptr, rows, pos + t0, err);
                    }))
                    return {model::Status::Error, "inkling2: " + err};
                ds_->note(pos + t0, rows);
                if (tokens) hist.insert(hist.end(), tokens + t0, tokens + t0 + rows);
                else hist.insert(hist.end(), (size_t) rows, pad);
            }
            // a rolling round records no done_ of its own: the next round (or drain_heads) records done_[u % 2] (F3).
            const bool wait = u > 0;
            if (host_timed(stage_timing_, host_w_ms_, [&] {
                    return (!roll_now && !ok(cudaEventRecord(done_[u % 2], strm()))) ||
                           (wait && !ok(cudaEventSynchronize(done_[(u - 1) % 2])));
                }))
                return {model::Status::Error, std::string("inkling2: a prompt chunk's completion could not be waited for: ") +
                                                  cudaGetErrorString(fail_)};
            const auto t_wait = std::chrono::steady_clock::now();   // wait: the wait above returned, so round u-1 is done on the cards
            if (timing) {   // this unit's own event: its time, and the staging it queued (a rolling round has none: its time is queue time)
                if (host_timed(stage_timing_, host_w_ms_, [&] { return !roll_now && !ok(cudaEventSynchronize(done_[u % 2])); }))
                    return {model::Status::Error, std::string("inkling2: a prompt chunk's timing wait failed: ") + cudaGetErrorString(fail_)};
                // a rolling round: the gap between consecutive round waits, i.e. round u-1's work on the cards (no sync added)
                const double ms = roll_now ? (u > 0 ? std::chrono::duration<double, std::milli>(t_wait - t_wait_prev).count() : 0.0)
                                           : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_chunk).count();
                if (wait) t_wait_prev = t_wait;
                std::string in_line;
                int64_t chunk_ahead = 0;
                for (int c = 0; c < m_.cards(); ++c) {
                    char b[96];
                    std::snprintf(b, sizeof b, "%s card %d %lld experts (%.1f MiB)", c ? "," : "", c, (long long) line_tally_[c].ram,
                                  line_tally_[c].ram_bytes / 1048576.0);
                    in_line += b;
                    chunk_ahead += ahead_tally_[c].ram;
                    ram += line_tally_[c].ram;
                    ram_bytes += line_tally_[c].ram_bytes;
                    ahead += ahead_tally_[c].ram;
                    ahead_bytes += ahead_tally_[c].ram_bytes;
                }
                lookups += (int64_t) unit * g_.n_used * spilled_steps_;
                char rows_s[48];
                if (pair) std::snprintf(rows_s, sizeof rows_s, "%d+%d", rows, rows1);
                else std::snprintf(rows_s, sizeof rows_s, "%d", rows);
                char word_s[48], idx_s[24], time_s[80];
                if (roll_now) {   // the line's round N times round N-1 on the cards; its rate uses N-1's rows
                    std::snprintf(word_s, sizeof word_s, "round (rolling) %d", u);
                    std::snprintf(idx_s, sizeof idx_s, "%d,%d", k, k + 1);
                    if (u > 0) std::snprintf(time_s, sizeof time_s, "%.1f ms (cards, round %d)", ms, u - 1);
                    else std::snprintf(time_s, sizeof time_s, "0.0 ms (cards, no round before 0)");
                } else {
                    std::snprintf(word_s, sizeof word_s, "%s", pair ? "pair" : "chunk");
                    std::snprintf(idx_s, sizeof idx_s, "%d", k);
                    std::snprintf(time_s, sizeof time_s, "%.1f ms", ms);
                }
                const int64_t rate_rows = roll_now ? prev_unit : unit;
                basalt::log::info("basalt inkling2",
                                  "prompt %s slot %d #%s [%lld,%lld) rows %s: %s, %.0f tok/s, card copies %lld -> %lld, "
                                  "staged in line from RAM:%s, ahead %lld experts",
                                  word_s, slot, idx_s, (long long) (pos + t0), (long long) (pos + t0 + unit), rows_s, time_s,
                                  ms > 0 ? rate_rows * 1000.0 / ms : 0.0, (long long) copies0, (long long) m_.card_copies(), in_line.c_str(),
                                  (long long) chunk_ahead);
                for (auto& t : line_tally_) t = {};
                for (auto& t : ahead_tally_) t = {};
            }
            if (u > 0 && r.progress) r.progress(reported);   // the unit before this one has run
            reported = t0 + unit;
            prev_unit = unit;
            t0 += unit;
            k += pair ? 2 : 1;
        }
        if (!drain_heads(err)) return {model::Status::Error, "inkling2: " + err};   // stop, yield or the end: the pending round's heads
        if (sets_ == 2) {   // both cards' streams (a pair's last work may sit on either)
            bool synced = true;
            for (int i = lanes() - 1; i >= 0; --i) {
                if (!lane_[i].stream) continue;
                cudaSetDevice(lane_[i].device);
                if (cudaStreamSynchronize(lane_[i].stream) != cudaSuccess) synced = false;
            }
            cudaSetDevice(lane_[cur_].device);
            if (!synced) return {model::Status::Error, "inkling2: the prompt failed"};
        } else if (cudaStreamSynchronize(strm()) != cudaSuccess) {
            return {model::Status::Error, "inkling2: the prompt failed"};
        }
        // a stopped read may leave the next chunk's copies queued (staging_read)
        if (lane_[0].copy && cudaStreamSynchronize(lane_[0].copy) != cudaSuccess)
            return {model::Status::Error, "inkling2: the prompt staging failed"};
        if (stage_timing_) stage_report();
        if (!narrow(true)) return {model::Status::Error, "inkling2: a long prompt read's borrowed memory did not all come back"};
        guard.armed = false;
        // The resident share (x% of the lookups) needs each pair's expert read back from the card: not counted, no sync for it.
        if (timing && spilled_steps_ > 0)
            basalt::log::info("basalt inkling2",
                              "experts (prompt): %lld lookups, %lld staged in line from RAM (%.1f MiB), %lld staged ahead (%.1f MiB), "
                              "%lld loaned",
                              (long long) lookups, (long long) ram, ram_bytes / 1048576.0, (long long) ahead, ahead_bytes / 1048576.0,
                              (long long) m_.loaned());
        if (r.progress && reported > 0) r.progress(reported);
        if (paused > 0) {
            r.yield->tokens = paused;
            r.yield->chunk_rows = per;
        }
        return {};
    }
    // A failed read: every stream it queued work on runs out before the staging, the chunk buffers or a card copy it reads
    // can be used again. When one cannot, the engine ends without the CUDA teardown, which would wait for that work
    // (core::gpu_left_running).
    bool drain() noexcept {
        bool out = true;
        for (int i = m_.cards() - 1; i >= 0; --i) {
            Lane& k = lane_[i];
            if (cudaSetDevice(k.device) != cudaSuccess) {
                out = false;
                continue;
            }
            if (k.copy && cudaStreamSynchronize(k.copy) != cudaSuccess) out = false;
            if (cudaStreamSynchronize(k.stream) != cudaSuccess) out = false;
        }
        cur_ = 0;
        if (cudaSetDevice(lane_[0].device) != cudaSuccess) out = false;
        cudaGetLastError();
        if (!out) {
            basalt::core::gpu_left_running().store(true);
            quiet_error("a failed prompt read's work could not be run out");
        }
        return out;
    }
    // The first failing call's status of the read (staging_failed), for its error.
    bool ok(cudaError_t e) {
        if (e != cudaSuccess && fail_ == cudaSuccess) fail_ = e;
        return e == cudaSuccess;
    }

    // The chunk's rows on each card: their positions, the ahead staging and the embedding.
    bool begin_chunk(const int32_t* tokens, const float* emb, int rows, int64_t pos0, std::string& err) {
        const int E = g_.n_embd;
        for (int i = m_.cards() - 1; i >= 0; --i) {   // each card its rows' positions, the first card's last: it starts
            cur_ = i;
            cudaSetDevice(lane().device);
            prompt_rows(b().pos, pos0, rows, b().dbounds, strm());
        }
        // a long chunk stages every RAM expert of a spilled layer: the copies need no routing, so they run ahead on the copy
        // stream, each layer's once the spilled visit before it has read the staging. On a split a card 1 layer's copies would
        // run on card 0's copy stream, so ahead staging is for one card only.
        ahead_ = rows > kRoutedRows && first_spill_ >= 0 && m_.cards() == 1;
        fail_ = cudaSuccess;
        const bool prestaged = prestaged_;
        prestaged_ = false;
        if (ahead_ && !prestaged && !stage_ahead(first_spill_)) {
            err = staging_failed();
            return false;
        }
        float* x0 = buf(Buf::X0);
        if (emb) {
            cudaMemcpyAsync(x0, emb, (size_t) rows * E * 4, cudaMemcpyHostToDevice, strm());
        } else {
            cudaMemcpyAsync(b().tokd, tokens, (size_t) rows * 4, cudaMemcpyHostToDevice, strm());
            bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, b().tokd, rows, E, b().mix, strm());
            bk::rms_norm_rows(b().mix, m_.embed_norm(), rows, E, g_.rms_eps, x0, strm());
        }
        return true;
    }

    // --diag-stage-timing: a timing event from the lane's pool (grown in blocks of 512, kept until the lane goes), recorded on
    // the lane's stream. Recording is queued work only: no host sync. A start event (host_q given) stores the host time of its
    // queueing; the read's first start event on a card is that card's reference for the host times.
    bool stage_mark(int card, cudaEvent_t& e, std::string& err, std::chrono::steady_clock::time_point* host_q = nullptr) {
        auto& pool = stage_pool_[card];
        cudaSetDevice(lane_[card].device);
        if (stage_used_[card] == pool.size()) {
            for (int i = 0; i < 512; ++i) {
                cudaEvent_t n = nullptr;
                if (cudaEventCreateWithFlags(&n, cudaEventDefault) != cudaSuccess) {
                    err = "CUDA: stage timing event";
                    return false;
                }
                pool.push_back(n);
            }
        }
        e = pool[stage_used_[card]++];
        if (host_q) *host_q = std::chrono::steady_clock::now();
        const cudaError_t r = cudaEventRecord(e, lane_[card].stream);
        if (r != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(r);
            return false;
        }
        if (host_q && !ref_set_[card]) {
            ref_set_[card] = true;
            ref_ev_[card] = e;
            t_ref_host_[card] = *host_q;
        }
        return true;
    }

    // --diag-stage-timing: runs f and adds its host time to acc. Off: f alone, no clock read.
    template <class F>
    static bool host_timed(bool on, double& acc, F&& f) {
        if (!on) return f();
        const auto t0 = std::chrono::steady_clock::now();
        const bool r = f();
        acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return r;
    }

    // --diag-stage-timing: keeps the read's three slowest single host calls (stage / Hd), from t0 to now.
    void note_host_call(std::chrono::steady_clock::time_point t0, const char* kind, int c) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        host_slow_.push_back({ms, std::string(kind), c});
        std::sort(host_slow_.begin(), host_slow_.end(), [](const HostCall& a, const HostCall& b) { return a.ms > b.ms; });
        if (host_slow_.size() > 3) host_slow_.resize(3);
    }

    void stage_pool_free(int card) {   // the lane's timing events go with the lane
        if (stage_pool_[card].empty()) return;
        cudaSetDevice(lane_[card].device);
        for (cudaEvent_t e : stage_pool_[card]) cudaEventDestroy(e);
        stage_pool_[card].clear();
        stage_used_[card] = 0;
    }

    // Each stage with the flag on: its start and end events on its card's stream, and one record in queue order.
    bool stage(size_t gi, int c, int rows, int64_t pos0, bool pipe, int h, bool roll, std::string& err) {
        if (!stage_timing_) return stage_body(gi, c, rows, pos0, pipe, h, roll, err);
        const auto t0 = std::chrono::steady_clock::now();
        const int card = segs_[gi].card;
        cudaEvent_t s = nullptr, e = nullptr;
        std::chrono::steady_clock::time_point host_q;
        if (!stage_mark(card, s, err, &host_q)) return false;
        const bool queued = stage_body(gi, c, rows, pos0, pipe, h, roll, err);
        if (!stage_mark(card, e, err)) return false;
        char kind[16];
        std::snprintf(kind, sizeof kind, "%c%zu", static_cast<char>('A' + card), gi);
        stage_recs_.push_back({card, c, std::string(kind), s, e, host_q});
        note_host_call(t0, kind, c);
        return queued;
    }

    // --diag-stage-timing, after the read's sync. Per card, the records in queue order (a stream is FIFO, so that is its
    // stream order): busy time, and the idle gap before each stage (its start minus the previous end, at least 0), per card
    // and per kind (the stage it precedes). Events are complete after the sync, so the elapsed times need no wait.
    void stage_report() {
        int dev0 = 0;
        cudaGetDevice(&dev0);   // the read's device: the loop switches to each card and must not leave one current
        for (int card = 0; card < 2 && card < lanes(); ++card) {
            cudaSetDevice(lane_[card].device);
            struct KindTally {
                std::string kind;
                int stages = 0;
                double idle = 0, max_idle = 0, late = 0, max_late = 0, busy = 0;
            };
            std::vector<KindTally> kinds;
            cudaEvent_t first = nullptr;
            double span = 0, busy = 0, idle = 0, prev_end = 0;
            bool have_prev = false;
            for (const StageRec& r : stage_recs_) {
                if (r.card != card) continue;
                if (!first) first = r.s;
                float s_ms = 0.f, e_ms = 0.f;
                cudaEventElapsedTime(&s_ms, ref_ev_[card], r.s);
                cudaEventElapsedTime(&e_ms, ref_ev_[card], r.e);
                const double gap = have_prev ? std::max(0.0, (double) s_ms - prev_end) : 0.0;
                // the part of the gap before the host queued this stage: host times relative to the card's reference
                const double q_ms = std::chrono::duration<double, std::milli>(r.host_q - t_ref_host_[card]).count();
                const double late = have_prev ? std::max(0.0, std::min(gap, q_ms - prev_end)) : 0.0;
                const double d = (double) e_ms - (double) s_ms;
                busy += d;
                idle += gap;
                span = std::max(span, (double) e_ms);
                prev_end = e_ms;
                have_prev = true;
                KindTally* t = nullptr;
                for (KindTally& k : kinds)
                    if (k.kind == r.kind) t = &k;
                if (!t) {
                    kinds.push_back(KindTally{r.kind});
                    t = &kinds.back();
                }
                ++t->stages;
                t->idle += gap;
                t->max_idle = std::max(t->max_idle, gap);
                t->late += late;
                t->max_late = std::max(t->max_late, late);
                t->busy += d;
            }
            if (!first) continue;   // this card queued no stage in the read
            basalt::log::info("basalt inkling2",
                              "stage timing card %d: span %.2f ms, busy %.2f ms (%.1f%%; busy includes cross-card waits), idle %.2f ms", card,
                              span, busy, span > 0 ? 100.0 * busy / span : 0.0, idle);
            std::sort(kinds.begin(), kinds.end(), [](const KindTally& a, const KindTally& b) { return a.idle > b.idle; });
            for (const KindTally& k : kinds)
                basalt::log::info("basalt inkling2",
                                  "  card %d before %s: idle (nothing queued) %.2f ms over %d stages (max %.2f ms), host late %.2f ms "
                                  "(max %.2f ms), busy %.2f ms, mean %.3f ms", card, k.kind.c_str(), k.idle, k.stages, k.max_idle, k.late,
                                  k.max_late, k.busy, k.busy / k.stages);
        }
        cudaSetDevice(dev0);
        // the read's host phases: queueing (queue_round / queue_pair / chunk, and drain_heads), the done_ waits, the rest of the span
        const double span_host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - read_host_t0_).count();
        std::string slow;
        for (const HostCall& h : host_slow_) {
            char buf[80];
            std::snprintf(buf, sizeof buf, "%s%s c%d %.2f ms", slow.empty() ? "" : ", ", h.kind.c_str(), h.c, h.ms);
            slow += buf;
        }
        basalt::log::info("basalt inkling2", "stage timing host: queue %.2f ms, wait %.2f ms, other %.2f ms of span %.2f ms; slowest host calls: %s",
                          host_q_ms_, host_w_ms_, span_host - host_q_ms_ - host_w_ms_, span_host, slow.c_str());
    }

    // one segment on one card; the layer split's crossings between
    // pipe: a pair's chunk j (set j) in queue order; its taps cross when the head is queued, not before the head's visits.
    // h: the crossing / tap ring index (set j's own under the pair); roll: the last card-1 segment sends to the head set
    // (head_seg_, ring h) and the head runs later in Hd(c).
    bool stage_body(size_t gi, [[maybe_unused]] int c, int rows, int64_t pos0, bool pipe, int h, bool roll, std::string& err) {
        const int E = g_.n_embd;
        const Segment& sg = segs_[gi];
        const bool last = gi + 1 == segs_.size();
        if (gi > 0) recv(segs_[gi - 1].card, sg, rows, h);
        if (pipe && last)
            for (int t = 0; t < kDsTargets; ++t)
                if (tap_pend_[h][t]) tap_recv(t, rows, h);
        for (size_t si = sg.s0; si < sg.s1; ++si) {
            const Step& s = walk_.steps[si];
            if (beside_ && si % kBesideSteps == 0)   // a slice's share of the step budget (model/beside.hpp)
                model::beside_take(((int64_t) rows * std::min<int64_t>(kBesideSteps, (int64_t) walk_.steps.size() - (int64_t) si) +
                                    (int64_t) walk_.steps.size() - 1) / (int64_t) walk_.steps.size());
            if (const int k = ds_->slot_of_visit(s.visit); k >= 0) {   // the drafter's features: the visit's input rows
                if (cur_ == 0) cudaMemcpyAsync(ds_->tap(k), buf(s.hid), (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, strm());
                else {
                    tap_send(k, buf(s.hid), rows, h);
                    if (!pipe || last) tap_recv(k, rows, h);
                }
            }
            step_ = (int) si;
            if (!layer(s, rows, pos0)) {
                err = fail_why_.empty() ? staging_failed() : fail_why_;
                return false;
            }
        }
        if (roll && gi + 2 == segs_.size()) {   // the last card-1 segment: its rows cross to the head set (ring h)
            head_seg_.card = 0;
            head_seg_.pull = ds_->on() ? roll_plan_.head : std::vector<Buf>{};
            send(sg.card, head_seg_, rows, h);
        } else if (!last) {
            send(sg.card, segs_[gi + 1], rows, h);
        }
        if (last && ds_->on()) head_rows(rows);
        return true;
    }

    // The head block (today's last stage, card 0): every row's final normed state, then the rows' context keys and values.
    void head_rows(int rows) {
        const int E = g_.n_embd;
        MixStates st;
        for (int i = 0; i < walk_.n_blocks; ++i) st.s[st.n++] = buf(walk_.blocks[i]);
        st.s[st.n++] = buf(walk_.final_hid);
        attnres_mix(st, m_.output_query(), 1, rows, 1e-6f, b().mix, (int64_t) rows * E, strm());
        bk::rms_norm_rows(b().mix, m_.output_norm(), rows, E, g_.rms_eps, ds_->tap(kDsTargets - 1), strm());
        DsparkHook::PromptScratch ps;
        ps.mix = b().mix;
        ps.kb = b().yk;
        ps.vb = b().yv;
        ps.xq = b().xqd;
        ps.pos3 = reinterpret_cast<int32_t*>(b().rlog);
        ps.bounds = b().dbounds;
        ps.ident = b().ident;
        ds_->commit_prompt(b().pos, rows, lane().mmq, ps, strm());
    }

    // Hd(c): chunk c's head stage on the head set (rolling). Drafter off: card 0 waits for chunk c's rows from card 1 and
    // nothing else. Drafter on: the head set, chunk c's tap table and positions, card 1's rows from ring c % 3, the pending
    // taps of ring c % 3, then the head block.
    bool Hd(int c, int rows, int64_t pos0, std::string& err) {
        if (!stage_timing_) return Hd_body(c, rows, pos0, err);
        const auto t0 = std::chrono::steady_clock::now();
        cudaEvent_t s = nullptr, e = nullptr;
        std::chrono::steady_clock::time_point host_q;
        if (!stage_mark(0, s, err, &host_q)) return false;
        const bool queued = Hd_body(c, rows, pos0, err);
        if (!stage_mark(0, e, err)) return false;
        stage_recs_.push_back({0, c, std::string("Hd"), s, e, host_q});
        note_host_call(t0, "Hd", c);
        return queued;
    }

    bool Hd_body(int c, int rows, int64_t pos0, std::string& err) {
        if (!ds_->on()) {
            cudaSetDevice(lane_[0].device);
            cur_ = 0;
            const cudaError_t e = cudaStreamWaitEvent(lane_[0].stream, lane_[1].hand[c % 3], 0);
            if (e != cudaSuccess) err = std::string("CUDA: ") + cudaGetErrorString(e);
            return e == cudaSuccess;
        }
        cudaSetDevice(lane_[0].device);
        use_set(lane_[0].b, 2);
        cur_ = 0;
        use_ring_taps(c);
        prompt_rows(b().pos, pos0, rows, b().dbounds, strm());
        recv(segs_[segs_.size() - 2].card, head_seg_, rows, c % 3);
        for (int t = 0; t < kDsTargets; ++t)
            if (tap_pend_[c % 3][t]) tap_recv(t, rows, c % 3);
        head_rows(rows);
        return finish_chunk(err);
    }

    bool finish_chunk(std::string& err) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    // The chunk set j is the one queued on (both cards); the drafter's tap of set j follows it on card 0.
    void select(int j) {
        if (roll_) {
            select_roll(j);
            return;
        }
        use_set(lane_[0].b, j);
        use_set(lane_[1].b, j);
        if (ds_->on() && lane_[0].b.taps[j]) ds_->use_tap(lane_[0].b.taps[j], chunk_);
    }
    // Rolling: chunk c's set (c % 2) on both cards, and each drafter tap bound to its ring slot c % tap_ring[t] on card 0.
    void select_roll(int c) {
        const int j = c % 2;
        use_set(lane_[0].b, j);
        use_set(lane_[1].b, j);
        if (ds_->on()) use_ring_taps(c);
    }
    // The drafter's taps of chunk c: each bound to its ring slot c % tap_ring[t] on card 0.
    void use_ring_taps(int c) {
        float* s[kDsTargets];
        for (int t = 0; t < kDsTargets; ++t) s[t] = lane_[0].b.tap_slot[c % lane_[0].b.tap_ring[t]][t];
        ds_->use_tap_slots(s, chunk_);
    }
    // The sequential chunk's set 0 with its block tap (commit() reads the block form only).
    void use_set0() {
        use_set(lane_[0].b, 0);
        use_set(lane_[1].b, 0);
        if (ds_->on() && lane_[0].b.taps[0]) ds_->use_tap(lane_[0].b.taps[0], chunk_);
    }

    // A pair of chunks (set 0 and set 1, rows[j] rows at pos[j], tokens tok[j]) queued in one order on the host: each
    // chunk's embedding first, then every segment's visits for chunk 0 and then chunk 1, so each card's stream keeps
    // chunk n before n + 1. The tokens go through tok_host_ slot (k + j) % 4 (the previous pair's slots may still be read).
    bool queue_pair(const int32_t* tok[2], const int rows[2], const int64_t pos[2], int k, std::string& err) {
        for (auto& row : tap_pend_) for (bool& p : row) p = false;
        for (int j = 0; j < 2; ++j) {
            int32_t* dst = tok_host_ + (size_t) ((k + j) % 4) * chunk_;
            std::memcpy(dst, tok[j], (size_t) rows[j] * 4);
            select(j);
            if (!begin_chunk(dst, nullptr, rows[j], pos[j], err)) return false;
        }
        for (size_t gi = 0; gi < segs_.size(); ++gi)
            for (int j = 0; j < 2; ++j) {
                select(j);
                if (!stage(gi, j, rows[j], pos[j], true, j, false, err)) return false;
            }
        return finish_chunk(err);
    }

    // Rolling: chunk c's stage of segment gi on its own set and ring (c % 2, c % 3); the head segment is never staged here.
    bool stage_roll(size_t gi, int c, int rows, int64_t pos0, std::string& err) {
        select_roll(c);
        return stage(gi, c, rows, pos0, true, c % 3, true, err);
    }

    // Queues the pending round's heads Hd(c) (one round behind), records its done_ on card 0 (F3) and reports its notes.
    // Idempotent: the pending chunks are cleared before their heads are queued.
    bool drain_heads(std::string& err) {
        if (pend[0].c < 0) return true;
        const PendHead h[2] = {pend[0], pend[1]};
        pend[0].c = pend[1].c = -1;
        for (int j = 0; j < 2; ++j)
            if (!Hd(h[j].c, h[j].rows, h[j].pos0, err)) return false;
        use_set0();   // lane 0 leaves the head set (set 2) for set 0: a read or carve after this sees full roles (S4)
        cudaSetDevice(lane_[0].device);
        const cudaError_t e = cudaEventRecord(done_[(h[0].c / 2) % 2], lane_[0].stream);
        if (e != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(e);
            return false;
        }
        for (int j = 0; j < 2; ++j) ds_->note(h[j].pos0, h[j].rows);
        return true;
    }

    // Rolling round p (chunks a = 2p and b = 2p + 1) in the section 1 host order: begin(a), S(0,a), Hd(a-2); begin(b), S(0,b),
    // Hd(b-2) and done_[(p-1) % 2] on card 0; then S(gi,a), S(gi,b) for gi = 1 .. L-1. The round's heads wait in pend. A failure
    // outside Hd runs the pending heads out first (best effort).
    bool queue_round(const int32_t* tok[2], const int rows[2], const int64_t pos[2], int a, std::string& err) {
        const int p = a / 2;
        const int c[2] = {a, a + 1};
        auto fail = [&]() {
            std::string e2;
            (void) drain_heads(e2);
            return false;
        };
        int32_t* dst[2];
        for (int j = 0; j < 2; ++j) {
            dst[j] = tok_host_ + (size_t) (c[j] % 4) * chunk_;
            std::memcpy(dst[j], tok[j], (size_t) rows[j] * 4);
        }
        select_roll(c[0]);
        if (!begin_chunk(dst[0], nullptr, rows[0], pos[0], err)) return fail();
        if (!stage_roll(0, c[0], rows[0], pos[0], err)) return fail();
        if (p > 0 && !Hd(pend[0].c, pend[0].rows, pend[0].pos0, err)) return false;
        select_roll(c[1]);
        if (!begin_chunk(dst[1], nullptr, rows[1], pos[1], err)) return fail();
        if (!stage_roll(0, c[1], rows[1], pos[1], err)) return fail();
        if (p > 0) {
            if (!Hd(pend[1].c, pend[1].rows, pend[1].pos0, err)) return false;
            cudaSetDevice(lane_[0].device);
            const cudaError_t e = cudaEventRecord(done_[(p - 1) % 2], lane_[0].stream);
            if (e != cudaSuccess) {
                err = std::string("CUDA: ") + cudaGetErrorString(e);
                return false;
            }
            for (int j = 0; j < 2; ++j) {
                ds_->note(pend[j].pos0, pend[j].rows);
                pend[j].c = -1;
            }
        }
        for (size_t gi = 1; gi + 1 < segs_.size(); ++gi)
            for (int j = 0; j < 2; ++j)
                if (!stage_roll(gi, c[j], rows[j], pos[j], err)) return fail();
        if (!finish_chunk(err)) return fail();
        for (int j = 0; j < 2; ++j) pend[j] = {c[j], rows[j], pos[j]};
        return true;
    }

    // One chunk of `rows` rows at pos0..: the embedding, the visits, the caches.
    bool chunk(const int32_t* tokens, const float* emb, int rows, int64_t pos0, std::string& err) {
        if (!begin_chunk(tokens, emb, rows, pos0, err)) return false;
        for (size_t gi = 0; gi < segs_.size(); ++gi)
            if (!stage(gi, 0, rows, pos0, false, 0, false, err)) return false;
        return finish_chunk(err);
    }

    // x (rows of `cols` values) as MMQ's q8_1 rows for products of `type`
    void quant(const float* x, int cols, int rows, int type) { mmq::quantize(x, nullptr, b().xqd, type, cols, cols, rows, strm()); }

    // A loop controller over the chunk: out = blend(dest, msg) of stream `st` (out may be dest).
    void controller(const LayerWeights& w, int st, const float* dest, const float* msg, int rows, float* out) {
        const int rank = g_.gate_rank;
        ctrl_down_prompt(dest, msg, w.ctrl_down[st], rows, rank, b().hid, strm());
        ctrl_up_blend_prompt(dest, msg, b().hid, w.ctrl_gf[st], rows, rank, out, strm());
    }

    // All four streams' messages of the previous pass into b().msg[0..3] in one read of bank[0..1].
    void messages(const Step& s, const LayerWeights& w, int rows) {
        MixStates st;
        st.s[st.n++] = buf(s.bank[0]);
        st.s[st.n++] = buf(s.bank[1]);
        attnres_mix(st, w.msg_query, 4, rows, 1e-6f, b().msg, (int64_t) rows * g_.n_embd, strm());
    }

    // False when the experts' staging failed (nothing of the visit's experts is queued then).
    bool layer(const Step& s, int rows, int64_t pos0) {
        fail_why_.clear();   // one layer's failure reason: the chunk below reads it after this returns
        const Visit& v = g_.visits[(size_t) s.visit];
        const int l = v.layer;
        const LayerWeights& w = m_.layer(l);
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const VisitCache& c = (*vc_)[(size_t) v.slot];
        const float* hid = buf(s.hid);
        float* out = buf(s.out);
        const float* blocks[kMaxMix];
        for (int i = 0; i < s.n_blocks; ++i) blocks[i] = buf(s.blocks[i]);
        // the attention's inputs
        const float* in[3] = {hid, hid, hid};
        if (w.attn_query) {
            MixStates st;
            for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
            st.s[st.n++] = hid;
            attnres_mix(st, w.attn_query, full ? 3 : 1, rows, 1e-6f, b().mix, (int64_t) RE, strm());
            for (int j = 0; j < 3; ++j) in[j] = b().mix + (full ? j : 0) * RE;
        }
        if (s.msgs) {
            messages(s, w, rows);
            // controller j writes mix slot j; a sliding-window layer's one input feeds all three, so slot 0 goes last
            for (const int j : {1, 2, 0}) controller(w, j, in[j], b().msg + (size_t) j * RE, rows, b().mix + (size_t) j * RE);
            for (int j = 0; j < 3; ++j) in[j] = b().mix + (size_t) j * RE;
        }
        const bool one = !full && in[0] == in[1] && in[1] == in[2];
        // the projections: fused RMSNorm + Q8 planes quantization into b().xqd, then 2-CTA TMA prefill::q8 GEMM
        const int8_t* proj_c = reinterpret_cast<const int8_t*>(w.proj);
        if (one) {
            rms_norm_q8_planes_prompt(in[0], w.attn_norm, rows, g_.rms_eps, b().xqd, strm());
            const q8::Segment segs[3] = {
                {proj_c, kProjQ, w.proj_q_sc_t, b().yq, kProj},
                {proj_c + (size_t) kRowK * (size_t) E, kProjKV, w.proj_k_sc_t, b().yq + kProjQ, kProj},
                {proj_c + (size_t) kRowV * (size_t) E, kProjKV, w.proj_v_sc_t, b().yq + kProjQ + kProjKV, kProj},
            };
            q8::gemm_segmented(segs, 3, E, b().xqd, rows, q8::Epilogue::Store, strm());
        } else {
            const float* wn[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
            rms_norm_q8_planes_prompt(in[0], wn[0], rows, g_.rms_eps, b().xqd, strm());
            q8::gemm(proj_c, w.proj_q_sc_t, kProjQ, E, b().xqd, rows, b().yq, kProjQ, q8::Epilogue::Store, strm());
            rms_norm_q8_planes_prompt(in[1], wn[1], rows, g_.rms_eps, b().xqd, strm());
            q8::gemm(proj_c + (size_t) kRowK * (size_t) E, w.proj_k_sc_t, kProjKV, E, b().xqd, rows, b().yk, kProjKV,
                     q8::Epilogue::Store, strm());
            rms_norm_q8_planes_prompt(in[2], wn[2], rows, g_.rms_eps, b().xqd, strm());
            q8::gemm(proj_c + (size_t) kRowV * (size_t) E, w.proj_v_sc_t, kProjKV, E, b().xqd, rows, b().yv, kProjKV,
                     q8::Epilogue::Store, strm());
        }
        // convolutions, clips and the keys: a sliding-window visit stages the chunk's own, a full visit writes its cells
        const bool fp8 = m_.cache_fp8() || (m_.cache_nvfp4() && c.ring);
        const bool int8 = m_.cache_int8();
        const bool nvfp4 = m_.cache_nvfp4() && !c.ring;
        AttnPrep ap;
        ap.yq = b().yq;
        ap.yk = one ? b().yq + kProjQ : b().yk;
        ap.yv = one ? b().yq + kProjQ + kProjKV : b().yv;
        if (one) ap.ldq = ap.ldk = ap.ldv = kProj;
        ap.pos = b().pos;
        ap.full = full;
        ap.k_conv = w.k_conv;
        ap.v_conv = w.v_conv;
        ap.q_scale = w.q_clip;
        ap.r_scale = w.r_clip;
        ap.qk_clip = g_.qk_clip;
        ap.rel_clip = g_.rel_clip;
        ap.eps = g_.rms_eps;
        ap.log_floor = g_.log_floor;
        ap.log_alpha = g_.log_alpha;
        ap.k_ring = c.k_ring;
        ap.v_ring = c.v_ring;
        ap.k_cache = c.ring ? b().k_stage : c.k;
        ap.v_cache = c.ring ? b().v_stage : c.v;
        ap.cap = c.ring ? chunk_ : c.cap;
        ap.fp8 = fp8;
        ap.int8 = int8;
        ap.nvfp4 = nvfp4;
        ap.q = b().q;
        ap.r = b().r;
        ap.sink = b().sink;
        attn_prepare(ap, rows, strm());
        AttnPromptArgs aa;
        aa.q = b().q;
        aa.r = b().r;
        aa.sink = b().sink;
        aa.rel_table = w.rel_table;
        aa.pos0 = pos0;
        aa.k_cache = c.k;
        aa.v_cache = c.v;
        aa.cap = c.cap;
        aa.k_chunk = ap.k_cache;
        aa.v_chunk = ap.v_cache;
        aa.chunk_cap = ap.cap;
        aa.fp8 = fp8;
        aa.int8 = int8;
        aa.nvfp4 = nvfp4;
        aa.window = c.ring ? g_.window : 0;
        aa.scale = 1.0f / std::sqrt((float) kHeadDim);
        attention_prompt(aa, rows, b().attn, strm());
        if (c.ring) stage_to_ring(b().k_stage, b().v_stage, chunk_, c.k, c.v, c.cap, pos0, rows,
                                  (int) std::min<int64_t>(c.cap, chunk_), kv_cache_row_bytes(fp8, int8, nvfp4), strm());
        attn_gate_q8_planes_prompt(b().attn, b().yq, one ? kProj : kProjQ, rows, b().xqd, strm());
        q8::gemm(reinterpret_cast<const int8_t*>(w.out), w.out_sc_t, E, kOut, b().xqd, rows, b().o, E,
                 q8::Epilogue::Store, strm());
        // the attention's convolution and the residual: a block's first layer starts a new sum
        const bool boundary = g_.boundary(l);
        post_conv(b().o, b().pos, w.attn_post_conv, c.a_ring, boundary ? nullptr : hid, rows, b().resid, strm());
        // the MLP's input
        MixStates st;
        for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
        if (boundary) st.s[st.n++] = hid;
        st.s[st.n++] = b().resid;
        attnres_mix(st, w.ffn_query, 1, rows, 1e-6f, b().mix, (int64_t) RE, strm());
        if (s.msgs) controller(w, 3, b().mix, b().msg + 3 * RE, rows, b().mix);
        bk::rms_norm_rows(b().mix, w.ffn_norm, rows, E, g_.rms_eps, b().nrm, strm());
        if (!experts(w, l, rows)) return false;
        post_conv(b().moe, b().pos, w.ffn_post_conv, c.m_ring, b().resid, rows, out, strm());
        return true;
    }

    // The routed experts of the chunk's normed MLP inputs (nrm) into moe: the router's scores as one product, the pairs
    // sorted by expert, the gate/up and down products per expert in two MMQ launches over the experts in place.
    bool experts(const LayerWeights& w, int l, int rows) {
        const int E = g_.n_embd, k = g_.n_used, pairs = rows * k;
        bk::f32_rows_dot(b().nrm, w.router, b().rlog, rows, g_.n_expert, E, strm());
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = k;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        bk::router_select(b().rlog, w.router_bias, rows, ra, b().ids, b().rw, strm());
        const bool arena = m_.layer_arena(l);
        const bool peer = m_.peer_runs(l);
        const int n_held = m_.peer_n(l);
        int take = 0;
        std::vector<int32_t> main_table;
        PeerTable peer_table;
        if (arena) {
            if (!arena_take(w, l, pairs, take, main_table, peer_table)) return false;
        } else if (peer) {
            take = n_held;
            peer_table.n_blobs = n_held;   // peer_map numbers the held run: the count is the map's own
        }
        if (take > 0) {   // the whole-model rule -- the lane exists when some layer keeps a non-zero take -- asked of this layer's own take
            if (run_from_arena_ || !open_peer_lane()) {
                // the lane could not open: the arena-filled layers run on the peer prefill arena; a layer the arena does not cover cannot run
                if (!arena) {   // fail the read cleanly, never compute garbage -- the request fails, the load never fails
                    fail_why_ = lane_open_why_.empty() ? "the second card's lane could not be opened" : lane_open_why_;
                    return false;
                }
                take = 0;   // the lane could not open: the peer prefill arena holds the whole run, so the full window runs
                const std::vector<int32_t>& slots = m_.spill().slot[(size_t) l];
                std::vector<uint8_t> peer_held_v((size_t) g_.n_expert, 0);
                for (int e = 0; e < g_.n_expert; ++e) peer_held_v[(size_t) e] = m_.peer_held(l, e) ? 1 : 0;
                main_table = main_slots(slots, peer_run_order(peer_held_v), 0);   // every slot kept: the mask covers the whole window
                peer_table = PeerTable{};   // nothing runs on the second card
            }
        }
        if (take == n_held) peer_table.table.clear();   // the load-time map serves the full run, the count it numbers survives
        // The main card's remap table: the whole window for no take, the second card's map for the whole run, the take-aware table for an interior take.
        const int32_t* remap_dev = take == 0 ? w.slot_full : (take == n_held ? w.slot_map : arena_main_dev_);
        if (take > 0 && take != n_held)   // an interior take: the take-aware table is uploaded once, before the plan and the remap
            if (cudaMemcpyAsync(arena_main_dev_, main_table.data(), (size_t) g_.n_expert * 4, cudaMemcpyHostToDevice, strm()) != cudaSuccess) {
                fail_why_ = "the take-aware main table could not be uploaded: " + std::string(cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        const int on_peer = take > 0 ? peer_send(w, l, rows, remap_dev, peer_table) : 0;   // the second card's rows run beside the main card's
        if (w.slot_map) {   // a layer with experts in RAM (spill.hpp): its pairs by slot (the second card's left out), its RAM experts copied into the staging
            remap_ids(b().ids, pairs, remap_dev, strm());
            if (!ahead_) {   // else the copy stream stages it (stage_ahead) and the first product waits (staged_ready)
                const uint8_t* want = nullptr;
                if (rows <= kRoutedRows) {
                    if (arena) {
                        // the take-aware mask over the pairs' real ids (the router's raw choice, not the remapped one)
                        std::vector<int32_t> raw(arena_ids_, arena_ids_ + pairs);
                        const std::vector<uint8_t> mask = want_slots(raw, main_table, g_.n_expert);
                        routed_.assign(mask.begin(), mask.end());
                        want = routed_.data();
                    } else if (!(want = routed(pairs))) return false;
                }
                if (!m_.stage(l, want, strm(), stage_verdict(arena, peer), !beside_, &line_tally_[m_.card_of(l)]) ||
                    !ok(cudaMemsetAsync(w.experts + (uint64_t) g_.n_expert * w.expert_stride, 0, kSlotGuard, strm())))
                    return false;   // the guard after the last slot: spill.hpp
            }
        }
        if (!local_experts(w, g_.n_expert, rows)) return false;
        if (on_peer > 0) peer_join(on_peer);
        return true;
    }

    // The rows with a choice on the second card, their normed rows, choices and weights to it (the main card's kernel writes them
    // to page-locked memory), which runs its experts' pairs over the same kernels into its own partial sums (the choices it has
    // no expert for are left out) and sends them back (peer_join). The rows are counted first: the plan is one small launch and
    // the host waits for it. Returns the rows sent.
    int peer_send(const LayerWeights& w, int l, int rows, const int32_t* plan_table, const PeerTable& peer_table) {
        const int k = g_.n_used;
        const Lane& m = lane_[0];
        peer_rows_plan(b().ids, rows, k, plan_table, row_ix_, px_cnt_, strm());
        cudaStreamSynchronize(strm());
        const int n = *static_cast<volatile int32_t*>(px_cnt_);
        if (n == 0) return 0;
        peer_rows_gather(b().nrm, b().ids, b().rw, k, row_ix_, n, px_nrm_, px_ids_, px_rw_, strm());
        cudaEventRecord(m.hand[0], strm());
        const size_t pairs = (size_t) n * k;
        cur_ = 1;
        cudaSetDevice(lane().device);
        cudaStreamWaitEvent(strm(), m.hand[0], 0);
        cudaMemcpyAsync(b().nrm, px_nrm_, (size_t) n * g_.n_embd * 4, cudaMemcpyHostToDevice, strm());
        cudaMemcpyAsync(b().ids, px_ids_, pairs * 4, cudaMemcpyHostToDevice, strm());
        cudaMemcpyAsync(b().rw, px_rw_, pairs * 4, cudaMemcpyHostToDevice, strm());
        LayerWeights pw = w;   // the layer's experts on this card: its own run of blobs, no staging
        pw.experts = m_.peer_base(l);
        pw.expert_stride = m_.peer_stride(l);
        pw.slot_map = nullptr;
        pw.n_spill = 0;
        const int32_t* remap;
        if (!peer_table.table.empty()) {   // an interior take: the take-aware peer table
            cudaMemcpyAsync(arena_peer_dev_, peer_table.table.data(), (size_t) g_.n_expert * 4, cudaMemcpyHostToDevice, strm());
            remap = arena_peer_dev_;
        } else {
            remap = m_.peer_map(l);
        }
        remap_ids(b().ids, pairs, remap, strm());
        local_experts(pw, peer_table.n_blobs, n);   // the peer is told the count its table numbered its blobs with: every id it sees is in range; slot_map null: always true
        cudaMemcpyAsync(px_out_, b().moe, (size_t) n * g_.n_embd * 4, cudaMemcpyDeviceToHost, strm());
        cudaEventRecord(lane().hand[0], strm());
        cur_ = 0;
        cudaSetDevice(lane().device);
        return n;
    }
    void peer_join(int n) {
        cudaStreamWaitEvent(strm(), lane_[1].hand[0], 0);
        cudaMemcpyAsync(b().gu, px_out_, (size_t) n * g_.n_embd * 4, cudaMemcpyHostToDevice, strm());   // gu is spent
        peer_rows_add(b().gu, row_ix_, n, b().moe, strm());
    }

    // The pairs of b().ids (expert slots 0..n-1, or -1 for a pair another card computes) over the experts of `w`, combined into moe.
    // False when the next spilled visit's staging failed (staging_read).
    bool local_experts(const LayerWeights& w, int n, int rows) {
        const int E = g_.n_embd, F = g_.n_ff_exp, k = g_.n_used, pairs = rows * k;
        bk::moe_sort(b().ids, rows, k, n, b().sort_scr, b().bounds, b().tok, b().dst, b().exp, strm());
        if (w.gu_type == kTypeNvfp4 && w.d_type == kTypeNvfp4 && fp4_shape()) {
            return experts_fp4(w, n, rows);
        }
        if (w.gu_type == kTypeMxfp8 && w.d_type == kTypeMxfp8 && mxfp8_shape()) {
            return experts_mxfp8(w, n, rows);
        }
        mmq::quantize(b().nrm, b().tok, b().xq, w.gu_type, E, E, pairs, strm());
        mmq::Product p;
        p.w = w.experts;
        p.type = w.gu_type;
        p.w_rows = 2 * F;
        p.w_cols = E;
        p.expert_bytes = w.expert_stride;
        p.n = n;
        p.xq = b().xq;
        p.bounds = b().bounds;
        p.ids = b().ident;
        p.total_rows = pairs;
        p.max_rows = rows;
        p.opt_rows = (pairs + n - 1) / n;
        p.dst = b().gu;
        p.ld_dst = 2 * F;
        if (!staged_ready(w)) return false;
        lane().mmq.run(p, strm());
        // an NVFP4 expert's {s_gate, s_up, s_down, 0} tail is read in its blob
        const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
        mmq::SwigluForm form;
        form.gate_softcap = g_.gate_softcap;
        form.up_softcap = g_.up_softcap;
        form.row_expert = b().exp;
        form.tail_stride = w.expert_stride;
        const bool nvfp4 = w.gu_type == kTypeNvfp4;
        mmq::swiglu(b().gu, b().h, pairs, F, false, strm(), nvfp4 ? (const float*) (w.experts + L.bytes - 16) : nullptr, nullptr, 0,
                    form);
        mmq::quantize(b().h, nullptr, b().xq, w.d_type, F, F, pairs, strm());
        mmq::Product d = p;
        d.w = w.experts + L.down_off;
        d.type = w.d_type;
        d.w_rows = E;
        d.w_cols = F;
        d.ids = b().dst;
        d.dst = b().gu;
        d.ld_dst = E;
        lane().mmq.run(d, strm());
        if (w.slot_map && !staging_read()) return false;
        moe_combine(b().gu, b().rw, rows, k, b().moe, strm(), b().ids);
        return true;
    }

    // Step si's RAM experts into the staging on the copy stream, after the products queued so far on the compute stream:
    // the copy stream waits for them, `staged` follows the copies and the guard after the layer's last slot (spill.hpp).
    // False when any of it could not be queued; `staged` then publishes nothing and the chunk fails.
    bool stage_ahead(int si) {
        Lane& k = lane();
        const int l = g_.visits[(size_t) walk_.steps[(size_t) si].visit].layer;
        const LayerWeights& w = m_.layer(l);
        return ok(cudaEventRecord(k.freed, k.stream)) && ok(cudaStreamWaitEvent(k.copy, k.freed, 0)) && m_.stage(l, nullptr, k.copy, stage_verdict(m_.layer_arena(l), m_.peer_runs(l)), !beside_, &ahead_tally_[m_.card_of(l)]) &&
               ok(cudaMemsetAsync(w.experts + (uint64_t) g_.n_expert * w.expert_stride, 0, kSlotGuard, k.copy)) &&
               ok(cudaEventRecord(k.staged, k.copy));
    }
    // Before a spilled visit's first product over the staging: on the copy stream's chunk, it waits for the copies, so the
    // sort and the activations' rounding before it run under them.
    bool staged_ready(const LayerWeights& w) { return !ahead_ || !w.slot_map || ok(cudaStreamWaitEvent(strm(), lane().staged, 0)); }
    // A spilled visit's products are queued over the staging: the chunk's next spilled visit's copies may start, or after the
    // chunk's last one, the next chunk's first when that chunk stages ahead too.
    bool staging_read() {
        if (!ahead_) return true;
        if (const int next = next_spill_[(size_t) step_]; next >= 0) return stage_ahead(next);
        if (!next_long_) return true;
        prestaged_ = true;
        return stage_ahead(first_spill_);
    }
    std::string staging_failed() {
        const cudaError_t e = fail_ != cudaSuccess ? fail_ : cudaGetLastError();
        return std::string("staging a layer's RAM experts failed") + (e != cudaSuccess ? std::string(": ") + cudaGetErrorString(e) : "");
    }

    // The slots a short chunk's pairs route to, for the staging: the host waits for the router, as a short chunk reads only a
    // part of a layer's RAM experts. The pairs' ids are slot values by now (remap_ids ran on them), which is what the
    // staging's want mask is indexed by, so they mark the mask as they are; a pair the remap left out (-1) marks nothing.
    // Null when the readback failed.
    const uint8_t* routed(int pairs) {
        if (cudaMemcpyAsync(routed_ids_, b().ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, strm()) != cudaSuccess ||
            cudaStreamSynchronize(strm()) != cudaSuccess)
            return nullptr;
        routed_.assign((size_t) g_.n_expert, 0);
        for (int i = 0; i < pairs; ++i)
            if (routed_ids_[i] >= 0 && routed_ids_[i] < g_.n_expert) routed_[(size_t) routed_ids_[i]] = 1;
        return routed_.data();
    }

    // The NVFP4 experts on the FP4 block-scaled tensor cores, the weights read once a tile in place: each activation row
    // as two FP4 terms (its rounding and the rounding of the rest, E4M3 scales per 16 under one token scale, about 8 bits;
    // one FP4 term costs KLD 0.0025 -> 0.0041), both through each weight fragment on one fp32 chain. Gate/up from the token
    // planes into H as the softcapped SwiGLU, H rounded per expert tile, then down into the pairs' rows.
    bool fp4_shape() const { return g_.n_embd == 2304 && g_.n_ff_exp == 1152 && g_.n_expert <= 1024; }
    bool mxfp8_shape() const { return g_.n_embd % 128 == 0 && g_.n_ff_exp % 128 == 0 && g_.n_expert <= 1024; }
    bool experts_mxfp8(const LayerWeights& w, int n, int rows) {
        const int E = g_.n_embd, F = g_.n_ff_exp, pairs = rows * g_.n_used;
        const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
        mxfp8::plan_blocks(b().bounds, n, b().blk_off, strm());
        mxfp8::quantize_tokens(b().nrm, rows, E, E, b().xq, strm());
        mxfp8::Product gu{};
        gu.base = w.experts;
        gu.stride = w.expert_stride;
        gu.w_off = 0;
        gu.w_rows = 2 * F;
        gu.w_cols = E;
        gu.n = n;
        gu.act = b().xq;
        gu.act_rows = rows;
        gu.bounds = b().bounds;
        gu.blk_off = b().blk_off;
        gu.blocks = mxfp8::max_blocks(pairs, n);
        gu.ids = b().tok;
        auto* h16 = reinterpret_cast<uint16_t*>(b().h);
        gu.dst_f16 = h16;
        gu.ld_dst = F;
        gu.swiglu = true;
        gu.gate_softcap = g_.gate_softcap;
        gu.up_softcap = g_.up_softcap;
        if (!staged_ready(w)) return false;
        mxfp8::run(gu, strm());
        mxfp8::quantize_f16(h16, pairs, F, F, b().xq, strm());
        mxfp8::Product d = gu;
        d.swiglu = false;
        d.ids = nullptr;
        d.w_off = L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.act = b().xq;
        d.act_rows = pairs;
        auto* gu16 = reinterpret_cast<uint16_t*>(b().gu);
        d.dst = nullptr;
        d.dst_f16 = gu16;
        d.dst_ids = b().dst;
        d.ld_dst = E;
        mxfp8::run(d, strm());
        if (w.slot_map && !staging_read()) return false;
        moe_combine_f16(gu16, b().rw, rows, g_.n_used, b().moe, strm(), b().ids);
        return true;
    }
    bool experts_fp4(const LayerWeights& w, int n, int rows) {
        const int E = g_.n_embd, F = g_.n_ff_exp, pairs = rows * g_.n_used;
        const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
        fp4::plan_blocks(b().bounds, n, b().tile_off, b().blk_off, strm());
        fp4::quantize_tokens(b().nrm, rows, E, E, b().a4x, b().gsx, strm(), true);
        fp4::Product gu;
        gu.base = w.experts;
        gu.stride = w.expert_stride;
        gu.blk_off = b().blk_off;
        gu.blocks = fp4::max_blocks(pairs, n);
        gu.n = n;
        gu.w_rows = 2 * F;
        gu.w_cols = E;
        gu.a4 = b().a4x;
        gu.gs = b().gsx;
        gu.bounds = b().bounds;
        gu.ids = b().tok;
        gu.tokens = rows;
        gu.swiglu = true;
        gu.tail_off = L.bytes - 16;
        gu.gate_softcap = g_.gate_softcap;
        gu.up_softcap = g_.up_softcap;
        auto* h16 = reinterpret_cast<uint16_t*>(b().h);
        gu.dst_f16 = h16;
        gu.ld_dst = F;
        gu.two = true;
        if (!staged_ready(w)) return false;
        fp4::run(gu, strm());
        fp4::quantize_f16(h16, b().bounds, b().tile_off, n, b().a4h, b().gsh, F, F, pairs, strm());
        fp4::Product d = gu;
        d.swiglu = false;
        d.ids = nullptr;
        d.w_off = L.down_off;
        d.w_rows = E;
        d.w_cols = F;
        d.a4 = b().a4h;
        d.gs = b().gsh;
        d.tile_off = b().tile_off;
        auto* gu16 = reinterpret_cast<uint16_t*>(b().gu);
        d.dst = nullptr;
        d.dst_f16 = gu16;
        d.dst_ids = b().dst;
        d.two = true;
        d.ld_dst = E;
        fp4::run(d, strm());
        if (w.slot_map && !staging_read()) return false;
        moe_combine_f16(gu16, b().rw, rows, g_.n_used, b().moe, strm(), b().ids);
        return true;
    }

    InklingModel& m_;
    const Geometry& g_;
    int chunk_ = kPromptChunk;   // rows of one chunk forward
    bool beside_ = false;        // the read runs beside decode windows: paced, its staging from RAM
    // the first card's arena when a long read may widen its chunk: the range, its two backings, the wide read's tap
    uint8_t* wide_va_ = nullptr;
    uint64_t narrow_bytes_ = 0, wide_bytes_ = 0;
    unsigned long long narrow_h_ = 0, wide_h_ = 0;
    bool wide_short_ = false;
    bool drained_ = false;   // the last failed read's streams were run out (drain)
    bool recarve_ = false;   // a narrowed wide read deferred carving the narrow buffers until the next narrow read
    WideOps wide_ops_{*this};
    WideChunk<WideOps> wide_{wide_ops_};
    const std::vector<VisitCache>* vc_ = nullptr;   // the reading session's caches, drafter and stream
    DsparkHook* ds_ = nullptr;
    Walk walk_;
    std::vector<Segment> segs_;   // the walk's runs of visits on each card (walk.hpp split_walk)
    uint8_t dbl_[2] = {};         // per card: the roles it keeps a second copy of under --split-pipeline (live_roles)
    Lane lane_[2];                // each card's buffers, products and stream
    int cur_ = 0;                 // the card the launches go to
    float* px_nrm_ = nullptr, *px_rw_ = nullptr, *px_out_ = nullptr;   // gpu-mode peer: page-locked rows, weights and sums crossing
    int32_t* px_ids_ = nullptr, *px_cnt_ = nullptr, *row_ix_ = nullptr;   // and the rows sent: their count (page-locked), their rows
    bool peer_lane_open_ = false;      // the second lane (the gpu-mode peer's) is open: opened on the first non-zero take
    bool run_from_arena_ = false;       // the lane could not open: this read runs on the peer prefill arena
    std::string lane_open_why_;         // the lane's real failure reason, for the read's error line
    std::string fail_why_;            // the layer's honest failure reason, for the read's error line
    int32_t* arena_ids_ = nullptr;    // page-locked: an arena-filled layer's pairs' real expert ids, read back for the take
    int32_t* arena_main_dev_ = nullptr;   // main card: the take-aware main table, uploaded for an interior take
    int32_t* arena_peer_dev_ = nullptr;   // second card: the take-aware peer table, uploaded for an interior take
    float* hand_ = nullptr;       // the layer split: page-locked slots of a chunk's rows crossing between the cards
    size_t hand_stride_ = 0;      // one chunk set's crossing floats in hand_
    int32_t* tok_host_ = nullptr; // page-locked: a chunk's tokens (4 slots under two sets, k % 4), for the pair's uploads
    int sets_ = 1;                // chunk buffer sets per card: 2 under --split-pipeline on two cards
    bool roll_ = false;           // --split-pipeline=rolling took effect: card 0's tap rings, the head set (set 2), roll_plan_
    RollPlan roll_plan_;
    Segment head_seg_;            // rolling: the head as a crossing's receiver (card 0, pull = roll_plan_.head when the drafter is on)
    struct PendHead {             // rolling: a round's chunk whose head is not queued yet (c < 0: none)
        int c = -1;
        int rows = 0;
        int64_t pos0 = 0;
    };
    PendHead pend[2];             // rolling: the last queued round's two chunks (a, b), heads queued by the next round or drain_heads
    int tap_slot0_ = 0;           // the first drafter tap's slot
    cudaEvent_t done_[2] = {};
    cudaEvent_t tap_ev_[3][kDsTargets] = {};   // card 1: set j's tap t crossed (two sets only)
    bool tap_pend_[3][kDsTargets] = {};        // set j's tap t sent and not yet received on card 0
    int32_t* routed_ids_ = nullptr;   // page-locked: a short chunk's pairs' expert ids, as the router chose them
    std::vector<uint8_t> routed_;     // [slot] whether a pair of the chunk routes to it
    std::vector<int> next_spill_;     // [step] the next step whose layer has RAM experts (-1: none)
    int first_spill_ = -1;            // the first such step
    int step_ = 0;                    // the step being queued
    bool ahead_ = false;              // this chunk stages on the copy stream (stage_ahead)
    InklingModel::StageTally line_tally_[2], ahead_tally_[2];   // --prompt-timing: the staging queued since the last chunk line, per card
    int64_t spilled_steps_ = 0;       // --prompt-timing: the walk's steps whose layer has RAM experts
    bool next_long_ = false;          // the read's next chunk stages on the copy stream too
    bool prestaged_ = false;          // the chunk before staged this chunk's first spilled visit
    // --diag-stage-timing: the read records each stage's events; the timing events are a pool per lane, reused by every read
    struct StageRec {
        int card;
        int c;
        std::string kind;   // "A<gi>" / "B<gi>" (segment gi on card 0 / 1), "Hd"
        cudaEvent_t s, e;
        std::chrono::steady_clock::time_point host_q;   // the host time the start event was queued
    };
    struct HostCall {
        double ms;
        std::string kind;
        int c;
    };
    bool stage_timing_ = false;
    std::vector<StageRec> stage_recs_;   // the read's records, in queue order
    cudaEvent_t ref_ev_[2] = {};         // each card's reference event: its read's first start event
    std::chrono::steady_clock::time_point t_ref_host_[2];   // the host time of ref_ev_
    bool ref_set_[2] = {};
    std::chrono::steady_clock::time_point read_host_t0_;   // the read's host start
    double host_q_ms_ = 0.0, host_w_ms_ = 0.0;   // the read's host time queueing, and in the done_ waits
    std::vector<HostCall> host_slow_;   // the read's three slowest single host calls
    std::vector<cudaEvent_t> stage_pool_[2];
    size_t stage_used_[2] = {};
    cudaError_t fail_ = cudaSuccess;  // the read's first failing call (ok)
};

}  // namespace

std::unique_ptr<PromptRunner> make_prompt(InklingModel& m, void* stream, std::string& err) {
    auto p = std::make_unique<Prompt>(m, (cudaStream_t) stream);
    if (!p->init(err)) return nullptr;
    return p;
}

uint64_t prompt_bytes(const Geometry& g, bool drafter, int sets, uint8_t dbl, const RollPlan* roll) {
    Carve c;
    Bufs b;
    carve(c, b, g, kPromptChunk, drafter, sets, dbl, roll);
    return (uint64_t) c.at + kMmqSpare;
}

uint64_t roll_charge_bound(const Geometry& g, bool drafter, int extra_max) {
    const uint64_t R = kPromptChunk, E = (uint64_t) g.n_embd;
    const int64_t tap_extra = drafter ? (int64_t) extra_max - 4 : 0;   // mini's 4 tap slots are dropped under roll
    return (uint64_t) std::max<int64_t>(0, tap_extra) * R * E * 4 + R * 4 + 8 + 512;
}

}  // namespace basalt::models::inkling2
