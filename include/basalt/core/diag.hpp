// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts.
#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace basalt::core {

struct Diag {
    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    bool prompt_timing = false;   ///< --prompt-timing: one engine-log line per prompt chunk and a tally per prompt read (flag-only syncs)
    bool stage_timing = false;    ///< --diag-stage-timing: per-stage GPU timeline of each split prompt read (idle gaps per card and stage); also the qwen4exp serve solo window stage timer
    int split_pipeline = 2;       ///< --split-pipeline[=rolling|paired|off]: 0 off, 1 paired (two prompt chunks in flight, a second chunk set), 2 rolling (default; keeps both cards busy; reads act only on a two-card layer split)
    bool split_kv_decode = false;   ///< --split-kv-decode: decode windows scan deep nvfp4 full layers on both cards of a layer split (bit-identical; default off)
    int64_t split_kv_decode_min_keys = 65536;   ///< --split-kv-decode-min-keys N: below N keys the owner card scans alone (at least 4096)
    bool gap_warnings = false;      ///< --gap-warnings[=N|all]: a warning line per decode gap over N ms (50), rate-limited; all: no per-slot limit
    double gap_warnings_bar_ms = 50;
    bool gap_warnings_all = false;
    double trace_ring_s = 0;   ///< --trace-ring SECONDS (0-60): > 0 runs the flight recorder, dumping on request
    std::string trace_dir;     ///< --trace-dir DIR: where the dumps go (default: basalt-traces)
    double trace_gap_ms = 0;   ///< --trace-gap-ms MS: a decode gap of MS or more dumps the flight recorder (at most once a minute)
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    bool main_card_bits = false;   ///< --diag-main-card-bits: a stage on another card computes the main card's bits (its cuBLAS algorithms, the SM count its kernels plan by): the bitwise A/B of a peer or a split against one card
    std::map<std::string, double> exp;   ///< --exp NAME=V: short-lived experiment gates, removed when they resolve
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

// The value of experiment gate `name` (--exp name=V), or `def` when it was not given.
inline double exp_flag(const char* name, double def = 0.0) {
    const auto& m = diagnostics().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace basalt::core
