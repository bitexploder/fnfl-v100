#pragma once

// The FNFL runtime: request flow per slot (RS1, cut as SV1 states). SV1: the speculative loop lives here, one prefill
// and one step per call, and fnfl-drive spec and the server (fn/glue) both call it; engine owns the loaded model and the
// target (fn/runtime/target.h) of the one slot.
//
// A step (step): the bootstrap after a prompt (token zero from the retained logits, FC-RD3); then each step is d
// draft steps (SP2: the engine's setting, 1..4, default 2; d = budget - 1 when the budget is smaller), the verify
// round with the budget (B = d + 1 <= budget), and the draft's catch-up of the committed rows; a budget of 1 runs a
// generate round. Three host waits a speculative step,
// one a bootstrap or generate step. An end-of-generation token of the set ends the step: the tokens after it are not
// returned and the state is cut back to it by version (target::cut) before the catch-up, on the host after the verify
// round returned; no work is added inside a round.
//
// The engine's slot (one): prefill keeps the slot when n_reuse is its processed length (a pure extension); any other
// reuse restores the latest checkpoint at or before n_reuse and re-prefills from it, or from token 0 when none fits
// (PF1, fn/runtime/prefill.h); both run PF1's chunk loop. With no new tokens (n_tokens = 0), the last kept token is
// processed again so its logits exist (FC-PF1). truncate within the last step selects a version (target::cut), then
// the draft catches up the kept rows; deeper, the next prefill restores a checkpoint. A failed step ends the request
// with its message and forgets the checkpoints; the next prefill resets the slot (target::reset) and re-prefills.

#include "fn/kernels/samp/samp.h"
#include "fn/runtime/adaptive_depth.h" // J12
#include "fn/runtime/cascade_ngram.h"
#include "fn/runtime/cascade_chain.h" // J14
#include "fn/runtime/joint.h"
#include "fn/runtime/pace.h"
#include "fn/runtime/prefill.h"
#include "fn/runtime/state_cache.h"
#include "fn/runtime/target.h"
#include "fn/runtime/think_budget.h"
#include "fn/runtime/vision_service.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fn::model {
class model;
}

namespace fn::runtime {

enum class run_status : int32_t {
    ok,
    not_built,
    bad_request,
    error,
    cancelled,  // BG1: a prefill stopped by its progress callback
    no_context, // MU1: the KV pool cannot hold the slot's next cells (every other slot active)
};

constexpr int32_t max_step_tokens = 5; // SP2: the sampled token and up to four accepted drafts
constexpr int32_t max_spec_d = 4;      // SP2: the most drafts a speculative step proposes (fn::model::draft_max_steps)
constexpr int32_t spec_d_default = 2;  // SP2: the serving default

// one step as the host saw it
struct step_info {
    int32_t kind = 0; // 0 bootstrap, 1 generate, 2 speculative (draft step, verify, catch-up)
    int64_t n_before = 0;
    int32_t d = 0, a = 0; // the verify round's drafts and accepted drafts (before an end-of-generation cut)
    int32_t n_out = 0;    // the tokens returned (after the cut)
    int32_t prop[max_spec_d] = {-1, -1, -1, -1};
    int32_t out[max_step_tokens] = {-1, -1, -1, -1, -1};
    bool end = false;  // out[n_out - 1] is an end-of-generation token
    bool cut = false;  // the verify round's tokens were cut back to an end-of-generation token
    int32_t waits = 0; // host waits: rounds, and the cut's synchronous write
    double wall_s = 0; // host clock around the step
    // SF1: seconds from the step's start to each round's completion wait, from the host clock the round already reads
    // there (round_result::t_done_s); -1 when the step has no such round. Speculative: the draft step, verify and the
    // catch-up; bootstrap and generate: their one round
    double to_draft_s = -1, to_verify_s = -1, to_catchup_s = -1, to_one_s = -1;
    bool joint = false; // FMU2: the verify round was a joint round's lane (step_joint)
    // J10-T5b: prop[d - 1] was a cascade lookup's row, not an MTP draft (off: always false). J14 (chain mode 3):
    // the step's whole prefix was the chain's lookup links and no draft round ran
    bool cascade = false;
    // J10-C (substitute): the fired candidate's key order and lead (0 when the step has no cascade token)
    int32_t cascade_order = 0, cascade_lead = 0;
    // J14 (cascade chain): the chain's accepted link count k (0: not a chain step) and the draft passes its
    // skipped draft_step(d) would have paid (the step's would-be draft depth)
    int32_t chain_k = 0, chain_avoided = 0;
    // J17 (band gate): 1 when an armed chain-mode step was chain-eligible but --fnfl-cascade-chain-min-gen
    // refused it (the completion had generated fewer tokens); 0 everywhere else - gate off (min_gen 0), dark
    // arms, modes 0/1/2 and cascade off (off-invariance by construction)
    int32_t chain_gated = 0;
    // TTTS1 (engine_config::record_hash): the step's decision hash (the sampler record's, fn/kernels/samp/samp.h)
    uint64_t hash  = 0;
};

// between a speculative step's draft step and its verify round (fnfl-drive spec's recorded rounds); r: the draft step's
using after_draft_fn = std::function<bool(const round_result & r)>;

// J10-C (cascade substitute): run right after a speculative step's draft filled its proposals (step_propose, after
// after_draft): the engine's hook consults the slot's cascade table with a key built from the ledger tail plus the
// prefix s.prop[0 .. s.d - 2] and on a gated hit writes the candidate into s.prop[s.d - 1] with s.d unchanged
// (engine::cascade_subst, fn/runtime/cascade_ngram.h)
using draft_subst_fn = std::function<void(target & t, step_info & s)>;

// J14 (cascade chain, mode 3): run BEFORE the draft step in step_propose: the engine's hook (engine::
// cascade_chain_step) builds the gated ngram chain from the committed ledger tail (fn/runtime/cascade_chain.h)
// and writes up to cap links into links[]; returning k >= 1 replaces the draft (no draft_step - zero GPU draft
// passes; draft_n() stays at the committed position and step_close's draft_catchup advances it by the accepted
// rows - the target draft-delta contract), k == 0 leaves the step's path exactly today's
using chain_propose_fn = std::function<int32_t(target & t, int32_t cap, int32_t * links)>;

// a prompt from empty state: reset, then forced rounds over it at B <= 4 (the last the remainder), each followed by
// the draft's catch-up of its rows
bool prefill(target & t, const std::vector<int32_t> & prompt, std::string & err);
// the slot continues: its processed tokens stay (target::keep_processed), then forced rounds over tokens as prefill's
bool extend(target & t, const int32_t * tokens, int32_t n, std::string & err);
// extend's first part (PF1's pure extension): the draft caught up to N, the processed tokens kept and tokens appended
bool extend_ledger(target & t, const int32_t * tokens, int32_t n, std::string & err);
// one step of at most budget (>= 1) tokens (above); d: the drafts a speculative step proposes (SP2: 1..4);
// eog: the end-of-generation IDs; think (GLFL16 thinking budget, null: none): the proposals cut by think_cut;
// cascade_token (J10-T5b, -1 off): a lookup row appended after the MTP chain while a row is free; subst
// (J10-C, null off): a hook allowed to replace the chain's last draft slot after the draft filled the chain;
// chain (J14, null off): the mode-3 hook that builds the whole draft prefix host-side, paying no MTP draft pass
bool step(target & t, int32_t budget, int32_t d_max, const std::vector<int32_t> & eog, step_info & s,
          std::string & err, const after_draft_fn * after_draft = nullptr, int32_t cascade_token = -1,
          const draft_subst_fn * subst = nullptr, const chain_propose_fn * chain = nullptr,
          const fn::think::tracker * think = nullptr);
// GLFL16 thinking budget. draft_level: the draft caught up to N when a generate round left it behind (a step of the
// budget's boundary or its forced close; the next draft step drafts from N). think_cut: s.d cut so the verify round
// emits no position the budget forces (fn::think::tracker::cap; 0: no proposal left). step_rest: the step after
// step_propose and think_cut: a generate round when no proposal is left (the drafted cells unused, rewritten by the
// next catch-up), else the verify round of the s.d proposals and step_close
bool draft_level(target & t, std::string & err);
void think_cut(const fn::think::tracker & think, step_info & s);
bool step_rest(target & t, int32_t budget, const std::vector<int32_t> & eog,
               std::chrono::steady_clock::time_point t0, step_info & s, std::string & err);
// a speculative step's halves around its verify round (FMU2: the joint round's members take theirs in between):
// step_propose, the draft step's min(d, budget - 1) proposals into s (from s.n_before, set by the caller, and the
// step's start t0); step_close, from the verify round's result rv the step's tokens, the end-of-generation cut and the
// draft's catch-up
bool step_propose(target & t, int32_t budget, int32_t d_max, std::chrono::steady_clock::time_point t0, step_info & s,
                  std::string & err, const after_draft_fn * after_draft = nullptr, int32_t cascade_token = -1,
                  const draft_subst_fn * subst = nullptr, const chain_propose_fn * chain = nullptr);
bool step_close(target & t, const std::vector<int32_t> & eog, const round_result & rv,
                std::chrono::steady_clock::time_point t0, step_info & s, std::string & err);
// step_close's halves (FMS2 build item 2: a joint catch-up's members take theirs in between): step_cut, the step's
// tokens from rv and the end-of-generation cut (the catch-up's rows are then s.n_out); step_caught, the step closed
// by its catch-up's result r
bool step_cut(target & t, const std::vector<int32_t> & eog, const round_result & rv,
              std::chrono::steady_clock::time_point t0, step_info & s, std::string & err);
void step_caught(const std::vector<int32_t> & eog, const round_result & r, std::chrono::steady_clock::time_point t0,
                 step_info & s);

// the engine's settings, printed at startup (STANDARDS "Switches"); the test switches name SV1 and end when SV1 merges
// with its checks recorded, unless the review keeps them as documented debug options
struct engine_config {
    std::string model_path;     // the first target shard (target_options::model_path)
    int32_t n_ctx_slot = 0;     // the slot's cells
    draft_options draft;        // on, dense, the subset file
    std::vector<int32_t> eog;   // the end-of-generation IDs (the vocabulary's set, then --fnfl-test-eog's)
    int32_t test_fail_step = 0; // TEST (SV1, --fnfl-test-fail-step K): step K of the next request fails once; 0 off
    bool log_steps = false;     // TEST (SV1, with --fnfl-check-state): one line a step; off in timing runs
    double timeout_s = 60.0;    // a round's completion wait
    // the launch sampling until a request sets its own (TK1: the server's --temp, --top-k, --top-p, --min-p)
    float temp = 1.0f;
    int32_t top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    int32_t spec_d = spec_d_default; // SP2: the drafts a speculative step proposes, 1..4 (--fnfl-spec-d)
    int32_t cascade_ngram = 0;
    int32_t cascade_cap   = 150000;
    int32_t cascade_mode      = 1;
    int32_t cascade_lead      = 2;
    int32_t cascade_min_order = 2;
    int32_t cascade_chain     = 3; // J14 (--fnfl-draft-chain-depth, 1..4, mode 3 only): max chain links a step proposes
    // J17 (--fnfl-draft-chain-min-gen N, default 0, mode 3 only): band gate on chain drafting (slot_rt::n_gen >= N)
    int32_t cascade_chain_min_gen = 0;
    // J12 (--fnfl-adaptive-d 0|1 default 0, --fnfl-adaptive-window N spec steps, --fnfl-adaptive-cooldown M,
    // --fnfl-adaptive-margin per-mille EV band, --fnfl-cascade-adaptive 0|1 default 0): the lagging
    // accept-rate controller for spec_d and the substitution gate coupling (fn/runtime/adaptive_depth.h).
    // Off is the behaviour without the switches exactly: depth_or / order_or return the config values
    // above and the controllers are never observed.
    bool     adaptive_d       = false;
    int32_t  adaptive_window   = 64;  // 8..512, the EMA time constant in spec steps
    int32_t  adaptive_cooldown = 64;  // 4..512, spec steps between allowed changes
    int32_t  adaptive_margin   = 50; // 0..400, per-mille
    bool     cascade_adaptive  = false;
    // ME3 (--ex-executor, --fnfl-expert-executor): false, the graph executor (the default, cached or not, one device
    // or two); true, the eager paired enqueue (the explicit diagnostic and ME3's base arm). experts, when set, makes
    // the routed experts' service (fn/runtime/expert_cache.h) after every other allocation of the engine, which then
    // owns it and serves both cards' FFNs and the prompt's experts through it; the factory passes the hook to the
    // service, which captures the graph executor's graphs before its pool (model::service_hook; null for eager)
    bool eager = false;
    std::function<std::unique_ptr<model::expert_service>(model::model &, const model::service_hook &, std::string &)>
        experts;
    // ME3 (fn/cache_settings.h, with experts only): the prefiller's known-token short reads (rows; 0 none) and its
    // largest bulk chunk; the loan's startup check runs once the prefiller exists
    int32_t short_read = 0, prompt_chunk = 8192;
    // FMU2: the joint verify round for 2..4 generating slots on resident TP (step_joint; eager: phased, no graphs);
    // joint_cache, the membership graph pairs kept (1 .. 8); joint_x16 (FMS2 item 7): the joint rounds' X-A and X-F in
    // 16 bits (FP16, judged by joint-kl; off: every lane bitwise its lone round)
    bool joint = true;
    int32_t joint_cache = 4;  // F16P2 (QFFL10): more memberships at up to 8 lanes
    bool    joint_x16       = false;  // off: FMS2 load 1's joint-kl missed its top-1 line (335 vs the yardstick's 295)
    // joint_router_tc (FMS5): the joint rounds' router launch on the tensor cores (fn::dense joint_args::router_tc:
    // each logit within 2^-14 of FP64's sum |w x|, judged by joint-kl); off: the joint product, bitwise the lone round
    bool joint_router_tc = true;
    // joint_dense_f16 (FMS6): the joint rounds' quantized dense products at U = 3 and 4 in FP16 on the tensor cores
    // (fn::dense joint_args::dense_f16: each output within 2^-8 of FP64's sum |w| |x|); off: bitwise the lone round
    bool joint_dense_f16 = true;
    // TTTS1: the split stage this engine is (fn/runtime/stage.h): 0 one box, 1 the front (layers 0 .. k - 1 of the
    // model's window, no head, no draft), 2 the back (layers k .. 47, the head and the draft); stage_buf, each slot's
    // boundary buffers on cards 0 and 1 (pinned host memory, model::stage_bytes(5) each): the front's send, the back's
    // receive. A split engine serves up to max_split_slots slots
    int32_t stage           = 0;
    std::vector<std::array<uint8_t *, 2>> stage_buf;
    // TTTS1 (fnfl-drive spec run's records): each step's decision hash read after it (one synchronous read a step;
    // off in serving)
    bool                                  record_hash = false;
    // MUP1 piece 3 (--fnfl-small-read-rows N; 0 off): beside writers (read_mode::writers, resident TP) a read of at most
    // N rows runs each of its chunks in the lone geometry, the box's layers as one group with its end and finish in
    // the same step; the split's follower runs the chunk's back half whole (op::read_step's c.a 0) without the leader
    // waiting for it. Longer reads keep the writers geometry (1-layer groups)
    int32_t                               small_read_rows = 512;
    // VIS1 Stage B: the vision projector's file (empty: none). The engine loads it into the vision classes the load
    // reserved for it (loader::load_params::mmproj, on the box that embeds) and reads images with it
    std::string                           mmproj;
    // VIS1B (Route B, --fnfl-mmproj-host): the host-resident projector, per-image device borrow
    // (loader::load_params::mmproj_host, vision_service::init host_weights / borrow / unborrow); vision_chunk is the
    // borrowed scratch's encoder chunk (0: the service's default 1024); mmproj_host_stream (--fnfl-mmproj-host-stream)
    // stages the borrowed weights block by block instead of uploading the whole share
    bool                                  mmproj_host        = false;
    bool                                  mmproj_host_stream = false;
    int32_t                               vision_chunk       = 0;
    // F16P3 (s1, --fnfl-state-cache; default off): the RAM state cache (state_cache.h), capped at state_cache_bytes
    // (the server's --cache-ram; -1: the host budget alone)
    bool                                  state_cache        = false;
    int64_t                               state_cache_bytes  = -1;
    // VIS1 Stage B: the split's back with images on the front: the planes only (loader::load_params::image_planes)
    bool                                  image_planes = false;
    // TEST (split-test's image case): synthetic image rows in place of the encoder (vision_service::init_synthetic)
    vision_service::synthetic_rows        test_image_rows;
};

constexpr int32_t max_split_slots = 16; // TTTS1/F16P2: the split's slots (one box: 8)
constexpr int32_t max_box_slots   = 8;  // F16P2: one box's resident TP slots (a joint round's lanes)

// FMU2: one slot's step in step_joint
struct joint_step_out {
    int32_t out[max_step_tokens] = {};
    int32_t n_out = 0;
    bool end = false;
    bool joint = false; // its verify round was a joint round's lane
    // GLFL16 thinking budget: the reasoning tokens out[j] added to the request's count, and bit j: out[j] was a
    // closing token the budget forced (engine::think_step)
    int32_t think_add[max_step_tokens] = {};
    uint32_t think_forced = 0;
    run_status st = run_status::ok;
    std::string why; // the failure's reason (the engine's error() for this slot)
    // J11-M (draft telemetry): the step's draft stats (kind 2 only: drafts proposed / accepted; 0 otherwise)
    int32_t d = 0;
    int32_t a = 0;
    // J14 (cascade chain census): the chain step's link count k and its committed links (0 otherwise)
    int32_t chain = 0;
    int32_t chain_committed = 0;
    // J17 (band gate): 1 when the step was chain-eligible and refused by --fnfl-cascade-chain-min-gen (0 otherwise)
    int32_t chain_gated = 0;
};

// a request's options (fnfl_set_sampling)
struct request_options {
    fn::samp::options sampling;
    int32_t max_tokens = -1; // the request's token limit; -1: the context room
    int32_t n_ctx = 0;       // the shell's slot context (the room's limit); 0: the engine's
    bool ignore_eos = false; // VBENCH: no end of generation, so only the budget ends the request (vLLM's ignore_eos)
    // GLFL16 thinking budget (fn/runtime/think_budget.h): the reasoning tokens this turn may generate (-1 unlimited)
    // and the model's sequences; at the budget the decision is the closing sequence's next token
    fn::think::config think;
};

// one request's steps (the per-request summary)
struct request_summary {
    int32_t steps = 0, boot = 0, gen = 0, spec = 0;
    int32_t tokens = 0, accepted = 0, spec_tokens = 0, waits_spec = 0, waits_one = 0, cuts = 0;
    double wall_median_ms = 0, wall_p90_ms = 0;
    // SF1: medians of step_info's phase times (ms; 0 when no step has the phase), and the depth range before the steps
    double draft_median_ms = 0, verify_median_ms = 0, catchup_median_ms = 0, one_median_ms = 0;
    int64_t n_before_min = 0, n_before_max = 0;
    double span_s = 0; // from the bootstrap's start to the last step's end
    std::string ended; // eog, budget, or the shell's (a stop string, its limit, a cancel or the next request)
};

// MU1 (the multi-slot engine): a read job's step outcome (fn/runtime/prefill.h pf_step) and what the scheduler reads
// PRD1 item 9: front_done (the split's leader only): the front's read ended and its back halves are still out; the
// slot is polled with leader::read_poll until its end (done, cancelled or error), and another read may run meanwhile
enum class read_status : int32_t { yielded, chunk_done, done, cancelled, error, front_done };
// FMU1: who else has model work when a read step runs (the server's presence rule): no one (lone), generating slots
// (writers), or only other readers (shared). Resident TP only; elsewhere every step is shared (MU1, MXMU1)
enum class read_mode : int32_t { shared, writers, lone };

// APF1: a writers-mode step's budget on this box, the writer-pause deadline's (fn/runtime/pace.h: the owner's
// decision): units while the next one's prediction fits budget_ms, at least one (budget_ms < 0: unknown, one unit);
// pause_ms the P it came from (the split's back receives it). floor: no writer step is pending here, one unit. The
// owner's totals before and after the decision give the read job line its pacing account
struct read_budget {
    double      budget_ms = -1;
    int32_t     pause_ms  = pace::pause_default_ms;
    bool        known     = false;
    bool        floor     = false;
    bool        lagged    = false;  // PRD1 item 8 (with floor): the follower's idle drain, a unit launched unjoined
    bool        paced     = false;  // pace_before and pace_after are set
    pace::stats pace_before, pace_after;
};
struct read_info {
    int32_t slot = -1;
    int64_t job = 0;                           // FMU1: the read's job number (its staging tags)
    bool live = false;                         // a read is prepared and not ended
    bool cancel = false;                       // its cancellation is pending
    int64_t total = 0;                         // the read's tokens (the slot's whole prompt)
    int64_t from = 0;                          // where the read started (the kept or restored prefix)
    int64_t committed = 0;                     // the prompt tokens the slot's state holds (published chunks)
    int32_t chunk = 0, chunks = 0;             // the chunk in progress or next, of the read's chunks
    int32_t next_rows = 0;                     // that chunk's rows
    bool in_chunk = false;                     // a chunk is in progress (suspended between groups)
    int32_t lane = -1;                         // its lane
    int32_t group = 0, groups = 0, layers = 0; // its next group, its groups, layers a group
    int64_t groups_done = 0;                   // groups run (each step's are complete when it returns)
    int32_t steps = 0, chunks_done = 0, checkpoints = 0;
    double service_s = 0, longest_step_s = 0, last_group_s = -1; // host clock around the job's steps
    // MUP2 piece 4: its units (pf_job's account). APF1: P (the last budgeted step's), the budgeted steps whose budget
    // was zero or unknown, whether the last step ran only its progress unit, and this box's pacing over the read
    // (pace_ns: the decisions and writer completion gaps between its first and last budgeted step)
    int64_t     units_run  = 0;
    int32_t     unit_steps = 0, most_units = 0, floor_units = 0, budget_n = 0, piece_min = 0, piece_max = 0;
    double      unit_ms = 0, floor_ms = 0, budget_ms_sum = 0;
    int32_t     pause_ms = 0, budget_zero = 0, budget_unknown = 0;
    int32_t     budget_misses = 0;  // PRD1 item 12: halves kept whole whose largest unit was predicted over B
    bool        below_floor   = false;
    bool        last_minimum  = false;
    pace::stats pace_ns;
};
// MU1: the shared KV pool as the engine sees it
struct pool_info {
    bool on = false;
    int32_t pages = 0, page_cells = 0, free_pages = 0;
    int32_t mapped[max_split_slots] = {};  // each slot's mapped pages (TTTS1: up to 8 on the split)
    bool    busy[max_split_slots]   = {};
    int64_t capacity_cells = 0;
    int32_t reclaims = 0; // idle slots reclaimed since load
};

class engine {
  public:
    engine();
    ~engine();
    engine(const engine &) = delete;
    engine & operator=(const engine &) = delete;

    // takes the loaded model (fn::loader::load_for_run, or a test's zero weights): the target with the draft, the
    // sampler at the launch defaults and both decision variants (target_options::both_paths); false with the reason.
    // MU1: the model's slots (model::n_slots): above one, a target a slot (its frame, its graphs) on the engine's
    // compute streams and shared exchange counters, and the prefiller's other-reader lane
    bool init(std::unique_ptr<model::model> m, const engine_config & c, std::string & err);
    // the settings line printed at startup
    std::string settings() const;
    const target & tgt() const { return *s_[0].t; }
    // PF1: the last prefill's chunks (prefill_test and the server's log)
    const pf_run_stats & last_prefill() const { return s_[0].pf_stats; }

    // PB1: the last prefill call's phase line (as written to stderr)
    const std::string & last_phase_line() const { return s_[0].phase_line; }

    // TEST ONLY (prefill-test): the slot's prefiller
    prefiller & prefill_driver() { return *pf_; }

    int32_t n_slots() const { return static_cast<int32_t>(s_.size()); }

    // the request's options, before its prefill (between requests); MU1: the slot's request only
    run_status set_sampling(int32_t slot, const request_options & o);
    // n_processed: the tokens processed: n_tokens for a pure extension, n_reuse + n_tokens - c after restoring the
    // checkpoint at c (c = 0: from token 0); n_tokens = 0 processes the last kept token again. progress (BG1) runs
    // after every chunk but the last; when it stops the prefill, the slot keeps the prompt's tokens up to that chunk's
    // end without a valid state (the next prefill restores a checkpoint at or below them), n_processed is their count
    // and the status is cancelled. MU1: on a multi-slot engine the same through the slot's read job, every group in
    // one step (no other slot runs during the call)
    // VIS1 Stage B: images, the prompt's images in absolute cells of the whole prompt (the kept n_reuse tokens then
    // the new ones; null or empty: text), each cell holding image_token (fn/runtime/image_rows.h), each with its
    // prepared image (target.h prompt_image; needed for every image the read reaches). They need the vision projector
    // (engine_config::mmproj) and the end rule; n_reuse is cut to the prefix whose images match the
    // slot's (a different image, or an image cut by n_reuse, is read again). With images held or given the read sets
    // the slot's rotary offset from them (at its start, then off(N) at its end); text alone leaves it as set
    run_status               prefill(int32_t                           slot,
                                     const int32_t *                   tokens,
                                     int32_t                           n_tokens,
                                     int32_t                           n_reuse,
                                     int32_t &                         n_processed,
                                     const prefill_progress &          progress = {},
                                     const std::vector<prompt_image> * images   = nullptr);
    // out holds max_step_tokens tokens. MU1: the slot's next cells mapped first (the KV pool; an idle slot reclaimed
    // when the pool is full; no_context when it stays full)
    run_status step(int32_t slot, int32_t * out, int32_t & n_out, bool & end, int32_t * d_out = nullptr,
                    int32_t * a_out = nullptr, int32_t * chain_out = nullptr, int32_t * chain_committed_out = nullptr,
                    int32_t * chain_gated_out = nullptr);
    // FMU2: one step of each of n distinct slots (1..4), as step each: the slots whose step is a speculative one at
    // d = 4 take their verify rounds as one joint round (fn/runtime/joint.h) when two or more do, between their own
    // draft steps and catch-ups; every other slot's step runs alone. res[k] is slots[k]'s (step's outputs and status)
    void step_joint(const int32_t * slots, int32_t n, joint_step_out * res);
    run_status truncate(int32_t slot, int32_t n_keep);
    // F16P3 (s1): the slot's state as a blob (prefiller::state_bytes, state_dump), and a blob adopted: the slot then
    // holds its tokens (!valid, keep: the next read restores from the blob's checkpoint). tokens: the blob's prefix
    int64_t    state_bytes(int32_t slot, std::string & err);
    bool       state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err);
    // touched (optional): a failure came after the slot's state was reset (it then holds nothing; else it is unchanged)
    run_status state_adopt(int32_t                      slot,
                           const void *                 blob,
                           int64_t                      bytes,
                           const std::vector<int32_t> & tokens,
                           bool *                       touched = nullptr);
    // F16P3 (s1): the RAM state cache's deepest entry that extends what the slot holds of tok[0, n_max) adopted (the
    // KV pool's pages mapped for it first); its rows, 0 when none (or the cache is off), -1 when the adopt failed
    int64_t    cache_adopt(int32_t slot, const int32_t * tok, int64_t n_max);
    // TTTS1: the split's truncate agreement. in_place: the slot's state matches its ledger (the cut kept it; false:
    // the next prefill restores a checkpoint or re-prefills). to_restore: an in-place slot restores at the next
    // prefill instead (its other box could not keep it), holding the same tokens
    bool       in_place(int32_t slot) const;
    void       to_restore(int32_t slot);
    // MUP1 piece 5: the slot's rotary position offset (target::set_pos_offset): every rotary site of its later rows
    // reads cell + off (prefill, decode, the draft and its catch-up, rollback, joint rounds); cells, QSA blocks and
    // checkpoints stay on cells. Text: 0 (the default; its bits unchanged). Between the slot's requests (no read live);
    // |off| <= max_pos_offset, so every position stays an exact F32 integer
    static constexpr int32_t max_pos_offset = 1 << 23;
    run_status               set_pos_offset(int32_t slot, int32_t off);
    int32_t                  pos_offset(int32_t slot) const;
    // GLFL16 thinking budget: the slot's tracker, and its last step's accounting (as joint_step_out's)
    const fn::think::tracker & think(int32_t slot) const { return s_[size_t(slot)].think; }
    void think_step(int32_t slot, int32_t * add, uint32_t & forced, int32_t * extra) const;
    // the tokens the slot's state holds (processed) and its pending token (-1: none)
    run_status history(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const;

    // ---- MU1: the multi-slot engine (n_slots() > 1) ----
    // a slot's read prepared as a job: the input validated and owned, the reuse decided (a pure extension, or the
    // slot's latest matching checkpoint restored, or a reset), the chunk plan made and the pool's pages for the whole
    // prompt and the next step mapped (an idle slot reclaimed when the pool is full). Returns 0 (prepared), 1 (the
    // context or the pool cannot hold it: the slot's state unchanged) or -1 (invalid: err). n_processed as prefill's.
    // VIS1 Stage B: images as prefill's
    int32_t     read_begin(int32_t                           slot,
                           const int32_t *                   tokens,
                           int32_t                           n_tokens,
                           int32_t                           n_reuse,
                           int32_t &                         n_processed,
                           const std::vector<prompt_image> * images = nullptr);
    // BG3: the slot's prepared read (begun, no chunk started) reads from token 0 instead, the slot's checkpoints
    // dropped: the split's stages' answer when their restore points differ (leader::read_begin). n_processed: the
    // read's tokens. -1: no such read (err)
    // F16P2b: the prepared read re-begun from the slot's latest matching checkpoint at or before at (0: token 0)
    int32_t read_restart(int32_t slot, int32_t at, int32_t & n_processed);
    // the job's next step: up to n_groups layer groups of its chunk in progress (or of its next chunk, started now in
    // the main arena when free, else in the other-reader lane when it fits), complete on both cards when it returns
    // FMU1: mode fixes a chunk's geometry when the step starts it (fn/runtime/prefill.h pf_mode)
    // MUP2: writers mode runs units under budget; PRD1 item 7: MUP1's small read whole beside writers; item 8: a
    // chunk begun in units runs up to n_groups units a step with no budget. A lagged floor budget (the follower's
    // idle drain) returns with its unit launched, not complete: read_settle completes it
    read_status read_step(int32_t             slot,
                          int32_t             n_groups,
                          read_mode           mode   = read_mode::shared,
                          const read_budget * budget = nullptr);
    // PRD1 item 8: the idle drain's launched units joined and accounted (before any other work on this box; false:
    // the engine failed), its units not yet complete, and the units it launched since init (a test's counts)
    bool        read_settle();
    bool        read_draining() const;
    int32_t     read_in_flight() const;
    int64_t     read_drained() const;
    // FMU1 (P, resident TP): now_slot's read has the main lane's turn in progress or starting next, next_slot's read
    // follows it (-1: none): next's next chunk is staged ahead on the staging thread (prefiller::prefetch); never waits
    bool read_prefetch(int32_t now_slot, int32_t next_slot);
    // FMU1: resident TP (the KV pool, two cards, no expert service): the presence-based paths are on
    bool resident_tp() const;
    // BG1: the job stops at its chunk's end (or before its next chunk); never synchronous work here. PRD1 item 14:
    // the last chunk's end included (the read ends cancelled, the chunk kept, no handoff)
    void read_cancel(int32_t slot);
    // PRD1 item 14 (the split's back): the job finishes its first `chunks` chunks (the front's), then stops as
    // read_cancel does, at the last chunk's end too
    void        read_cancel_after(int32_t slot, int64_t chunks);
    bool get_read_info(int32_t slot, read_info & out) const;
    // MUP1 piece 3: the slot's live read is small (engine_config::small_read_rows): beside writers its chunks run in
    // the lone geometry
    bool        small_read(int32_t slot) const;

    // APF1 (resident TP without a split): this box's writer-pause book (fn/runtime/pace.h). step and step_joint record
    // the writers' steps; a slot's request boundaries (set_sampling, prefill, read_begin, truncate, release_slot) and
    // a step's end of generation take it out of the writers; the last one out clears the group
    pace::pacer & pacer() { return pace_; }

    const pace::pacer & pacer() const { return pace_; }
    // MUP2 (TEST ONLY): writers-mode chunks' pieces (prefiller::test_piece_rows)
    void        test_piece_rows(int32_t r);
    // layers a group for chunks that start after the call (1 .. 48)
    bool set_read_group(int32_t layers);
    int32_t read_group() const { return read_group_; }
    // the largest chunk a lane runs (0: the main arena, 1: the other-reader lane; 0 rows: none) and the slot with a
    // chunk in progress there (-1: none)
    int32_t lane_rows(int32_t lane) const;
    int32_t lane_owner(int32_t lane) const;
    // MXMU1 (TEST ONLY, the drivers' two-slot one-card checks): with the expert service a read step runs its whole
    // chunk (the loan is returned before another slot's work); on, read_step runs n_groups groups as on resident TP,
    // so a check can suspend a cached chunk. Off in serving
    void test_partial_reads(bool on) { test_partial_ = on; }
    // MXMU1 (TEST ONLY): the slot's read ends as a failed step ends it (its chunk abandoned: the lane, staging and
    // prompt loan released; the slot's state unknown, re-read from token 0)
    void test_abandon_read(int32_t slot);
    // the shell released the slot (its request ended or was cancelled): its open request finished, the slot idle (its
    // pages reclaimable, least recently released first)
    run_status release_slot(int32_t slot);
    // the tokens the engine holds for the slot (0 after a reclaim)
    int64_t held(int32_t slot) const;
    bool get_pool_info(pool_info & out) const;

    // SP2 (temporary, at SP2's disposition), for fnfl-drive spec ab: the draft's d (1..4) and form (target::
    // set_draft_sparse) between requests; the slot's decode-ready state after a prefill (no step since) saved to host
    // memory and restored as the next request's start (target::save_ready, restore_ready; HC8's). TEST ONLY:
    // test_target and test_model give spec ab's checks the target and the model.
    run_status set_draft(int32_t d, bool sparse);
    run_status save_ready(ready_state & s);
    run_status restore_ready(const ready_state & s);
    target & test_target(int32_t slot = 0) { return *s_[size_t(slot)].t; }
    model::model & test_model() { return *m_; }
    // FMU2: the joint frame (nullptr when the engine has none) and whether a failed capture turned it off
    const joint_frame * test_joint() const { return joint_.get(); }
    joint_frame * test_joint_frame() { return joint_.get(); } // FMS2: state-test mu1 catchup's joint catch-ups
    bool test_joint_off() const { return joint_off_; }
    // FMS2 item 7 (TEST ONLY, fnfl-drive joint-kl): the engine shut down as its destructor does (slots, joint frame,
    // prefiller, streams), the loaded model kept and returned (its state classes still reserved), so one load's state
    // can be laid out again (fn::loader::release_state, reserve_state) under a new engine. The engine is then empty.
    std::unique_ptr<model::model> test_take_model();

    // ---- TTTS1: a split stage's engine (fn/runtime/stage.h) ----
    // A stage's step runs its rounds between split_enter (the step's checks and cells, as step's; b its token budget)
    // and split_leave (the step recorded as step records it, or its failure). split_budget: the slot's budget as
    // step_enter computes it, with no side effect (the back's choice of a slot's next step). The joint frame (null
    // when off) and the configuration for the stage's own step logic
    run_status split_enter(int32_t slot, int32_t & b);
    run_status split_leave(int32_t slot, bool ran, const step_info & s, int32_t * out, int32_t & n_out, bool & end);
    int32_t    split_budget(int32_t slot) const;

    bool split_valid(int32_t slot) const { return slot_ok(slot) && s_[size_t(slot)].valid; }

    bool split_open(int32_t slot) const { return slot_ok(slot) && s_[size_t(slot)].open; }

    int32_t split_steps(int32_t slot) const { return slot_ok(slot) ? int32_t(s_[size_t(slot)].steps.size()) : 0; }

    joint_frame * split_joint() { return joint_off_ ? nullptr : joint_.get(); }

    void split_joint_off() { joint_off_ = true; }

    const engine_config & config() const { return c_; }
    // VBENCH: the end-of-generation IDs of the slot's request (none with its ignore_eos)
    const std::vector<int32_t> & eog(int32_t slot) const;

    // the slot's last step's decision hash (record_hash; 0 without)
    uint64_t split_last_hash(int32_t slot) const;

    // the split back: rounds an early draft of the slot ran that its step then did not use (target::decision_hash)
    void split_discard_rounds(int32_t slot, uint64_t n) {
        if (slot_ok(slot)) {
            s_[size_t(slot)].round_bias += n;
        }
    }

    // MUP2 (split-test pieces): the rounds the slot's decision hashes leave out
    uint64_t test_round_bias(int32_t slot) const { return slot_ok(slot) ? s_[size_t(slot)].round_bias : 0; }

    // TTTS1 (the follower's spec run records): slot's last finished request's steps
    const std::vector<step_info> & last_steps_of(int32_t slot) const { return s_[size_t(slot)].last_steps; }

    // the reason of the last call that failed
    const std::string & error() const { return err_; }
    // the last finished request's summary, and its line as printed
    const request_summary & last_summary() const { return s_[0].sum; }
    // SF1: the last finished request's steps (fnfl-drive spec run's rounds.csv; the server writes no per-round file)
    const std::vector<step_info> & last_steps() const { return s_[0].last_steps; }
    const std::string & last_summary_line() const { return s_[0].sum_line; }
    // ME3: the last finished request's expert-cache line (empty without the cache)
    const std::string & last_cache_line() const { return s_[0].cache_line; }
    model::expert_service * experts() const { return ex_.get(); }

  private:
    // one slot's request state (MU1: the one-slot engine's members, a slot each)
    model::prompt_path::route_counts routes_seen_;  // PF1: the prompt paths' routes at the last read line
    struct slot_rt {
        std::unique_ptr<target> t;
        request_options req;
        bool valid = false;        // the device state matches the ledger (false: restore a checkpoint or re-prefill)
        std::vector<int32_t> keep; // while !valid: the tokens the slot holds, restored or re-prefilled next
        bool open = false;         // a request's steps have run and it has not finished
        bool                 ended = false;  // PRD1: its request finished (eog or budget); no step until its next read
        bool unchecked = false;    // a decision ran since the last closing check
        int32_t n_gen = 0;         // the open request's tokens
        int32_t fail_step = 0;     // armed --fnfl-test-fail-step
        uint64_t             round_bias = 0;  // TTTS1: the split back's discarded early draft rounds (decision hashes)
        std::vector<step_info> steps, last_steps;
        std::chrono::steady_clock::time_point t_first; // the open request's first step's start
        double t_span_s = 0;                           // from it to the last step's end
        request_summary sum;
        std::string sum_line, cache_line;
        // J10-T5b: the slot's cascade lookup draft (off: unused, empty) and its per-request account
        cascade_lookup casc;
        int64_t casc_cursor = 0; // ledger tokens whose transitions are already in casc
        int32_t casc_widened = 0, casc_hit = 0;
        int32_t casc_sub = 0, casc_sub_hit = 0; // J10-C substitute mode: fired steps, fired-and-committed ones
        // J14 (chain mode 3): the slot's chain state (fn/runtime/cascade_chain.h; dark - cap 0, no chain output
        // possible - unless cascade is on and cascade_mode is 3) and its per-request account: chain steps run,
        // links proposed by length 1..4, committed links, draft passes the skipped rounds would have paid
        cascade_chain_state chain;
        int64_t chain_steps = 0, chain_committed = 0, chain_avoided = 0;
        int64_t chain_hist[5] = { 0, 0, 0, 0, 0 };
        // J17 (band gate census): steps the min-gen gate refused while the chain was armed, and the generated-
        // token count (slot_rt::n_gen at the step) of the request's FIRST chain step (-1: none). Per-request,
        // reset in finish() like the rest of the chain account
        int64_t chain_gated_out = 0;
        int64_t chain_first_gen = -1;
        // J12: the slot's adaptive controllers (both off: never observed, the config values pass through)
        adaptive_depth   adapt_d;
        adaptive_cascade adapt_c;
        pf_run_stats pf_stats;
        std::string phase_line;
        // ME4: the target's submissions at the request's prefill entry and at decode-ready
        target::submissions sub0, sub_ready;
        // MU1: the slot's read job; busy from its read's begin to its release (not reclaimable); the release order
        pf_job job;
        bool busy = false;
        uint64_t released = 0;
        std::chrono::steady_clock::time_point job_entry;
        const char * job_how = "";
        int32_t job_reuse = 0, job_new = 0; // the read's kept and new tokens (its prefill line)
        // FMU1: the cells the pool has mapped for the slot (refreshed whenever its mapping changes), so a step's check
        // is one comparison
        int64_t cells = 0;
        // GLFL16 thinking budget: the request's tracker, and its last step's tokens' accounting
        fn::think::tracker think;
        int32_t think_add[max_step_tokens] = {};
        uint32_t think_forced = 0;
        int32_t think_extra[max_step_tokens] = {}; // IFR1 R3: past the budget, finishing a character
    };

    run_status failed(run_status s, const std::string & what);
    // step's halves around its rounds: the checks and cells (b: the budget), and the record of a step that ran or not
    run_status step_enter(int32_t slot, const int32_t * out, int32_t & b);
    run_status step_leave(int32_t slot, bool ran, const step_info & s, int32_t * out, int32_t & n_out, bool & end,
                          int32_t * d_out = nullptr, int32_t * a_out = nullptr, int32_t * chain_out = nullptr,
                          int32_t * chain_committed_out = nullptr, int32_t * chain_gated_out = nullptr);
    // the slot's open request's closing check and summary (ended: why it ended)
    void finish(slot_rt & x, const char * ended);
    // J10-T5b: bring the slot's cascade table up to its ledger (off: does nothing; a shrunken ledger rebuilds from
    // token 1; the observing is windowed so the host cost per step stays bounded)
    void cascade_sync(slot_rt & x);
    // J10-C (substitute): the substitution decision for one proposed step: cascade_sync, then the gated lookup on a
    // key built from the slot's ledger tail plus the draft prefix s.prop[0 .. s.d - 2]; a gated hit rewrites
    // s.prop[s.d - 1] (s.d unchanged) and reports the fired key's order/lead in s (null-safe: s.d < 2 stands)
    void cascade_subst(slot_rt & x, target & t, step_info & s);
    // J14 (chain mode 3): the chain decision for one proposed step: arms the slot's chain state from the engine
    // config (fnfl_arm_cascade_chain; dark unless cascade on and mode 3), cascade_sync, then the gated chain over
    // the slot's committed ledger tail (cascade_chain_build, key = tail + chosen links, lookup_subst's gate per
    // link); writes up to min(cap, cap_eff) links, returns the chain length k (0: the step's path stays today's).
    // Links are speculation until verified - nothing here observes the table (ledger purity).
    // J17 (band gate): before any link lookup, one gate decision on the engine's own per-completion counter
    // (slot_rt::n_gen, evaluated once per step, boundary >=): chain drafting runs only when the open completion
    // has already generated >= cascade_chain_min_gen tokens (0: open everywhere, today's behavior). A refusal
    // counts x.chain_gated_out, reports 1 through gate_refused when non-null (the step's record), touches no
    // lookup, and leaves the step on its arm's incumbent path - never a half-chain state
    int32_t cascade_chain_step(slot_rt & x, target & t, int32_t cap, int32_t * links,
                               int32_t * gate_refused = nullptr);
    int32_t budget(const slot_rt & x) const;
    // GLFL16 thinking budget: the step's token budget b limited by the slot's reasoning budget (1 when its first
    // token is forced; inside reasoning, no more than the positions before the boundary)
    int32_t think_budget(const slot_rt & x, int32_t b) const;
    void lost(slot_rt & x); // a failure: the slot's state is unknown (re-prefill from token 0, no checkpoints)
    bool slot_ok(int32_t slot) const { return slot >= 0 && slot < n_slots(); }
    // MU1: the slot's first cells mapped (the pool), reclaiming idle slots when it is full; capacity: it stayed full
    bool ensure_cells(int32_t slot, int64_t cells, bool & capacity, std::string & err);
    void reclaim(int32_t slot, int32_t for_slot);
    // F16P3 (s1): the slot's state into the RAM state cache when state_capture_due (the GPU is about to lose it)
    void cache_capture(int32_t slot, state_capture_reason why);
    // VIS1 Stage B: the read's image ledger into out, before anything changes on the slot: images validated against
    // the whole prompt with the end rule, and n_reuse cut to the prefix the slot's ledger and out agree on (tokens and
    // n_tokens then point at the prompt from the cut, held in cut). vis: images held or given (the read sets the
    // offset). False: a bad request (err_)
    bool       read_images(slot_rt &                                              x,
                           const int32_t *&                                       tokens,
                           int32_t &                                              n_tokens,
                           int32_t &                                              n_reuse,
                           const std::vector<prompt_image> *                      images,
                           std::vector<int32_t> &                                 cut,
                           image_rows &                                           out,
                           std::vector<std::shared_ptr<const vision::prepared>> & px,
                           bool &                                                 vis);
    void prefill_lines(slot_rt & x, const char * how, int64_t from, int32_t n_processed, int32_t n_reuse,
                       int32_t n_tokens, double secs, bool ok, std::chrono::steady_clock::time_point entry);

    std::unique_ptr<model::model> m_;
    void shutdown();                            // the destructor's teardown, the model kept
    std::unique_ptr<model::expert_service> ex_; // ME1 (destroyed after the targets and the prefiller)
    std::vector<slot_rt> s_;
    std::unique_ptr<vision_service>        vs_;  // VIS1 Stage B (engine_config::mmproj); destroyed after the prefiller
    std::unique_ptr<prefiller> pf_;
    engine_config c_;
    std::string err_;
    // MU1: the engine's compute streams (multi-slot), the shared exchange counters, the jobs' numbers, the group
    void * st_[2] = {nullptr, nullptr};
    uint64_t ple_use_ = 0;
    model::use_counters u_[2];
    int64_t next_job_ = 1;
    int32_t read_group_ = 2; // layers a group: the server's TU policy default (MU1's G2 preset), until set_read_group
    bool test_partial_ = false; // MXMU1 (test_partial_reads)
    uint64_t release_seq_ = 0;
    int32_t reclaims_ = 0;
    state_cache sc_;  // F16P3 (s1, engine_config::state_cache)
    std::unique_ptr<joint_frame> joint_; // FMU2: resident TP with two or more slots (engine_config::joint)
    pace::pacer                  pace_{ pace::role::resident };  // APF1 (pacer())
    uint32_t                     pace_writers_ = 0;              // the slots generating (bit a slot)
    void                         pace_steps(const int32_t * slots, int32_t n, double t0, const bool * left);
    void                         pace_leave(int32_t slot);
    void                         step_joint_body(const int32_t * slots, int32_t n, joint_step_out * res);
    bool joint_off_ = false;             // FMU2: a joint capture failed; later steps take turns
};

} // namespace fn::runtime
