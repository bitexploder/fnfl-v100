#pragma once

// Every buffer FNFL reserves at load beside the weights (R1), as classes of named parts with their per-card bytes.
// Each part's size is arithmetic from its kernel's size function or the design's formula, named beside it in
// state.cpp; nothing is a guess. A class is one allocation per card, its parts 256-byte aligned inside it.
//
// Capacity is in cells per slot (one slot: one user on two cards). R1's case: 196,608 + 2,048 output tokens + 64.

#include "fn/kernels/ple/ple.h"
#include "fn/kernels/round/version.h"
#include "fn/model/shapes.h"

#include <cstdint>
#include <string>
#include <vector>

namespace fn::model {

constexpr int32_t n_qsa_layers = 12;   // target layers 3, 7, ..., 47
constexpr int32_t n_gdn_layers = 36;
constexpr int32_t n_index_owned = 6;   // target indexers a card owns (QSA ordinal % 2)
constexpr int32_t kv_head_dim = 256;   // one KV head a card a QSA layer (target and draft)
constexpr int32_t gdn_heads_card = 24; // value heads a card a GDN layer
constexpr int32_t gdn_head_dim = 128;  // key and value width: a head's state is 128 x 128 F32
constexpr int32_t gdn_conv_channels_card = 5120; // Q 1,024 + K 1,024 + V 3,072
constexpr int32_t gdn_conv_history = 3;          // ssm_d_conv - 1
// the convolution and PLE histories: the base and one per potentially accepted row (WP2 section 4); SP2: B <= 5, so six
// (fn::round::n_version). ME11: the GDN matrices keep two banks and two five-step record sets (fn/kernels/gdn/gdn.h)
constexpr int32_t gdn_versions = fn::round::n_version;
constexpr int32_t gdn_banks = 2;
constexpr int64_t gdn_record_step_bytes = 16512; // fn::gdn::rec_step_floats * 4
constexpr int64_t gdn_record_bytes = int64_t(2) * fn::round::gdn_max_steps * gdn_record_step_bytes;
constexpr int32_t round_rows = 5; // SP2: the most rows a round carries ([p, d1..d4]; fn::round::max_rows)
constexpr int32_t ple_channels_card = 5120; // four streams x 1,280 own features
// PF1: the rows of a device PLE staging slot (one chunk, FC-PF3)
constexpr int32_t prefill_stage_rows = 8192;
// BG3: a slot's checkpoints (FC-ST1): every multiple of 8,192 within its context and one prompt-end checkpoint
inline int32_t prefill_checkpoints_per_slot(int32_t n_cells) {
    return (n_cells > 0 ? n_cells / 8192 : 0) + 1;
}

// TTTS1: the layers and extras one box holds (the split's stage). The whole model by default. The split's front holds
// layers 0 .. k - 1, the back layers k .. 47 with the head (the HC head, output.weight) and the MTP draft (layer 48);
// both hold the token embedding (the draft embeds its tokens too). Weights, KV, index, GDN and history parts outside
// the window are not placed or reserved.
struct window {
    int32_t lo   = 0;
    int32_t hi   = fn::n_layer - 1;
    bool    head = true;  // the HC head, output.weight and the draft block

    bool whole() const { return lo == 0 && hi == fn::n_layer - 1 && head; }

    // layer l (0 .. 47) is in the window; the draft block (l = fn::n_layer) goes with the head
    bool layer(int32_t l) const { return l == fn::n_layer ? head : l >= lo && l <= hi; }

    bool ple() const { return layer(1); }  // the PLE layer (it feeds layer 1)

    int32_t gdn_layers() const;            // the window's GDN layers

    bool valid() const { return lo >= 0 && hi < fn::n_layer && lo <= hi; }
};

struct part {
    std::string name;
    int64_t bytes[2] = {0, 0}; // card 0, card 1
};

struct buffer_class {
    std::string name;
    std::string source; // where the sizes come from
    std::vector<part> parts;

    int64_t requested(int32_t card) const;     // the parts' bytes
    int64_t allocation(int32_t card) const;    // with 256-byte alignment of each part
    int64_t offset(int32_t p, int32_t card) const;
};

struct state_params {
    int32_t n_cells = 0;    // capacity a slot
    int32_t n_slots = 1;    // BG3: the slots the prefill checkpoints' class holds a book for
    int32_t chunk_rows = 0; // prefill rows a chunk: 3,072 (two 1,536-row tiles) or 1,536 (one)
    int32_t ple_conv_kernel = 0;
    int32_t ple_ngram = 0;
    // ME1 (--kv-host): > 0, the host-backed KV tier's window W (fn/model/kv_tier.h): its "KV tier (ME1)" class on the
    // device; the target and draft KV classes are then allocated in mapped pinned host memory (host_class). ME6: the
    // raw index keys then leave the index classes for the host classes "target index keys (ME6)" and "draft index
    // keys (ME6)", with the device's "index key windows (ME6)"
    int32_t kv_window = 0;
    // ME1: both logical cards on one device (model::single): the "HC and PLE replicas (PB1)" class holds the draft's
    // full norms only (the prompt path reads the peer's HC and PLE tensors where they are resident)
    bool single = false;
    // KV8 (--fnfl-kv-format q8; the switch ends at KV8's disposition): "target KV (K0)" in the 8-bit format: each
    // QSA layer's K and V int8 codes [cells][256], then the scale parts ("K scales" and "V scales", or one merged
    // "KV scales" when <= 8 Q8 attention layers on the box), FP16 [cells][64], cell-major (fn/kernels/qsa/kv_q8.cuh).
    bool kv_q8 = false;
    // KVM1: sparse draft attention reserves "draft index (SP2)", "L48 key ring", card-1 indexer weight copies and
    // "select depth"; dense draft omits all of them
    bool draft_sparse = true;
    // KVM1 Stage 2A (--fnfl-draft-kv-format): Q8 draft KV (int8 codes; scales packed into target KV's free layer
    // ordinal when kv_q8 is true, or standalone "L48 KV scales" when target is BF16)
    bool draft_kv_q8 = false;
    // KVM1 Stage 2B (--fnfl-index-format f16): tile-interleaved FP16 summaries across owned layers
    bool idx_f16 = false;
    window  win;  // TTTS1: the box's layers and extras (whole by default)
    // TTTS2: output.weight is Q8_0 (UD-Q4_K_XL): the draft head copy holds Q8_0 rows (head::draft_head_bytes)
    bool            head_q8    = false;
    // TTTS3: the PLE key and value's format (UD-Q4_K_XL: Q8_0 as stored) and TTTS2's F32 taps: their prompt replicas'
    // bytes (prompt_replica_bytes)
    fn::ple::kv_fmt ple_kv     = fn::ple::kv_fmt::bf16;
    bool            ple_conv32 = false;
};

// TG1: the parts of the "round and pass (TG1)" class whose layout fn/model/pass.cpp carves (256-byte aligned pieces)
int64_t pass_round_bytes();  // the descriptor, then the round state
int64_t pass_commit_bytes(); // the commit's error-word pointers (SR1: no segments)
int64_t pass_embed_bytes();  // hres, hpost, hx of layer 0's input
int64_t pass_head_bytes();   // the head's moments, mixed half, full row and greedy pairs

// PF1 (FC-ST1): one checkpoint on one card: every GDN layer's state and convolution history, the PLE history (one
// version each) and the draft's retained carry [4][1280] F32; ME11: each GDN layer's state is its selected bank and
// up to five records (the selector's live steps), 1,572,864 + 82,560 bytes
int64_t checkpoint_bytes(const state_params & p);

// the per-cell bytes of the classes that grow with capacity, per card (KV, draft KV, summaries); KVM1: raw index keys
// are fixed 16-cell rings (0 bytes/cell); split Q8 merges K+V scales into one part when <= 8 Q8 layers on the box
int64_t bytes_per_cell(int32_t        card,
                       bool           kv_q8        = false,
                       const window & w            = window(),
                       bool           draft_sparse = true,
                       bool           draft_kv_q8  = false,
                       bool           idx_f16      = false);
// KVM1: count of QSA layers in window w (total, and owned by card)
int32_t window_qsa_layers(const window & w);
int32_t window_index_owned(const window & w, int32_t card);
// KVM1: whether target KV Q8 scales merge K and V into one "KV scales" part (<= 8 Q8 attention layers on the box)
bool kv_q8_scales_merged(const window & w, bool draft_kv_q8 = false);
// KV8: the FP16 scales a cell in each of the q8 scale parts (12 QSA layers x 4 groups of 64, padded to 64: 128 bytes,
// so a 16,384-cell page's slice is 2 MiB, the VMM granularity)
constexpr int32_t kv_q8_scale_stride = 64;

// the classes in reservation order: target KV, draft KV, target index keys and summaries, draft index (SP2: both
// cards),
// the draft head copy (DR1: 57,671,680 + 131,072 bytes a card), GDN state, convolution histories, kernel workspaces
// and constants, the round and pass (TG1), the sampler (SM1), the prefill checkpoints and PLE staging (PF1)
std::vector<buffer_class> state_classes(const state_params & p);
// ME1: whether a class is allocated in pinned host memory: the prefill checkpoints (PF1; BG3: on every configuration,
// one book a slot), and with the host-backed KV tier (kv_host) the target and draft KV (mapped: the tier's gathers and the draft's prompt K/V writes
// reach it from the device); ME6: and the target and draft index keys (mapped, the tier's key history); VIS1: the
// vision staging (not mapped)
bool host_class(const std::string & name, bool single, bool kv_host);

// the prefill chunk buffers of one chunk size (the prefill design's memory formulas; EP1's workspace)
buffer_class chunk_class(int32_t chunk_rows);

// MU1 (multi-slot serving, --parallel 2..4 on resident TP): a slot's own classes, its frame: the KV, the index keys and
// summaries, the GDN state and histories, the round and pass, the draft round and the sampler. A multi-slot load
// reserves them once a slot (model::slot_state); every other class (the weights' copies, the kernel workspaces, the
// prompt buffers, the checkpoints) is the engine's, once a load. A one-slot load is unchanged. MXMU1 (two slots on one
// card with the host-backed tier): also each slot's host key history (ME6) and device window (ME1, ME6)
bool slot_class(const std::string & name);
// MU1: the slot classes whose per-cell parts a multi-slot load takes from the shared KV pool (fn/model/kv_pool.h)
// instead of a reservation of their own: each slot sees the whole capacity, the slots together use it once
bool pooled_class(const std::string & name);
// MU1: the KV pool's page (cells): 16 pages of 16,384 at 262,144 cells; every pooled part's page slice is a multiple of
// the CUDA allocation granularity (2 MiB on sm_70)
constexpr int32_t kv_page_cells = 16384;
// MU1: the other-reader lane (a multi-slot load only): its own prompt arena, laid out for chunks of at most lane_rows
// rows in halves of lane_half_rows, and one PLE staging slot of lane_rows rows, so a reader TU serves out of turn runs
// a chunk while the live reader's chunk stays suspended in the main arena
constexpr int32_t lane_rows = 4096;
constexpr int32_t lane_half_rows = 2048;
std::vector<buffer_class> lane_classes();

// VIS1 Stage B (a vision projector loaded, on the box that embeds: win.ple()): the vision service's memory, in three
// classes (vision_classes, in this order). "vision weights (VIS1)": the encoder's share of the projector (card 0:
// blocks 0 .. 13 and the patch embedding; card 1: blocks 14 .. 26 and the merger). "vision work (VIS1)", its parts in
// vision_part order: the encoder's scratch (both cards; at load also the weights' conversion staging), then for each
// read lane L (lane 1 with the other-reader lane only, else 0 bytes): the image's encoder rows [4,096][2,560] F32
// (card 1, the merger's card), the chunk's supplied rows (card c's half, [lane rows][1,280] F32) and its rope planes
// ([lane rows][4] then [lane rows / 4 + 1][4] int32). On the split's front the work class is a view of the
// other-reader arena (MU1), which the split never reads in (one read at a time, lane 0), so the KV pool loses nothing.
// "vision staging (VIS1)" (host, pinned, not mapped): the patch rows of one image (card 0) and each lane's two plane
// upload slots (both cards). Sizes from fn/vision/sizes.h, filled by the caller
struct vision_params {
    int64_t weights[2]   = { 0, 0 };
    int64_t scratch      = 0;
    int64_t patch_stage  = 0;
    int32_t lanes        = 1;
    int32_t lane_rows[2] = { 8192, fn::model::lane_rows };  // lane 0: pf_chunk_rows
    // the split's back: the rope planes and their slots only (it embeds nothing: no weights, scratch or rows)
    bool    planes_only  = false;
    // one box (it drafts over the rows it supplies): the weights class's image-token row on each card, the draft's
    // input at image rows (vision_service::token_row; the split's back embeds the tokens itself)
    bool    token_row    = false;
    // VIS1B (Route B, --fnfl-mmproj-host): the projector lives in host memory. "vision weights (VIS1)" reserves no
    // weight bytes and "vision work (VIS1)" no scratch (the token-row sliver and the lane parts stay); a card's
    // share is borrowed from the device when the service's image queue gains work and returned when it drains
    // (vision_service::borrow / unborrow). The fourth class is host-pinned: each card's converted share, the exact
    // bytes upload produces (vision::weight_bytes a card), read back by one flat H2D copy at each borrow
    bool host_weights = false;
};

// the image-token row (vision_params::token_row), each card: the token (int32) and the embed error word, then
// fn/kernels/embed embed_rows' outputs for that one row, F32: its own half [1280], the peer's half received [1280],
// the full row [2560] (the draft's input) and the four streams [4][2560]; each 256-byte aligned
constexpr int64_t vtr_tok = 0, vtr_err = 16, vtr_own = 256, vtr_recv = vtr_own + 1280 * 4,
                  vtr_full = vtr_recv + 1280 * 4, vtr_streams = vtr_full + 2560 * 4,
                  vision_token_row_bytes = vtr_streams + 4 * 2560 * 4;

enum vision_part : int32_t { vp_scratch, vp_rows, vp_supply, vp_planes };  // lane L's: vp_rows + 3 L ..

constexpr int32_t vision_lane_part(int32_t part, int32_t lane) {
    return part < vp_rows ? part : part + 3 * lane;
}

enum vision_stage_part : int32_t { vs_patch, vs_planes };  // lane L's plane slots: vs_planes + L

// the plane bytes of a lane of `rows` rows: the planes, then (256-byte aligned) the block planes
int64_t                   vision_plane_bytes(int32_t rows);
int64_t                   vision_bplane_offset(int32_t rows);
std::vector<buffer_class> vision_classes(const vision_params & p);

} // namespace fn::model
