#pragma once

// F16P3 (s1): a slot's state as one host blob, for the RAM state cache (state_cache.h). Host only: the format, the
// section plan and every check run without CUDA (fnfl-drive state-cache-test); prefiller::state_dump and state_adopt
// copy the device bytes through a plan made here.
//
// A blob is a header, its section table and the payload (each section 64-byte aligned):
// - up to two restore points, each a checkpoint a card: the packed bytes prefiller::save writes (ck_pool.h
//   checkpoint_blob): the GDN layers' committed bank, their live records and current convolution history, the PLE
//   history and the draft's carry. Point 0 is the slot's state at n; point 1 the slot's newest checkpoint below n
//   (its prompt's end, as a rule), which a chat follow-up reaches when its template re-renders the answer differently
//   (BG2 cannot splice it back). The "GDN state" and "convolution histories" classes never travel whole: a
//   checkpoint holds every byte of them a restore reads (keberhart s1 dumped both whole, about 0.25 GiB a blob).
// - the per-cell parts' rows [0, n): the target KV (and KV8's scale rows), the draft KV, the index keys.
// - the summaries' tiles that cover blocks [0, ceil(n / 4)) (32 blocks a tile), not the capacity's whole table.
// - the draft index's select depth, whole. The indexer's weight copies belong to the load and never travel.
// Adopt takes the deepest point the new prompt shares, uploads the parts' rows below it, puts its checkpoint into the
// slot's book, and the next read restores from it through prefiller::begin, the path an ordinary checkpoint takes. Adopt refuses a blob whose table differs from the one this
// engine plans for the same n (another format, capacity, window or draft), before it touches the slot.

#include "fn/model/state.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::runtime {

constexpr uint32_t state_blob_magic   = 0x32425346u;  // "FSB2", little-endian
constexpr uint32_t state_blob_version = 4;  // 4: KVM1 tail keys in checkpoints, draft KV & index summary formats
constexpr int32_t  state_sec_checkpoint = -1;  // a section's cls: a restore point's packed checkpoint (part: the point)
constexpr int64_t  state_sec_align      = 64;
constexpr int32_t  state_max_points     = 2;

// the KV and summary formats at dump; adopt requires the same
enum class state_kv_fmt : int32_t { bf16 = 1, q8 = 2 };
enum class state_draft_kv_fmt : int32_t { f16 = 1, q8 = 2 };
enum class state_idx_fmt : int32_t { f32 = 1, f16 = 2 };

// a restore point: a position the blob's rows cover and the slot's checkpoint there
struct state_point {
    int64_t  pos       = 0;  // 1 .. n
    uint64_t key       = 0;  // token_key over the pos tokens (the book entry's key)
    int64_t  index_n   = 0;  // SP2: the draft index's valid cells there
    int32_t  gdn_steps = 0;  // ME11: the checkpoint's live records a GDN layer
    int32_t  pad       = 0;
};

struct state_blob_head {
    uint32_t    magic        = state_blob_magic;
    uint32_t    version      = state_blob_version;
    int32_t     fmt          = 0;  // state_kv_fmt
    int32_t     n_points     = 0;  // 1 .. state_max_points; point 0 at n, point 1 below it
    int64_t     cells        = 0;  // a slot's logical capacity
    int64_t     n            = 0;  // the rows the blob holds, 1 .. cells
    state_point point[state_max_points];
    int32_t     n_secs       = 0;
    int32_t     draft_kv_fmt = int32_t(state_draft_kv_fmt::f16);  // KVM1
    int32_t     idx_fmt      = int32_t(state_idx_fmt::f32);       // KVM1
    int32_t     pad          = 0;
};

struct state_blob_sec {
    int32_t cls    = 0;  // index into state_class_names(), or state_sec_checkpoint
    int32_t part   = 0;  // index into the class's parts (a checkpoint section: its restore point)
    int32_t card   = 0;
    int32_t pad    = 0;
    int64_t cap    = 0;  // the part's bytes on this card in the plan (a checkpoint: its packed bytes)
    int64_t bytes  = 0;  // the payload's bytes
    int64_t offset = 0;  // from the blob's start
};

// the classes the plan walks, in this order. "GDN state" and "convolution histories" are named so the plan can
// show they never travel; the host-backed tier's classes are refused before a plan is made (resident TP only)
const std::vector<const char *> & state_class_names();

enum class state_part_mode { skip, rows, summary_tiles, whole };
state_part_mode state_part_dump_mode(const std::string & cls, const std::string & part);

// the bytes of a summaries part that cover the blocks of n cells: whole 32-block tiles, at most cap
int64_t state_summary_prefix(int64_t cap, int64_t cells, int64_t n);

// what a plan reads: classes[i] is state_class_names()[i]'s plan (nullptr: not reserved here); live[i][p][c] the
// bytes part p holds on card c now (a pooled part: its mapped prefix; empty live[i]: all of it). ck_bytes[k][c]:
// restore point k's packed checkpoint bytes on card c (0: none there); n_points of them
struct state_plan_in {
    std::vector<const model::buffer_class *>             classes;
    std::vector<std::vector<std::array<int64_t, 2>>>     live;
    int64_t                                              cells    = 0;
    int64_t                                              n        = 0;
    int32_t                                              n_points = 1;
    std::array<std::array<int64_t, 2>, state_max_points> ck_bytes = {};
};

// the sections and the blob's total bytes. False (err) when n is outside 1 .. cells, a row part is not a whole
// number of rows, or a part holds fewer bytes than the rows it must give (a pooled slot whose pages do not cover n)
bool state_blob_plan(const state_plan_in & in, std::vector<state_blob_sec> & secs, int64_t & total, std::string & err);

// the bytes of a part's section an adopt at pos uploads: rows [0, pos), the summary tiles that cover pos, or whole
int64_t state_sec_bytes_at(const state_blob_sec & s, const char * cls, const std::string & part, int64_t cells,
                           int64_t pos);

// the deepest restore point whose prefix tok[0, pos) carries (its key), with pos at most n_max; -1 when none
int32_t state_blob_point(const state_blob_head & head, const int32_t * tok, int64_t n_tok, int64_t n_max);

int64_t state_blob_table_bytes(int32_t n_secs);

// the header and the table at dst (the payload untouched)
void state_blob_write(uint8_t * dst, const state_blob_head & head, const std::vector<state_blob_sec> & secs);
// the header and table back, checked: magic and version, n inside 1 .. cells, every section aligned, inside total
// and after the previous one
bool state_blob_read(const uint8_t *               blob,
                     int64_t                       total,
                     state_blob_head &             head,
                     std::vector<state_blob_sec> & secs,
                     std::string &                 err);
// adopt's refusal before the slot is touched: the format and capacity are this engine's, and the blob's table is
// the table this engine plans for head.n (in.n and in.n_points are set from it; in.ck_bytes are the packed bytes
// for each point's gdn_steps)
bool state_blob_adopt_check(const state_blob_head &             head,
                            const std::vector<state_blob_sec> & secs,
                            state_plan_in                       in,
                            state_kv_fmt                        fmt,
                            std::string &                       err,
                            state_draft_kv_fmt                  draft_kv_fmt = state_draft_kv_fmt::f16,
                            state_idx_fmt                       idx_fmt      = state_idx_fmt::f32);

}  // namespace fn::runtime
