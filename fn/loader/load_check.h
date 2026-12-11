#pragma once

// fnfl-drive load-plan and load-check (R1).
//
// load-plan (CPU only, no GPU): opens the deployed files, checks them against the placement, hashes every tensor's
// card slices (written to OUT/gguf-slices.sha256 for load-check) and runs the loader's fill and the placement check on
// the host (verify_host), so a load on the cards is spent only on a plan that already checks out.
//
// load-check (both cards): one model load. The CUDA context, the weights (allocated, filled, read back and hashed
// against the GGUF slices), every state and workspace class, the exchange rings, the prefill chunk buffers for 1,536
// and 3,072 rows, and the graph-instance allowance, with cudaMemGetInfo before and after each; the account per class
// and card, and the 192K chunk decision. Prints "load-check: PASS" and returns 0 when every placement sum and hash
// holds and every class is reserved. No kernel runs.

#include <cstdint>
#include <string>

struct fnfl_load_check_args {
    std::string out_dir;
    std::string model_path;
    std::string draft_path;
    int32_t n_cells = 0; // capacity a slot
    int32_t threads_per_card = 5;
};

int fnfl_load_plan(const fnfl_load_check_args & a);
int fnfl_load_check(const fnfl_load_check_args & a);

// TTTS1 (fnfl-drive split-plan, CPU only, no GPU): a split's per-box plan. For each stage (the front: layers
// 0 .. k - 1 with the embeddings; the back: k .. 47 with the head and the draft) the model is opened with the stage's
// window (the placement, no fill), and each card's weight bytes and its state at slots slots are printed: the slot
// classes x slots, the KV pool (the capacity classes at pool_cells, fn/model/state.h bytes_per_cell), the engine's
// classes and the other-reader lane, in BF16 and q8 KV. The headroom: a measured free figure (free_*: GiB a card after
// a split engine came up, its config cal_*) less the planned growth from that config to this one (the CUDA context,
// graphs, frames and rings, not in the plan, taken as the measured config's)
struct fnfl_split_plan_args {
    std::string model_path, draft_path;
    int32_t     k = 26, slots = 8, slot_cells = 262144, pool_cells = 819200;
    std::string cal_model, cal_draft;
    int32_t     cal_k = 27, cal_slots = 8, cal_slot_cells = 16384, cal_pool_cells = 131072;
    bool        cal_q8        = true;
    double      free_front[2] = { -1, -1 }, free_back[2] = { -1, -1 };
    // MUP2 piece 5: with both boxes' calibrations, the largest pool (q8, a multiple of the 16,384-cell page) that leaves
    // floor_mib free a card, after reserve_front_gib a front card (VIS1's encoder on the front box) and reserve_back_gib a back
    // card
    double      floor_mib = 384, reserve_front_gib = 0, reserve_back_gib = 0;
    bool        images       = false;  // VIS1 Stage B (--images): the front reads images (--mmproj)
    bool        draft_sparse = true;   // KVM1: sparse draft index
    bool        draft_kv_q8  = true;   // KVM1 Stage 2A (auto with q8 target -> true)
    bool        idx_f16      = false;  // KVM1 Stage 2B (--index-format f16)
};

int fnfl_split_plan(const fnfl_split_plan_args & a);
