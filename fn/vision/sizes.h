#pragma once

// VIS1 Stage B: the vision module's memory, as arithmetic (host only, no CUDA), so the loader can declare it as a
// state class before anything is placed: the encoder's scratch (encoder.h) and a card's share of the weights
// (weights.h device_weights::upload, whose layout is this plan: upload refuses a mismatch).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fn::vision {

constexpr int32_t enc_chunk    = 2048;  // rows a product chunk
constexpr int32_t vision_split = 14;    // the two-card placement: blocks 0 .. 13 on card 0, 14 .. 26 on card 1

struct scratch_plan {
    int32_t max_p = 0, max_pp = 0, chunk = 0;
    size_t  x = 0, h = 0, qkv = 0, q_bytes = 0, f32 = 0, f16 = 0, total = 0;  // offsets and sizes
};

scratch_plan plan_scratch(int32_t max_patches, int32_t chunk = enc_chunk);

// the pieces of one card's share at their offsets: the canonical walk (the order device_weights::upload lays them:
// each block's vectors then its matrices, FP16 words then F32 column scales, then the embedding's vectors, then the
// merger's vectors and matrices, every piece 256-byte aligned). weight_bytes is its total; device_weights::place
// points a borrowed arena with it, so the Route B arena and the reserved class cannot drift from the plan (risk #9)
struct weight_layout {
    struct block {
        size_t ln1_w = 0, ln1_b = 0, ln2_w = 0, ln2_b = 0, qkv_b = 0, o_b = 0, up_b = 0, down_b = 0;
        size_t qkv = 0, qkv_s = 0, o = 0, o_s = 0, up = 0, up_s = 0, down = 0, down_s = 0;
    };
    std::vector<block> blk;  // blk[i] is block b0 + i
    size_t             patch = 0, patch_b = 0, pos = 0;                        // when embed
    size_t             post_w = 0, post_b = 0, mm0_b = 0, mm2_b = 0;          // when merger
    size_t             mm0 = 0, mm0_s = 0, mm2 = 0, mm2_s = 0;                // when merger
    size_t             total = 0;
};

weight_layout layout_weights(int32_t b0, int32_t b1, bool embed, bool merger);

// the bytes of one card's share: blocks [b0, b1), the patch embedding and position table when embed, post_ln and the
// merger when merger (every piece 256-byte aligned, as upload lays them out)
size_t weight_bytes(int32_t b0, int32_t b1, bool embed, bool merger);

// VIS1B stream (--fnfl-mmproj-host-stream): the pinned share's upload stages, in run order. Stage i (block b0 + i)
// is that block's bytes, one contiguous span [lo1, hi1) of the card's walk; card 0's first stage carries the patch
// embedding and position table as its extra span [lo2, hi2) (embed runs before block 0 and its weights live with
// the block's until embed's kernels drain), and a merger card's last stage carries post_ln and the merger (they run
// after the last block). One rotating device arena of the largest stage holds whichever stage runs next
struct stage_span {
    size_t lo1 = 0, hi1 = 0;  // the block stage's span in the card's walk
    size_t lo2 = 0, hi2 = 0;  // the extra span riding it (the patch embedding), empty when lo2 == hi2
    size_t bytes() const { return (hi1 - lo1) + (hi2 - lo2); }
};

struct stage_plan {
    std::vector<stage_span> stage;  // b1 - b0 block stages, the merger's own span last when merger
    size_t                  arena = 0;  // the largest stage: the rotating borrow arena's bytes
    size_t embed_off() const { return stage[0].hi1 - stage[0].lo1; }  // the embedding's arena offset in stage 0
    size_t merger_stage() const { return stage.size() - 1; }          // the merger stage's index (merger cards)
};

// the card share's stages from the canonical walk (host arithmetic only, as layout_weights); arena = max stage
stage_plan plan_stages(int32_t b0, int32_t b1, bool embed, bool merger);

// the largest matrix's BF16 bytes in a share (upload's staging, which the encoder's scratch holds at load)
size_t weight_stage_bytes(int32_t b0, int32_t b1, bool merger);

// the patch rows' host staging of one image (encoder::embed): max_patches x 768 F32
size_t patch_stage_bytes(int32_t max_patches);

}  // namespace fn::vision
