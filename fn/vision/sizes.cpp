#include "fn/vision/sizes.h"

#include "fn/vision/image.h"
#include "fn/vision/profile.h"

#include <algorithm>

namespace fn::vision {

namespace {

size_t up_to(size_t x) {
    return (x + 255) / 256 * 256;
}

int32_t round64(int32_t x) {
    return (x + 63) / 64 * 64;
}

}  // namespace

scratch_plan plan_scratch(int32_t max_patches, int32_t chunk) {
    scratch_plan p;
    p.max_p         = max_patches;
    p.max_pp        = round64(max_patches);
    p.chunk         = chunk;
    size_t     off  = 0;
    const auto take = [&](size_t b) {
        const size_t o = off;
        off            = up_to(off + b);
        return o;
    };
    p.x       = take(size_t(p.max_p) * width * 4);
    p.h       = take(size_t(p.max_pp) * width * 2);
    p.q_bytes = size_t(p.max_pp) * (2 * heads * head_dim + heads * head_pad) * 2;
    p.q_bytes = std::max(p.q_bytes, size_t(p.max_p) * patch_vals * 4);
    p.qkv     = take(p.q_bytes);
    p.f32     = take(size_t(chunk) * merged * 4);
    p.f16     = take(size_t(chunk) * merged * 2);
    p.total   = off;
    return p;
}

weight_layout layout_weights(int32_t b0, int32_t b1, bool embed, bool merger) {
    // the order of device_weights::upload: each block's vectors then its matrices (FP16 words, then F32 column
    // scales), then the embedding's vectors, then the merger's vectors and matrices
    weight_layout L;
    size_t        total = 0;
    const auto    take  = [&](size_t n) {
        const size_t o = total;
        total          = up_to(total + n);
        return o;
    };
    for (int32_t b = b0; b < b1; ++b) {
        weight_layout::block x;
        x.ln1_w  = take(size_t(width) * 4);
        x.ln1_b  = take(size_t(width) * 4);
        x.ln2_w  = take(size_t(width) * 4);
        x.ln2_b  = take(size_t(width) * 4);
        x.qkv_b  = take(size_t(qkv_width) * 4);
        x.o_b    = take(size_t(width) * 4);
        x.up_b   = take(size_t(ffn_pad) * 4);
        x.down_b = take(size_t(width) * 4);
        x.qkv    = take(size_t(qkv_width) * width * 2);
        x.qkv_s  = take(size_t(qkv_width) * 4);
        x.o      = take(size_t(width) * width * 2);
        x.o_s    = take(size_t(width) * 4);
        x.up     = take(size_t(ffn_pad) * width * 2);
        x.up_s   = take(size_t(ffn_pad) * 4);
        x.down   = take(size_t(width) * ffn_pad * 2);
        x.down_s = take(size_t(width) * 4);
        L.blk.push_back(x);
    }
    if (embed) {
        L.patch   = take(size_t(width) * patch_vals * 4);
        L.patch_b = take(size_t(width) * 4);
        L.pos     = take(size_t(pos_side) * pos_side * width * 4);
    }
    if (merger) {
        L.post_w = take(size_t(width) * 4);
        L.post_b = take(size_t(width) * 4);
        L.mm0_b  = take(size_t(merged) * 4);
        L.mm2_b  = take(size_t(out_width) * 4);
        L.mm0    = take(size_t(merged) * merged * 2);
        L.mm0_s  = take(size_t(merged) * 4);
        L.mm2    = take(size_t(out_width) * merged * 2);
        L.mm2_s  = take(size_t(out_width) * 4);
    }
    L.total = total;
    return L;
}

size_t weight_bytes(int32_t b0, int32_t b1, bool embed, bool merger) {
    return layout_weights(b0, b1, embed, merger).total;
}

stage_plan plan_stages(int32_t b0, int32_t b1, bool embed, bool merger) {
    // the spans cut out of the canonical walk: each block's bytes are contiguous (its pieces sit between its
    // successor's first piece - or the embedding's / the merger's first piece - and the walk's total), so one
    // H2D per span lays a stage's bytes at the offsets place_stages points them at
    const weight_layout L  = layout_weights(b0, b1, embed, merger);
    stage_plan          P;
    const size_t        n = L.blk.size();
    const size_t        embed_hi = merger ? L.post_w : L.total;  // the embedding's span ends at the merger's start
    for (size_t i = 0; i < n; ++i) {
        stage_span s;
        s.lo1 = L.blk[i].ln1_w;
        s.hi1 = i + 1 < n ? L.blk[i + 1].ln1_w : (embed ? L.patch : (merger ? L.post_w : L.total));
        if (embed && i == 0) {
            s.lo2 = L.patch;
            s.hi2 = embed_hi;
        }
        P.arena = std::max(P.arena, s.bytes());
        P.stage.push_back(s);
    }
    if (merger) {
        stage_span s;
        s.lo1 = L.post_w;
        s.hi1 = L.total;
        P.arena = std::max(P.arena, s.bytes());
        P.stage.push_back(s);
    }
    return P;
}

size_t weight_stage_bytes(int32_t b0, int32_t b1, bool merger) {
    size_t s = 0;
    if (b1 > b0) {
        s = std::max({ size_t(qkv_width) * width, size_t(width) * width, size_t(ffn_pad) * width }) * 2;
    }
    if (merger) {
        s = std::max({ s, size_t(merged) * merged * 2, size_t(out_width) * merged * 2 });
    }
    return s;
}

size_t patch_stage_bytes(int32_t max_patches) {
    return size_t(max_patches) * patch_vals * 4;
}

}  // namespace fn::vision
