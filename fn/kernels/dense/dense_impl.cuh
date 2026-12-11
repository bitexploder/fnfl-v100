#pragma once

// F16P2b part 2: dense.cu's device code, host descriptors and joint launch templates, shared by dense.cu (the lone
// products and the dispatch) and dense_joint_u2.cu .. dense_joint_u8.cu (each one U's joint launches, compiled in
// parallel). The joint launch templates are instantiated only in their U's file (extern template below).

#include "fn/kernels/act/act_warp.cuh"
#include "fn/kernels/dense/dense.h"
#include "fn/kernels/dense/dense_dec.cuh"
#include "fn/kernels/dense/dense_mma.cuh"
#include "fn/kernels/dense/dense_steps.h"
#include "fn/kernels/dense/iq3s.cuh"
#include "fn/kernels/gdn/gdn_conv.cuh"
#include "fn/kernels/round/version.h"
#include "fn/xchg/xchg.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>

namespace fn::dense::detail {


constexpr int32_t n_sm = 72;       // the PG500-216 (GUIDE section 1): one block an SM
constexpr int32_t n_threads = 512; // 16 warps an SM
constexpr int32_t n_warps = n_threads / 32;
constexpr int32_t n_grid_warps = n_sm * n_warps;
constexpr int32_t tile_bf = 4;    // rows of a BF16 or F32 tile (32 lanes a row)
constexpr int32_t part_slot = 32; // floats a unit's partial sums take: [8 rows][4 B]
constexpr int32_t part4_slot = 8; // SP2: a unit's row-4 partial sums: [8 rows]
constexpr int32_t iq3s_grid_bytes = 2048;
constexpr float route_floor = 6.103515625e-5f; // the weights' sum is clamped below at F16's smallest normal (ggml)

inline int32_t n_steps(int32_t k) {
    return (k + step_k - 1) / step_k;
}

// TTTS6: the formats an instance compiles: all (the shared kernels), Q8_0 only, or Q8_0 and BF16 (UD-Q4_K_XL's sites,
// product_args::q8). A format outside the set has no code in the instance; the paths it keeps are the shared ones.
enum class fset : int32_t { all, q8, q8_bf16 };

template <fset S> __host__ __device__ constexpr bool has_fmt(fmt f) {
    return S == fset::all || f == fmt::q8_0 || (S == fset::q8_bf16 && f == fmt::bf16);
}

// TTTS6 item 2: the instances other than fset::all stage only block b's K steps [lo[b], hi[b]) (dense.h stage_steps)
static_assert(sizeof(stage_steps::lo) == n_sm && sizeof(stage_steps::hi) == n_sm, "stage_steps: a byte a block");
constexpr int32_t runs_step = step_k / 32;  // staged runs of 32 values a step

// ---- device helpers ---------------------------------------------------------------------------------------------
// a line into L2 ahead of its use (PTX prefetch.global.L2: no register, no wait)
__device__ __forceinline__ void prefetch_l2(const void * p) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

// The lane index read afresh (volatile), so per-unit address terms built from it are not hoisted out of the unit loop
// and held live across every format's path (that pushed the kernel past 128 registers)
__device__ __forceinline__ int32_t lane_id() {
    int32_t l;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}
// v, hidden from the optimizer, so a value derived from it is computed where it is used, not hoisted and held
__device__ __forceinline__ int32_t opaque(int32_t v) {
    asm volatile("" : "+r"(v));
    return v;
}

// ---- units -----------------------------------------------------------------------------------------------------
struct mat_desc {
    const uint8_t * w;
    float * out;
    const float * scale;
    int32_t m, f, e, pair, split;
    int32_t tiles;     // row tiles
    int32_t unit_base; // first unit
    int32_t steps;     // steps of a row (the last may be partial)
    int32_t sp;        // steps a K part
    int32_t part_off;  // floats into the partials (SP2: row 4's at part_off / 4 into L.part4)
    int32_t cnt_off;   // counters (glu_up: its gate's)
};

struct launch_desc {
    mat_desc mats[max_mats];
    int32_t n_mats, k, n_units;
    int32_t need_xq, need_grid, need_kv;
    const int8_t * xc;
    const float2 * xs;
    const float * xf;
    const uint8_t * grids;
    int8_t * glu_codes;
    float * glu_scales;
    float * glu_f32;
    float * part;
    uint32_t * cnt;
    // the router: its two matrices, the blocks' arrival counter (after the others), the outputs
    int32_t route_logits, route_gate;
    uint32_t * route_cnt;
    int32_t * ids;
    float * wts;
    float * sg;
    int32_t smem_route; // byte offset of the route epilogue's shared memory
    // the GDN convolution epilogue (epi conv_silu): taps, history (fn::gdn layouts) and the committed slot (SR1)
    const float * conv_w;
    float * conv_hist;
    const uint32_t * conv_cur;
    // HC3: X-HMIX's acquire (dense.h); hmix null: none
    const float * hmix;
    uint32_t * err;
    int32_t hmix_peer, need_xf;
    float * part4; // SP2: row 4's partials (B = 5 launches; work_layout::part4_floats), last so the fields above keep
                   // their places
};

// a finished output value, scaled by row b's factor when the matrix has one (the shared down's gate)
__device__ __forceinline__ float scaled(const mat_desc & md, int32_t b, float v) {
    return md.scale != nullptr ? __fmul_rn(v, md.scale[b]) : v;
}

// The sum of n split parts p[0], p[stride], ... in part order, as a serial loop adds them (bitwise), with every part's
// L2 load issued before the first add (DP2 H3): the last arriver waits one round trip, not one a part. n <= max_split
// (12, the target's most K steps; describe and choose_splits keep a split within it at the draft's K 5,120).
constexpr int32_t max_parts = max_split;
__device__ __forceinline__ float sum_parts(const float * p, int32_t n, int32_t stride) {
    float v[max_parts];
#pragma unroll
    for (int32_t i = 0; i < max_parts; ++i) {
        v[i] = i < n ? __ldcg(p + i * stride) : 0.0f;
    }
    float s = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < max_parts; ++i) {
        s = i < n ? s + v[i] : s;
    }
    return s;
}

// The GLU's last arriver: per row b, the gate and up parts' sums (in part order), SiLU(g) u, its quantize and stores.
// Out of line, one copy a kernel, the rows in a loop (R17: inlined and unrolled in every format path it was about 16
// of a path's 29 KB at B = 3, and a gate/up launch, two formats, ran two copies). Every value comes by value: through
// a descriptor reference each field was a generic load in a dependent chain (DP2 R17a, reverted).
template <int B>
__device__ __noinline__ void glu_finish(const float * gp, const float * up, int32_t split, int32_t m, int32_t group,
                                        int32_t lane, int8_t * codes, float * scales, float * f32) {
    const int32_t t = 4 * group + (lane >> 3), slot = (lane & 7) * 4;
#pragma unroll 1
    for (int32_t b = 0; b < B; ++b) {
        const float g = sum_parts(gp + t * split * part_slot + slot + b, split, part_slot);
        const float u = sum_parts(up + t * split * part_slot + slot + b, split, part_slot);
        const float y = g / (1.0f + expf(-g)) * u;
        fn::act::put_run_warp(y, lane, codes + b * m + 32 * group, scales + 2 * (b * (m / 32) + group));
        if (f32 != nullptr) {
            f32[b * m + 32 * group + lane] = y;
        }
    }
}

// SP2: glu_finish at B = 5, a function of its own so the B <= 4 copies keep their code: rows 0..3 as glu_finish, then
// row 4 from the row-4 regions gp4 and up4 ([8 rows] a unit, the same part order)
// F16P2b: static (internal linkage), as dense_impl.cuh is in several translation units
static __device__ __noinline__ void glu_finish5(const float * gp, const float * up, const float * gp4,
                                                const float * up4, int32_t split, int32_t m, int32_t group,
                                                int32_t lane, int8_t * codes, float * scales, float * f32) {
    const int32_t t = 4 * group + (lane >> 3), slot = (lane & 7) * 4;
#pragma unroll 1
    for (int32_t b = 0; b < 5; ++b) {
        const bool r4 = b == 4;
        const float * gb = r4 ? gp4 + t * split * part4_slot + (lane & 7) : gp + t * split * part_slot + slot + b;
        const float * ub = r4 ? up4 + t * split * part4_slot + (lane & 7) : up + t * split * part_slot + slot + b;
        const int32_t stride = r4 ? part4_slot : part_slot;
        const float g = sum_parts(gb, split, stride);
        const float u = sum_parts(ub, split, stride);
        const float y = g / (1.0f + expf(-g)) * u;
        fn::act::put_run_warp(y, lane, codes + b * m + 32 * group, scales + 2 * (b * (m / 32) + group));
        if (f32 != nullptr) {
            f32[b * m + 32 * group + lane] = y;
        }
    }
}

// The GDN convolution epilogue of one finished column c (LP1; gdn_conv.cuh): xs holds its rows' products (rows
// B.. unused), out [B][5120] the post-SiLU values.
template <int B, int N>
__device__ __forceinline__ void conv_column_finish(const float * conv_w, float * hist, const uint32_t * cur_word,
                                                   float * out, int32_t c, const float (&xs)[N]) {
    const uint32_t cur = *cur_word; // the committed slot (SR1); this lane read it for the unit's prefetch
    const fn::gdn::conv_column cc = fn::gdn::conv_column_load(hist, conv_w, c, cur);
    float x[B], y[B];
#pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        x[b] = xs[b];
    }
    fn::gdn::conv_silu_epilogue<B>(cc, c, x, hist, cur, y);
#pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        out[b * fn::gdn::n_channel + c] = y[b];
    }
}

// Out of line, one copy a kernel, as glu_finish: only the conv_silu matrix's lanes call it, and inlined it would sit in
// every format path. x0..x3: rows 0..3 (rows B..3 unused); SP2: conv_finish5 adds row 4, so B <= 4 keep this code.
template <int B>
__device__ __noinline__ void conv_finish(const float * conv_w, float * hist, const uint32_t * cur_word, float * out,
                                         int32_t c, float x0, float x1, float x2, float x3) {
    const float xs[4] = {x0, x1, x2, x3};
    conv_column_finish<B>(conv_w, hist, cur_word, out, c, xs);
}
static __device__ __noinline__ void conv_finish5(const float * conv_w, float * hist, const uint32_t * cur_word,
                                                 float * out, int32_t c, float x0, float x1, float x2, float x3,
                                                 float x4) {
    const float xs[5] = {x0, x1, x2, x3, x4};
    conv_column_finish<5>(conv_w, hist, cur_word, out, c, xs);
}

// Ends a unit: (r, q) holds row r's sum for activation row q (valid lanes only). Unsplit plain products write it. Else
// it goes to the unit's partial slot, then the arrival counter of its group: the last unit of a group sums the parts
// in part order and runs the epilogue. Hand-off: partial stores; __threadfence (publication) before the counter's
// atomicAdd; the last arriver's __threadfence (acquire) before L2 reads (ld.cg) of the parts; it resets the counter,
// which frees the slots for the next launch (ordered by the kernel boundary).
// SP2, B = 5: v4 is row r's sum for activation row 4 (every lane of the row's group holds it); lane (r, 0) publishes
// it, into its own partial region (part4), before the same fence and count, so the last arriver sees all five rows.
template <int B>
__device__ __forceinline__ void finish(const launch_desc & L, const mat_desc & md, int32_t tile, int32_t kp,
                                       int32_t rows_tile, int32_t r, int32_t q, float v, float v4, int32_t lane) {
    const int32_t row = rows_tile * tile + r;
    const bool valid = r < rows_tile && q < B && row < md.m;
    const bool valid4 = B == 5 && r < rows_tile && q == 0 && row < md.m;
    if (md.e == static_cast<int32_t>(epi::conv_silu)) { // unsplit (describe): lane 4 r + b holds row r's x_b
        const int32_t l0 = lane & ~3;
        const float x0 = __shfl_sync(0xffffffffu, v, l0);
        const float x1 = __shfl_sync(0xffffffffu, v, l0 + 1);
        const float x2 = __shfl_sync(0xffffffffu, v, l0 + 2);
        const float x3 = __shfl_sync(0xffffffffu, v, l0 + 3);
        if (q == 0 && r < rows_tile && row < md.m) {
            if constexpr (B == 5) {
                conv_finish5(L.conv_w, L.conv_hist, L.conv_cur, md.out, row, x0, x1, x2, x3, v4);
            } else {
                conv_finish<B>(L.conv_w, L.conv_hist, L.conv_cur, md.out, row, x0, x1, x2, x3);
            }
        }
        return;
    }
    if (md.split == 1 && md.e == static_cast<int32_t>(epi::f32)) {
        if (valid) {
            md.out[q * md.m + row] = scaled(md, q, v);
        }
        if (valid4) {
            md.out[4 * md.m + row] = scaled(md, 4, v4);
        }
        return;
    }
    float * part = L.part + md.part_off;
    if (valid) {
        part[(tile * md.split + kp) * part_slot + r * 4 + q] = v;
    }
    if (valid4) {
        L.part4[md.part_off / 4 + (tile * md.split + kp) * part4_slot + r] = v4;
    }
    __threadfence();
    __syncwarp();
    const bool glu = md.e != static_cast<int32_t>(epi::f32);
    const int32_t group = glu ? tile / 4 : tile;
    const uint32_t need = static_cast<uint32_t>(glu ? 8 * md.split : md.split);
    uint32_t * cnt = L.cnt + md.cnt_off + group;
    uint32_t old = 0;
    if (lane == 0) {
        old = atomicAdd(cnt, 1u);
    }
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old != need - 1) {
        return;
    }
    __threadfence();
    if (!glu) {
        const int32_t rr = lane >> 2, bb = lane & 3, row2 = rows_tile * tile + rr;
        if (rr < rows_tile && bb < B && row2 < md.m) {
            const float s = sum_parts(part + tile * md.split * part_slot + lane, md.split, part_slot);
            md.out[bb * md.m + row2] = scaled(md, bb, s);
        }
        if constexpr (B == 5) { // row 4: lane rr' = lane < 8 sums its row's parts
            const int32_t row4 = rows_tile * tile + lane;
            if (lane < rows_tile && row4 < md.m) {
                const float s4 = sum_parts(L.part4 + md.part_off / 4 + tile * md.split * part4_slot + lane,
                                           md.split, part4_slot);
                md.out[4 * md.m + row4] = scaled(md, 4, s4);
            }
        }
    } else {
        const mat_desc & gm = md.e == static_cast<int32_t>(epi::glu_gate) ? md : L.mats[md.pair];
        const mat_desc & um = md.e == static_cast<int32_t>(epi::glu_up) ? md : L.mats[md.pair];
        if constexpr (B == 5) {
            glu_finish5(L.part + gm.part_off, L.part + um.part_off, L.part4 + gm.part_off / 4,
                        L.part4 + um.part_off / 4, md.split, md.m, group, lane, L.glu_codes, L.glu_scales, L.glu_f32);
        } else {
            glu_finish<B>(L.part + gm.part_off, L.part + um.part_off, md.split, md.m, group, lane, L.glu_codes,
                          L.glu_scales, L.glu_f32);
        }
    }
    if (lane == 0) {
        *cnt = 0u;
    }
}

// ---- the router's epilogue (DP2 Amendment 3) ---------------------------------------------------------------------
// One warp a row, all rows at once, in the launch's last block; per row, ggml's rule (dense.h). Lane l takes experts
// l + 32 i (i < 16) of the row's e = expf(l - max) values in shared memory. The 10 largest p (p descending, ties to the
// lower ID) by threshold: T, a lower bound of the 10th largest p, keeps the candidates p >= T (at least 10, every one
// of the 10 among them), which a bitonic network ranks.
constexpr int32_t route_cand = 64; // candidates a row ranks; a row with more takes the narrower pass
constexpr int32_t route_row_bytes = route_experts * 4 + route_cand * 8; // a row's e values, then its candidates

__device__ __forceinline__ uint32_t lanes_below(int32_t lane) {
    return (1u << lane) - 1u;
}

// x before y in the routing order: p descending, ties to the lower ID
__device__ __forceinline__ bool route_before(float px, int32_t ix, float py, int32_t iy) {
    return px > py || (px == py && ix < iy);
}

// One compare-exchange of the bitonic network: (p, id) against the pair j lanes away. flip: this element's half keeps
// the later of the two (the ascending halves and the upper lane of a descending pair).
__device__ __forceinline__ void route_cex(float & p, int32_t & id, int32_t j, bool flip) {
    const float po = __shfl_xor_sync(0xffffffffu, p, j);
    const int32_t io = __shfl_xor_sync(0xffffffffu, id, j);
    if (route_before(po, io, p, id) != flip) {
        p = po;
        id = io;
    }
}

// p of expert lane + 32 i: e x inv with a NaN sanitized to -FLT_MAX (ggml's rule, so a NaN cannot be selected twice;
// fmaxf drops a NaN)
__device__ __forceinline__ float route_p(const float * e, float inv, int32_t lane, int32_t i) {
    return fmaxf(e[lane + 32 * i] * inv, -FLT_MAX);
}

// 1 / x, correctly rounded, for a normal x whose exponent field is 1 .. 252 (a NaN stays NaN): the precise division's
// fast path (the reciprocal estimate and one Newton step, bitwise its result there) without the slow-path call and
// range test it has for other x
__device__ __forceinline__ float rcp_normal(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    const float t = fmaf(x, r, -1.0f);
    return fmaf(r, -t, r);
}

// The order-preserving key of p (p >= 0, or -FLT_MAX for a NaN row)
__device__ __forceinline__ uint32_t route_key(float p) {
    const uint32_t u = __float_as_uint(p);
    return u ^ ((u >> 31) != 0 ? 0xffffffffu : 0x80000000u);
}

// Candidate c of expert lane + 32 i to slot n + (c's below this lane), when in bounds; returns the count of c
__device__ __forceinline__ int32_t route_put(float2 * cand, bool c, float p, int32_t n, int32_t lane, int32_t i) {
    const uint32_t cb = __ballot_sync(0xffffffffu, c);
    const int32_t at = n + __popc(cb & lanes_below(lane));
    if (c && at < route_cand) {
        cand[at] = make_float2(p, __int_as_float(lane + 32 * i)); // the ID's bits carried in a float slot
    }
    return __popc(cb);
}

// The narrower pass, for a row with more than route_cand candidates (ties beyond the bound: equal or NaN logits): T =
// the exact 10th largest p by ballot counts over its key's 32 bits; the candidates are p > T and the first 10 p == T
// in ID order (at most 19). Rolled: it runs only for such rows.
__device__ __forceinline__ int32_t route_narrow(const float * e, float2 * cand, float inv, int32_t lane) {
    uint32_t k = 0;
#pragma unroll 1
    for (int32_t bit = 31; bit >= 0; --bit) {
        const uint32_t probe = k | (1u << bit);
        int32_t c = 0;
#pragma unroll 1
        for (int32_t i = 0; i < route_experts / 32; ++i) {
            c += __popc(__ballot_sync(0xffffffffu, route_key(route_p(e, inv, lane, i)) >= probe));
        }
        k = c >= route_used ? probe : k;
    }
    const float thr = __uint_as_float(k ^ ((k >> 31) != 0 ? 0x80000000u : 0xffffffffu));
    int32_t n = 0, ties = 0;
#pragma unroll 1
    for (int32_t i = 0; i < route_experts / 32; ++i) {
        const float p = route_p(e, inv, lane, i);
        const uint32_t tb = __ballot_sync(0xffffffffu, p == thr);
        const bool c = p > thr || (p == thr && ties + __popc(tb & lanes_below(lane)) < route_used);
        n += route_put(cand, c, p, n, lane, i);
        ties += __popc(tb);
    }
    return n;
}

// The router's epilogue in the launch's last block: warp b < rows runs row b and its shared gate's sigmoid (after the
// row: the division's slow path is a call, and a call in a branch before the row's shuffles made ptxas give each of
// them a divergent fallback path). Every value comes by value (a descriptor reference made each field a generic load,
// DP2 R17a). sm: the block's route shared memory, route_row_bytes a row. Inlined at its call sites: out of line,
// ptxas could not prove the warps converged either. FMU2: the joint kernel calls it per block of n_warps rows.
__device__ __forceinline__ void route_epilogue(const float * logits, const float * gate, int32_t * ids, float * wts,
                                               float * sg, uint8_t * sm, int32_t rows) {
    const int32_t lane = lane_id(), w = static_cast<int32_t>(threadIdx.x >> 5);
    if (w >= rows) {
        return;
    }
    const float g = __ldcg(gate + w);
    float * e = reinterpret_cast<float *>(sm + w * route_row_bytes);
    float2 * cand = reinterpret_cast<float2 *>(e + route_experts);
    // the row's logits to shared memory, and their maximum
    const float4 * src = reinterpret_cast<const float4 *>(logits + w * route_experts);
    float4 v[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        v[j] = __ldcg(src + lane + 32 * j);
    }
    float mx = -INFINITY;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        reinterpret_cast<float4 *>(e)[lane + 32 * j] = v[j];
        mx = fmaxf(mx, fmaxf(fmaxf(v[j].x, v[j].y), fmaxf(v[j].z, v[j].w)));
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    __syncwarp();
    // e = expf(l - max), the lane's sum in i order then a fixed tree, and the lane's largest e
    float sum = 0.0f, lmax = 0.0f;
#pragma unroll 4
    for (int32_t i = 0; i < route_experts / 32; ++i) {
        const float x = expf(e[lane + 32 * i] - mx);
        e[lane + 32 * i] = x;
        sum += x;
        lmax = fmaxf(lmax, x);
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float inv = rcp_normal(sum); // sum is in [1, 512] (the maximum's e is 1) or NaN
    // T: the 10th largest of the 32 lane maxima of e cut to its top 14 bits (e <= 1: bits 30 and 31 are clear), by
    // ballot counts, then scaled as p is. Any T at or below the 10th largest p is exact; the cut costs candidates only.
    // Two bits a step: the three probes of a step are independent.
    const uint32_t lkey = __float_as_uint(lmax);
    uint32_t t = 0;
#pragma unroll 1
    for (uint32_t one = 1u << 28; one >= (1u << 16); one >>= 2) {
        const auto at_least = [&](uint32_t probe) {
            return __popc(__ballot_sync(0xffffffffu, lkey >= probe)) >= route_used;
        };
        const bool c3 = at_least(t + 3u * one), c2 = at_least(t + 2u * one), c1 = at_least(t + one);
        t += c3 ? 3u * one : c2 ? 2u * one : c1 ? one : 0u;
    }
    const float thr = fmaxf(__uint_as_float(t) * inv, -FLT_MAX);
    // the candidates, four experts a step, their loads ahead of the step's stores (which could alias them)
    int32_t n = 0;
#pragma unroll 1
    for (int32_t i = 0; i < route_experts / 32; i += 4) {
        float p[4];
#pragma unroll
        for (int32_t u = 0; u < 4; ++u) {
            p[u] = route_p(e, inv, lane, i + u);
        }
#pragma unroll
        for (int32_t u = 0; u < 4; ++u) {
            n += route_put(cand, p[u] >= thr, p[u], n, lane, i + u);
        }
    }
    if (n > route_cand) {
        n = route_narrow(e, cand, inv, lane);
    }
    __syncwarp();
    // rank: a bitonic sort of the n (10 .. 64) candidates, padded to 16, 32 or 64 with -inf (pads' IDs above 511);
    // element i = lane (and lane + 32): its block of k sorts descending when (i & k) == 0
    float pa = -INFINITY, pb = -INFINITY;
    int32_t ia = route_experts + lane, ib = route_experts + 32 + lane;
    if (lane < n) {
        const float2 c = cand[lane];
        pa = c.x;
        ia = __float_as_int(c.y);
    }
    if (lane + 32 < n) {
        const float2 c = cand[lane + 32];
        pb = c.x;
        ib = __float_as_int(c.y);
    }
    const int32_t size = n <= 16 ? 16 : n <= 32 ? 32 : 64;
    if (size < 64) {
        // the stages (k, j) in one loop: slot a only
        int32_t k = 2, j = 1;
#pragma unroll 1
        for (;;) {
            route_cex(pa, ia, j, ((lane & j) != 0) != ((lane & k) != 0));
            if (j > 1) {
                j >>= 1;
            } else if (k < size) {
                k <<= 1;
                j = k >> 1;
            } else {
                break;
            }
        }
    } else {
#pragma unroll 1
        for (int32_t k = 2; k <= 64; k <<= 1) {
#pragma unroll 1
            for (int32_t j = k >> 1; j > 0; j >>= 1) {
                if (j == 32) {
                    // within the lane: the 64-block is descending, so slot a keeps the earlier
                    if (route_before(pb, ib, pa, ia)) {
                        const float tp = pa;
                        const int32_t ti = ia;
                        pa = pb;
                        ia = ib;
                        pb = tp;
                        ib = ti;
                    }
                    continue;
                }
                const bool upper = (lane & j) != 0;
                route_cex(pa, ia, j, upper != ((lane & k) != 0));
                route_cex(pb, ib, j, upper != (((lane + 32) & k) != 0));
            }
        }
    }
    // lanes 0 .. 9 hold the 10 in order; the weights' sum in rank order
    float ws = 0.0f;
#pragma unroll
    for (int32_t r = 0; r < route_used; ++r) {
        ws += __shfl_sync(0xffffffffu, pa, r);
    }
    if (lane < route_used) {
        ids[w * route_used + lane] = ia;
        wts[w * route_used + lane] = pa * rcp_normal(fmaxf(ws, route_floor)); // in [route_floor, 10]: p <= 1
    } else if (lane == 31) {
        sg[w] = 1.0f / (1.0f + expf(-g));
    }
}

template <fmt F, int B>
__device__ __forceinline__ void run_q(const launch_desc & L, const mat_desc & md, int32_t tile, int32_t kp,
                                      const act & x, const uint32_t * grid) {
    const int32_t lane = lane_id();
    const int32_t r = lane >> 2, q = lane & 3;
    // the IQ4 table, loaded per unit (an L1 hit) rather than held across units
    constexpr bool iq4 = F == fmt::iq4_xs || F == fmt::iq4_nl;
    const uint4 kv = iq4 ? __ldg(reinterpret_cast<const uint4 *>(L.grids + iq3s_grid_bytes)) : make_uint4(0, 0, 0, 0);
    constexpr int32_t full = step_bytes(F, 4);
    const int64_t tile_bytes = int64_t(tile_q) * sb_bytes(F) * L.k / step_k;
    const uint8_t * base = md.w + tile * tile_bytes;
    const int32_t s0 = kp * md.sp, s1 = s0 + md.sp;
    const int32_t n_full = min(s1, L.k / step_k) - s0; // full steps of this part (a tail step can only be last)
    float acc[B];
#pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        acc[b] = 0.0f;
    }
    // full steps with one load slot: each step's bytes are copied to registers and the slot is refilled with the next
    // step's at once, before the step's decode and dot products (DP1 step 8, change 1: refilling after the decode left
    // each lane with nothing in flight during it, and the launches ran latency-bound)
    cursor c = make_cursor<F>(base + int64_t(s0) * full, r, q);
    raw<F> v;
    dec64 o;
    // (the refill is unconditional inside the loop and the last step is peeled: a conditional refill made ptxas load
    // into new registers and copy them back, which spilled)
    if (n_full > 0) {
        load_full<F, 0>(v, c);
#pragma unroll 1
        for (int32_t i = 0; i + 1 < n_full; ++i) {
            const raw<F> cur = v;
            c.advance(full);
            load_full<F, 0>(v, c);
            decode<F>(cur, q, kv, grid, o);
            dots<F, B>(o, s0 + i, q, x, acc);
        }
        decode<F>(v, q, kv, grid, o);
        dots<F, B>(o, s0 + n_full - 1, q, x, acc);
    }
    if constexpr (has_tail(F)) { // K % 256 = 64 nq: a last step with nq lanes a row
        const int32_t nq = (L.k % step_k) / 64;
        if (nq > 0 && s1 * step_k > L.k && q < nq) {
            raw<F> rt;
            load_tail<F>(rt, base + int64_t(s0 + n_full) * full, r, q, nq);
            decode<F>(rt, q, kv, grid, o);
            dots<F, B>(o, s0 + n_full, q, x, acc);
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int32_t b = 0; b < B; ++b) {
        acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 1);
        acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 2);
        sum = q == b ? acc[b] : sum;
    }
    // SP2: row 4's sum is on every lane of the group after the same two shuffles
    finish<B>(L, md, tile, kp, tile_q, r, q, sum, B == 5 ? acc[B - 1] : 0.0f, lane);
}

// BF16 or F32 weights against F32 activations: a tile of 4 rows, one 16-byte load a row per lane per sub-step. BF16:
// lane l takes weights 8l .. 8l + 7 of each 256-weight step. F32 (the draft router's, DR1): each step is two sub-steps
// of 128 weights, lane l taking 4l .. 4l + 3 of each, so the load slots stay the BF16 path's size (a 32-byte lane
// slice spilled at B = 3 and 4).
template <fmt F> struct wide_w {
    static constexpr int32_t bytes = F == fmt::f32 ? 4 : 2;        // a weight's
    static constexpr int32_t sub = F == fmt::f32 ? 2 : 1;          // sub-steps a step
    static constexpr int32_t sub_k = step_k / sub;                 // weights a sub-step
    static constexpr int32_t lane_w = sub_k / 32;                  // weights a lane takes a sub-step
    static_assert(lane_w * bytes == 16, "one 16-byte load a row per lane per sub-step");
};
template <fmt F, int B>
__device__ __forceinline__ void run_wide(const launch_desc & L, const mat_desc & md, int32_t tile, int32_t kp) {
    static_assert(F == fmt::bf16 || F == fmt::f32 || F == fmt_f16, "a wide format");
    constexpr int32_t WB = wide_w<F>::bytes, SK = wide_w<F>::sub_k, LW = wide_w<F>::lane_w;
    const int32_t lane = lane_id();
    const int32_t k = L.k;
    const uint8_t * base = md.w + int64_t(tile_bf) * tile * k * WB + 16 * lane;
    const int32_t s0 = kp * md.sp * wide_w<F>::sub, s1 = s0 + md.sp * wide_w<F>::sub; // sub-steps
    const int32_t n_rows = min(tile_bf, md.m - tile_bf * tile);
    // two load slots used in turn (no register copies): a step's loads are issued one step ahead
    uint4 ra[tile_bf], rb[tile_bf];
    const auto ld = [&](uint4(&v)[tile_bf], int32_t s) {
#pragma unroll
        for (int32_t r = 0; r < tile_bf; ++r) {
            v[r] = r < n_rows ? ldw4(base + (int64_t(r) * k + int64_t(s) * SK) * WB) : make_uint4(0, 0, 0, 0);
        }
    };
    float acc[tile_bf][B];
#pragma unroll
    for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            acc[r][b] = 0.0f;
        }
    }
    const auto fma_step = [&](const uint4(&v)[tile_bf], int32_t s) {
#pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            const float4 * xp = reinterpret_cast<const float4 *>(L.xf + b * k + SK * s + LW * lane);
            if constexpr (F == fmt::bf16 || F == fmt_f16) {
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        const uint32_t wd = word(v[r], i);
                        if constexpr (F == fmt::bf16) {
                            acc[r][b] = fmaf(__uint_as_float(wd << 16), xv[2 * i], acc[r][b]);
                            acc[r][b] = fmaf(__uint_as_float(wd & 0xffff0000u), xv[2 * i + 1], acc[r][b]);
                        } else {
                            const float2 hf = __half22float2(*reinterpret_cast<const half2 *>(&wd));
                            acc[r][b] = fmaf(hf.x, xv[2 * i], acc[r][b]);
                            acc[r][b] = fmaf(hf.y, xv[2 * i + 1], acc[r][b]);
                        }
                    }
                }
            } else {
                const float4 x0 = __ldg(xp);
                const float xv[4] = {x0.x, x0.y, x0.z, x0.w};
#pragma unroll
                for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        acc[r][b] = fmaf(__uint_as_float(word(v[r], i)), xv[i], acc[r][b]);
                    }
                }
            }
        }
    };
    // (unconditional refills inside the loop, the last steps peeled, as in run_q)
    ld(ra, s0);
    int32_t s = s0;
#pragma unroll 1
    for (; s + 3 <= s1; s += 2) {
        ld(rb, s + 1);
        fma_step(ra, s);
        ld(ra, s + 2);
        fma_step(rb, s + 1);
    }
    if (s + 2 == s1) {
        ld(rb, s + 1);
        fma_step(ra, s);
        fma_step(rb, s + 1);
    } else {
        fma_step(ra, s);
    }
    const int32_t rl = lane >> 2, ql = lane & 3;
    float v = 0.0f, v4 = 0.0f; // SP2: v4, row rl's sum for activation row 4
#pragma unroll
    for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            float a = acc[r][b];
#pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) {
                a += __shfl_xor_sync(0xffffffffu, a, off);
            }
            v = (rl == r && ql == b) ? a : v;
            if (B == 5 && b == 4) {
                v4 = rl == r ? a : v4;
            }
        }
    }
    finish<B>(L, md, tile, kp, tile_bf, rl, ql, v, v4, lane);
}

// ---- TTTS3: Q8_0 rows as the file stores them (dense.h fmt_q8_0f) ---------------------------------------------------
// GGUF blocks of 34 bytes (the F16 d, then 32 int8 codes; pack copies them) against F32 activations: PLE's key and
// value (UD-Q4_K_XL). A launch holding a Q8_0F matrix holds only Q8_0F matrices with the F32 epilogue: no router, no
// X-HMIX, no glu or conv_silu (describe), in its own kernels, so the other formats' kernels are unchanged;
// product_joint takes them too. fmt_q8_0f is a value of fmt outside its enumerator list, declared on one line of
// dense.h: an enumerator, or a comment block there, moved an IQ3_S expert kernel's SASS (the experts include dense.h;
// the item 2 gate).
// The F32 path's lane slices (wide_w<f32>): sub-step s holds weights 128 s .. 128 s + 127 of a row, its blocks 4 s ..
// 4 s + 3; lane l takes weights 4 l .. 4 l + 3, block 4 s + l / 8's codes 4 (l % 8) .. 4 (l % 8) + 3, and that block's
// d. A slot holds a row's d bits and its four codes (16-bit loads: a block is 34 bytes, so a code run is 2-byte
// aligned). Weight i is d x q, exact in F32 (an int8 times an 11-bit significand): TTTS2's widened F32 value.
constexpr int32_t q8f_block = 34;

struct q8f_slot {
    uint32_t d, c;
};

__device__ __forceinline__ q8f_slot ld_q8f(const uint8_t * row, int32_t s, int32_t lane) {
    const uint8_t *        b = row + (4 * s + (lane >> 3)) * q8f_block;
    const unsigned short * c = reinterpret_cast<const unsigned short *>(b + 2 + 4 * (lane & 7));
    return { __ldg(reinterpret_cast<const unsigned short *>(b)), uint32_t(__ldg(c)) | (uint32_t(__ldg(c + 1)) << 16) };
}

__device__ __forceinline__ float q8f_w(const q8f_slot & v, int32_t i) {
    return static_cast<float>(static_cast<int8_t>(v.c >> (8 * i))) *
           __half2float(__ushort_as_half(static_cast<unsigned short>(v.d)));
}

// WR weight rows from row0 (rb bytes apart, the first n_rows real) against NB activation rows over sub-steps [s0, s1):
// acc[r][b] is run_wide<f32>'s chain of (r, b), the same lane slice, sub-steps and FMA order; x(b, s) is row b's
// 16-byte aligned lane slice of sub-step s. The loads are issued one sub-step ahead, as run_wide's.
template <int WR, int NB, class X>
__device__ __forceinline__ void q8f_dots(const uint8_t * row0,
                                         int64_t         rb,
                                         int32_t         n_rows,
                                         int32_t         s0,
                                         int32_t         s1,
                                         int32_t         lane,
                                         const X &       x,
                                         float (&acc)[WR][NB]) {
    q8f_slot   ra[WR], rv[WR];
    const auto ld = [&](q8f_slot(&v)[WR], int32_t s) {
#pragma unroll
        for (int32_t r = 0; r < WR; ++r) {
            v[r] = r < n_rows ? ld_q8f(row0 + r * rb, s, lane) : q8f_slot{ 0u, 0u };
        }
    };
#pragma unroll
    for (int32_t r = 0; r < WR; ++r) {
#pragma unroll
        for (int32_t b = 0; b < NB; ++b) {
            acc[r][b] = 0.0f;
        }
    }
    const auto fma_step = [&](const q8f_slot(&v)[WR], int32_t s) {
#pragma unroll
        for (int32_t b = 0; b < NB; ++b) {
            const float4 x0    = __ldg(reinterpret_cast<const float4 *>(x(b, s)));
            const float  xv[4] = { x0.x, x0.y, x0.z, x0.w };
#pragma unroll
            for (int32_t r = 0; r < WR; ++r) {
#pragma unroll
                for (int32_t i = 0; i < 4; ++i) {
                    acc[r][b] = fmaf(q8f_w(v[r], i), xv[i], acc[r][b]);
                }
            }
        }
    };
    ld(ra, s0);
    int32_t s = s0;
#pragma unroll 1
    for (; s + 3 <= s1; s += 2) {
        ld(rv, s + 1);
        fma_step(ra, s);
        ld(ra, s + 2);
        fma_step(rv, s + 1);
    }
    if (s + 2 == s1) {
        ld(rv, s + 1);
        fma_step(ra, s);
        fma_step(rv, s + 1);
    } else {
        fma_step(ra, s);
    }
}

// the lone product's unit: run_wide<f32>'s tile of 4 rows, its sub-steps, tree and finish
template <int B>
__device__ __forceinline__ void run_q8f(const launch_desc & L, const mat_desc & md, int32_t tile, int32_t kp) {
    const int32_t lane = lane_id();
    const int32_t k    = L.k;
    const int64_t rb   = int64_t(k / 32) * q8f_block;
    const int32_t s0 = kp * md.sp * 2, s1 = s0 + md.sp * 2;  // sub-steps of 128
    const int32_t n_rows = min(tile_bf, md.m - tile_bf * tile);
    float         acc[tile_bf][B];
    q8f_dots<tile_bf, B>(
        md.w + int64_t(tile_bf) * tile * rb, rb, n_rows, s0, s1, lane,
        [&](int32_t b, int32_t s) { return L.xf + b * k + 128 * s + 4 * lane; }, acc);
    const int32_t rl = lane >> 2, ql = lane & 3;
    float         v = 0.0f, v4 = 0.0f;
#pragma unroll
    for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            float a = acc[r][b];
#pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) {
                a += __shfl_xor_sync(0xffffffffu, a, off);
            }
            v = (rl == r && ql == b) ? a : v;
            if (B == 5 && b == 4) {
                v4 = rl == r ? a : v4;
            }
        }
    }
    finish<B>(L, md, tile, kp, tile_bf, rl, ql, v, v4, lane);
}

// this warp's units of matrix mi: u = gw + 1,152 j in [unit_base, the next matrix's), gw = warp * 72 + block (so
// consecutive units go to different SMs). gw is read afresh here, not held across the format switch.
template <fmt F, int B>
__device__ __forceinline__ void run_units(const launch_desc & L, int32_t mi, const act & x, const uint32_t * grid) {
    const mat_desc & md = L.mats[mi];
    const int32_t gw = static_cast<int32_t>(threadIdx.x >> 5) * n_sm + static_cast<int32_t>(blockIdx.x);
    const int32_t u0 = md.unit_base, first = u0 + (gw - u0 % n_grid_warps + n_grid_warps) % n_grid_warps;
    // the end, read from the parameter bank each unit in the BF16 path (held across it, B = 4 spilled it)
    const auto end = [&](int32_t m) { return m + 1 < L.n_mats ? L.mats[m + 1].unit_base : L.n_units; };
    const int32_t u1 = end(mi);
    constexpr bool wide = F == fmt::bf16 || F == fmt::f32 || F == fmt_f16;
#pragma unroll 1
    for (int32_t u = first; u < (wide ? end(opaque(mi)) : u1); u += n_grid_warps) {
        const int32_t rel = u - md.unit_base;
        const int32_t tile = rel / md.split, kp = rel - tile * md.split;
        if constexpr (!wide) {
            if (md.e == static_cast<int32_t>(epi::conv_silu) && (threadIdx.x & 3) == 0) {
                // the epilogue's history and taps do not depend on the product: into L2 at the unit's start (GD1 2b)
                const int32_t c = tile_q * tile + static_cast<int32_t>((threadIdx.x & 31) >> 2);
                prefetch_l2(L.conv_hist + fn::round::version_slot(*L.conv_cur, 0) * fn::gdn::hist_version_floats +
                            c * fn::gdn::n_hist);
                prefetch_l2(L.conv_w + c * fn::gdn::n_tap);
            }
        }
        if constexpr (wide) {
            run_wide<F, B>(L, md, tile, kp);
        } else {
            run_q<F, B>(L, md, tile, kp, x, grid);
        }
    }
}

// HC3: the warp's first unit of matrix 0 (its first unit of the launch), up to 2 KB of it into L2 before X-HMIX's
// acquire, so the weight stream starts while the peer's half lands (HC-9). Lane l < 16 prefetches line l: a quantized
// unit's steps are contiguous bytes; a BF16 unit's four rows each get four lines (one step; F32: half a step).
template <bool W32> __device__ __forceinline__ void prefetch_first_unit(const launch_desc & L) {
    const mat_desc & md = L.mats[0];
    const int32_t gw = static_cast<int32_t>(threadIdx.x >> 5) * n_sm + static_cast<int32_t>(blockIdx.x);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    if (gw >= md.tiles * md.split || lane >= 16) {
        return;
    }
    const int32_t tile = gw / md.split, s0 = (gw - tile * md.split) * md.sp;
    const fmt f = static_cast<fmt>(md.f);
    const bool f32 = W32 && f == fmt::f32;
    if (f == fmt::bf16 || f == fmt_f16 || f32) {
        const int32_t row = tile_bf * tile + (lane >> 2);
        if (row < md.m) {
            prefetch_l2(md.w + (int64_t(row) * L.k + int64_t(s0) * step_k) * (f32 ? 4 : 2) + 128 * (lane & 3));
        }
    } else {
        const int64_t tile_bytes = int64_t(tile_q) * sb_bytes(f) * L.k / step_k;
        const int64_t unit_bytes = int64_t(md.sp) * step_bytes(f, 4);
        if (128 * lane < unit_bytes) {
            prefetch_l2(md.w + tile * tile_bytes + int64_t(s0) * step_bytes(f, 4) + 128 * lane);
        }
    }
}

// W32 (DR1): the instantiation with the F32 path, launched only when a matrix is F32 (the draft's router), so the
// target's launches keep the kernels without it (their code and registers as before DR1)
// FMS2 (build item 2): product_kernel's body, shared with the gated launch (product_gated_kernel)
template <int B, bool W32, fset S = fset::all>
__device__ __forceinline__ void product_body(const launch_desc & L, const stage_steps * M = nullptr) {
    extern __shared__ uint4 smem4[];
    uint8_t * sm = reinterpret_cast<uint8_t *>(smem4);
    const int32_t nblk = L.k / 32;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float4 * meta = reinterpret_cast<float4 *>(sm + B * L.k);
    uint32_t * grid = reinterpret_cast<uint32_t *>(sm + (L.need_xq ? B * L.k + B * nblk * 16 : 0));
    if (L.hmix != nullptr) {
        prefetch_first_unit<W32>(L);
    }
    // stage: row b's codes into the swizzled chunks, and per run {d, s} with the exact code sums of its halves; with
    // X-HMIX, the peer half's runs are polled (xchg.cuh hmix_run)
    if (L.need_xq) {
        // run j of row b, i = b nblk + j
        const auto stage = [&](int32_t b, int32_t j, int32_t i) {
            uint4 c0, c1;
            float2 sc;
            if (L.hmix != nullptr) {
                fn::xchg::hmix_run(L.hmix, L.hmix_peer, b, j, c0, c1, sc, L.err);
            } else {
                const uint4 * src = reinterpret_cast<const uint4 *>(L.xc + b * L.k + 32 * j);
                c0 = __ldg(src);
                c1 = __ldg(src + 1);
                sc = __ldg(L.xs + i);
            }
            int32_t slo = 0, shi = 0;
#pragma unroll
            for (int32_t t = 0; t < 4; ++t) {
                slo = dp4a(word(c0, t), 0x01010101u, slo);
                shi = dp4a(word(c1, t), 0x01010101u, shi);
            }
            uint4 * xs = reinterpret_cast<uint4 *>(sm + b * L.k);
            xs[swz(2 * j)] = c0;
            xs[swz(2 * j + 1)] = c1;
            meta[i] =
                make_float4(sc.x, sc.y, __int_as_float(slo), __int_as_float(shi)); // the sums' bits in float slots
        };
        if constexpr (S == fset::all) {
            for (int32_t i = tid; i < B * nblk; i += n_threads) {
                const int32_t b = i / nblk, j = i - b * nblk;
                stage(b, j, i);
            }
        } else {  // TTTS6 item 2: the block's steps only
            const int32_t j0 = runs_step * M->lo[blockIdx.x], nj = min(nblk, runs_step * M->hi[blockIdx.x]) - j0;
            for (int32_t i = tid; i < B * nj; i += n_threads) {
                const int32_t b = i / nj, j = j0 + i - b * nj;
                stage(b, j, b * nblk + j);
            }
        }
    }
    if (L.hmix != nullptr && L.need_xf) { // the F32 row's peer half, read after the barrier through L1 (xchg.h)
        fn::xchg::hmix_acquire_f32(L.hmix, L.hmix_peer, B, tid, n_threads, L.err);
    }
    if (has_fmt<S>(fmt::iq3_s) && L.need_grid) {
        for (int32_t i = tid; i < iq3s_grid_bytes / 16; i += n_threads) {
            reinterpret_cast<uint4 *>(grid)[i] = __ldg(reinterpret_cast<const uint4 *>(L.grids) + i);
        }
    }
    __syncthreads();
    const act x = {sm, meta, L.k};
    // matrix by matrix: the format switch is taken once per matrix; each format's path loops over its own units
    for (int32_t mi = 0; mi < L.n_mats; ++mi) {
        if constexpr (S != fset::all) {  // TTTS6: no format switch; BF16 by test only in the Q8_0 and BF16 set
            if (S == fset::q8_bf16 && static_cast<fmt>(L.mats[mi].f) == fmt::bf16) {
                run_units<fmt::bf16, B>(L, mi, x, grid);
            } else {
                run_units<fmt::q8_0, B>(L, mi, x, grid);
            }
        } else {
            switch (static_cast<fmt>(L.mats[mi].f)) {
                case fmt::q4_k:
                    run_units<fmt::q4_k, B>(L, mi, x, grid);
                    break;
                case fmt::q5_k:
                    run_units<fmt::q5_k, B>(L, mi, x, grid);
                    break;
                case fmt::q6_k:
                    run_units<fmt::q6_k, B>(L, mi, x, grid);
                    break;
                case fmt::iq4_xs:
                    run_units<fmt::iq4_xs, B>(L, mi, x, grid);
                    break;
                case fmt::iq3_s:
                    run_units<fmt::iq3_s, B>(L, mi, x, grid);
                    break;
                case fmt::q8_0:
                    run_units<fmt::q8_0, B>(L, mi, x, grid);
                    break;
                case fmt::iq4_nl:
                    run_units<fmt::iq4_nl, B>(L, mi, x, grid);
                    break;
                case fmt::q2_0:
                    run_units<fmt::q2_0, B>(L, mi, x, grid);
                    break;
                case fmt::bf16:
                    run_units<fmt::bf16, B>(L, mi, x, grid);
                    break;
                case fmt::f32:
                    if constexpr (W32) {
                        run_units<fmt::f32, B>(L, mi, x, grid);
                    }
                    break;
                case fmt_f16:
                    run_units<fmt_f16, B>(L, mi, x, grid);
                    break;
                default:
                    break;
            }
        }
    }
    // The router (DP2 Amendment 3): the launch's last block to finish runs the epilogue. Hand-off: every thread's
    // output stores, its __threadfence (publication), the block barrier, then thread 0's atomicAdd on the counter; in
    // the block that arrives last, thread 0's __threadfence (acquire) before the barrier that releases its warps to
    // read the logits through L2 (ld.cg); thread 0 resets the counter there (no other block touches it again in this
    // launch; the next launch's increments are ordered by the kernel boundary).
    if (L.route_cnt != nullptr) {
        __threadfence();
        __syncthreads();
        int32_t last = 0;
        if (threadIdx.x == 0) { // read afresh: tid held across the matrix loop spilled at B = 4
            last = atomicAdd(L.route_cnt, 1u) == static_cast<uint32_t>(n_sm) - 1 ? 1 : 0;
            if (last != 0) {
                __threadfence();
                *L.route_cnt = 0u;
            }
        }
        if (__syncthreads_or(last) != 0) {
            route_epilogue(L.mats[L.route_logits].out, L.mats[L.route_gate].out, L.ids, L.wts, L.sg, sm + L.smem_route,
                           B);
        }
    }
}

template <int B, bool W32>
__global__ void __launch_bounds__(n_threads, 1) product_kernel(const __grid_constant__ launch_desc L) {
    product_body<B, W32>(L);
}

// TTTS6: the lone launch of UD-Q4_K_XL's joint draft step (product_args::q8): Q8_0 only, or Q8_0 and BF16
template <int B, fset S>
__global__ void __launch_bounds__(n_threads, 1) product_fs_kernel(const __grid_constant__ launch_desc L,
                                                                  const __grid_constant__ stage_steps M) {
    product_body<B, false, S>(L, &M);
}

// TTTS3: the lone launch of Q8_0F matrices (describe: those only, F32 epilogues), run_units' unit walk
template <int B>
__global__ void __launch_bounds__(n_threads, 1) product_q8f_kernel(const __grid_constant__ launch_desc L) {
    const int32_t gw = static_cast<int32_t>(threadIdx.x >> 5) * n_sm + static_cast<int32_t>(blockIdx.x);
    for (int32_t mi = 0; mi < L.n_mats; ++mi) {
        const mat_desc & md = L.mats[mi];
        const int32_t    u0 = md.unit_base, u1 = mi + 1 < L.n_mats ? L.mats[mi + 1].unit_base : L.n_units;
#pragma unroll 1
        for (int32_t u = u0 + (gw - u0 % n_grid_warps + n_grid_warps) % n_grid_warps; u < u1; u += n_grid_warps) {
            const int32_t rel  = u - u0;
            const int32_t tile = rel / md.split, kp = rel - tile * md.split;
            run_q8f<B>(L, md, tile, kp);
        }
    }
}

// FMS2 (build item 2, the joint catch-up's eh_proj): the lone launch, whose blocks all return at once when
// *gate <= at (a device word, read once a block, so every block takes the same branch)
template <int B>
__global__ void __launch_bounds__(n_threads, 1) product_gated_kernel(const __grid_constant__ launch_desc L,
                                                                     const int32_t * gate, int32_t at) {
    if (*gate <= at) {
        return;
    }
    product_body<B, false>(L);
}

// TTTS6: the gated launch's Q8_0 instance (product_args::q8)
template <int B, fset S>
__global__ void __launch_bounds__(n_threads, 1) product_gated_fs_kernel(const __grid_constant__ launch_desc L,
                                                                        const int32_t *                     gate,
                                                                        int32_t                             at,
                                                                        const __grid_constant__ stage_steps M) {
    if (*gate <= at) {
        return;
    }
    product_body<B, false, S>(L, &M);
}

// ---- FMU2: the joint product (dense.h) ------------------------------------------------------------------------------
// U lanes of LR rows (FMS13: the round's R = d + 1, 2 .. 5; lane_rows before). Inside the kernel's tiles row b = LR u +
// i is lane u's row i; in memory (activations, outputs, per-row buffers, X-HMIX slots, the peer's slot) it is row 5 u +
// i (mrow), so rows LR .. 4 of every lane are neither read nor written. A unit decodes each weight once and dots it
// with every row (dots at U x LR rows: each row's chain is the B = LR chain). Partial sums [tile][part][8 rows][20]
// (every U alike, so one region serves a site at every U), summed in part order as the lone launch sums its parts; the
// counters are the lone launch's.
struct joint_desc {
    launch_desc L; // the matrices; activations, outputs and per-row buffers of row 0, rows contiguous; lane 0's X-HMIX
    int32_t lanes;
    int32_t hmix_lane;               // floats from lane u's X-HMIX slot to lane u + 1's
    float * hist[max_lanes];         // conv_silu: lane u's history
    const uint32_t * cur[max_lanes]; // and its committed slot's word
    float * out[max_lane_mats][max_lanes]; // joint_args::out: lane u's rows of matrix i (null: md.out's rows)
    const float * xf[max_lanes];           // joint_args::x_f32: lane u's F32 activation rows (null: L.xf's rows)
    uint32_t * peer;                       // joint_args::peer (FMS2 item 6): matrix 0's peer half, or null
    int32_t peer_half;
    uint32_t * x16_err; // joint_args::x16_err (FMS2 item 7): non-null, the send is 16-bit
    uint32_t * rtc_cnt; // FMS5 (joint_args::router_tc): the row groups' arrival counters, or null
    float * rtc_part;   // and the slices' partial sums [slice][rtc_cols][rtc_row_slots]
    int32_t f16_kc;     // F16P2 (joint_f16_kernel): K steps a staging pass
    int32_t f16_once;   // and nonzero: the whole K staged once before the first round
};
static_assert(fn::xchg::words_half % tile_q == 0 && fn::xchg::words_half % tile_bf == 0,
              "a tile's rows lie in one half");

constexpr int32_t joint_slot = tile_q * max_joint_rows; // floats a unit's partial sums take

// FMS13: packed row b's memory row (b itself at LR = lane_rows, so that code is unchanged)
template <int LR> __device__ __forceinline__ int32_t mrow(int32_t b) {
    if constexpr (LR == lane_rows) {
        return b;
    } else {
        return lane_rows * (b / LR) + b % LR;
    }
}

// row b's output row of an F32 matrix: lane b / LR's own buffer in a launch with lane outputs, else its memory row of
// md.out
template <int LR> __device__ __forceinline__ float * joint_out(const joint_desc & J, const mat_desc & md, int32_t b) {
    const int32_t i = static_cast<int32_t>(&md - J.L.mats);
    return J.out[0][0] != nullptr ? J.out[i][b / LR] + (b % LR) * md.m : md.out + mrow<LR>(b) * md.m;
}

// row b's finished value v for matrix row `row` (row r of its tile): written (an unsplit plain product) or put in the
// unit's partial slot
template <int U, int LR>
__device__ __forceinline__ void joint_put(const joint_desc & J,
                                          const mat_desc &   md,
                                          int32_t            tile,
                                          int32_t            kp,
                                          int32_t            r,
                                          int32_t            row,
                                          int32_t            b,
                                          float              v) {
    const launch_desc & L = J.L;
    if (md.split == 1 && md.e == static_cast<int32_t>(epi::f32)) {
        joint_out<LR>(J, md, b)[row] = scaled(md, mrow<LR>(b), v);
    } else {
        L.part[md.part_off + (tile * md.split + kp) * joint_slot + r * max_joint_rows + b] = v;
    }
}

// The joint GLU's last arriver: glu_finish's rows over the U x LR rows of the joint slot, each to its memory row
template <int LR>
__device__ __noinline__ void glu_finish_joint(const float * gp,
                                              const float * up,
                                              int32_t       split,
                                              int32_t       m,
                                              int32_t       group,
                                              int32_t       lane,
                                              int8_t *      codes,
                                              float *       scales,
                                              float *       f32,
                                              int32_t       rows) {
    const int32_t t = 4 * group + (lane >> 3), slot = joint_slot, at = (lane & 7) * max_joint_rows;
#pragma unroll 1
    for (int32_t b = 0; b < rows; ++b) {
        const float g = sum_parts(gp + t * split * slot + at + b, split, slot);
        const float u = sum_parts(up + t * split * slot + at + b, split, slot);
        const float y = g / (1.0f + expf(-g)) * u;
        const int32_t mb = mrow<LR>(b);
        fn::act::put_run_warp(y, lane, codes + mb * m + 32 * group, scales + 2 * (mb * (m / 32) + group));
        if (f32 != nullptr) {
            f32[mb * m + 32 * group + lane] = y;
        }
    }
}

// A unit's end after its joint_put calls: finish's hand-off (fence, count, the last arriver sums in part order)
template <int U, int LR>
__device__ __forceinline__ void joint_arrive(const joint_desc & J,
                                             const mat_desc &   md,
                                             int32_t            tile,
                                             int32_t            rows_tile,
                                             int32_t            lane) {
    constexpr int32_t   R = LR * U;
    const launch_desc & L = J.L;
    if (md.split == 1 && md.e == static_cast<int32_t>(epi::f32)) {
        return;
    }
    __threadfence();
    __syncwarp();
    const bool glu = md.e != static_cast<int32_t>(epi::f32);
    const int32_t group = glu ? tile / 4 : tile;
    const uint32_t need = static_cast<uint32_t>(glu ? 8 * md.split : md.split);
    uint32_t * cnt = L.cnt + md.cnt_off + group;
    uint32_t old = 0;
    if (lane == 0) {
        old = atomicAdd(cnt, 1u);
    }
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old != need - 1) {
        return;
    }
    __threadfence();
    constexpr int32_t hw = fn::xchg::words_half;
    if (!glu && J.peer != nullptr && &md == L.mats && rows_tile * tile / hw == J.peer_half) {
        // FMS2 item 6: a tile of the peer's half, lanes along its rows (coalesced peer stores), each value also to the
        // peer
        const float * part = L.part + md.part_off + tile * md.split * joint_slot;
        const int32_t col = rows_tile * tile - J.peer_half * hw; // the tile's first column in the half
        if (J.x16_err != nullptr) {                              // FMS2 item 7: FP16 halves, each its own flag (xchg.h)
            uint16_t * peer = reinterpret_cast<uint16_t *>(J.peer) + col;
            bool over = false;
#pragma unroll 1
            for (int32_t i = lane; i < rows_tile * R; i += 32) {
                const int32_t bb = i / rows_tile, rr = i - bb * rows_tile, row2 = rows_tile * tile + rr;
                const int32_t mb = mrow<LR>(bb);
                const float   v  = scaled(md, mb, sum_parts(part + rr * max_joint_rows + bb, md.split, joint_slot));
                joint_out<LR>(J, md, bb)[row2]           = v;
                peer[mb * fn::xchg::x16_row_halves + rr] = fn::xchg::x16_bits(v, over);
            }
            if (over) {
                atomicOr(J.x16_err, fn::xchg::err_x16_range);
            }
        } else {
            uint32_t * peer = J.peer + col;
#pragma unroll 1
            for (int32_t i = lane; i < rows_tile * R; i += 32) {
                const int32_t bb = i / rows_tile, rr = i - bb * rows_tile, row2 = rows_tile * tile + rr;
                const int32_t mb = mrow<LR>(bb);
                const float   v  = scaled(md, mb, sum_parts(part + rr * max_joint_rows + bb, md.split, joint_slot));
                joint_out<LR>(J, md, bb)[row2] = v;
                peer[mb * hw + rr]             = fn::xchg::canonical(v);
            }
        }
    } else if (!glu) {
        const float * part = L.part + md.part_off + tile * md.split * joint_slot;
#pragma unroll 1
        for (int32_t i = lane; i < rows_tile * R; i += 32) {
            const int32_t rr = i / R, bb = i - rr * R, row2 = rows_tile * tile + rr;
            if (row2 < md.m) {
                // FMS13: bb itself at five rows, as before: passing mrow<5>(bb), the same value, let the compiler
                // sink rr * 20 into this branch and changed U = 4's SASS (the R = 5 identity check)
                joint_out<LR>(J, md, bb)[row2] =
                    scaled(md, LR == lane_rows ? bb : mrow<LR>(bb),
                           sum_parts(part + rr * max_joint_rows + bb, md.split, joint_slot));
            }
        }
    } else {
        const mat_desc & gm = md.e == static_cast<int32_t>(epi::glu_gate) ? md : L.mats[md.pair];
        const mat_desc & um = md.e == static_cast<int32_t>(epi::glu_up) ? md : L.mats[md.pair];
        glu_finish_joint<LR>(L.part + gm.part_off, L.part + um.part_off, md.split, md.m, group, lane, L.glu_codes,
                             L.glu_scales, L.glu_f32, R);
    }
    if (lane == 0) {
        *cnt = 0u;
    }
}

// ---- FMS2 build item 4 (W2): the joint quantized product on the tensor cores ----------------------------------------
// run_q's integer dots as m8n8k4 products of exact FP16 integers. Lane L of quadpair p = (L >> 2) & 3 is run_q's decode
// lane (r, q) = (frag_row(L), p): it decodes weight row frag_row(L) at quarter p and holds that row's codes as its A
// row. Its B column n of n-tile t is activation row 8 t + n (rows past R repeat row R - 1, unused). Each part of a step
// (a 32-weight sub-block; Q6_K a 16-weight group) is a fresh accumulator set D, seeded with the bias terms, so D's
// element (r, b) ends as run_q's integer sum `is` (Q6_K: is - 32 sum16) of row r, quarter p, activation row b,
// exactly: the activations are staged as unsigned codes s + 128 and enter as 1,152 + s, the weights as their values,
// and D starts at -1,152 times the part's code sum (every partial sum stays below 2^24). Then each element takes
// run_q's F32 steps in run_q's order, with its row's scales from the row's decode lane, and the quarters are summed
// over the quadpairs (lanes xor 4, then xor 8: run_q's (a0 + a1) + (a2 + a3)).

template <int R> constexpr int32_t joint_tiles = (R + 7) / 8; // n-tiles of 8 activation rows

// the weight codes' bias (A): signed codes are flipped to unsigned and less 1,152; Q2_0's codes are q + 1 (less 1,025)
template <fmt F> __device__ __forceinline__ constexpr bool signed_codes() {
    return F == fmt::q8_0 || F == fmt::iq4_xs || F == fmt::iq4_nl || F == fmt::iq3_s;
}
template <fmt F> __device__ __forceinline__ void weight16(uint32_t w, uint32_t & lo, uint32_t & hi) {
    if constexpr (signed_codes<F>()) {
        mma::codes16(w ^ 0x80808080u, 0x64806480u, lo, hi);
    } else if constexpr (F == fmt::q2_0) {
        mma::codes16(w, 0x64016401u, lo, hi);
    } else {
        mma::codes16(w, 0x64006400u, lo, hi);
    }
}

// one step s of the lane's decoded unit o. live: the quadpair's quarter is in the matrix (a tail step's quarters past
// nq are not: their products run, as mma.sync is warp-wide, but load nothing and add nothing).
template <fmt F, int R>
__device__ __forceinline__ void mma_step(const dec64 & o, int32_t s, bool live, const act & x,
                                         float (&acc)[joint_tiles<R>][8]) {
    constexpr int32_t NT = joint_tiles<R>;
    constexpr bool q6 = F == fmt::q6_k;
    constexpr bool kq = F == fmt::q4_k || F == fmt::q5_k;
    constexpr int32_t NP = q6 ? 4 : 2, WP = 16 / NP; // parts a step, code words a part
    const int32_t lane = lane_id(); // read each step, so the lane's terms are recomputed, not held across the loop
    const int32_t p = (lane >> 2) & 3, n = mma::frag_row(lane);
    const int32_t row0 = mma::c_row(lane, 0); // the lane's accumulator rows row0 (i & 2 = 0) and row0 | 2
    const int32_t src0 = mma::frag_lane(lane, row0), src1 = mma::frag_lane(lane, row0 | 2);
    const float dd0 = q6 ? __shfl_sync(0xffffffffu, o.d, src0) : 0.0f;
    const float dd1 = q6 ? __shfl_sync(0xffffffffu, o.d, src1) : 0.0f;
#pragma unroll
    for (int32_t g = 0; g < NP; ++g) {
        int32_t sw = 0;
#pragma unroll
        for (int32_t t = 0; t < WP; ++t) {
            sw = dp4a(o.w[WP * g + t], 0x01010101u, sw);
        }
        sw -= F == fmt::q2_0 ? 4 * WP : 0;
        const float fs = q6 ? static_cast<float>(o.sc[g]) : (g ? o.f1 : o.f0);
        const float f0 = __shfl_sync(0xffffffffu, fs, src0), f1 = __shfl_sync(0xffffffffu, fs, src1);
        float m0 = 0.0f, m1 = 0.0f;
        if constexpr (kq) {
            const float ms = g ? o.m1 : o.m0;
            m0 = __shfl_sync(0xffffffffu, ms, src0);
            m1 = __shfl_sync(0xffffffffu, ms, src1);
        }
        const float c0 = static_cast<float>(-1152 * __shfl_sync(0xffffffffu, sw, src0));
        const float c1 = static_cast<float>(-1152 * __shfl_sync(0xffffffffu, sw, src1));
        // the part's chunks and activation run (run_q's dots)
        const int32_t ch = q6 ? 16 * s + 8 * (p >> 1) + (p & 1) + 2 * g : 16 * s + 4 * p + 2 * g;
        const int32_t run = q6 ? 8 * s + 4 * (p >> 1) + g : 8 * s + 2 * p + g;
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
            const int32_t bn = min(8 * nt + n, R - 1);
            float d[8] = {c0, c0, c1, c1, c0, c0, c1, c1};
#pragma unroll
            for (int32_t c = 0; c < WP / 4; ++c) {
                const uint4 v = live ? mma::lds128(x.xs + bn * x.k + 16 * swz(ch + c)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int32_t t = 0; t < 4; ++t) {
                    uint32_t a0, a1, b0, b1;
                    weight16<F>(o.w[WP * g + 4 * c + t], a0, a1); // per product: a part's 16 A words held spilled
                    mma::biased16(word(v, t), b0, b1);
                    mma::mma884(d, a0, a1, b0, b1);
                }
            }
            if (!live) {
                continue;
            }
            // the lane's columns j = 0, 1, 4, 5 (accumulators j and j | 2: rows row0 and row0 | 2), one meta load each
#pragma unroll
            for (int32_t j = 0; j < 8; j += (j & 1) ? 3 : 1) {
                if (8 * nt + j >= R) { // no lane's column j is a row (compile time)
                    continue;
                }
                const int32_t b = min(8 * nt + mma::c_col(lane, j), R - 1);
                const float4 * mb = x.meta + b * (x.k / 32) + run; // the activation run's {d, s, sum16 0, sum16 1}
                if constexpr (q6) {
                    const uint32_t * mw = reinterpret_cast<const uint32_t *>(mb); // d, then sum16 0 and 1 at words 2, 3
                    const float xd = __uint_as_float(mma::lds32(mw));
                    const float s16 = static_cast<float>(32 * static_cast<int32_t>(mma::lds32(mw + 2 + (p & 1))));
                    acc[nt][j] = fmaf(dd0 * xd, f0 * (d[j] - s16), acc[nt][j]);
                    acc[nt][j | 2] = fmaf(dd1 * xd, f1 * (d[j | 2] - s16), acc[nt][j | 2]);
                } else {
                    const float2 m = mma::lds64f(mb);
                    acc[nt][j] = fmaf(m.x * f0, d[j], acc[nt][j]);
                    acc[nt][j | 2] = fmaf(m.x * f1, d[j | 2], acc[nt][j | 2]);
                    if constexpr (kq) {
                        acc[nt][j] = fmaf(-m0, m.y, acc[nt][j]);
                        acc[nt][j | 2] = fmaf(-m1, m.y, acc[nt][j | 2]);
                    }
                }
            }
        }
    }
}

// QFFL7 7B.1: conflict-free swizzle for pre-scaled FP16 activations (16-byte chunks = 8 halves, 4 banks/chunk).
// For any fixed row b and K % 64 == 0, this is an invertible bijection on idx in [0, K/8) with zero bank conflicts
// across both Q8_0/Q4_K/Q5_K and Q6_K mma884 quarter-warp lds128 loads.
__device__ __forceinline__ int32_t swz_f16(int32_t b, int32_t idx) {
    return idx ^ ((b & 3) | ((((idx >> 3) ^ (idx >> 1)) & 1) << 2));
}

// QFFL7 7B.1: convert one 32-element activation run (c0, c1 signed int8 codes + scale d) to pre-scaled FP16 ONCE
// during staging, bitwise identical to mma_step_f16's per-use biased16 -> hsub2(1152) -> hmul2(f16x2(d)).
__device__ __forceinline__ void stage_f16_run(uint4 c0, uint4 c1, float scale, uint8_t * sm, int32_t b, int32_t j,
                                              int32_t k) {
    constexpr uint32_t b1152 = 0x64806480u;
    const uint32_t xd = mma::f16x2(scale);
    const auto cvt = [&](uint32_t w) -> uint2 {
        uint32_t h0, h1;
        mma::biased16(w ^ 0x80808080u, h0, h1);
        h0 = mma::hmul2(mma::hsub2(h0, b1152), xd);
        h1 = mma::hmul2(mma::hsub2(h1, b1152), xd);
        return make_uint2(h0, h1);
    };
    const uint2 p0 = cvt(c0.x), p1 = cvt(c0.y), p2 = cvt(c0.z), p3 = cvt(c0.w);
    const uint2 p4 = cvt(c1.x), p5 = cvt(c1.y), p6 = cvt(c1.z), p7 = cvt(c1.w);
    uint4 * dst = reinterpret_cast<uint4 *>(sm + b * (2 * k));
    dst[swz_f16(b, 4 * j + 0)] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    dst[swz_f16(b, 4 * j + 1)] = make_uint4(p2.x, p2.y, p3.x, p3.y);
    dst[swz_f16(b, 4 * j + 2)] = make_uint4(p4.x, p4.y, p5.x, p5.y);
    dst[swz_f16(b, 4 * j + 3)] = make_uint4(p6.x, p6.y, p7.x, p7.y);
}

// FMS6 / QFFL7 7B.1: one step s in FP16 on the tensor cores, accumulating in place. A is each weight's value in FP16,
// the part's scales folded in on the decode lane; B is read directly as pre-scaled FP16 half2 fragments staged once in
// shared memory (zero inner-loop activation unpack, zero meta loads, zero bank conflicts).
template <fmt F, int R>
__device__ __forceinline__ void mma_step_f16(const dec64 & o, int32_t s, bool live, const act & x,
                                             float (&acc)[joint_tiles<R>][8]) {
    constexpr int32_t NT = joint_tiles<R>;
    constexpr bool q6 = F == fmt::q6_k;
    constexpr bool kq = F == fmt::q4_k || F == fmt::q5_k;
    constexpr int32_t NP = q6 ? 4 : 2, WP = 16 / NP; // parts a step, code words a part
    const int32_t lane = lane_id();
    const int32_t p = (lane >> 2) & 3, n = mma::frag_row(lane);
#pragma unroll
    for (int32_t g = 0; g < NP; ++g) {
        // the part's weight scale (Q6_K: d sc) and, Q4_K and Q5_K, its min, rounded to FP16 once
        const uint32_t fw = mma::f16x2(q6 ? o.d * static_cast<float>(o.sc[g]) : (g ? o.f1 : o.f0));
        const uint32_t mw = kq ? mma::f16x2(-(g ? o.m1 : o.m0)) : 0u;
        const int32_t ch = q6 ? 16 * s + 8 * (p >> 1) + (p & 1) + 2 * g : 16 * s + 4 * p + 2 * g;
#pragma unroll
        for (int32_t c = 0; c < WP / 4; ++c) {
            uint32_t a[8];
#pragma unroll
            for (int32_t t = 0; t < 4; ++t) {
                const uint32_t w = o.w[WP * g + 4 * c + t];
                uint32_t lo, hi;
                if constexpr (q6) {
                    mma::codes16(w, 0x64206420u, lo, hi); // c - 32, exact (weight16's 0x6400 gives c)
                } else {
                    weight16<F>(w, lo, hi); // the code's integer value, exact
                }
                if constexpr (kq) {
                    a[2 * t] = mma::hfma2(lo, fw, mw); // c f - m, one rounding
                    a[2 * t + 1] = mma::hfma2(hi, fw, mw);
                } else {
                    a[2 * t] = mma::hmul2(lo, fw);
                    a[2 * t + 1] = mma::hmul2(hi, fw);
                }
            }
            const int32_t idx0 = 2 * (ch + c);
#pragma unroll
            for (int32_t nt = 0; nt < NT; ++nt) {
                const int32_t bn = min(8 * nt + n, R - 1);
                const uint8_t * row_p = x.xs + bn * (2 * x.k);
                const uint4 v0 = live ? mma::lds128(row_p + 16 * swz_f16(bn, idx0)) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 v1 = live ? mma::lds128(row_p + 16 * swz_f16(bn, idx0 + 1)) : make_uint4(0u, 0u, 0u, 0u);
                mma::mma884(acc[nt], a[0], a[1], v0.x, v0.y);
                mma::mma884(acc[nt], a[2], a[3], v0.z, v0.w);
                mma::mma884(acc[nt], a[4], a[5], v1.x, v1.y);
                mma::mma884(acc[nt], a[6], a[7], v1.z, v1.w);
            }
        }
    }
}

template <fmt F, int R, bool F16>
__device__ __forceinline__ void step_of(const dec64 & o, int32_t s, bool live, const act & x,
                                        float (&acc)[joint_tiles<R>][8]) {
    if constexpr (F16) {
        mma_step_f16<F, R>(o, s, live, x, acc);
    } else {
        mma_step<F, R>(o, s, live, x, acc);
    }
}

// the unit's tile and split part, from its index u (opaque: formed where used, so nothing of the unit but u is held
// across the step loop)
struct joint_unit {
    int32_t tile, kp;
};
__device__ __forceinline__ joint_unit unit_of(const mat_desc & md, int32_t u) {
    const int32_t rel = opaque(u) - md.unit_base, tile = rel / md.split;
    return {tile, rel - tile * md.split};
}

// the IQ3_S grid in shared memory past the staged activations and meta (joint_kernel), formed where used
template <int U, int LR, bool F16 = false>
__device__ const __forceinline__ uint32_t * joint_grid(const launch_desc & L) {
    constexpr int32_t R = LR * U;
    extern __shared__ uint4 smem4[];
    const int32_t k = opaque(L.k);
    const int32_t act_bytes = F16 ? R * (2 * k) : R * k + R * (k / 32) * 16;
    return reinterpret_cast<const uint32_t *>(reinterpret_cast<uint8_t *>(smem4) + (L.need_xq ? act_bytes : 0));
}

// the warp's conv_silu scratch: tile_q x R floats past the grid (launch_joint)
template <int U, int LR, bool F16 = false> __device__ __forceinline__ float * conv_scratch(const launch_desc & L) {
    constexpr int32_t R = LR * U;
    return reinterpret_cast<float *>(const_cast<uint32_t *>(joint_grid<U, LR, F16>(L)) +
                                     (L.need_grid ? iq3s_grid_bytes / 4 : 0)) +
           static_cast<int32_t>(threadIdx.x >> 5) * tile_q * R;
}

// a full step's loads at sp, the lane's cursor formed from the lane id here. Q6_K loads only the two scale words of
// the lane's half (decode reads no others).
template <fmt F> __device__ __forceinline__ void load_joint(raw<F> & v, const uint8_t * sp) {
    const int32_t lane = lane_id();
    const cursor c = make_cursor<F>(sp, mma::frag_row(lane), (lane >> 2) & 3);
    if constexpr (F == fmt::q6_k) {
        v.a = ldw4(c.p[0]);
        v.b = ldw4(c.p[0] + 512);
        v.c = ldw4(c.p[0] + 1024);
        const uint2 h = ldw2(c.p[1] + 8 * ((lane >> 3) & 1)); // scale words n, n + 1 of the row (n = q >> 1)
        v.sc = make_uint4(h.x, h.y, h.x, h.y);
        v.d = ldh1(c.p[2]);
    } else {
        load_full<F, 0>(v, c);
    }
}

// FMS3 item 1: U = 2's quantized step on the integer dots, main 2c288390's run_q_joint (before FMS2 item 4). At 10
// rows item 4's tensor-core step has more instructions than this loop (its activation conversions and n-tile address
// math do not shrink with the rows). The activations are staged as signed codes at U = 2 (joint_kernel). Both loops
// give run_q's exact integer sums, then the same F32 steps in the same order. FMS13: the form of every U LR <= 10.
template <fmt F, int U, int LR>
__device__ __forceinline__ void run_q_joint_int(const joint_desc & J,
                                                const mat_desc &   md,
                                                int32_t            tile,
                                                int32_t            kp,
                                                const act &        x,
                                                const uint32_t *   grid) {
    static_assert(U * LR <= 10, "the integer joint step serves up to 10 rows");
    constexpr int32_t   R    = LR * U;
    const launch_desc & L = J.L;
    const int32_t lane = lane_id();
    const int32_t r = lane >> 2, q = lane & 3;
    constexpr bool iq4 = F == fmt::iq4_xs || F == fmt::iq4_nl;
    const uint4 kv = iq4 ? __ldg(reinterpret_cast<const uint4 *>(L.grids + iq3s_grid_bytes)) : make_uint4(0, 0, 0, 0);
    constexpr int32_t full = step_bytes(F, 4);
    const int64_t tile_bytes = int64_t(tile_q) * sb_bytes(F) * L.k / step_k;
    const uint8_t * base = md.w + tile * tile_bytes;
    const int32_t s0 = kp * md.sp, s1 = s0 + md.sp;
    const int32_t n_full = min(s1, L.k / step_k) - s0;
    float acc[R];
#pragma unroll
    for (int32_t b = 0; b < R; ++b) {
        acc[b] = 0.0f;
    }
    cursor c = make_cursor<F>(base + int64_t(s0) * full, r, q);
    raw<F> v;
    dec64 o;
    if (n_full > 0) {
        load_full<F, 0>(v, c);
#pragma unroll 1
        for (int32_t i = 0; i + 1 < n_full; ++i) {
            const raw<F> cur = v;
            c.advance(full);
            load_full<F, 0>(v, c);
            decode<F>(cur, q, kv, grid, o);
            dots<F, R>(o, s0 + i, q, x, acc);
        }
        decode<F>(v, q, kv, grid, o);
        dots<F, R>(o, s0 + n_full - 1, q, x, acc);
    }
    if constexpr (has_tail(F)) {
        const int32_t nq = (L.k % step_k) / 64;
        if (nq > 0 && s1 * step_k > L.k && q < nq) {
            raw<F> rt;
            load_tail<F>(rt, base + int64_t(s0 + n_full) * full, r, q, nq);
            decode<F>(rt, q, kv, grid, o);
            dots<F, R>(o, s0 + n_full, q, x, acc);
        }
    }
    // the same two shuffles a row as run_q: every lane of the row's group holds the row's R sums
#pragma unroll
    for (int32_t b = 0; b < R; ++b) {
        acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 1);
        acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], 2);
    }
    const int32_t row = tile_q * tile + r;
    if (md.e == static_cast<int32_t>(epi::conv_silu)) {  // unsplit: lane (r, q = u) runs lane u's LR rows
        if constexpr (LR == lane_rows) {
            float xu[lane_rows];
#pragma unroll
            for (int32_t i = 0; i < lane_rows; ++i) {
                float t = acc[i];
#pragma unroll
                for (int32_t u = 1; u < U; ++u) {
                    t = q == u ? acc[lane_rows * u + i] : t;
                }
                xu[i] = t;
            }
            if (q < U && row < md.m) {
                conv_finish5(L.conv_w, J.hist[q], J.cur[q], md.out + q * lane_rows * fn::gdn::n_channel, row, xu[0],
                             xu[1], xu[2], xu[3], xu[4]);
            }
        } else {
            float xu[4] = { 0.0f, 0.0f, 0.0f, 0.0f };  // conv_finish<LR> reads rows 0 .. LR - 1 only
#pragma unroll
            for (int32_t i = 0; i < LR; ++i) {
                float t = acc[i];
#pragma unroll
                for (int32_t u = 1; u < U; ++u) {
                    t = q == u ? acc[LR * u + i] : t;
                }
                xu[i] = t;
            }
            if (q < U && row < md.m) {
                conv_finish<LR>(L.conv_w, J.hist[q], J.cur[q], md.out + q * lane_rows * fn::gdn::n_channel, row, xu[0],
                                xu[1], xu[2], xu[3]);
            }
        }
        return;
    }
    if (row < md.m) { // lane (r, q) puts rows b = q (mod 4)
#pragma unroll
        for (int32_t b = 0; b < R; ++b) {
            if ((b & 3) == q) {
                joint_put<U, LR>(J, md, tile, kp, r, row, b, acc[b]);
            }
        }
    }
    joint_arrive<U, LR>(J, md, tile, tile_q, lane);
}

// F16 (FMS6): each step on mma_step_f16, else mma_step (bitwise the lone launch)
template <fmt F, int U, int LR, bool F16>
__device__ __forceinline__ void run_q_joint(const joint_desc & J,
                                            const mat_desc &   md,
                                            int32_t            u,
                                            const act &        x,
                                            const uint32_t *   grid) {
    constexpr int32_t   R    = LR * U;
    constexpr int32_t NT = joint_tiles<R>;
    const launch_desc & L = J.L;
    const int32_t lane = lane_id();
    const int32_t r = mma::frag_row(lane), q = (lane >> 2) & 3; // the decode lane (r, q)
    constexpr bool iq4 = F == fmt::iq4_xs || F == fmt::iq4_nl;
    const uint4 kv = iq4 ? __ldg(reinterpret_cast<const uint4 *>(L.grids + iq3s_grid_bytes)) : make_uint4(0, 0, 0, 0);
    constexpr int32_t full = step_bytes(F, 4);
    const auto unit_w = [&](const joint_unit & un) { // the unit's weight tile
        return md.w + un.tile * (int64_t(tile_q) * sb_bytes(F) * L.k / step_k);
    };
    const joint_unit un0 = unit_of(md, u);
    const int32_t s0 = un0.kp * md.sp;
    const int32_t n_full = min(s0 + md.sp, L.k / step_k) - s0;
    float acc[NT][8];
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
            acc[nt][e] = 0.0f;
        }
    }
    raw<F> v;
    dec64 o;
    if (n_full > 0) {
        // the step's weights: the lane's segment pointers are formed again each step from this one pointer, not held
        const uint8_t * sp = unit_w(un0) + int64_t(s0) * full;
        load_joint<F>(v, sp);
        const int32_t s_last = s0 + n_full - 1;
        // the step index the only counter; decoded, then v takes the next step's load (no copy of v)
#pragma unroll 1
        for (int32_t s = s0; s < s_last; ++s) {
            // q and the grid formed again: not held across the step
            decode<F>(v, (lane_id() >> 2) & 3, kv, F == fmt::iq3_s ? joint_grid<U, LR, F16>(L) : grid, o);
            sp += full;
            load_joint<F>(v, sp);
            step_of<F, R, F16>(o, s, true, x, acc);
        }
        decode<F>(v, q, kv, grid, o);
        step_of<F, R, F16>(o, s_last, true, x, acc);
    }
    if constexpr (has_tail(F)) {
        const int32_t k = opaque(L.k), nq = (k % step_k) / 64;
        const joint_unit un = unit_of(md, u);
        const int32_t st = min((un.kp + 1) * md.sp, k / step_k); // the tail step, when the unit reaches it
        if (nq > 0 && (un.kp + 1) * md.sp * step_k > k) {
            raw<F> rt = {};
            if (q < nq) {
                load_tail<F>(rt, unit_w(un) + int64_t(st) * full, r, q, nq);
            }
            decode<F>(rt, q, kv, grid, o);
            step_of<F, R, F16>(o, st, q < nq, x, acc);
        }
    }
    // the quarters: every quadpair's lane ends with the element's sum
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
            acc[nt][e] += __shfl_xor_sync(0xffffffffu, acc[nt][e], 4);
            acc[nt][e] += __shfl_xor_sync(0xffffffffu, acc[nt][e], 8);
        }
    }
    const bool conv = md.e == static_cast<int32_t>(epi::conv_silu);
    const joint_unit un = unit_of(md, u);
    const int32_t tile = un.tile, kp = un.kp;
    float *          cx = conv ? conv_scratch<U, LR, F16>(L) : nullptr;
    // quadpair q writes (conv: into the scratch) or puts its elements e with e & 3 = q
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
            const int32_t er = mma::c_row(lane, e), b = 8 * nt + mma::c_col(lane, e);
            const int32_t erow = tile_q * tile + er;
            if (8 * nt + ((e & 1) | (e & 4)) >= R || (e & 3) != q || b >= R) {
                continue;
            }
            if (conv) {
                cx[er * R + b] = acc[nt][e];
            } else if (erow < md.m) {
                joint_put<U, LR>(J, md, tile, kp, er, erow, b, acc[nt][e]);
            }
        }
    }
    if (conv) {  // unsplit: lane (r, u) = (lane >> 2, lane & 3) runs lane u's LR rows of row r
        __syncwarp();
        const int32_t cr = lane >> 2, u = lane & 3, row = tile_q * tile + cr;
        if (u < U && row < md.m) {
            const float * xr = cx + cr * R + LR * u;
            if constexpr (LR == lane_rows) {
                conv_finish5(L.conv_w, J.hist[u], J.cur[u], md.out + u * lane_rows * fn::gdn::n_channel, row, xr[0],
                             xr[1], xr[2], xr[3], xr[4]);
            } else {  // rows LR .. 3 neither read (past the lane's scratch) nor used by conv_finish<LR>
                conv_finish<LR>(L.conv_w, J.hist[u], J.cur[u], md.out + u * lane_rows * fn::gdn::n_channel, row, xr[0],
                                xr[1], LR > 2 ? xr[2] : 0.0f, LR > 3 ? xr[3] : 0.0f);
            }
        }
        __syncwarp();
        return;
    }
    joint_arrive<U, LR>(J, md, tile, tile_q, lane);
}

// FMS2 build item 1: BF16 weights at U = 4, a lane at a time (the form before FMU2 build item 4): the tile's 8 weight
// rows loaded once a lane, lane u's 5 rows each run_wide<5>'s chain (the same lane slice, steps and FMA order, then the
// same xor tree), so a lane's sums are the shared form's bits. The shared form held 4 x 5 activation rows and took 13
// local accesses a step at U = 4; this form holds 5. Activation row i of lane u: its J.xf buffer, its X-HMIX slot or
// row 5u + i of L.xf. FMS13: lane u's LR rows each run_wide<LR>'s chain, the form of U LR > 15.
template <fmt F, int U, int LR>
__device__ __forceinline__ void run_wide_per_lane(const joint_desc & J, const mat_desc & md, int32_t tile, int32_t kp) {
    static_assert(F == fmt::bf16 || F == fmt_f16, "the joint launch's wide format");
    constexpr int32_t   WB = wide_w<F>::bytes, SK = wide_w<F>::sub_k, LW = wide_w<F>::lane_w, B = LR;
    const launch_desc & L = J.L;
    const int32_t lane = lane_id();
    const int32_t k = L.k;
    const uint8_t * base = md.w + int64_t(tile_bf) * tile * k * WB + 16 * lane;
    const int32_t s0 = kp * md.sp, s1 = s0 + md.sp;
    const int32_t n_rows = min(tile_bf, md.m - tile_bf * tile);
    const int32_t rl = lane >> 2, ql = lane & 3, row = tile_bf * tile + rl;
#pragma unroll 1
    for (int32_t u = 0; u < U; ++u) {
        const float * xf = J.xf[0] != nullptr  ? J.xf[u]
                           : L.hmix != nullptr ? L.hmix + u * J.hmix_lane
                                               : L.xf + u * lane_rows * k;
        uint4 ra[tile_bf], rb[tile_bf];
        const auto ld = [&](uint4(&v)[tile_bf], int32_t s) {
#pragma unroll
            for (int32_t r = 0; r < tile_bf; ++r) {
                v[r] = r < n_rows ? ldw4(base + (int64_t(r) * k + int64_t(s) * SK) * WB) : make_uint4(0, 0, 0, 0);
            }
        };
        float acc[tile_bf][B];
#pragma unroll
        for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                acc[r][b] = 0.0f;
            }
        }
        const auto fma_step = [&](const uint4(&v)[tile_bf], int32_t s) {
#pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                const float4 * xp = reinterpret_cast<const float4 *>(xf + b * k + SK * s + LW * lane);
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        const uint32_t wd = word(v[r], i);
                        if constexpr (F == fmt::bf16) {
                            acc[r][b] = fmaf(__uint_as_float(wd << 16), xv[2 * i], acc[r][b]);
                            acc[r][b] = fmaf(__uint_as_float(wd & 0xffff0000u), xv[2 * i + 1], acc[r][b]);
                        } else {
                            const float2 hf = __half22float2(*reinterpret_cast<const half2 *>(&wd));
                            acc[r][b] = fmaf(hf.x, xv[2 * i], acc[r][b]);
                            acc[r][b] = fmaf(hf.y, xv[2 * i + 1], acc[r][b]);
                        }
                    }
                }
            }
        };
        ld(ra, s0);
        int32_t s = s0;
#pragma unroll 1
        for (; s + 3 <= s1; s += 2) {
            ld(rb, s + 1);
            fma_step(ra, s);
            ld(ra, s + 2);
            fma_step(rb, s + 1);
        }
        if (s + 2 == s1) {
            ld(rb, s + 1);
            fma_step(ra, s);
            fma_step(rb, s + 1);
        } else {
            fma_step(ra, s);
        }
        // lane (rl, ql) puts (rl, ql) and, ql 0, (rl, 4)
        float v = 0.0f, v4 = 0.0f;
#pragma unroll
        for (int32_t r = 0; r < tile_bf; ++r) {
#pragma unroll
            for (int32_t b = 0; b < B; ++b) {
                float a = acc[r][b];
#pragma unroll
                for (int32_t off = 16; off > 0; off >>= 1) {
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                }
                v = (rl == r && ql == b) ? a : v;
                if (b == 4) {
                    v4 = rl == r ? a : v4;
                }
            }
        }
        if (rl < tile_bf && row < md.m) {
            if constexpr (LR == lane_rows) {
                joint_put<U, LR>(J, md, tile, kp, rl, row, lane_rows * u + ql, v);
                if (ql == 0) {
                    joint_put<U, LR>(J, md, tile, kp, rl, row, lane_rows * u + 4, v4);
                }
            } else if (ql < LR) {
                joint_put<U, LR>(J, md, tile, kp, rl, row, LR * u + ql, v);
            }
        }
    }
    joint_arrive<U, LR>(J, md, tile, tile_bf, lane);
}

// BF16 weights at U = 2 and 3: every lane's rows from one load of each weight (FMU2 build item 4), WR of the tile's
// rows a pass (U = 4 takes run_wide_per_lane). Each (weight row, activation row) chain is run_wide<5>'s: the same lane
// slice, steps and FMA order, then the same xor tree. Activation row b is lane b / LR's row b % LR: its J.xf buffer,
// its X-HMIX slot or row 5 (b / LR) + b % LR of L.xf. FMS13: the form of U LR <= 15.
template <fmt F, int U, int LR>
__device__ __forceinline__ void run_wide_joint(const joint_desc & J, const mat_desc & md, int32_t tile, int32_t kp) {
    static_assert(F == fmt::bf16 || F == fmt_f16, "the joint launch's wide format");
    constexpr int32_t   WB = wide_w<F>::bytes, SK = wide_w<F>::sub_k, LW = wide_w<F>::lane_w, R = LR * U;
    constexpr int32_t WR = 2, NO = (WR * R + 31) / 32;
    const launch_desc & L = J.L;
    const int32_t lane = lane_id();
    const int32_t k = L.k;
    const uint8_t * base = md.w + int64_t(tile_bf) * tile * k * WB + 16 * lane;
    const int32_t s0 = kp * md.sp, s1 = s0 + md.sp;
    const int32_t n_rows = min(tile_bf, md.m - tile_bf * tile);
    // activation row b's lane slice of sub-step s; the offset opaque, so the 5U row addresses are formed at each use,
    // not hoisted and held (they spilled at U = 4)
    const auto          row_x  = [&](int32_t b, int32_t s) {
        const int32_t u = b / LR, i = b - u * LR;
        const float * x = J.xf[0] != nullptr   ? J.xf[u]
                          : L.hmix != nullptr ? L.hmix + u * J.hmix_lane
                                              : L.xf + u * lane_rows * k;
        return x + opaque(i * k + SK * s + LW * lane);
    };
#pragma unroll 1
    for (int32_t r0 = 0; r0 < tile_bf; r0 += WR) {
        uint4 ra[WR], rb[WR];
        const auto ld = [&](uint4(&v)[WR], int32_t s) {
#pragma unroll
            for (int32_t r = 0; r < WR; ++r) {
                v[r] = r0 + r < n_rows ? ldw4(base + (int64_t(r0 + r) * k + int64_t(s) * SK) * WB)
                                       : make_uint4(0, 0, 0, 0);
            }
        };
        float acc[WR][R];
#pragma unroll
        for (int32_t r = 0; r < WR; ++r) {
#pragma unroll
            for (int32_t b = 0; b < R; ++b) {
                acc[r][b] = 0.0f;
            }
        }
        const auto fma_step = [&](const uint4(&v)[WR], int32_t s) {
#pragma unroll
            for (int32_t b = 0; b < R; ++b) {
                const float4 * xp = reinterpret_cast<const float4 *>(row_x(b, s));
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int32_t r = 0; r < WR; ++r) {
#pragma unroll
                    for (int32_t i = 0; i < 4; ++i) {
                        const uint32_t wd = word(v[r], i);
                        if constexpr (F == fmt::bf16) {
                            acc[r][b] = fmaf(__uint_as_float(wd << 16), xv[2 * i], acc[r][b]);
                            acc[r][b] = fmaf(__uint_as_float(wd & 0xffff0000u), xv[2 * i + 1], acc[r][b]);
                        } else {
                            const float2 hf = __half22float2(*reinterpret_cast<const half2 *>(&wd));
                            acc[r][b] = fmaf(hf.x, xv[2 * i], acc[r][b]);
                            acc[r][b] = fmaf(hf.y, xv[2 * i + 1], acc[r][b]);
                        }
                    }
                }
            }
        };
        ld(ra, s0);
        int32_t s = s0;
#pragma unroll 1
        for (; s + 3 <= s1; s += 2) {
            ld(rb, s + 1);
            fma_step(ra, s);
            ld(ra, s + 2);
            fma_step(rb, s + 1);
        }
        if (s + 2 == s1) {
            ld(rb, s + 1);
            fma_step(ra, s);
            fma_step(rb, s + 1);
        } else {
            fma_step(ra, s);
        }
        // the sums of (r, b), f = R r + b: on every lane after the tree; lane f % 32 puts it
        float o[NO];
#pragma unroll
        for (int32_t j = 0; j < NO; ++j) {
            o[j] = 0.0f;
        }
#pragma unroll
        for (int32_t r = 0; r < WR; ++r) {
#pragma unroll
            for (int32_t b = 0; b < R; ++b) {
                float a = acc[r][b];
#pragma unroll
                for (int32_t off = 16; off > 0; off >>= 1) {
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                }
                const int32_t f = R * r + b;
                o[f / 32] = lane == f % 32 ? a : o[f / 32];
            }
        }
#pragma unroll
        for (int32_t j = 0; j < NO; ++j) {
            const int32_t f = 32 * j + lane, r = r0 + f / R;
            if (f < WR * R && r < n_rows) {
                joint_put<U, LR>(J, md, tile, kp, r, tile_bf * tile + r, f % R, o[j]);
            }
        }
    }
    joint_arrive<U, LR>(J, md, tile, tile_bf, lane);
}

// FMS13: the forms keyed on the round's rows U LR (FMS3 and FMS6 chose them at U = 2: 10 rows, U = 3 and 4: 15, 20)
template <fmt F, int U, int LR, bool F16>
__device__ __forceinline__ void run_units_joint(const joint_desc & J,
                                                int32_t            mi,
                                                const act &        x,
                                                const uint32_t *   grid) {
    const launch_desc & L = J.L;
    const mat_desc & md = L.mats[mi];
    const int32_t gw = static_cast<int32_t>(threadIdx.x >> 5) * n_sm + static_cast<int32_t>(blockIdx.x);
    const int32_t u0 = md.unit_base, first = u0 + (gw - u0 % n_grid_warps + n_grid_warps) % n_grid_warps;
    const auto end = [&](int32_t m) { return m + 1 < L.n_mats ? L.mats[m + 1].unit_base : L.n_units; };
    constexpr bool wide = F == fmt::bf16 || F == fmt_f16;
#pragma unroll 1
    for (int32_t u = first; u < end(opaque(mi)); u += n_grid_warps) {
        const int32_t rel = u - md.unit_base;
        const int32_t tile = rel / md.split, kp = rel - tile * md.split;
        if constexpr (!wide) {
            const int32_t q = static_cast<int32_t>(threadIdx.x & 3);
            if (md.e == static_cast<int32_t>(epi::conv_silu) && q < U) { // lane u's history and the taps into L2
                const int32_t c = tile_q * tile + static_cast<int32_t>((threadIdx.x & 31) >> 2);
                prefetch_l2(J.hist[q] + fn::round::version_slot(*J.cur[q], 0) * fn::gdn::hist_version_floats +
                            c * fn::gdn::n_hist);
                if (q == 0) {
                    prefetch_l2(L.conv_w + c * fn::gdn::n_tap);
                }
            }
        }
        if constexpr (wide && U * LR > 15) {  // FMS2 build item 1: the shared form spilled at 20 rows
            run_wide_per_lane<F, U, LR>(J, md, tile, kp);
        } else if constexpr (wide) {
            run_wide_joint<F, U, LR>(J, md, tile, kp);
        } else if constexpr (!F16 && U * LR <= 10) {  // FMS3 item 1 (F16P1: F16 takes the FP16 step from 8 rows)
            run_q_joint_int<F, U, LR>(J, md, tile, kp, x, grid);
        } else {
            run_q_joint<F, U, LR, F16>(J, md, u, x, grid);
        }
    }
}

// TTTS3: Q8_0F weights in a joint launch, lane by lane (run_wide_per_lane's form at every U): lane u's LR rows against
// the unit's tile, each (weight row, activation row) chain run_q8f<LR>'s (the same lane slice, sub-steps, FMA order and
// tree). The weights are read once from memory and again from L2 for each further lane; holding every lane's rows in
// one pass spilled from 9 rows. WR of the tile's rows a pass: 2 at LR 4 and 5 (the whole tile spilled there), else 4.
// Lane u's rows are its J.xf buffer or rows 5 u .. of L.xf.
template <int U, int LR>
__device__ __forceinline__ void run_q8f_joint(const joint_desc & J, const mat_desc & md, int32_t tile, int32_t kp) {
    constexpr int32_t   WR   = LR >= 4 ? 2 : tile_bf;
    const launch_desc & L    = J.L;
    const int32_t       lane = lane_id();
    const int32_t       k    = L.k;
    const int64_t       rb   = int64_t(k / 32) * q8f_block;
    const int32_t       s0 = kp * md.sp * 2, s1 = s0 + md.sp * 2;  // sub-steps of 128
    const int32_t       n_rows = min(tile_bf, md.m - tile_bf * tile);
    const int32_t       rl = lane >> 2, ql = lane & 3, row = tile_bf * tile + rl;
#pragma unroll 1
    for (int32_t u = 0; u < U; ++u) {
        const float * xf = J.xf[0] != nullptr ? J.xf[u] : L.xf + u * lane_rows * k;
        // lane (rl, ql) puts (rl, ql) and, ql 0, (rl, 4)
        float         v = 0.0f, v4 = 0.0f;
#pragma unroll 1
        for (int32_t r0 = 0; r0 < tile_bf; r0 += WR) {
            float acc[WR][LR];
            q8f_dots<WR, LR>(
                md.w + (int64_t(tile_bf) * tile + r0) * rb, rb, n_rows - r0, s0, s1, lane,
                [&](int32_t b, int32_t s) { return xf + b * k + 128 * s + 4 * lane; }, acc);
#pragma unroll
            for (int32_t r = 0; r < WR; ++r) {
#pragma unroll
                for (int32_t b = 0; b < LR; ++b) {
                    float a = acc[r][b];
#pragma unroll
                    for (int32_t off = 16; off > 0; off >>= 1) {
                        a += __shfl_xor_sync(0xffffffffu, a, off);
                    }
                    v = (rl == r0 + r && ql == b) ? a : v;
                    if (b == 4) {
                        v4 = rl == r0 + r ? a : v4;
                    }
                }
            }
        }
        if (rl < tile_bf && row < md.m) {
            if (ql < LR) {
                joint_put<U, LR>(J, md, tile, kp, rl, row, LR * u + ql, v);
            }
            if (LR == lane_rows && ql == 0) {
                joint_put<U, LR>(J, md, tile, kp, rl, row, LR * u + 4, v4);
            }
        }
    }
    joint_arrive<U, LR>(J, md, tile, tile_bf, lane);
}

// TTTS3: the joint launch of Q8_0F matrices (product_joint: those only, F32 epilogues, no X-HMIX, router or peer),
// run_units_joint's unit walk
template <int U, int LR>
__global__ void __launch_bounds__(n_threads, 1) joint_q8f_kernel(const __grid_constant__ joint_desc J) {
    const launch_desc & L  = J.L;
    const int32_t       gw = static_cast<int32_t>(threadIdx.x >> 5) * n_sm + static_cast<int32_t>(blockIdx.x);
    for (int32_t mi = 0; mi < L.n_mats; ++mi) {
        const mat_desc & md = L.mats[mi];
        const int32_t    u0 = md.unit_base, u1 = mi + 1 < L.n_mats ? L.mats[mi + 1].unit_base : L.n_units;
#pragma unroll 1
        for (int32_t u = u0 + (gw - u0 % n_grid_warps + n_grid_warps) % n_grid_warps; u < u1; u += n_grid_warps) {
            const int32_t rel  = u - u0;
            const int32_t tile = rel / md.split, kp = rel - tile * md.split;
            run_q8f_joint<U, LR>(J, md, tile, kp);
        }
    }
}

// F16 (FMS6, U = 3 and 4; FMS13: U LR >= 12): the quantized products on mma_step_f16. S (TTTS6): the formats compiled
template <int U, int LR, bool F16, fset S>
__device__ __forceinline__ void joint_body(const joint_desc & J, const stage_steps * M) {
    constexpr int32_t       R = LR * U;
    const launch_desc & L = J.L;
    extern __shared__ uint4 smem4[];
    uint8_t * sm = reinterpret_cast<uint8_t *>(smem4);
    const int32_t nblk = L.k / 32;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float4 * meta = F16 ? nullptr : reinterpret_cast<float4 *>(sm + R * L.k);
    uint32_t * grid =
        reinterpret_cast<uint32_t *>(sm + (L.need_xq ? (F16 ? R * (2 * L.k) : R * L.k + R * nblk * 16) : 0));
    if (L.hmix != nullptr) {
        prefetch_first_unit<false>(L);
    }
    if (L.need_xq) {
        // run j of row b, i = b nblk + j
        const auto stage = [&](int32_t b, int32_t j, int32_t i) {
            uint4 c0, c1;
            float2 sc;
            if (L.hmix != nullptr) {
                const int32_t u = b / LR;
                fn::xchg::hmix_run(L.hmix + u * J.hmix_lane, L.hmix_peer, b - u * LR, j, c0, c1, sc, L.err);
            } else {
                const int32_t mb  = mrow<LR>(b);
                const uint4 * src = reinterpret_cast<const uint4 *>(L.xc + mb * L.k + 32 * j);
                c0 = __ldg(src);
                c1 = __ldg(src + 1);
                sc                = __ldg(L.xs + (LR == lane_rows ? i : mb * nblk + j));
            }
            if constexpr (F16) {
                // F16P1 (QFFL7 7B.1): the FP16 step's B staged once, pre-scaled (no sums and no meta)
                stage_f16_run(c0, c1, sc.x, sm, b, j, L.k);
            } else {
                int32_t slo = 0, shi = 0;
#pragma unroll
                for (int32_t t = 0; t < 4; ++t) {
                    slo = dp4a(word(c0, t), 0x01010101u, slo);
                    shi = dp4a(word(c1, t), 0x01010101u, shi);
                }
                uint4 * xs = reinterpret_cast<uint4 *>(sm + b * L.k);
                if constexpr (U * LR <= 10) {  // FMS3 item 1: signed codes, the integer dots' operand (main's staging)
                    xs[swz(2 * j)] = c0;
                    xs[swz(2 * j + 1)] = c1;
                } else {
                    // FMS2 build item 4: staged as unsigned codes s + 128, the tensor cores' biased B
                    // (the sums are the codes')
                    const uint4 flip = make_uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
                    xs[swz(2 * j)] = make_uint4(c0.x ^ flip.x, c0.y ^ flip.y, c0.z ^ flip.z, c0.w ^ flip.w);
                    xs[swz(2 * j + 1)] = make_uint4(c1.x ^ flip.x, c1.y ^ flip.y, c1.z ^ flip.z, c1.w ^ flip.w);
                }
                meta[i] = make_float4(sc.x, sc.y, __int_as_float(slo), __int_as_float(shi));
            }
        };
        if constexpr (S == fset::all) {
            for (int32_t i = tid; i < R * nblk; i += n_threads) {
                const int32_t b = i / nblk, j = i - b * nblk;
                stage(b, j, i);
            }
        } else {  // TTTS6 item 2: the block's steps only
            const int32_t j0 = runs_step * M->lo[blockIdx.x], nj = min(nblk, runs_step * M->hi[blockIdx.x]) - j0;
            for (int32_t i = tid; i < R * nj; i += n_threads) {
                const int32_t b = i / nj, j = j0 + i - b * nj;
                stage(b, j, b * nblk + j);
            }
        }
    }
    if (L.hmix != nullptr && L.need_xf) {
        for (int32_t u = 0; u < U; ++u) {
            fn::xchg::hmix_acquire_f32(L.hmix + u * J.hmix_lane, L.hmix_peer, LR, tid, n_threads, L.err);
        }
    }
    if (has_fmt<S>(fmt::iq3_s) && L.need_grid) {
        for (int32_t i = tid; i < iq3s_grid_bytes / 16; i += n_threads) {
            reinterpret_cast<uint4 *>(grid)[i] = __ldg(reinterpret_cast<const uint4 *>(L.grids) + i);
        }
    }
    __syncthreads();
    const act x = {sm, meta, L.k};
    for (int32_t mi = 0; mi < L.n_mats; ++mi) {
        if constexpr (S != fset::all) {  // TTTS6: no format switch; BF16 by test only in the Q8_0 and BF16 set
            if (S == fset::q8_bf16 && static_cast<fmt>(L.mats[mi].f) == fmt::bf16) {
                run_units_joint<fmt::bf16, U, LR, F16>(J, mi, x, grid);
            } else {
                run_units_joint<fmt::q8_0, U, LR, F16>(J, mi, x, grid);
            }
        } else {
            switch (static_cast<fmt>(L.mats[mi].f)) {
                case fmt::q4_k:
                    run_units_joint<fmt::q4_k, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::q5_k:
                    run_units_joint<fmt::q5_k, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::q6_k:
                    run_units_joint<fmt::q6_k, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::iq4_xs:
                    run_units_joint<fmt::iq4_xs, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::iq3_s:
                    run_units_joint<fmt::iq3_s, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::q8_0:
                    run_units_joint<fmt::q8_0, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::iq4_nl:
                    run_units_joint<fmt::iq4_nl, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::q2_0:
                    run_units_joint<fmt::q2_0, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt::bf16:
                    run_units_joint<fmt::bf16, U, LR, F16>(J, mi, x, grid);
                    break;
                case fmt_f16:
                    run_units_joint<fmt_f16, U, LR, F16>(J, mi, x, grid);
                    break;
                default:  // f32 rejected by product_joint
                    break;
            }
        }
    }
    // the router: product_kernel's hand-off; the last block's warps take rows w, w + 16 with the staging's shared
    // memory (every warp of the block is past the barrier, so nothing reads the staged activations again)
    if (L.route_cnt != nullptr) {
        __threadfence();
        __syncthreads();
        int32_t last = 0;
        if (threadIdx.x == 0) {
            last = atomicAdd(L.route_cnt, 1u) == static_cast<uint32_t>(n_sm) - 1 ? 1 : 0;
            if (last != 0) {
                __threadfence();
                *L.route_cnt = 0u;
            }
        }
        if (__syncthreads_or(last) != 0) {
            // the rows in blocks of n_warps: warp w runs row b0 + w through the lone epilogue on the rows from b0 (its
            // shared memory slot reused block to block), so the lone kernel's epilogue stays as it was (I1)
            if constexpr (LR == lane_rows) {
#pragma unroll 1
                for (int32_t b0 = 0; b0 < R; b0 += n_warps) {
                    route_epilogue(L.mats[L.route_logits].out + b0 * route_experts, L.mats[L.route_gate].out + b0,
                                   L.ids + b0 * route_used, L.wts + b0 * route_used, L.sg + b0, sm, R - b0);
                    __syncwarp();
                }
            } else {  // FMS13: a lane's LR memory rows at a time
#pragma unroll 1
                for (int32_t b0 = 0; b0 < lane_rows * U; b0 += lane_rows) {
                    route_epilogue(L.mats[L.route_logits].out + b0 * route_experts, L.mats[L.route_gate].out + b0,
                                   L.ids + b0 * route_used, L.wts + b0 * route_used, L.sg + b0, sm, LR);
                    __syncwarp();
                }
            }
        }
    }
}

template <int U, int LR, bool F16>
__global__ void __launch_bounds__(n_threads, 1) joint_kernel(const __grid_constant__ joint_desc J) {
    joint_body<U, LR, F16, fset::all>(J, nullptr);
}

// TTTS6: the joint launch of UD-Q4_K_XL's sites (product_args::q8): Q8_0 only, or Q8_0 and BF16
template <int U, int LR, bool F16, fset S>
__global__ void __launch_bounds__(n_threads, 1) joint_fs_kernel(const __grid_constant__ joint_desc  J,
                                                                const __grid_constant__ stage_steps M) {
    joint_body<U, LR, F16, S>(J, &M);
}

// ---- F16P2: the FP16 joint step with K-chunked staging ------------------------------------------------------------
// The joint launch's FP16 form (dense_f16, U LR >= 8 rows) at U = 2 .. 8 lanes. The units walk in rounds of
// n_grid_warps. Within a matrix they are kp-major (rel = kp tiles + tile, so neighbours share a K part), and block b
// takes the contiguous slice [n b / 72, n (b + 1) / 72) of a round's n units, one a warp, so a block's quantized units
// span one or two K parts. Each round the block stages only the K steps [lo, hi) its quantized units read, f16_kc steps
// a pass (stage, barrier, every warp's own steps of the pass, barrier). With f16_once the whole K is staged once before
// the first round and no round stages again (a site whose parts do not fit the 32 KB carveout step but whose K fits the
// 96 KB opt-in). A unit's arithmetic is mma_step_f16's over its own steps in order, so neither the chunking nor which
// warp runs the unit changes a result; the hand-off (joint_put, joint_arrive, the convolution) is run_q_joint's. Wide
// (BF16, FP16) units read their rows from global memory as run_units_joint's forms do, after the round's passes.
struct f16_unit {
    int32_t mi, tile, kp, s0, s1; // s1: past the unit's last step (a tail step included)
};

__device__ __forceinline__ f16_unit f16_unit_of(const launch_desc & L, int32_t u) {
    int32_t mi = 0;
    for (int32_t i = 1; i < L.n_mats; ++i) {
        mi = u >= L.mats[i].unit_base ? i : mi;
    }
    const mat_desc & md = L.mats[mi];
    const int32_t rel = u - md.unit_base, kp = rel / md.tiles;
    f16_unit r;
    r.mi = mi;
    r.kp = kp;
    r.tile = rel - kp * md.tiles;
    r.s0 = kp * md.sp;
    r.s1 = min(r.s0 + md.sp, md.steps);
    return r;
}

__device__ __forceinline__ bool f16_wide(int32_t f) {
    return static_cast<fmt>(f) == fmt::bf16 || static_cast<fmt>(f) == fmt_f16;
}

// the unit's steps [sa, sb) of the pass whose staged rows start at step c0 (x: the pass's rows, x.k values a row)
template <fmt F, int R>
__device__ __forceinline__ void f16_steps(const launch_desc & L, const mat_desc & md, int32_t tile, int32_t sa,
                                          int32_t sb, int32_t c0, const act & x, const uint32_t * grid,
                                          float (&acc)[joint_tiles<R>][8]) {
    const int32_t lane = lane_id();
    const int32_t r = mma::frag_row(lane), q = (lane >> 2) & 3; // the decode lane (r, q)
    constexpr bool iq4 = F == fmt::iq4_xs || F == fmt::iq4_nl;
    const uint4 kv = iq4 ? __ldg(reinterpret_cast<const uint4 *>(L.grids + iq3s_grid_bytes)) : make_uint4(0, 0, 0, 0);
    constexpr int32_t full = step_bytes(F, 4);
    const uint8_t * base = md.w + tile * (int64_t(tile_q) * sb_bytes(F) * L.k / step_k);
    const int32_t n_full = L.k / step_k;
    const int32_t fb = min(sb, n_full);
    raw<F> v;
    dec64 o;
    if (fb > sa) {
        const uint8_t * sp = base + int64_t(sa) * full;
        load_joint<F>(v, sp);
#pragma unroll 1
        for (int32_t s = sa; s < fb - 1; ++s) {
            decode<F>(v, (lane_id() >> 2) & 3, kv, grid, o);
            sp += full;
            load_joint<F>(v, sp);
            step_of<F, R, true>(o, s - c0, true, x, acc);
        }
        decode<F>(v, q, kv, grid, o);
        step_of<F, R, true>(o, fb - 1 - c0, true, x, acc);
    }
    if constexpr (has_tail(F)) {
        const int32_t nq = (L.k % step_k) / 64;
        if (nq > 0 && sa <= n_full && sb > n_full) { // the tail step n_full is in this pass
            raw<F> rt = {};
            if (q < nq) {
                load_tail<F>(rt, base + int64_t(n_full) * full, r, q, nq);
            }
            decode<F>(rt, q, kv, grid, o);
            step_of<F, R, true>(o, n_full - c0, q < nq, x, acc);
        }
    }
}

// the unit's steps of the pass in its matrix's format (S: the formats compiled)
template <int R, fset S>
__device__ __forceinline__ void f16_steps_fmt(const launch_desc & L, const mat_desc & md, int32_t tile, int32_t sa,
                                              int32_t sb, int32_t c0, const act & x, const uint32_t * grid,
                                              float (&acc)[joint_tiles<R>][8]) {
    if constexpr (S != fset::all) {
        f16_steps<fmt::q8_0, R>(L, md, tile, sa, sb, c0, x, grid, acc);
    } else {
        switch (static_cast<fmt>(md.f)) {
            case fmt::q4_k:
                f16_steps<fmt::q4_k, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            case fmt::q5_k:
                f16_steps<fmt::q5_k, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            case fmt::q6_k:
                f16_steps<fmt::q6_k, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            case fmt::iq4_xs:
                f16_steps<fmt::iq4_xs, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            case fmt::iq3_s:
                f16_steps<fmt::iq3_s, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            case fmt::q8_0:
                f16_steps<fmt::q8_0, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            case fmt::iq4_nl:
                f16_steps<fmt::iq4_nl, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            case fmt::q2_0:
                f16_steps<fmt::q2_0, R>(L, md, tile, sa, sb, c0, x, grid, acc);
                break;
            default: // the wide formats run as wide units; f32 is rejected by product_joint
                break;
        }
    }
}

// a wide unit (BF16 or FP16 weights) in run_units_joint's form for its rows
template <int U, int LR, fset S>
__device__ __forceinline__ void f16_wide_unit(const joint_desc & J, const mat_desc & md, int32_t tile, int32_t kp) {
    if (!has_fmt<S>(fmt::bf16) || static_cast<fmt>(md.f) == fmt::bf16) {
        if constexpr (U * LR > 15) {
            run_wide_per_lane<fmt::bf16, U, LR>(J, md, tile, kp);
        } else {
            run_wide_joint<fmt::bf16, U, LR>(J, md, tile, kp);
        }
    } else if constexpr (S == fset::all) {
        if constexpr (U * LR > 15) {
            run_wide_per_lane<fmt_f16, U, LR>(J, md, tile, kp);
        } else {
            run_wide_joint<fmt_f16, U, LR>(J, md, tile, kp);
        }
    }
}

// the unit's end: the quadpairs' quarters summed, then run_q_joint's put, convolution or hand-off. cx: the warp's
// convolution scratch (tile_q x R floats)
template <int U, int LR>
__device__ __forceinline__ void f16_finish(const joint_desc & J, const mat_desc & md, int32_t tile, int32_t kp,
                                           float * cx, float (&acc)[joint_tiles<LR * U>][8]) {
    constexpr int32_t R = LR * U, NT = joint_tiles<R>;
    const launch_desc & L = J.L;
    const int32_t lane = lane_id();
    const int32_t q = (lane >> 2) & 3;
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
            acc[nt][e] += __shfl_xor_sync(0xffffffffu, acc[nt][e], 4);
            acc[nt][e] += __shfl_xor_sync(0xffffffffu, acc[nt][e], 8);
        }
    }
    const bool conv = md.e == static_cast<int32_t>(epi::conv_silu);
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
            const int32_t er = mma::c_row(lane, e), b = 8 * nt + mma::c_col(lane, e);
            const int32_t erow = tile_q * tile + er;
            if (8 * nt + ((e & 1) | (e & 4)) >= R || (e & 3) != q || b >= R) {
                continue;
            }
            if (conv) {
                cx[er * R + b] = acc[nt][e];
            } else if (erow < md.m) {
                joint_put<U, LR>(J, md, tile, kp, er, erow, b, acc[nt][e]);
            }
        }
    }
    if (conv) { // unsplit: lane (r, w) = (lane >> 2, lane & 3) runs lanes u = w, w + 4 of row r, LR rows each
        __syncwarp();
        const int32_t cr = lane >> 2, row = tile_q * tile + cr;
#pragma unroll 1
        for (int32_t u = lane & 3; u < U; u += 4) {
            if (row < md.m) {
                const float * xr = cx + cr * R + LR * u;
                if constexpr (LR == lane_rows) {
                    conv_finish5(L.conv_w, J.hist[u], J.cur[u], md.out + u * lane_rows * fn::gdn::n_channel, row,
                                 xr[0], xr[1], xr[2], xr[3], xr[4]);
                } else {
                    conv_finish<LR>(L.conv_w, J.hist[u], J.cur[u], md.out + u * lane_rows * fn::gdn::n_channel, row,
                                    xr[0], xr[1], LR > 2 ? xr[2] : 0.0f, LR > 3 ? xr[3] : 0.0f);
                }
            }
        }
        __syncwarp();
        return;
    }
    joint_arrive<U, LR>(J, md, tile, tile_q, lane);
}

template <int U, int LR, fset S> __device__ __forceinline__ void joint_f16_body(const joint_desc & J) {
    constexpr int32_t R = LR * U, NT = joint_tiles<R>;
    const launch_desc & L = J.L;
    extern __shared__ uint4 smem4[];
    uint8_t * sm = reinterpret_cast<uint8_t *>(smem4);
    __shared__ int32_t rng[2][n_warps][2]; // each warp's quantized unit's steps, a buffer a round's parity
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5;
    const int32_t nblk = L.k / 32;
    const bool once = J.f16_once != 0;
    const int32_t kc = J.f16_kc, kc_k = once ? L.k : kc * step_k; // a staged row's values
    const int32_t stage_bytes = L.need_xq ? R * 2 * kc_k : 0;
    const uint32_t * grid = reinterpret_cast<const uint32_t *>(sm + stage_bytes);
    // runs [j0, j1) of every row, run j at j - j0 of its staged row (X-HMIX's peer half polled)
    const auto stage = [&](int32_t j0, int32_t j1) {
        const int32_t nj = j1 - j0;
        for (int32_t i = tid; i < R * nj; i += n_threads) {
            const int32_t b = i / nj, j = j0 + i - b * nj;
            uint4 c0, c1;
            float2 sc;
            if (L.hmix != nullptr) {
                const int32_t u = b / LR;
                fn::xchg::hmix_run(L.hmix + u * J.hmix_lane, L.hmix_peer, b - u * LR, j, c0, c1, sc, L.err);
            } else {
                const int32_t mb = mrow<LR>(b);
                const uint4 * src = reinterpret_cast<const uint4 *>(L.xc + mb * L.k + 32 * j);
                c0 = __ldg(src);
                c1 = __ldg(src + 1);
                sc = __ldg(L.xs + mb * nblk + j);
            }
            stage_f16_run(c0, c1, sc.x, sm, b, j - j0, kc_k);
        }
    };
    if (L.hmix != nullptr && 0 < L.n_units) { // the warp's first unit's weights into L2 while the peer is polled
        const int32_t nr = min(n_grid_warps, L.n_units);
        const int32_t b0 = nr * static_cast<int32_t>(blockIdx.x) / n_sm;
        const int32_t b1 = nr * (static_cast<int32_t>(blockIdx.x) + 1) / n_sm;
        const int32_t lane = tid & 31;
        if (b0 + warp < b1 && lane < 16) {
            const f16_unit un = f16_unit_of(L, b0 + warp);
            const mat_desc & md = L.mats[un.mi];
            if (!f16_wide(md.f)) {
                const fmt f = static_cast<fmt>(md.f);
                const int64_t tile_bytes = int64_t(tile_q) * sb_bytes(f) * L.k / step_k;
                const int64_t unit_bytes = int64_t(md.sp) * step_bytes(f, 4);
                if (128 * lane < unit_bytes) {
                    prefetch_l2(md.w + un.tile * tile_bytes + int64_t(un.s0) * step_bytes(f, 4) + 128 * lane);
                }
            }
        }
    }
    if (L.need_xq && once) {
        stage(0, nblk);
    }
    if (L.hmix != nullptr && L.need_xf) {
        for (int32_t u = 0; u < U; ++u) {
            fn::xchg::hmix_acquire_f32(L.hmix + u * J.hmix_lane, L.hmix_peer, LR, tid, n_threads, L.err);
        }
    }
    if (has_fmt<S>(fmt::iq3_s) && L.need_grid) {
        for (int32_t i = tid; i < iq3s_grid_bytes / 16; i += n_threads) {
            reinterpret_cast<uint4 *>(sm + stage_bytes)[i] = __ldg(reinterpret_cast<const uint4 *>(L.grids) + i);
        }
    }
    __syncthreads();
    const act x = {sm, nullptr, kc_k};
    int32_t par = 0;
#pragma unroll 1
    for (int32_t r0 = 0; r0 < L.n_units; r0 += n_grid_warps, par ^= 1) {
        const int32_t nr = min(n_grid_warps, L.n_units - r0);
        const int32_t b0 = nr * static_cast<int32_t>(blockIdx.x) / n_sm;
        const int32_t b1 = nr * (static_cast<int32_t>(blockIdx.x) + 1) / n_sm;
        const bool valid = b0 + warp < b1;
        f16_unit un = {0, 0, 0, 0, 0};
        if (valid) {
            un = f16_unit_of(L, r0 + b0 + warp);
        }
        const mat_desc & md = L.mats[un.mi];
        const bool wide = f16_wide(md.f);
        const bool quant = valid && !wide;
        if (quant && md.e == static_cast<int32_t>(epi::conv_silu)) { // the lanes' histories and the taps into L2
            const int32_t lq = tid & 3;
            const int32_t c = tile_q * un.tile + ((tid & 31) >> 2);
#pragma unroll 1
            for (int32_t u = lq; u < U; u += 4) {
                prefetch_l2(J.hist[u] + fn::round::version_slot(*J.cur[u], 0) * fn::gdn::hist_version_floats +
                            c * fn::gdn::n_hist);
            }
            if (lq == 0) {
                prefetch_l2(L.conv_w + c * fn::gdn::n_tap);
            }
        }
        float acc[NT][8];
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t e = 0; e < 8; ++e) {
                acc[nt][e] = 0.0f;
            }
        }
        if (once) {
            if (quant) {
                f16_steps_fmt<R, S>(L, md, un.tile, un.s0, un.s1, 0, x, grid, acc);
            }
        } else if (L.need_xq) {
            if ((tid & 31) == 0) {
                rng[par][warp][0] = quant ? un.s0 : INT32_MAX;
                rng[par][warp][1] = quant ? un.s1 : 0;
            }
            __syncthreads(); // also: every warp's previous round is done with the staged rows
            int32_t lo = INT32_MAX, hi = 0;
#pragma unroll
            for (int32_t w = 0; w < n_warps; ++w) {
                lo = min(lo, rng[par][w][0]);
                hi = max(hi, rng[par][w][1]);
            }
#pragma unroll 1
            for (int32_t c0 = lo; c0 < hi; c0 += kc) {
                const int32_t c1 = min(c0 + kc, hi);
                if (c0 != lo) {
                    __syncthreads();
                }
                stage(c0 * runs_step, min(c1 * runs_step, nblk));
                __syncthreads();
                const int32_t sa = max(un.s0, c0), sb = min(un.s1, c1);
                if (quant && sb > sa) {
                    f16_steps_fmt<R, S>(L, md, un.tile, sa, sb, c0, x, grid, acc);
                }
            }
        }
        if (quant) {
            float * cx = reinterpret_cast<float *>(sm + stage_bytes + (L.need_grid ? iq3s_grid_bytes : 0)) +
                         warp * tile_q * R;
            f16_finish<U, LR>(J, md, un.tile, un.kp, cx, acc);
        } else if (valid) {
            f16_wide_unit<U, LR, S>(J, md, un.tile, un.kp);
        }
    }
    // the router: joint_body's hand-off and epilogue (the staged rows are not read again)
    if (L.route_cnt != nullptr) {
        __threadfence();
        __syncthreads();
        int32_t last = 0;
        if (threadIdx.x == 0) {
            last = atomicAdd(L.route_cnt, 1u) == static_cast<uint32_t>(n_sm) - 1 ? 1 : 0;
            if (last != 0) {
                __threadfence();
                *L.route_cnt = 0u;
            }
        }
        if (__syncthreads_or(last) != 0) {
            if constexpr (LR == lane_rows) {
#pragma unroll 1
                for (int32_t b0 = 0; b0 < R; b0 += n_warps) {
                    route_epilogue(L.mats[L.route_logits].out + b0 * route_experts, L.mats[L.route_gate].out + b0,
                                   L.ids + b0 * route_used, L.wts + b0 * route_used, L.sg + b0, sm, R - b0);
                    __syncwarp();
                }
            } else {
#pragma unroll 1
                for (int32_t b0 = 0; b0 < lane_rows * U; b0 += lane_rows) {
                    route_epilogue(L.mats[L.route_logits].out + b0 * route_experts, L.mats[L.route_gate].out + b0,
                                   L.ids + b0 * route_used, L.wts + b0 * route_used, L.sg + b0, sm, LR);
                    __syncwarp();
                }
            }
        }
    }
}

template <int U, int LR, fset S>
__global__ void __launch_bounds__(n_threads, 1) joint_f16_kernel(const __grid_constant__ joint_desc J) {
    joint_f16_body<U, LR, S>(J);
}

// ---- FMS5: the router on the tensor cores (dense.h joint_args::router_tc) -------------------------------------------
// 72 blocks: row group g = block / 8 (groups 0..7 the logits' rows 64 g .. 64 g + 63, group 8 the shared gate's row)
// and K slice ks = block % 8 (320 of 2,560). The block stages its slice of every activation row as FP16 hi and lo;
// warp w takes m-tile w % 8 (8 weight rows) and K half w / 8 (160): per step of 32 K, quadpair p holds K 8p .. 8p + 7.
constexpr int32_t rtc_k = 2560;                                            // the target's hidden size
constexpr int32_t rtc_slices = 8;                                          // K slices
constexpr int32_t rtc_slice = rtc_k / rtc_slices;                          // 320
constexpr int32_t rtc_half = rtc_slice / 2;                                // a warp's K
constexpr int32_t rtc_groups = 9;                                          // row groups
constexpr int32_t rtc_cols = 40;                                           // activation rows padded to 8s at U = 8
constexpr int32_t rtc_row_slots = rtc_groups * 64;                         // partial rows: 512 logits, the gate's 64
constexpr int32_t rtc_part_floats = rtc_slices * rtc_cols * rtc_row_slots; // 184,320
constexpr int32_t rtc_cnt_words = 16;                                      // 9 used
constexpr int32_t rtc_hi_bytes = rtc_slice * 2;                            // a staged row's hi halves: 640
constexpr int32_t rtc_stage = 2 * rtc_hi_bytes + 32; // a staged row: hi, lo, 32 bytes so a step's reads miss no bank
static_assert(rtc_groups * rtc_slices == n_sm && route_experts == (rtc_groups - 1) * 64 &&
                  rtc_half == 5 * 32 && rtc_cols >= lane_rows * max_lanes && fn::xchg::words_hmix % rtc_slice == 0 &&
                  fn::xchg::hmix_layout::width == rtc_k,
              "the tensor-core router's layout");

// a word of two BF16 (k even low, k odd high) as two FP16: BF16 to F32 is exact, F32 to FP16 rounds to nearest
__device__ __forceinline__ uint32_t rtc_f16(uint32_t v) {
    const half2 h = __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
    return *reinterpret_cast<const uint32_t *>(&h); // reinterpret: half2 is the word's two halves
}

// FMS13 / QFFL7 7C: U lanes of LR rows, packed as joint_kernel's; F16W = true reads pre-converted FP16 weights directly
template <int U, int LR, bool F16W = false>
__global__ void __launch_bounds__(n_threads, 1) router_tc_kernel(const __grid_constant__ joint_desc J) {
    constexpr int32_t       R = LR * U, NT = (R + 7) / 8, steps = rtc_half / 32;
    const launch_desc & L = J.L;
    extern __shared__ uint4 smem4[];
    uint8_t * sm = reinterpret_cast<uint8_t *>(smem4);
    float * red = reinterpret_cast<float *>(sm + NT * 8 * rtc_stage); // [8 m-tiles][NT][8][8 quadpair-0 lanes]
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = lane_id(), w = tid >> 5;
    const int32_t g = static_cast<int32_t>(blockIdx.x) / rtc_slices, ks = static_cast<int32_t>(blockIdx.x) % rtc_slices;
    const int32_t mt = w % 8, kh = w / 8, r = mma::frag_row(lane), p = (lane >> 2) & 3;
    const mat_desc & lm = L.mats[L.route_logits];
    const mat_desc & gm = L.mats[L.route_gate];
    // the warp's weights first (row r of its m-tile, K 8p .. 8p + 7 of each step): ahead of the staging and its poll.
    // Group 8 has the gate's row only: its other rows are zero.
    const bool live = g < rtc_groups - 1 || (mt == 0 && r == 0);
    const uint8_t * wrow = (g < rtc_groups - 1 ? lm.w + int64_t(64 * g + 8 * mt + r) * rtc_k * 2 : gm.w) +
                           (ks * rtc_slice + kh * rtc_half + 8 * p) * 2;
    uint4 wv[steps];
#pragma unroll
    for (int32_t it = 0; it < steps; ++it) {
        wv[it] = live ? ldw4(wrow + 64 * it) : make_uint4(0, 0, 0, 0);
    }
    // the slice of row b as hi = f16(x), lo = f16(x - hi); rows R .. 8 NT - 1 zero. The peer's half is polled
    // (X-HMIX's acquire, xchg.h) and its polled values used; this card's half was written before the launch.
    const bool polled = L.hmix != nullptr && ks / (rtc_slices / 2) == L.hmix_peer;
    for (int32_t q = tid; q < NT * 8 * (rtc_slice / 4); q += n_threads) {
        const int32_t b = q / (rtc_slice / 4), c = q - b * (rtc_slice / 4);
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b < R) {
            const int32_t  u = b / LR, i = b - u * LR;
            const float *  row = J.xf[0] != nullptr ? J.xf[u] + i * rtc_k :
                                 L.hmix != nullptr  ? L.hmix + u * J.hmix_lane + i * rtc_k :
                                                      L.xf + mrow<LR>(b) * rtc_k;
            const float4 * src = reinterpret_cast<const float4 *>(row + ks * rtc_slice) + c;
            if (polled) {
                const uint4 * const pp[1] = {reinterpret_cast<const uint4 *>(src)};
                uint4 v[1];
                fn::xchg::poll<1>(pp, v, L.err, fn::xchg::err_poll_hmix);
                x = make_float4(__uint_as_float(v[0].x), __uint_as_float(v[0].y), __uint_as_float(v[0].z),
                                __uint_as_float(v[0].w));
            } else {
                x = __ldg(src);
            }
        }
        const half2 h0 = __floats2half2_rn(x.x, x.y), h1 = __floats2half2_rn(x.z, x.w);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        const half2 l0 = __floats2half2_rn(x.x - f0.x, x.y - f0.y), l1 = __floats2half2_rn(x.z - f1.x, x.w - f1.y);
        uint8_t * dst = sm + b * rtc_stage + 8 * c;
        *reinterpret_cast<uint2 *>(dst) = make_uint2(*reinterpret_cast<const uint32_t *>(&h0),
                                                     *reinterpret_cast<const uint32_t *>(&h1));
        *reinterpret_cast<uint2 *>(dst + rtc_hi_bytes) = make_uint2(*reinterpret_cast<const uint32_t *>(&l0),
                                                                    *reinterpret_cast<const uint32_t *>(&l1));
    }
    __syncthreads();
    // W hi + W lo: B column r of n-tile nt is activation row 8 nt + r
    float d[NT][8];
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            d[nt][i] = 0.0f;
        }
    }
    const uint8_t * xs = sm + r * rtc_stage + (kh * rtc_half + 8 * p) * 2;
#pragma unroll
    for (int32_t it = 0; it < steps; ++it) {
        const uint32_t a0 = F16W ? wv[it].x : rtc_f16(wv[it].x);
        const uint32_t a1 = F16W ? wv[it].y : rtc_f16(wv[it].y);
        const uint32_t a2 = F16W ? wv[it].z : rtc_f16(wv[it].z);
        const uint32_t a3 = F16W ? wv[it].w : rtc_f16(wv[it].w);
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
            const uint8_t * s = xs + nt * 8 * rtc_stage + 64 * it;
            const uint4 hi = mma::lds128(s), lo = mma::lds128(s + rtc_hi_bytes);
            mma::mma884(d[nt], a0, a1, hi.x, hi.y);
            mma::mma884(d[nt], a2, a3, hi.z, hi.w);
            mma::mma884(d[nt], a0, a1, lo.x, lo.y);
            mma::mma884(d[nt], a2, a3, lo.z, lo.w);
        }
    }
    // the quadpairs' K chunks (an element's copies sit at lane ^ 4 and ^ 8), then half 0 + half 1 in shared memory
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            d[nt][i] += __shfl_xor_sync(0xffffffffu, d[nt][i], 4);
            d[nt][i] += __shfl_xor_sync(0xffffffffu, d[nt][i], 8);
        }
    }
    const int32_t ql = (lane & 3) | ((lane >> 4) << 2); // quadpair 0's lanes: 0 .. 7
    const bool q0 = (lane & 12) == 0;
    if (kh == 1 && q0) {
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                red[((mt * NT + nt) * 8 + i) * 8 + ql] = d[nt][i];
            }
        }
    }
    __syncthreads();
    float * part = J.rtc_part + ks * rtc_cols * rtc_row_slots + 64 * g + 8 * mt;
    if (kh == 0 && q0) {
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t col = 8 * nt + mma::c_col(lane, i);
                if (col < R) {
                    part[col * rtc_row_slots + mma::c_row(lane, i)] = d[nt][i] + red[((mt * NT + nt) * 8 + i) * 8 + ql];
                }
            }
        }
    }
    // the group's last block sums its 8 slices in slice order: the logits (group g < 8) or the gate (group 8)
    __threadfence();
    __syncthreads();
    int32_t last = 0;
    if (tid == 0) {
        last = atomicAdd(J.rtc_cnt + g, 1u) == static_cast<uint32_t>(rtc_slices) - 1 ? 1 : 0;
        if (last != 0) {
            __threadfence();
            J.rtc_cnt[g] = 0u;
        }
    }
    if (__syncthreads_or(last) != 0) {
        const float * src = J.rtc_part + 64 * g;
        const auto slices = [&](int32_t b, int32_t n) {
            float s = __ldcg(src + b * rtc_row_slots + n);
#pragma unroll
            for (int32_t k = 1; k < rtc_slices; ++k) {
                s += __ldcg(src + (k * rtc_cols + b) * rtc_row_slots + n);
            }
            return s;
        };
        if (g < rtc_groups - 1) {
            for (int32_t q = tid; q < R * 64; q += n_threads) {
                const int32_t b = q / 64, n = q - b * 64;
                lm.out[mrow<LR>(b) * route_experts + 64 * g + n] = slices(b, n);
            }
        } else if (tid < R) {
            gm.out[mrow<LR>(tid)] = slices(tid, 0);
        }
    }
    // the router's hand-off, as joint_kernel's
    __threadfence();
    __syncthreads();
    last = 0;
    if (tid == 0) {
        last = atomicAdd(L.route_cnt, 1u) == static_cast<uint32_t>(n_sm) - 1 ? 1 : 0;
        if (last != 0) {
            __threadfence();
            *L.route_cnt = 0u;
        }
    }
    if (__syncthreads_or(last) != 0) {
        if constexpr (LR == lane_rows) {
#pragma unroll 1
            for (int32_t b0 = 0; b0 < R; b0 += n_warps) {
                route_epilogue(lm.out + b0 * route_experts, gm.out + b0, L.ids + b0 * route_used,
                               L.wts + b0 * route_used, L.sg + b0, sm, R - b0);
                __syncwarp();
            }
        } else {  // FMS13: a lane's LR memory rows at a time
#pragma unroll 1
            for (int32_t b0 = 0; b0 < lane_rows * U; b0 += lane_rows) {
                route_epilogue(lm.out + b0 * route_experts, gm.out + b0, L.ids + b0 * route_used,
                               L.wts + b0 * route_used, L.sg + b0, sm, LR);
                __syncwarp();
            }
        }
    }
}

// ---- host ------------------------------------------------------------------------------------------------------
inline bool is_q(fmt f) {
    return f != fmt::bf16 && f != fmt::f32 && f != fmt_q8_0f && f != fmt_f16;
}

inline bool known(fmt f) {
    return static_cast<int32_t>(f) >= 0 && static_cast<int32_t>(f) <= static_cast<int32_t>(fmt_f16);  // TTTS3/QFFL7
}

// the route epilogue's shared memory: a row's e values and candidates for each of B rows
inline size_t route_smem(int32_t rows) {
    return size_t(rows) * route_row_bytes;
}

inline bool has_route(const product_args & a) {
    return a.route.logits >= 0 || a.route.gate >= 0;
}

inline int32_t tile_rows(fmt f) {
    return is_q(f) ? tile_q : tile_bf;
}

inline bool shape_ok(fmt f, int32_t m, int32_t k) {
    if (!known(f) || m <= 0 || k <= 0 || k > max_k) {
        return false;
    }
    if (is_q(f) && m % tile_q != 0) {
        return false;
    }
    return has_tail(f) ? k % 64 == 0 : k % step_k == 0;
}

inline bool aligned(const void * p, size_t a) {
    return p != nullptr && reinterpret_cast<uintptr_t>(p) % a == 0;
}

// the largest launch: K 5,120 staged at B = 4, the IQ3_S grid and the router's rows, within the 48 KB default (no
// opt-in attribute is set). SP2: B = 5 launches stage at most K 3,072 (the eh_proj's K 5,120 runs at B <= 4,
// dense.h); describe rejects a B = 5 launch with a larger K.
constexpr int32_t max_k_b5 = 3072;

inline bool reject(const char * why, int32_t i) {
    fprintf(stderr, "dense::product: %s (matrix %d)\n", why, i);
    return false;
}

// the descriptor of a launch; false (with the reason printed) on anything the contract rejects
inline bool describe(int32_t rows, const product_args & a, launch_desc & L) {
    memset(&L, 0, sizeof(L));
    if (rows < 1 || rows > max_rows) {
        return reject("rows outside 1..5", -1);
    }
    if (a.n_mats < 1 || a.n_mats > max_mats || a.k <= 0 || a.k > max_k) {
        return reject("matrix count or K", -1);
    }
    if (rows == 5 && a.k > max_k_b5) {
        return reject("K above 3,072 at B = 5 (shared memory)", -1);
    }
    int32_t units = 0, n_conv = 0;
    bool any_q = false;
    for (int32_t i = 0; i < a.n_mats; ++i) {
        const mat & m = a.mats[i];
        if (!known(m.f)) {
            fprintf(stderr, "dense::product: format %d is not a dense format of the model\n", static_cast<int>(m.f));
            return false;
        }
        if (!shape_ok(m.f, m.m, a.k)) {
            fprintf(stderr, "dense::product: %s [%d -> %d] is not a supported shape\n", fmt_name(m.f), a.k, m.m);
            return false;
        }
        if (!aligned(m.w, 16)) {
            return reject("weights null or not 16-byte aligned", i);
        }
        const int32_t steps = n_steps(a.k);
        if (m.split < 1 || m.split > max_split || steps % m.split != 0 || (m.split > 1 && a.k % step_k != 0)) {
            return reject("split must divide the K steps, at most 12 parts (and K % 256 == 0 when split)", i);
        }
        const bool glu = m.e == epi::glu_gate || m.e == epi::glu_up;
        if (m.e == epi::conv_silu) {
            if (n_conv++ > 0 || m.m != fn::gdn::n_channel || m.split != 1 || !is_q(m.f) || !aligned(m.out, 16) ||
                m.scale != nullptr || !aligned(a.conv.w, 16) || !aligned(a.conv.hist, 16) || a.conv.cur == nullptr) {
                return reject(
                    "conv_silu: one quantized matrix of 5,120 rows, unsplit, unscaled, with taps, history and "
                    "output 16-byte aligned and the committed slot's word",
                    i);
            }
        } else if (glu) {
            const int32_t p = m.pair;
            if (p < 0 || p >= a.n_mats || p == i || a.mats[p].pair != i || a.mats[p].m != m.m ||
                a.mats[p].split != m.split || a.mats[p].e == m.e || a.mats[p].e == epi::f32 || m.m % 32 != 0 ||
                !is_q(m.f) || !aligned(a.glu_codes, 16) || !aligned(a.glu_scales, 8) || m.scale != nullptr) {
                return reject("glu pair: gate and up with equal M % 32 == 0 and split, glu codes and scales", i);
            }
        } else if (!aligned(m.out, 4) || (m.scale != nullptr && !aligned(m.scale, 4))) {
            return reject("output null or misaligned, or scale misaligned", i);
        }
        any_q = any_q || is_q(m.f);
        mat_desc & d = L.mats[i];
        d.w = m.w;
        d.out = m.out;
        d.scale = m.scale;
        d.m = m.m;
        d.f = static_cast<int32_t>(m.f);
        d.e = static_cast<int32_t>(m.e);
        d.pair = m.pair;
        d.split = m.split;
        d.tiles = (m.m + tile_rows(m.f) - 1) / tile_rows(m.f);
        d.unit_base = units;
        d.steps = steps;
        d.sp = steps / m.split;
        units += d.tiles * m.split;
        L.need_grid |= m.f == fmt::iq3_s ? 1 : 0;
        L.need_kv |= (m.f == fmt::iq4_xs || m.f == fmt::iq4_nl) ? 1 : 0;
    }
    int32_t n_q8f = 0;  // TTTS3 (dense.h fmt_q8_0f): a launch of Q8_0F matrices only, F32 epilogues
    for (int32_t i = 0; i < a.n_mats; ++i) {
        n_q8f += a.mats[i].f == fmt_q8_0f ? 1 : 0;
    }
    for (int32_t i = 0; n_q8f > 0 && i < a.n_mats; ++i) {
        if (n_q8f != a.n_mats || a.mats[i].e != epi::f32 || has_route(a) || a.hmix != nullptr) {
            return reject("Q8_0F: a launch of Q8_0F matrices only, each with the F32 epilogue, no router or X-HMIX", i);
        }
    }
    work_layout wl; // the partials' and counters' offsets (one rule with work_bytes)
    if (!layout_of(a, wl)) {
        return reject("work layout", -1);
    }
    for (int32_t i = 0; i < a.n_mats; ++i) {
        L.mats[i].part_off = std::max(wl.mats[i].part_off, 0);
        L.mats[i].cnt_off = std::max(wl.mats[i].cnt_off, 0);
    }
    bool need_work = wl.part_floats > 0 || wl.cnt_words > 0;
    const int8_t * x_codes = a.x_codes;
    const float * x_scales = a.x_scales;
    const float * x_f32 = a.x_f32;
    if (a.hmix != nullptr) { // X-HMIX: the activations are the slot's regions (xchg.h hmix_layout), K the full row
        using hl = fn::xchg::hmix_layout;
        if (a.k != hl::width || a.x_codes != nullptr || a.x_scales != nullptr || a.x_f32 != nullptr ||
            !aligned(a.hmix, 16) || a.err == nullptr || (a.hmix_peer_half != 0 && a.hmix_peer_half != 1)) {
            return reject("X-HMIX: K 2,560, a 16-byte aligned slot, an error word, the peer's half 0 or 1, and no "
                          "separate activation pointers",
                          -1);
        }
        x_codes = reinterpret_cast<const int8_t *>(a.hmix + hl::code_at); // the slot's int8 codes region
        x_scales = a.hmix + hl::scale_at;
        x_f32 = a.hmix;
    }
    if (any_q && (!aligned(x_codes, 16) || !aligned(x_scales, 8))) {
        return reject("x codes (16-byte) or scales (8-byte) null or misaligned", -1);
    }
    if (has_route(a)) {
        const int32_t li = a.route.logits, gi = a.route.gate;
        const auto route_mat = [&](int32_t i, int32_t m) {
            return i >= 0 && i < a.n_mats &&
                   (a.mats[i].f == fmt::bf16 || a.mats[i].f == fmt::f32 || a.mats[i].f == fmt_f16) &&
                   a.mats[i].m == m && a.mats[i].e == epi::f32 && a.mats[i].scale == nullptr;
        };
        if (!route_mat(li, route_experts) || !route_mat(gi, 1) || li == gi || !aligned(a.mats[li].out, 16) ||
            !aligned(a.route.ids, 4) || !aligned(a.route.wts, 4) || !aligned(a.route.sg, 4)) {
            return reject("router: BF16 or F32 logits [K -> 512] (16-byte aligned) and gate [K -> 1], unscaled, and "
                          "outputs",
                          -1);
        }
        L.route_logits = li;
        L.route_gate = gi;
        L.ids = a.route.ids;
        L.wts = a.route.wts;
        L.sg = a.route.sg;
        need_work = true;
    }
    int32_t any_wide = 0; // a BF16 or F32 matrix: F32 activations
    for (int32_t i = 0; i < a.n_mats; ++i) {
        if (!is_q(a.mats[i].f) && !aligned(x_f32, 16)) {
            return reject("x_f32 null or not 16-byte aligned", i);
        }
        any_wide |= is_q(a.mats[i].f) ? 0 : 1;
    }
    if ((L.need_grid || L.need_kv) && !aligned(a.grids, 16)) {
        return reject("grids null or not 16-byte aligned", -1);
    }
    if (need_work && !aligned(a.work, 16)) {
        return reject("work null or not 16-byte aligned", -1);
    }
    L.n_mats = a.n_mats;
    L.k = a.k;
    L.n_units = units;
    L.need_xq = any_q ? 1 : 0;
    L.xc = x_codes;
    L.xs = reinterpret_cast<const float2 *>(x_scales); // {d, s} pairs, 8-byte aligned (checked)
    L.xf = x_f32;
    L.hmix = a.hmix;
    L.err = a.err;
    L.hmix_peer = a.hmix_peer_half;
    L.need_xf = any_wide;
    L.grids = a.grids;
    L.glu_codes = a.glu_codes;
    L.glu_scales = a.glu_scales;
    L.glu_f32 = a.glu_f32;
    L.part = static_cast<float *>(a.work);
    L.cnt = need_work ? reinterpret_cast<uint32_t *>(static_cast<float *>(a.work) + wl.part_floats) : nullptr;
    L.route_cnt = has_route(a) ? L.cnt + wl.route_cnt : nullptr;
    L.part4 = need_work ? static_cast<float *>(a.work) + wl.part_floats + wl.cnt_words + (has_route(a) ? 1 : 0)
                        : nullptr;
    L.conv_w = n_conv > 0 ? a.conv.w : nullptr;
    L.conv_hist = n_conv > 0 ? a.conv.hist : nullptr;
    L.conv_cur = n_conv > 0 ? a.conv.cur : nullptr;
    return true;
}

static_assert(size_t(4) * max_k * 3 / 2 + iq3s_grid_bytes + size_t(4) * route_row_bytes <= 48 * 1024 &&
                  size_t(max_rows) * max_k_b5 * 3 / 2 + iq3s_grid_bytes + size_t(max_rows) * route_row_bytes <=
                      48 * 1024,
              "the product's dynamic shared memory");

// TTTS6 item 2: each block's step hull over the launch's quantized matrices (the layout's tile size tile_q): unit u
// runs on block u mod 72 (u = gw + 1,152 j, gw = warp 72 + block; describe's units, matrix by matrix in launch order)
// and a unit of part kp reads steps kp sp .. kp sp + sp - 1. Block b's units of a matrix are r = r0 + 72 t from its
// first unit; their parts r mod split repeat within split of them.
inline stage_steps steps_of(const work_layout & l) {
    stage_steps   M;
    int32_t       lo[n_sm], hi[n_sm];
    const int32_t steps = n_steps(l.k);
    for (int32_t b = 0; b < n_sm; ++b) {
        lo[b] = INT32_MAX;
        hi[b] = 0;
    }
    int32_t base = 0;
    for (int32_t mi = 0; mi < l.n_mats; ++mi) {
        const mat_layout & md = l.mats[mi];
        const int32_t      n = md.tiles * md.split, sp = steps / md.split;
        for (int32_t b = 0; md.tile_rows == tile_q && b < n_sm; ++b) {  // BF16 and F32 read the F32 rows instead
            const int32_t r0 = ((b - base) % n_sm + n_sm) % n_sm;
            for (int32_t t = 0; t < md.split && r0 + n_sm * t < n; ++t) {
                const int32_t kp = (r0 + n_sm * t) % md.split;
                lo[b]            = std::min(lo[b], kp * sp);
                hi[b]            = std::max(hi[b], std::min(steps, kp * sp + sp));
            }
        }
        base += n;
    }
    for (int32_t b = 0; b < n_sm; ++b) {
        M.lo[b] = static_cast<uint8_t>(hi[b] > 0 ? lo[b] : 0);
        M.hi[b] = static_cast<uint8_t>(hi[b]);
    }
    M.k       = l.k;
    M.n_units = base;
    return M;
}

static_assert((max_k + step_k - 1) / step_k <= UINT8_MAX, "stage_steps' steps in a byte");

// TTTS6: the instance a launch takes: all, or with a.q8 the Q8_0 set or the Q8_0 and BF16 set; false for a q8 launch
// with another format
inline bool fset_of(const product_args & a, fset & s) {
    s = fset::all;
    if (!a.q8) {
        return true;
    }
    bool bf = false;
    for (int32_t i = 0; i < a.n_mats && i < max_mats; ++i) {
        if (a.mats[i].f == fmt_f16) {
            // QFFL7 7C: router F16 matrices use router_tc_kernel or fset::all; never fail q8 check
            s = fset::all;
            return true;
        }
        if (a.mats[i].f == fmt::bf16) {
            bf = true;
        } else if (a.mats[i].f != fmt::q8_0) {
            return reject("q8: the Q8_0 instance takes Q8_0 and BF16 matrices only", i);
        }
    }
    if (a.steps == nullptr) {
        return reject("q8: the site's staging steps (stage_steps_of) missing", -1);
    }
    s = bf ? fset::q8_bf16 : fset::q8;
    return true;
}

// TTTS6 item 2: a q8 launch's steps name its own shape
inline bool steps_match(const product_args & a, const launch_desc & L) {
    return !a.q8 || (a.steps->k == L.k && a.steps->n_units == L.n_units) ||
           reject("q8: the staging steps are another shape's", -1);
}

template <int B> bool launch(launch_desc & L, fset fs, const stage_steps * M, cudaStream_t st) {
    size_t smem = (L.need_xq ? size_t(B) * L.k * 3 / 2 : 0) + (L.need_grid ? iq3s_grid_bytes : 0);
    L.smem_route = static_cast<int32_t>(smem); // a multiple of 16: K % 32 == 0
    smem += L.route_cnt != nullptr ? route_smem(B) : 0;
    bool w32 = false;
    for (int32_t i = 0; i < L.n_mats; ++i) {
        w32 = w32 || static_cast<fmt>(L.mats[i].f) == fmt::f32;
    }
    if (static_cast<fmt>(L.mats[0].f) == fmt_q8_0f) {  // TTTS3: describe holds such a launch to Q8_0F matrices
        product_q8f_kernel<B><<<n_sm, n_threads, 0, st>>>(L);
    } else if (fs == fset::q8) {                       // TTTS6
        product_fs_kernel<B, fset::q8><<<n_sm, n_threads, smem, st>>>(L, *M);
    } else if (fs == fset::q8_bf16) {
        product_fs_kernel<B, fset::q8_bf16><<<n_sm, n_threads, smem, st>>>(L, *M);
    } else if (w32) {
        product_kernel<B, true><<<n_sm, n_threads, smem, st>>>(L);
    } else {
        product_kernel<B, false><<<n_sm, n_threads, smem, st>>>(L);
    }
    return cudaGetLastError() == cudaSuccess;
}



// the integer and BF16 forms (no dense_f16) run at U <= 4 only (F16P2: 5 .. 8 lanes need the FP16 step)
constexpr int32_t max_lanes_int = 4;
static_assert(size_t(lane_rows * max_lanes_int) * max_k_b5 * 3 / 2 + iq3s_grid_bytes <= 96 * 1024 &&
                  size_t(n_warps) * route_row_bytes <= 96 * 1024,
              "the joint product's dynamic shared memory (the V100's 96 KB opt-in)");

// the joint launch's dynamic shared memory: the staged activations (F16P1: the FP16 step's pre-scaled B, 2 bytes a
// value; otherwise the codes and their meta, 1.5), the IQ3_S grid, the conv scratch, the route epilogue
template <int U, int LR, bool F16> size_t joint_smem_bytes(const joint_desc & J) {
    constexpr int32_t   R = LR * U;
    const launch_desc & L = J.L;
    size_t smem = (L.need_xq ? (F16 ? size_t(R) * L.k * 2 : size_t(R) * L.k * 3 / 2) : 0) +
                  (L.need_grid ? iq3s_grid_bytes : 0);
    // run_q_joint's conv scratch (the integer step, FMS3 item 1, at up to 10 rows without F16, needs none)
    smem += (F16 || R > 10) && L.conv_w != nullptr ? size_t(n_warps) * tile_q * R * sizeof(float) : 0;
    return L.route_cnt != nullptr ? std::max(smem, route_smem(R)) : smem;
}

// F16P2: the route epilogue's rows in shared memory at once (blocks of n_warps rows; a lane's LR at LR < 5)
template <int U, int LR> size_t route_smem_joint() {
    return route_smem(LR == lane_rows ? std::min(LR * U, n_warps) : LR);
}

// F16P2: the most K steps one block's quantized units read in one round of joint_f16_kernel's walk (its slice of the
// round's units, kp-major within a matrix): the passes it needs
inline int32_t f16_max_union(const launch_desc & L) {
    int32_t worst = 0;
    for (int32_t r0 = 0; r0 < L.n_units; r0 += n_grid_warps) {
        const int32_t nr = std::min(n_grid_warps, L.n_units - r0);
        for (int32_t b = 0; b < n_sm; ++b) {
            int32_t lo = INT32_MAX, hi = 0;
            for (int32_t i = nr * b / n_sm; i < nr * (b + 1) / n_sm; ++i) {
                const int32_t u = r0 + i;
                int32_t mi = 0;
                for (int32_t k = 1; k < L.n_mats; ++k) {
                    mi = u >= L.mats[k].unit_base ? k : mi;
                }
                const mat_desc & md = L.mats[mi];
                if (!is_q(static_cast<fmt>(md.f))) {
                    continue;
                }
                const int32_t kp = (u - md.unit_base) / md.tiles;
                lo = std::min(lo, kp * md.sp);
                hi = std::max(hi, std::min(kp * md.sp + md.sp, md.steps));
            }
            worst = hi > lo ? std::max(worst, hi - lo) : worst;
        }
    }
    return worst;
}

// F16P2: joint_f16_kernel's staging plan and dynamic shared memory: [the staged rows, 2 bytes a value][the IQ3_S
// grid][the conv scratch], the route epilogue's rows over them. A round whose units' steps fit the 32 KB carveout step
// stages them in one pass; else a K that fits the 96 KB opt-in is staged once; else passes of the most steps that fit.
// st_smem: the kernel's static shared memory, which both limits include (Volta: dynamic at most 96 KB less it).
// SIZE_MAX when nothing fits (0 is a plan: nothing staged, as for BF16 matrices only).
template <int U, int LR> size_t f16_plan(joint_desc & J, size_t st_smem) {
    constexpr int32_t R = LR * U;
    const launch_desc & L = J.L;
    const size_t fixed = (L.need_grid ? iq3s_grid_bytes : 0) +
                         (L.conv_w != nullptr ? size_t(n_warps) * tile_q * R * sizeof(float) : 0);
    const size_t route = L.route_cnt != nullptr ? route_smem_joint<U, LR>() : 0;
    J.f16_kc = 1;
    J.f16_once = 1;
    if (!L.need_xq) {
        return std::max(fixed, route);
    }
    const size_t row_step = size_t(R) * step_k * 2; // a step of every row
    const int32_t mu = f16_max_union(L);
    const size_t carve = 32 * 1024 - st_smem, most = 96 * 1024 - st_smem;
    const auto fit = [&](size_t cap) { return cap > fixed ? static_cast<int32_t>((cap - fixed) / row_step) : 0; };
    if (mu >= 1 && mu <= fit(carve)) {
        J.f16_kc = mu;
        J.f16_once = 0;
        return std::max(fixed + size_t(mu) * row_step, route);
    }
    if (size_t(R) * L.k * 2 + fixed <= most) {
        return std::max(size_t(R) * L.k * 2 + fixed, route);
    }
    const int32_t kc = std::min(std::max(mu, 1), fit(most));
    if (kc < 1) {
        return SIZE_MAX;
    }
    J.f16_kc = kc;
    J.f16_once = 0;
    return std::max(fixed + size_t(kc) * row_step, route);
}

template <int U, int LR, fset S> bool launch_joint_f16_k(joint_desc J, cudaStream_t st) {
    // the kernel's static shared memory, read once (the same on every sm_70 card)
    static const size_t st_smem = [] {
        cudaFuncAttributes a = {};
        return cudaFuncGetAttributes(&a, joint_f16_kernel<U, LR, S>) == cudaSuccess ? a.sharedSizeBytes : size_t(1024);
    }();
    const size_t smem = f16_plan<U, LR>(J, st_smem);
    if (smem == SIZE_MAX || smem + st_smem > 96 * 1024) {
        return reject("joint: the FP16 staging past 96 KB", -1);
    }
    // the opt-in from 48 KB of static and dynamic together (K = 3072 at R = 8 stages 48 KB exactly)
    if (smem + st_smem > 48 * 1024 &&
        cudaFuncSetAttribute(joint_f16_kernel<U, LR, S>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem)) != cudaSuccess) {
        (void) cudaGetLastError();  // not left for the next launch's check
        return false;
    }
    joint_f16_kernel<U, LR, S><<<n_sm, n_threads, smem, st>>>(J);
    return cudaGetLastError() == cudaSuccess;
}

template <int U, int LR> bool launch_joint_f16(const joint_desc & J, fset fs, cudaStream_t st) {
    switch (fs) {
        case fset::q8:
            return launch_joint_f16_k<U, LR, fset::q8>(J, st);
        case fset::q8_bf16:
            return launch_joint_f16_k<U, LR, fset::q8_bf16>(J, st);
        default:
            return launch_joint_f16_k<U, LR, fset::all>(J, st);
    }
}

template <int U, int LR, bool F16, fset S>
bool launch_joint_k(const joint_desc & J, const stage_steps * M, cudaStream_t st) {
    const size_t smem = joint_smem_bytes<U, LR, F16>(J);
    if (smem > 96 * 1024) {
        return reject("joint: dynamic shared memory past 96 KB", -1);
    }
    if constexpr (S == fset::all) {
        if (smem > 48 * 1024 &&
            cudaFuncSetAttribute(joint_kernel<U, LR, F16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)) != cudaSuccess) {
            return false;
        }
        joint_kernel<U, LR, F16><<<n_sm, n_threads, smem, st>>>(J);
    } else {  // TTTS6
        if (smem > 48 * 1024 &&
            cudaFuncSetAttribute(joint_fs_kernel<U, LR, F16, S>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)) != cudaSuccess) {
            return false;
        }
        joint_fs_kernel<U, LR, F16, S><<<n_sm, n_threads, smem, st>>>(J, *M);
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int U, int LR, bool F16>
bool launch_joint_fs(const joint_desc & J, fset fs, const stage_steps * M, cudaStream_t st) {
    switch (fs) {
        case fset::q8:
            return launch_joint_k<U, LR, F16, fset::q8>(J, M, st);
        case fset::q8_bf16:
            return launch_joint_k<U, LR, F16, fset::q8_bf16>(J, M, st);
        default:
            return launch_joint_k<U, LR, F16, fset::all>(J, M, st);
    }
}

// FMS6/FMS13: f16 takes the FP16 step keyed on the rows. F16P1 (QFFL5 5B, QFFL7 7B.1): at 8 rows or more (one lane
// stays on the integer step), with its pre-scaled staging. F16P2: the FP16 step is joint_f16_kernel's K-chunked
// staging at every K (F16P1's fallback past the 96 KB opt-in at K = 2,560 x 20 rows and K = 3,072 x 16 is gone); 5 .. 8
// lanes need it for quantized matrices (the integer step's staging does not fit), and a launch with none (no staged
// activations) runs its wide units there too
template <int U, int LR>
bool launch_joint(const joint_desc & J, bool f16, fset fs, const stage_steps * M, cudaStream_t st) {
    if constexpr (U * LR >= 8) {
        if (f16) {
            return launch_joint_f16<U, LR>(J, fs, st);
        }
    }
    if constexpr (U <= max_lanes_int) {
        return launch_joint_fs<U, LR, false>(J, fs, M, st);
    } else {
        if (!J.L.need_xq) {
            return launch_joint_f16<U, LR>(J, fs, st);
        }
        return reject("joint: 5 .. 8 lanes of quantized matrices need the FP16 step (joint_dense_f16)", -1);
    }
}

// FMS5: the staging, the halves' reduction and, after them, the route epilogue's rows
template <int U, int LR> bool launch_router_tc(const joint_desc & J, cudaStream_t st) {
    constexpr int32_t R = LR * U, NT = (R + 7) / 8;
    const size_t smem =
        std::max(size_t(NT) * 8 * rtc_stage + size_t(8) * NT * 64 * sizeof(float), route_smem_joint<U, LR>());
    static_assert(size_t(rtc_cols) * rtc_stage + size_t(8) * (rtc_cols / 8) * 64 * sizeof(float) <= 96 * 1024,
                  "the tensor-core router's shared memory");
    // F16P1 (QFFL7 7C): the routers converted to FP16 at load are read as they are; BF16 keeps the in-register rounding
    if (static_cast<fmt>(J.L.mats[J.L.route_logits].f) == fmt_f16) {
        if (smem > 48 * 1024 &&
            cudaFuncSetAttribute(router_tc_kernel<U, LR, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)) != cudaSuccess) {
            return false;
        }
        router_tc_kernel<U, LR, true><<<n_sm, n_threads, smem, st>>>(J);
    } else {
        if (smem > 48 * 1024 &&
            cudaFuncSetAttribute(router_tc_kernel<U, LR, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)) != cudaSuccess) {
            return false;
        }
        router_tc_kernel<U, LR, false><<<n_sm, n_threads, smem, st>>>(J);
    }
    return cudaGetLastError() == cudaSuccess;
}

// FMS13: the launches at U lanes of LR rows
template <int U>
bool launch_joint_u(const joint_desc &  J,
                    int32_t             rows,
                    bool                router_tc,
                    bool                f16,
                    fset                fs,
                    const stage_steps * M,
                    cudaStream_t        st) {
    switch (rows) {
        case 2:
            return router_tc ? launch_router_tc<U, 2>(J, st) : launch_joint<U, 2>(J, f16, fs, M, st);
        case 3:
            return router_tc ? launch_router_tc<U, 3>(J, st) : launch_joint<U, 3>(J, f16, fs, M, st);
        case 4:
            return router_tc ? launch_router_tc<U, 4>(J, st) : launch_joint<U, 4>(J, f16, fs, M, st);
        default:
            return router_tc ? launch_router_tc<U, lane_rows>(J, st) : launch_joint<U, lane_rows>(J, f16, fs, M, st);
    }
}

// TTTS3: the Q8_0F launch at U lanes of LR rows
template <int U> bool launch_joint_q8f_u(const joint_desc & J, int32_t rows, cudaStream_t st) {
    switch (rows) {
        case 2:
            joint_q8f_kernel<U, 2><<<n_sm, n_threads, 0, st>>>(J);
            break;
        case 3:
            joint_q8f_kernel<U, 3><<<n_sm, n_threads, 0, st>>>(J);
            break;
        case 4:
            joint_q8f_kernel<U, 4><<<n_sm, n_threads, 0, st>>>(J);
            break;
        default:
            joint_q8f_kernel<U, lane_rows><<<n_sm, n_threads, 0, st>>>(J);
            break;
    }
    return cudaGetLastError() == cudaSuccess;
}


#ifndef FN_DENSE_JOINT_U_TU
#define FN_DENSE_EXTERN_U(U)                                                                                        \
    extern template bool launch_joint_u<U>(const joint_desc &, int32_t, bool, bool, fset, const stage_steps *,       \
                                           cudaStream_t);                                                            \
    extern template bool launch_joint_q8f_u<U>(const joint_desc &, int32_t, cudaStream_t);
FN_DENSE_EXTERN_U(2)
FN_DENSE_EXTERN_U(3)
FN_DENSE_EXTERN_U(4)
FN_DENSE_EXTERN_U(5)
FN_DENSE_EXTERN_U(6)
FN_DENSE_EXTERN_U(7)
FN_DENSE_EXTERN_U(8)
#undef FN_DENSE_EXTERN_U
#endif

}  // namespace fn::dense::detail
