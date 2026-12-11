#include "fn/kernels/hc/hc.h"

#include "fn/kernels/act/act_device.cuh"
#include "fn/model/shapes.h"
#include "fn/xchg/xchg.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// F16P1: the HC sublayer's down and up phases on the FP16 tensor cores (hc.h "F16P1"), adapted from QFFL7 7A
// (FP16 tensor-core HC kernel) adapted to FNFL's shapes.
//
// Contract (hc_down_f16_kernel, hc_up_f16_kernel):
//   shapes:  hc.h's (F = 1,280 own features, 320 down rows, 4 inject rows, 40 runs a card); U = 1 .. 8 lanes of LR =
//            1 .. 5 rows (U > 1: LR >= 2), R = U LR <= 40 rows a launch (F16P2; 20 before); anything else is refused
//            on the host.
//   down:    grid (11, 4) (head: (10, 4)): block (g, s) owns rows 32 g .. 32 g + 31 of stream s (block 10 the 4 inject
//            rows), 16 warps = 4 m-tiles of 8 rows x 4 K-slices. Every warp stages one row (two at R > 16, three at
//            R > 32): x = fmaf (hpost, hx, hres) (written out by g = 0, with v), y = gamma x, scaled by 2^e (e from the
//            row's max |y|, so it lands in [2^14, 2^15)) and rounded to FP16; the halves 0 .. 639 and 640 .. 1279 take
//            turns in shared memory (the second held packed in registers), so the shared memory is R x 1,280 bytes
//            (25.6 KB at R = 20, 30.7 KB at R = 24: under the 32 KB carveout step through 8 lanes at d = 2; F16P2:
//            past it from R = 26, d >= 3 at 6 .. 8 lanes, 51.2 KB at R = 40, dynamic past 48 KB). F16P2 kept the
//            halves rather than QFFL11's quarters: a quarter staging holds three quarters of each of a warp's rows in
//            registers (or reads the activations again from L2), and at R = 40 (three rows a warp) that does not fit
//            beside the accumulators. A is the FP16 weight rows, B the staged rows; F32 sums, the quadpairs then the
//            K-slices summed in a fixed order, times 2^-e, sent as down2 sends (put_hc_rows).
//   up:      grid 40 (one block a run of 32 features, all R rows: a single wave, weights read once, no counters or
//            fences): one warp a row polls X-HC, forms 1/rms, low = SiLU(z) (z as hc.h), scaled by 2^e into FP16 in
//            shared memory; 16 warps x 8 weight rows (feature c, stream s) x K = 320 on the tensor cores; gate =
//            sigmoid(acc 2^-e); mixed as hc.h; both forms of mixed into both cards' X-HMIX slots (quantize_run8).
//            Inject (normal mode) by block 39 as hc.h's equation in F32.
//   numerics: weights IEEE FP16 (converted at load, loader.cpp; |w| <= 65504, values below 2^-14 subnormal), the
//            activations of both products FP16 after a power-of-two range scale, products exact in F32, F32
//            accumulation (mma.sync m8n8k4 f32.f16.f16.f32); everything else F32 as hc.h's (precise expf, sqrtf and
//            divisions, no fast math). Fixed reduction orders, no atomics: runs are bitwise repeatable, and each
//            lane's outputs do not depend on the other lanes. Reference: hc2-test's FP64 equations on the same
//            weights (hcf16-test); bound max |err| / max |ref| <= 2e-3 a row for mixed, inject and the moments, set
//            from two FP16 roundings in series (2 x 2^-11 a value, with margin), 1e-6 for x.
//   budget:  512 threads, __launch_bounds__(512, 1): up to 128 registers; ptxas reports in the F16P1 and F16P2
//            Results (0 spills).
//   floor:   down 3,317,760 weight bytes a card (head 3,276,800), up 3,276,800; estimated, not measured here.
//   evidence: QFFL7 7A (the method, on Qwen4-35B shapes); F16P1 (this port); F16P2 (8 lanes).

namespace fn::hc {
namespace {

constexpr int32_t n_stream   = 4;
constexpr int32_t hc_slot_u4 = fn::xchg::slot_words(fn::xchg::msg::hc) / 4;
constexpr int32_t max_r      = fn::xchg::max_lanes * max_rows; // 40 rows a launch (F16P2)

// down: 32 rows a block (4 m-tiles x 4 K-slices of 16 warps), K in two halves of 640
constexpr int32_t dn_threads  = 512;
constexpr int32_t dn_warps    = dn_threads / 32;
constexpr int32_t dn_rows     = 32;
constexpr int32_t dn_ks       = 4;
constexpr int32_t dn_half     = n_own / 2;                          // 640
constexpr int32_t dn_slice    = dn_half / dn_ks;                    // 160 a K-slice a half
constexpr int32_t dn_it       = dn_slice / 32;                      // 5 steps of 32 a half
constexpr int32_t dn_f4       = n_own / 4 / 32;                     // 10 float4 a lane a row
constexpr int32_t dn_f4_half  = dn_f4 / 2;                          // 5
constexpr int32_t dn_blk      = (n_rows_down + dn_rows - 1) / dn_rows; // 11
constexpr int32_t dn_blk_head = n_down / dn_rows;                   // 10

// up: one block a run, 16 warps x 8 weight rows, K = 320
constexpr int32_t up_threads = 512;
constexpr int32_t up_warps   = up_threads / 32;
constexpr int32_t up_lo4     = n_down / 4;        // 80 float4 of low a row
constexpr int32_t up_t       = (up_lo4 + 31) / 32; // 3 a lane
constexpr int32_t up_it      = n_down / 32;       // 10 steps of 32

static_assert(n_own == 1280 && n_down == 320 && n_inject == 4 && n_rows_down == 324 && n_runs_card == 40,
              "hc_f16 is sized for FNFL's HC shapes");
static_assert(fn::n_hc == n_stream && 2 * n_own == fn::n_embd, "HC stream/embedding shapes");
static_assert(n_down % dn_rows == 0 && dn_rows == 32, "no down block straddles the down and inject rows (put_hc_rows)");
static_assert(dn_ks * (dn_warps / dn_ks) == dn_warps && (dn_warps / dn_ks) * 8 == dn_rows, "4 m-tiles x 4 K-slices");
static_assert(dn_slice % 32 == 0 && dn_f4 % 2 == 0 && (dn_half / 4) % 16 == 0 && up_lo4 % 16 == 0,
              "the swizzle's groups of 16 (swz_u2) tile each staged row");
static_assert(n_own / n_runs_card == 32 && up_warps * 8 == 32 * n_stream,
              "an up block's 128 weight rows are its run's 32 features x 4 streams");
static_assert(max_r <= 3 * dn_warps, "a down warp stages at most three rows");

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
                 "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// the accumulator element i's row (A's row: a weight row) and column (B's: a staged row) in quadpair 0's lanes
__device__ __forceinline__ int32_t c_row(int32_t lane, int32_t i) {
    return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}

__device__ __forceinline__ int32_t c_col(int32_t lane, int32_t i) {
    return (i & 1) | (lane & 2) | (i & 4);
}

// a staged row's 8-byte groups, swizzled by the row so a quadpair's B loads hit distinct banks (rows are a multiple of
// 128 bytes apart); a bijection on each aligned group of 16
__device__ __forceinline__ int32_t swz_u2(int32_t b, int32_t idx) {
    return idx ^ ((b & 3) << 2);
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h); // reinterpret: half2 is the word's two halves
}

__device__ __forceinline__ uint2 pack_h4(float4 v, float sc) {
    return make_uint2(pack_h2(v.x * sc, v.y * sc), pack_h2(v.z * sc, v.w * sc));
}

// the power-of-two exponent e that puts mx * 2^e in [2^14, 2^15) (0 for zero, subnormal, Inf or NaN), clamped
__device__ __forceinline__ int32_t range_exp(float mx) {
    const uint32_t u  = __float_as_uint(mx);
    const uint32_t eb = (u >> 23) & 0xffu;
    if (eb == 0u || eb == 0xffu) {
        return 0;
    }
    const int32_t e = 141 - static_cast<int32_t>(eb);
    return e < -112 ? -112 : (e > 112 ? 112 : e);
}

__device__ __forceinline__ float pow2_f(int32_t e) {
    return __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

__device__ __forceinline__ float sigmoid(float z) {
    return 1.0f / (1.0f + expf(-z));
}

__device__ __forceinline__ float4 as_f4(uint4 v) {
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}

// both cards' sum in card order (card 0's term first), so both cards form identical values
__device__ __forceinline__ float4 card_sum(int32_t card, float4 own, float4 peer) {
    return card == 0 ? make_float4(own.x + peer.x, own.y + peer.y, own.z + peer.z, own.w + peer.w) :
                       make_float4(peer.x + own.x, peer.y + own.y, peer.z + own.z, peer.w + own.w);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int32_t d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int32_t d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    return v;
}

__device__ __forceinline__ float amax4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// the A fragments of one m8n8k4 step: the lane's quadpair qp takes K group (4 values) qp (first) or 4 + qp (second)
// of the warp's 32-value step; the 8-value load w of lane 4 m + t holds row m's values 8 t .. 8 t + 7
struct a_frag {
    int32_t qp, ra, src0, src1;
    bool    hi;
};

__device__ __forceinline__ a_frag a_frag_of(int32_t lane) {
    a_frag f;
    f.qp   = (lane >> 2) & 3;
    f.ra   = (lane & 3) | ((lane >> 2) & 4);
    f.src0 = (f.ra << 2) | (f.qp >> 1);
    f.src1 = (f.ra << 2) | 2 | (f.qp >> 1);
    f.hi   = (f.qp & 1) != 0;
    return f;
}

// one 32-value step: two m8n8k4 products per n-tile, B from the staged rows st (stride n4 groups of 4 values)
template <int32_t NT>
__device__ __forceinline__ void step32(float (&acc)[NT][8], const a_frag & f, uint4 w, const uint2 * st, int32_t n4,
                                       int32_t idx0, int32_t rows) {
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
        const int32_t  src = h == 0 ? f.src0 : f.src1;
        const uint32_t ax  = __shfl_sync(0xffffffffu, w.x, src);
        const uint32_t ay  = __shfl_sync(0xffffffffu, w.y, src);
        const uint32_t az  = __shfl_sync(0xffffffffu, w.z, src);
        const uint32_t aw  = __shfl_sync(0xffffffffu, w.w, src);
        const uint32_t a0  = f.hi ? az : ax;
        const uint32_t a1  = f.hi ? aw : ay;
        const int32_t  idx = idx0 + 4 * h;
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
            const int32_t br = 8 * nt + f.ra;
            const int32_t bi = br < rows ? br : 0; // a padding column reads row 0; its sums are never used
            const uint2   bv = st[bi * n4 + swz_u2(bi, idx)];
            mma884(acc[nt], a0, a1, bv.x, bv.y);
        }
    }
}

// the quadpairs' partial sums of each accumulator, summed into quadpair 0's lanes (xor 4, then 8)
template <int32_t NT> __device__ __forceinline__ void sum_quadpairs(float (&acc)[NT][8]) {
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 4);
            acc[nt][i] += __shfl_xor_sync(0xffffffffu, acc[nt][i], 8);
        }
    }
}

struct down_lane {
    const float * hres;
    const float * hx;
    const float * hpost;
    float *       x;
    float *       mom;
    float *       hc_peer;
    float *       hc_reset;
    float *       hmix_reset;
};

template <int32_t U> struct down_f16_param {
    const uint16_t * w_down;
    const float *    gamma;
    down_lane        l[U];
};

// lane u's arguments (u is warp-uniform; the parameter bank is not indexed dynamically)
template <int32_t U> __device__ __forceinline__ down_lane select_down_lane(const down_f16_param<U> & p, int32_t u) {
    down_lane r = p.l[0];
#pragma unroll
    for (int32_t k = 1; k < U; ++k) {
        if (u == k) {
            r = p.l[k];
        }
    }
    return r;
}

struct up_lane {
    const float * mom_own;
    const float * hc_ring;
    const float * x;
    float *       inject;
    float *       hmix_own;
    float *       hmix_peer;
    uint32_t *    err;
};

template <int32_t U> struct up_f16_param {
    const uint16_t * w_up;
    const float *    gamma;
    int32_t          card;
    up_lane          l[U];
};

template <int32_t U> __device__ __forceinline__ up_lane select_up_lane(const up_f16_param<U> & p, int32_t u) {
    up_lane r = p.l[0];
#pragma unroll
    for (int32_t k = 1; k < U; ++k) {
        if (u == k) {
            r = p.l[k];
        }
    }
    return r;
}

// ---- the down phase ---------------------------------------------------------------------------------------------
template <int32_t U, int32_t LR, bool H>
__global__ void __launch_bounds__(dn_threads, 1) hc_down_f16_kernel(const down_f16_param<U> p) {
    constexpr int32_t R             = U * LR;
    constexpr int32_t NT            = (R + 7) / 8;
    constexpr int32_t n_rows_stream = H ? n_down : n_rows_down;
    constexpr int32_t mom_w         = H ? n_mom_head : n_mom;
    constexpr int32_t n_blk         = H ? dn_blk_head : dn_blk;
    constexpr int32_t n_pass        = (R + dn_warps - 1) / dn_warps;
    constexpr int32_t n4            = dn_half / 4;

    union smem_t {
        uint2 x16[R][n4]; // the staged rows' current half, FP16
        float kred[dn_rows / 8][dn_ks][8][R];
    };
    // F16P2: static up to 48 KB (R <= 37), else dynamic (R = 40: 51,200 bytes, launch_down's opt-in)
    constexpr bool dyn = sizeof(smem_t) > 48 * 1024;
    static_assert(sizeof(smem_t) <= 96 * 1024, "the down's shared memory");
    __shared__ alignas(16) uint8_t sm_static[dyn ? 16 : sizeof(smem_t)];
    extern __shared__ uint4        sm_dyn[];
    smem_t & sm = *reinterpret_cast<smem_t *>(dyn ? reinterpret_cast<uint8_t *>(sm_dyn) : sm_static);

    const int32_t g    = static_cast<int32_t>(blockIdx.x);
    const int32_t s    = static_cast<int32_t>(blockIdx.y);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    // the warp's weight stream first (it does not depend on the staging): two steps in flight
    const int32_t m_tile   = warp / dn_ks;
    const int32_t k_slice  = warp % dn_ks;
    const int32_t row_base = g * dn_rows + m_tile * 8;
    const bool    active   = row_base < n_rows_stream; // block 10's m-tiles past the 4 inject rows idle
    const int32_t w_row    = min(row_base + (lane >> 2), n_rows_stream - 1);
    const uint4 * wp       = reinterpret_cast<const uint4 *>(p.w_down + (int64_t(s) * n_rows_stream + w_row) * n_own +
                                                              k_slice * dn_slice + ((lane & 3) << 3));
    const auto    w_at     = [&](int32_t t) { return wp + (dn_half * (t / dn_it) + 32 * (t % dn_it)) / 8; };
    uint4         w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0;
    if (active) {
        w0 = __ldcs(w_at(0));
        w1 = __ldcs(w_at(1));
    }

    // the previous sublayer's X-HC and X-HMIX slots of every lane, reset across the grid (F16P2: a thread takes
    // words gtid, gtid + the grid's threads, ...; at U <= 4 the grid covers them, one word a thread as before)
    constexpr int32_t n_thr = n_blk * n_stream * dn_threads;
    const int32_t     gtid  = (s * n_blk + g) * dn_threads + tid;
#pragma unroll
    for (int32_t u = 0; u < U; ++u) {
        if (p.l[u].hc_reset != nullptr) {
            for (int32_t i = gtid - u * hc_slot_u4; i < hc_slot_u4; i += n_thr) {
                if (i >= 0) {
                    fn::xchg::reset4(reinterpret_cast<uint4 *>(p.l[u].hc_reset) + i);
                }
            }
        }
        if (p.l[u].hmix_reset != nullptr) {
            for (int32_t i = gtid - u * fn::xchg::hmix_slot_u4; i < fn::xchg::hmix_slot_u4; i += n_thr) {
                if (i >= 0) {
                    fn::xchg::hmix_reset_slot(p.l[u].hmix_reset, i);
                }
            }
        }
    }

    // staging: warp w stages rows w and w + 16; the first half into shared memory, the second held packed
    float inv_sc[n_pass];
    uint2 hold[n_pass][dn_f4_half];
#pragma unroll
    for (int32_t pass = 0; pass < n_pass; ++pass) {
        inv_sc[pass] = 1.0f;
        const int32_t b = pass * dn_warps + warp;
        if (b >= R) {
            continue;
        }
        const int32_t   u  = b / LR;
        const int32_t   rb = b - u * LR;
        const down_lane dl = select_down_lane(p, u);
        const float     hp = __ldg(dl.hpost + rb * 4 + s);
        const float4 *  gp = reinterpret_cast<const float4 *>(p.gamma + s * n_own);
        const float4 *  rp = reinterpret_cast<const float4 *>(dl.hres + (rb * 4 + s) * n_own);
        const float4 *  xp = reinterpret_cast<const float4 *>(dl.hx + rb * n_own);
        float4 *        xd = reinterpret_cast<float4 *>(dl.x + (rb * 4 + s) * n_own);
        float4          y4[dn_f4];
        float           sq = 0.0f;
        float           am = 0.0f;
#pragma unroll
        for (int32_t k = 0; k < dn_f4; ++k) {
            const int32_t f4 = k * 32 + lane;
            const float4  g4 = __ldg(gp + f4);
            const float4  hr = __ldg(rp + f4);
            const float4  hx = __ldg(xp + f4);
            const float4  x4 =
                make_float4(fmaf(hp, hx.x, hr.x), fmaf(hp, hx.y, hr.y), fmaf(hp, hx.z, hr.z), fmaf(hp, hx.w, hr.w));
            if (g == 0) {
                xd[f4] = x4;
            }
            sq    = fmaf(x4.w, x4.w, fmaf(x4.z, x4.z, fmaf(x4.y, x4.y, fmaf(x4.x, x4.x, sq))));
            y4[k] = make_float4(g4.x * x4.x, g4.y * x4.y, g4.z * x4.z, g4.w * x4.w);
            am    = fmaxf(am, amax4(y4[k]));
        }
        sq = warp_sum(sq);
        if (g == 0 && lane == 0) {
            const uint32_t bits                                      = fn::xchg::canonical(sq);
            reinterpret_cast<uint32_t *>(dl.mom)[rb * mom_w + s]     = bits;
            reinterpret_cast<uint32_t *>(dl.hc_peer)[rb * mom_w + s] = bits;
        }
        const int32_t e  = range_exp(warp_max(am));
        const float   sc = pow2_f(e);
        inv_sc[pass]     = pow2_f(-e);
#pragma unroll
        for (int32_t k = 0; k < dn_f4_half; ++k) {
            sm.x16[b][swz_u2(b, k * 32 + lane)] = pack_h4(y4[k], sc);
            hold[pass][k]                       = pack_h4(y4[dn_f4_half + k], sc);
        }
    }
    __syncthreads();

    // the products: m-tile m_tile's 8 rows x the K-slice's 160 values of each half, on the tensor cores
    float acc[NT][8];
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[nt][i] = 0.0f;
        }
    }
    const a_frag f = a_frag_of(lane);
#pragma unroll
    for (int32_t t = 0; t < 2 * dn_it; ++t) {
        if (t == dn_it) { // the second half replaces the first
            __syncthreads();
#pragma unroll
            for (int32_t pass = 0; pass < n_pass; ++pass) {
                const int32_t b = pass * dn_warps + warp;
                if (b < R) {
#pragma unroll
                    for (int32_t k = 0; k < dn_f4_half; ++k) {
                        sm.x16[b][swz_u2(b, k * 32 + lane)] = hold[pass][k];
                    }
                }
            }
            __syncthreads();
        }
        if (active) {
            const uint4 wcur = w0;
            if (t + 2 < 2 * dn_it) {
                w0 = w1;
                w1 = __ldcs(w_at(t + 2));
            } else {
                w0 = w1;
            }
            const int32_t idx0 = (k_slice * dn_slice + 32 * (t % dn_it)) / 4 + f.qp;
            step32<NT>(acc, f, wcur, &sm.x16[0][0], n4, idx0, R);
        }
    }
    if (active) {
        sum_quadpairs<NT>(acc);
    }

    // the K-slices' sums through shared memory, then the rows sent as down2 sends them
    __syncthreads();
    if (active && (lane & 12) == 0) {
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t b = 8 * nt + c_col(lane, i);
                if (b < R) {
                    sm.kred[m_tile][k_slice][c_row(lane, i)][b] = acc[nt][i];
                }
            }
        }
    }
    __syncthreads();

    const int32_t j0 = g * dn_rows;
    const int32_t nj = min(dn_rows, n_rows_stream - j0);
    const int32_t mt = (lane < nj ? lane : 0) >> 3;
    const int32_t rm = (lane < nj ? lane : 0) & 7;
#pragma unroll
    for (int32_t pass = 0; pass < n_pass; ++pass) {
        const int32_t b = pass * dn_warps + warp;
        if (b >= R) {
            continue;
        }
        float v = 0.0f;
        if (lane < nj) {
            v = ((sm.kred[mt][0][rm][b] + sm.kred[mt][1][rm][b]) + (sm.kred[mt][2][rm][b] + sm.kred[mt][3][rm][b])) *
                inv_sc[pass];
        }
        const int32_t   u    = b / LR;
        const int32_t   rb   = b - u * LR;
        const down_lane dl   = select_down_lane(p, u);
        uint32_t *      own  = reinterpret_cast<uint32_t *>(dl.mom) + rb * mom_w;
        uint32_t *      peer = reinterpret_cast<uint32_t *>(dl.hc_peer) + rb * mom_w;
        fn::xchg::put_hc_rows(own, peer, s, j0, nj, fn::xchg::canonical(v));
    }
}

// ---- the up phase -----------------------------------------------------------------------------------------------
template <int32_t U, int32_t LR, bool H>
__global__ void __launch_bounds__(up_threads, 1) hc_up_f16_kernel(const up_f16_param<U> p) {
    constexpr int32_t R      = U * LR;
    constexpr int32_t NT     = (R + 7) / 8;
    constexpr int32_t mom_w  = H ? n_mom_head : n_mom;
    constexpr int32_t n_pass = (R + up_warps - 1) / up_warps;
    using hl                 = fn::xchg::hmix_layout;

    __shared__ alignas(16) union {
        uint2 low16[R][up_lo4];
        float gate[R][4][32];
    } sm;
    __shared__ alignas(16) float sm_mix[R][32];
    __shared__ alignas(16) float sm_rinv[R][4];
    __shared__ float             sm_inv[R];

    const int32_t blk  = static_cast<int32_t>(blockIdx.x); // the run: features 32 blk .. 32 blk + 31
    const int32_t c0   = blk * 32;
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    // the first two weight steps in flight before the polls, so they overlap the wait for the peer
    const int32_t w_row = blk * 128 + warp * 8 + (lane >> 2);
    const uint4 * wp    = reinterpret_cast<const uint4 *>(p.w_up + int64_t(w_row) * n_down + ((lane & 3) << 3));
    uint4         w0    = __ldcs(wp);
    uint4         w1    = __ldcs(wp + 4);

    // one warp a row: the moments of both cards, 1/rms, low = SiLU(z), range-scaled into FP16
#pragma unroll
    for (int32_t pass = 0; pass < n_pass; ++pass) {
        const int32_t b = pass * up_warps + warp;
        if (b >= R) {
            continue;
        }
        const int32_t u   = b / LR;
        const int32_t rb  = b - u * LR;
        const up_lane ul  = select_up_lane(p, u);
        const uint4 * mo4 = reinterpret_cast<const uint4 *>(ul.mom_own + rb * mom_w);
        const uint4 * hr4 = reinterpret_cast<const uint4 *>(ul.hc_ring + rb * mom_w);
        float         ri[4];
        float4        lv[up_t];
        float         am = 0.0f;
#pragma unroll
        for (int32_t i = 0; i < up_t; ++i) {
            const int32_t t  = lane + 32 * i;
            const int32_t tc = t < up_lo4 ? t : up_lo4 - 1; // lanes past the row poll a real group and drop it
            uint4         pv[4];
            if (i == 0) {
                const uint4 * const pt[5] = { hr4, hr4 + 1 + tc, hr4 + 1 + up_lo4 + tc, hr4 + 1 + 2 * up_lo4 + tc,
                                              hr4 + 1 + 3 * up_lo4 + tc };
                uint4               pv5[5];
                fn::xchg::poll<5>(pt, pv5, ul.err, fn::xchg::err_poll_hc);
                const float4 vs = card_sum(p.card, __ldg(reinterpret_cast<const float4 *>(mo4)), as_f4(pv5[0]));
                ri[0]           = 1.0f / sqrtf(vs.x / float(fn::n_embd) + fn::rms_eps);
                ri[1]           = 1.0f / sqrtf(vs.y / float(fn::n_embd) + fn::rms_eps);
                ri[2]           = 1.0f / sqrtf(vs.z / float(fn::n_embd) + fn::rms_eps);
                ri[3]           = 1.0f / sqrtf(vs.w / float(fn::n_embd) + fn::rms_eps);
#pragma unroll
                for (int32_t s = 0; s < 4; ++s) {
                    pv[s] = pv5[1 + s];
                }
            } else {
                const uint4 * const pt[4] = { hr4 + 1 + tc, hr4 + 1 + up_lo4 + tc, hr4 + 1 + 2 * up_lo4 + tc,
                                              hr4 + 1 + 3 * up_lo4 + tc };
                fn::xchg::poll<4>(pt, pv, ul.err, fn::xchg::err_poll_hc);
            }
            float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const float4 ut =
                    card_sum(p.card, __ldg(reinterpret_cast<const float4 *>(mo4 + 1 + s * up_lo4 + tc)), as_f4(pv[s]));
                z = s == 0 ? make_float4(ut.x * ri[0], ut.y * ri[0], ut.z * ri[0], ut.w * ri[0]) :
                             make_float4(fmaf(ut.x, ri[s], z.x), fmaf(ut.y, ri[s], z.y), fmaf(ut.z, ri[s], z.z),
                                         fmaf(ut.w, ri[s], z.w));
            }
            z     = make_float4(0.25f * z.x, 0.25f * z.y, 0.25f * z.z, 0.25f * z.w);
            lv[i] = make_float4(z.x * sigmoid(z.x), z.y * sigmoid(z.y), z.z * sigmoid(z.z), z.w * sigmoid(z.w));
            if (t < up_lo4) {
                am = fmaxf(am, amax4(lv[i]));
            }
        }
        if (lane == 0) {
            *reinterpret_cast<float4 *>(sm_rinv[b]) = make_float4(ri[0], ri[1], ri[2], ri[3]);
        }
        const int32_t e  = range_exp(warp_max(am));
        const float   sc = pow2_f(e);
        if (lane == 0) {
            sm_inv[b] = pow2_f(-e);
        }
#pragma unroll
        for (int32_t i = 0; i < up_t; ++i) {
            const int32_t t = lane + 32 * i;
            if (t < up_lo4) {
                sm.low16[b][swz_u2(b, t)] = pack_h4(lv[i], sc);
            }
        }
    }
    __syncthreads();

    // normal mode: the last run's block forms inject for every row
    if constexpr (!H) {
        if (blk == n_runs_card - 1 && tid < R) {
            const int32_t       b      = tid;
            const int32_t       u      = b / LR;
            const int32_t       rb     = b - u * LR;
            const up_lane       ul     = select_up_lane(p, u);
            const uint4 *       qmo    = reinterpret_cast<const uint4 *>(ul.mom_own + rb * mom_w + 4 + 4 * n_down);
            const uint4 *       qhr    = reinterpret_cast<const uint4 *>(ul.hc_ring + rb * mom_w + 4 + 4 * n_down);
            const uint4 * const qpt[4] = { qhr, qhr + 1, qhr + 2, qhr + 3 };
            uint4               qpv[4];
            fn::xchg::poll<4>(qpt, qpv, ul.err, fn::xchg::err_poll_hc);
            float4 qz = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int32_t s = 0; s < 4; ++s) {
                const float  rs = sm_rinv[b][s];
                const float4 qt = card_sum(p.card, __ldg(reinterpret_cast<const float4 *>(qmo + s)), as_f4(qpv[s]));
                qz = s == 0 ? make_float4(qt.x * rs, qt.y * rs, qt.z * rs, qt.w * rs) :
                              make_float4(fmaf(qt.x, rs, qz.x), fmaf(qt.y, rs, qz.y), fmaf(qt.z, rs, qz.z),
                                          fmaf(qt.w, rs, qz.w));
            }
            reinterpret_cast<float4 *>(ul.inject)[rb] =
                make_float4(2.0f * sigmoid(0.25f * qz.x), 2.0f * sigmoid(0.25f * qz.y), 2.0f * sigmoid(0.25f * qz.z),
                            2.0f * sigmoid(0.25f * qz.w));
        }
    }

    // the gate products: the warp's 8 weight rows x K = 320, on the tensor cores
    float acc[NT][8];
#pragma unroll
    for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[nt][i] = 0.0f;
        }
    }
    const a_frag f = a_frag_of(lane);
#pragma unroll
    for (int32_t it = 0; it < up_it; ++it) {
        const uint4 wcur = w0;
        w0               = w1;
        if (it + 2 < up_it) {
            w1 = __ldcs(wp + (it + 2) * 4);
        }
        step32<NT>(acc, f, wcur, &sm.low16[0][0], up_lo4, 8 * it + f.qp, R);
    }
    sum_quadpairs<NT>(acc);

    // gate, then mixed, then both forms into both cards' X-HMIX slots
    __syncthreads(); // every low16 read is done before gate overwrites it
    if ((lane & 12) == 0) {
        const int32_t c_local = 2 * warp + (lane >> 4);
#pragma unroll
        for (int32_t nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const int32_t b = 8 * nt + c_col(lane, i);
                if (b < R) {
                    sm.gate[b][c_row(lane, i) & 3][c_local] = acc[nt][i] * sm_inv[b];
                }
            }
        }
    }
    __syncthreads();

    const int32_t feat = c0 + lane;
    for (int32_t b = warp; b < R; b += up_warps) {
        const int32_t u  = b / LR;
        const int32_t rb = b - u * LR;
        const up_lane ul = select_up_lane(p, u);
        float         m  = 0.0f;
#pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            const float gm = __ldg(p.gamma + s * n_own + feat);
            const float xv = __ldg(ul.x + (rb * 4 + s) * n_own + feat);
            m              = fmaf((gm * xv) * sm_rinv[b][s], sigmoid(sm.gate[b][s][lane]), m);
        }
        sm_mix[b][lane] = 0.25f * m;
    }
    __syncthreads();

    if (warp < (R + 3) / 4) { // 8 lanes a row: the row's 32 values, F32 and quantized
        const int32_t b    = tid >> 3;
        const int32_t sub8 = tid & 7;
        const bool    real = b < R;
        float4        v    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float *       own  = nullptr;
        float *       peer = nullptr;
        int32_t       rb   = 0;
        if (real) {
            const int32_t u  = b / LR;
            rb               = b - u * LR;
            const up_lane ul = select_up_lane(p, u);
            own              = ul.hmix_own;
            peer             = ul.hmix_peer;
            v                = *reinterpret_cast<const float4 *>(&sm_mix[b][4 * sub8]);
            const uint4   cw = make_uint4(fn::xchg::canonical(v.x), fn::xchg::canonical(v.y), fn::xchg::canonical(v.z),
                                          fn::xchg::canonical(v.w));
            const int32_t at = (rb * hl::width + p.card * n_own + c0) / 4 + sub8;
            reinterpret_cast<uint4 *>(own)[at]  = cw;
            reinterpret_cast<uint4 *>(peer)[at] = cw;
        }
        uint32_t packed = 0u;
        float2   ds     = make_float2(0.0f, 0.0f);
        fn::act::quantize_run8(v, packed, ds);
        fn::xchg::hmix_put_run(own, peer, rb, p.card * n_runs_card + blk, packed, ds, real);
    }
}

// ---- host -------------------------------------------------------------------------------------------------------

bool aligned16(const void * p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

bool down2_f16_ok(const down2_args & a, const void * stream) {
    return stream != nullptr && aligned16(a.d.w_down) && aligned16(a.d.hres) && aligned16(a.d.hx) &&
           aligned16(a.d.hpost) && aligned16(a.d.gamma) && aligned16(a.d.x) && aligned16(a.d.mom) &&
           aligned16(a.hc_peer) && (a.hc_reset == nullptr || aligned16(a.hc_reset)) &&
           (a.hmix_reset == nullptr || aligned16(a.hmix_reset));
}

bool up2_f16_ok(const up2_args & a, const void * stream, bool head) {
    return stream != nullptr && aligned16(a.w_up) && aligned16(a.mom_own) && aligned16(a.hc_ring) &&
           aligned16(a.x) && aligned16(a.gamma) && (head || aligned16(a.inject)) && aligned16(a.hmix_own) &&
           aligned16(a.hmix_peer) && a.err != nullptr && (a.card == 0 || a.card == 1);
}

down_lane make_down_lane(const down2_args & a) {
    return { a.d.hres, a.d.hx, a.d.hpost, a.d.x, a.d.mom, a.hc_peer, a.hc_reset, a.hmix_reset };
}

up_lane make_up_lane(const up2_args & a) {
    return { a.mom_own, a.hc_ring, a.x, a.inject, a.hmix_own, a.hmix_peer, a.err };
}

template <int32_t U, int32_t LR, bool H> bool launch_down(const down_f16_param<U> & p, cudaStream_t st) {
    // F16P2: the staging past 48 KB is dynamic (R = 40)
    constexpr size_t bytes = size_t(U) * LR * (dn_half / 4) * sizeof(uint2);
    constexpr size_t dyn   = bytes > 48 * 1024 ? bytes : 0;
    if constexpr (dyn > 0) {
        if (cudaFuncSetAttribute(hc_down_f16_kernel<U, LR, H>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(dyn)) != cudaSuccess) {
            (void) cudaGetLastError();  // not left for the next launch's check
            return false;
        }
    }
    hc_down_f16_kernel<U, LR, H><<<dim3(H ? dn_blk_head : dn_blk, n_stream), dn_threads, dyn, st>>>(p);
    return cudaPeekAtLastError() == cudaSuccess;
}

template <int32_t U, int32_t LR, bool H> bool launch_up(const up_f16_param<U> & p, cudaStream_t st) {
    hc_up_f16_kernel<U, LR, H><<<n_runs_card, up_threads, 0, st>>>(p);
    return cudaPeekAtLastError() == cudaSuccess;
}

template <int32_t U, bool H> bool dispatch_down(int32_t rows, const down_f16_param<U> & p, cudaStream_t st) {
    switch (rows) {
        case 1:
            if constexpr (U == 1) {
                return launch_down<1, 1, H>(p, st);
            }
            return false;
        case 2:
            return launch_down<U, 2, H>(p, st);
        case 3:
            return launch_down<U, 3, H>(p, st);
        case 4:
            return launch_down<U, 4, H>(p, st);
        case 5:
            return launch_down<U, 5, H>(p, st);
        default:
            return false;
    }
}

template <int32_t U, bool H> bool dispatch_up(int32_t rows, const up_f16_param<U> & p, cudaStream_t st) {
    switch (rows) {
        case 1:
            if constexpr (U == 1) {
                return launch_up<1, 1, H>(p, st);
            }
            return false;
        case 2:
            return launch_up<U, 2, H>(p, st);
        case 3:
            return launch_up<U, 3, H>(p, st);
        case 4:
            return launch_up<U, 4, H>(p, st);
        case 5:
            return launch_up<U, 5, H>(p, st);
        default:
            return false;
    }
}

template <bool H> bool launch_down_solo(int32_t rows, const down2_args & a, void * stream) {
    if (rows < 1 || rows > max_rows || !down2_f16_ok(a, stream)) {
        return false;
    }
    const down_f16_param<1> p = { a.d.w_down, a.d.gamma, { make_down_lane(a) } };
    return dispatch_down<1, H>(rows, p, static_cast<cudaStream_t>(stream));
}

template <bool H> bool launch_up_solo(int32_t rows, const up2_args & a, void * stream) {
    if (rows < 1 || rows > max_rows || !up2_f16_ok(a, stream, H)) {
        return false;
    }
    const up_f16_param<1> p = { a.w_up, a.gamma, a.card, { make_up_lane(a) } };
    return dispatch_up<1, H>(rows, p, static_cast<cudaStream_t>(stream));
}

template <int32_t U, bool H> bool launch_down_u(int32_t rows, const down2_args * a, cudaStream_t st) {
    down_f16_param<U> p = {};
    p.w_down            = a[0].d.w_down;
    p.gamma             = a[0].d.gamma;
    for (int32_t u = 0; u < U; ++u) {
        p.l[u] = make_down_lane(a[u]);
    }
    return dispatch_down<U, H>(rows, p, st);
}

template <int32_t U, bool H> bool launch_up_u(int32_t rows, const up2_args * a, cudaStream_t st) {
    up_f16_param<U> p = {};
    p.w_up            = a[0].w_up;
    p.gamma           = a[0].gamma;
    p.card            = a[0].card;
    for (int32_t u = 0; u < U; ++u) {
        p.l[u] = make_up_lane(a[u]);
    }
    return dispatch_up<U, H>(rows, p, st);
}

template <bool H> bool launch_down_lanes(int32_t lanes, int32_t rows, const down2_args * a, void * stream) {
    if (a == nullptr || lanes < 2 || lanes > fn::xchg::max_lanes || rows < 2 || rows > max_rows || stream == nullptr) {
        return false;
    }
    for (int32_t u = 0; u < lanes; ++u) {
        if (!down2_f16_ok(a[u], stream) || a[u].d.w_down != a[0].d.w_down || a[u].d.gamma != a[0].d.gamma) {
            return false;
        }
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (lanes) {
        case 2:
            return launch_down_u<2, H>(rows, a, st);
        case 3:
            return launch_down_u<3, H>(rows, a, st);
        case 4:
            return launch_down_u<4, H>(rows, a, st);
        case 5:
            return launch_down_u<5, H>(rows, a, st);
        case 6:
            return launch_down_u<6, H>(rows, a, st);
        case 7:
            return launch_down_u<7, H>(rows, a, st);
        case 8:
            return launch_down_u<8, H>(rows, a, st);
        default:
            return false;
    }
}

template <bool H> bool launch_up_lanes(int32_t lanes, int32_t rows, const up2_args * a, void * stream) {
    if (a == nullptr || lanes < 2 || lanes > fn::xchg::max_lanes || rows < 2 || rows > max_rows || stream == nullptr) {
        return false;
    }
    for (int32_t u = 0; u < lanes; ++u) {
        if (!up2_f16_ok(a[u], stream, H) || a[u].w_up != a[0].w_up || a[u].gamma != a[0].gamma ||
            a[u].card != a[0].card) {
            return false;
        }
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (lanes) {
        case 2:
            return launch_up_u<2, H>(rows, a, st);
        case 3:
            return launch_up_u<3, H>(rows, a, st);
        case 4:
            return launch_up_u<4, H>(rows, a, st);
        case 5:
            return launch_up_u<5, H>(rows, a, st);
        case 6:
            return launch_up_u<6, H>(rows, a, st);
        case 7:
            return launch_up_u<7, H>(rows, a, st);
        case 8:
            return launch_up_u<8, H>(rows, a, st);
        default:
            return false;
    }
}

} // namespace

bool down2_f16(int32_t rows, const down2_args & a, void * stream) {
    return launch_down_solo<false>(rows, a, stream);
}

bool up2_f16(int32_t rows, const up2_args & a, void * stream) {
    return launch_up_solo<false>(rows, a, stream);
}

bool head_down2_f16(int32_t rows, const down2_args & a, void * stream) {
    return launch_down_solo<true>(rows, a, stream);
}

bool head_up2_f16(int32_t rows, const up2_args & a, void * stream) {
    return launch_up_solo<true>(rows, a, stream);
}

bool down2_f16_lanes(int32_t lanes, int32_t rows, const down2_args * a, void * stream) {
    return launch_down_lanes<false>(lanes, rows, a, stream);
}

bool up2_f16_lanes(int32_t lanes, int32_t rows, const up2_args * a, void * stream) {
    return launch_up_lanes<false>(lanes, rows, a, stream);
}

bool head_down2_f16_lanes(int32_t lanes, int32_t rows, const down2_args * a, void * stream) {
    return launch_down_lanes<true>(lanes, rows, a, stream);
}

bool head_up2_f16_lanes(int32_t lanes, int32_t rows, const up2_args * a, void * stream) {
    return launch_up_lanes<true>(lanes, rows, a, stream);
}

} // namespace fn::hc
