#pragma once

// PB3: the prompt path's Volta tensor-core product core (device only), shared by the dense, HC and router suppliers.
//   math:     out[r][n] = sum_k a[r][k] b[n][k], a and b FP16, handed to an epilogue functor in F32.
//   numerics: mma.m8n8k4 (HMMA.884): FP16 products, F32 accumulators (PB3 Amendment 2: FP16 operands with F32
//             accumulation are the prompt products' default). K in order: a rerun is bitwise; rows are independent
//             (no split K).
//   shapes:   a CTA 32 MI rows x BN columns, two warps down and BN / (16 NI) across, a warp 16 MI rows x 16 NI
//             columns: MI m-tiles of 16 rows x NI n-tiles of 16 columns (NI 2: BN 64 is 4 warps, 128 is 8; PB3's NI 4,
//             the 64 x 64 warp tile: BN 128 is 4 warps), quadpair q taking rows 8 (q & 1) .. + 7 and columns 8 (q >> 1)
//             .. + 7 of each, so no two quadpairs compute from the same pair of fragments. K a stage 32 (K % 32 == 0),
//             two stages in shared memory, the next stage's global reads held in registers across the current
//             stage's products.
//   layout:   shared rows of 32 halves (four 16-byte chunks), chunk c of row x stored at chunk c ^ f(x),
//             f(x) = ((x >> 1) & 1) | ((x >> 2) & 2). A fragment read is 16 bytes (two k4 steps); each 8-lane phase
//             reads rows {0..3, 8..11} or {4..7, 12..15} of a 16-row tile (A), or 4 columns (B), which f places in
//             distinct bank groups.
//   budget:   accumulators 8 MI NI F32 a thread, fragments NI + 1 uint4 (PF1: one m-tile's A fragment at a time),
//             staging uint4s; checked by ptxas in each instantiating family.
//   PF1:      the general CTA (gshape, gemm_main / gemm_epi / gemm_cta_g): WM x WN warps of MI x NI tiles, so the
//             8-warp tiles (128 x 256 of 64 x 64 warps; 128 x 128 of 64 x 32, also HC's down). The same
//             fragments, layout and K order: every output is bitwise any other tile's.
// Rows past `rows` read zeros and are not handed to the epilogue; columns past `n` read zeros.

#include <cuda_fp16.h>

#include <cstdint>

namespace fn::tc {

constexpr int32_t bk = 32;  // K a stage

// FP16 range handling (PB3 Amendment 1, used by the HC and BF16 conversions): a row scaled by the power of two that
// brings its largest magnitude into [2^14, 2^15), so no value overflows FP16; the epilogue multiplies by 2^-e.
// The exponent e for magnitude m >= 0, held in [-100, 100] so 2^e and 2^-e stay normal F32 (0 for m = 0).
__device__ __forceinline__ int32_t range_exp(float m) {
    int32_t x = 0;
    (void) frexpf(m, &x);
    return m > 0.0f ? max(-100, min(100, 15 - x)) : 0;
}

// 2^e for e in [-126, 127], exactly
__device__ __forceinline__ float pow2(int32_t e) {
    return __int_as_float((e + 127) << 23);
}

// two F32 values rounded to FP16 (nearest even), a in the low half
__device__ __forceinline__ uint32_t pack2(float a, float b) {
    return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(a))) |
           (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(b))) << 16);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// An FP16 activation operand: row r, value k at a0[(r >> shift0) * ld0 + k] for k < k_split, else
// a1[(r >> shift1) * ld1 + k - k_split] (eh_proj's [e | h] row without materializing it). One segment: k_split = K.
// Pointers 16-byte aligned, ld0, ld1 and k_split multiples of 8 (k_split of 32 when it splits).
struct a_operand {
    const uint16_t * a0      = nullptr;
    int64_t          ld0     = 0;
    int32_t          shift0  = 0;
    const uint16_t * a1      = nullptr;
    int64_t          ld1     = 0;
    int32_t          shift1  = 0;
    int32_t          k_split = 0;
};

struct problem {
    a_operand        a;
    const uint16_t * b    = nullptr;  // FP16 [n][ldb], K contiguous
    int64_t          ldb  = 0;
    int32_t          rows = 0, n = 0, k = 0;
};

// a configuration's CTA rows, threads and shared memory
template <int32_t BN, int32_t MI, int32_t NI = 2> struct shape {
    static constexpr int32_t rows    = 32 * MI;
    static constexpr int32_t threads = 2 * (BN / (16 * NI)) * 32;
    static constexpr int32_t stage   = (rows + BN) * bk * 2;
    static constexpr int32_t smem    = 2 * stage;
};

// PF1: the general CTA, BM rows x BN columns of WM x WN warps, a warp MI m-tiles (16 rows) x NI n-tiles (16 columns):
// WM = BM / (16 MI) warps down, WN = BN / (16 NI) across (shape<BN, MI, NI> is gshape<32 MI, BN, MI, NI>: two warps
// down). The 8-warp tiles (adapted from 1Cat-vLLM's SM70 CUTLASS configuration, qwen38_prefill_cutlass.cu d04898a:
// 128 x 256 x 32, warp 64 x 64 x 32, two stages): gshape<128, 256, 4, 4> (dense, HC's up) and gshape<128, 128, 4, 2>
// (warp 64 x 32: the dense mid tile and HC's down, two CTAs an SM)
template <int32_t BM, int32_t BN, int32_t MI, int32_t NI> struct gshape {
    static constexpr int32_t rows    = BM;
    static constexpr int32_t wm      = BM / (16 * MI);
    static constexpr int32_t wn      = BN / (16 * NI);
    static constexpr int32_t threads = wm * wn * 32;
    static constexpr int32_t stage   = (BM + BN) * bk * 2;
    static constexpr int32_t smem    = 2 * stage;
    static_assert(wm * 16 * MI == BM && wn * 16 * NI == BN, "the warps tile the CTA");
};

// PF1: a grouped CTA order (CUTLASS's threadblock swizzle): the linear CTA index b over tm row tiles x tn column
// tiles, column tiles fastest within groups of g row tiles, so a wave of CTAs shares a few row tiles' activations
// and a band of the weights in L2 (row-tile-major order streams every weight column once a row tile)
__device__ __forceinline__ void grouped_tile(int32_t b, int32_t tm, int32_t tn, int32_t g, int32_t & mt, int32_t & nt) {
    const int32_t per   = g * tn;
    const int32_t first = (b / per) * g;
    const int32_t gs    = min(g, tm - first);
    const int32_t in    = b - (b / per) * per;
    mt                  = first + in % gs;
    nt                  = in / gs;
}

namespace detail {

// the CTA's linear index, read so the compiler recomputes what depends on it instead of keeping it live across a
// main loop (PF1: a value kept across the loop spilled at the 128-register bound)
__device__ __forceinline__ int32_t cta_x() {
    uint32_t v;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
    return static_cast<int32_t>(v);
}

__device__ __forceinline__ int32_t tid_x() {
    uint32_t v;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
    return static_cast<int32_t>(v);
}

// x, opaque to the compiler (so a value derived from it is recomputed, not kept live across a loop)
__device__ __forceinline__ int32_t opaque(int32_t x) {
    int32_t v;
    asm volatile("mov.b32 %0, %1;" : "=r"(v) : "r"(x));
    return v;
}

__device__ __forceinline__ int32_t swz(int32_t x) {
    return ((x >> 1) & 1) | ((x >> 2) & 2);
}

// D += A B: one m8n8k4 product per quadpair, FP16 inputs, F32 accumulators (HMMA.884.F32)
__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
        "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// a fragment pair (16 bytes: two k4 steps) from shared memory
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
    return v;
}

__device__ __forceinline__ void sts128(uint32_t addr, const uint4 & v) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// the 16-byte chunk (row r, chunk c of the stage starting at K k0) of an activation operand; zero past the rows
__device__ __forceinline__ uint4 load_a(const a_operand & a, int32_t rows, int32_t r, int32_t k) {
    if (r >= rows) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const uint16_t * src = k < a.k_split ? a.a0 + (int64_t(r) >> a.shift0) * a.ld0 + k :
                                           a.a1 + (int64_t(r) >> a.shift1) * a.ld1 + (k - a.k_split);
    return __ldg(reinterpret_cast<const uint4 *>(src));
}

}  // namespace detail

// The B operand's 16-byte chunk (column col, K k .. k + 7) from FP16 [n][ldb], zero past n: gemm_cta's loader. APF1
// Part 4: gemm_cta_b takes another loader of the same signature (the HC fused route forms the FP16 values from the
// quantized halves there)
struct b_plain {
    const problem & p;

    __device__ __forceinline__ uint4 operator()(int32_t col, int32_t k) const {
        return col < p.n ? __ldg(reinterpret_cast<const uint4 *>(p.b + int64_t(col) * p.ldb + k)) :
                           make_uint4(0u, 0u, 0u, 0u);
    }
};

// The C element i (0..7) of a lane in its quadpair's 8 x 8 tile: row (i & 2) | (lane & 16 ? 4 : 0) | (lane & 1),
// column (i & 1) | ((lane >> 1) & 1) << 1 | (i >> 2) << 2. The epilogue receives, per row, the four columns
// c0, c0 + 1, c0 + 4, c0 + 5 that the lane holds.
//
// Epi: __device__ void operator()(int32_t row, int32_t col0, const float (&v)[4]) const, called only for row < rows;
// it masks the columns itself (col0 + {0, 1, 4, 5} against n).
//
// PF1: the main loop (gemm_main: the accumulators left in acc, tile mi * NI + ni) and the epilogue (gemm_epi) apart,
// so a caller can stage the accumulators through shared memory itself (HC's up); gemm_cta_g is the two together.
template <int32_t BM, int32_t BN, int32_t MI, int32_t NI, typename BL>
__device__ __forceinline__ void gemm_main(const problem & p,
                                          int32_t         row0,
                                          int32_t         col0,
                                          uint8_t *       smem,
                                          const BL &      bl,
                                          float (&acc)[MI * NI][8]) {
    static_assert(MI == 2 || MI == 4, "2 or 4 m-tiles a warp");
    static_assert(NI >= 2 && NI <= 5, "2 .. 5 n-tiles a warp");
    using sh                 = gshape<BM, BN, MI, NI>;
    constexpr int32_t T      = sh::threads;
    constexpr int32_t A_N    = BM * 4;  // 16-byte chunks a stage
    constexpr int32_t B_N    = BN * 4;
    constexpr int32_t A_ITER = (A_N + T - 1) / T;
    constexpr int32_t B_ITER = (B_N + T - 1) / T;
    constexpr int32_t SB     = sh::stage;

    const int32_t  tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t  warp = tid >> 5, lane = tid & 31;
    const int32_t  wm = warp % sh::wm, wn = warp / sh::wm;
    const int32_t  q  = (lane >> 2) & 3;
    const int32_t  ra = (lane & 3) | ((lane >> 2) & 4);  // the lane's A row / B column in its quadpair's 8
    const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

    // shared offsets of the lane's fragments (stage 0). PF1: a lane's rows (columns) in every m-tile (n-tile) differ
    // by multiples of 16, which leave the swizzle's row bits 1 and 3 alone, so one swizzle a lane and the tiles at
    // constant offsets (immediates in the shared loads, not a register a tile)
    const int32_t  a_row = 16 * MI * wm + 8 * (q & 1) + ra;
    const int32_t  b_col = 16 * NI * wn + 8 * (q >> 1) + ra;
    const uint32_t a_off = static_cast<uint32_t>(a_row * 64);
    const uint32_t b_off0 = static_cast<uint32_t>(BM * 64 + b_col * 64);
    const int32_t  a_swz = detail::swz(a_row), b_swz = detail::swz(b_col);

#pragma unroll
    for (int32_t t = 0; t < MI * NI; ++t) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            acc[t][i] = 0.0f;
        }
    }

    uint4      sa[A_ITER], sb[B_ITER];
    // the global reads of stage s into registers (a chunk index past the stage's: none, when T does not divide it)
    const auto fetch = [&](int32_t s) {
        const int32_t k0 = s * bk;
#pragma unroll
        for (int32_t i = 0; i < A_ITER; ++i) {
            const int32_t ci = tid + i * T;
            if (A_N % T == 0 || ci < A_N) {
                const int32_t row = ci >> 2, c = ci & 3;
                sa[i] = detail::load_a(p.a, p.rows, row0 + row, k0 + 8 * c);
            }
        }
#pragma unroll
        for (int32_t i = 0; i < B_ITER; ++i) {
            const int32_t ci = tid + i * T;
            if (B_N % T == 0 || ci < B_N) {
                const int32_t col = ci >> 2, c = ci & 3;
                sb[i] = bl(col0 + col, k0 + 8 * c);
            }
        }
    };
    const auto store = [&](int32_t buf) {
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
#pragma unroll
        for (int32_t i = 0; i < A_ITER; ++i) {
            const int32_t ci = tid + i * T;
            if (A_N % T == 0 || ci < A_N) {
                const int32_t row = ci >> 2, c = ci & 3;
                detail::sts128(base + static_cast<uint32_t>(row * 64 + 16 * (c ^ detail::swz(row))), sa[i]);
            }
        }
#pragma unroll
        for (int32_t i = 0; i < B_ITER; ++i) {
            const int32_t ci = tid + i * T;
            if (B_N % T == 0 || ci < B_N) {
                const int32_t col = ci >> 2, c = ci & 3;
                detail::sts128(base + static_cast<uint32_t>(BM * 64 + col * 64 + 16 * (c ^ detail::swz(col))), sb[i]);
            }
        }
    };

    const int32_t steps = p.k / bk;
    fetch(0);
    store(0);
    __syncthreads();
#pragma unroll 1
    for (int32_t s = 0; s < steps; ++s) {
        const int32_t buf = s & 1;
        if (s + 1 < steps) {
            fetch(s + 1);
        }
        const uint32_t base = s0 + static_cast<uint32_t>(buf * SB);
        // PF1: the B fragments' offset recomputed a stage from the thread index (a few integer operations against
        // the stage's 4 MI NI m8n8k4 products a k4 step), not held: the 128-register bound spilled it
        uint32_t b_off = b_off0;
        if constexpr (MI * NI <= 8) {
            const int32_t tq = detail::tid_x();
            const int32_t lq = tq & 31;
            b_off = static_cast<uint32_t>(BM * 64 + (16 * NI * ((tq >> 5) / sh::wm) + 8 * (((lq >> 2) & 3) >> 1) +
                                                     ((lq & 3) | ((lq >> 2) & 4))) * 64);
        }
        // PF1 (researcher's audit): the chunks not unrolled, so one chunk's B fragments are live at a time (the
        // K order unchanged; c indexes no register array)
#pragma unroll 1
        for (int32_t c = 0; c < 4; ++c) {  // a 16-byte chunk: k4 steps 2c, 2c + 1
            uint4          bf[NI];
            const uint32_t ba = base + b_off + static_cast<uint32_t>(16 * (c ^ b_swz));
            const uint32_t aa = base + a_off + static_cast<uint32_t>(16 * (c ^ a_swz));
#pragma unroll
            for (int32_t ni = 0; ni < NI; ++ni) {
                bf[ni] = detail::lds128(ba + static_cast<uint32_t>(ni * 16 * 64));
            }
            // PF1: an m-tile's A fragment at a time (each accumulator still takes k4 step 2c, then 2c + 1)
#pragma unroll
            for (int32_t mi = 0; mi < MI; ++mi) {
                const uint4 af = detail::lds128(aa + static_cast<uint32_t>(mi * 16 * 64));
#pragma unroll
                for (int32_t ni = 0; ni < NI; ++ni) {
                    detail::mma884(acc[NI * mi + ni], af.x, af.y, bf[ni].x, bf[ni].y);
                }
#pragma unroll
                for (int32_t ni = 0; ni < NI; ++ni) {
                    detail::mma884(acc[NI * mi + ni], af.z, af.w, bf[ni].z, bf[ni].w);
                }
            }
        }
        if (s + 1 < steps) {
            store(buf ^ 1);
        }
        __syncthreads();
    }
}

// the CTA-relative row of accumulator tile mi's half rh (0, 1) of the lane, and the CTA-relative first column of
// tile ni (the lane's four columns that, + 1, + 4, + 5)
template <int32_t BM, int32_t BN, int32_t MI, int32_t NI>
__device__ __forceinline__ int32_t acc_row(int32_t mi, int32_t rh) {
    using sh            = gshape<BM, BN, MI, NI>;
    const int32_t tid   = detail::tid_x();  // recomputed after the main loop, not kept live across it
    const int32_t warp  = tid >> 5, lane = tid & 31;
    const int32_t q     = (lane >> 2) & 3;
    const int32_t lr    = ((lane & 16) ? 4 : 0) | (lane & 1);
    return 16 * MI * (warp % sh::wm) + 16 * mi + 8 * (q & 1) + lr + 2 * rh;
}

template <int32_t BM, int32_t BN, int32_t MI, int32_t NI> __device__ __forceinline__ int32_t acc_col(int32_t ni) {
    using sh           = gshape<BM, BN, MI, NI>;
    const int32_t tid  = detail::tid_x();
    const int32_t warp = tid >> 5, lane = tid & 31;
    const int32_t q    = (lane >> 2) & 3;
    return 16 * NI * (warp / sh::wm) + 16 * ni + 8 * (q >> 1) + 2 * ((lane >> 1) & 1);
}

template <int32_t BM, int32_t BN, int32_t MI, int32_t NI, typename Epi>
__device__ __forceinline__ void gemm_epi(const problem & p,
                                         int32_t         row0,
                                         int32_t         col0,
                                         const float (&acc)[MI * NI][8],
                                         const Epi & epi) {
#pragma unroll
    for (int32_t mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int32_t rh = 0; rh < 2; ++rh) {
            const int32_t row = row0 + acc_row<BM, BN, MI, NI>(mi, rh);
            if (row < p.rows) {
#pragma unroll
                for (int32_t ni = 0; ni < NI; ++ni) {
                    const float * t    = acc[NI * mi + ni];
                    const float   v[4] = { t[2 * rh], t[2 * rh + 1], t[2 * rh + 4], t[2 * rh + 5] };
                    epi(row, col0 + acc_col<BM, BN, MI, NI>(ni), v);
                }
            }
        }
    }
}

template <int32_t BM, int32_t BN, int32_t MI, int32_t NI, typename Epi, typename BL>
__device__ __forceinline__ void gemm_cta_g(const problem & p,
                                           int32_t         row0,
                                           int32_t         col0,
                                           uint8_t *       smem,
                                           const Epi &     epi,
                                           const BL &      bl) {
    float acc[MI * NI][8];
    gemm_main<BM, BN, MI, NI>(p, row0, col0, smem, bl, acc);
    gemm_epi<BM, BN, MI, NI>(p, row0, col0, acc, epi);
}

// the two-warps-down CTA (PB3's shapes)
template <int32_t BN, int32_t MI, int32_t NI = 2, typename Epi, typename BL>
__device__ __forceinline__ void gemm_cta_b(const problem & p,
                                           int32_t         row0,
                                           int32_t         col0,
                                           uint8_t *       smem,
                                           const Epi &     epi,
                                           const BL &      bl) {
    static_assert(BN == 64 || BN == 128, "BN 64 or 128");
    static_assert(NI == 2 || (NI == 4 && BN == 128), "2 n-tiles a warp, or 4 at BN 128");
    gemm_cta_g<32 * MI, BN, MI, NI>(p, row0, col0, smem, epi, bl);
}

template <int32_t BN, int32_t MI, int32_t NI = 2, typename Epi>
__device__ __forceinline__ void gemm_cta(const problem & p,
                                         int32_t         row0,
                                         int32_t         col0,
                                         uint8_t *       smem,
                                         const Epi &     epi) {
    gemm_cta_b<BN, MI, NI>(p, row0, col0, smem, epi, b_plain{ p });
}

}  // namespace fn::tc
