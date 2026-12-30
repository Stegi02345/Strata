// ncx_gin_sm86.cuh - g_in (the GDP input projection q | k | v | gate | decay | beta) for the Ampere class, raw GGUF IQ1_S .. IQ3_S weights.
// Included by ncx_kernels.cu after ncx_pp_trunk.cuh, inside namespace ncx. Every output is computed with the operation order of the kernels it
// replaces (k_gdp_in_iq6_fused / k_pp_gemm_sm86), so the results are bit-identical; NCX_GIN_FAST=0 and NCX_GIN_PP=0 switch back.
//
// Decode (1..4 rows), against k_gdp_in_iq6_fused:
//   * the format switch is taken once per block, not once per tile, and only covers the raw IQ formats;
//   * the whole activation row is staged once (3.4 KiB per row, one barrier) instead of tile by tile with two barriers each;
//   * all index loads of G superblocks are in flight before the first table look-up, and the next group is requested before the current one is used;
//   * LS = 1 (one row): the IQ3 tables are copied to shared memory once per block;
//   * signs are applied with 3 plain integer operations (all magnitudes are >= 1, so no byte carries), small ints become floats without I2F;
//   * the blocks of the two small bf16 matrices (a long chain of loads) run first instead of last, where they were the tail of the launch.
// Prefill (T >= 64), against four qlin_iq_int8 calls + k_pack_6_bf16:
//   * the activations are quantised once, not once per matrix; one GEMM covers all 18432 rows and writes straight into the fused layout.
#pragma once

#if !defined(STRATA_USE_HIP)
namespace gin86 {

struct Parts {
    const uint8_t* raw[4];
    int code[4];
    int end[4];  // running row count after part p
    const __nv_bfloat16 *wd, *wb;
    int nd, nb;
};

template <int CODE> struct Sbb {
    static constexpr int v = CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 : CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : 110;
};
__host__ __device__ __forceinline__ bool code_ok(int c) { return c >= DC_IQ1_S && c <= DC_IQ3_S; }

// what one lane needs of one superblock: phase 1 = index / sign / scale fields, phase 2 = the 8 signed weights + scale
struct Raw { uint32_t q, h, s; uint32_t d; };

template <int CODE>
__device__ __forceinline__ void rd(const uint8_t* __restrict__ sb, int lane, Raw& r) {
    const int ib = lane >> 2, sub = lane & 3;
    r.h = r.s = 0;
    if constexpr (CODE == DC_IQ3_S) {
        r.d = iq_rd16(sb);
        r.q = iq_rd16(sb + 2 + lane * 2);
        r.h = sb[66 + ib];
        r.s = (uint32_t)sb[74 + lane] | ((uint32_t)sb[106 + (ib >> 1)] << 8);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        r.d = iq_rd16(sb);
        r.q = iq_rd16(sb + 2 + lane * 2);
        r.h = iq_rd32(sb + 66 + ib * 4);
    } else if constexpr (CODE == DC_IQ2_XXS) {
        r.d = iq_rd16(sb);
        r.q = sb[2 + ib * 8 + sub];
        r.h = iq_rd32(sb + 2 + ib * 8 + 4);
    } else if constexpr (CODE == DC_IQ2_XS) {
        r.d = iq_rd16(sb);
        r.q = iq_rd16(sb + 2 + lane * 2);
        r.h = sb[66 + ib];
    } else if constexpr (CODE == DC_IQ2_S) {
        r.d = iq_rd16(sb);
        r.q = sb[2 + lane];
        r.h = sb[66 + ib];
        r.s = (uint32_t)sb[34 + lane] | ((uint32_t)sb[74 + ib] << 8);
    } else if constexpr (CODE == DC_IQ1_S) {
        r.d = iq_rd16(sb);
        r.q = sb[2 + ib * 4 + sub];
        r.h = iq_rd16(sb + 34 + ib * 2);
    } else {  // DC_IQ1_M: the scale bits are spread over 4 words
        const uint32_t s01 = iq_rd32(sb + 48), s23 = iq_rd32(sb + 52);
        r.d = ((s01 >> 12) & 0x000Fu) | ((s01 >> 24) & 0x00F0u) | ((s23 >> 4) & 0x0F00u) | ((s23 >> 16) & 0xF000u);
        r.s = (((ib < 4) ? s01 : s23) >> ((ib & 2) ? 16 : 0)) >> (6 * (ib & 1) + (sub >= 2 ? 3 : 0));
        r.q = sb[ib * 4 + sub];
        r.h = sb[32 + ib * 2 + (sub >> 1)];
    }
}

// phase 2a: the table look-ups (g0, g1 = the magnitudes of the 8 weights)
template <int CODE, int LS>
__device__ __forceinline__ void lut(const Raw& r, int lane, const uint32_t* s_lut, uint32_t& g0, uint32_t& g1) {
    const int sub = lane & 3;
    if constexpr (LS == 1 && CODE == DC_IQ3_S) {
        g0 = s_lut[(r.q & 255u) | ((r.h << (8 - 2 * sub)) & 256u)];
        g1 = s_lut[(r.q >> 8) | ((r.h << (7 - 2 * sub)) & 256u)];
    } else if constexpr (LS == 1 && CODE == DC_IQ3_XXS) {
        g0 = s_lut[r.q & 255u];
        g1 = s_lut[r.q >> 8];
    } else if constexpr (CODE == DC_IQ3_S) {
        g0 = __ldg(&iqtab::iq3s_grid[(r.q & 255u) | ((r.h << (8 - 2 * sub)) & 256u)]);
        g1 = __ldg(&iqtab::iq3s_grid[(r.q >> 8) | ((r.h << (7 - 2 * sub)) & 256u)]);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        g0 = __ldg(&iqtab::iq3xxs_grid[r.q & 255u]);
        g1 = __ldg(&iqtab::iq3xxs_grid[r.q >> 8]);
    } else if constexpr (CODE == DC_IQ2_XXS || CODE == DC_IQ2_XS || CODE == DC_IQ2_S) {
        uint64_t g;
        if constexpr (CODE == DC_IQ2_XXS) g = __ldg(&iqtab::iq2xxs_grid[r.q]);
        else if constexpr (CODE == DC_IQ2_XS) g = __ldg(&iqtab::iq2xs_grid[r.q & 511u]);
        else g = __ldg(&iqtab::iq2s_grid[r.q | ((r.h << (8 - 2 * sub)) & 0x300u)]);
        g0 = (uint32_t)g;
        g1 = (uint32_t)(g >> 32);
    } else {
        const uint32_t hi = CODE == DC_IQ1_S ? ((r.h >> (3 * sub)) & 7u) << 8 : ((sub & 1) ? (r.h << 4) & 0x700u : (r.h << 8) & 0x700u);
        g0 = __ldg(&iqtab::iq1s_grid_gpu[r.q | hi]);
        g1 = 0;
    }
}

// magnitudes >= 1: (g ^ mask) + 1 per negative byte never carries into the next byte
__device__ __forceinline__ uint32_t neg4(uint32_t g, uint32_t s4) {
    const uint32_t n = (s4 * 0x00204081u) & 0x01010101u;
    return (g ^ (n * 255u)) + n;
}

// phase 2b: signs and scale; the float expressions are those of iq_decode_lane
template <int CODE>
__device__ __forceinline__ float fin(const Raw& r, int lane, uint32_t& g0, uint32_t& g1) {
    const int ib = lane >> 2, sub = lane & 3;
    const float d = iq_fp16((uint16_t)r.d);
    if constexpr (CODE == DC_IQ1_S || CODE == DC_IQ1_M) {
        const bool neg = CODE == DC_IQ1_S ? (r.h & 0x8000u) != 0u : (r.h & ((sub & 1) ? 0x80u : 0x08u)) != 0u;
        const uint32_t bias = neg ? 0x09090909u : 0x07070707u, g = g0;
        g0 = __vsub4((g & 0x0F0F0F0Fu) << 3, bias);
        g1 = __vsub4(((g >> 4) & 0x0F0F0F0Fu) << 3, bias);
        const uint32_t k = CODE == DC_IQ1_S ? (r.h >> 12) & 7u : r.s & 7u;
        return d * iq_i2f_fast((int)(2u * k + 1u)) * 0.125f;
    } else {
        uint32_t sg;
        float s0;
        if constexpr (CODE == DC_IQ3_S) {
            sg = r.s & 255u;
            const uint32_t scb = r.s >> 8;
            s0 = d * iq_i2f_fast((int)(1u + 2u * ((ib & 1) ? scb >> 4 : scb & 15u)));
        } else if constexpr (CODE == DC_IQ3_XXS || CODE == DC_IQ2_XXS) {
            sg = iq_sign_byte((r.h >> (7 * sub)) & 127u);
            s0 = d * (0.5f + iq_i2f_fast((int)(r.h >> 28))) * (CODE == DC_IQ3_XXS ? 0.5f : 0.25f);
        } else {
            const uint32_t scb = CODE == DC_IQ2_XS ? r.h : r.s >> 8;
            sg = CODE == DC_IQ2_XS ? (uint32_t)iq_sign_byte(r.q >> 9) : r.s & 255u;
            s0 = d * (0.5f + iq_i2f_fast((int)(sub < 2 ? scb & 15u : scb >> 4))) * 0.25f;
        }
        g0 = neg4(g0, sg & 15u);
        g1 = neg4(g1, sg >> 4);
        return s0;
    }
}

constexpr int KX = 3072, NSB = KX / 256;

template <int CODE, int MT, int G, int LS>
__device__ __forceinline__ void rows(const uint8_t* __restrict__ rowp, const int8_t* __restrict__ xq, const float2* __restrict__ xd, int M, int8_t* s_xq,
                                     float* s_xd, uint32_t* s_lut, float (&acc)[MT]) {
    static_assert(NSB % G == 0, "group size");
    constexpr int SB = Sbb<CODE>::v;
    const int tid = threadIdx.x, lane = tid & 31, ib = lane >> 2;
    Raw r[G];
    #pragma unroll
    for (int u = 0; u < G; ++u) rd<CODE>(rowp + u * SB, lane, r[u]);
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            #pragma unroll
            for (int i = 0; i < KX / 1024; ++i)
                reinterpret_cast<uint32_t*>(s_xq + m * KX)[tid + i * 256] = reinterpret_cast<const uint32_t*>(xq + (size_t)m * KX)[tid + i * 256];
            if (tid < KX / 32) s_xd[m * (KX / 32) + tid] = xd[(size_t)m * (KX / 32) + tid].x;
        }
    }
    if constexpr (LS == 1 && CODE == DC_IQ3_S) { s_lut[tid] = __ldg(&iqtab::iq3s_grid[tid]); s_lut[tid + 256] = __ldg(&iqtab::iq3s_grid[tid + 256]); }
    if constexpr (LS == 1 && CODE == DC_IQ3_XXS) s_lut[tid] = __ldg(&iqtab::iq3xxs_grid[tid]);
    __syncthreads();
    #pragma unroll 1
    for (int b = 0; b < NSB; b += G) {
        uint32_t g0[G], g1[G];
        float s0[G];
        #pragma unroll
        for (int u = 0; u < G; ++u) lut<CODE, LS>(r[u], lane, s_lut, g0[u], g1[u]);
        Raw nx[G];
        if (b + G < NSB) {
            #pragma unroll
            for (int u = 0; u < G; ++u) rd<CODE>(rowp + (b + G + u) * SB, lane, nx[u]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            s0[u] = fin<CODE>(r[u], lane, g0[u], g1[u]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const int2 x01 = *reinterpret_cast<const int2*>(s_xq + m * KX + (b + u) * 256 + lane * 8);
                    int s = __dp4a((int)g0[u], x01.x, 0x4B400000);
                    s = __dp4a((int)g1[u], x01.y, s);
                    acc[m] += (__uint_as_float((uint32_t)s) - 12582912.0f) * (s0[u] * s_xd[m * (KX / 32) + (b + u) * 8 + ib]);
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) r[u] = nx[u];
    }
}

template <int MT, int G, int MINB, int LS>
__global__ void __launch_bounds__(256, MINB) k_gin(const Parts p, const __nv_bfloat16* __restrict__ x, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
                                                   int M, __nv_bfloat16* __restrict__ dst) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nq = p.end[3], nbf = p.nd + p.nb, ld = nq + nbf;
    const int bfb = (nbf + 7) >> 3;
    __shared__ __align__(16) int8_t s_xq[MT * KX];
    __shared__ float s_xd[MT * (KX / 32)];
    __shared__ uint32_t s_lut[LS == 1 ? 512 : 1];
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    int row;
    if ((int)blockIdx.x < bfb) {
        const int i = blockIdx.x * 8 + warp;
        if (i >= nbf) return;
        row = nq + i;
        const __nv_bfloat16* wr = (i >= p.nd ? p.wb + (size_t)(i - p.nd) * KX : p.wd + (size_t)i * KX) + lane * 4;
        constexpr int U = 6;
        #pragma unroll 1
        for (int c = 0; c < KX; c += 128 * U) {
            uint2 w[U], xv[U][MT];
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                w[u] = *reinterpret_cast<const uint2*>(wr + c + u * 128);
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    if (m < M) xv[u][m] = *reinterpret_cast<const uint2*>(x + (size_t)m * KX + lane * 4 + c + u * 128);
            }
            #pragma unroll
            for (int u = 0; u < U; ++u)
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    if (m < M) {
                        const uint2 a = w[u], b = xv[u][m];
                        acc[m] = fmaf(__uint_as_float(a.x << 16), __uint_as_float(b.x << 16), acc[m]);
                        acc[m] = fmaf(__uint_as_float(a.x & 0xffff0000u), __uint_as_float(b.x & 0xffff0000u), acc[m]);
                        acc[m] = fmaf(__uint_as_float(a.y << 16), __uint_as_float(b.y << 16), acc[m]);
                        acc[m] = fmaf(__uint_as_float(a.y & 0xffff0000u), __uint_as_float(b.y & 0xffff0000u), acc[m]);
                    }
        }
    } else {
        const int r0 = (blockIdx.x - bfb) * 8;  // first row of the block: the parts are multiples of 8 rows, so a block has one format
        row = r0 + warp;
        // no p.raw[i] with a run-time i: that copies the parameters to every thread's stack (more traffic than the weights)
        const uint8_t* base;
        int lr, code;
        if (r0 < p.end[0]) { base = p.raw[0]; code = p.code[0]; lr = row; }
        else if (r0 < p.end[1]) { base = p.raw[1]; code = p.code[1]; lr = row - p.end[0]; }
        else if (r0 < p.end[2]) { base = p.raw[2]; code = p.code[2]; lr = row - p.end[1]; }
        else { base = p.raw[3]; code = p.code[3]; lr = row - p.end[2]; }
        switch (code) {
#define NCX_GIN_CASE(C) case C: rows<C, MT, G, LS>(base + (size_t)lr * (NSB * Sbb<C>::v), xq, xd, M, s_xq, s_xd, s_lut, acc); break;
            NCX_GIN_CASE(DC_IQ3_S)
            NCX_GIN_CASE(DC_IQ3_XXS)
            NCX_GIN_CASE(DC_IQ2_XXS)
            NCX_GIN_CASE(DC_IQ2_XS)
            NCX_GIN_CASE(DC_IQ2_S)
            NCX_GIN_CASE(DC_IQ1_S)
            NCX_GIN_CASE(DC_IQ1_M)
#undef NCX_GIN_CASE
            default: break;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) dst[(size_t)m * ld + row] = __float2bfloat16_rn(v);
        }
    }
}

static bool codes_ok(const int codes[4], const int ns[4]) {
    for (int i = 0; i < 4; ++i)
        if (!code_ok(codes[i]) || (ns[i] & 7)) return false;
    return true;
}
static bool is_ampere() {
    static const bool a = [] {
        int dev = 0, ma = 0, mi = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev);
        return ma == 8 && mi < 9;
    }();
    return a;
}

// measured on a 3080 Ti; 5..8 rows are faster with the old kernel (this one needs 133 registers for them)
static void launch_mt(const Parts& p, const __nv_bfloat16* x, const int8_t* xq, const float2* xd, int M, __nv_bfloat16* dst, cudaStream_t st) {
    const dim3 grid((p.nd + p.nb + 7) / 8 + p.end[3] / 8);
    if (M == 1) ncpdl::launch(k_gin<1, 2, 4, 1>, grid, dim3(256), 0, st, p, x, xq, xd, M, dst);
    else if (M == 2) ncpdl::launch(k_gin<2, 3, 4, 0>, grid, dim3(256), 0, st, p, x, xq, xd, M, dst);
    else ncpdl::launch(k_gin<4, 3, 4, 0>, grid, dim3(256), 0, st, p, x, xq, xd, M, dst);
}

// false: not this card / format / shape, or switched off; the caller uses the old kernel
static bool launch(const int codes[4], const uint8_t* const raws[4], const int ns[4], const __nv_bfloat16* wd, int nd, const __nv_bfloat16* wb, int nb,
                   const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st) {
    static const bool on = !std::getenv("NCX_GIN_FAST") || std::atoi(std::getenv("NCX_GIN_FAST")) != 0;
    if (!on || K != KX || M < 1 || M > 4 || !codes_ok(codes, ns) || !is_ampere()) return false;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] g_in decode: Ampere kernel (NCX_GIN_FAST)\n"); }
    Parts p;
    int e = 0;
    for (int i = 0; i < 4; ++i) { p.raw[i] = raws[i]; p.code[i] = codes[i]; p.end[i] = (e += ns[i]); }
    p.wd = wd; p.wb = wb; p.nd = nd; p.nb = nb;
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    ncpdl::launch(iqtrunk::k_iq_quant_act<false>, dim3(K / 128, M), dim3(32), 0, st, x, K, 0.0f, s.xq, s.xd);
    launch_mt(p, x, s.xq, s.xd, M, dst, st);
    return true;
}

// ---- prefill ----
__global__ void k_put_cols(const __nv_bfloat16* __restrict__ a, int na, const __nv_bfloat16* __restrict__ b, int nb, int T, int ld, int off, __nv_bfloat16* __restrict__ dst) {
    const int n = na + nb;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < (long long)T * n; i += (long long)gridDim.x * blockDim.x) {
        const int t = (int)(i / n), c = (int)(i % n);
        dst[(size_t)t * ld + off + c] = c < na ? a[(size_t)t * na + c] : b[(size_t)t * nb + (c - na)];
    }
}

static size_t pp_scratch_bytes(int rows, int K) { return ((((size_t)rows * K) + 255u) & ~size_t{255}) + (size_t)rows * (K / 64) * 4; }

static bool pp_ok(const int codes[4], const int ns[4], int M, int K, size_t scratch_bytes) {
    static const bool on = !std::getenv("NCX_GIN_PP") || std::atoi(std::getenv("NCX_GIN_PP")) != 0;
    if (!on || M < 64 || (K & 255) || g_pp_x16 || !is_ampere() || !(pp_trunk_ready(M, K) || pp_trunk_tile_rows(M, K) > 0)) return false;
    for (int i = 0; i < 4; ++i)
        if (!is_gguf_iq_code(codes[i]) || (ns[i] % 128)) return false;
    return pp_scratch_bytes(ns[0] + ns[1] + ns[2] + ns[3], K) <= scratch_bytes;
}

// q | k | v | gate of all M rows into dst[M, ld]
static void launch_pp(const int codes[4], const uint8_t* const raws[4], const int ns[4], const __nv_bfloat16* x, int M, int K, void* scratch,
                      __nv_bfloat16* dst, int ld, cudaStream_t st) {
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] g_in prefill: one fused GEMM (NCX_GIN_PP)\n"); }
    const int N = ns[0] + ns[1] + ns[2] + ns[3];
    int8_t* wq = static_cast<int8_t*>(scratch);
    float* wsc = reinterpret_cast<float*>(wq + ((((size_t)N * K) + 255u) & ~size_t{255}));
    for (int i = 0, o = 0; i < 4; o += ns[i++]) launch_decode_iq_to_q8_64(codes[i], raws[i], ns[i], K, wq + (size_t)o * K, wsc + (size_t)o * (K / 64), st);
    launch_pp_gemm_bf16(wq, wsc, x, M, N, K, false, false, 0.0f, dst, st, ld);
}

}  // namespace gin86
#endif
