// ncx_shared_sm86.cuh - shared expert of one decode row in one launch (Ampere class, NCX_OPT 1073741824). Included by ncx_kernels.cu behind ncx_mixout_sm86.cuh, inside namespace ncx.
// Blocks 0 .. N1/8-1: rows of w1. The others: rows of w2, their first weights are requested before they wait for the last w1 block.
// Every block quantises its input itself, same operation order as gemv86::k_gemv: bit-identical.
#pragma once

#if !defined(STRATA_USE_HIP)
namespace sh86 {
typedef __nv_bfloat16 bf16;
constexpr int H = 3072, I = 4096, B1 = I / 8, B2 = H / 8;
__device__ uint32_t x_cnt, x_flag;

template <int K, bool ACT>
__device__ __forceinline__ void quant(const bf16* x, float cs, int warp, int lane, int8_t* s_xq, float* s_xd) {
    #pragma unroll
    for (int ch = warp; ch < K / 128; ch += 8) {
        const uint2 b = *reinterpret_cast<const uint2*>(x + ch * 128 + lane * 4);
        float v[4] = {__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u)};
        if constexpr (ACT) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = act_relu2(v[i], cs);
        }
        uint32_t qw;
        float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        reinterpret_cast<uint32_t*>(s_xq)[ch * 32 + lane] = qw;
        if ((lane & 7) == 0) s_xd[ch * 4 + (lane >> 3)] = ds.x;
    }
}

template <int C1, int C2, int G1, int G2, int MINB>
__global__ void __launch_bounds__(256, MINB) k_sh(const uint8_t* __restrict__ r1, const uint8_t* __restrict__ r2, const bf16* __restrict__ x, float cs, bf16* mid, bf16* __restrict__ y, uint32_t seq) {
    __shared__ __align__(16) int8_t s_xq[I];
    __shared__ float s_xd[I / 32];
    __shared__ uint32_t s_lut[512];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if ((int)blockIdx.x < B1) {
        const int rw = blockIdx.x * 8 + warp;
        const uint8_t* rowp = r1 + (size_t)rw * (H / 256 * gin86::Sbb<C1>::v);
        gin86::Raw r[G1];
        mo86::first<C1, G1>(rowp, lane, 256, r, s_lut);
        quant<H, false>(x, cs, warp, lane, s_xq, s_xd);
        __syncthreads();
        const float v = mo86::row<C1, H / 256, G1>(rowp, r, lane, s_xq, s_xd, s_lut);
        if (lane == 0) mid[rw] = cvt_out<bf16>(v);
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            if (atomicInc(&x_cnt, B1 - 1u) == B1 - 1u) { __threadfence(); *(volatile uint32_t*)&x_flag = seq; }
        }
        return;
    }
    const int rw = ((int)blockIdx.x - B1) * 8 + warp;
    const uint8_t* rowp = r2 + (size_t)rw * (I / 256 * gin86::Sbb<C2>::v);
    gin86::Raw r[G2];
    mo86::first<C2, G2>(rowp, lane, 256, r, s_lut);
    if (tid == 0) { while (*(const volatile uint32_t*)&x_flag != seq) __nanosleep(32); __threadfence(); }
    __syncthreads();
    quant<I, true>(mid, cs, warp, lane, s_xq, s_xd);
    __syncthreads();
    const float v = mo86::row<C2, I / 256, G2>(rowp, r, lane, s_xq, s_xd, s_lut);
    if (lane == 0) y[rw] = cvt_out<bf16>(v);
}

template <int C1, int C2> static void go(const uint8_t* r1, const uint8_t* r2, const bf16* x, float cs, bf16* mid, bf16* y, uint32_t seq, cudaStream_t st) {
    static const int v = std::getenv("NCX_SH_VAR") ? std::atoi(std::getenv("NCX_SH_VAR")) : 0;
    const int nb = B1 + B2;
    if (v == 1) k_sh<C1, C2, 3, 4, 6><<<nb, 256, 0, st>>>(r1, r2, x, cs, mid, y, seq);
    else if (v == 2) k_sh<C1, C2, 2, 2, 8><<<nb, 256, 0, st>>>(r1, r2, x, cs, mid, y, seq);
    else k_sh<C1, C2, 2, 2, 6><<<nb, 256, 0, st>>>(r1, r2, x, cs, mid, y, seq);
}
}  // namespace sh86
// false: not this card / shape / pair of formats, nothing launched
bool launch_shared1_sm86(int c1, const uint8_t* r1, int N1, int K1, int c2, const uint8_t* r2, int N2, int K2, const __nv_bfloat16* x, float cs, __nv_bfloat16* mid, __nv_bfloat16* y, cudaStream_t st) {
    if (K1 != sh86::H || N1 != sh86::I || K2 != sh86::I || N2 != sh86::H || !gemv86::usable(c1) || !gemv86::usable(c2)) return false;
    static uint32_t seq = 0;
    static cudaStream_t s0 = st;
    if (st != s0) return false;  // one flag, one stream
    if (seq + 1 == 0) seq = 0;
#define NCX_SH_X(A, B) if (c1 == A && c2 == B) { sh86::go<A, B>(r1, r2, x, cs, mid, y, ++seq, st); } else
    NCX_SH_X(DC_IQ3_S, DC_IQ3_S) NCX_SH_X(DC_IQ3_XXS, DC_IQ3_S) NCX_SH_X(DC_IQ3_S, DC_IQ3_XXS) NCX_SH_X(DC_IQ3_XXS, DC_IQ3_XXS)
    NCX_SH_X(DC_IQ2_XXS, DC_IQ2_S) NCX_SH_X(DC_IQ2_XXS, DC_IQ3_S) NCX_SH_X(DC_IQ3_XXS, DC_IQ2_XS) return false;
#undef NCX_SH_X
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] shared expert decode: w1 + w2 in one launch (NCX_OPT 1073741824)\n"); }
    return true;
}
#else
bool launch_shared1_sm86(int, const uint8_t*, int, int, int, const uint8_t*, int, int, const __nv_bfloat16*, float, __nv_bfloat16*, __nv_bfloat16*, cudaStream_t) { return false; }
#endif
