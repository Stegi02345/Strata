// ncx_gemv_sm86.cuh - one-row GEMV of raw GGUF IQ2_XXS .. IQ3_S matrices outside g_in (LM head, shared experts) for the Ampere class.
// Included by ncx_kernels.cu after ncx_gin_sm86.cuh (same decoding), inside namespace ncx. Same operation order as k_gemv_iq_q8: bit-identical.
//   * the activation row is staged once with one barrier, the first index loads are in flight before it;
//   * FQ: every block quantises the activations itself, which saves the k_iq_quant_act launch in front (small matrices only);
//   * NX: 32 rows per block, and the block also writes its outputs activated and quantised for the next matrix (shared w1 -> w2), no launch in between.
#pragma once

#if !defined(STRATA_USE_HIP)
namespace gemv86 {

template <int CODE, int K, int RB, int G, int MINB, bool FQ, bool ACT, bool NX, typename OutT>
__global__ void __launch_bounds__(RB * 32, MINB) k_gemv(const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x, float cs,
                                                    const int8_t* __restrict__ xq, const float2* __restrict__ xd, OutT* __restrict__ y,
                                                    int8_t* __restrict__ nxq, float2* __restrict__ nxd) {
    constexpr int NSB = K / 256, SB = gin86::Sbb<CODE>::v, LS = (CODE == DC_IQ3_S || CODE == DC_IQ3_XXS) ? 1 : 0;
    static_assert(NSB % G == 0, "group size");
    __shared__ __align__(16) int8_t s_xq[K];
    __shared__ float s_xd[K / 32];
    __shared__ uint32_t s_lut[LS ? 512 : 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ib = lane >> 2;
    const int row = blockIdx.x * RB + warp;
    const uint8_t* rowp = raw + (size_t)row * (NSB * SB);
    gin86::Raw r[G];
    #pragma unroll
    for (int u = 0; u < G; ++u) gin86::rd<CODE>(rowp + u * SB, lane, r[u]);
    if constexpr (CODE == DC_IQ3_S) {
        #pragma unroll
        for (int i = tid; i < 512; i += RB * 32) s_lut[i] = __ldg(&iqtab::iq3s_grid[i]);
    }
    if (CODE == DC_IQ3_XXS && tid < 256) s_lut[tid] = __ldg(&iqtab::iq3xxs_grid[tid]);
    if constexpr (FQ) {
        #pragma unroll
        for (int ch = warp; ch < K / 128; ch += RB) {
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
    } else {
        #pragma unroll
        for (int i = tid; i < K / 4; i += RB * 32) reinterpret_cast<uint32_t*>(s_xq)[i] = reinterpret_cast<const uint32_t*>(xq)[i];
        if (tid < K / 32) s_xd[tid] = xd[tid].x;
    }
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < NSB; b += G) {
        uint32_t g0[G], g1[G];
        #pragma unroll
        for (int u = 0; u < G; ++u) gin86::lut<CODE, LS>(r[u], lane, s_lut, g0[u], g1[u]);
        gin86::Raw nx[G];
        if (b + G < NSB) {
            #pragma unroll
            for (int u = 0; u < G; ++u) gin86::rd<CODE>(rowp + (b + G + u) * SB, lane, nx[u]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const float s0 = gin86::fin<CODE>(r[u], lane, g0[u], g1[u]);
            const int2 x01 = *reinterpret_cast<const int2*>(s_xq + (b + u) * 256 + lane * 8);
            int s = __dp4a((int)g0[u], x01.x, 0x4B400000);
            s = __dp4a((int)g1[u], x01.y, s);
            acc += (__uint_as_float((uint32_t)s) - 12582912.0f) * (s0 * s_xd[(b + u) * 8 + ib]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) r[u] = nx[u];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = cvt_out<OutT>(acc);
    if constexpr (NX) {  // the block's 32 outputs are one Q8_1 group of the next matrix' input
        static_assert(RB == 32, "one group per block");
        __shared__ float s_y[32];
        if (lane == 0) s_y[warp] = __bfloat162float(cvt_out<OutT>(acc));
        __syncthreads();
        if (warp == 0) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = act_relu2(s_y[(lane & 7) * 4 + i], cs);
            uint32_t qw;
            float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            if (lane < 8) reinterpret_cast<uint32_t*>(nxq)[blockIdx.x * 8 + lane] = qw;
            if (lane == 0) nxd[blockIdx.x] = ds;
        }
    }
}

static bool usable(int code) {
    static const bool fp32 = std::getenv("NCX_IQ_FP32") && std::atoi(std::getenv("NCX_IQ_FP32")) != 0;
    return !fp32 && code >= DC_IQ2_XXS && code <= DC_IQ3_S && gin86::is_ampere();
}

template <int C> static void launch_w1(const uint8_t* raw, const __nv_bfloat16* x, int N, float cs, __nv_bfloat16* y, const iqtrunk::TrunkSlot& s, cudaStream_t st) {
    ncpdl::launch(k_gemv<C, 3072, 32, 2, 1, true, false, true, __nv_bfloat16>, dim3(N / 32), dim3(1024), 0, st, raw, x, cs, nullptr, nullptr, y, s.xq, s.xd);
}
template <int C, int K> static void launch_w2k(const uint8_t* raw, int N, __nv_bfloat16* y, const iqtrunk::TrunkSlot& s, cudaStream_t st) {
    ncpdl::launch(k_gemv<C, K, 8, 2, 4, false, false, false, __nv_bfloat16>, dim3(N / 8), dim3(256), 0, st, raw, nullptr, 0.0f, s.xq, s.xd, y, nullptr, nullptr);
}

// shared expert: 4096 inputs, dense FFN: 12288
template <int C> static void launch_w2(const uint8_t* raw, int N, int K, __nv_bfloat16* y, const iqtrunk::TrunkSlot& s, cudaStream_t st) {
    if (K == 12288) launch_w2k<C, 12288>(raw, N, y, s, st); else launch_w2k<C, 4096>(raw, N, y, s, st);
}

// logits[N] = W x; false: not this card / format / shape, the caller uses the old kernel
static bool launch_head(int code, const uint8_t* raw, const __nv_bfloat16* x, int N, int K, float* y, cudaStream_t st) {
    if (code != DC_IQ3_S || K != 3072 || (N & 7) || !usable(code)) return false;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] LM head decode: Ampere kernel (NCX_OPT 1024)\n"); }
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    ncpdl::launch(iqtrunk::k_iq_quant_act<false>, dim3(K / 128, 1), dim3(32), 0, st, x, K, 0.0f, s.xq, s.xd);
    ncpdl::launch(k_gemv<DC_IQ3_S, 3072, 8, 2, 6, false, false, false, float>, dim3(N / 8), dim3(256), 0, st, raw, x, 0.0f, s.xq, s.xd, y, nullptr, nullptr);
    return true;
}

// mid[N1] = W1 x, y[N2] = W2 relu2(mid); the slot carries the quantised relu2(mid) from the first launch to the second
static bool launch_pair(int c1, const uint8_t* r1, int N1, int K1, int c2, const uint8_t* r2, int N2, int K2, const __nv_bfloat16* x, float cs,
                        __nv_bfloat16* mid, __nv_bfloat16* y, cudaStream_t st) {
    if (K1 != 3072 || (N1 != 4096 && N1 != 12288) || K2 != N1 || (N2 & 7) || !usable(c1) || !usable(c2)) return false;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] shared expert decode: Ampere kernels (NCX_OPT 512)\n"); }
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    switch (c1) {
        case DC_IQ2_XXS: launch_w1<DC_IQ2_XXS>(r1, x, N1, cs, mid, s, st); break;
        case DC_IQ2_XS: launch_w1<DC_IQ2_XS>(r1, x, N1, cs, mid, s, st); break;
        case DC_IQ2_S: launch_w1<DC_IQ2_S>(r1, x, N1, cs, mid, s, st); break;
        case DC_IQ3_XXS: launch_w1<DC_IQ3_XXS>(r1, x, N1, cs, mid, s, st); break;
        default: launch_w1<DC_IQ3_S>(r1, x, N1, cs, mid, s, st); break;
    }
    switch (c2) {
        case DC_IQ2_XXS: launch_w2<DC_IQ2_XXS>(r2, N2, K2, y, s, st); break;
        case DC_IQ2_XS: launch_w2<DC_IQ2_XS>(r2, N2, K2, y, s, st); break;
        case DC_IQ2_S: launch_w2<DC_IQ2_S>(r2, N2, K2, y, s, st); break;
        case DC_IQ3_XXS: launch_w2<DC_IQ3_XXS>(r2, N2, K2, y, s, st); break;
        default: launch_w2<DC_IQ3_S>(r2, N2, K2, y, s, st); break;
    }
    return true;
}

}  // namespace gemv86
#endif
