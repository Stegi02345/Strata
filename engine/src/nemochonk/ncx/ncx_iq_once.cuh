// ncx_iq_once.cuh - sm_80+ grouped INT8 prefill experts for raw IQ* / R4 slabs, "weight once" form (the idea of the MXFP4/S3/E8P
// kernels k_i8_w1_once / k_i8_w2_once carried over to the GGUF formats). Same operation order per output as iq_tc_sb, so results are bit-identical:
//   * an item covers up to 64 pairs of one expert, so the weights of a popular expert are read and decoded about half as often;
//   * a whole group of sub-blocks is loaded and decoded before the MMAs, so the table look-ups are in flight together;
//   * the activations are staged in tiles of KT columns (more blocks per SM), and the epilogue transposes several n-tiles per barrier pair;
//   * the launch is sized by the experts present in the table, not by all 512 (empty blocks of a staging group are not launched).
// Included by ncx_iq_experts.cuh inside namespace ncx::iqexp. Not for Q4_K experts (they need the block sums).
#pragma once

// 16-value modes: one lane's words of sub-blocks ib of row sb: lo = elems [4*tig..+3], hi = elems [16+4*tig..+3]; sc = scale nibbles/fields as (1+2*s)
template <int CODE>
__device__ __forceinline__ float iq_once_sup(const uint8_t* __restrict__ sb, uint32_t (&hdr)[4]) {
    if constexpr (CODE == DC_IQ1_M) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) hdr[i] = iq_rd16(sb + 48 + 2 * i);
        const uint16_t d_bits = static_cast<uint16_t>((hdr[0] >> 12) | ((hdr[1] >> 8) & 0x00F0u) | ((hdr[2] >> 4) & 0x0F00u) | (hdr[3] & 0xF000u));
        return iq_fp16(d_bits) * 0.125f;
    } else if constexpr (CODE == DC_IQ2_XS || CODE == DC_IQ2_S) {
        constexpr int SO = CODE == DC_IQ2_XS ? 66 : 74;
        #pragma unroll
        for (int i = 0; i < 4; ++i) hdr[i] = iq_rd16(sb + SO + 2 * i);
        return iq_fp16(iq_rd16(sb)) * 0.125f;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) hdr[i] = iq_rd16(sb + 4 + 2 * i);
        return *reinterpret_cast<const float*>(sb);
    }
}
template <int CODE>
__device__ __forceinline__ int iq_once_sc(const uint32_t (&hdr)[4], int ib, int hi) {
    if constexpr (CODE == DC_IQ1_M) return 1 + 2 * static_cast<int>((hdr[ib >> 1] >> (6 * (ib & 1) + 3 * hi)) & 7u);
    else return 1 + 2 * static_cast<int>((hdr[ib >> 1] >> (8 * (ib & 1) + 4 * hi)) & 15u);
}
__device__ __forceinline__ uint32_t iq_once_grid32(const uint64_t* grid, uint32_t idx, int h4) {  // only the 4 bytes this lane needs
    return __ldg(reinterpret_cast<const uint32_t*>(grid) + 2u * idx + (uint32_t)h4);
}

// two phases so that all index loads of a group are issued before the first grid load, and all grid loads before the first use
template <int CODE>
__device__ __forceinline__ void iq_once_raw16(const uint8_t* __restrict__ sb, int ib, int tig, uint32_t (&q)[2], uint32_t& h) {
    const int s = tig >> 1;
    if constexpr (CODE == DC_IQ1_M) {
        q[0] = sb[ib * 4 + s]; q[1] = sb[ib * 4 + 2 + s];
        h = iq_rd16(sb + 32 + ib * 2);
    } else if constexpr (CODE == DC_IQ2_XS) {
        q[0] = iq_rd16(sb + 2 + (ib * 4 + s) * 2); q[1] = iq_rd16(sb + 2 + (ib * 4 + 2 + s) * 2);
        h = 0;
    } else if constexpr (CODE == DC_IQ2_S) {
        q[0] = sb[2 + ib * 4 + s] | ((uint32_t)sb[34 + ib * 4 + s] << 16);
        q[1] = sb[2 + ib * 4 + 2 + s] | ((uint32_t)sb[34 + ib * 4 + 2 + s] << 16);
        h = sb[66 + ib];
    } else {
        q[0] = *reinterpret_cast<const uint32_t*>(sb + 16 + ib * 16 + tig * 4);
        q[1] = 0; h = 0;
    }
}
template <int CODE>
__device__ __forceinline__ void iq_once_grid16(int tig, uint32_t (&q)[2], uint32_t& h, uint32_t (&g)[2]) {
    const int s = tig >> 1, h4 = tig & 1;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        if constexpr (CODE == DC_IQ1_M) {
            const uint32_t hb = k ? (h >> 8) : (h & 255u);
            g[k] = __ldg(&iqtab::iq1s_grid_gpu[q[k] | (s ? ((hb << 4) & 0x700u) : ((hb << 8) & 0x700u))]);
            q[k] = (hb & (s ? 0x80u : 0x08u)) ? 0x09090909u : 0x07070707u;
        } else if constexpr (CODE == DC_IQ2_XS) {
            g[k] = iq_once_grid32(iqtab::iq2xs_grid, q[k] & 511u, h4);
            const uint32_t sg = iq_sign_byte(q[k] >> 9);
            q[k] = h4 ? (sg >> 4) : (sg & 15u);
        } else if constexpr (CODE == DC_IQ2_S) {
            g[k] = iq_once_grid32(iqtab::iq2s_grid, (q[k] & 255u) | ((h << (8 - 2 * (s + 2 * k))) & 0x300u), h4);
            q[k] = (q[k] >> (16 + 4 * h4)) & 15u;
        }
    }
}
template <int CODE>
__device__ __forceinline__ void iq_once_fin16(int tig, const uint32_t (&q)[2], const uint32_t (&g)[2], uint32_t& lo, uint32_t& hi) {
    if constexpr (CODE == DC_IQ1_M) {
        const int h4 = tig & 1;
#if defined(__CUDA_ARCH__)
        lo = __vsub4(((h4 ? (g[0] >> 4) : g[0]) & 0x0F0F0F0Fu) << 3, q[0]);
        hi = __vsub4(((h4 ? (g[1] >> 4) : g[1]) & 0x0F0F0F0Fu) << 3, q[1]);
#else
        (void)h4; lo = 0; hi = 0;
#endif
    } else if constexpr (CODE == DC_IQ2_XS || CODE == DC_IQ2_S) {
        lo = iq_neg_bytes(g[0], iq_sign_mask4(q[0]));
        hi = iq_neg_bytes(g[1], iq_sign_mask4(q[1]));
    } else {
        lo = iq_decode_r4_nib4<CODE>(q[0]);
        hi = iq_decode_r4_nib4<CODE>(q[0] >> 16);
    }
}

template <int CODE, int NT, int G>
__device__ __forceinline__ void iq_once_sb(
    const uint8_t* __restrict__ base, int nsb_row, int row0, int sbi, int g, int tig,
    const int8_t* __restrict__ xq, int xs, int kloc, const float* __restrict__ xd, int dloc, int ntl, float (&acc)[NT][4]) {
    constexpr int SBB = (CODE == DC_IQ1_S) ? 50 : (CODE == DC_IQ1_M) ? 56 : (CODE == DC_IQ2_XXS) ? 66 : (CODE == DC_IQ2_XS) ? 74 :
                        (CODE == DC_IQ2_S) ? 82 : (CODE == DC_IQ3_XXS) ? 98 : (CODE == DC_IQ3_S) ? 110 :
                        (CODE == DC_IQ4_XS) ? 136 : (CODE == DC_Q8_0) ? 272 : 144;
    constexpr bool IS_16 = (CODE == DC_IQ1_M || CODE == DC_IQ2_XS || CODE == DC_IQ2_S || CODE == DC_R4_IQ2_16 || CODE == DC_R4_IQ1_16);
    constexpr bool IS_R4_32 = (CODE == DC_R4_IQ3S_32 || CODE == DC_R4_IQ3XXS_32 || CODE == DC_R4_IQ2_32 || CODE == DC_R4_IQ1_32);
    const uint8_t* sbA = base + ((size_t)row0 * (size_t)nsb_row + (size_t)sbi) * (size_t)SBB;
    const uint8_t* sbB = sbA + (size_t)8 * (size_t)nsb_row * (size_t)SBB;
    uint32_t hA[4], hB[4];
    float dA = 0.f, dB = 0.f;
    if constexpr (IS_16) { dA = iq_once_sup<CODE>(sbA, hA); dB = iq_once_sup<CODE>(sbB, hB); }
    #pragma unroll
    for (int i0 = 0; i0 < 8; i0 += G) {
        uint32_t a0[G], a1[G], a2[G], a3[G];  // m16n8k32 / 2 x m16n8k16 operands: rows A (a0, a2) and B (a1, a3)
        float fA[G], fB[G];
        if constexpr (IS_16) {
            uint32_t qA[G][2], qB[G][2], eA[G], eB[G], gA[G][2], gB[G][2];
            #pragma unroll
            for (int i = 0; i < G; ++i) { iq_once_raw16<CODE>(sbA, i0 + i, tig, qA[i], eA[i]); iq_once_raw16<CODE>(sbB, i0 + i, tig, qB[i], eB[i]); }
            #pragma unroll
            for (int i = 0; i < G; ++i) { iq_once_grid16<CODE>(tig, qA[i], eA[i], gA[i]); iq_once_grid16<CODE>(tig, qB[i], eB[i], gB[i]); }
            #pragma unroll
            for (int i = 0; i < G; ++i) { iq_once_fin16<CODE>(tig, qA[i], gA[i], a0[i], a2[i]); iq_once_fin16<CODE>(tig, qB[i], gB[i], a1[i], a3[i]); }
        } else if constexpr (IS_R4_32) {
            #pragma unroll
            for (int i = 0; i < G; ++i) {
                const int ib = i0 + i;
                fA[i] = (*reinterpret_cast<const float*>(sbA)) * static_cast<float>(static_cast<int>(sbA[4 + ib]));
                fB[i] = (*reinterpret_cast<const float*>(sbB)) * static_cast<float>(static_cast<int>(sbB[4 + ib]));
                const uint32_t rA = *reinterpret_cast<const uint32_t*>(sbA + 16 + ib * 16 + tig * 4);
                const uint32_t rB = *reinterpret_cast<const uint32_t*>(sbB + 16 + ib * 16 + tig * 4);
                a0[i] = iq_decode_r4_nib4<CODE>(rA); a2[i] = iq_decode_r4_nib4<CODE>(rA >> 16);
                a1[i] = iq_decode_r4_nib4<CODE>(rB); a3[i] = iq_decode_r4_nib4<CODE>(rB >> 16);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < G; ++i) {
                IqLaneW wA, wB;
                iq_decode_lane<CODE>(sbA, (i0 + i) * 4 + tig, wA);
                iq_decode_lane<CODE>(sbB, (i0 + i) * 4 + tig, wB);
                a0[i] = (uint32_t)wA.w0; a2[i] = (uint32_t)wA.w1; fA[i] = wA.s0;
                a1[i] = (uint32_t)wB.w0; a3[i] = (uint32_t)wB.w1; fB[i] = wB.s0;
            }
        }
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n >= ntl) break;
            const int8_t* xb = xq + (n * 8 + g) * xs + kloc + i0 * 32;
            const float* d0 = xd + (n * 8 + 2 * tig) * 8 + dloc + i0;
            #pragma unroll
            for (int i = 0; i < G; ++i) {
                const float dx0 = d0[i], dx1 = d0[8 + i];
                if constexpr (IS_16) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + i * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + i * 32 + tig * 4 + 16);
                    int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
                    iq_mma_s8_m16n8k16(cl, a0[i], a1[i], b0);
                    iq_mma_s8_m16n8k16(ch, a2[i], a3[i], b1);
                    const int sAl = iq_once_sc<CODE>(hA, i0 + i, 0), sAh = iq_once_sc<CODE>(hA, i0 + i, 1);
                    const int sBl = iq_once_sc<CODE>(hB, i0 + i, 0), sBh = iq_once_sc<CODE>(hB, i0 + i, 1);
                    acc[n][0] = fmaf(dA * dx0, iq_i2f_fast(sAl * cl[0] + sAh * ch[0]), acc[n][0]);
                    acc[n][1] = fmaf(dA * dx1, iq_i2f_fast(sAl * cl[1] + sAh * ch[1]), acc[n][1]);
                    acc[n][2] = fmaf(dB * dx0, iq_i2f_fast(sBl * cl[2] + sBh * ch[2]), acc[n][2]);
                    acc[n][3] = fmaf(dB * dx1, iq_i2f_fast(sBl * cl[3] + sBh * ch[3]), acc[n][3]);
                } else {
                    uint32_t b0, b1;
                    if constexpr (IS_R4_32) {
                        b0 = *reinterpret_cast<const uint32_t*>(xb + i * 32 + tig * 4);
                        b1 = *reinterpret_cast<const uint32_t*>(xb + i * 32 + tig * 4 + 16);
                    } else {
                        const int2 bh = *reinterpret_cast<const int2*>(xb + i * 32 + tig * 8);
                        b0 = (uint32_t)bh.x; b1 = (uint32_t)bh.y;
                    }
                    int c[4] = {0, 0, 0, 0};
                    iq_mma_s8_m16n8k32(c, a0[i], a1[i], a2[i], a3[i], b0, b1);
                    acc[n][0] = fmaf(fA[i] * dx0, iq_i2f_fast(c[0]), acc[n][0]);
                    acc[n][1] = fmaf(fA[i] * dx1, iq_i2f_fast(c[1]), acc[n][1]);
                    acc[n][2] = fmaf(fB[i] * dx0, iq_i2f_fast(c[2]), acc[n][2]);
                    acc[n][3] = fmaf(fB[i] * dx1, iq_i2f_fast(c[3]), acc[n][3]);
                }
            }
        }
    }
}

template <int NT, int G>
__device__ __forceinline__ void iq_once_dispatch(
    int code, const uint8_t* __restrict__ base, int nsb_row, int row0, int sbi, int g, int tig,
    const int8_t* __restrict__ xq, int xs, int kloc, const float* __restrict__ xd, int dloc, int ntl, float (&acc)[NT][4]) {
#define NCX_ONCE_CASE(C) case C: iq_once_sb<C, NT, G>(base, nsb_row, row0, sbi, g, tig, xq, xs, kloc, xd, dloc, ntl, acc); break;
    switch (code) {
        NCX_ONCE_CASE(DC_IQ1_S) NCX_ONCE_CASE(DC_IQ1_M) NCX_ONCE_CASE(DC_IQ2_XXS) NCX_ONCE_CASE(DC_IQ2_XS)
        NCX_ONCE_CASE(DC_IQ2_S) NCX_ONCE_CASE(DC_IQ3_XXS) NCX_ONCE_CASE(DC_IQ3_S)
        NCX_ONCE_CASE(DC_R4_IQ3S_32) NCX_ONCE_CASE(DC_R4_IQ3XXS_32) NCX_ONCE_CASE(DC_R4_IQ2_32)
        NCX_ONCE_CASE(DC_R4_IQ1_32) NCX_ONCE_CASE(DC_R4_IQ2_16) NCX_ONCE_CASE(DC_R4_IQ1_16)
        default: break;  // the launcher keeps the older chain for models with other expert formats
    }
#undef NCX_ONCE_CASE
}
inline bool iq_once_code(int c) { return is_gguf_iq_code(c) && c != DC_Q4_K && c != DC_IQ4_XS && c != DC_Q8_0; }

template <int NT, int KT, int G>
__global__ void __launch_bounds__(256) k_iq_once_w1(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float2* __restrict__ zd, int K10, float clamp_scale, int8_t* __restrict__ aq) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int XS = KT + 32, SBK = KT / 256;
    const int rtile = blockIdx.x & 31;
    const int it = blockIdx.x >> 5;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm1o[];
    int8_t* xq = sm1o;
    float* xd = reinterpret_cast<float*>(sm1o + (8 * NT) * XS);  // [SBK][8 NT][8]
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int row0 = rtile * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3, nrow = ntl * 8;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;
    #pragma unroll 1
    for (int kt = 0; kt < 768 / KT; ++kt) {
        if (kt) __syncthreads();
        for (int i = threadIdx.x; i < nrow * (KT / 16); i += 256) {
            const int q = i / (KT / 16), c16 = i - q * (KT / 16);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(zq + (size_t)(order[s0 + q] / K10) * 768 + kt * KT + c16 * 16);
            *reinterpret_cast<uint4*>(xq + q * XS + c16 * 16) = v;
        }
        for (int i = threadIdx.x; i < nrow * 8 * SBK; i += 256) {
            const int s = i / (nrow * 8), r = i - s * (nrow * 8), q = r >> 3, j = r & 7;
            xd[s * (8 * NT) * 8 + r] = q < cnt ? zd[(size_t)(order[s0 + q] / K10) * 24 + (kt * SBK + s) * 8 + j].x : 0.0f;
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < SBK; ++s)
            iq_once_dispatch<NT, G>(d.c1, d.base, 3, row0, kt * SBK + s, g, tig, xq, XS, s * 256, xd + s * (8 * NT) * 8, 0, ntl, acc);
    }
    constexpr int EPM = (8 * NT) * XS / 4096, EP = EPM >= 4 ? 4 : (EPM >= 2 ? 2 : 1);  // n-tiles transposed per barrier pair
    float* sh = reinterpret_cast<float*>(sm1o);
    const int rA = warp * 16 + g, rB = rA + 8;
    #pragma unroll
    for (int n0 = 0; n0 < NT; n0 += EP) {
        if (n0 >= ntl) break;
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < EP; ++m) {
            float* sm = sh + m * 1024;
            sm[(2 * tig + 0) * 128 + rA] = acc[n0 + m][0];
            sm[(2 * tig + 1) * 128 + rA] = acc[n0 + m][1];
            sm[(2 * tig + 0) * 128 + rB] = acc[n0 + m][2];
            sm[(2 * tig + 1) * 128 + rB] = acc[n0 + m][3];
        }
        __syncthreads();
        #pragma unroll 1
        for (int m = 0; m < EP; ++m) {
            const int q = (n0 + m) * 8 + warp;
            if (q >= cnt) break;
            const int p = order[s0 + q];
            const float4 hv = *reinterpret_cast<const float4*>(sh + m * 1024 + warp * 128 + lane * 4);
            float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
            uint32_t qw;
            float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            int8_t* ap = aq + (size_t)p * 8192;
            *reinterpret_cast<uint32_t*>(ap + rtile * 128 + lane * 4) = qw;
            if ((lane & 7) == 0) reinterpret_cast<float2*>(ap + 4096)[rtile * 4 + (lane >> 3)] = ds;
        }
    }
#endif
}

template <int NT, int KT, int G>
__global__ void __launch_bounds__(256) k_iq_once_w2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, float* __restrict__ y) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int ROWS = 768, COLS = 4096, XS = KT + 32, SBK = KT / 256;
    const int it = blockIdx.x / 6;
    const int rtile = blockIdx.x - it * 6;
    if (it >= *ng) return;
    extern __shared__ __align__(16) int8_t sm2o[];
    int8_t* xq = sm2o;
    float* xd = reinterpret_cast<float*>(sm2o + (8 * NT) * XS);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int row0 = rtile * 128 + warp * 16 + g;
    const int ntl = (cnt + 7) >> 3, nrow = ntl * 8;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[n][j] = 0.0f;
    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        if (kt) __syncthreads();
        for (int i = threadIdx.x; i < nrow * (KT / 16); i += 256) {
            const int q = i / (KT / 16), c16 = i - q * (KT / 16);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + (size_t)order[s0 + q] * 8192 + kt * KT + c16 * 16);
            *reinterpret_cast<uint4*>(xq + q * XS + c16 * 16) = v;
        }
        for (int i = threadIdx.x; i < nrow * 8 * SBK; i += 256) {
            const int s = i / (nrow * 8), r = i - s * (nrow * 8), q = r >> 3, j = r & 7;
            xd[s * (8 * NT) * 8 + r] = q < cnt ? reinterpret_cast<const float2*>(aq + (size_t)order[s0 + q] * 8192 + 4096)[(kt * SBK + s) * 8 + j].x : 0.0f;
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < SBK; ++s)
            iq_once_dispatch<NT, G>(d.c2, base, 16, row0, kt * SBK + s, g, tig, xq, XS, s * 256, xd + s * (8 * NT) * 8, 0, ntl, acc);
    }
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = n * 8 + 2 * tig + (j & 1);
            if (q < cnt) y[(size_t)order[s0 + q] * ROWS + row0 + (j >> 1) * 8] = acc[n][j];
        }
    }
#endif
}

// items = work items to launch (upper bound of *ng)
template <int NT, int KT1, int KT2, int G>
inline void launch_iq_once(const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c, const int* ng, int items,
                           const int8_t* zq, const float2* zd, int K10, float clamp_scale, ExpertScratch& sc, int dev, cudaStream_t st) {
    const size_t smem1 = (size_t)(8 * NT) * (KT1 + 32) + (size_t)(8 * NT) * (KT1 / 32) * sizeof(float);
    const size_t smem2 = (size_t)(8 * NT) * (KT2 + 32) + (size_t)(8 * NT) * (KT2 / 32) * sizeof(float);
    static bool attr_set[16] = {};
    if (!attr_set[dev]) {
        attr_set[dev] = true;
        cudaFuncSetAttribute(k_iq_once_w1<NT, KT1, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)std::max<size_t>(smem1, 4096));
        cudaFuncSetAttribute(k_iq_once_w2<NT, KT2, G>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2);
    }
    k_iq_once_w1<NT, KT1, G><<<32 * items, 256, std::max<size_t>(smem1, 4096), st>>>(tab, order, wl_e, wl_s, wl_c, ng, zq, zd, K10, clamp_scale, sc.aq);
    if (g_probe) g_probe("x_w1");
    k_iq_once_w2<NT, KT2, G><<<6 * items, 256, smem2, st>>>(tab, order, wl_e, wl_s, wl_c, ng, sc.aq, sc.y);
    if (g_probe) g_probe("x_w2");
}
