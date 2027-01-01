// ncx_dense_sm86.cuh - dense FFN (Q8_0, 3072 -> 12288 -> relu2 -> 3072) of one decode row for the Ampere class. Included by ncx_kernels.cu inside
// namespace ncx, after ncx_gemv_sm86.cuh. Same float operation order as k_gemv_iq_q8<DC_Q8_0>: bit-identical.
//   * w1: quantises its input itself and leaves relu2(output) quantised for w2, so the two k_iq_quant_act launches go away;
//   * w2 is kept by columns (same bytes, other order): the columns whose quantised activation is 0 (more than half after relu2) are never read.
#pragma once

#if !defined(STRATA_USE_HIP)
namespace dense86 {

constexpr int H = 3072, KD = 12288, TR = 128, NT = H / TR, NB = KD / 32, NSB = KD / 256;  // tile = 128 rows
constexpr size_t W_OFF = (size_t)H * NB * 2;  // [tile][block of 32 columns][row] fp16 scales, then [tile][column][row] int8 weights

// raw rows of 34-byte blocks -> column layout (dir 0) or back (dir 1). Grid: (NB, NT), 128 threads = rows of the tile
__global__ void __launch_bounds__(TR) k_relayout(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    const int b = blockIdx.x, t = blockIdx.y, r = threadIdx.x;
    const uint8_t* blk = src + ((size_t)(t * TR + r) * NB + b) * 34;
    reinterpret_cast<uint16_t*>(dst)[((size_t)t * NB + b) * TR + r] = *reinterpret_cast<const uint16_t*>(blk);
    uint8_t* w = dst + W_OFF + ((size_t)t * KD + b * 32) * TR + r;
    for (int j = 0; j < 32; ++j) w[j * TR] = blk[2 + j];
}

__global__ void __launch_bounds__(1024, 1) k_w1(const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x, float cs,
                                               int8_t* __restrict__ nxq, float2* __restrict__ nxd) {
    constexpr int K = 3072, NS = K / 256, G = 2;
    __shared__ __align__(16) int8_t s_xq[K];
    __shared__ float s_xd[K / 32];
    __shared__ float s_y[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ib = lane >> 2, sub = lane & 3;
    const uint8_t* rowp = raw + (size_t)(blockIdx.x * 32 + warp) * (NS * 272) + ib * 34;
    uint32_t w0[G], w1[G], d[G];
    auto rd = [&](int b, uint32_t& a0, uint32_t& a1, uint32_t& dd) {
        const uint8_t* p = rowp + b * 272;
        dd = iq_rd16(p); a0 = iq_rd32(p + 2 + sub * 8); a1 = iq_rd32(p + 6 + sub * 8);
    };
    #pragma unroll
    for (int u = 0; u < G; ++u) rd(u, w0[u], w1[u], d[u]);
    if (warp < K / 128) {
        const uint2 b = *reinterpret_cast<const uint2*>(x + warp * 128 + lane * 4);
        const float v[4] = {__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u)};
        uint32_t qw; float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        reinterpret_cast<uint32_t*>(s_xq)[warp * 32 + lane] = qw;
        if ((lane & 7) == 0) s_xd[warp * 4 + (lane >> 3)] = ds.x;
    }
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < NS; b += G) {
        uint32_t n0[G], n1[G], nd[G];
        if (b + G < NS) {
            #pragma unroll
            for (int u = 0; u < G; ++u) rd(b + G + u, n0[u], n1[u], nd[u]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const int2 x01 = *reinterpret_cast<const int2*>(s_xq + (b + u) * 256 + lane * 8);
            int s = __dp4a((int)w0[u], x01.x, 0x4B400000);
            s = __dp4a((int)w1[u], x01.y, s);
            acc += (__uint_as_float((uint32_t)s) - 12582912.0f) * (iq_fp16((uint16_t)d[u]) * s_xd[(b + u) * 8 + ib]);
            w0[u] = n0[u]; w1[u] = n1[u]; d[u] = nd[u];
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) s_y[warp] = __bfloat162float(cvt_out<__nv_bfloat16>(acc));
    __syncthreads();
    if (warp == 0) {  // the block's 32 outputs are one group of w2's input
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = act_relu2(s_y[(lane & 7) * 4 + i], cs);
        uint32_t qw; float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        if (lane < 8) reinterpret_cast<uint32_t*>(nxq)[blockIdx.x * 8 + lane] = qw;
        if (lane == 0) nxd[blockIdx.x] = ds;
    }
}

// Grid (8, NT): block = (group ib of every superblock, tile); warp = the 8 columns sub * 8 .. of each group; thread = 4 rows.
// Every block leaves the 4 lane sums of k_gemv_iq_q8 in part[tile][32][row]; the last block of a tile adds them up in that kernel's order.
template <int G>
__global__ void __launch_bounds__(TR) k_w2(const uint8_t* __restrict__ col, const int8_t* __restrict__ xq, const float2* __restrict__ xd,
                                         float* __restrict__ part, uint32_t* __restrict__ cnt, __nv_bfloat16* __restrict__ y) {
    __shared__ __align__(16) uint4 s_x[NSB * 2];
    __shared__ float s_d[NSB];
    __shared__ int s_last;
    const int tid = threadIdx.x, sub = tid >> 5, lane = tid & 31, ib = blockIdx.x, t = blockIdx.y;
    const uint2* sc = reinterpret_cast<const uint2*>(col) + ((size_t)t * NB + ib) * (TR / 4) + lane;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(col + W_OFF) + ((size_t)t * KD + ib * 32 + sub * 8) * (TR / 4) + lane;
    if (tid < NSB * 2) s_x[tid] = reinterpret_cast<const uint4*>(xq)[(tid >> 1) * 16 + ib * 2 + (tid & 1)];
    if (tid < NSB) s_d[tid] = xd[tid * 8 + ib].x;
    __syncthreads();
    uint2 xw[G], d[G];
    uint32_t w[G][8];
    auto rd = [&](int b, uint2& xx, uint2& dd, uint32_t (&ww)[8]) {
        xx = reinterpret_cast<const uint2*>(s_x)[b * 4 + sub];
        dd = sc[b * 8 * (TR / 4)];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            ww[j] = 0u;
            if (((j < 4 ? xx.x : xx.y) >> (8 * (j & 3))) & 255u) ww[j] = wp[(b * 256 + j) * (TR / 4)];
        }
    };
    #pragma unroll
    for (int u = 0; u < G; ++u) rd(u, xw[u], d[u], w[u]);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int b = 0; b < NSB; b += G) {
        uint2 nx[G], nd[G];
        uint32_t nw[G][8];
        if (b + G < NSB) {
            #pragma unroll
            for (int u = 0; u < G; ++u) rd(b + G + u, nx[u], nd[u], nw[u]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            uint32_t m[2][4];  // bytes of 4 columns x 4 rows -> one word per row
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t* c = w[u] + 4 * h;
                const uint32_t a0 = __byte_perm(c[0], c[1], 0x5140), a1 = __byte_perm(c[0], c[1], 0x7362);
                const uint32_t b0 = __byte_perm(c[2], c[3], 0x5140), b1 = __byte_perm(c[2], c[3], 0x7362);
                m[h][0] = __byte_perm(a0, b0, 0x5410); m[h][1] = __byte_perm(a0, b0, 0x7632);
                m[h][2] = __byte_perm(a1, b1, 0x5410); m[h][3] = __byte_perm(a1, b1, 0x7632);
            }
            const float xs = s_d[b + u];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int s = __dp4a((int)m[0][r], (int)xw[u].x, 0x4B400000);
                s = __dp4a((int)m[1][r], (int)xw[u].y, s);
                const uint16_t h = (uint16_t)((r < 2 ? d[u].x : d[u].y) >> (16 * (r & 1)));
                acc[r] += (__uint_as_float((uint32_t)s) - 12582912.0f) * (iq_fp16(h) * xs);
            }
            xw[u] = nx[u]; d[u] = nd[u];
            #pragma unroll
            for (int j = 0; j < 8; ++j) w[u][j] = nw[u][j];
        }
    }
    float* pt = part + (size_t)t * 32 * TR;
    reinterpret_cast<float4*>(pt)[(ib * 4 + sub) * (TR / 4) + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicInc(cnt + t, 7u) == 7u;  // wraps to 0 for the next call
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    float v[32];
    #pragma unroll
    for (int l = 0; l < 32; ++l) v[l] = reinterpret_cast<volatile float*>(pt)[l * TR + tid];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        #pragma unroll
        for (int l = 0; l < o; ++l) v[l] += v[l + o];
    }
    y[t * TR + tid] = cvt_out<__nv_bfloat16>(v[0]);
}

// column layout -> bf16 or -> the int8 rows with one scale per 64 weights of k_decode_iq_to_q8_64 (prefill), the same values as from the raw blocks.
// Grid: (KD / 64, NT), 128 threads = rows of the tile
template <bool Q8>
__global__ void __launch_bounds__(TR) k_decode(const uint8_t* __restrict__ col, __nv_bfloat16* __restrict__ out, int8_t* __restrict__ wq, float* __restrict__ wsc) {
    const int c = blockIdx.x, t = blockIdx.y, r = threadIdx.x;
    const size_t row = (size_t)t * TR + r;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(col) + ((size_t)t * NB + c * 2) * TR + r;
    const int8_t* w = reinterpret_cast<const int8_t*>(col + W_OFF) + ((size_t)t * KD + c * 64) * TR + r;
    const float d[2] = {iq_fp16(sc[0]), iq_fp16(sc[TR])};
    int q[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) q[j] = w[j * TR];
    if constexpr (!Q8) {
        #pragma unroll
        for (int j = 0; j < 64; ++j) out[row * KD + c * 64 + j] = cvt_out<__nv_bfloat16>(d[j >> 5] * static_cast<float>(q[j]));
    } else {
        float am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; ++j) am = fmaxf(am, fabsf(d[j >> 5] * static_cast<float>(q[j])));
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; j += 4) {
            uint32_t p = 0u;
            #pragma unroll
            for (int k = 0; k < 4; ++k) p |= (uint32_t)(max(-127, min(127, __float2int_rn(d[j >> 5] * static_cast<float>(q[j + k]) * inv))) & 0xFF) << (8 * k);
            reinterpret_cast<uint32_t*>(wq)[(row * KD + c * 64 + j) >> 2] = p;
        }
        wsc[row * (KD / 64) + c] = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
    }
}

static float* g_part[16][2] = {};      // lane sums of k_w2, one buffer per device and activation slot
static uint32_t* g_cnt[16][2] = {};    // finished blocks per tile

// raw (device) -> dst (same size, no overlap); false = keep the raw rows
static bool to_columns(int code, const uint8_t* raw, uint8_t* dst, int N, int K, cudaStream_t st) {
    if (code != DC_Q8_0 || N != H || K != KD || !gemv86::usable(DC_IQ3_S)) return false;
    const int dev = iqtrunk::cur_dev();
    for (int i = 0; i < 2; ++i) {
        if (g_part[dev][i]) continue;
        if (cudaMalloc(&g_part[dev][i], (size_t)H * 32 * 4 + NT * 4) != cudaSuccess) { g_part[dev][i] = nullptr; (void)cudaGetLastError(); return false; }
        g_cnt[dev][i] = reinterpret_cast<uint32_t*>(g_part[dev][i] + (size_t)H * 32);
        cudaMemset(g_cnt[dev][i], 0, NT * 4);
    }
    k_relayout<<<dim3(NB, NT), TR, 0, st>>>(raw, dst);
    return true;
}

// y = W2 xq, xq from the slot
static void launch_w2(const uint8_t* col, __nv_bfloat16* y, const iqtrunk::TrunkSlot& s, cudaStream_t st) {
    const int dev = iqtrunk::cur_dev();
    const int i = &s == &iqtrunk::g_slot[dev][1];
    ncpdl::launch(k_w2<2>, dim3(8, NT), dim3(TR), 0, st, col, s.xq, s.xd, g_part[dev][i], g_cnt[dev][i], y);
}

// y = W2 relu2(W1 x)
static bool launch_pair(int c1, const uint8_t* w1, int N1, int K1, const uint8_t* col, const __nv_bfloat16* x, float cs, __nv_bfloat16* y, cudaStream_t st) {
    if (c1 != DC_Q8_0 || N1 != KD || K1 != H || !w1 || !col) return false;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] dense FFN decode: Ampere kernels, w2 by columns (NCX_OPT 524288)\n"); }
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    ncpdl::launch(k_w1, dim3(KD / 32), dim3(1024), 0, st, w1, x, cs, s.xq, s.xd);
    launch_w2(col, y, s, st);
    return true;
}

// y[M,H] = W2 [relu2] x[M,KD], few rows: one after the other
static void launch_rows(const uint8_t* col, const __nv_bfloat16* x, int M, bool act, float cs, __nv_bfloat16* y, cudaStream_t st) {
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* xm = x + (size_t)m * KD;
        if (act) ncpdl::launch(iqtrunk::k_iq_quant_act<true>, dim3(KD / 128, 1), dim3(32), 0, st, xm, KD, cs, s.xq, s.xd);
        else ncpdl::launch(iqtrunk::k_iq_quant_act<false>, dim3(KD / 128, 1), dim3(32), 0, st, xm, KD, cs, s.xq, s.xd);
        launch_w2(col, y + (size_t)m * H, s, st);
    }
}

// GDP output projection (1536 -> N) of one row, the activations are quantised in every block
template <int C> static void launch_wo_c(const uint8_t* raw, const __nv_bfloat16* x, int N, __nv_bfloat16* y, cudaStream_t st) {
    ncpdl::launch(gemv86::k_gemv<C, 1536, 8, 2, 4, true, false, false, __nv_bfloat16>, dim3(N / 8), dim3(256), 0, st, raw, x, 0.0f, nullptr, nullptr, y, nullptr, nullptr);
}
static bool launch_wo(int code, const uint8_t* raw, const __nv_bfloat16* x, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    if (K != 1536 || (N & 7) || !gemv86::usable(code)) return false;
    switch (code) {
        case DC_IQ2_XXS: launch_wo_c<DC_IQ2_XXS>(raw, x, N, y, st); break;
        case DC_IQ2_XS: launch_wo_c<DC_IQ2_XS>(raw, x, N, y, st); break;
        case DC_IQ2_S: launch_wo_c<DC_IQ2_S>(raw, x, N, y, st); break;
        case DC_IQ3_XXS: launch_wo_c<DC_IQ3_XXS>(raw, x, N, y, st); break;
        default: launch_wo_c<DC_IQ3_S>(raw, x, N, y, st); break;
    }
    return true;
}

}  // namespace dense86
#endif
