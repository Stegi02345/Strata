// src/kernels/cuda/hc_read_two.cuh - STRATA_HC_FAST=6: the hyper-connection read of 1 to 8 tokens in two launches on cards without clusters (sm_80 .. sm_89).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included by hc_read.cu, inside namespace strata::kernels::hcr and its unnamed one.  The numbers and the order of every sum are those listed at the top of
// hc_read.cu.  What costs time on an RTX 3080 Ti, where one launch needs 3.9 us just to bring 2.2 MB of weights in:
//  - Loads issued behind a block's weights queue behind them.  Here every block asks for the tokens' own data first and works on it while the weights arrive.
//  - Taking the 34-byte Q8_0 blocks apart in shared memory is a pass of its own.  Here each lane reads its four codes where they lie.
//  - int8 to float is a slow conversion: a byte put into the mantissa of 2^15 and one FMA give the same weight, exactly.

#if STRATA_HC_READ_BODY
// four codes that start at byte `off` of a word-aligned row: one load where off is a multiple of 4, else two
__device__ __forceinline__ uint32_t codes4(const uint8_t* row, int off, bool odd) {
    const uint32_t* const w = reinterpret_cast<const uint32_t*>(row + (off & ~3));
    const uint32_t lo = w[0];
    return odd ? lo : __funnelshift_r(lo, w[1], 16u);
}
// scale * code for the four codes of q.  2^15 + (code + 128) is a float whose mantissa holds the byte; 32896 * scale has at most 19 bits: nothing is rounded.
__device__ __forceinline__ float4 weights4(uint32_t q, float d) {
    const uint32_t u = q ^ 0x80808080u;
    const float m = __fmul_rn(-32896.0f, d);
    return make_float4(fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7404u)), d, m), fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7414u)), d, m),
                       fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7424u)), d, m), fmaf(__uint_as_float(__byte_perm(u, 0x47000000u, 0x7434u)), d, m));
}
#endif

constexpr int kTwoPad = 16;                  // codes4 may look at the word behind the last block
constexpr int kTwoWarps = 16, kTwoRows = 2;   // `down`: 32 matrix rows a block
__host__ __device__ constexpr int down2_bytes(int T) { return T * 4096 + T * 32 + kTwoWarps * kTwoRows * 1088 + kTwoPad; }

// `down`: 16 warps times 2 matrix rows (or the four inject rows) times 1024 columns; warps 0 .. 7 prepare x for all
template <int TG>
__global__ void __launch_bounds__(kTwoWarps * 32, 1) hc_down2_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    constexpr int RW = kTwoRows, NV = RW * TG, P = pow2_ceil(NV), PT = pow2_ceil(TG);
    extern __shared__ __align__(16) uint8_t sm[];
    float4* const xs = reinterpret_cast<float4*>(sm);
    float* const red = reinterpret_cast<float*>(sm + TG * 4096);
    uint8_t* const wm = sm + TG * 4096 + TG * 32;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int kc = blockIdx.x & 7, rg = blockIdx.x >> 3, c = kc >> 1, col = kc * 1024 + 4 * t;
    const bool inj = rg == a.nrg, bf = inj && a.inj_bf, worker = !inj || warp < HC / RW;

    float4 r[TG], b[TG], gn;
    float in[TG];
    const bool stager = warp < 8;
    if (stager) gn = *reinterpret_cast<const float4*>(a.wn + col);
#pragma unroll
    for (int k = 0; k < TG; ++k) {
        if (!stager) break;
        r[k] = *reinterpret_cast<const float4*>(a.R + (long long) k * a.sR + col);
        if (a.apply) {
            b[k] = *reinterpret_cast<const float4*>(a.bo + (long long) k * a.sbo + (col & (N - 1)));
            in[k] = a.inj[(long long) k * a.sinj + c];
        }
    }
    __syncthreads();   // every warp has asked for its own data: none of it queues behind another warp's weights
    uint8_t* const mine = wm + warp * RW * 1088;
    if (bf) {
        for (int i = t; i < 512; i += kTwoWarps * 32) cp16(wm + i * 16, a.wi + (size_t) (i >> 7) * (D * 2) + kc * 2048 + (i & 127) * 16);
    } else if (worker) {
        const uint8_t* const src = (inj ? a.wi : a.wd) + (size_t) ((inj ? 0 : rg * a.rows) + warp * RW) * (D / 32 * 34) + kc * 1088;
#pragma unroll
        for (int f = 0; f < RW; ++f) {
            cp16(mine + f * 1088 + lane * 16, src + (size_t) f * (D / 32 * 34) + lane * 16);
            cp16(mine + f * 1088 + (lane + 32) * 16, src + (size_t) f * (D / 32 * 34) + (lane + 32) * 16);
            if (lane < 4) cp16(mine + f * 1088 + (lane + 64) * 16, src + (size_t) f * (D / 32 * 34) + (lane + 64) * 16);
        }
    }
    cp_commit();

    // R' = R + bo * 2 sigmoid(inj / 4), its squares, and x = R' * w_norm
    float sp[PT];
#pragma unroll
    for (int k = 0; k < PT; ++k) sp[k] = 0.0f;
#pragma unroll
    for (int k = 0; k < TG; ++k) {
        if (!stager) break;
        float4 v = r[k];
        if (a.apply) {
            const float gw = 2.0f * sigmoid_f(in[k] / (float) HC);
            v.x = fmaf(b[k].x, gw, v.x); v.y = fmaf(b[k].y, gw, v.y);
            v.z = fmaf(b[k].z, gw, v.z); v.w = fmaf(b[k].w, gw, v.w);
        }
        if (rg == 0) sp[k] = ssp4(v);
        xs[k * 256 + t] = make_float4(v.x * gn.x, v.y * gn.y, v.z * gn.z, v.w * gn.w);
    }
    if (rg == 0 && stager) {
        const float v = tsum<PT>(sp, lane);
        const int k = tsum_token<PT>(lane);
        if (lane == tsum_lane<PT>(k) && k < TG) red[k * 8 + warp] = v;
    }
    __syncthreads();
    if (rg == 0 && t < TG) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[t * 8 + w];
        a.ssg[(size_t) t * 8 + kc] = s;
    }
    cp_wait<0>();
    if (bf) __syncthreads(); else __syncwarp();
    if (!worker) return;

    float acc[P];
#pragma unroll
    for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        float4 wv[RW];
#pragma unroll
        for (int f = 0; f < RW; ++f) {
            if (bf) {
                const uint2 v = *reinterpret_cast<const uint2*>(wm + (warp * RW + f) * 2048 + 256 * s + 8 * lane);
                wv[f] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
            } else {
                const int blk = (4 * s + (lane >> 3)) * 34;
                wv[f] = weights4(codes4(mine + f * 1088, blk + 2 + 4 * (lane & 7), (lane & 8) != 0), half_f(*reinterpret_cast<const uint16_t*>(mine + f * 1088 + blk)));
            }
        }
#pragma unroll
        for (int k = 0; k < TG; ++k) {
            const float4 x = xs[k * 256 + 32 * s + lane];
#pragma unroll
            for (int f = 0; f < RW; ++f) {
                float z = acc[k * RW + f];
                z = fmaf(wv[f].x, x.x, z); z = fmaf(wv[f].y, x.y, z);
                z = fmaf(wv[f].z, x.z, z); z = fmaf(wv[f].w, x.w, z);
                acc[k * RW + f] = z;
            }
        }
    }
    const float v = tsum<P>(acc, lane);
    const int i = tsum_token<P>(lane);
    if (lane == tsum_lane<P>(i) && i < NV) a.part[((size_t) (i / RW) * 8 + kc) * PR + (inj ? LR : rg * a.rows) + warp * RW + i % RW] = v;
#else
    (void) a;
#endif
}

// `up`: 64 blocks of 32 columns times the four streams.  Shared memory: the 128 matrix rows as they come, then per token the codes and scales of the low-rank
// values, rs, the gate of the pending write, the result.  A warp owns four columns
// of all streams, its weights and its products: 16 matrix rows, one tensor core row block, so it starts as soon as its own weights are there.
constexpr int kUp2W = 128 * 272 + kTwoPad;
__host__ __device__ constexpr int up2_bytes(int T) { return kUp2W + T * (kStQ + (kStD + HC + HC + kStM) * 4) ; }

template <int TG>
__global__ void __launch_bounds__(256, 1) hc_up2_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* const q = sm + kUp2W;
    float* const d = reinterpret_cast<float*>(q + TG * kStQ);
    float *const rs = d + TG * kStD, *const gw = rs + TG * HC, *const mix = gw + TG * HC;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, ub = blockIdx.x, d0 = ub * 32;

    // the tokens' own data first: the sums of squares, the gates, and this warp's 32 low-rank rows of all tokens
    const bool small = t < TG * HC;
    const int k0 = t >> 2, c0 = t & 3;
    float s0 = 0.0f, s1 = 0.0f, gin = 0.0f, pi[8], p[TG][8];
    if (small) {
        s0 = a.ssg[(size_t) k0 * 8 + 2 * c0]; s1 = a.ssg[(size_t) k0 * 8 + 2 * c0 + 1];
        if (a.apply) gin = a.inj[(long long) k0 * a.sinj + c0];
    }
#pragma unroll
    for (int k = 0; k < TG; ++k)
#pragma unroll
        for (int j = 0; j < 8; ++j) p[k][j] = a.part[((size_t) k * 8 + j) * PR + t];
    const bool inject = ub == 0 && a.has_inj && small;
    if (inject) {
#pragma unroll
        for (int j = 0; j < 8; ++j) pi[j] = a.part[((size_t) k0 * 8 + j) * PR + LR + c0];
    }
    __syncthreads();   // every warp has asked for its own data: none of it queues behind another warp's weights
    // the weights: chunk i = four matrix rows, stream i / 8, columns 4 (i % 8) ..
#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const int i = warp + 8 * z;
        const uint8_t* src = a.wu + (size_t) (z * N + d0 + warp * 4) * 272;
        uint8_t* dst = sm + i * 1088;
        cp16(dst + lane * 16, src + lane * 16);
        cp16(dst + (lane + 32) * 16, src + (lane + 32) * 16);
        if (lane < 4) cp16(dst + (lane + 64) * 16, src + (lane + 64) * 16);
    }
    cp_commit();

    if (small) {
        float ss = 0.0f;
        ss += s0; ss += s1;
        const float r = rms_inv(ss, a.eps);
        rs[t] = r;
        if (ub == 0) a.rs[(long long) k0 * a.srs + c0] = r;
        if (a.apply) gw[t] = 2.0f * sigmoid_f(gin / (float) HC);
    }
    __syncthreads();
    auto low = [&](const float (&v)[8], int k) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
            pv += v[2 * c]; pv += v[2 * c + 1];
            sum = fmaf(rs[k * HC + c], pv, sum);
        }
        return sum;
    };
#pragma unroll
    for (int k = 0; k < TG; ++k) {
        float dx;
        const int qv = lo_quant(low(p[k], k), dx);
        q[k * kStQ + t] = (uint8_t) (int8_t) qv;
        if (lane == 0) d[k * kStD + warp] = dx;
    }
    if (inject) a.inj_out[(long long) k0 * a.sio + c0] = low(pi, k0);

    // a lane holds column dc for the streams s0 and s0 + 2 and the tokens 2 tig and 2 tig + 1
    const int g = lane >> 2, tig = lane & 3, dc = warp * 4 + (g & 3), st = g >> 2;
    float rv[2][2], bv[2], wn[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) wn[s] = a.wn[(st + 2 * s) * N + d0 + dc];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = 2 * tig + j;
        if (k < TG) {
#pragma unroll
            for (int s = 0; s < 2; ++s) rv[j][s] = a.R[(long long) k * a.sR + (st + 2 * s) * N + d0 + dc];
            if (a.apply) bv[j] = a.bo[(long long) k * a.sbo + d0 + dc];
        }
    }
    cp_wait<0>();
    __syncthreads();   // (the other warps' low-rank codes)
    const uint8_t *const w0 = sm + (st * 8 + warp) * 1088 + (g & 3) * 272, *const w1 = w0 + 2 * 8 * 1088;
    float part[4][2][2];   // pairs of blocks, stream, token
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int off = b * 34 + 2 + 4 * tig, qo = b * 32 + 4 * tig;
        const bool odd = (b & 1) != 0;
        const uint32_t a0 = codes4(w0, off, odd), a2 = codes4(w0, off + 16, odd), a1 = codes4(w1, off, odd), a3 = codes4(w1, off + 16, odd);
        const float dw0 = half_f(*reinterpret_cast<const uint16_t*>(w0 + b * 34)), dw1 = half_f(*reinterpret_cast<const uint16_t*>(w1 + b * 34));
        const uint32_t b0 = g < TG ? *reinterpret_cast<const uint32_t*>(q + g * kStQ + qo) : 0u, b1 = g < TG ? *reinterpret_cast<const uint32_t*>(q + g * kStQ + qo + 16) : 0u;
        int v[4] = {0, 0, 0, 0};
        gr_mma_s8(v, a0, a1, a2, a3, b0, b1);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float dx = 2 * tig + j < TG ? d[(2 * tig + j) * kStD + b] : 0.0f, x0 = dw0 * dx, x1 = dw1 * dx;
            part[b >> 1][0][j] = fmaf(x0, (float) v[j], odd ? part[b >> 1][0][j] : 0.0f);
            part[b >> 1][1][j] = fmaf(x1, (float) v[2 + j], odd ? part[b >> 1][1][j] : 0.0f);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = 2 * tig + j;
        float y[2] = {0.0f, 0.0f};
        if (k < TG) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const float dot = (part[0][s][j] + part[1][s][j]) + (part[2][s][j] + part[3][s][j]);
                float x = rv[j][s];
                if (a.apply) {
                    x = fmaf(bv[j], gw[k * HC + st + 2 * s], x);
                    a.R_out[(long long) k * a.sRo + (st + 2 * s) * N + d0 + dc] = x;
                }
                y[s] = __fmul_rn(x * wn[s] * rs[k * HC + st + 2 * s], sigmoid_f(dot));   // rounded before the sum, never one FMA
            }
        }
        const float o0 = __shfl_xor_sync(0xffffffffu, y[0], 16), o1 = __shfl_xor_sync(0xffffffffu, y[1], 16);
        if (st == 0 && k < TG) mix[k * kStM + dc] = (((0.0f + y[0]) + o0) + y[1] + o1) / (float) HC;   // streams 0, 1, 2, 3
    }
    __syncthreads();
    if (warp < TG) {
        const float xi = mix[warp * kStM + lane];
        a.mixed[(long long) warp * a.smx + d0 + lane] = xi;
        if (a.q8 != nullptr) q81_store(xi, reinterpret_cast<Q81Out*>(a.q8 + (long long) warp * a.sq8) + ub, lane);
    }
#else
    (void) a;
#endif
}

bool card_has_cp_async() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int k = known[dev].load(std::memory_order_acquire);
    if (k == 0) {
        int major = 0, smem = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
                        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && smem >= down2_bytes(8);
        if (!ok) (void) cudaGetLastError();
        known[dev].store(k = ok ? 2 : 1, std::memory_order_release);
    }
    return k == 2;
}
template <int TG>
bool launch_two_t(const HcArgs& h, cudaStream_t s) {
    static bool done_down[64] = {}, done_up[64] = {};
    const auto down = hc_down2_kernel<TG>;
    const auto up = hc_up2_kernel<TG>;
    return allow_smem(down, down2_bytes(TG), done_down) && allow_smem(up, up2_bytes(TG), done_up) &&
           launch(down, dim3((unsigned) (8 * (h.nrg + (h.has_inj ? 1 : 0)))), kTwoWarps * 32, (size_t) down2_bytes(TG), 1, s, h) &&
           launch(up, dim3((unsigned) UP_BLOCKS), 256, (size_t) up2_bytes(TG), 1, s, h);
}
bool launch_two(const HcArgs& h, cudaStream_t s) {
    switch (h.T) {
        case 1: return launch_two_t<1>(h, s);
        case 2: return launch_two_t<2>(h, s);
        case 3: return launch_two_t<3>(h, s);
        case 4: return launch_two_t<4>(h, s);
        case 5: return launch_two_t<5>(h, s);
        case 6: return launch_two_t<6>(h, s);
        case 7: return launch_two_t<7>(h, s);
        default: return launch_two_t<8>(h, s);
    }
}
