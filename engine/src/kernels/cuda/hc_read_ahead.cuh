// src/kernels/cuda/hc_read_ahead.cuh - STRATA_HC_FAST=7: the two launches of hc_read_two.cuh with less waiting, 1 to 8 tokens, sm_80 .. sm_89.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included by hc_read.cu behind hc_read_two.cuh.  The same numbers, bit for bit.  Against those kernels, on an RTX 3080 Ti:
//  - `down` takes four matrix rows a warp (half the loads of x) and multiplies while its weights still arrive.
//  - `up` runs on 16 warps, its rows lie free of bank conflicts, and every load from shared memory is as wide as it can be: a unit has 16 load lanes there.
//  - For 1 to 3 tokens the end of `down` brings the weights of `up` into the L2 cache (with more tokens the units are too busy for that to help).
// One launch for both, with a meeting point of all blocks in between, was built and was not faster.

constexpr int kAheadT = 3;
constexpr int kAheadRows = 4, kAheadWarps = 8;   // `down`: 32 matrix rows a block, four a warp
__host__ __device__ constexpr int ahead_down_bytes(int T) { return T * 4096 + T * 32 + kAheadWarps * kAheadRows * 1088 + kTwoPad; }

#if STRATA_HC_READ_BODY
// Nine groups of copies bring a warp's four pieces of 1088 bytes, 128 bytes of each at a time: the step over the columns 128 s .. + 127 needs the first s + 2
__device__ __forceinline__ void ask_down(uint8_t* to, const uint8_t* from, int lane, bool on) {
    const int f = lane >> 3, p = lane & 7;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        if (on && (i < 8 || p < 4)) cp16(to + f * 1088 + i * 128 + p * 16, from + (size_t) f * (D / 32 * 34) + i * 128 + p * 16);
        cp_commit();
    }
}
// the 128 matrix rows of an `up` block, 16 warps: a warp's 16 rows lie side by side, 8 rows times 4 words are 32 banks
__device__ __forceinline__ void ask_up(uint8_t* to, const uint8_t* wu, int d0, int warp16, int lane) {
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        const int i = warp16 + 16 * z;   // chunk i = four matrix rows, stream i / 8, columns 4 (i % 8) ..
        const uint8_t* src = wu + (size_t) ((i >> 3) * N + d0 + (i & 7) * 4) * 272;
        uint8_t* dst = to + ((i & 7) * 4 + (i >> 3)) * 1088;
        cp16(dst + lane * 16, src + lane * 16);
        cp16(dst + (lane + 32) * 16, src + (lane + 32) * 16);
        if (lane < 4) cp16(dst + (lane + 64) * 16, src + (lane + 64) * 16);
    }
    cp_commit();
}
// the products of four matrix rows and 1024 columns for all tokens.  LATER: groups of copies issued behind this warp's nine
template <int TG, int LATER, int P>
__device__ __forceinline__ void down_steps(const uint8_t* mine, const float4* xs, int lane, float (&acc)[P]) {
    auto step = [&]<int S>() {
        cp_wait<LATER + 7 - S>();
        __syncwarp();
        float4 wv[4];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int blk = (4 * S + (lane >> 3)) * 34;
            wv[f] = weights4(codes4(mine + f * 1088, blk + 2 + 4 * (lane & 7), (lane & 8) != 0), half_f(*reinterpret_cast<const uint16_t*>(mine + f * 1088 + blk)));
        }
#pragma unroll
        for (int k = 0; k < TG; ++k) {
            const float4 x = xs[k * 256 + 32 * S + lane];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                float z = acc[k * 4 + f];
                z = fmaf(wv[f].x, x.x, z); z = fmaf(wv[f].y, x.y, z);
                z = fmaf(wv[f].z, x.z, z); z = fmaf(wv[f].w, x.w, z);
                acc[k * 4 + f] = z;
            }
        }
    };
    step.template operator()<0>(); step.template operator()<1>(); step.template operator()<2>(); step.template operator()<3>();
    step.template operator()<4>(); step.template operator()<5>(); step.template operator()<6>(); step.template operator()<7>();
}
#endif

// `down`: 8 warps times 4 matrix rows (the inject rows: one warp) times 1024 columns
template <int TG>
__global__ void __launch_bounds__(kAheadWarps * 32, 1) hc_down_ahead_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    constexpr int RW = kAheadRows, NV = RW * TG, P = pow2_ceil(NV), PT = pow2_ceil(TG);
    extern __shared__ __align__(16) uint8_t sm[];
    float4* const xs = reinterpret_cast<float4*>(sm);
    float* const red = reinterpret_cast<float*>(sm + TG * 4096);
    uint8_t* const wm = sm + TG * 4096 + TG * 32;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int kc = blockIdx.x & 7, rg = blockIdx.x >> 3, c = kc >> 1, part8 = (warp + rg + 2 * c) & 7, at = part8 * 32 + lane, col = kc * 1024 + 4 * at;
    const bool inj = rg == a.nrg, bf = inj && a.inj_bf, worker = !inj || warp == 0;

    float4 r[TG], b[TG];
    float in[TG];
    const float4 gn = *reinterpret_cast<const float4*>(a.wn + col);
#pragma unroll
    for (int k = 0; k < TG; ++k) {
        r[k] = *reinterpret_cast<const float4*>(a.R + (long long) k * a.sR + col);
        if (a.apply) {
            b[k] = *reinterpret_cast<const float4*>(a.bo + (long long) k * a.sbo + (col & (N - 1)));
            in[k] = a.inj[(long long) k * a.sinj + c];
        }
    }
    __syncthreads();   // every warp has asked for its own data: none of it queues behind another warp's weights
    uint8_t* const mine = wm + warp * RW * 1088;
    if (bf) {
        for (int i = t; i < 512; i += kAheadWarps * 32) cp16(wm + i * 16, a.wi + (size_t) (i >> 7) * (D * 2) + kc * 2048 + (i & 127) * 16);
        cp_commit();
    } else {
        ask_down(mine, (inj ? a.wi : a.wd + (size_t) (rg * a.rows + warp * RW) * (D / 32 * 34)) + kc * 1088, lane, worker);
    }

    // R' = R + bo * 2 sigmoid(inj / 4), its squares, and x = R' * w_norm
    float sp[PT];
#pragma unroll
    for (int k = 0; k < PT; ++k) sp[k] = 0.0f;
#pragma unroll
    for (int k = 0; k < TG; ++k) {
        float4 v = r[k];
        if (a.apply) {
            const float gw = 2.0f * sigmoid_f(in[k] / (float) HC);
            v.x = fmaf(b[k].x, gw, v.x); v.y = fmaf(b[k].y, gw, v.y);
            v.z = fmaf(b[k].z, gw, v.z); v.w = fmaf(b[k].w, gw, v.w);
        }
        if (rg == 0) sp[k] = ssp4(v);
        xs[k * 256 + at] = make_float4(v.x * gn.x, v.y * gn.y, v.z * gn.z, v.w * gn.w);
    }
    if (rg == 0) {
        const float v = tsum<PT>(sp, lane);
        const int k = tsum_token<PT>(lane);
        if (lane == tsum_lane<PT>(k) && k < TG) red[k * 8 + part8] = v;
    }
    __syncthreads();
    if (rg == 0 && t < TG) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[t * 8 + w];
        a.ssg[(size_t) t * 8 + kc] = s;
    }
    if (bf) { cp_wait<0>(); __syncthreads(); }
    if (!worker) return;

    float acc[P];
#pragma unroll
    for (int i = 0; i < P; ++i) acc[i] = 0.0f;
    if (bf) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float4 wv[RW];
#pragma unroll
            for (int f = 0; f < RW; ++f) {
                const uint2 v = *reinterpret_cast<const uint2*>(wm + f * 2048 + 256 * s + 8 * lane);
                wv[f] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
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
    } else {
        down_steps<TG, 0>(mine, xs, lane, acc);
    }
    const float v = tsum<P>(acc, lane);
    const int i = tsum_token<P>(lane);
    if (lane == tsum_lane<P>(i) && i < NV) a.part[((size_t) (i / RW) * PR + (inj ? LR : rg * a.rows) + warp * RW + i % RW) * 8 + kc] = v;
    if (TG <= kAheadT) {   // this block's share of the weights of `up` into the L2 cache, while the memory would have nothing to do
        constexpr int lines = LR * (D / 32 * 34) / 64;
        for (int i = blockIdx.x * 256 + t; i < lines; i += 8 * a.nrg * 256) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(a.wu + (size_t) i * 64));
    }
#else
    (void) a;
#endif
}

// `up`: 64 blocks of 32 columns times the four streams, two halves of 8 warps.  Shared memory: the 128 matrix rows as they come, then per token the codes and
// scales of the low-rank values, rs, the gate of the pending write, the result, and what the halves hand each other.  Warp w of a half owns four columns of all
// streams: 16 matrix rows, one tensor core row block.  Half h takes the blocks 4 h .. 4 h + 3 of each row, then the tokens with k % 2 = h.
constexpr int kUp3W = 128 * 272 + kTwoPad, kUp3X = 16 * 2 * 128;
__host__ __device__ constexpr int ahead_up_work(int T) { return kUp3X + T * (kStQ + (kStD + HC + HC + kStM) * 4); }
__host__ __device__ constexpr int ahead_up_bytes(int T) { return kUp3W + ahead_up_work(T); }

#if STRATA_HC_READ_BODY
// silu and int8 codes of one warp's 32 low-rank values for M tokens side by side (lo_quant's arithmetic)
template <int M>
__device__ __forceinline__ void lo_quant_n(const float (&sum)[M], float (&scale)[M], int (&code)[M]) {
    float xv[M], amax[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { const float x = sum[m] / (float) HC; xv[m] = x / (1.0f + __expf(-x)); amax[m] = fabsf(xv[m]); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int m = 0; m < M; ++m) amax[m] = fmaxf(amax[m], __shfl_xor_sync(0xffffffffu, amax[m], o));
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float dx = amax[m] * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        const int qv = dx > 0.0f ? rn_int(__fmul_rn(xv[m], inv)) : 0;
        scale[m] = dx;
        code[m] = max(-127, min(127, qv));
    }
}
#endif

template <int TG>
__global__ void __launch_bounds__(512, 1) hc_up_ahead_kernel(const HcArgs a) {
#if STRATA_HC_READ_BODY
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t *const wm = sm, *const work = sm + kUp3W;
    constexpr int M = (TG + 1) / 2;
    float* const ex = reinterpret_cast<float*>(work);
    uint8_t* const q = work + kUp3X;
    float* const d = reinterpret_cast<float*>(q + TG * kStQ);
    float *const rs = d + TG * kStD, *const gw = rs + TG * HC, *const mix = gw + TG * HC;
    const int t = threadIdx.x, lane = t & 31, half = t >> 8, warp = (t >> 5) & 7, ub = blockIdx.x, d0 = ub * 32;

    // the tokens' own data first: the sums of squares, the gates, and this warp's 32 low-rank rows of its tokens
    const bool small = t < TG * HC;
    const int k0 = t >> 2, c0 = t & 3;
    float s0 = 0.0f, s1 = 0.0f, gin = 0.0f;
    float4 pi[2], p[M][2];
    if (small) {
        s0 = a.ssg[(size_t) k0 * 8 + 2 * c0]; s1 = a.ssg[(size_t) k0 * 8 + 2 * c0 + 1];
        if (a.apply) gin = a.inj[(long long) k0 * a.sinj + c0];
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < 2; ++j) p[m][j] = 2 * m + half < TG ? reinterpret_cast<const float4*>(a.part + ((size_t) (2 * m + half) * PR + (t & 255)) * 8)[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const bool inject = ub == 0 && a.has_inj && small;
    if (inject) {
#pragma unroll
        for (int j = 0; j < 2; ++j) pi[j] = reinterpret_cast<const float4*>(a.part + ((size_t) k0 * PR + LR + c0) * 8)[j];
    }
    // a lane holds column dc for the streams st and st + 2 and the token k
    const int g = lane >> 2, tig = lane & 3, dc = warp * 4 + (g & 3), st = g >> 2, k = 2 * tig + half;
    float rv[2], bv = 0.0f, wn[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        wn[s] = a.wn[(st + 2 * s) * N + d0 + dc];
        if (k < TG) rv[s] = a.R[(long long) k * a.sR + (st + 2 * s) * N + d0 + dc];
    }
    if (k < TG && a.apply) bv = a.bo[(long long) k * a.sbo + d0 + dc];
    __syncthreads();   // every warp has asked for its own data: none of it queues behind another warp's weights
    ask_up(wm, a.wu, d0, t >> 5, lane);

    if (small) {
        float ss = 0.0f;
        ss += s0; ss += s1;
        const float r = rms_inv(ss, a.eps);
        rs[t] = r;
        if (ub == 0) a.rs[(long long) k0 * a.srs + c0] = r;
        if (a.apply) gw[t] = 2.0f * sigmoid_f(gin / (float) HC);
    }
    __syncthreads();
    auto low = [&](const float4 (&v)[2], int kk) {   // (0 + half 0) + half 1 of each stream
        float sum = fmaf(rs[kk * HC], (0.0f + v[0].x) + v[0].y, 0.0f);
        sum = fmaf(rs[kk * HC + 1], (0.0f + v[0].z) + v[0].w, sum);
        sum = fmaf(rs[kk * HC + 2], (0.0f + v[1].x) + v[1].y, sum);
        return fmaf(rs[kk * HC + 3], (0.0f + v[1].z) + v[1].w, sum);
    };
    float sum[M], dx[M];
    int qv[M];
#pragma unroll
    for (int m = 0; m < M; ++m) sum[m] = low(p[m], min(2 * m + half, TG - 1));
    lo_quant_n<M>(sum, dx, qv);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int kk = 2 * m + half;
        if (kk >= TG) break;
        q[kk * kStQ + (t & 255)] = (uint8_t) (int8_t) qv[m];
        if (lane == 0) d[kk * kStD + warp] = dx[m];
    }
    if (inject) a.inj_out[(long long) k0 * a.sio + c0] = low(pi, k0);
    cp_wait<0>();
    __syncthreads();   // (the other warps' low-rank codes)
    const uint8_t *const w0 = wm + warp * 4 * 1088 + g * 272 + half * 136, *const w1 = w0 + 8 * 272;
    float part[2][2][2];   // pairs of blocks, stream, token
    float4 e[2];           // the low-rank scales of my four blocks, for two tokens
#pragma unroll
    for (int j = 0; j < 2; ++j) e[j] = 2 * tig + j < TG ? *reinterpret_cast<const float4*>(d + (2 * tig + j) * kStD + 4 * half) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // the codes 8 tig .. + 7 of block b of a row that starts 8 h bytes behind a multiple of 16: 34 b + 2 is 2, 4, 6, 0 behind a multiple of 8
    auto codes8 = [&](const uint8_t* row, int b) {
        const uint8_t* const at = row + (34 * b + 2 & ~3) + 8 * tig;
        if (b == 0) { const uint2 u = *reinterpret_cast<const uint2*>(at); const uint32_t w = *reinterpret_cast<const uint32_t*>(at + 8); return make_uint2(__funnelshift_r(u.x, u.y, 16u), __funnelshift_r(u.y, w, 16u)); }
        if (b == 1) return make_uint2(*reinterpret_cast<const uint32_t*>(at), *reinterpret_cast<const uint32_t*>(at + 4));
        if (b == 2) { const uint32_t w = *reinterpret_cast<const uint32_t*>(at); const uint2 u = *reinterpret_cast<const uint2*>(at + 4); return make_uint2(__funnelshift_r(w, u.x, 16u), __funnelshift_r(u.x, u.y, 16u)); }
        return *reinterpret_cast<const uint2*>(at);
    };
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const bool odd = (b & 1) != 0;
        const uint2 u = codes8(w0, b), w = codes8(w1, b), x = g < TG ? *reinterpret_cast<const uint2*>(q + g * kStQ + (4 * half + b) * 32 + 8 * tig) : make_uint2(0u, 0u);
        const float dw0 = half_f(*reinterpret_cast<const uint16_t*>(w0 + b * 34)), dw1 = half_f(*reinterpret_cast<const uint16_t*>(w1 + b * 34));
        int v[4] = {0, 0, 0, 0};
        gr_mma_s8(v, u.x, w.x, u.y, w.y, x.x, x.y);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float ej = b == 0 ? e[j].x : b == 1 ? e[j].y : b == 2 ? e[j].z : e[j].w, x0 = dw0 * ej, x1 = dw1 * ej;
            part[b >> 1][0][j] = fmaf(x0, (float) v[j], odd ? part[b >> 1][0][j] : 0.0f);
            part[b >> 1][1][j] = fmaf(x1, (float) v[2 + j], odd ? part[b >> 1][1][j] : 0.0f);
        }
    }
    float own[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {   // my half of the other half's token goes over, its half of mine comes back
        const float s0h = part[0][s][0] + part[1][s][0], s1h = part[0][s][1] + part[1][s][1];
        own[s] = half ? s1h : s0h;
        ex[((t >> 5) * 2 + s) * 32 + lane] = half ? s0h : s1h;
    }
    __syncthreads();
    float y[2] = {0.0f, 0.0f};
    if (k < TG) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float dot = own[s] + ex[(((t >> 5) ^ 8) * 2 + s) * 32 + lane];
            float x = rv[s];
            if (a.apply) {
                x = fmaf(bv, gw[k * HC + st + 2 * s], x);
                a.R_out[(long long) k * a.sRo + (st + 2 * s) * N + d0 + dc] = x;
            }
            y[s] = __fmul_rn(x * wn[s] * rs[k * HC + st + 2 * s], sigmoid_f(dot));   // rounded before the sum, never one FMA
        }
    }
    const float o0 = __shfl_xor_sync(0xffffffffu, y[0], 16), o1 = __shfl_xor_sync(0xffffffffu, y[1], 16);
    if (st == 0 && k < TG) mix[k * kStM + dc] = (((0.0f + y[0]) + o0) + y[1] + o1) / (float) HC;   // streams 0, 1, 2, 3
    __syncthreads();
    const int out = t >> 5;
    if (out < TG) {
        const float xi = mix[out * kStM + lane];
        a.mixed[(long long) out * a.smx + d0 + lane] = xi;
        if (a.q8 != nullptr) q81_store(xi, reinterpret_cast<Q81Out*>(a.q8 + (long long) out * a.sq8) + ub, lane);
    }
#else
    (void) a;
#endif
}

template <int TG>
bool launch_ahead_t(const HcArgs& h, cudaStream_t s) {
    static bool done_down[64] = {}, done_up[64] = {};
    const auto down = hc_down_ahead_kernel<TG>;
    const auto up = hc_up_ahead_kernel<TG>;
    return allow_smem(down, ahead_down_bytes(TG), done_down) && allow_smem(up, ahead_up_bytes(TG), done_up) &&
           launch(down, dim3((unsigned) (8 * (h.nrg + (h.has_inj ? 1 : 0)))), kAheadWarps * 32, (size_t) ahead_down_bytes(TG), 1, s, h) &&
           launch(up, dim3((unsigned) UP_BLOCKS), 512, (size_t) ahead_up_bytes(TG), 1, s, h);
}
bool launch_ahead(const HcArgs& h, cudaStream_t s) {
    switch (h.T) {
        case 1: return launch_ahead_t<1>(h, s);
        case 2: return launch_ahead_t<2>(h, s);
        case 3: return launch_ahead_t<3>(h, s);
        case 4: return launch_ahead_t<4>(h, s);
        case 5: return launch_ahead_t<5>(h, s);
        case 6: return launch_ahead_t<6>(h, s);
        case 7: return launch_ahead_t<7>(h, s);
        default: return launch_ahead_t<8>(h, s);
    }
}
