// ncx_latq8_sm86.cuh - the latent projections of the routed experts (down 768 x 3072, up 3072 x 768) straight from their Q8_0 weights (Ampere class, NCX_LATENT_Q8).
// Included by ncx_route_sm86.cuh inside namespace ncx, its helpers are used. The activations stay bf16.
// Layout of a matrix [N,K]: int8[N * K], then one fp16 scale per 32 weights; N * K / 32 * 34 bytes, as in the GGUF.
// k_front, k_up and k_rows share dot(): a row gets the same bits in a plain step and in a window of 2..8 rows. More rows: k_bf16, then the bf16 GEMM.
#pragma once

namespace latq8 {
using route86::b2f;

__device__ __forceinline__ const __half* scales(const int8_t* w, size_t n) { return reinterpret_cast<const __half*>(w + n); }

// eight int8 weights and their scale
struct W8 { uint2 q; float s; };
__device__ __forceinline__ W8 ld(const uint2* wr, const __half* ws, int lane, int b) { return W8{wr[lane + b * 32], __half2float(ws[b * 8 + (lane >> 2)])}; }
__device__ __forceinline__ float mac(const W8& w, const uint4& a, float acc) {
    const float2 a0 = b2f(a.x), a1 = b2f(a.y), a2 = b2f(a.z), a3 = b2f(a.w);
    auto q = [](uint32_t v, int i) { return (float)(int8_t)(v >> (8 * i)); };
    float t = q(w.q.x, 0) * a0.x;
    t = fmaf(q(w.q.x, 1), a0.y, t); t = fmaf(q(w.q.x, 2), a1.x, t); t = fmaf(q(w.q.x, 3), a1.y, t);
    t = fmaf(q(w.q.y, 0), a2.x, t); t = fmaf(q(w.q.y, 1), a2.y, t); t = fmaf(q(w.q.y, 2), a3.x, t); t = fmaf(q(w.q.y, 3), a3.y, t);
    return fmaf(t, w.s, acc);
}
// M rows of activations, G weight words per lane in flight; w holds the first G words
template <int K, int G, int M, typename ACT>
__device__ __forceinline__ void dot(const uint2* wr, const __half* ws, int lane, W8 (&w)[G], ACT act, float (&out)[M]) {
    constexpr int S = K / 256;
    static_assert(S % G == 0, "group size");
    #pragma unroll
    for (int m = 0; m < M; ++m) out[m] = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < S; b += G) {
        W8 n[G];
        if (b + G < S) {
            #pragma unroll
            for (int u = 0; u < G; ++u) n[u] = ld(wr, ws, lane, b + G + u);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u)
            #pragma unroll
            for (int m = 0; m < M; ++m) out[m] = mac(w[u], act(m, lane + (b + u) * 32), out[m]);
        #pragma unroll
        for (int u = 0; u < G; ++u) w[u] = n[u];
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) out[m] = route86::wsum(out[m]);
}

// route86::k_front with the down projection from Q8_0
template <int RB, int G>
__global__ void __launch_bounds__(RB * 32) k_front(const route86::Front a, const int8_t* down) {
    using namespace route86;
    constexpr int H = 3072, H4 = H / 4, NG = 512, ND = 768;
    __shared__ __align__(16) uint32_t s_a[H / 2];
    __shared__ float s_warp[8];
    __shared__ int s_last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * RB + warp;
    const bool gate = row < NG;
    const int rd = gate ? 0 : row - NG;
    const uint4* wg = reinterpret_cast<const uint4*>(a.wg + (size_t)(gate ? row : 0) * H);
    const uint2* wd = reinterpret_cast<const uint2*>(down + (size_t)rd * H);
    const __half* sd = scales(down, (size_t)ND * H) + (size_t)rd * (H / 32);
    uint4 w[G];
    W8 v[G];
    if (gate) {
        #pragma unroll
        for (int u = 0; u < G; ++u) w[u] = wg[lane + u * 32];
    } else {
        #pragma unroll
        for (int u = 0; u < G; ++u) v[u] = ld(wd, sd, lane, u);
    }
    {
        float4 x[3];
        float sq = 0.0f;
        if (tid < 256) {
            const float f0 = a.rp[0], f1 = a.rp[1], f2 = a.rp[2];
            const float4* st = reinterpret_cast<const float4*>(a.streams);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i = tid + k * 256;
                const float4 p = st[i], q = st[i + H4], r = st[i + 2 * H4];
                x[k].x = rnd(fmaf(p.x, f0, fmaf(q.x, f1, r.x * f2)));
                x[k].y = rnd(fmaf(p.y, f0, fmaf(q.y, f1, r.y * f2)));
                x[k].z = rnd(fmaf(p.z, f0, fmaf(q.z, f1, r.z * f2)));
                x[k].w = rnd(fmaf(p.w, f0, fmaf(q.w, f1, r.w * f2)));
                sq = fmaf(x[k].x, x[k].x, fmaf(x[k].y, x[k].y, fmaf(x[k].z, x[k].z, fmaf(x[k].w, x[k].w, sq))));
            }
        }
        inv_rms(s_warp, sq, tid, (float)H, a.eps);
        if (tid < 256) {
            const float ir = s_warp[0];
            const uint2* nw = reinterpret_cast<const uint2*>(a.nw);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int i = tid + k * 256;
                const uint2 n = nw[i];
                const float2 n0 = b2f(n.x), n1 = b2f(n.y);
                s_a[i * 2] = f2b(x[k].x * ir * n0.x, x[k].y * ir * n0.y);
                s_a[i * 2 + 1] = f2b(x[k].z * ir * n1.x, x[k].w * ir * n1.y);
            }
        }
        __syncthreads();
    }
    const uint4* sa = reinterpret_cast<const uint4*>(s_a);
    if (gate) {
        const float s = route86::dot<H, G>(wg, sa, lane, w);
        if (lane == 0) a.router[row] = s;
    } else {
        float s[1];
        dot<H, G, 1>(wd, sd, lane, v, [&](int, int j) { return sa[j]; }, s);
        if (lane == 0) a.latent[rd] = __float2bfloat16(s[0]);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_last = atomicAdd(a.count, 1) == (int)gridDim.x - 1;
        if (s_last) *a.count = 0;
    }
    __syncthreads();
    if (s_last) pick<RB>(a);
}

// route86::k_up from Q8_0
template <int RB>
__global__ void __launch_bounds__(RB * 32) k_up(const __nv_bfloat16* __restrict__ zn, const int8_t* __restrict__ up, const __nv_bfloat16* __restrict__ add,
                                                const float* __restrict__ wp, const float* __restrict__ rp, float* __restrict__ streams) {
    constexpr int H = 3072, L = 768;
    const int lane = threadIdx.x & 31, row = blockIdx.x * RB + (threadIdx.x >> 5);
    const uint2* wr = reinterpret_cast<const uint2*>(up + (size_t)row * L);
    const __half* ws = scales(up, (size_t)H * L) + (size_t)row * (L / 32);
    const uint4* za = reinterpret_cast<const uint4*>(zn);
    W8 w[3] = {ld(wr, ws, lane, 0), ld(wr, ws, lane, 1), ld(wr, ws, lane, 2)};
    const uint4 x[3] = {za[lane], za[lane + 32], za[lane + 64]};
    float e = 0.0f, s[3], fw[3], fr[3], d[1];
    if (lane == 0) {
        e = __bfloat162float(add[row]);
        #pragma unroll
        for (int i = 0; i < 3; ++i) { s[i] = streams[row + i * H]; fw[i] = wp[i]; fr[i] = rp[i]; }
    }
    d[0] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) d[0] = mac(w[i], x[i], d[0]);
    d[0] = route86::wsum(d[0]);
    if (lane == 0) {
        const float u = route86::rnd(d[0]) + e;
        #pragma unroll
        for (int i = 0; i < 3; ++i) streams[row + i * H] = fmaf(s[i], fr[i], fw[i] * u);
    }
}

// block 0: [wait for the host,] route86::k_mix; the others: k_up, weights and streams already requested while they wait for block 0
struct Mix { const float *y, *wts, *src; const int* pidx; const __nv_bfloat16* nw; int n; float eps; const volatile uint32_t* gate; uint32_t gseq; long long limit; volatile uint32_t* late; uint32_t seq; };
__device__ uint32_t x_mix;
template <int RB>
__global__ void __launch_bounds__(RB * 32) k_mixup(const Mix m, __nv_bfloat16* zn, const int8_t* __restrict__ up, const __nv_bfloat16* __restrict__ add,
                                                   const float* __restrict__ wp, const float* __restrict__ rp, float* __restrict__ streams) {
    constexpr int H = 3072, L = 768;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        if (m.gate) {
            if (tid == 0) {
                const long long t0 = clock64();
                bool ok;
                while (!(ok = *m.gate == m.gseq) && clock64() - t0 < m.limit) {}
                if (!ok) *m.late = m.gseq;
                __threadfence_system();
            }
            __syncthreads();
        }
        route86::mix_body(m.y, m.wts, m.src, m.pidx, m.n, m.nw, zn, m.eps);
        __threadfence();
        __syncthreads();
        if (tid == 0) *(volatile uint32_t*)&x_mix = m.seq;
        return;
    }
    const int lane = tid & 31, row = ((int)blockIdx.x - 1) * RB + (tid >> 5);
    const uint2* wr = reinterpret_cast<const uint2*>(up + (size_t)row * L);
    const __half* ws = scales(up, (size_t)H * L) + (size_t)row * (L / 32);
    W8 w[3] = {ld(wr, ws, lane, 0), ld(wr, ws, lane, 1), ld(wr, ws, lane, 2)};
    float e = 0.0f, s[3], fw[3], fr[3], d;
    if (lane == 0) {
        e = __bfloat162float(add[row]);
        #pragma unroll
        for (int i = 0; i < 3; ++i) { s[i] = streams[row + i * H]; fw[i] = wp[i]; fr[i] = rp[i]; }
    }
    if (tid == 0) { while (*(const volatile uint32_t*)&x_mix != m.seq) __nanosleep(64); __threadfence(); }
    __syncthreads();
    const uint4* za = reinterpret_cast<const uint4*>(zn);
    const uint4 x[3] = {za[lane], za[lane + 32], za[lane + 64]};
    d = 0.0f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) d = mac(w[i], x[i], d);
    d = route86::wsum(d);
    if (lane == 0) {
        const float u = route86::rnd(d) + e;
        #pragma unroll
        for (int i = 0; i < 3; ++i) streams[row + i * H] = fmaf(s[i], fr[i], fw[i] * u);
    }
}

// y[M,N] = x[M,K] W^T, M <= 8
template <int K, int M>
__global__ void __launch_bounds__(128) k_rows(const int8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int N) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const uint2* wr = reinterpret_cast<const uint2*>(w + (size_t)row * K);
    const __half* ws = scales(w, (size_t)N * K) + (size_t)row * (K / 32);
    W8 v[3] = {ld(wr, ws, lane, 0), ld(wr, ws, lane, 1), ld(wr, ws, lane, 2)};
    float s[M];
    dot<K, 3, M>(wr, ws, lane, v, [&](int m, int j) { return reinterpret_cast<const uint4*>(x + (size_t)m * K)[j]; }, s);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) y[(size_t)m * N + row] = __float2bfloat16(s[m]);
    }
}
template <int K> static void rows(const int8_t* w, const __nv_bfloat16* x, int M, int N, __nv_bfloat16* y, cudaStream_t st) {
    const int nb = (N + 3) / 4;
    switch (M) {
        case 1: k_rows<K, 1><<<nb, 128, 0, st>>>(w, x, y, N); break;
        case 2: k_rows<K, 2><<<nb, 128, 0, st>>>(w, x, y, N); break;
        case 3: k_rows<K, 3><<<nb, 128, 0, st>>>(w, x, y, N); break;
        case 4: k_rows<K, 4><<<nb, 128, 0, st>>>(w, x, y, N); break;
        case 5: k_rows<K, 5><<<nb, 128, 0, st>>>(w, x, y, N); break;
        case 6: k_rows<K, 6><<<nb, 128, 0, st>>>(w, x, y, N); break;
        case 7: k_rows<K, 7><<<nb, 128, 0, st>>>(w, x, y, N); break;
        default: k_rows<K, 8><<<nb, 128, 0, st>>>(w, x, y, N); break;
    }
}

// the whole matrix as bf16, the bits launch_decode_bf16 gives
__global__ void __launch_bounds__(256) k_bf16(const int8_t* __restrict__ w, int n, __nv_bfloat16* __restrict__ out) {
    const __half* sc = scales(w, (size_t)n);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = ((int)blockIdx.x * 4 + k) * 256 + (int)threadIdx.x;  // four weights each
        if (i >= n / 4) return;
        const uint32_t q = reinterpret_cast<const uint32_t*>(w)[i];
        const float s = __half2float(sc[i >> 3]);
        reinterpret_cast<uint2*>(out)[i] = make_uint2(route86::f2b(s * (float)(int8_t)q, s * (float)(int8_t)(q >> 8)), route86::f2b(s * (float)(int8_t)(q >> 16), s * (float)(int8_t)(q >> 24)));
    }
}
}  // namespace latq8

void launch_latq8_rows(const int8_t* w, const __nv_bfloat16* x, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    if (K == 3072) latq8::rows<3072>(w, x, M, N, y, st);
    else latq8::rows<768>(w, x, M, N, y, st);
}
void launch_latq8_bf16(const int8_t* w, int N, int K, __nv_bfloat16* out, cudaStream_t st) {
    const int n = N * K;
    latq8::k_bf16<<<(n / 4 + 1023) / 1024, 256, 0, st>>>(w, n, out);
}
