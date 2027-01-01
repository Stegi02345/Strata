// ncx_route_sm86.cuh - the bf16 path in front of and behind the routed experts of one decode row (Ampere class, NCX_OPT 262144).
// Included by ncx_kernels.cu behind the biased router top-k (its helpers are used), inside namespace ncx. Every value keeps the operation order of the kernels it replaces.
//   front: wide read + norm of the shortcut, router gate, latent down projection, biased top-k and the hand-over to the host in ONE launch.
//          Every block computes the norm itself; the block that finishes last (atomic counter) picks the experts and posts ids + latent.
//   tail:  CPU rows + combine + norm in one block, then up projection + residual write in one launch.
#pragma once

#if !defined(STRATA_USE_HIP)
namespace route86 {

__device__ __forceinline__ float wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float2 b2f(uint32_t p) { return make_float2(__uint_as_float(p << 16), __uint_as_float(p & 0xffff0000u)); }
__device__ __forceinline__ uint32_t f2b(float a, float b) {
    const __nv_bfloat16 x = __float2bfloat16(a), y = __float2bfloat16(b);
    return (uint32_t)__bfloat16_as_ushort(x) | ((uint32_t)__bfloat16_as_ushort(y) << 16);
}
__device__ __forceinline__ float rnd(float x) { return __bfloat162float(__float2bfloat16(x)); }
// one step of k_bf16_gemv_m1: two chains of four products
__device__ __forceinline__ void mac(const uint4& w, const uint4& a, float& c0, float& c1) {
    const float2 w0 = b2f(w.x), a0 = b2f(a.x), w1 = b2f(w.y), a1 = b2f(a.y), w2 = b2f(w.z), a2 = b2f(a.z), w3 = b2f(w.w), a3 = b2f(a.w);
    c0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, c0))));
    c1 = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, c1))));
}
// rows of W (K inputs) times the staged activation row, G words per lane in flight; w holds the first G words
template <int K, int G>
__device__ __forceinline__ float dot(const uint4* wr, const uint4* sa, int lane, uint4 (&w)[G]) {
    constexpr int S = K / 256;
    static_assert(S % G == 0, "group size");
    float c0 = 0.0f, c1 = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < S; b += G) {
        uint4 n[G];
        if (b + G < S) {
            #pragma unroll
            for (int u = 0; u < G; ++u) n[u] = wr[lane + (b + G + u) * 32];
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) mac(w[u], sa[lane + (b + u) * 32], c0, c1);
        #pragma unroll
        for (int u = 0; u < G; ++u) w[u] = n[u];
    }
    return wsum(c0 + c1);
}
// 1 / rms from the 8 warp sums, as in k_wide_read_rmsnorm_v4 / k_rmsnorm_tmpl (their file is built with fast math: approximate division)
__device__ __forceinline__ void inv_rms(float* s_warp, float sumsq, int tid, float H, float eps) {
    const int warp = tid >> 5;
    if (warp < 8) sumsq = wsum(sumsq);
    if (warp < 8 && (tid & 31) == 0) s_warp[warp] = sumsq;
    __syncthreads();
    if (warp == 0) {
        const float t = wsum(tid < 8 ? s_warp[tid] : 0.0f);
        if (tid == 0) s_warp[0] = rsqrtf(__fdividef(t, H) + eps);
    }
    __syncthreads();
}

struct Front {
    const float *streams, *rp;
    const __nv_bfloat16 *nw, *wg, *wd;
    float* router;
    __nv_bfloat16* latent;
    const float* bias;
    const ExpDesc* tab;
    float cache_bias, scale, eps;
    int32_t* ids;
    float* wts;
    int* count;
    int* h_ids;       // null: no hand-over
    uint32_t* h_lat;
    volatile uint32_t* flag;
    uint32_t seq;
};

// top 10 of 512 by (key, lower id first), the ranking of k_ncx_biased_router_topk with keep = 0: every warp ranks its 32 candidates,
// then the 16 sorted lists are merged pairwise (list l holds lower ids than list l + 1, so a tie goes to the lower list)
template <int RB>
__device__ __forceinline__ void pick(const Front& a) {
    constexpr int KT = 10, NL = 16;
    __shared__ float s_v[2][NL * KT], s_s[NL * 32];
    __shared__ int s_i[2][NL * KT];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int u = warp; u < NL; u += RB) {
        const int e = u * 32 + lane;
        const float sc = ncx_b_sigmoid(a.router[e]);
        float b = a.bias ? a.bias[e] : 0.0f;
        if ((__float_as_uint(b) & 0x7FFFFFFFu) > 0x7F800000u) b = 0.0f;
        const float v = ncx_b_sanitize(sc + b + (a.tab && a.tab[e].base != nullptr ? a.cache_bias : 0.0f));
        int r = 0;
        #pragma unroll
        for (int o = 1; o < 32; ++o) {
            const float w = __shfl_xor_sync(0xffffffffu, v, o);
            r += (w > v || (w == v && (lane ^ o) < lane)) ? 1 : 0;
        }
        s_s[e] = sc;
        if (r < KT) { s_v[0][u * KT + r] = v; s_i[0][u * KT + r] = e; }
    }
    __syncthreads();
    const int l0 = tid / KT, p0 = tid - l0 * KT;
    #pragma unroll 1
    for (int n = NL, b = 0; n > 1; n >>= 1, b ^= 1) {
        if (l0 < n) {
            const float v = s_v[b][tid];
            const int e = s_i[b][tid], o = l0 ^ 1;
            float w[KT];
            #pragma unroll
            for (int k = 0; k < KT; ++k) w[k] = s_v[b][o * KT + k];
            int r = p0;
            #pragma unroll
            for (int k = 0; k < KT; ++k) r += (w[k] > v || (w[k] == v && o < l0)) ? 1 : 0;
            if (r < KT) { s_v[b ^ 1][(l0 >> 1) * KT + r] = v; s_i[b ^ 1][(l0 >> 1) * KT + r] = e; }
        }
        __syncthreads();
    }
    if (tid == 0) {  // four merges: the result is back in buffer 0
        float w[KT], sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < KT; ++k) w[k] = s_s[s_i[0][k]];
        #pragma unroll
        for (int k = 0; k < KT; ++k) sum += w[k];
        const float inv = (sum > 0.0f) ? (a.scale / sum) : 0.0f;
        #pragma unroll
        for (int k = 0; k < KT; ++k) a.wts[k] = w[k] * inv;
    }
    if (tid < KT) a.ids[tid] = s_i[0][tid];
    if (a.h_ids) {  // k_post_ids
        if (tid < KT) a.h_ids[tid] = s_i[0][tid];
        #pragma unroll
        for (int i = tid; i < 384; i += RB * 32) a.h_lat[i] = reinterpret_cast<const uint32_t*>(a.latent)[i];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) *a.flag = a.seq;
    }
}

template <int RB, int G>
__global__ void __launch_bounds__(RB * 32) k_front(const Front a) {
    constexpr int H = 3072, H4 = H / 4, NG = 512, ND = 768;
    __shared__ __align__(16) uint32_t s_a[H / 2];
    __shared__ float s_warp[8];
    __shared__ int s_last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * RB + warp;
    const uint4* wr = reinterpret_cast<const uint4*>(row < NG ? a.wg + (size_t)row * H : a.wd + (size_t)(row - NG) * H);
    uint4 w[G];
    #pragma unroll
    for (int u = 0; u < G; ++u) w[u] = wr[lane + u * 32];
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
    const float s = dot<H, G>(wr, reinterpret_cast<const uint4*>(s_a), lane, w);
    if (lane == 0) {
        if (row < NG) a.router[row] = s;
        else a.latent[row - NG] = __float2bfloat16(s);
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

// k_scatter_rows (n rows of the CPU) + k_expert_combine + k_rmsnorm_tmpl
__device__ __forceinline__ void mix_body(const float* __restrict__ y, const float* __restrict__ wts, const float* __restrict__ src, const int* __restrict__ pidx, int n,
                                             const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps) {
    constexpr int KT = 10, L = 768;
    __shared__ int s_r[KT];
    __shared__ float s_warp[8];
    const int tid = threadIdx.x;
    if (tid >= 256) {  // block of 512 threads (latq8::k_mixup): only the barriers
        if (n > 0) { __syncthreads(); __syncthreads(); }
        inv_rms(s_warp, 0.0f, tid, (float)L, eps);
        return;
    }
    if (n > 0) {
        if (tid < KT) s_r[tid] = -1;
        __syncthreads();
        if (tid < n) s_r[pidx[tid]] = tid;
        __syncthreads();
    }
    float v[KT][3], x[3], sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < KT; ++k) {
        const int r = n > 0 ? s_r[k] : -1;
        const float* p = r >= 0 ? src + r * L : y + k * L;
        #pragma unroll
        for (int i = 0; i < 3; ++i) v[k][i] = p[tid + i * 256];
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < KT; ++k) if (wts[k] != 0.0f) acc = fmaf(v[k][i], wts[k], acc);
        x[i] = rnd(acc);
        sq = fmaf(x[i], x[i], sq);
    }
    inv_rms(s_warp, sq, tid, (float)L, eps);
    #pragma unroll
    for (int i = 0; i < 3; ++i) out[tid + i * 256] = __float2bfloat16(x[i] * s_warp[0] * __bfloat162float(nw[tid + i * 256]));
}

__global__ void __launch_bounds__(256) k_mix(const float* __restrict__ y, const float* __restrict__ wts, const float* __restrict__ src, const int* __restrict__ pidx, int n,
                                             const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps) { mix_body(y, wts, src, pidx, n, nw, out, eps); }
__global__ void __launch_bounds__(256) k_mix_dyn(const float* __restrict__ y, const float* __restrict__ wts, const float* __restrict__ src, const int* __restrict__ pidx, const volatile int* n,
                                                 const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps) { mix_body(y, wts, src, pidx, *n, nw, out, eps); }

// k_bf16_gemv_m1 (3072 x 768) + k_wide_write_v4 with the shared expert as second update
template <int RB>
__global__ void __launch_bounds__(RB * 32) k_up(const __nv_bfloat16* __restrict__ zn, const __nv_bfloat16* __restrict__ wu, const __nv_bfloat16* __restrict__ add,
                                                const float* __restrict__ wp, const float* __restrict__ rp, float* __restrict__ streams) {
    constexpr int H = 3072, L = 768;
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.x * RB + (tid >> 5);
    const uint4* wr = reinterpret_cast<const uint4*>(wu + (size_t)row * L);
    const uint4* za = reinterpret_cast<const uint4*>(zn);
    const uint4 w0 = wr[lane], w1 = wr[lane + 32], w2 = wr[lane + 64], a0 = za[lane], a1 = za[lane + 32], a2 = za[lane + 64];
    float e = 0.0f, s[3], fw[3], fr[3];
    if (lane == 0) {
        e = __bfloat162float(add[row]);
        #pragma unroll
        for (int i = 0; i < 3; ++i) { s[i] = streams[row + i * H]; fw[i] = wp[i]; fr[i] = rp[i]; }
    }
    float c0 = 0.0f, c1 = 0.0f;
    mac(w0, a0, c0, c1);
    mac(w1, a1, c0, c1);
    mac(w2, a2, c0, c1);
    const float d = wsum(c0 + c1);
    if (lane == 0) {
        const float u = rnd(d) + e;
        #pragma unroll
        for (int i = 0; i < 3; ++i) streams[row + i * H] = fmaf(s[i], fr[i], fw[i] * u);
    }
}

}  // namespace route86
#include "ncx_latq8_sm86.cuh"  // the same with the Q8_0 weights of the latent projections (down_q / up_q below)

// false: not this card / shape / setting, the caller keeps the separate launches
bool launch_route_front_sm86(const float* streams, const float* read_param, const __nv_bfloat16* norm_w, const __nv_bfloat16* gate, const __nv_bfloat16* down,
                             const float* bias, const ExpDesc* tab_layer, float cache_bias, float routed_scale, float eps, int H, int L, int E, int K,
                             float* router, __nv_bfloat16* latent, int32_t* ids, float* wts, int* h_ids, void* h_lat, void* flag, uint32_t seq, cudaStream_t st, const int8_t* down_q) {
    static const bool keep = std::getenv("NCX_CACHE_BIAS_KEEP") && std::atoi(std::getenv("NCX_CACHE_BIAS_KEEP")) > 0;
    if (H != 3072 || L != 768 || E != 512 || K != 10 || keep || !gin86::is_ampere()) return false;
    static int* counts[16] = {};  // per device
    static bool fails[16] = {};
    const int dev = iqtrunk::cur_dev();
    int*& count = counts[dev];
    bool& failed = fails[dev];
    if (!count) {
        if (failed) return false;
        if (cudaMalloc(&count, sizeof(int)) != cudaSuccess || cudaMemset(count, 0, sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); count = nullptr; failed = true; return false; }
        std::fprintf(stderr, "[ncx] routed branch decode: fused Ampere kernels (NCX_OPT 262144)\n");
    }
    const route86::Front a{streams, read_param, norm_w, gate, down, router, latent, bias, tab_layer, cache_bias, routed_scale, eps, ids, wts, count,
                           h_ids, (uint32_t*)h_lat, (volatile uint32_t*)flag, seq};
    if (down_q) latq8::k_front<16, 3><<<(E + L) / 16, 512, 0, st>>>(a, down_q);
    else route86::k_front<16, 3><<<(E + L) / 16, 512, 0, st>>>(a);
    return true;
}
// [wait for the host +] mix + up projection + stream write in one launch
void launch_route_mixup_sm86(const float* y, const float* wts, const float* cpu_rows, const int* cpu_idx, int n, const __nv_bfloat16* norm_w, __nv_bfloat16* zn, float eps, const void* gate, uint32_t gseq,
                             long long limit, void* late, const int8_t* up_q, const __nv_bfloat16* add, const float* wp, const float* rp, float* streams, cudaStream_t st) {
    static uint32_t seq = 0;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] routed tail decode: wait + mix + up projection in one launch (NCX_MIXUP)\n"); }
    if (++seq == 0) seq = 1;
    const latq8::Mix m{y, wts, cpu_rows, cpu_idx, norm_w, n, eps, (const volatile uint32_t*)gate, gseq, limit, (volatile uint32_t*)late, seq};
    latq8::k_mixup<16><<<1 + 3072 / 16, 512, 0, st>>>(m, zn, up_q, add, wp, rp, streams);
}
bool route_tail_sm86_ok(int H, int L, int K) { return H == 3072 && L == 768 && K == 10 && gin86::is_ampere(); }
void launch_route_mix_sm86(const float* y, const float* wts, const float* cpu_rows, const int* cpu_idx, int n, const __nv_bfloat16* norm_w, __nv_bfloat16* out, float eps, cudaStream_t st) {
    route86::k_mix<<<1, 256, 0, st>>>(y, wts, cpu_rows, cpu_idx, n, norm_w, out, eps);
}
void launch_route_mix_dyn_sm86(const float* y, const float* wts, const float* cpu_rows, const int* cpu_idx, const void* n, const __nv_bfloat16* norm_w, __nv_bfloat16* out, float eps, cudaStream_t st) {
    route86::k_mix_dyn<<<1, 256, 0, st>>>(y, wts, cpu_rows, cpu_idx, (const volatile int*)n, norm_w, out, eps);
}
void launch_route_up_sm86(const __nv_bfloat16* zn, const __nv_bfloat16* up, const __nv_bfloat16* add, const float* wp, const float* rp, float* streams, cudaStream_t st, const int8_t* up_q) {
    if (up_q) latq8::k_up<16><<<3072 / 16, 512, 0, st>>>(zn, up_q, add, wp, rp, streams);
    else route86::k_up<16><<<3072 / 16, 512, 0, st>>>(zn, up, add, wp, rp, streams);
}
#else
bool launch_route_front_sm86(const float*, const float*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const ExpDesc*, float, float, float, int, int, int, int,
                             float*, __nv_bfloat16*, int32_t*, float*, int*, void*, void*, uint32_t, cudaStream_t, const int8_t*) { return false; }
bool route_tail_sm86_ok(int, int, int) { return false; }
void launch_route_mix_sm86(const float*, const float*, const float*, const int*, int, const __nv_bfloat16*, __nv_bfloat16*, float, cudaStream_t) {}
void launch_route_up_sm86(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const float*, const float*, float*, cudaStream_t, const int8_t*) {}
void launch_latq8_rows(const int8_t*, const __nv_bfloat16*, int, int, int, __nv_bfloat16*, cudaStream_t) {}
void launch_latq8_bf16(const int8_t*, int, int, __nv_bfloat16*, cudaStream_t) {}
#endif
