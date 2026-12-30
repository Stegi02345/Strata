// ncx_dsa_sm86.cuh - one-row (decode) DSA layer for the Ampere class: 6 launches (10 with the index search) instead of 15 (18 to 28).
// Included by ncx_kernels.cu after ncx_topk_par.cuh. Every value is computed with the operation order of the kernels it replaces: bit-identical.
// The replaced kernels are built with --use_fast_math, this file is not: hence __expf / __fdividef.
//   k_norm   stream read + RMS norm, also leaves the row quantised (Q8_1) in the trunk slot
//   k_proj   q (Q8_0), k, v, index key / query / head weights in one launch; k, v and the index key go straight into the KV cache
//   k_score, k_radix, k_count, k_emit   index scores + ordered top-k; every block searches the histograms itself, so no launch in between
//   k_mqa, k_merge, k_out   attention, merge + quantisation, output projection (Q8_0) + stream write
#pragma once
#include <cfloat>

#if !defined(STRATA_USE_HIP)
namespace ncx {
namespace dsa86 {

typedef __nv_bfloat16 bf16;
constexpr int KX = 3072;

__device__ __forceinline__ float2 b2(uint32_t w) { return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)); }
__device__ __forceinline__ uint32_t pk(float a, float b) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(b)) << 16);
}
__device__ __forceinline__ float wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float rnd(float x) { return __bfloat162float(__float2bfloat16(x)); }

// k_wide_read_rmsnorm_v4 (H = 3072, prebaked factors) with all loads in flight at once + k_iq_quant_act<false>
__global__ void __launch_bounds__(256) k_norm(const float* __restrict__ streams, const float* __restrict__ rp, const bf16* __restrict__ nw,
                                              bf16* __restrict__ out, float eps, int8_t* __restrict__ xq, float2* __restrict__ xd) {
    __shared__ float s_w[8];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float4* st = reinterpret_cast<const float4*>(streams);
    const float f0 = rp[0], f1 = rp[1], f2 = rp[2];
    uint2 w[3];
    float4 a[3], b[3], c[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        w[k] = reinterpret_cast<const uint2*>(nw)[i];
        a[k] = st[i]; b[k] = st[i + KX / 4]; c[k] = st[i + KX / 2];
    }
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float4 m;
        m.x = rnd(fmaf(a[k].x, f0, fmaf(b[k].x, f1, c[k].x * f2)));
        m.y = rnd(fmaf(a[k].y, f0, fmaf(b[k].y, f1, c[k].y * f2)));
        m.z = rnd(fmaf(a[k].z, f0, fmaf(b[k].z, f1, c[k].z * f2)));
        m.w = rnd(fmaf(a[k].w, f0, fmaf(b[k].w, f1, c[k].w * f2)));
        a[k] = m;
        sq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sq))));
    }
    sq = wsum(sq);
    if (lane == 0) s_w[wid] = sq;
    __syncthreads();
    const float inv = rsqrtf(__fdividef(wsum(lane < 8 ? s_w[lane] : 0.0f), (float)KX) + eps);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        const float2 w0 = b2(w[k].x), w1 = b2(w[k].y);
        uint2 o;
        o.x = pk(a[k].x * inv * w0.x, a[k].y * inv * w0.y);
        o.y = pk(a[k].z * inv * w1.x, a[k].w * inv * w1.y);
        reinterpret_cast<uint2*>(out)[i] = o;
        const float2 v0 = b2(o.x), v1 = b2(o.y);
        const float v[4] = {v0.x, v0.y, v1.x, v1.y};
        uint32_t qw;
        float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        reinterpret_cast<uint32_t*>(xq)[i] = qw;
        if ((lane & 7) == 0) xd[i >> 3] = ds;
    }
}

// one lane's 8 weights + scale of one Q8_0 superblock (8 x 34 bytes, 16-byte aligned); the odd half-word offsets are read as aligned words
struct Q8 { uint32_t a, b, c, d; };
__device__ __forceinline__ void rd(const uint8_t* __restrict__ sb, int lane, Q8& r) {
    const int ib = lane >> 2, sub = lane & 3, o = ib * 34;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(sb + ((o + 2) & ~3) + sub * 8);
    r.a = p[0]; r.b = p[1];
    r.c = (ib & 1) ? 0u : p[2];
    r.d = *reinterpret_cast<const uint16_t*>(sb + o);
}
template <int NSB, int G>
__device__ __forceinline__ float q8_row(const uint8_t* __restrict__ rowp, Q8 (&r)[G], int lane, const int8_t* s_xq, const float* s_xd) {
    const int ib = lane >> 2;
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < NSB; b += G) {
        Q8 nx[G];
        if (b + G < NSB) {
            #pragma unroll
            for (int u = 0; u < G; ++u) rd(rowp + (b + G + u) * 272, lane, nx[u]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const uint32_t w0 = (ib & 1) ? r[u].a : (r[u].a >> 16) | (r[u].b << 16), w1 = (ib & 1) ? r[u].b : (r[u].b >> 16) | (r[u].c << 16);
            const int2 x01 = *reinterpret_cast<const int2*>(s_xq + (b + u) * 256 + lane * 8);
            int s = __dp4a((int)w0, x01.x, 0x4B400000);
            s = __dp4a((int)w1, x01.y, s);
            acc += (__uint_as_float((uint32_t)s) - 12582912.0f) * (iq_fp16((uint16_t)r[u].d) * s_xd[(b + u) * 8 + ib]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) r[u] = nx[u];
    }
    return wsum(acc);
}

struct ProjArgs {
    const uint8_t* wq;
    const bf16 *wk, *wv, *ik, *kn_w, *kn_b, *wqb, *wp, *qn_w, *qn_b, *x;
    const int8_t* xq;
    const float2* xd;
    bf16 *q, *k, *v, *ikr, *ikn, *iq, *iw;  // k, v, ikn: this position's rows of the caches; ikr: 128 values scratch
    uint32_t* cnt;
    float eps;
    int sparse;
};

template <int G, int MINB>
__global__ void __launch_bounds__(256, MINB) k_proj(const ProjArgs p) {
    __shared__ __align__(16) uint32_t s_x[KX / 2];  // bf16 row, or int8 row in the first half
    __shared__ float s_a[96], s_b[8];
    __shared__ uint32_t s_n;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int b = blockIdx.x;
    const int nidx = p.sparse ? 65 : 0;
    if (b >= nidx + 80) {  // attention query, Q8_0
        const int row = (b - nidx - 80) * 8 + warp;
        const uint8_t* rowp = p.wq + (size_t)row * (KX / 256 * 272);
        Q8 r[G];
        #pragma unroll
        for (int u = 0; u < G; ++u) rd(rowp + u * 272, lane, r[u]);
        #pragma unroll
        for (int i = 0; i < 3; ++i) s_x[tid + i * 256] = reinterpret_cast<const uint32_t*>(p.xq)[tid + i * 256];
        if (tid < 96) s_a[tid] = p.xd[tid].x;
        __syncthreads();
        const float v = q8_row<KX / 256, G>(rowp, r, lane, reinterpret_cast<const int8_t*>(s_x), s_a);
        if (lane == 0) p.q[row] = __float2bfloat16_rn(v);
        return;
    }
    const bf16* w;
    bf16* dst;
    bool ln = false, key = false;
    if (b < nidx) { ln = b < 64; w = ln ? p.wqb : p.wp; dst = ln ? p.iq : p.iw; if (!ln) b = 0; }
    else if ((b -= nidx) < 32) { w = p.wk; dst = p.k; }
    else if (b < 64) { w = p.wv; dst = p.v; b -= 32; }
    else { w = p.ik; dst = p.ikr; b -= 64; key = true; }
    const int row = b * 8 + warp;
    const bool on = dst != p.iw || row < 4;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t)(on ? row : 0) * KX) + lane;
    constexpr int U = 4;
    uint4 r[U];
    #pragma unroll
    for (int u = 0; u < U; ++u) r[u] = wr[u * 32];
    #pragma unroll
    for (int i = 0; i < 3; ++i) reinterpret_cast<uint2*>(s_x)[tid + i * 256] = reinterpret_cast<const uint2*>(p.x)[tid + i * 256];
    __syncthreads();
    if (ln) {  // k_layernorm_bf16 of the input row, done by every block that needs it
        bf16* xs = reinterpret_cast<bf16*>(s_x);
        float s = 0.0f, sq = 0.0f, lw[12], lb[12];
        #pragma unroll
        for (int i = 0; i < 12; ++i) { lw[i] = __bfloat162float(p.qn_w[tid + i * 256]); lb[i] = __bfloat162float(p.qn_b[tid + i * 256]); }
        #pragma unroll
        for (int i = 0; i < 12; ++i) { const float x = __bfloat162float(xs[tid + i * 256]); s += x; sq = fmaf(x, x, sq); }
        s = wsum(s); sq = wsum(sq);
        if (lane == 0) { s_a[warp] = s; s_b[warp] = sq; }
        __syncthreads();
        const float mean = __fdividef(wsum(lane < 8 ? s_a[lane] : 0.0f), (float)KX);
        const float inv = rsqrtf(fmaxf(0.0f, __fdividef(wsum(lane < 8 ? s_b[lane] : 0.0f), (float)KX) - mean * mean) + p.eps);
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            const float x = (__bfloat162float(xs[tid + i * 256]) - mean) * inv;
            xs[tid + i * 256] = __float2bfloat16(fmaf(x, lw[i], lb[i]));
        }
        __syncthreads();
    }
    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 1
    for (int j = 0; j < KX / 256; j += U) {
        uint4 nx[U];
        if (j + U < KX / 256) {
            #pragma unroll
            for (int u = 0; u < U; ++u) nx[u] = wr[(j + U + u) * 32];
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const uint4 xv = reinterpret_cast<const uint4*>(s_x)[(j + u) * 32 + lane];
            const float2 w0 = b2(r[u].x), w1 = b2(r[u].y), w2 = b2(r[u].z), w3 = b2(r[u].w), x0 = b2(xv.x), x1 = b2(xv.y), x2 = b2(xv.z), x3 = b2(xv.w);
            a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a0))));
            a1 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a1))));
            r[u] = nx[u];
        }
    }
    const float v = wsum(a0 + a1);
    if (lane == 0 && on) dst[row] = __float2bfloat16(v);
    if (!key) return;
    // the last of the 16 index-key blocks normalises the finished 128 values into the index cache (k_layernorm_bf16, 128 of its 256 threads are idle)
    __syncthreads();
    if (tid == 0) { __threadfence(); s_n = atomicInc(p.cnt, 15u); }
    __syncthreads();
    if (s_n != 15u) return;
    __threadfence();
    const float x = tid < 128 ? __bfloat162float(__ushort_as_bfloat16(reinterpret_cast<const volatile unsigned short*>(p.ikr)[tid])) : 0.0f;
    const float s = wsum(x), sq = wsum(fmaf(x, x, 0.0f));
    if (lane == 0) { s_a[warp] = s; s_b[warp] = sq; }
    __syncthreads();
    const float mean = wsum(lane < 8 ? s_a[lane] : 0.0f) / 128.0f;
    const float inv = rsqrtf(fmaxf(0.0f, wsum(lane < 8 ? s_b[lane] : 0.0f) / 128.0f - mean * mean) + p.eps);
    if (tid < 128) p.ikn[tid] = __float2bfloat16(fmaf((x - mean) * inv, __bfloat162float(p.kn_w[tid]), __bfloat162float(p.kn_b[tid])));
}

// ---- index search ---- scratch: 2 histograms (zero between two searches), candidate counters, 4 words, chunk counts, candidates
constexpr int CAP = 256, H0 = 0, H1 = 2048, CNT = 4096, META = 4100, GT = 4104, EQ = GT + 128, CAND = EQ + 128, WORDS = CAND + 2 * CAP;
inline int chunk_of(int kv) { return (((kv + 79) / 80) + 255) / 256 * 256; }  // at most 80 blocks

__device__ __forceinline__ void flush(const uint32_t* s_hist, uint32_t* __restrict__ g, int tid, int nt) {
    for (int b = tid; b < 2048; b += nt) if (s_hist[b]) atomicAdd(&g[b], s_hist[b]);
}
// bin of the rem-th largest key; every thread gets the result
__device__ __forceinline__ void find(const uint32_t* __restrict__ g, uint32_t rem, uint32_t* s_t, int tid, uint32_t& bin, uint32_t& left) {
    const int lane = tid & 31, warp = tid >> 5, hi = 2047 - tid * 8;
    uint32_t h[8], sum = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) h[k] = g[hi - k];
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += h[k];
    const uint32_t inc = dsapp::warp_inc_scan(sum, lane);
    if (lane == 31) s_t[warp] = inc;
    __syncthreads();
    uint32_t before = inc - sum;
    #pragma unroll
    for (int w = 0; w < 7; ++w) if (w < warp) before += s_t[w];
    if (before < rem && rem <= before + sum) {
        int k = 0;
        rem -= before;
        while (h[k] < rem) rem -= h[k++];
        s_t[8] = hi - k; s_t[9] = rem;
    }
    __syncthreads();
    bin = s_t[8]; left = s_t[9];
}

// k_dsa_indexer_scores_vec, 32 keys at a time, + histogram of the top 11 bits
__global__ void __launch_bounds__(512, 2) k_score(const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ keys, float* __restrict__ scores,
                                                  uint32_t* __restrict__ g, int kv, int ch, float w_scale) {
    __shared__ uint4 s_q[64];
    __shared__ float s_w[4];
    __shared__ uint32_t s_hist[2048];
    const int tid = threadIdx.x, hw = tid >> 4, sl = tid & 15;
    if (tid < 64) s_q[tid] = reinterpret_cast<const uint4*>(q)[tid];
    if (tid < 4) s_w[tid] = __bfloat162float(w[tid]) * w_scale;
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_hist[tid + i * 512] = 0u;
    int j = blockIdx.x * ch + hw;
    const int end = min((int)(blockIdx.x + 1) * ch, kv);
    const uint4* kp = reinterpret_cast<const uint4*>(keys) + sl;
    uint4 kb = make_uint4(0u, 0u, 0u, 0u), kn = kb;
    if (j < end) kb = kp[(size_t)j * 16];
    if (j + 32 < end) kn = kp[(size_t)(j + 32) * 16];
    __syncthreads();
    for (; j < end; j += 32) {
        uint4 k2 = make_uint4(0u, 0u, 0u, 0u);
        if (j + 64 < end) k2 = kp[(size_t)(j + 64) * 16];
        const float2 k01 = b2(kb.x), k23 = b2(kb.y), k45 = b2(kb.z), k67 = b2(kb.w);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint4 qb = s_q[h * 16 + sl];
            const float2 q01 = b2(qb.x), q23 = b2(qb.y), q45 = b2(qb.z), q67 = b2(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y + q45.x * k45.x + q45.y * k45.y + q67.x * k67.x + q67.y * k67.y;
            // other half-warp may have left the loop: its lanes are not in this exchange
            const uint32_t m = 0xffffu << (tid & 16);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) dot += __shfl_xor_sync(m, dot, o);
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (sl == 0) {
            scores[j] = total;
            atomicAdd(&s_hist[dsapp::ord_u32(total) >> 21], 1u);
        }
        kb = kn; kn = k2;
    }
    __syncthreads();
    flush(s_hist, g + H0, tid, 512);
}

// bits 20..10 of the keys in the boundary bin
__global__ void __launch_bounds__(256) k_radix(const float* __restrict__ scores, uint32_t* __restrict__ g, int kv, int ch, int topk) {
    __shared__ uint32_t s_t[10], s_hist[2048];
    const int tid = threadIdx.x, j0 = blockIdx.x * ch + tid, end = min((int)(blockIdx.x + 1) * ch, kv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_hist[tid + i * 256] = 0u;
    uint32_t bin, left;
    find(g + H0, (uint32_t)topk, s_t, tid, bin, left);
    for (int j = j0; j < end; j += 256) {
        const uint32_t k = dsapp::ord_u32(scores[j]);
        if ((k >> 21) == bin) atomicAdd(&s_hist[(k >> 10) & 2047u], 1u);
    }
    __syncthreads();
    flush(s_hist, g + H1, tid, 256);
    if (blockIdx.x == 0 && tid == 0) { g[META] = bin; g[META + 1] = left; g[CNT] = g[CNT + 1] = g[CNT + 2] = 0u; }
}

// 22 bits of the threshold are known: per chunk the keys above it, and the few keys that share them go into a list
__global__ void __launch_bounds__(256) k_count(const float* __restrict__ scores, uint32_t* __restrict__ g, int kv, int ch) {
    __shared__ uint32_t s_t[10], s_c[2];
    const int tid = threadIdx.x, j0 = blockIdx.x * ch + tid, end = min((int)(blockIdx.x + 1) * ch, kv);
    if (tid < 2) s_c[tid] = 0u;
    uint32_t bin, left;
    find(g + H1, g[META + 1], s_t, tid, bin, left);
    const uint32_t pre = (g[META] << 11) | bin;
    uint32_t gt = 0u, eq = 0u, lo = 1024u, hi = 0u;
    for (int j = j0; j < end; j += 256) {
        const uint32_t k = dsapp::ord_u32(scores[j]);
        gt += (k >> 10) > pre;
        if ((k >> 10) == pre) {
            ++eq;
            lo = min(lo, k & 1023u); hi = max(hi, k & 1023u);
            const uint32_t n = atomicAdd(&g[CNT], 1u);
            if (n < (uint32_t)CAP) { g[CAND + 2 * n] = k; g[CAND + 2 * n + 1] = (uint32_t)j; }
        }
    }
    if (gt) atomicAdd(&s_c[0], gt);
    if (eq) { atomicAdd(&s_c[1], eq); atomicMax(&g[CNT + 1], 1024u - lo); atomicMax(&g[CNT + 2], hi); }
    __syncthreads();
    if (tid == 0) {
        g[GT + blockIdx.x] = s_c[0]; g[EQ + blockIdx.x] = s_c[1];
        if (blockIdx.x == 0) { g[META + 2] = pre; g[META + 3] = left; }
    }
}

// the threshold key and how many of its ties are taken (lowest positions first), then the positions in ascending order
__global__ void __launch_bounds__(256) k_emit(const float* __restrict__ scores, uint32_t* __restrict__ g, int kv, int ch, int topk, int32_t* __restrict__ dst) {
    __shared__ uint32_t s_t[10], s_s[2], s_thr[2], s_hist[1024], s_k[CAP], s_j[CAP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = ch >> 8, c = blockIdx.x, j0 = c * ch + tid * n;
    const uint32_t nc = g[CNT], lo = 1024u - g[CNT + 1], hi = g[CNT + 2], pre = g[META + 2], rem = g[META + 3];
    if (tid < 2) { s_s[tid] = 0u; s_thr[tid] = tid ? rem : (pre << 10) | lo; }  // right if all candidates are equal
    if (tid < (int)min(nc, (uint32_t)CAP)) { s_k[tid] = g[CAND + 2 * tid]; s_j[tid] = g[CAND + 2 * tid + 1]; }
    __syncthreads();
    for (int i = tid; i < CNT; i += 256) if (((i >> 8) % (int)gridDim.x) == c) g[i] = 0u;
    uint32_t gt = tid < c ? g[GT + tid] : 0u, eq = 0u;
    if (lo == hi) { if (tid < c) eq = g[EQ + tid]; }
    else if (nc <= (uint32_t)CAP) {
        if (tid < (int)nc) {
            const uint32_t k = s_k[tid];
            uint32_t a = 0u, e = 0u;
            for (int i = 0; i < (int)nc; ++i) { a += s_k[i] > k; e += s_k[i] == k; }
            if (a < rem && rem <= a + e) { s_thr[0] = k; s_thr[1] = rem - a; }  // equal threads store equal values
        }
        __syncthreads();
        if (tid < (int)nc && (int)s_j[tid] < c * ch) { gt += s_k[tid] > s_thr[0]; eq += s_k[tid] == s_thr[0]; }
    } else {  // more candidates than the list holds (never seen): every block counts for itself
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_hist[tid + i * 256] = 0u;
        __syncthreads();
        for (int j = tid; j < kv; j += 256) { const uint32_t k = dsapp::ord_u32(scores[j]); if ((k >> 10) == pre) atomicAdd(&s_hist[k & 1023u], 1u); }
        __syncthreads();
        if (tid == 0) {
            uint32_t r = rem;
            int b = 1023;
            while (s_hist[b] < r) r -= s_hist[b--];
            s_thr[0] = (pre << 10) | (uint32_t)b; s_thr[1] = r;
        }
        __syncthreads();
        for (int j = tid; j < c * ch; j += 256) { const uint32_t k = dsapp::ord_u32(scores[j]); gt += (k >> 10) == pre && k > s_thr[0]; eq += k == s_thr[0]; }
    }
    if (gt) atomicAdd(&s_s[0], gt);
    if (eq) atomicAdd(&s_s[1], eq);
    __syncthreads();
    const uint32_t thr = s_thr[0], need = s_thr[1], ties = s_s[1];
    uint32_t sel = 0u, em = 0u;
    for (int m = 0; m < n; ++m) {
        if (j0 + m >= kv) break;
        const uint32_t k = dsapp::ord_u32(scores[j0 + m]);
        if (k > thr) sel |= 1u << m;
        else if (k == thr) em |= 1u << m;
    }
    const uint32_t ne = __popc(em), ei = dsapp::warp_inc_scan(ne, lane);
    if (lane == 31) s_t[warp] = ei;
    __syncthreads();
    uint32_t e = ties + ei - ne;
    #pragma unroll
    for (int w = 0; w < 7; ++w) if (w < warp) e += s_t[w];
    for (uint32_t q = em; q && e < need; q &= q - 1u, ++e) sel |= q & (0u - q);
    __syncthreads();
    const uint32_t ns = __popc(sel), si = dsapp::warp_inc_scan(ns, lane);
    if (lane == 31) s_t[warp] = si;
    __syncthreads();
    uint32_t o = s_s[0] + min(ties, need) + si - ns;
    #pragma unroll
    for (int w = 0; w < 7; ++w) if (w < warp) o += s_t[w];
    for (; sel && o < (uint32_t)topk; sel &= sel - 1u, ++o) dst[o] = j0 + (__ffs((int)sel) - 1);
}

// ---- attention ---- k_mqa_attn_mqa16<BF16> with 32 splits: HB heads per block, the next 8 keys are loaded while the current ones are used
template <int HB, int MINB>
__global__ void __launch_bounds__(HB * 32, MINB) k_mqa(const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc, const int32_t* __restrict__ sp,
                                                       int len, float* __restrict__ po, float* __restrict__ pm) {
    constexpr int L = 16 / HB;  // vectors per thread and tile
    __shared__ uint4 s_kv[2][8][32];
    __shared__ int s_i[64];
    const int tid = threadIdx.x, lane = tid & 31, h = blockIdx.x * HB + (tid >> 5), split = blockIdx.y;
    const int chunk = (len + 31) / 32, i0 = split * chunk, i1 = min(i0 + chunk, len);
    const uint4 qb = reinterpret_cast<const uint4*>(q + (size_t)h * 256)[lane];
    const float2 q01 = b2(qb.x), q23 = b2(qb.y), q45 = b2(qb.z), q67 = b2(qb.w);
    const float sc = 1.0f / 16.0f;
    const float q0 = q01.x * sc, q1 = q01.y * sc, q2 = q23.x * sc, q3 = q23.y * sc, q4 = q45.x * sc, q5 = q45.y * sc, q6 = q67.x * sc, q7 = q67.y * sc;
    for (int i = tid; i < chunk; i += HB * 32) s_i[i] = i0 + i < i1 ? (sp ? sp[i0 + i] : i0 + i) : -1;
    __syncthreads();
    auto load = [&](int t0, uint4 (&r)[L]) {
        #pragma unroll
        for (int u = 0; u < L; ++u) {
            const int n = tid + u * HB * 32, row = (n >> 5) & 7;
            const int ps = t0 + row < i1 - i0 ? s_i[t0 + row] : -1;
            r[u] = make_uint4(0u, 0u, 0u, 0u);
            if (ps >= 0) r[u] = reinterpret_cast<const uint4*>((n >> 8 ? vc : kc) + (size_t)ps * 256)[n & 31];
        }
    };
    float mx = -FLT_MAX, ls = 0.0f, a[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = 0.0f;
    uint4 cur[L];
    load(0, cur);
    for (int base = i0; base < i1; base += 8) {
        #pragma unroll
        for (int u = 0; u < L; ++u) { const int n = tid + u * HB * 32; s_kv[n >> 8][(n >> 5) & 7][n & 31] = cur[u]; }
        load(base - i0 + 8, cur);
        __syncthreads();
        const int cnt = i1 - base;
        // eight keys at once: the dot products and their warp sums are independent, only the running maximum and the sums are chains
        float d[8], al[8], pr[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint4 kb = s_kv[0][t][lane];
            const float2 k0 = b2(kb.x), k1 = b2(kb.y), k2 = b2(kb.z), k3 = b2(kb.w);
            d[t] = q0 * k0.x + q1 * k0.y + q2 * k1.x + q3 * k1.y + q4 * k2.x + q5 * k2.y + q6 * k3.x + q7 * k3.y;
        }
        // same additions as eight wsum butterflies, but every lane goes on with half of the keys after each of the first three steps
        #pragma unroll
        for (int n = 4; n > 0; n >>= 1) {
            const bool up = (lane & (n * 4)) != 0;
            #pragma unroll
            for (int i = 0; i < n; ++i) {
                const float o = __shfl_xor_sync(0xffffffffu, up ? d[i] : d[i + n], n * 4);
                d[i] = (up ? d[i + n] : d[i]) + o;
            }
        }
        d[0] += __shfl_xor_sync(0xffffffffu, d[0], 2);
        const float mine = d[0] + __shfl_xor_sync(0xffffffffu, d[0], 1);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float qk = __shfl_sync(0xffffffffu, mine, (t >> 2) * 16 + ((t >> 1) & 1) * 8 + (t & 1) * 4);
            const bool ok = t < cnt, up = qk > mx;
            const float e = __expf(up ? mx - qk : qk - mx);  // of exp(old - new maximum) and exp(qk - new maximum) one is always 1; the first key gives 0 and 1
            al[t] = ok && up ? e : 1.0f;
            pr[t] = ok ? (up ? 1.0f : e) : 0.0f;
            if (ok && up) mx = qk;
        }
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint4 vb = s_kv[1][t][lane];
            const float2 v0 = b2(vb.x), v1 = b2(vb.y), v2 = b2(vb.z), v3 = b2(vb.w);
            const float l = al[t], p = pr[t];
            a[0] = fmaf(a[0], l, p * v0.x); a[1] = fmaf(a[1], l, p * v0.y); a[2] = fmaf(a[2], l, p * v1.x); a[3] = fmaf(a[3], l, p * v1.y);
            a[4] = fmaf(a[4], l, p * v2.x); a[5] = fmaf(a[5], l, p * v2.y); a[6] = fmaf(a[6], l, p * v3.x); a[7] = fmaf(a[7], l, p * v3.y);
            ls = fmaf(ls, l, p);
        }
        __syncthreads();
    }
    float4* o = reinterpret_cast<float4*>(po + (size_t)(h * 32 + split) * 256 + lane * 8);
    o[0] = make_float4(a[0], a[1], a[2], a[3]);
    o[1] = make_float4(a[4], a[5], a[6], a[7]);
    if (lane == 0) { pm[(h * 32 + split) * 2] = mx; pm[(h * 32 + split) * 2 + 1] = ls; }
}

// k_mqa_attn_merge (one block = 128 values, one warp) + k_iq_quant_act<false>
__global__ void __launch_bounds__(32) k_merge(const float* __restrict__ po, const float* __restrict__ pm, bf16* __restrict__ out, int8_t* __restrict__ xq, float2* __restrict__ xd) {
    const int lane = threadIdx.x, th = blockIdx.x >> 1, d = (blockIdx.x & 1) * 128 + lane * 4;
    const float2 ml = reinterpret_cast<const float2*>(pm)[th * 32 + lane];
    float4 r[32];
    #pragma unroll
    for (int s = 0; s < 32; ++s) r[s] = *reinterpret_cast<const float4*>(po + (size_t)(th * 32 + s) * 256 + d);
    float gm = ml.x;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
    const float wl = ml.y > 0.0f ? __expf(ml.x - gm) : 0.0f;
    float gs = 0.0f;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < 32; ++s) {
        const float l = __shfl_sync(0xffffffffu, ml.y, s), w = __shfl_sync(0xffffffffu, wl, s);
        if (l > 0.0f) {
            gs = fmaf(l, w, gs);
            a.x = fmaf(r[s].x, w, a.x); a.y = fmaf(r[s].y, w, a.y); a.z = fmaf(r[s].z, w, a.z); a.w = fmaf(r[s].w, w, a.w);
        }
    }
    const bool ok = gs > 0.0f;
    uint2 o;
    o.x = pk(ok ? __fdividef(a.x, gs) : 0.0f, ok ? __fdividef(a.y, gs) : 0.0f);
    o.y = pk(ok ? __fdividef(a.z, gs) : 0.0f, ok ? __fdividef(a.w, gs) : 0.0f);
    const int i = blockIdx.x * 32 + lane;
    reinterpret_cast<uint2*>(out)[i] = o;
    const float2 v0 = b2(o.x), v1 = b2(o.y);
    const float v[4] = {v0.x, v0.y, v1.x, v1.y};
    uint32_t qw;
    float2 ds;
    iq_quant32_warp(v, lane, qw, ds);
    reinterpret_cast<uint32_t*>(xq)[i] = qw;
    if ((lane & 7) == 0) xd[i >> 3] = ds;
}

// output projection (3072 x 4096, Q8_0) + k_wide_write_v4 (prebaked factors)
template <int RB, int G, int MINB>
__global__ void __launch_bounds__(RB * 32, MINB) k_out(const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float2* __restrict__ xd, bf16* __restrict__ y,
                                                   float* __restrict__ streams, const float* __restrict__ wp, const float* __restrict__ rp) {
    __shared__ __align__(16) uint32_t s_x[1024];
    __shared__ float s_d[128];
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.x * RB + (tid >> 5);
    const uint8_t* rowp = raw + (size_t)row * (16 * 272);
    Q8 r[G];
    #pragma unroll
    for (int u = 0; u < G; ++u) rd(rowp + u * 272, lane, r[u]);
    #pragma unroll
    for (int i = tid; i < 1024; i += RB * 32) s_x[i] = reinterpret_cast<const uint32_t*>(xq)[i];
    if (tid < 128) s_d[tid] = xd[tid].x;
    __syncthreads();
    const float v = q8_row<16, G>(rowp, r, lane, reinterpret_cast<const int8_t*>(s_x), s_d);
    const bf16 o = __float2bfloat16_rn(v);
    if (lane == 0) y[row] = o;
    if (lane < 3) {
        float* s = streams + lane * KX + row;
        *s = fmaf(*s, rp[lane], wp[lane] * __bfloat162float(o));
    }
}

// ---- GDP step ---- k_gdp_t1_fused with every load requested before the first use and 16 warps per head (4 state rows each)
struct GdpArgs {
    const bf16 *in, *cw;       // q | k | v | gate | decay | beta row; conv weights q | k | v
    bf16 *qs, *ks, *vs;        // conv states
    const float *A_log, *dt;
    float* ssm;
    const bf16* onw;
    bf16* out;
    float lo, eps;
};
__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }
template <int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) k_gdp(const GdpArgs p) {
    constexpr int HD = 24, NQ = 128, NK = 384, NV = 192, NCH = NQ + NK + NV, RP = 64 / NW, NT = NW * 32, NC = (NCH + NT - 1) / NT;
    __shared__ __align__(16) bf16 s_c[NCH];  // conv outputs q | k | v
    __shared__ __align__(16) bf16 s_o[64];
    __shared__ float s_w[2];
    const int h = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint2 w[NC];
    unsigned short c0[NC], c1[NC], c2[NC], cx[NC];
    bf16* cs[NC];
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int ch = min(tid + NT * i, NCH - 1);
        const int base = ch < NQ ? 0 : ch < NQ + NK ? HD * NQ : HD * (NQ + NK);  // start of the part in the input row and in the weights
        const int c = ch < NQ ? h * NQ + ch : ch < NQ + NK ? h * NK + ch - NQ : h * NV + ch - NQ - NK;
        cs[i] = (ch < NQ ? p.qs : ch < NQ + NK ? p.ks : p.vs) + c * 3;
        const unsigned short* s = reinterpret_cast<const unsigned short*>(cs[i]);
        w[i] = reinterpret_cast<const uint2*>(p.cw)[base + c];
        c0[i] = s[0]; c1[i] = s[1]; c2[i] = s[2];
        cx[i] = reinterpret_cast<const unsigned short*>(p.in)[base + c];
    }
    float4* st = reinterpret_cast<float4*>(p.ssm) + (size_t)(h * 64 + wid * RP) * 32 + lane;
    float4 s[RP];
    #pragma unroll
    for (int r = 0; r < RP; ++r) s[r] = st[r * 32];
    const bf16 *gate = p.in + HD * NCH, *dec = gate + HD * 64, *bet = dec + HD;
    const float al = p.A_log[h], bias = p.dt[h], dr = __bfloat162float(dec[h]);
    const float br[3] = {__bfloat162float(bet[h * 3]), __bfloat162float(bet[h * 3 + 1]), __bfloat162float(bet[h * 3 + 2])};
    const int g64 = h * 64 + (tid & 63);
    const float gt = __bfloat162float(gate[g64]), ow = __bfloat162float(p.onw[g64]);
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        const int ch = tid + NT * i;
        if (ch < NCH) {
            const float2 w01 = b2(w[i].x), w23 = b2(w[i].y);
            const float y = fmaf(__bfloat162float(__ushort_as_bfloat16(c0[i])), w01.x, fmaf(__bfloat162float(__ushort_as_bfloat16(c1[i])), w01.y,
                            fmaf(__bfloat162float(__ushort_as_bfloat16(c2[i])), w23.x, __bfloat162float(__ushort_as_bfloat16(cx[i])) * w23.y)));
            s_c[ch] = __float2bfloat16(silu(y));
            unsigned short* o = reinterpret_cast<unsigned short*>(cs[i]);
            o[0] = c1[i]; o[1] = c2[i]; o[2] = cx[i];
        }
    }
    __syncthreads();
    auto red = [&](float (&v)[RP]) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            #pragma unroll
            for (int r = 0; r < RP; ++r) v[r] += __shfl_xor_sync(0xffffffffu, v[r], o);
    };
    const float d_in = dr + bias, sp = d_in <= 20.0f ? log1pf(__expf(d_in)) : d_in;
    const float decay = __expf(fmaxf(-__expf(al) * sp, p.lo));
    #pragma unroll
    for (int r = 0; r < RP; ++r) { s[r].x *= decay; s[r].y *= decay; s[r].z *= decay; s[r].w *= decay; }
    #pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        const uint2 kb = reinterpret_cast<const uint2*>(s_c + NQ + hh * 128)[lane];
        const float2 k01 = b2(kb.x), k23 = b2(kb.y);
        const float ki = rsqrtf(wsum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y) + 1e-6f);
        const float kx = k01.x * ki, ky = k01.y * ki, kz = k23.x * ki, kw = k23.y * ki, beta = __fdividef(1.0f, 1.0f + __expf(-br[hh]));
        float kv[RP];
        #pragma unroll
        for (int r = 0; r < RP; ++r) kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
        red(kv);
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            const float d = (__bfloat162float(s_c[NQ + NK + hh * 64 + wid * RP + r]) - kv[r]) * beta;
            s[r].x = fmaf(d, kx, s[r].x); s[r].y = fmaf(d, ky, s[r].y); s[r].z = fmaf(d, kz, s[r].z); s[r].w = fmaf(d, kw, s[r].w);
        }
    }
    const uint2 qb = reinterpret_cast<const uint2*>(s_c)[lane];
    const float2 q01 = b2(qb.x), q23 = b2(qb.y);
    const float qi = rsqrtf(wsum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y) + 1e-6f) * rsqrtf(128.0f);
    const float qx = q01.x * qi, qy = q01.y * qi, qz = q23.x * qi, qw = q23.y * qi;
    float o[RP];
    #pragma unroll
    for (int r = 0; r < RP; ++r) { st[r * 32] = s[r]; o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw; }
    red(o);
    #pragma unroll
    for (int r = 0; r < RP; ++r) if (lane == r) s_o[wid * RP + r] = __float2bfloat16(o[r]);
    __syncthreads();
    const float g = __bfloat162float(s_o[tid & 63]) * silu(gt), sq = wsum(g * g);
    if (lane == 0 && tid < 64) s_w[wid] = sq;
    __syncthreads();
    if (tid < 64) p.out[h * 64 + tid] = __float2bfloat16(g * rsqrtf((s_w[0] + s_w[1]) / 64.0f + p.eps) * ow);
}

// buffers of the index search and the block counter of k_proj; both are zero whenever no search runs
struct Bufs { uint32_t *g = nullptr, *cnt = nullptr; bool bad = false; };
static Bufs& bufs(cudaStream_t st) {
    static Bufs b;
    if (!b.g && !b.bad) {
        b.bad = cudaMalloc(&b.g, (WORDS + 4) * sizeof(uint32_t)) != cudaSuccess || cudaMemsetAsync(b.g, 0, (WORDS + 4) * sizeof(uint32_t), st) != cudaSuccess;
        if (b.bad) (void)cudaGetLastError();
        b.cnt = b.g + WORDS;
    }
    return b;
}
static bool al(const void* p, size_t n) { return ((uintptr_t)p & (n - 1)) == 0; }

}  // namespace dsa86
}  // namespace ncx
#endif

namespace ncx {
#if defined(STRATA_USE_HIP)
bool launch_norm_sm86(const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*, float, cudaStream_t) { return false; }
bool launch_gdp_in_sm86(const int*, const uint8_t* const*, const int*, const __nv_bfloat16*, int, const __nv_bfloat16*, int, const __nv_bfloat16*, int, __nv_bfloat16*, cudaStream_t) { return false; }
bool launch_gdp_step_sm86(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, const float*, const float*, float*, const __nv_bfloat16*, __nv_bfloat16*, float, float, cudaStream_t) { return false; }
bool launch_dsa_proj_sm86(const DsaProj&, cudaStream_t) { return false; }
bool launch_dsa_topk_sm86(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, float*, int32_t*, int, int, cudaStream_t) { return false; }
void launch_dsa_attn_sm86(const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, int, float*, float*, __nv_bfloat16*, cudaStream_t) {}
void launch_dsa_out_sm86(const uint8_t*, __nv_bfloat16*, float*, const float*, const float*, cudaStream_t) {}
#else
void launch_tstamp(void* p, cudaStream_t st);
bool launch_norm_sm86(const float* streams, const float* rp, const __nv_bfloat16* nw, __nv_bfloat16* out, float eps, cudaStream_t st) {
    static const bool fp32 = std::getenv("NCX_IQ_FP32") && std::atoi(std::getenv("NCX_IQ_FP32")) != 0;
    if (fp32 || !gin86::is_ampere()) return false;
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    dsa86::k_norm<<<1, 256, 0, st>>>(streams, rp, nw, out, eps, s.xq, s.xd);
    return true;
}
bool launch_gdp_in_sm86(const int* codes, const uint8_t* const* raws, const int* ns, const __nv_bfloat16* wd, int nd, const __nv_bfloat16* wb, int nb,
                        const __nv_bfloat16* x, int K, __nv_bfloat16* dst, cudaStream_t st) {
    static const bool on = !std::getenv("NCX_GIN_FAST") || std::atoi(std::getenv("NCX_GIN_FAST")) != 0;
    if (!on || K != gin86::KX || !gin86::codes_ok(codes, ns)) return false;
    gin86::Parts p;
    int e = 0;
    for (int i = 0; i < 4; ++i) { p.raw[i] = raws[i]; p.code[i] = codes[i]; p.end[i] = (e += ns[i]); }
    p.wd = wd; p.wb = wb; p.nd = nd; p.nb = nb;
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    gin86::launch_mt(p, x, s.xq, s.xd, 1, dst, st);
    return true;
}
bool launch_gdp_step_sm86(const __nv_bfloat16* in, const __nv_bfloat16* cw, __nv_bfloat16* qs, __nv_bfloat16* ks, __nv_bfloat16* vs, const float* A_log, const float* dt,
                          float* ssm, const __nv_bfloat16* onw, __nv_bfloat16* out, float lo, float eps, cudaStream_t st) {
    if (!gin86::is_ampere() || !dsa86::al(cw, 8)) return false;
    dsa86::k_gdp<16, 1><<<24, 512, 0, st>>>(dsa86::GdpArgs{in, cw, qs, ks, vs, A_log, dt, ssm, onw, out, lo, eps});
    return true;
}
bool launch_dsa_proj_sm86(const DsaProj& a, cudaStream_t st) {
    if (a.wq_code != DC_Q8_0 || a.wo_code != DC_Q8_0 || !dsa86::al(a.wq, 16) || !dsa86::al(a.wo, 16) || !dsa86::al(a.wk, 16) || !dsa86::al(a.wv, 16) || !dsa86::al(a.idx_wk, 16) ||
        !dsa86::al(a.idx_wq, 16) || !dsa86::al(a.idx_wp, 16) || !gin86::is_ampere()) return false;
    dsa86::Bufs& b = dsa86::bufs(st);
    if (b.bad) return false;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] DSA decode: Ampere kernels (NCX_OPT 1048576)\n"); }
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    const bool sparse = a.pos + 1 > 2048;
    const dsa86::ProjArgs p{a.wq, a.wk, a.wv, a.idx_wk, a.kn_w, a.kn_b, a.idx_wq, a.idx_wp, a.qn_w, a.qn_b, a.x, s.xq, s.xd,
                            a.q, a.kc + (size_t)a.pos * 256, a.vc + (size_t)a.pos * 256, a.idx_k, a.ikc + (size_t)a.pos * 128, a.idx_q, a.idx_w, b.cnt, a.eps, sparse};
    dsa86::k_proj<2, 4><<<(sparse ? 65 : 0) + 80 + 512, 256, 0, st>>>(p);
    return true;
}
bool launch_dsa_topk_sm86(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* keys, float* scores, int32_t* out, int kv, int topk, cudaStream_t st) {
    if (kv <= topk || kv > 80 * 8192) return false;
    uint32_t* g = dsa86::bufs(st).g;
    const int ch = dsa86::chunk_of(kv), nb = (kv + ch - 1) / ch;
    static const bool kt_on = std::getenv("NCX_KT") != nullptr;  // diagnostics: card time of the parts
    static unsigned long long* kt_h = nullptr;
    static uint8_t* kt_p = nullptr;
    static long kt_n = 0;
    if (kt_on && !kt_h) { cudaHostAlloc((void**)&kt_h, 64, cudaHostAllocMapped); cudaHostGetDevicePointer((void**)&kt_p, kt_h, 0); }
    if (kt_on) {
        static double a[4] = {};
        cudaStreamSynchronize(st);
        if (++kt_n > 1) for (int i = 0; i < 4; ++i) a[i] += (double)(kt_h[i + 1] - kt_h[i]) / 1e3;
        if (kt_n % 1024 == 1023) std::fprintf(stderr, "[dsa] kv %d mean us: score %.1f, radix %.1f, count %.1f, emit %.1f\n", kv, a[0] / (kt_n - 1), a[1] / (kt_n - 1), a[2] / (kt_n - 1), a[3] / (kt_n - 1));
        launch_tstamp(kt_p, st);
    }
    dsa86::k_score<<<nb, 512, 0, st>>>(q, w, keys, scores, g, kv, ch, 1.0f / sqrtf(512.0f));
    if (kt_on) launch_tstamp(kt_p + 8, st);
    dsa86::k_radix<<<nb, 256, 0, st>>>(scores, g, kv, ch, topk);
    if (kt_on) launch_tstamp(kt_p + 16, st);
    dsa86::k_count<<<nb, 256, 0, st>>>(scores, g, kv, ch);
    if (kt_on) launch_tstamp(kt_p + 24, st);
    dsa86::k_emit<<<nb, 256, 0, st>>>(scores, g, kv, ch, topk, out);
    if (kt_on) launch_tstamp(kt_p + 32, st);
    return true;
}
void launch_dsa_attn_sm86(const __nv_bfloat16* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc, const int32_t* sparse, int len, float* po, float* pm,
                          __nv_bfloat16* out, cudaStream_t st) {
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    dsa86::k_mqa<8, 2><<<dim3(2, 32), 256, 0, st>>>(q, kc, vc, sparse, len, po, pm);
    dsa86::k_merge<<<32, 32, 0, st>>>(po, pm, out, s.xq, s.xd);
}
void launch_dsa_out_sm86(const uint8_t* wo, __nv_bfloat16* y, float* streams, const float* wp, const float* rp, cudaStream_t st) {
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    dsa86::k_out<8, 2, 4><<<384, 256, 0, st>>>(wo, s.xq, s.xd, y, streams, wp, rp);
}
#endif
}  // namespace ncx
