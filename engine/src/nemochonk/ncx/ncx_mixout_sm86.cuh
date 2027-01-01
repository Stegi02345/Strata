// ncx_mixout_sm86.cuh - mixer output of one decode row (Ampere class, NCX_OPT 33554432). Included by ncx_kernels.cu behind ncx_route_sm86.cuh, inside namespace ncx.
// Output projection + stream write in one launch; the block that finishes last also reads and norms the streams for the FFN of the same layer.
// Every value keeps the operation order of the kernels it replaces: bit-identical.
#pragma once

#if !defined(STRATA_USE_HIP)
namespace mo86 {

typedef __nv_bfloat16 bf16;
using dsa86::b2;
using dsa86::pk;
using dsa86::wsum;
constexpr int H = 3072, D = 4096, DG = 1536;
struct Norm { const float *rp; const bf16* nw; bf16* out; uint32_t* cnt; float eps; };

// k_wide_read_rmsnorm_v4 (prebaked factors, built with fast math: approximate division), by one block of 256 threads
__device__ __forceinline__ void norm_q(const Norm& n, const float* streams, float* s_w) {
    const int tid = threadIdx.x, lane = tid & 31;
    const float4* st = reinterpret_cast<const float4*>(streams);
    const float f0 = n.rp[0], f1 = n.rp[1], f2 = n.rp[2];
    uint2 m[3], w[3];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) w[k] = reinterpret_cast<const uint2*>(n.nw)[tid + k * 256];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        const float4 a = st[i], b = st[i + H / 4], c = st[i + H / 2];
        m[k].x = pk(fmaf(a.x, f0, fmaf(b.x, f1, c.x * f2)), fmaf(a.y, f0, fmaf(b.y, f1, c.y * f2)));
        m[k].y = pk(fmaf(a.z, f0, fmaf(b.z, f1, c.z * f2)), fmaf(a.w, f0, fmaf(b.w, f1, c.w * f2)));
        const float2 p = b2(m[k].x), q = b2(m[k].y);
        sq = fmaf(p.x, p.x, fmaf(p.y, p.y, fmaf(q.x, q.x, fmaf(q.y, q.y, sq))));
    }
    sq = wsum(sq);
    if (lane == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    const float inv = rsqrtf(__fdividef(wsum(lane < 8 ? s_w[lane] : 0.0f), (float)H) + n.eps);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = tid + k * 256;
        const float2 p = b2(m[k].x), q = b2(m[k].y), w0 = b2(w[k].x), w1 = b2(w[k].y);
        reinterpret_cast<uint2*>(n.out)[i] = make_uint2(pk(p.x * inv * w0.x, p.y * inv * w0.y), pk(q.x * inv * w1.x, q.y * inv * w1.y));
    }
}
// true in the block that is the last of n (the counter wraps to 0 for the next call); it sees what the others wrote
__device__ __forceinline__ bool last(uint32_t* c, uint32_t n, uint32_t* s_l) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); *s_l = atomicInc(c, n - 1u) == n - 1u; }
    __syncthreads();
    if (!*s_l) return false;
    __threadfence();
    return true;
}

template <int CODE> struct LS { static constexpr int v = (CODE == DC_IQ3_S || CODE == DC_IQ3_XXS) ? 1 : 0; };
// first G superblocks of the row requested + IQ3 tables staged; the caller stages the activations and has the barrier
template <int CODE, int G>
__device__ __forceinline__ void first(const uint8_t* rowp, int lane, int nt, gin86::Raw (&r)[G], uint32_t* s_lut) {
    #pragma unroll
    for (int u = 0; u < G; ++u) gin86::rd<CODE>(rowp + u * gin86::Sbb<CODE>::v, lane, r[u]);
    if constexpr (CODE == DC_IQ3_S) for (int i = threadIdx.x; i < 512; i += nt) s_lut[i] = __ldg(&iqtab::iq3s_grid[i]);
    if constexpr (CODE == DC_IQ3_XXS) for (int i = threadIdx.x; i < 256; i += nt) s_lut[i] = __ldg(&iqtab::iq3xxs_grid[i]);
}
// the loop of gemv86::k_gemv
template <int CODE, int NSB, int G>
__device__ __forceinline__ float row(const uint8_t* rowp, gin86::Raw (&r)[G], int lane, const int8_t* s_xq, const float* s_xd, const uint32_t* s_lut) {
    constexpr int SB = gin86::Sbb<CODE>::v;
    static_assert(NSB % G == 0, "group size");
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = 0; b < NSB; b += G) {
        uint32_t g0[G], g1[G];
        #pragma unroll
        for (int u = 0; u < G; ++u) gin86::lut<CODE, LS<CODE>::v>(r[u], lane, s_lut, g0[u], g1[u]);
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
            acc += (__uint_as_float((uint32_t)s) - 12582912.0f) * (s0 * s_xd[(b + u) * 8 + (lane >> 2)]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) r[u] = nx[u];
    }
    return wsum(acc);
}

// GDP output projection (1536 -> 3072) + k_wide_write_v4 (prebaked factors) [+ norm of the FFN input]
template <int CODE, int G, int MINB>
__global__ void __launch_bounds__(256, MINB) k_wo(const uint8_t* __restrict__ raw, const bf16* __restrict__ x, bf16* __restrict__ y, float* streams, const float* __restrict__ wp,
                                                  const float* __restrict__ rp, const Norm n) {
    __shared__ __align__(16) int8_t s_xq[DG];
    __shared__ float s_xd[DG / 32], s_w[8];
    __shared__ uint32_t s_lut[LS<CODE>::v ? 512 : 1], s_l;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rw = blockIdx.x * 8 + warp;
    const uint8_t* rowp = raw + (size_t)rw * (DG / 256 * gin86::Sbb<CODE>::v);
    gin86::Raw r[G];
    first<CODE, G>(rowp, lane, 256, r, s_lut);
    float s = 0.0f, fr = 0.0f, fw = 0.0f;
    if (lane < 3) { s = streams[lane * H + rw]; fr = rp[lane]; fw = wp[lane]; }
    #pragma unroll
    for (int ch = warp; ch < DG / 128; ch += 8) {
        const uint2 b = reinterpret_cast<const uint2*>(x)[ch * 32 + lane];
        const float2 p = b2(b.x), q = b2(b.y);
        const float v[4] = {p.x, p.y, q.x, q.y};
        uint32_t qw;
        float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        reinterpret_cast<uint32_t*>(s_xq)[ch * 32 + lane] = qw;
        if ((lane & 7) == 0) s_xd[ch * 4 + (lane >> 3)] = ds.x;
    }
    __syncthreads();
    const float v = row<CODE, DG / 256, G>(rowp, r, lane, s_xq, s_xd, s_lut);
    const bf16 o = cvt_out<bf16>(v);
    if (lane == 0) y[rw] = o;
    if (lane < 3) streams[lane * H + rw] = fmaf(s, fr, fw * __bfloat162float(o));
    if (n.nw && last(n.cnt, gridDim.x, &s_l)) norm_q(n, streams, s_w);
}

// dsa86::k_out<8, 2, 4> + norm of the FFN input; the activations come from the slot
__global__ void __launch_bounds__(256, 4) k_dsa_wo(const uint8_t* __restrict__ raw, const int8_t* xq, const float2* xd, bf16* __restrict__ y, float* streams, const float* __restrict__ wp,
                                                   const float* __restrict__ rp, const Norm n) {
    __shared__ __align__(16) uint32_t s_x[1024];
    __shared__ float s_d[128], s_w[8];
    __shared__ uint32_t s_l;
    const int tid = threadIdx.x, lane = tid & 31, rw = blockIdx.x * 8 + (tid >> 5);
    const uint8_t* rowp = raw + (size_t)rw * (16 * 272);
    dsa86::Q8 r[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) dsa86::rd(rowp + u * 272, lane, r[u]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_x[tid + i * 256] = reinterpret_cast<const uint32_t*>(xq)[tid + i * 256];
    if (tid < 128) s_d[tid] = xd[tid].x;
    __syncthreads();
    const bf16 o = __float2bfloat16_rn(dsa86::q8_row<16, 2>(rowp, r, lane, reinterpret_cast<const int8_t*>(s_x), s_d));
    if (lane == 0) y[rw] = o;
    if (lane < 3) {
        float* s = streams + lane * H + rw;
        *s = fmaf(*s, rp[lane], wp[lane] * __bfloat162float(o));
    }
    if (last(n.cnt, gridDim.x, &s_l)) norm_q(n, streams, s_w);
}

// finished blocks, one counter per activation slot
static uint32_t* counter(cudaStream_t st) {
    static uint32_t* cs[16] = {};
    static bool bads[16] = {};
    const int dev = iqtrunk::cur_dev();
    uint32_t*& c = cs[dev];
    bool& bad = bads[dev];
    if (!c && !bad) {
        bad = cudaMalloc(&c, 8) != cudaSuccess || cudaMemset(c, 0, 8) != cudaSuccess;
        if (bad) { (void)cudaGetLastError(); c = nullptr; }
    }
    return c ? c + (&iqtrunk::slot_for(st) == &iqtrunk::g_slot[dev][1]) : nullptr;
}
}  // namespace mo86

// y = Wo x, streams += y; ffn_nw: also ffn_in = norm(streams). false: nothing launched
bool launch_mixer_out_sm86(int code, const uint8_t* raw, const __nv_bfloat16* x, int N, int K, __nv_bfloat16* y, float* streams, const float* wp, const float* rp,
                           const float* ffn_rp, const __nv_bfloat16* ffn_nw, __nv_bfloat16* ffn_in, float eps, cudaStream_t st) {
    if (N != mo86::H) return false;
    const bool dsa = K == mo86::D && code == DC_Q8_0 && ffn_nw && gemv86::usable(DC_IQ3_S);  // x already quantised (launch_dsa_attn_sm86)
    if (!dsa && !(K == mo86::DG && gemv86::usable(code))) return false;
    uint32_t* cnt = mo86::counter(st);
    if (!cnt) return false;
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] mixer output decode: projection + stream write + FFN norm in one launch (NCX_OPT 33554432)\n"); }
    iqtrunk::TrunkSlot& s = iqtrunk::slot_for(st);
    const mo86::Norm n{ffn_rp, ffn_nw, ffn_in, cnt, eps};
    if (dsa) { mo86::k_dsa_wo<<<384, 256, 0, st>>>(raw, s.xq, s.xd, y, streams, wp, rp, n); return true; }
    switch (code) {
#define NCX_MO_X(C) case C: mo86::k_wo<C, 2, 5><<<384, 256, 0, st>>>(raw, x, y, streams, wp, rp, n); break;
        NCX_MO_X(DC_IQ2_XXS) NCX_MO_X(DC_IQ2_XS) NCX_MO_X(DC_IQ2_S) NCX_MO_X(DC_IQ3_XXS) NCX_MO_X(DC_IQ3_S)
#undef NCX_MO_X
    }
    return true;
}
#else
bool launch_mixer_out_sm86(int, const uint8_t*, const __nv_bfloat16*, int, int, __nv_bfloat16*, float*, const float*, const float*, const float*, const __nv_bfloat16*, __nv_bfloat16*,
                           float, cudaStream_t) { return false; }
#endif
