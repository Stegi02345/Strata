// ncx_headsel_sm86.cuh - LM head of one decode row with preselection (Ampere class, NCX_OPT 16777216). Included by ncx_kernels.cu after ncx_gemv_sm86.cuh, inside namespace ncx.
// 1. superblocks 6..11 of every row + a per-row constant for the rest (row x mean state), histogram of the results
// 2. the best rows (at most MAXC) are listed; when the best one is not at least GAP above the last one listed, all rows are wanted
// 3. the listed rows are computed in full, same operation order as gemv86::k_gemv: their logits are bit-identical. The others become -1e30.
#pragma once

#if !defined(STRATA_USE_HIP)
#include "ncx_headmean.hpp"
void launch_tstamp(void* p, cudaStream_t st);
namespace headsel {
constexpr int NSB = 12, S0 = 6, SB = gin86::Sbb<DC_IQ3_S>::v, RB = 8, MAXC = 8192, BINS = 1024, ALW = 256;
struct Sel { uint32_t cnt, full; float cut; uint32_t nfull; };  // nfull: how often all rows were wanted (diagnostics)
// static: at the first use the expert pool has taken all free VRAM
__device__ float x_bias[262144];
__device__ uint32_t x_hist[BINS];
__device__ int x_list[MAXC + ALW];
__device__ int x_always[ALW];
__device__ Sel x_sel;
__device__ uint16_t x_mean[3072];
__device__ __forceinline__ int bin_of(float v) { return min(max((int)floorf((v + 64.0f) * 8.0f), 0), BINS - 1); }

__device__ __forceinline__ void stage(const int8_t* xq, const float2* xd, int8_t* s_xq, float* s_xd, uint32_t* s_lut) {
    const int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < 512; i += RB * 32) s_lut[i] = __ldg(&iqtab::iq3s_grid[i]);
    #pragma unroll
    for (int i = tid; i < 768; i += RB * 32) reinterpret_cast<uint32_t*>(s_xq)[i] = reinterpret_cast<const uint32_t*>(xq)[i];
    if (tid < 96) s_xd[tid] = xd[tid].x;
}
// r: first two superblocks of the row; on return those of nextp (when given)
template <int FIRST, int G = 2>
__device__ __forceinline__ float row(const uint8_t* rowp, const uint8_t* nextp, gin86::Raw (&r)[G], int lane, const int8_t* s_xq, const float* s_xd, const uint32_t* s_lut) {
    float acc = 0.0f;
    #pragma unroll 1
    for (int b = FIRST; b < NSB; b += G) {
        uint32_t g0[G], g1[G];
        #pragma unroll
        for (int u = 0; u < G; ++u) gin86::lut<DC_IQ3_S, 1>(r[u], lane, s_lut, g0[u], g1[u]);
        gin86::Raw nx[G];
        if (b + G < NSB) {
            #pragma unroll
            for (int u = 0; u < G; ++u) gin86::rd<DC_IQ3_S>(rowp + (b + G + u) * SB, lane, nx[u]);
        } else if (nextp) {
            #pragma unroll
            for (int u = 0; u < G; ++u) gin86::rd<DC_IQ3_S>(nextp + (FIRST + u) * SB, lane, nx[u]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const float s0 = gin86::fin<DC_IQ3_S>(r[u], lane, g0[u], g1[u]);
            const int2 x01 = *reinterpret_cast<const int2*>(s_xq + (b + u) * 256 + lane * 8);
            int s = __dp4a((int)g0[u], x01.x, 0x4B400000);
            s = __dp4a((int)g1[u], x01.y, s);
            acc += (__uint_as_float((uint32_t)s) - 12582912.0f) * (s0 * s_xd[(b + u) * 8 + (lane >> 2)]);
        }
        #pragma unroll
        for (int u = 0; u < G; ++u) r[u] = nx[u];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

template <int G, int MINB>
__global__ void __launch_bounds__(256, MINB) k_part(const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float2* __restrict__ xd, const float* __restrict__ bias, float* __restrict__ y, uint32_t* hist, int n) {
    __shared__ __align__(16) int8_t s_xq[3072];
    __shared__ float s_xd[96];
    __shared__ uint32_t s_lut[512];
    const int lane = threadIdx.x & 31, step = gridDim.x * RB;
    int rw = blockIdx.x * RB + (threadIdx.x >> 5);
    const uint8_t* rowp = raw + (size_t)rw * (NSB * SB);
    gin86::Raw r[G];
    #pragma unroll
    for (int u = 0; u < G; ++u) gin86::rd<DC_IQ3_S>(rowp + (S0 + u) * SB, lane, r[u]);
    stage(xq, xd, s_xq, s_xd, s_lut);
    __syncthreads();
    for (;;) {  // few blocks, many rows each: the setup is paid once
        const float b = lane == 0 ? bias[rw] : 0.0f;
        const uint8_t* nextp = rw + step < n ? rowp + (size_t)step * (NSB * SB) : nullptr;
        const float v = row<S0, G>(rowp, nextp, r, lane, s_xq, s_xd, s_lut) + b;
        if (lane == 0) { y[rw] = v; atomicAdd(hist + bin_of(v), 1u); }
        if (!nextp) break;
        rowp = nextp; rw += step;
    }
}

__global__ void k_cut(uint32_t* hist, Sel* sel, float gap) {  // one block of BINS threads
    __shared__ uint32_t s_h[BINS], s_w[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t v = hist[tid];
    s_h[tid] = v;
    hist[tid] = 0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) s_w[warp] = v;
    __syncthreads();
    if (tid) return;
    int top = -1, w = 31;
    uint32_t c = 0;
    for (; w >= 0 && c + s_w[w] <= MAXC; --w) c += s_w[w];
    for (int i = 31; i >= 0 && top < 0; --i) if (s_w[i]) for (int j = i * 32 + 31; j >= i * 32; --j) if (s_h[j]) { top = j; break; }
    int b = w * 32 + 31;                                  // lowest bin that still fits is b + 1
    if (w >= 0) for (; b >= w * 32 && c + s_h[b] <= MAXC; --b) c += s_h[b];
    const bool full = top < 0 || top >= BINS - 1 || w < 0 || c == 0 || (float)(top - (b + 1)) * 0.125f < gap;
    sel->cnt = 0;
    sel->cut = (float)(b + 1) * 0.125f - 64.0f;
    sel->full = full;
    if (full) ++sel->nfull;
}
__global__ void k_list(float* __restrict__ y, int n, Sel* sel, int* __restrict__ list) {
    if (sel->full) return;
    const float cut = sel->cut;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (y[i] >= cut) list[atomicAdd(&sel->cnt, 1u)] = i;
        else {  // the words whose weights in the left-out part are the largest are never dropped (without this rule the single space got lost)
            bool a = false;
            int lo = 0, hi = ALW - 1;
            while (lo <= hi) { const int m = (lo + hi) >> 1; if (x_always[m] == i) { a = true; break; } if (x_always[m] < i) lo = m + 1; else hi = m - 1; }
            if (a) list[atomicAdd(&sel->cnt, 1u)] = i;
            else y[i] = -1e30f;
        }
    }
}
__global__ void __launch_bounds__(256, 6) k_rows(const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq, const float2* __restrict__ xd, float* __restrict__ y, const Sel* __restrict__ sel, const int* __restrict__ list, int nall) {
    const bool full = sel->full;
    const int n = (int)sel->cnt;
    int rw = blockIdx.x * RB + (threadIdx.x >> 5);
    if (!full) {
        if ((int)blockIdx.x * RB >= n) return;
        rw = list[min(rw, n - 1)];
    }
    __shared__ __align__(16) int8_t s_xq[3072];
    __shared__ float s_xd[96];
    __shared__ uint32_t s_lut[512];
    const int lane = threadIdx.x & 31;
    const uint8_t* rowp = raw + (size_t)rw * (NSB * SB);
    gin86::Raw r[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) gin86::rd<DC_IQ3_S>(rowp + u * SB, lane, r[u]);
    stage(xq, xd, s_xq, s_xd, s_lut);
    __syncthreads();
    const int step = gridDim.x * RB;
    for (;;) {
        const uint8_t* nextp = full && rw + step < nall ? rowp + (size_t)step * (NSB * SB) : nullptr;
        const float v = row<0>(rowp, nextp, r, lane, s_xq, s_xd, s_lut);
        if (lane == 0) y[rw] = v;
        if (!nextp) break;
        rowp = nextp; rw += step;
    }
}

struct State { float* bias = nullptr; uint32_t* hist = nullptr; Sel* sel = nullptr; int* list = nullptr; bool bad = false; long calls = 0; };
static State g_s;
static bool launch(int code, const uint8_t* raw, const __nv_bfloat16* x, int N, int K, float gap, float* y, cudaStream_t st) {
    if (code != DC_IQ3_S || K != 3072 || N != 262144 || !gemv86::usable(code) || g_s.bad) return false;
    State& s = g_s;
    iqtrunk::TrunkSlot& sl = iqtrunk::slot_for(st);
    if (!s.bias) {
        __nv_bfloat16* m = nullptr;
        s.bad = cudaGetSymbolAddress((void**)&s.bias, x_bias) != cudaSuccess || cudaGetSymbolAddress((void**)&s.hist, x_hist) != cudaSuccess || cudaGetSymbolAddress((void**)&s.sel, x_sel) != cudaSuccess ||
                cudaGetSymbolAddress((void**)&s.list, x_list) != cudaSuccess || cudaGetSymbolAddress((void**)&m, x_mean) != cudaSuccess || cudaMemcpyToSymbol(x_always, kNemoChonkHeadAlways, sizeof(kNemoChonkHeadAlways)) != cudaSuccess;
        if (s.bad) { (void)cudaGetLastError(); std::fprintf(stderr, "[ncx] LM head decode: preselection not available\n"); return false; }
        cudaMemset(s.hist, 0, BINS * 4); cudaMemset(s.sel, 0, sizeof(Sel)); cudaMemset(m, 0, 3072 * 2);
        cudaMemcpy(m, kNemoChonkHeadMean, sizeof(kNemoChonkHeadMean), cudaMemcpyHostToDevice);
        if (!gemv86::launch_head(code, raw, m, N, K, s.bias, st)) { s.bad = true; return false; }
        cudaStreamSynchronize(st);
        std::fprintf(stderr, "[ncx] LM head decode: preselection with half of the matrix, the best %d words in full, all words when the lead is below %.1f (NCX_OPT 16777216)\n", MAXC, gap);
    }
    static const int grid = std::getenv("NCX_HEAD_GRID") ? std::max(64, std::atoi(std::getenv("NCX_HEAD_GRID"))) : 2048;
    static const bool kt_on = std::getenv("NCX_KT") != nullptr;  // diagnostics: card time of the parts
    static unsigned long long* kt_h = nullptr;
    static uint8_t* kt_p = nullptr;
    if (kt_on && !kt_h) { cudaHostAlloc((void**)&kt_h, 64, cudaHostAllocMapped); cudaHostGetDevicePointer((void**)&kt_p, kt_h, 0); }
    if (kt_on) {
        static double a[4] = {};
        cudaStreamSynchronize(st);
        if (s.calls > 1) for (int i = 0; i < 4; ++i) a[i] += (double)(kt_h[i + 1] - kt_h[i]) / 1e3;
        if (s.calls % 256 == 255) std::fprintf(stderr, "[head] mean us: part %.1f, cut %.1f, list %.1f, rows %.1f\n", a[0] / (s.calls - 1), a[1] / (s.calls - 1), a[2] / (s.calls - 1), a[3] / (s.calls - 1));
        launch_tstamp(kt_p, st);
    }
    ncpdl::launch(iqtrunk::k_iq_quant_act<false>, dim3(K / 128, 1), dim3(32), 0, st, x, K, 0.0f, sl.xq, sl.xd);
    static const int var = std::getenv("NCX_HEAD_VAR") ? std::atoi(std::getenv("NCX_HEAD_VAR")) : 4;
    if (var == 1) k_part<3, 6><<<grid, RB * 32, 0, st>>>(raw, sl.xq, sl.xd, s.bias, y, s.hist, N);
    else if (var == 2) k_part<2, 8><<<grid, RB * 32, 0, st>>>(raw, sl.xq, sl.xd, s.bias, y, s.hist, N);
    else if (var == 3) k_part<3, 5><<<grid, RB * 32, 0, st>>>(raw, sl.xq, sl.xd, s.bias, y, s.hist, N);
    else if (var == 5) k_part<6, 3><<<grid, RB * 32, 0, st>>>(raw, sl.xq, sl.xd, s.bias, y, s.hist, N);
    else if (var == 0) k_part<2, 6><<<grid, RB * 32, 0, st>>>(raw, sl.xq, sl.xd, s.bias, y, s.hist, N);
    else k_part<6, 4><<<grid, RB * 32, 0, st>>>(raw, sl.xq, sl.xd, s.bias, y, s.hist, N);
    if (kt_on) launch_tstamp(kt_p + 8, st);
    k_cut<<<1, BINS, 0, st>>>(s.hist, s.sel, gap);
    if (kt_on) launch_tstamp(kt_p + 16, st);
    k_list<<<256, 256, 0, st>>>(y, N, s.sel, s.list);
    if (kt_on) launch_tstamp(kt_p + 24, st);
    k_rows<<<(MAXC + ALW) / RB, RB * 32, 0, st>>>(raw, sl.xq, sl.xd, y, s.sel, s.list, N);
    if (kt_on) launch_tstamp(kt_p + 32, st);
    ++s.calls;
    static const bool stat = std::getenv("NCX_HEAD_STAT") != nullptr;
    if (stat && s.calls % 256 == 0) {
        Sel h;
        cudaStreamSynchronize(st);
        cudaMemcpy(&h, s.sel, sizeof h, cudaMemcpyDeviceToHost);
        std::fprintf(stderr, "[head] %ld rows, all words %u times (%.1f %%), last: %u words, cut %.2f\n", s.calls, h.nfull, 100.0 * h.nfull / s.calls, h.cnt, h.cut);
    }
    return true;
}
}  // namespace headsel
bool launch_head_sel_sm86(int code, const uint8_t* raw, const __nv_bfloat16* x, int N, int K, float gap, float* y, cudaStream_t st) { return headsel::launch(code, raw, x, N, K, gap, y, st); }
#else
bool launch_head_sel_sm86(int, const uint8_t*, const __nv_bfloat16*, int, int, float, float*, cudaStream_t) { return false; }
#endif
