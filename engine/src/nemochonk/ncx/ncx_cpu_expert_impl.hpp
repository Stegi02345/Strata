// ncx_cpu_expert_impl.hpp - internals shared by the ncx CPU expert translation units (scalar / AVX2 / AVX-512).
#pragma once
#include <cstdlib>
#include <cstdint>
#include <cstring>

namespace ncx::cpux {

enum : int { DC_S3 = 3, DC_S4 = 4, DC_S6 = 6, DC_E8P = 7, DC_S8 = 8, DC_MX = 9 };

inline int sb_bytes(int code) {
    switch (code) {
        case DC_E8P: return 70;
        case DC_S3: return 102;
        case DC_S4: return 134;
        case 5: return 166;
        case DC_S6: return 198;
        case DC_S8: return 262;
        default: return 0;
    }
}

inline float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {  // subnormal half -> normal float
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3FFu;
            bits = s | ((uint32_t)(127 - 15 + 1 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else bits = s | ((e + 112u) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline float ld_half_le(const uint8_t* p) { return half_to_float((uint16_t)(p[0] | (p[1] << 8))); }

// Decode tables built once per pool (all fit in L1/L2 together: ~29 KB)
struct Tables {
    alignas(64) float e8p_mag[256][8];     // e8p[idx][k] as float
    alignas(64) uint32_t sign8[256][8];    // 0x80000000 where bit k of the byte is set (xor -> negate)
    alignas(64) float s3_lo[256][4];       // (2-bit field k of the byte) - 3.5
    alignas(64) float s3_hi[256][8];       // 4.0 where bit k of the byte is set
    alignas(64) float mx_half[256];        // 0.5 * 2^(e-127): pairs with the 2x E2M1 int8 LUT
    alignas(64) float mx_one[256];         // 2^(e-127)
    uint8_t e8p_raw[256 * 8];
    void build(const uint8_t* e8p);
};

// out[i] = dot(row r0+i of the [rows, K] matrix in `code` at base, x[0..K)), i < nrows
using RowsDotFn = void (*)(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                           const float* x, float* out);

void rows_dot_scalar(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     float* out);

// 128-element post-processing: mode bit0 = clamped relu^2 (relu(16 tanh(h/16))^2), bit1 = normalised FWHT128 after it
using Post128Fn = void (*)(float* h, int mode);
void post128_scalar(float* h, int mode);
#if defined(NCX_CPUX_HAVE_X86)
void post128_avx2(float* h, int mode);
void post128_avx512(float* h, int mode);
void post128_avx1(float* h, int mode);
#endif

// multi-RHS: outs[m][i] = dot(row r0+i, xs[m]) for m < M (M tokens routed to the same expert; weights decoded once)
using RowsDotMFn = void (*)(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                            const float* const* xs, int M, float* const* outs);
inline void rows_dot_m_scalar(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                              const float* const* xs, int M, float* const* outs) {
    for (int m = 0; m < M; ++m) rows_dot_scalar(T, code, base, rows, K, r0, nrows, xs[m], outs[m]);
}
#if defined(NCX_CPUX_HAVE_X86)
void rows_dot_m_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                     const float* const* xs, int M, float* const* outs);
void rows_dot_m_avx512(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                       const float* const* xs, int M, float* const* outs);
void rows_dot_m_avx1(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                     const float* const* xs, int M, float* const* outs);
#endif
// ---- int8 activation path (optional): x quantised per 64-block to int8 (abs-max / 127, so -127..127) ----
// qn: natural order; qs3: S3_K order of the active int8 kernels (per 64-block, position p holds element s3perm[p]);
// qmx: MXFP4 order (per 32-block: the 16 even elements, then the 16 odd ones); d: scale per 64-block; qsum: sum of
// the 64 int8 values (as float).
struct QAct {
    const int8_t* qn;
    const int8_t* qs3;
    const int8_t* qmx;
    const float* d;
    const float* qsum;
};
// S3 orders: VBMI multishift decode (position p = 8j+k -> element 32*(j&1) + 8*(j>>1) + k) and the AVX2 byte-shift
// decode (position p = 16h+i -> element 4i+h)
inline int s3_perm_elem(int p) { const int j = p >> 3, k = p & 7; return 32 * (j & 1) + 8 * (j >> 1) + k; }
inline int s3_perm_elem_avx2(int p) { return 4 * (p & 15) + (p >> 4); }
// quantise n (multiple of 64) floats
inline void quant_act(const float* x, int n, const uint8_t* s3perm, int8_t* qn, int8_t* qs3, int8_t* qmx, float* d, float* qsum) {
    for (int b = 0; b < n; b += 64) {
        float amax = 0.f;
        for (int i = 0; i < 64; ++i) { const float a = x[b + i] < 0 ? -x[b + i] : x[b + i]; amax = a > amax ? a : amax; }
        const float dd = amax / 127.0f, inv = amax > 0.f ? 127.0f / amax : 0.f;
        int s = 0;
        for (int i = 0; i < 64; ++i) {
            const float v = x[b + i] * inv;
            const int q = (int)(v >= 0.f ? v + 0.5f : v - 0.5f);
            qn[b + i] = (int8_t)q;
            s += q;
        }
        for (int p = 0; p < 64; ++p) qs3[b + p] = qn[b + s3perm[p]];
        for (int c = 0; c < 64; c += 32)
            for (int i = 0; i < 16; ++i) { qmx[b + c + i] = qn[b + c + 2 * i]; qmx[b + c + 16 + i] = qn[b + c + 2 * i + 1]; }
        d[b >> 6] = dd;
        qsum[b >> 6] = (float)s;
    }
}
// int8 kernel: codes it does not handle fall back to the float kernel with x
using RowsDotQFn = void (*)(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                            const float* x, const QAct& q, float* out);

#if defined(NCX_CPUX_HAVE_X86)
void rows_dot_q_avx512vnni(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                           const float* x, const QAct& q, float* out);
void rows_dot_q_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                     const float* x, const QAct& q, float* out);
#if defined(NCX_CPUX_HAVE_AVXVNNI)
void rows_dot_q_avxvnni(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows,
                        const float* x, const QAct& q, float* out);
#endif
void rows_dot_avx2(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                   float* out);
void rows_dot_avx512(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     float* out);
void rows_dot_avx1(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                   float* out);
struct Q8KBlk;
void quantize_q8k_avx2_buf(const float* x, int nsb, Q8KBlk* out);
void rows_dot_iq_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out);
void rows_dot_iq_m_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs);
void rows_dot_iq_q8k_avx2(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, int M, float* const* outs);
#if defined(NCX_CPUX_HAVE_AVXVNNI)
void rows_dot_iq_avxvnni(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out);
void rows_dot_iq_m_avxvnni(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs);
void rows_dot_iq_q8k_avxvnni(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* const* qx, int M, float* const* outs);
#endif
void rows_dot_iq_avx2_fast(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out);
void rows_dot_iq_m_avx2_fast(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs);
// input quantised once per expert instead of once per work item (same values, same results); buffers 64-byte aligned
void iq_quant_avx2(const float* x, int K, void* out);
size_t iq_quant_bytes(int K);
void rows_dot_iq_pre_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const void* qx, float* out);
extern bool iq_sgn_vec;  // IQ2_XXS / IQ2_XS, one token: sign vectors computed instead of loaded from a table (same results); set between batches only
extern bool iq_sb_vec;   // IQ1_S .. IQ3_XXS, one token: indices, signs and scales prepared per superblock (same results); set between batches only
// left (half 0) or right (half 1) half of the columns, codes IQ1_S .. IQ4_XS, even nrows. half 0 writes st [nrows][8], half 1 reads it and writes out
void rows_dot_iq_half_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const void* qx, float* out, int half, float* st);
// all-zero groups of 8 inside the 32-blocks that are not skipped; *act8 += groups in those blocks (NCX_CPU_TRACE)
long iq_zero8_avx2(const void* qx, int nsb, long* act8);
inline int iq_cpu_first() {  // DC_IQ1_S = 31 (upstream starts at 32, so IQ1_S ran in the scalar path); NCX_CPU_IQ1S=0: as upstream
    static const int c = [] { const char* v = std::getenv("NCX_CPU_IQ1S"); return v && std::atoi(v) == 0 ? 32 : 31; }();
    return c;
}
inline bool iq_cpu_fast() {  // NCX_CPU_IQ_FAST=0: the older IQ kernels (same results)
    static const bool on = [] { const char* v = std::getenv("NCX_CPU_IQ_FAST"); return !v || std::atoi(v) != 0; }();
    return on;
}
void rows_dot_iq_avx512(int code, const uint8_t* base, int K, int r0, int nrows, const float* x, float* out);
void rows_dot_iq_m_avx512(int code, const uint8_t* base, int K, int r0, int nrows, const float* const* xs, int M, float* const* outs);
#endif

}  // namespace ncx::cpux
