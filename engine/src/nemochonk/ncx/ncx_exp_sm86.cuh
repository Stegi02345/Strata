// ncx_exp_sm86.cuh - the routed MoE experts of one decode row (T = 1) for the Ampere class, raw GGUF IQ weights: w1, relu2 + quantisation and w2 in ONE launch.
// Included by ncx_kernels.cu inside namespace ncx, after ncx_gin_sm86.cuh. Same float expressions and add order as k_iq_w1_single / k_iq_w2_single: bit-identical.
// w2 blocks load their weights and tables first and then wait for the flags of the w1 blocks of their expert. This relies on the card starting the blocks of a
// launch in index order (all w1 blocks come first and never wait), and on every stream having flags of its own (they hold a launch number).
#if !defined(STRATA_USE_HIP)
namespace exp86 {
using gin86::Sbb;
__device__ __align__(16) uint32_t t_xxs[256];
__device__ __align__(16) uint32_t t_xs[512];
__device__ __align__(16) uint32_t t_s[1024];
__device__ __align__(16) uint32_t t_1[2048];
__device__ __align__(16) uint32_t t_3xxs[256];
__device__ __align__(16) uint32_t t_3s[512];
__device__ uint32_t x_flag[2 * 640];  // [stream][pair][w1 block]: number of the launch that has written this part of the activations
constexpr int NW = 8, NT = NW * 32, NF = 256 / NW, N2 = 192 / NW, G = 2;  // warps per block, blocks per expert (w1, w2), superblocks per step of w2
// weight number of every table nibble, chosen so that one multiply of the sign bits (grp) puts every sign beside its value
constexpr uint32_t O7 = 0x75140362u, O8 = 0x40516273u;
__global__ void k_tab() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto num = [](uint64_t g, uint32_t ord) {
        uint32_t t = 0;
        for (int k = 0; k < 8; ++k) {
            const uint32_t v = (uint32_t)(g >> (8 * ((ord >> (4 * k)) & 7u))) & 255u;
            t |= (v == 8u ? 0u : v == 25u ? 1u : 2u) << (4 * k);
        }
        return t;
    };
    if (i < 256) { t_xxs[i] = num(iqtab::iq2xxs_grid[i], O7); t_3xxs[i] = iqtab::iq3xxs_grid[i]; }
    if (i < 512) { t_xs[i] = num(iqtab::iq2xs_grid[i], O7); t_3s[i] = iqtab::iq3s_grid[i]; }
    if (i < 1024) t_s[i] = num(iqtab::iq2s_grid[i], O8);
    const uint32_t g = iqtab::iq1s_grid_gpu[i]; uint32_t t = 0;
    for (int k = 0; k < 4; ++k) t |= ((g >> (8 * k)) & 15u) << (4 * k) | ((g >> (8 * k + 4)) & 15u) << (16 + 4 * k);
    t_1[i] = t;
}
__device__ __forceinline__ uint32_t g8(const uint8_t* p) { uint32_t v; asm("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t g16(const uint8_t* p) { uint32_t v; asm("ld.global.nc.u16 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t g32(const uint8_t* p) { uint32_t v; asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint2 g64(const uint8_t* p) { uint2 v; asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
// byte select without the 0x7777 mask __byte_perm adds (bit 3 of every selector is 0 here)
__device__ __forceinline__ uint32_t prm(uint32_t a, uint32_t b, uint32_t c) { uint32_t v; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c)); return v; }
template <int CODE> struct Is {
    static constexpr bool one = CODE == DC_IQ1_S || CODE == DC_IQ1_M, two = CODE == DC_IQ2_XXS || CODE == DC_IQ2_XS || CODE == DC_IQ2_S;
    static constexpr int tab = CODE == DC_IQ2_XXS || CODE == DC_IQ3_XXS ? 256 : CODE == DC_IQ2_XS || CODE == DC_IQ3_S ? 512 : CODE == DC_IQ2_S ? 1024 : 2048;
    static constexpr uint32_t ord = CODE == DC_IQ2_XXS || CODE == DC_IQ2_XS ? O7 : CODE == DC_IQ2_S ? O8 : 0;
};
template <int CODE> __device__ __forceinline__ const uint32_t* gtab() {
    return CODE == DC_IQ2_XXS ? t_xxs : CODE == DC_IQ2_XS ? t_xs : CODE == DC_IQ2_S ? t_s : CODE == DC_IQ3_XXS ? t_3xxs : CODE == DC_IQ3_S ? t_3s : t_1;
}
// one lane holds one group of 32 weights (ib) of one row; o = offset of the superblock from the 8-byte aligned p (a constant after unrolling)
struct Grp { uint32_t a, b, c, d; };
__device__ __forceinline__ uint32_t l32(const uint8_t* p, int o) { return (o & 3) == 0 ? g32(p + o) : g16(p + o) | g16(p + o + 2) << 16; }
__device__ __forceinline__ void l64(const uint8_t* p, int o, uint32_t& a, uint32_t& b) {
    if ((o & 7) == 0) { const uint2 v = g64(p + o); a = v.x; b = v.y; }
    else if ((o & 7) == 4) { a = g32(p + o); b = g32(p + o + 4); }
    else if ((o & 7) == 2) { const uint2 v = g64(p + o - 2); const uint32_t h = g16(p + o + 6); a = __funnelshift_r(v.x, v.y, 16); b = v.y >> 16 | h << 16; }
    else { const uint32_t l = g16(p + o); const uint2 v = g64(p + o + 2); a = l | v.x << 16; b = __funnelshift_r(v.x, v.y, 16); }
}
template <int CODE> __device__ __forceinline__ void rd(const uint8_t* p, int o, int ib, Grp& r) {
    r.c = 0;
    if constexpr (CODE != DC_IQ1_M) r.d = g16(p + o);
    if constexpr (CODE == DC_IQ2_XXS) l64(p + ib * 8, o + 2, r.a, r.b);
    else if constexpr (CODE == DC_IQ2_XS) { l64(p + ib * 8, o + 2, r.a, r.b); r.c = g8(p + ib + (o + 66)); }
    else if constexpr (CODE == DC_IQ2_S) { r.a = l32(p + ib * 4, o + 2); r.b = l32(p + ib * 4, o + 34); r.c = g8(p + ib + (o + 66)) | g8(p + ib + (o + 74)) << 16; }
    else if constexpr (CODE == DC_IQ1_S) { r.a = l32(p + ib * 4, o + 2); r.b = g16(p + ib * 2 + (o + 34)); }
    else if constexpr (CODE == DC_IQ1_M) { r.a = g32(p + ib * 4 + o); r.b = g16(p + ib * 2 + (o + 32));
        const uint2 s = g64(p + (o + 48));
        r.d = ((s.x >> 12) & 0x000Fu) | ((s.x >> 24) & 0x00F0u) | ((s.y >> 4) & 0x0F00u) | ((s.y >> 16) & 0xF000u);
        r.c = ((ib & 4) ? s.y : s.x) >> ((ib & 2) * 8 + 6 * (ib & 1)); }
    else if constexpr (CODE == DC_IQ3_S) { l64(p + ib * 8, o + 2, r.a, r.b); r.c = l32(p + ib * 4, o + 74); r.d |= g8(p + ib + (o + 66)) << 16 | ((g8(p + (ib >> 1) + (o + 106)) >> (4 * (ib & 1))) & 15u) << 24; }
    else { l64(p + ib * 8, o + 2, r.a, r.b); r.c = l32(p + ib * 4, o + 66); }
}
// activations in the weight order of the tables
template <int CODE> __device__ __forceinline__ void order(uint32_t& a, uint32_t& b) {
    if constexpr (Is<CODE>::ord != 0) { const uint32_t l = a, h = b; a = prm(l, h, Is<CODE>::ord & 0xFFFFu); b = prm(l, h, Is<CODE>::ord >> 16); }
}
struct Lk { uint32_t t[4], u[4]; };
template <int CODE> __device__ __forceinline__ void look(const Grp& r, const uint32_t* st, Lk& l) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        [[maybe_unused]] const uint32_t by = (r.a >> (8 * s)) & 255u;
        if constexpr (CODE == DC_IQ2_XXS) { l.t[s] = st[by]; l.u[s] = (r.b >> (7 * s)) & 127u; }
        else if constexpr (CODE == DC_IQ2_XS) { const uint32_t w = s < 2 ? r.a : r.b; l.t[s] = st[(w >> (16 * (s & 1))) & 511u]; l.u[s] = (w >> (16 * (s & 1) + 9)) & 127u; }
        else if constexpr (CODE == DC_IQ2_S) { l.t[s] = st[by | ((r.c << (8 - 2 * s)) & 0x300u)]; l.u[s] = (r.b >> (8 * s)) & 255u; }
        else if constexpr (CODE == DC_IQ1_S) l.t[s] = st[by | ((s < 3 ? r.b << (8 - 3 * s) : r.b >> 1) & 0x700u)];
        else if constexpr (CODE == DC_IQ1_M) l.t[s] = st[by | ((s < 3 ? r.b << (8 - 4 * s) : r.b >> 4) & 0x700u)];
        else if constexpr (CODE == DC_IQ3_S) { const uint32_t w = s < 2 ? r.a : r.b, h = r.d >> 16; l.t[s] = st[((w >> (16 * (s & 1))) & 255u) | ((h << (8 - 2 * s)) & 256u)]; l.u[s] = st[((w >> (16 * (s & 1) + 8)) & 255u) | ((h << (7 - 2 * s)) & 256u)]; }
        else { const uint32_t w = s < 2 ? r.a : r.b; l.t[s] = st[(w >> (16 * (s & 1))) & 255u]; l.u[s] = st[(w >> (16 * (s & 1) + 8)) & 255u]; }
    }
}
// a[s] += dot of the 8 weights of part s, the float expressions of iq_decode_lane / iq_lane_dot_q8
template <int CODE> __device__ __forceinline__ void grp(const Grp& r, const Lk& l, const uint32_t* x, float xd, float (&a)[4]) {
    const float d = iq_fp16((uint16_t)r.d);
    float f[2];
    if constexpr (CODE == DC_IQ1_S) f[0] = f[1] = d * iq_i2f_fast((int)(2u * ((r.b >> 12) & 7u) + 1u)) * 0.125f * xd;
    else if constexpr (CODE == DC_IQ1_M) { f[0] = d * iq_i2f_fast((int)(2u * (r.c & 7u) + 1u)) * 0.125f * xd; f[1] = d * iq_i2f_fast((int)(2u * ((r.c >> 3) & 7u) + 1u)) * 0.125f * xd; }
    else if constexpr (CODE == DC_IQ2_XXS) f[0] = f[1] = d * (0.5f + iq_i2f_fast((int)(r.b >> 28))) * 0.25f * xd;
    else if constexpr (CODE == DC_IQ3_S) f[0] = f[1] = d * iq_i2f_fast((int)(1u + 2u * (r.d >> 24))) * xd;
    else if constexpr (CODE == DC_IQ3_XXS) f[0] = f[1] = d * (0.5f + iq_i2f_fast((int)(r.c >> 28))) * 0.5f * xd;
    else { const uint32_t c = CODE == DC_IQ2_XS ? r.c : r.c >> 16; f[0] = d * (0.5f + iq_i2f_fast((int)(c & 15u))) * 0.25f * xd; f[1] = d * (0.5f + iq_i2f_fast((int)(c >> 4))) * 0.25f * xd; }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t g0, g1;
        if constexpr (Is<CODE>::one) {
            const uint32_t v = (r.b & (CODE == DC_IQ1_S ? 0x8000u : 8u << (4 * s))) ? 0x0007FFF7u : 0x000901F9u;
            g0 = prm(v, 0, l.t[s]); g1 = prm(v, 0, l.t[s] >> 16);
        } else if constexpr (Is<CODE>::two) {
            uint32_t t = l.t[s];
            if constexpr (CODE == DC_IQ2_S) t |= ((l.u[s] * 0x08040201u) >> 1) & 0x44444444u;
            else t |= (l.u[s] * 0x00204081u + ((uint32_t)__popc(l.u[s]) << 30)) & 0x44444444u;  // the eighth sign is the parity of the other seven
            g0 = prm(0x002B1908u, 0x00D5E7F8u, t); g1 = prm(0x002B1908u, 0x00D5E7F8u, t >> 16);
        } else {
            const uint32_t sg = CODE == DC_IQ3_S ? (r.c >> (8 * s)) & 255u : iq_sign_byte((r.c >> (7 * s)) & 127u), n0 = ((sg & 15u) * 0x00204081u) & 0x01010101u, n1 = ((sg >> 4) * 0x00204081u) & 0x01010101u;
            g0 = (l.t[s] ^ (n0 * 255u)) + n0; g1 = (l.u[s] ^ (n1 * 255u)) + n1;
        }
        int q = __dp4a((int)g0, (int)x[2 * s], 0x4B400000);
        q = __dp4a((int)g1, (int)x[2 * s + 1], q);
        a[s] += (__uint_as_float((uint32_t)q) - 12582912.0f) * f[s >> 1];
    }
}
// the add tree of warp_sum_f32: bits of ib first, then the two bits of the part
__device__ __forceinline__ float row_sum(const float (&a)[4], int ib) {
    const bool u4 = ib & 4, u2 = ib & 2;
    const float b0 = (u4 ? a[2] : a[0]) + __shfl_xor_sync(0xffffffffu, u4 ? a[0] : a[2], 4), b1 = (u4 ? a[3] : a[1]) + __shfl_xor_sync(0xffffffffu, u4 ? a[1] : a[3], 4);
    float v = (u2 ? b1 : b0) + __shfl_xor_sync(0xffffffffu, u2 ? b0 : b1, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}
template <int CODE> __device__ __forceinline__ void tabs(uint32_t* st) {
    #pragma unroll
    for (int i = threadIdx.x; i < Is<CODE>::tab / 4; i += NT) reinterpret_cast<uint4*>(st)[i] = __ldg(reinterpret_cast<const uint4*>(gtab<CODE>()) + i);
}
struct Sh { int8_t* xq; float* xd; uint32_t* st; float* hs; };

template <int CODE>  // 16 rows per warp: 4 passes over rows j, j + 4, j + 8, j + 12 (same alignment within a pass)
__device__ __forceinline__ void w1_rows(const uint8_t* b0, const __nv_bfloat16* __restrict__ z, int warp, int lane, const Sh& S) {
    constexpr int SB = Sbb<CODE>::v;
    const int k = lane >> 3, ib = lane & 7;
    const uint8_t* p = b0 + (warp * 16 + k * 4) * (3 * SB);
    Grp r[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) rd<CODE>(p, i * SB, ib, r[i]);
    tabs<CODE>(S.st);
    #pragma unroll
    for (int ch = warp; ch < 6; ch += NW) {
        const uint2 b = *reinterpret_cast<const uint2*>(z + ch * 128 + lane * 4);
        float v[4] = {__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u)};
        uint32_t qw; float2 ds;
        iq_quant32_warp(v, lane, qw, ds);
        reinterpret_cast<uint32_t*>(S.xq)[ch * 32 + lane] = qw;
        if ((lane & 7) == 0) S.xd[ch * 4 + (lane >> 3)] = ds.x;
    }
    __syncthreads();
    uint32_t x[3][8]; float d[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(S.xq)[i * 16 + ib * 2], v = reinterpret_cast<const uint4*>(S.xq)[i * 16 + ib * 2 + 1];
        x[i][0] = u.x; x[i][1] = u.y; x[i][2] = u.z; x[i][3] = u.w; x[i][4] = v.x; x[i][5] = v.y; x[i][6] = v.z; x[i][7] = v.w;
        #pragma unroll
        for (int s = 0; s < 8; s += 2) order<CODE>(x[i][s], x[i][s + 1]);
        d[i] = S.xd[i * 8 + ib];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        Grp nx[3]; Lk l[3];
        const int row = warp * 16 + k * 4 + j;
        #pragma unroll
        for (int i = 0; i < 3; ++i) look<CODE>(r[i], S.st, l[i]);
        if (j < 3) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) rd<CODE>(p, ((j + 1) * 3 + i) * SB, ib, nx[i]);
        }
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        grp<CODE>(r[0], l[0], x[0], d[0], a);
        grp<CODE>(r[1], l[1], x[1], d[1], a);
        grp<CODE>(r[2], l[2], x[2], d[2], a);
        const float v = row_sum(a, ib);
        if (ib == 0) S.hs[row] = v;
        #pragma unroll
        for (int i = 0; i < 3; ++i) r[i] = nx[i];
    }
}

template <int CODE, int NSB = 16, int FL = NF, typename OutT = float>  // 4 rows per warp; FL = 0: ap is the bf16 input itself, quantised here
__device__ __forceinline__ void w2_rows(const uint8_t* b0, const int8_t* ap, const uint32_t* flag, uint32_t seq, int warp, int lane, const Sh& S, OutT* yo) {
    constexpr int SB = Sbb<CODE>::v;
    const int tid = threadIdx.x, k = lane >> 3, ib = lane & 7;
    const uint8_t* p = b0 + (warp * 4 + k) * (NSB * SB);
    Grp r[G];
    #pragma unroll
    for (int u = 0; u < G; ++u) rd<CODE>(p, u * SB, ib, r[u]);
    tabs<CODE>(S.st);
    if constexpr (FL == 0) {
        #pragma unroll
        for (int ch = warp; ch < NSB * 2; ch += NW) {
            const uint2 b = *reinterpret_cast<const uint2*>(ap + ch * 256 + lane * 8);
            float v[4] = {__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u)};
            uint32_t qw; float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            reinterpret_cast<uint32_t*>(S.xq)[ch * 32 + lane] = qw;
            if ((lane & 7) == 0) S.xd[ch * 4 + (lane >> 3)] = ds.x;
        }
    } else {
    if (tid < FL) for (uint32_t n = 0; *(const volatile uint32_t*)(flag + tid) != seq;) if (++n > 400000000u) __trap();  // never seen: a clear error instead of a hung card
    __syncthreads();
    __threadfence();
    #pragma unroll
    for (int i = tid; i < 512; i += NT) {
        uint2 v;
        v.x = reinterpret_cast<const volatile uint32_t*>(ap)[i * 2]; v.y = reinterpret_cast<const volatile uint32_t*>(ap)[i * 2 + 1];
        order<CODE>(v.x, v.y);
        reinterpret_cast<uint2*>(S.xq)[i] = v;
    }
    if (tid < 128) S.xd[tid] = reinterpret_cast<const volatile float*>(ap + 4096)[tid * 2];
    }
    __syncthreads();
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int b = 0; b < NSB; b += 4) {
        #pragma unroll
        for (int g = 0; g < 4; g += G) {
            Lk l[G]; Grp nx[G];
            #pragma unroll
            for (int u = 0; u < G; ++u) look<CODE>(r[u], S.st, l[u]);
            if (g + G < 4 || b + 4 < NSB) {
                #pragma unroll
                for (int u = 0; u < G; ++u) rd<CODE>(p, (g + G + u) * SB, ib, nx[u]);
            }
            #pragma unroll
            for (int u = 0; u < G; ++u) {
                const uint4* xs = reinterpret_cast<const uint4*>(S.xq) + (b + g + u) * 16 + ib * 2;
                const uint4 e = xs[0], f = xs[1];
                uint32_t x[8] = {e.x, e.y, e.z, e.w, f.x, f.y, f.z, f.w};
                if constexpr (FL == 0) {
                    #pragma unroll
                    for (int s = 0; s < 8; s += 2) order<CODE>(x[s], x[s + 1]);
                }
                grp<CODE>(r[u], l[u], x, S.xd[(b + g + u) * 8 + ib], a);
            }
            #pragma unroll
            for (int u = 0; u < G; ++u) r[u] = nx[u];
        }
        p += 4 * SB;
    }
    const float v = row_sum(a, ib);
    if (ib == 0) yo[warp * 4 + k] = cvt_out<OutT>(v);
}

// block c of one expert: NF blocks of w1 (first), then N2 blocks of w2
__device__ __forceinline__ void exp_block(const ExpDesc& d, bool first, int c, const __nv_bfloat16* z, float cs, int8_t* ap, float* yo, uint32_t* flag, uint32_t seq, const Sh& S) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (d.base == nullptr) {
        if (first && threadIdx.x == 0) *(volatile uint32_t*)(flag + c) = seq;
        return;
    }
    if (first) {
        switch (d.c1) {
#define C1(C) case C: w1_rows<C>(d.base + (size_t)(c * NW * 16) * (3 * Sbb<C>::v), z, warp, lane, S); break;
            C1(DC_IQ2_XS) C1(DC_IQ2_XXS) C1(DC_IQ2_S) C1(DC_IQ1_M) C1(DC_IQ3_XXS)
#undef C1
            default: break;
        }
        __syncthreads();
        if (warp < NW / 4) {
            const int c0 = c * NW * 16 + warp * 64;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (lane < 16) {
                const float4 hv = *reinterpret_cast<const float4*>(S.hs + warp * 64 + lane * 4);
                v[0] = act_relu2(hv.x, cs); v[1] = act_relu2(hv.y, cs); v[2] = act_relu2(hv.z, cs); v[3] = act_relu2(hv.w, cs);
            }
            uint32_t qw; float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            if (lane < 16) {
                *reinterpret_cast<uint32_t*>(ap + c0 + lane * 4) = qw;
                if ((lane & 7) == 0) reinterpret_cast<float2*>(ap + 4096)[c0 / 32 + (lane >> 3)] = ds;
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) *(volatile uint32_t*)(flag + c) = seq;
    } else {
        const uint8_t* base = d.base + d.w2off;
        switch (d.c2) {
#define C2(C) case C: w2_rows<C>(base + (size_t)(c * NW * 4) * (16 * Sbb<C>::v), ap, flag, seq, warp, lane, S, yo + c * NW * 4); break;
            C2(DC_IQ2_XXS) C2(DC_IQ2_XS) C2(DC_IQ1_M) C2(DC_IQ1_S)
#undef C2
            default: break;
        }
    }
}

__device__ uint32_t x_gate;
__device__ unsigned long long x_hd[3];
// GATE (np == 1): block 0 holds the stream until the host has written its number, then the launch runs the one expert the host named in mapped memory (or none).
// grid np * (NF + N2): first the w1 blocks of all pairs, then the w2 blocks. Pairs of absent experts (base == nullptr) are skipped like in the old kernels.
template <bool GATE>
__global__ void __launch_bounds__(NT, 4) k_exp(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np,
                                                 const __nv_bfloat16* __restrict__ zb, int K10, float cs, int8_t* __restrict__ aq, float* __restrict__ y, uint32_t seq, int fs,
                                                 const volatile uint32_t* gate, uint32_t gseq, long long limit, volatile uint32_t* late, const volatile unsigned long long* hd) {
    // only as much shared memory as the layer's formats need (tab_words): what is left serves as L1 cache for the weights in flight
    extern __shared__ __align__(16) uint32_t s_dyn[];
    int8_t* const s_xq = reinterpret_cast<int8_t*>(s_dyn);
    float* const s_xd = reinterpret_cast<float*>(s_dyn) + 1024;
    uint32_t* const s_t = s_dyn + 1152;
    const Sh S{s_xq, s_xd, s_t, reinterpret_cast<float*>(s_dyn) + 512};
    const bool first = (int)blockIdx.x < NF * np;
    const int b = first ? blockIdx.x : blockIdx.x - NF * np, per = first ? NF : N2, i = b / per, c = b % per;
    uint32_t* const flag = x_flag + (fs * 10 + i) * 64;
    int p; ExpDesc d;
    if constexpr (GATE) {
        if (threadIdx.x == 0) {
            if (blockIdx.x == 0) {
                const long long t0 = clock64();
                bool ok;
                while (!(ok = *gate == gseq) && clock64() - t0 < limit) {}
                const unsigned long long b0 = ok ? hd[0] : 0ull;
                if (b0 != 0) {  // the copy stream writes the number behind the expert it brings
                    const volatile uint32_t* cf = reinterpret_cast<const volatile uint32_t*>(hd[3]);
                    while (!(ok = *cf == (uint32_t)hd[4]) && clock64() - t0 < limit) {}
                }
                if (!ok) *late = gseq;
                volatile unsigned long long* xh = x_hd;  // one reader for host memory, the others take it from the card
                xh[0] = ok ? b0 : 0ull;
                if (b0 != 0) { xh[1] = hd[1]; xh[2] = hd[2]; }
                __threadfence_system();
                *(volatile uint32_t*)&x_gate = gseq;
            } else while (*(const volatile uint32_t*)&x_gate != gseq) {}
            __threadfence();
        }
        __syncthreads();
        const volatile unsigned long long* xh = x_hd;
        const unsigned long long h0 = xh[0], h1 = xh[1];
        p = (int)xh[2];
        d.base = reinterpret_cast<const uint8_t*>(h0); d.w2off = (uint32_t)h1; d.c1 = (uint8_t)(h1 >> 32); d.c2 = (uint8_t)(h1 >> 40); d.flags = 0;
    } else { p = pl ? pl[i] : i; d = tab[ids[p]]; }
    exp_block(d, first, c, zb + (size_t)(p / K10) * 768, cs, aq + (size_t)p * 8192, y + (size_t)p * 768, flag, seq, S);
}
// The shared expert (w1 3072 -> 4096, w2 4096 -> 3072) in the same launch as the routed experts of its layer. 32 rows per block, so every block has the work of an expert block.
constexpr int S1 = 128, S2 = 96;
struct Shared { const uint8_t *r1, *r2; const __nv_bfloat16* x; __nv_bfloat16* y; int c1, c2; };
__device__ __align__(16) int8_t x_sq[2 * 8192];  // [stream]: activations between w1 and w2, laid out like those of an expert
__device__ uint32_t x_sflag[2 * S1];
// grid S1 + S2 + np * (NF + N2): all w1 blocks (they never wait), the shared expert's first, then all w2 blocks, both kinds in turn. Needs N2 * np >= S2.
__global__ void __launch_bounds__(NT, 4) k_exp_sh(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, int np, const __nv_bfloat16* __restrict__ zb, int K10, float cs,
                                                    int8_t* __restrict__ aq, float* __restrict__ y, uint32_t seq, int fs, const Shared sh) {
    extern __shared__ __align__(16) uint32_t s_dyn[];
    const Sh S{reinterpret_cast<int8_t*>(s_dyn), reinterpret_cast<float*>(s_dyn) + 1024, s_dyn + 1152, reinterpret_cast<float*>(s_dyn) + 512};
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, E1 = NF * np;
    int b = blockIdx.x;
    const bool first = b < S1 + E1;
    if (!first) b -= S1 + E1;
    const bool se = first ? b < S1 : b < 2 * S2 && (b & 1) == 0;  // a block of the shared expert
    b = first ? (se ? b : b - S1) : (b < 2 * S2 ? b >> 1 : b - S2);
    if (!se) {
        const int per = first ? NF : N2, p = b / per;
        exp_block(tab[ids[p]], first, b % per, zb + (size_t)(p / K10) * 768, cs, aq + (size_t)p * 8192, y + (size_t)p * 768, x_flag + (fs * 10 + p) * 64, seq, S);
        return;
    }
    int8_t* const ap = x_sq + fs * 8192;
    uint32_t* const flag = x_sflag + fs * S1;
    if (first) {
        float* const v1 = S.xd + 96;
        switch (sh.c1) {
#define C1(C) case C: w2_rows<C, 12, 0>(sh.r1 + (size_t)(b * NW * 4) * (12 * Sbb<C>::v), reinterpret_cast<const int8_t*>(sh.x), nullptr, 0u, warp, lane, S, v1); break;
            C1(DC_IQ3_S) C1(DC_IQ3_XXS) C1(DC_IQ2_XXS)
#undef C1
            default: break;
        }
        __syncthreads();
        if (warp == 0) {  // the 32 outputs are one group of the next matrix' input; they pass through bf16 like in the separate launches
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = act_relu2(__bfloat162float(cvt_out<__nv_bfloat16>(v1[(lane & 7) * 4 + i])), cs);
            uint32_t qw; float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            if (lane < 8) reinterpret_cast<uint32_t*>(ap)[b * 8 + lane] = qw;
            if (lane == 0) reinterpret_cast<float2*>(ap + 4096)[b] = ds;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) *(volatile uint32_t*)(flag + b) = seq;
    } else {
        switch (sh.c2) {
#define C2(C) case C: w2_rows<C, 16, S1>(sh.r2 + (size_t)(b * NW * 4) * (16 * Sbb<C>::v), ap, flag, seq, warp, lane, S, sh.y + b * NW * 4); break;
            C2(DC_IQ3_S) C2(DC_IQ3_XXS) C2(DC_IQ2_S) C2(DC_IQ2_XS)
#undef C2
            default: break;
        }
    }
}
inline int tab_words(int c) { return c == DC_IQ2_XXS || c == DC_IQ3_XXS ? 256 : c == DC_IQ2_XS || c == DC_IQ3_S ? 512 : c == DC_IQ2_S ? 1024 : 2048; }
inline bool w1_ok(int c) { return c == DC_IQ1_M || c == DC_IQ2_XXS || c == DC_IQ2_XS || c == DC_IQ2_S || c == DC_IQ3_XXS; }
inline bool w2_ok(int c) { return c == DC_IQ1_S || c == DC_IQ1_M || c == DC_IQ2_XXS || c == DC_IQ2_XS; }

struct Dev { uint32_t seq[2] = {0, 0}; cudaStream_t st[2] = {nullptr, nullptr}; int n = 0; };
static Dev s_dev[16];
static bool launch(const ExpDesc* tab, const int* ids, const int* pl, int np, int K10, float cs, const __nv_bfloat16* z, int8_t* aq, float* y, int dev, cudaStream_t st) {
    const int c1 = g_x86_c1, c2 = g_x86_c2;
    g_x86_c1 = g_x86_c2 = 0;
    if (c1 == 0 || np < 1 || np > 10 || !w1_ok(c1) || !w2_ok(c2) || !gin86::is_ampere()) return false;
    Dev& d = s_dev[dev & 15];
    if (d.n == 0) {
        k_tab<<<8, 256, 0, st>>>();
        cudaStreamSynchronize(st);  // the tables serve both streams
        std::fprintf(stderr, "[ncx] routed experts decode: Ampere kernel, w1 + w2 in one launch (NCX_OPT 8388608)\n");
    }
    int fs = 0;
    while (fs < d.n && d.st[fs] != st) ++fs;
    if (fs == 2) return false;
    if (fs == d.n) d.st[d.n++] = st;
    if (++d.seq[fs] == 0) d.seq[fs] = 1;
    k_exp<false><<<np * (NF + N2), NT, 4 * (size_t)(1152 + std::max(tab_words(c1), tab_words(c2))), st>>>(tab, ids, pl, np, z, K10, cs, aq, y, d.seq[fs], fs, nullptr, 0u, 0ll, nullptr, nullptr);
    return true;
}
inline bool sh_ok(int c1, int c2) { return (c1 == DC_IQ3_S || c1 == DC_IQ3_XXS || c1 == DC_IQ2_XXS) && (c2 == DC_IQ3_S || c2 == DC_IQ3_XXS || c2 == DC_IQ2_S || c2 == DC_IQ2_XS); }
static bool launch_sh(int c1, int c2, const ExpDesc* tab, const int* ids, int np, int K10, float cs, const __nv_bfloat16* z, int8_t* aq, float* y, const Shared& sh, cudaStream_t st) {
    Dev& d = s_dev[0];
    int fs = 0;
    while (fs < d.n && d.st[fs] != st) ++fs;
    if (fs == d.n || N2 * np < S2 || np > 10 || !w1_ok(c1) || !w2_ok(c2) || !sh_ok(sh.c1, sh.c2)) return false;  // the first launch of the stream goes the other way
    if (!sh.y) return true;  // only asked
    static bool said = false;
    if (!said) { said = true; std::fprintf(stderr, "[ncx] routed experts + shared expert decode: one launch behind the mixer (NCX_EXP_SH)\n"); }
    if (++d.seq[fs] == 0) d.seq[fs] = 1;
    const size_t sm = 4 * (size_t)(1152 + std::max(std::max(tab_words(c1), tab_words(c2)), std::max(tab_words(sh.c1), tab_words(sh.c2))));
    k_exp_sh<<<S1 + S2 + np * (NF + N2), NT, sm, st>>>(tab, ids, np, z, K10, cs, aq, y, d.seq[fs], fs, sh);
    return true;
}
static bool launch_gate(int c1, int c2, int K10, float cs, const __nv_bfloat16* z, int8_t* aq, float* y, const void* gate, uint32_t gseq, long long limit, void* late, const void* hd, cudaStream_t st) {
    Dev& d = s_dev[0];
    int fs = 0;
    while (fs < d.n && d.st[fs] != st) ++fs;
    if (fs == d.n || !w1_ok(c1) || !w2_ok(c2)) return false;  // the first launch of the stream goes the other way
    if (++d.seq[fs] == 0) d.seq[fs] = 1;
    k_exp<true><<<NF + N2, NT, 4 * (size_t)(1152 + std::max(tab_words(c1), tab_words(c2))), st>>>(nullptr, nullptr, nullptr, 1, z, K10, cs, aq, y, d.seq[fs], fs,
        (const volatile uint32_t*)gate, gseq, limit, (volatile uint32_t*)late, (const volatile unsigned long long*)hd);
    return true;
}
}  // namespace exp86
#endif
