// src/kernels/cpu/iq_sb_avx2.inl - one-token i-quant expert rows in two passes (STRATA_IQ_SB=1).  Included by iq_avx2.cpp,
// inside its anonymous namespace.
//
// Pass 1 prepares the grid indices, signs and scales of kSbBlocks blocks with vector code; pass 2 makes their dots.  The
// grid loads and the multiplies of pass 2 then do not wait for the bit unpacking of their own block, and the unpacking
// does not fill the scheduler while they run.  The int32 lanes and the order of the float additions are
// row_dot_ggml_one's, so the bits are ggml's one-token dot.
// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS after the superblock rows of the Nemochonk engine (commit 3927f9b0a); IQ3_S is new.
#if defined(_MSC_VER)
#define SB_INL __forceinline
#else
#define SB_INL inline __attribute__((always_inline))
#endif

constexpr int kSbBlocks = 16;
constexpr int kSbPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};   // the dword of half h after an in-lane pack of halves 0-3 and 4-7

struct SbPrep {
    alignas(32) uint16_t ix[64];
    alignas(32) uint32_t sg[8];
    alignas(32) int16_t sc[16];
};

SB_INL __m256i sb_ld(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }
SB_INL void sb_st(void* p, __m256i v) { _mm256_store_si256((__m256i*) p, v); }
SB_INL __m256i sb_bc(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }
SB_INL __m256i sb_sc2(const void* p) {   // two int16 scales, eight lanes of each
    return _mm256_shuffle_epi8(sb_bc(p), _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
                                                          2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3));
}
// 7 sign bits a byte -> bit 7 = their parity (ksigns_iq2xs)
SB_INL __m256i sb_parity(__m256i v) {
    const __m256i f = _mm256_and_si256(_mm256_xor_si256(v, _mm256_srli_epi64(v, 4)), _mm256_set1_epi8(15));
    const __m256i tab = _mm256_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0,
                                         0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0);
    return _mm256_or_si256(v, _mm256_shuffle_epi8(tab, f));
}
SB_INL __m256i sb_parity28(__m256i w) {   // four 7-bit fields a dword -> four sign bytes
    w = _mm256_and_si256(w, _mm256_set1_epi32(0x0fffffff));
    w = _mm256_add_epi32(w, _mm256_and_si256(w, _mm256_set1_epi32(0x0fffff80)));
    w = _mm256_add_epi32(w, _mm256_and_si256(w, _mm256_set1_epi32(0x1fff8000)));
    w = _mm256_add_epi32(w, _mm256_and_si256(w, _mm256_set1_epi32(0x3f800000)));
    return sb_parity(w);
}
SB_INL __m256i sb_sc28(__m256i w) {   // 2 * (w >> 28) + 1 in both halves of the dword
    w = _mm256_or_si256(_mm256_slli_epi32(_mm256_srli_epi32(w, 28), 1), _mm256_set1_epi32(1));
    return _mm256_or_si256(w, _mm256_slli_epi32(w, 16));
}
SB_INL __m256i sb_sc4(const uint8_t* p) {   // 8 bytes of two 4-bit scales -> 2 s + 1, int16 pairs
    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    return _mm256_or_si256(_mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(b, 1), _mm256_slli_epi32(b, 13)),
                                            _mm256_set1_epi32(0x001e001e)), _mm256_set1_epi32(0x00010001));
}
// four 64-bit grid entries: broadcast loads merged with blends, so the shuffle port stays free
SB_INL __m256i sb_g4(const uint64_t* g, unsigned a, unsigned b, unsigned c, unsigned d) {
#define SB_Q(i) _mm256_castpd_si256(_mm256_broadcast_sd((const double*) &g[i]))
    return _mm256_blend_epi32(_mm256_blend_epi32(SB_Q(a), SB_Q(b), 0x0C), _mm256_blend_epi32(SB_Q(c), SB_Q(d), 0xC0), 0xF0);
#undef SB_Q
}
// eight 32-bit grid entries, the same way
template <class I> SB_INL __m256i sb_g8(const uint32_t* g, const I* q) {
#define SB_D(k) _mm256_castps_si256(_mm256_broadcast_ss((const float*) &g[q[k]]))
    const __m256i a = _mm256_blend_epi32(SB_D(0), SB_D(1), 0x02), b = _mm256_blend_epi32(SB_D(2), SB_D(3), 0x08);
    const __m256i c = _mm256_blend_epi32(SB_D(4), SB_D(5), 0x20), d = _mm256_blend_epi32(SB_D(6), SB_D(7), 0x80);
#undef SB_D
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, d, 0xC0), 0xF0);
}

// prep: pass 1 of one block.  grid / sign / scale: pass 2, half h (32 values).
template <int TY> struct Sb;
template <> struct Sb<16> {   // IQ2_XXS
    static constexpr int kBytes = 66; static constexpr float K = 0.125f;
    static SB_INL void prep(const uint8_t* b, SbPrep& p) {   // each 8 bytes: four grid bytes, then the sign word
        const __m256i w = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_loadu_ps((const float*) (b + 2)),
                                                                _mm256_loadu_ps((const float*) (b + 34)), 0xDD));
        sb_st(p.sg, sb_parity28(w));
        sb_st(p.sc, sb_sc28(w));
    }
    static SB_INL __m256i grid(const uint8_t* b, const SbPrep&, int h) { const uint8_t* q = b + 2 + 8 * h; return sb_g4(iq2xxs_grid, q[0], q[1], q[2], q[3]); }
    static SB_INL const void* sign(const uint8_t*, const SbPrep& p, int h) { return p.sg + kSbPos[h]; }
    static SB_INL __m256i scale(const SbPrep& p, int h) { return sb_bc(p.sc + 2 * kSbPos[h]); }
};
template <> struct Sb<17> {   // IQ2_XS
    static constexpr int kBytes = 74; static constexpr float K = 0.125f;
    static SB_INL void prep(const uint8_t* b, SbPrep& p) {
        const __m256i u = sb_ld(b + 2), v = sb_ld(b + 34), m = _mm256_set1_epi16(511);
        sb_st(p.ix, _mm256_and_si256(u, m));
        sb_st(p.ix + 16, _mm256_and_si256(v, m));
        sb_st(p.sg, sb_parity(_mm256_packus_epi16(_mm256_srli_epi16(u, 9), _mm256_srli_epi16(v, 9))));
        sb_st(p.sc, sb_sc4(b + 66));
    }
    static SB_INL __m256i grid(const uint8_t*, const SbPrep& p, int h) { const uint16_t* q = p.ix + 4 * h; return sb_g4(iq2xs_grid, q[0], q[1], q[2], q[3]); }
    static SB_INL const void* sign(const uint8_t*, const SbPrep& p, int h) { return p.sg + kSbPos[h]; }
    static SB_INL __m256i scale(const SbPrep& p, int h) { return sb_sc2(p.sc + 2 * h); }
};
template <> struct Sb<22> {   // IQ2_S
    static constexpr int kBytes = 82; static constexpr float K = 0.125f;
    static SB_INL void prep(const uint8_t* b, SbPrep& p) {
        const __m256i h = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (b + 66)));
        const __m256i mul = _mm256_set1_epi64x(0x0004001000400100ll), m = _mm256_set1_epi16(0x300);
        const __m256i h0 = _mm256_shuffle_epi8(h, _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1,
                                                                   2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1));
        const __m256i h1 = _mm256_shuffle_epi8(h, _mm256_setr_epi8(4, -1, 4, -1, 4, -1, 4, -1, 5, -1, 5, -1, 5, -1, 5, -1,
                                                                   6, -1, 6, -1, 6, -1, 6, -1, 7, -1, 7, -1, 7, -1, 7, -1));
        sb_st(p.ix, _mm256_or_si256(_mm256_and_si256(_mm256_mullo_epi16(h0, mul), m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (b + 2)))));
        sb_st(p.ix + 16, _mm256_or_si256(_mm256_and_si256(_mm256_mullo_epi16(h1, mul), m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (b + 18)))));
        sb_st(p.sc, sb_sc4(b + 74));
    }
    static SB_INL __m256i grid(const uint8_t*, const SbPrep& p, int h) { const uint16_t* q = p.ix + 4 * h; return sb_g4(iq2s_grid, q[0], q[1], q[2], q[3]); }
    static SB_INL const void* sign(const uint8_t* b, const SbPrep&, int h) { return b + 34 + 4 * h; }
    static SB_INL __m256i scale(const SbPrep& p, int h) { return sb_sc2(p.sc + 2 * h); }
};
template <> struct Sb<18> {   // IQ3_XXS
    static constexpr int kBytes = 98; static constexpr float K = 0.25f;
    static SB_INL void prep(const uint8_t* b, SbPrep& p) {
        const __m256i w = sb_ld(b + 66);
        sb_st(p.sg, sb_parity28(w));
        sb_st(p.sc, sb_sc28(w));
    }
    static SB_INL __m256i grid(const uint8_t* b, const SbPrep&, int h) { return sb_g8(iq3xxs_grid, b + 2 + 8 * h); }
    static SB_INL const void* sign(const uint8_t*, const SbPrep& p, int h) { return p.sg + h; }
    static SB_INL __m256i scale(const SbPrep& p, int h) { return sb_bc(p.sc + 2 * h); }
};
template <> struct Sb<21> {   // IQ3_S
    static constexpr int kBytes = 110; static constexpr float K = 1.0f;
    static SB_INL void prep(const uint8_t* b, SbPrep& p) {
        const __m256i qh = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (b + 66)));
        const __m256i to8 = _mm256_setr_epi16(256, 128, 64, 32, 16, 8, 4, 2, 256, 128, 64, 32, 16, 8, 4, 2);   // bit k -> bit 8
        __m256i pick = _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1,
                                        1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1);
        for (int j = 0; j < 4; ++j) {
            const __m256i hi = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(qh, pick), to8), _mm256_set1_epi16(0x100));
            sb_st(p.ix + 16 * j, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * j))), hi));
            pick = _mm256_add_epi8(pick, _mm256_set1_epi16(2));   // the next two qh bytes; the 0xff bytes stay "zero"
        }
        const __m128i s = _mm_cvtsi32_si128((int) u32(b + 106)), m4 = _mm_set1_epi8(15);
        const __m256i v = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4)));
        const __m256i o = _mm256_or_si256(_mm256_slli_epi32(v, 1), _mm256_set1_epi32(1));
        sb_st(p.sc, _mm256_or_si256(o, _mm256_slli_epi32(o, 16)));
    }
    static SB_INL __m256i grid(const uint8_t*, const SbPrep& p, int h) { return sb_g8(iq3s_grid, p.ix + 8 * h); }
    static SB_INL const void* sign(const uint8_t* b, const SbPrep&, int h) { return b + 74 + 4 * h; }
    static SB_INL __m256i scale(const SbPrep& p, int h) { return sb_bc(p.sc + 2 * h); }
};

template <int TY> SB_INL __m256i sb_half(const uint8_t* b, const SbPrep& p, const int8_t* y, int h) {
    const __m256i ys = _mm256_sign_epi8(sb_ld(y + 32 * h), sgn_vec_at((const uint8_t*) Sb<TY>::sign(b, p, h)));
    return _mm256_madd_epi16(_mm256_maddubs_epi16(Sb<TY>::grid(b, p, h), ys), Sb<TY>::scale(p, h));
}

template <int TY> void sb_rows(const uint8_t* w, size_t row_bytes, int nb, const block_q8_K* y, float* out, int r0, int r1) {
    using F = Sb<TY>;
    const int pf = prefetch_distance(), step = kSbBlocks / nb;
    SbPrep prep[kSbBlocks];
    for (int a = r0; a < r1; a += step) {
        const int e = a + step < r1 ? a + step : r1;
        SbPrep* p = prep;
        for (int r = a; r < e; ++r)
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b = w + (size_t) r * row_bytes + (size_t) i * F::kBytes;
                rows_ahead(b, pf);
                F::prep(b, *p++);
            }
        const SbPrep* q = prep;
        for (int r = a; r < e; ++r) {
            __m256 acc = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i, ++q) {
                const uint8_t* b = w + (size_t) r * row_bytes + (size_t) i * F::kBytes;
                const int8_t* v = y[i].qs;
                const __m256i s0 = _mm256_add_epi32(sb_half<TY>(b, *q, v, 0), sb_half<TY>(b, *q, v, 1));
                const __m256i s1 = _mm256_add_epi32(sb_half<TY>(b, *q, v, 2), sb_half<TY>(b, *q, v, 3));
                const __m256i s2 = _mm256_add_epi32(sb_half<TY>(b, *q, v, 4), sb_half<TY>(b, *q, v, 5));
                const __m256i s3 = _mm256_add_epi32(sb_half<TY>(b, *q, v, 6), sb_half<TY>(b, *q, v, 7));
                const __m256i s = _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3));
                acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(u16(b)) * y[i].d), _mm256_cvtepi32_ps(s), acc);
            }
            out[r] = F::K * plain::ggml_hsum8(acc);
        }
    }
}
#undef SB_INL
