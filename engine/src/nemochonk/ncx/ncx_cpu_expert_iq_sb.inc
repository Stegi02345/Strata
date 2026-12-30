// Row kernels for one token that prepare indices, signs and scales of a whole superblock with vector code (included by ncx_cpu_expert_iq_avx2_fast.cpp).
// Same integers per lane and same float order as rows_iq1m_1 / rows_iq1s_1 / rows_iq_std_r2, so the results are bit-identical. Zero 32-blocks are not skipped (they add 0).
#if defined(_MSC_VER)
#define NCX_SB_INL __forceinline
#else
#define NCX_SB_INL inline __attribute__((always_inline))
#endif
constexpr int kSbPos[8] = {0, 1, 4, 5, 2, 3, 6, 7};  // dword of block ib after an in-lane pack of blocks 0..3 and 4..7

NCX_SB_INL __m256i sb_ld(const void* p) { return _mm256_loadu_si256((const __m256i*)p); }
NCX_SB_INL void sb_st(void* p, __m256i v) { _mm256_store_si256((__m256i*)p, v); }
NCX_SB_INL __m256i sb_bc(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*)p)); }
NCX_SB_INL __m256i sb_bc16(const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)p)); }
NCX_SB_INL __m256i sb_sc2(const void* p) {  // two int16 -> 8 of each
    return _mm256_shuffle_epi8(sb_bc(p), _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3));
}
// x with the 32 sign bits at p applied; per byte: bit + (0x80 - bit) is negative if the bit is set, else positive
NCX_SB_INL __m256i sb_sign(const int8_t* x, const void* p) {
    const __m256i b = _mm256_shuffle_epi8(sb_bc(p), _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i t = _mm256_and_si256(b, _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull)));
    return _mm256_sign_epi8(_mm256_load_si256((const __m256i*)x), _mm256_add_epi8(t, _mm256_set1_epi64x(0x01406070787c7e7fll)));
}
NCX_SB_INL __m256i sb_parity(__m256i v) {  // 7 sign bits per byte -> + even parity in bit 7
    const __m256i f = _mm256_and_si256(_mm256_xor_si256(v, _mm256_srli_epi64(v, 4)), _mm256_set1_epi8(15));
    return _mm256_or_si256(v, _mm256_shuffle_epi8(_mm256_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0,
                                                                   0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0), f));
}
NCX_SB_INL __m256i sb_parity28(__m256i w) {  // four 7-bit fields per dword -> bytes with parity
    w = _mm256_and_si256(w, _mm256_set1_epi32(0x0fffffff));
    w = _mm256_add_epi32(w, _mm256_and_si256(w, _mm256_set1_epi32(0x0fffff80)));
    w = _mm256_add_epi32(w, _mm256_and_si256(w, _mm256_set1_epi32(0x1fff8000)));
    w = _mm256_add_epi32(w, _mm256_and_si256(w, _mm256_set1_epi32(0x3f800000)));
    return sb_parity(w);
}
NCX_SB_INL __m256i sb_sc28(__m256i w) {  // 2 * (w >> 28) + 1 in both halves of the dword
    w = _mm256_or_si256(_mm256_srli_epi32(w, 27), _mm256_set1_epi32(1));
    return _mm256_or_si256(w, _mm256_slli_epi32(w, 16));
}
NCX_SB_INL __m256i sb_sc4(const uint8_t* p) {  // 8 bytes of two 4-bit scales -> 2 s + 1, int16 pairs
    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
    return _mm256_or_si256(_mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(b, 1), _mm256_slli_epi32(b, 13)), _mm256_set1_epi32(0x001e001e)), _mm256_set1_epi32(0x00010001));
}
// four grid entries; indices read in pairs: fewer loads (the load ports are the limit)
NCX_SB_INL __m256i sb_g4(const uint64_t* g, const uint16_t* q) {
    const uint32_t a = iq_u32((const uint8_t*)q), b = iq_u32((const uint8_t*)(q + 2));
    return load4x64(&g[(uint16_t)a], &g[a >> 16], &g[(uint16_t)b], &g[b >> 16]);
}
NCX_SB_INL __m256i sb_g4(const uint64_t* g, const uint8_t* q) {
    const uint32_t a = iq_u16(q), b = iq_u16(q + 2);
    return load4x64(&g[(uint8_t)a], &g[a >> 8], &g[(uint8_t)b], &g[b >> 8]);
}
struct SbTmp { alignas(32) uint16_t ix[32]; alignas(32) uint32_t sg[8]; alignas(32) int16_t sc[16]; float scf, b; };

template <int CODE> struct SbDec;
template <> struct SbDec<DC_IQ2_XXS> {
    static constexpr int SBB = 66; static constexpr float K = 0.125f;
    static NCX_SB_INL void prep(const uint8_t* sb, SbTmp& t) {
        const __m256i w = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_loadu_ps((const float*)(sb + 2)), _mm256_loadu_ps((const float*)(sb + 34)), 0xDD));
        sb_st(t.sg, sb_parity28(w)); sb_st(t.sc, sb_sc28(w));
    }
    template <int I> static NCX_SB_INL __m256i dot(const uint8_t* sb, const SbTmp& t, const int8_t* x) {
        const uint8_t* q = sb + 2 + I * 8; const uint64_t* g = iqtab::iq2xxs_grid;
        return _mm256_madd_epi16(_mm256_maddubs_epi16(sb_g4(g, q), sb_sign(x + I * 32, t.sg + kSbPos[I])), sb_bc(t.sc + 2 * kSbPos[I]));
    }
};
template <> struct SbDec<DC_IQ2_XS> {
    static constexpr int SBB = 74; static constexpr float K = 0.125f;
    static NCX_SB_INL void prep(const uint8_t* sb, SbTmp& t) {
        const __m256i a = sb_ld(sb + 2), b = sb_ld(sb + 34), m = _mm256_set1_epi16(511);
        sb_st(t.ix, _mm256_and_si256(a, m)); sb_st(t.ix + 16, _mm256_and_si256(b, m));
        sb_st(t.sg, sb_parity(_mm256_packus_epi16(_mm256_srli_epi16(a, 9), _mm256_srli_epi16(b, 9)))); sb_st(t.sc, sb_sc4(sb + 66));
    }
    template <int I> static NCX_SB_INL __m256i dot(const uint8_t*, const SbTmp& t, const int8_t* x) {
        const uint16_t* q = t.ix + I * 4; const uint64_t* g = iqtab::iq2xs_grid;
        return _mm256_madd_epi16(_mm256_maddubs_epi16(sb_g4(g, q), sb_sign(x + I * 32, t.sg + kSbPos[I])), sb_sc2(t.sc + 2 * I));
    }
};
template <> struct SbDec<DC_IQ2_S> {
    static constexpr int SBB = 82; static constexpr float K = 0.125f;
    static NCX_SB_INL void prep(const uint8_t* sb, SbTmp& t) {
        const __m256i h = _mm256_castpd_si256(_mm256_broadcast_sd((const double*)(sb + 66))), mul = _mm256_set1_epi64x(0x0004001000400100ll), m = _mm256_set1_epi16(0x300);
        const __m256i h0 = _mm256_shuffle_epi8(h, _mm256_setr_epi8(0, -1, 0, -1, 0, -1, 0, -1, 1, -1, 1, -1, 1, -1, 1, -1, 2, -1, 2, -1, 2, -1, 2, -1, 3, -1, 3, -1, 3, -1, 3, -1));
        const __m256i h1 = _mm256_shuffle_epi8(h, _mm256_setr_epi8(4, -1, 4, -1, 4, -1, 4, -1, 5, -1, 5, -1, 5, -1, 5, -1, 6, -1, 6, -1, 6, -1, 6, -1, 7, -1, 7, -1, 7, -1, 7, -1));
        sb_st(t.ix, _mm256_or_si256(_mm256_and_si256(_mm256_mullo_epi16(h0, mul), m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sb + 2)))));
        sb_st(t.ix + 16, _mm256_or_si256(_mm256_and_si256(_mm256_mullo_epi16(h1, mul), m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sb + 18)))));
        sb_st(t.sc, sb_sc4(sb + 74));
    }
    template <int I> static NCX_SB_INL __m256i dot(const uint8_t* sb, const SbTmp& t, const int8_t* x) {
        const uint16_t* q = t.ix + I * 4; const uint64_t* g = iqtab::iq2s_grid;
        return _mm256_madd_epi16(_mm256_maddubs_epi16(sb_g4(g, q), sb_sign(x + I * 32, sb + 34 + I * 4)), sb_sc2(t.sc + 2 * I));
    }
};
template <> struct SbDec<DC_IQ3_XXS> {
    static constexpr int SBB = 98; static constexpr float K = 0.25f;
    static NCX_SB_INL void prep(const uint8_t* sb, SbTmp& t) { const __m256i w = sb_ld(sb + 66); sb_st(t.sg, sb_parity28(w)); sb_st(t.sc, sb_sc28(w)); }
    template <int I> static NCX_SB_INL __m256i dot(const uint8_t* sb, const SbTmp& t, const int8_t* x) {
        const uint8_t* q = sb + 2 + I * 8; const auto* g = iqtab::iq3xxs_grid;
        const __m256i v = _mm256_set_epi32((int)g[q[7]], (int)g[q[6]], (int)g[q[5]], (int)g[q[4]], (int)g[q[3]], (int)g[q[2]], (int)g[q[1]], (int)g[q[0]]);
        return _mm256_madd_epi16(_mm256_maddubs_epi16(v, sb_sign(x + I * 32, t.sg + I)), sb_bc(t.sc + 2 * I));
    }
};
// IQ1: weights + 1 in {0, 1, 2}; prep returns the correction 8 * sum(c * sum8(x)) in eight lanes
template <> struct SbDec<DC_IQ1_M> {
    static constexpr int SBB = 56;
    static NCX_SB_INL uint16_t scale(const uint8_t* sb) { const uint64_t v = iq_u64(sb + 48); return (uint16_t)(((v >> 12) & 0xF) | ((v >> 24) & 0xF0) | ((v >> 36) & 0xF00) | ((v >> 48) & 0xF000)); }
    static NCX_SB_INL __m256i prep(const uint8_t* sb, SbTmp& t, const int16_t* bs) {
        const __m256i h = sb_bc16(sb + 32), mul = _mm256_set1_epi64x(0x0010000100100100ll), m = _mm256_set1_epi16(0x700);
        // scales * 8 of the 16-blocks 0..3 8..11 | 4..7 12..15
        const __m256i s = _mm256_shuffle_epi8(_mm256_castpd_si256(_mm256_broadcast_sd((const double*)(sb + 48))),
                                              _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5, 2, 3, 2, 3, 2, 3, 2, 3, 6, 7, 6, 7, 6, 7, 6, 7));
        const __m256i s8 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(s, _mm256_set1_epi64x(0x0010008004002000ll)), 9), _mm256_set1_epi16(0x70)), _mm256_set1_epi16(8));
        sb_st(t.sc, s8);
        // nibble of each group at bits 8..11: 3 index bits, 1 shift bit
        const __m256i p0 = _mm256_mullo_epi16(_mm256_shuffle_epi8(h, _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 1, -1, 2, 3, 2, 3, 2, 3, 3, -1, 4, 5, 4, 5, 4, 5, 5, -1, 6, 7, 6, 7, 6, 7, 7, -1)), mul);
        const __m256i p1 = _mm256_mullo_epi16(_mm256_shuffle_epi8(h, _mm256_setr_epi8(8, 9, 8, 9, 8, 9, 9, -1, 10, 11, 10, 11, 10, 11, 11, -1, 12, 13, 12, 13, 12, 13, 13, -1, 14, 15, 14, 15, 14, 15, 15, -1)), mul);
        sb_st(t.ix, _mm256_or_si256(_mm256_and_si256(p0, m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)sb))));
        sb_st(t.ix + 16, _mm256_or_si256(_mm256_and_si256(p1, m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sb + 16)))));
        const __m256i two = _mm256_set1_epi16(2), seven = _mm256_set1_epi16(7);
        const __m256i c0 = _mm256_mullo_epi16(_mm256_add_epi16(_mm256_and_si256(_mm256_srli_epi16(p0, 10), two), seven), _mm256_unpacklo_epi16(s8, s8));
        const __m256i c1 = _mm256_mullo_epi16(_mm256_add_epi16(_mm256_and_si256(_mm256_srli_epi16(p1, 10), two), seven), _mm256_unpackhi_epi16(s8, s8));
        return _mm256_add_epi32(_mm256_madd_epi16(c0, sb_ld(bs)), _mm256_madd_epi16(c1, sb_ld(bs + 16)));
    }
    template <int I> static NCX_SB_INL __m256i dot(const uint8_t*, const SbTmp& t, const int8_t* x) {
        const uint16_t* q = t.ix + I * 4; const uint64_t* g = iqtab::iq1s_grid;
        return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_add_epi8(sb_g4(g, q), _mm256_set1_epi8(1)), _mm256_load_si256((const __m256i*)(x + I * 32))), sb_sc2(t.sc + 2 * kSbPos[I]));
    }
};
template <> struct SbDec<DC_IQ1_S> {
    static constexpr int SBB = 50;
    static NCX_SB_INL uint16_t scale(const uint8_t* sb) { return iq_u16(sb); }
    static NCX_SB_INL __m256i prep(const uint8_t* sb, SbTmp& t, const int16_t* bs) {
        const __m256i h = sb_bc16(sb + 34), mul = _mm256_set1_epi64x(0x0080000400200100ll), m = _mm256_set1_epi16(0x700);
        const __m256i p0 = _mm256_mullo_epi16(_mm256_shuffle_epi8(h, _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 1, -1, 2, 3, 2, 3, 2, 3, 3, -1, 4, 5, 4, 5, 4, 5, 5, -1, 6, 7, 6, 7, 6, 7, 7, -1)), mul);
        const __m256i p1 = _mm256_mullo_epi16(_mm256_shuffle_epi8(h, _mm256_setr_epi8(8, 9, 8, 9, 8, 9, 9, -1, 10, 11, 10, 11, 10, 11, 11, -1, 12, 13, 12, 13, 12, 13, 13, -1, 14, 15, 14, 15, 14, 15, 15, -1)), mul);
        sb_st(t.ix, _mm256_or_si256(_mm256_and_si256(p0, m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sb + 2)))));
        sb_st(t.ix + 16, _mm256_or_si256(_mm256_and_si256(p1, m), _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sb + 18)))));
        const __m256i s8 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(h, 8), _mm256_set1_epi16(0x70)), _mm256_set1_epi16(8));  // both lanes the same
        sb_st(t.sc, _mm256_blend_epi32(_mm256_unpacklo_epi16(s8, s8), _mm256_unpackhi_epi16(s8, s8), 0xF0));
        const __m256i c = _mm256_mullo_epi16(_mm256_add_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 14), _mm256_set1_epi16(2)), _mm256_set1_epi16(7)), s8);
        const __m256i c0 = _mm256_shuffle_epi8(c, _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7));
        const __m256i c1 = _mm256_shuffle_epi8(c, _mm256_setr_epi8(8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15));
        return _mm256_add_epi32(_mm256_madd_epi16(c0, sb_ld(bs)), _mm256_madd_epi16(c1, sb_ld(bs + 16)));
    }
    template <int I> static NCX_SB_INL __m256i dot(const uint8_t*, const SbTmp& t, const int8_t* x) {
        const uint16_t* q = t.ix + I * 4; const uint64_t* g = iqtab::iq1s_grid;
        return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_add_epi8(sb_g4(g, q), _mm256_set1_epi8(1)), _mm256_load_si256((const __m256i*)(x + I * 32))), sb_bc(t.sc + 2 * I));
    }
};

// Two passes over about 16 superblocks: first everything prep() computes, then the dots. In one pass the dots wait for prep in the scheduler and block it.
template <int CODE, class H>
void rows_iq_sb_avx2(const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* qx, float* out, H hf) {
    using D = SbDec<CODE>;
    constexpr bool iq1 = CODE == DC_IQ1_M || CODE == DC_IQ1_S;
    constexpr int NT = 16;
    const size_t rowb = (size_t)nsb * D::SBB, pf = hf.pf(rowb);
    const int s0 = hf.first(nsb), s1 = hf.last(nsb), ns = s1 - s0;
    if (ns <= 0) return;
    const int step = ns >= NT ? 1 : NT / ns;
    SbTmp tmp[32];
    for (int i0 = 0; i0 < nrows; i0 += step) {
        const int i1 = std::min(nrows, i0 + step);
        SbTmp* t = tmp;
        for (int i = i0; i < i1; ++i) {
            const uint8_t* sb = base + (size_t)(r0 + i) * rowb + (size_t)s0 * D::SBB;
            for (int s = s0; s < s1; ++s, sb += D::SBB, ++t) {
                _mm_prefetch((const char*)(sb + pf), _MM_HINT_T0);
                if constexpr (iq1) {
                    const __m256i b = D::prep(sb, *t, qx[s].bsums8);
                    __m128i c = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
                    c = _mm_add_epi32(c, _mm_shuffle_epi32(c, 0x4E)); c = _mm_srai_epi32(_mm_add_epi32(c, _mm_shuffle_epi32(c, 0xB1)), 3);
                    t->scf = (h2f_avx2(D::scale(sb)) * 0.125f) * qx[s].d;
                    t->b = t->scf * _mm_cvtss_f32(_mm_cvtepi32_ps(c));
                } else {
                    D::prep(sb, *t);
                    t->scf = h2f_avx2(iq_u16(sb)) * (qx[s].d * D::K);
                }
            }
        }
        const SbTmp* u = tmp;
        for (int i = i0; i < i1; ++i) {
            const uint8_t* sb = base + (size_t)(r0 + i) * rowb + (size_t)s0 * D::SBB;
            __m256 accf = hf.begin(i);
            for (int s = s0; s < s1; ++s, sb += D::SBB, ++u) {
                if (!qx[s].nz32) continue;
                const int8_t* x = qx[s].qs;
                const __m256i a0 = _mm256_add_epi32(D::template dot<0>(sb, *u, x), D::template dot<1>(sb, *u, x)), a1 = _mm256_add_epi32(D::template dot<2>(sb, *u, x), D::template dot<3>(sb, *u, x));
                const __m256i a2 = _mm256_add_epi32(D::template dot<4>(sb, *u, x), D::template dot<5>(sb, *u, x)), a3 = _mm256_add_epi32(D::template dot<6>(sb, *u, x), D::template dot<7>(sb, *u, x));
                accf = _mm256_fmadd_ps(_mm256_broadcast_ss(&u->scf), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3))), accf);
                if constexpr (iq1) accf = _mm256_sub_ps(accf, _mm256_zextps128_ps256(_mm_load_ss(&u->b)));
            }
            hf.end(i, accf, out);
        }
    }
}
template <class H>
bool rows_iq_sb(int code, const uint8_t* base, int nsb, int r0, int nrows, const Q8KBlk* qx, float* out, H hf) {  // false: code not handled
    switch (code) {
        case DC_IQ1_S: rows_iq_sb_avx2<DC_IQ1_S>(base, nsb, r0, nrows, qx, out, hf); return true;
        case DC_IQ1_M: rows_iq_sb_avx2<DC_IQ1_M>(base, nsb, r0, nrows, qx, out, hf); return true;
        case DC_IQ2_XXS: rows_iq_sb_avx2<DC_IQ2_XXS>(base, nsb, r0, nrows, qx, out, hf); return true;
        case DC_IQ2_XS: rows_iq_sb_avx2<DC_IQ2_XS>(base, nsb, r0, nrows, qx, out, hf); return true;
        case DC_IQ2_S: rows_iq_sb_avx2<DC_IQ2_S>(base, nsb, r0, nrows, qx, out, hf); return true;
        case DC_IQ3_XXS: rows_iq_sb_avx2<DC_IQ3_XXS>(base, nsb, r0, nrows, qx, out, hf); return true;
        default: return false;
    }
}
#undef NCX_SB_INL
