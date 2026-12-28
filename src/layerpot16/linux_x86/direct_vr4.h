/* What the direct sums of order 4 share: vectors of four sources, and powers of 1/R without a division or a square root,
 * which would take most of the time. They come from an estimate y of 1/R with 12 bits: with h = 1 - R^2 y^2,
 * R^(-p) = y^p (1-h)^(-p/2) and |h| < 2^-10, and a cubic in h reaches the last digits. */
#pragma GCC target("avx2,fma")
#include <immintrin.h>
#include <stdint.h>
#define INLINE static inline __attribute__((always_inline))
#define ALL(a) _mm256_set1_pd(a)
#define FMA _mm256_fmadd_pd
enum { LANES = 4 };

INLINE __m256d estimate(__m256d r2, __m256d *y2, __m256d *h)
{
    const __m256d y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(r2)));
    *y2 = y*y;
    *h = _mm256_fnmadd_pd(r2, *y2, ALL(1));
    return y;
}
/* The estimates y of 1/R for two vectors at once: the upper halves of R^2 become single precision by a shift and another
 * bias, and y goes back the same way. That spares the conversions, which would take a quarter of a sum's time. */
INLINE void estimates(__m256d a, __m256d b, __m256d *ya, __m256d *yb)
{
    const __m256i bias = _mm256_set1_epi32(896 << 20), zero = _mm256_setzero_si256();
    const __m256i high = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(a), _mm256_castpd_ps(b), 0xDD));
    const __m256 y = _mm256_rsqrt_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(high, bias), 3)));
    const __m256i back = _mm256_add_epi32(_mm256_srli_epi32(_mm256_castps_si256(y), 3), bias);
    *ya = _mm256_castsi256_pd(_mm256_unpacklo_epi32(zero, back));
    *yb = _mm256_castsi256_pd(_mm256_unpackhi_epi32(zero, back));
}
/* (1-h)^(-p/2) for p = 1, 3 and 5: the series to h^4 with h^4 replaced by H^2 h^2 - H^4/8, H = 7.4e-4 the bound of |h|, which
 * leaves 4e-13 at most. */
#define SERIES(p, h) ({ const double c4_ = p*(p + 2)*(p + 4)*(p + 6)/384., H2_ = 7.4e-4*7.4e-4; \
    FMA(FMA(FMA(ALL(p*(p + 2)*(p + 4)/48.), h, ALL(p*(p + 2)/8. + c4_*H2_)), h, ALL(p/2.)), h, ALL(1 - c4_*H2_*H2_/8)); })
INLINE __m256d series1(__m256d h) { return SERIES(1, h); }
INLINE __m256d series3(__m256d h) { return SERIES(3, h); }
INLINE __m256d series5(__m256d h) { return SERIES(5, h); }

INLINE double total(__m256d a)
{
    const __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1));
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

/* Whether the squares of distances about a target of |x|^2 = x2 fit in single precision, where the estimate is made. */
INLINE int fits(double x2) { return x2 > 1e-30 && x2 < 1e36; }

/* R^2 of a target at x and all sources, which a sum takes before the rest as the estimates take long to arrive. The last
 * one is there twice, for estimates() of an odd number. */
INLINE void squares(const double *x, int64_t blocks, const __m256d *position, __m256d *r2)
{
    const __m256d X = ALL(x[0]), Y = ALL(x[1]), Z = ALL(x[2]);
    for (int64_t b = 0; b < blocks; b++) {
        const __m256d dx = X - position[3*b], dy = Y - position[3*b + 1], dz = Z - position[3*b + 2];
        r2[b] = r2[b + 1] = FMA(dz, dz, FMA(dy, dy, dx*dx));
    }
}

/* Rows and columns exchanged. */
INLINE void transpose(__m256d *a, __m256d *b, __m256d *c, __m256d *d)
{
    const __m256d l0 = _mm256_unpacklo_pd(*a, *b), h0 = _mm256_unpackhi_pd(*a, *b), l1 = _mm256_unpacklo_pd(*c, *d), h1 = _mm256_unpackhi_pd(*c, *d);
    *a = _mm256_permute2f128_pd(l0, l1, 0x20); *b = _mm256_permute2f128_pd(h0, h1, 0x20);
    *c = _mm256_permute2f128_pd(l0, l1, 0x31); *d = _mm256_permute2f128_pd(h0, h1, 0x31);
}

/* v(K) of the sources by vectors, K = 1 or 3: block[K*b + k] = v(k) of sources 4b to 4b+3. A vector that is not full
 * repeats the last source, with zero for the entries from k = zero on. */
INLINE void by_vectors(int K, int zero, int64_t n, const double *v, __m256d *block)
{
    for (int64_t b = 0; b < n/LANES; b++, v += LANES*K, block += K) {
        block[0] = _mm256_loadu_pd(v);
        if (K == 1) continue;
        const __m256d p = block[0], q = _mm256_loadu_pd(v + 4), r = _mm256_loadu_pd(v + 8);
        const __m256d xy = _mm256_blend_pd(p, q, 12), zx = _mm256_permute2f128_pd(p, r, 0x21), yz = _mm256_blend_pd(q, r, 12);
        block[0] = _mm256_shuffle_pd(xy, zx, 10); block[1] = _mm256_shuffle_pd(xy, yz, 5); block[2] = _mm256_shuffle_pd(zx, yz, 10);
    }
    const int64_t left = n%LANES;
    for (int64_t j = 0; left && j < LANES; j++)
        for (int k = 0; k < K; k++) ((double *)block)[LANES*k + j] = j < left ? v[K*j + k] : k < zero ? v[K*(left - 1) + k] : 0;
}
