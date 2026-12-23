#ifndef LP16_PORTABLE_GEOMETRY_H
#define LP16_PORTABLE_GEOMETRY_H

#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// Extended intermediates preserve range and reduce summation error in the
// scalar baseline. The C bindings still accept and return binary64 arrays.
typedef struct {
    long double direction[3];
    long double distance;
    long double inverse;
} lp16_displacement;

static inline lp16_displacement lp16_geometry(const double *target, const double *source)
{
    long double x = (long double)target[0] - source[0];
    long double y = (long double)target[1] - source[1];
    long double z = (long double)target[2] - source[2];
    long double distance = sqrtl(x*x + y*y + z*z);
    long double inverse = 1 / distance;
    return (lp16_displacement){{x*inverse, y*inverse, z*inverse}, distance, inverse};
}

static inline long double lp16_dot3(const long double *a, const double *b)
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static inline int lp16_valid_counts(int64_t targets, int64_t sources, size_t output_size)
{
    return targets >= 0 && sources >= 0 &&
           (uint64_t)targets <= SIZE_MAX / output_size &&
           (uint64_t)sources <= SIZE_MAX / (3 * sizeof(double));
}

static const long double lp16_inv_4pi = 0.079577471545947667884441881686257181L;

// Interleave FP64 sqrt/divide with independent FMA work. Only the estimate
// uses float. Keep the hardware path outside the normal range of the seed.
__attribute__((target("avx2,fma")))
static inline __m256d lp16_inverse_distance(__m256d rr, int refine)
{
    const __m256d one = _mm256_set1_pd(1.0);
    if (!refine || _mm256_movemask_pd(_mm256_or_pd(
            _mm256_cmp_pd(rr, _mm256_set1_pd(0x1p-120), _CMP_LT_OQ),
            _mm256_cmp_pd(rr, _mm256_set1_pd(0x1p126), _CMP_GT_OQ))))
        return one / _mm256_sqrt_pd(rr);

    __m256d inv = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(rr)));
    for (int k = 0; k < 3; ++k)
        inv *= _mm256_fnmadd_pd(0.5*rr, inv*inv, _mm256_set1_pd(1.5));
    return inv;
}

#endif
