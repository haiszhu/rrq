/* The vector C that serves every platform, with vectors of four doubles and fused multiply-adds. */
#pragma GCC target("avx2,fma")
#include <immintrin.h>
#include <stdint.h>
#define LANES 4

/* a^(-1/2) from an estimate y of 12 bits, y (1-h)^(-1/2) with h = 1 - a y^2 < 2^-10. The estimate is in single precision. */
static inline __attribute__((always_inline)) __m256d inverse_root(__m256d a)
{
    const __m256d y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(a))), h = 1 - (a*y)*y;
    return y + (y*h)*((0.5 + 0.375*h) + (h*h)*(0.3125 + 0.2734375*h));
}
/* Whether the squares of distances fit there: the largest coordinate is from 1e-15 to 1e18. */
static int in_range(int64_t m, const double *tx, int64_t n, const double *sx)
{
    const __m256d sign = _mm256_set1_pd(-0.0);
    __m256d most = _mm256_setzero_pd();
    double far = 0;
    int64_t i = 0;
    for (; i + 4 <= 3*m; i += 4) most = _mm256_max_pd(_mm256_andnot_pd(sign, _mm256_loadu_pd(tx + i)), most);
    for (; i < 3*m; ++i) far = far > __builtin_fabs(tx[i]) ? far : __builtin_fabs(tx[i]);
    for (i = 0; i < 3*n; ++i) far = far > __builtin_fabs(sx[i]) ? far : __builtin_fabs(sx[i]);
    for (i = 0; i < 4; ++i) far = far > most[i] ? far : most[i];
    return far > 1e-15 && far < 1e18;
}
#include "../portable/layerpot_vr8.h"
