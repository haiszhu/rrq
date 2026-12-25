#include "laplace_backend.h"
#include "geometry.h"

#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

// The scalar backend remains the default while the full-sphere accuracy
// baseline is under investigation. Select AVX2 before starting the process.
int lp16_x86_avx2_enabled(void)
{
    const char *backend = getenv("LP16_LAPLACE_BACKEND");
    return backend && strcmp(backend, "avx2") == 0 &&
           __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

#pragma GCC push_options
#pragma GCC target("avx2")
static inline __m256d invalid_scale(__m256d value, double limit)
{
    __m256d a = _mm256_andnot_pd(_mm256_set1_pd(-0.0), value);
    __m256d small = _mm256_cmp_pd(a, _mm256_set1_pd(0x1p-100), _CMP_LT_OQ);
    __m256d nonzero = _mm256_cmp_pd(a, _mm256_setzero_pd(), _CMP_NEQ_OQ);
    __m256d large = _mm256_cmp_pd(a, _mm256_set1_pd(limit), _CMP_NLE_UQ);
    return _mm256_or_pd(large, _mm256_and_pd(small, nonzero));
}

static int coordinates_in_range(const double *coordinates, size_t n)
{
    size_t j = 0;
    for (; j+4 <= 3*n; j += 4)
        if (_mm256_movemask_pd(invalid_scale(_mm256_loadu_pd(coordinates+j), 0x1p80))) return 0;
    for (; j < 3*n; ++j) {
        double magnitude = fabs(coordinates[j]);
        if (!(magnitude <= 0x1p80) || (magnitude != 0 && magnitude < 0x1p-100)) return 0;
    }
    return 1;
}

// Ordinary-scale inputs can use binary64 throughout the vector path.
// Extended precision in the scalar backend handles extreme input ranges.
static int pack_weights(size_t n, const double *sw, const double *rho, double *q)
{
    size_t j = 0;
    for (; j+4 <= n; j += 4) {
        __m256d s = _mm256_loadu_pd(sw+j), r = _mm256_loadu_pd(rho+j);
        if (_mm256_movemask_pd(_mm256_or_pd(invalid_scale(s, 0x1p100), invalid_scale(r, 0x1p100)))) return 0;
        __m256d factor = _mm256_mul_pd(_mm256_set1_pd((double)lp16_inv_4pi), s);
        _mm256_storeu_pd(q+j, _mm256_mul_pd(factor, r));
    }
    for (; j < n; ++j) {
        double weight = fabs(sw[j]), density = fabs(rho[j]);
        if (!(weight <= 0x1p100 && density <= 0x1p100)) return 0;
        if ((weight != 0 && weight < 0x1p-100) || (density != 0 && density < 0x1p-100)) return 0;
        q[j] = (double)lp16_inv_4pi * sw[j] * rho[j];
    }
    return 1;
}

#pragma GCC pop_options

static int run_laplace(lp16_laplace_kernel *scalar, int gradient, int64_t m, const double *tx,
                       int64_t n, const double *sx, const double *sn, const double *sw,
                       const double *rho, double *single, double *double_layer)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;
    if (m < 4 || n < 16 || (!single && !double_layer) || !lp16_x86_avx2_enabled() ||
        !coordinates_in_range(tx, m) || !coordinates_in_range(sx, n) ||
        (double_layer && !coordinates_in_range(sn, n))) {
        return scalar(m, tx, n, sx, sn, sw, rho, single, double_layer);
    }

    size_t vector_targets = (size_t)m / 4 * 4;
    double *q = malloc((size_t)n * sizeof(*q));
    int completed = q && pack_weights(n, sw, rho, q) &&
        lp16_laplace_avx2(vector_targets, tx, n, sx, sn, q, single, double_layer, gradient);
    free(q);
    if (!completed) return scalar(m, tx, n, sx, sn, sw, rho, single, double_layer);

    size_t offset = vector_targets * (gradient ? 3 : 1);
    return scalar(m - (int64_t)vector_targets, tx + 3*vector_targets, n, sx, sn, sw, rho,
                  single ? single + offset : NULL, double_layer ? double_layer + offset : NULL);
}

int lp16_lap3d_backend_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                          const double *sn, const double *sw, const double *rho,
                          double *single, double *double_layer)
{
    return run_laplace(lp16_lap3d_scalar_r64, 0, m, tx, n, sx, sn, sw, rho, single, double_layer);
}

int lp16_lap3dn_backend_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                           const double *sn, const double *sw, const double *rho,
                           const double *sigma_x, double *single, double *double_layer)
{
    // A target-dependent density cannot be packed once for all AVX2 lanes.
    if (sigma_x && double_layer)
        return lp16_lap3dn_shifted_r64(m, tx, n, sx, sn, sw, rho, sigma_x, single, double_layer);
    return run_laplace(lp16_lap3dn_scalar_r64, 1, m, tx, n, sx, sn, sw, rho, single, double_layer);
}

int lp16_lap3ddlpnn_backend_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                               const double *sn, const double *sw, const double *sigma, double *hd)
{
    if (!lp16_x86_avx2_enabled()) return 1;
    lp16_lap3ddlpnn_avx2_r64(m, tx, n, sx, sn, sw, sigma, hd);
    return 0;
}
