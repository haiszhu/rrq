
#include "laplace_backend.h"
#include "compensated_sum.h"

static void store_gradient(double *output, const compensated_sum *acc)
{
    double components[3][4];
    for (int a = 0; a < 3; ++a) _mm256_storeu_pd(components[a], acc[a].sum);
    for (int lane = 0; lane < 4; ++lane) {
        for (int a = 0; a < 3; ++a) output[3*lane+a] = components[a][lane];
    }
}

// One lane per target. Coordinates are loaded once for each target block.
// A failed range check lets the dispatcher recompute the call in the scalar backend.
static inline int evaluate(size_t m, const double *tx, size_t n, const double *sx, const double *sn,
                           const double *q, double *single, double *double_layer,
                           int gradient, int want_single, int want_double)
{
    const __m256d zero = _mm256_setzero_pd();
    const __m256d one = _mm256_set1_pd(1);
    const __m256d three = _mm256_set1_pd(3);
    const __m256d min_squared_dist = _mm256_set1_pd(0x1p-100);

    for (size_t t = 0; t < m; t += 4) {
        __m256d target[3];
        for (int a = 0; a < 3; ++a) {
            const double *x = tx + 3*t+a;
            target[a] = _mm256_setr_pd(x[0], x[3], x[6], x[9]);
        }
        compensated_sum s[3] = {{zero, zero}, {zero, zero}, {zero, zero}};
        compensated_sum d[3] = {{zero, zero}, {zero, zero}, {zero, zero}};

        for (size_t j = 0; j < n; ++j) {
            __m256d delta[3];
            for (int a = 0; a < 3; ++a) {
                delta[a] = _mm256_sub_pd(target[a], _mm256_broadcast_sd(sx + 3*j+a));
            }
            __m256d r2 = _mm256_fmadd_pd(delta[2], delta[2],
                              _mm256_fmadd_pd(delta[1], delta[1], _mm256_mul_pd(delta[0], delta[0])));
            if (_mm256_movemask_pd(_mm256_cmp_pd(r2, min_squared_dist, _CMP_LT_OQ))) return 0;

            __m256d inv = _mm256_div_pd(one, _mm256_sqrt_pd(r2));
            __m256d weight = _mm256_mul_pd(_mm256_broadcast_sd(q+j), inv);
            if (!gradient && want_single) compensated_add(&s[0], weight);
            if (!gradient && !want_double) continue;

            for (int a = 0; a < 3; ++a) delta[a] = _mm256_mul_pd(delta[a], inv);
            __m256d weight2 = _mm256_mul_pd(weight, inv);
            if (gradient && want_single) {
                for (int a = 0; a < 3; ++a) {
                    compensated_add(&s[a], _mm256_sub_pd(zero, _mm256_mul_pd(weight2, delta[a])));
                }
            }
            if (want_double) {
                __m256d normal[3];
                for (int a = 0; a < 3; ++a) normal[a] = _mm256_broadcast_sd(sn + 3*j+a);
                __m256d projection = _mm256_fmadd_pd(delta[2], normal[2],
                                         _mm256_fmadd_pd(delta[1], normal[1],
                                             _mm256_mul_pd(delta[0], normal[0])));
                if (gradient) {
                    __m256d weight3 = _mm256_mul_pd(weight2, inv);
                    __m256d radial = _mm256_mul_pd(three, projection);
                    for (int a = 0; a < 3; ++a) {
                        __m256d term = _mm256_fnmadd_pd(radial, delta[a], normal[a]);
                        compensated_add(&d[a], _mm256_mul_pd(weight3, term));
                    }
                } else {
                    compensated_add(&d[0], _mm256_mul_pd(weight2, projection));
                }
            }
        }

        if (gradient) {
            if (want_single) store_gradient(single + 3*t, s);
            if (want_double) store_gradient(double_layer + 3*t, d);
        } else {
            if (want_single) _mm256_storeu_pd(single + t, s[0].sum);
            if (want_double) _mm256_storeu_pd(double_layer + t, d[0].sum);
        }
    }
    return 1;
}

int lp16_laplace_avx2(size_t m, const double *tx, size_t n, const double *sx, const double *sn,
                     const double *q, double *single, double *double_layer, int gradient)
{
    if (gradient) {
        if (!single) return evaluate(m, tx, n, sx, sn, q, single, double_layer, 1, 0, 1);
        if (!double_layer) return evaluate(m, tx, n, sx, sn, q, single, double_layer, 1, 1, 0);
        return evaluate(m, tx, n, sx, sn, q, single, double_layer, 1, 1, 1);
    }
    if (!single) return evaluate(m, tx, n, sx, sn, q, single, double_layer, 0, 0, 1);
    if (!double_layer) return evaluate(m, tx, n, sx, sn, q, single, double_layer, 0, 1, 0);
    return evaluate(m, tx, n, sx, sn, q, single, double_layer, 0, 1, 1);
}
