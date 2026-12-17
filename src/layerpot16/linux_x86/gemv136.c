#include "laplace_backend.h"
#include "compensated_sum.h"
#include <stdlib.h>

/* Keep a short panel of columns active at once. In particular the 6235-row
 * rule otherwise needs 136 independent load streams. Carry both parts of
 * every Kahan sum across panels, in the original order of the columns. */
__attribute__((target("avx2")))
void lp16_interpolate136_avx2(size_t n, const double *p, const double *sigma, double *rho)
{
    enum { rows = 384, columns = 16, lanes = 4 };
    double correction[rows];
    for (size_t first = 0; first < n; first += rows) {
        size_t end = n - first < rows ? n : first + rows;
        for (size_t start = 0; start < 136; start += columns) {
            size_t stop = start + columns < 136 ? start + columns : 136;
            size_t i = first;
            for (; end - i >= 4*lanes; i += 4*lanes) {
                compensated_sum acc[lanes] = {0};
                if (start) {
                    for (int j = 0; j < lanes; ++j) {
                        acc[j].sum = _mm256_loadu_pd(rho + i + 4*j);
                        acc[j].correction = _mm256_loadu_pd(correction + (i-first) + 4*j);
                    }
                }
                for (size_t k = start; k < stop; ++k) {
                    const double *col = p + k*n + i;
                    __m256d density = _mm256_broadcast_sd(sigma + k);
                    for (int j = 0; j < lanes; ++j)
                        compensated_add(acc+j, _mm256_mul_pd(_mm256_loadu_pd(col + 4*j), density));
                }
                for (int j = 0; j < lanes; ++j) {
                    _mm256_storeu_pd(rho + i + 4*j, acc[j].sum);
                    if (stop < 136) _mm256_storeu_pd(correction + (i-first) + 4*j, acc[j].correction);
                }
            }
            for (; i < end; i += 4) {
                __m256i mask = _mm256_setr_epi64x(-1, -(i+1 < end), -(i+2 < end), -(i+3 < end));
                compensated_sum acc = {0};
                if (start) {
                    acc.sum = _mm256_maskload_pd(rho + i, mask);
                    acc.correction = _mm256_maskload_pd(correction + (i-first), mask);
                }
                for (size_t k = start; k < stop; ++k) {
                    __m256d values = _mm256_maskload_pd(p + k*n + i, mask);
                    compensated_add(&acc, _mm256_mul_pd(values, _mm256_broadcast_sd(sigma+k)));
                }
                _mm256_maskstore_pd(rho + i, mask, acc.sum);
                if (stop < 136) _mm256_maskstore_pd(correction + (i-first), mask, acc.correction);
            }
        }
    }
}

/* Keep the SME availability ABI for shared callers and validation utilities. */
int lp16_gemv136_sme_available(void)
{
    return 0;
}

void lp16_gemv136_sme(size_t n, const double *matrix, const double *density, double *output)
{
    (void)n;
    (void)matrix;
    (void)density;
    (void)output;
    abort();
}
