#ifndef LP16_COMPENSATED_SUM_H
#define LP16_COMPENSATED_SUM_H

#include <immintrin.h>

typedef struct {
    __m256d sum;
    __m256d correction;
} compensated_sum;

__attribute__((target("avx2")))
static inline void compensated_add(compensated_sum *acc, __m256d term)
{
    __m256d corrected = _mm256_sub_pd(term, acc->correction);
    __m256d next = _mm256_add_pd(acc->sum, corrected);
    acc->correction = _mm256_sub_pd(_mm256_sub_pd(next, acc->sum), corrected);
    acc->sum = next;
}

#endif
