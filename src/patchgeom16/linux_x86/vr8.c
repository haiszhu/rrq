/* Order 8 on x86-64 with AVX2 and FMA. orders/vr8.f90 describes the arguments. The groups of the targets are here. The other functions
 * are the vector C that serves every platform. */
#pragma GCC target("avx2,fma")
#define PG8_CLASSIFY
#include "../portable/vr8.c"
#include "../orders/vr8_autogen.h"
#include "classify.h"

int pg8_classify_r64(const double *uv, int ikernel, int m, const double *edge_mid, const double *sx, const double *tx, const double *v,
                     int32_t *group)
{
    return classify_levels(8, LIMIT[ikernel - 1], 0, ON_SURFACE, UNEVEN, uv, m, edge_mid, sx, tx, v, group);
}
