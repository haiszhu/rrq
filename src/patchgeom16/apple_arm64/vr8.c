/* Order 8 on Apple ARM64. orders/vr8.f90 describes the arguments. The interpolation and the groups of the targets are here. The routing
 * for rrq8_mod is the generic version for now, to be optimized. */
#define PG8_INTERPOLATE
#define PG8_CLASSIFY
#include "../portable/vr8.c"
#include "../orders/vr8_autogen.h"
#include "classify.h"

int pg8_classify_r64(const double *uv, int ikernel, int m, const double *edge_mid, const double *sx, const double *tx, const double *v,
                     int32_t *group)
{
    return classify(8, LIMIT[ikernel - 1], 0, ON_SURFACE, UNEVEN, uv, m, edge_mid, sx, tx, v, group);
}

#define ALL(k, n) _Pragma("clang loop unroll(full)") for (int k = 0; k < (n); ++k)

/* The reflection (u,v) -> (v,u) pairs the 36 nodes and those of the rule. p_even acts on the sums of the pairs and p_odd on their
 * differences. e + o is the field at the first node of a pair of the rule, e - o at the second. */
int pg8_interpolate_r64(int64_t nf, int64_t nrho, const int32_t *vr_a, const int32_t *vr_b, int64_t neven, int64_t nodd,
                        const double *p_even, const double *p_odd, int64_t ldp, const double *src, const double *x0,
                        double *sx, double *rho, double *snx)
{
    enum { EVEN = 20, ODD = 16 };
    const int fields = 3 + (int)nrho + (snx ? 3 : 0);
    double sums[EVEN*nf], diffs[ODD*nf], e[ldp*fields], o[ldp*fields];
    if (nrho > 3) return 1;
    for (int j = 0; j < EVEN; ++j) {
        const double *a = src + nf*(vr_a[j] - 1), *b = src + nf*(vr_b[j] - 1);
        for (int k = 0; k < nf; ++k) sums[nf*j + k] = j < ODD ? a[k] + b[k] : a[k];
        if (j < ODD) for (int k = 0; k < nf; ++k) diffs[nf*j + k] = a[k] - b[k];
    }
    /* e = p_even sums^T, then o = p_odd diffs^T, K fields at 2V nodes at a time. The compiler makes a loop for every K, and one of them
     * runs. The last nodes go past neven, up to a multiple of 2V that ldp must hold: 96 here. dgemm is twice as slow at this size. */
    ALL(K, 10) if (K == fields) for (int odd = 0; odd < 2; ++odd) {
        const int V = K < 5 ? 6 : 3, n = odd ? ODD : EVEN;
        const double *p = odd ? p_odd : p_even, *f = odd ? diffs : sums;
        for (int i = 0; i < (odd ? nodd : neven); i += 2*V) {
            float64x2_t s[27];
            ALL(h, K*V) s[h] = vdupq_n_f64(0);
            for (int j = 0; j < n; ++j) {
                float64x2_t q[6];
                ALL(v, V) q[v] = vld1q_f64(p + i + 2*v + ldp*j);
                ALL(k, K) {
                    const float64x2_t b = vld1q_f64(f + nf*j + k/2*2);
                    ALL(v, V) s[V*k + v] = k & 1 ? vfmaq_laneq_f64(s[V*k + v], q[v], b, 1) : vfmaq_laneq_f64(s[V*k + v], q[v], b, 0);
                }
            }
            ALL(k, K) ALL(v, V) vst1q_f64((odd ? o : e) + i + 2*v + ldp*k, s[V*k + v]);
        }
    }
    for (int k = 0; k < fields; ++k) for (int64_t i = nodd; i < neven; ++i) o[i + ldp*k] = 0;
    /* The positions, the density and the normals, e + o and then e - o. */
    for (int side = 0; side < 2; ++side) for (int part = 0; part < (snx ? 3 : 2); ++part) {
        const int64_t n = side ? nodd : neven, l = ldp, nc = part == 1 ? nrho : 3, first = part == 0 ? 0 : part == 1 ? 3 : 3 + nrho;
        const double s = side ? -1 : 1, *a = e + l*first, *b = o + l*first;
        const double c[3] = {part ? 0 : x0[0], part ? 0 : x0[1], part ? 0 : x0[2]};
        double *restrict y = (part == 0 ? sx : part == 1 ? rho : snx) + nc*neven*side;
        if (nc == 1) for (int64_t i = 0; i < n; ++i) y[i] = a[i] + s*b[i];
        if (nc == 2) for (int64_t i = 0; i < n; ++i) {
            y[2*i] = a[i] + s*b[i];
            y[2*i + 1] = a[i + l] + s*b[i + l];
        }
        if (nc == 3) for (int64_t i = 0; i < n; ++i) {
            y[3*i] = a[i] + s*b[i] + c[0];
            y[3*i + 1] = a[i + l] + s*b[i + l] + c[1];
            y[3*i + 2] = a[i + 2*l] + s*b[i + 2*l] + c[2];
        }
    }
    return 0;
}
