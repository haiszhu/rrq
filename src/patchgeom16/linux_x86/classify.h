/* Step 2 on x86-64 with AVX2 and FMA: the group of each target. It is ../apple_arm64/classify.h with vectors of four. The math is classify
 * in python/pg_operators.py, with all points taken from vertex 1. vr16.c, vr8.c and vr4.c call it with the numbers of their order, from
 * orders/vr16_autogen.h, vr8_autogen.h and vr4_autogen.h. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef __m256d vec;
#define INLINE static inline __attribute__((always_inline))
#define ALL(k, n) _Pragma("GCC unroll 8") for (int k = 0; k < (n); ++k)

INLINE vec all(double a) { return _mm256_set1_pd(a); }
INLINE vec mix(vec no, vec yes, vec mask) { return _mm256_blendv_pd(no, yes, mask); }
INLINE vec from(vec a, vec b) { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }
INLINE double dot(const double *a, const double *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
INLINE vec along(const vec *a, const double *b) { return _mm256_fmadd_pd(a[2], all(b[2]), _mm256_fmadd_pd(a[1], all(b[1]), a[0]*b[0])); }
INLINE vec square(vec a, vec b, vec c) { return _mm256_fmadd_pd(c, c, _mm256_fmadd_pd(b, b, a*a)); }
INLINE vec least(vec a, vec b, vec c) { return _mm256_min_pd(_mm256_min_pd(a, b), c); }
INLINE double larger(double a, double b) { return a > b ? a : b; }
INLINE void cross(const double *a, const double *b, double s, double *c)
{
    c[0] = s*(a[1]*b[2] - a[2]*b[1]); c[1] = s*(a[2]*b[0] - a[0]*b[2]); c[2] = s*(a[0]*b[1] - a[1]*b[0]);
}
INLINE void three(const double *x, vec *a)         /* four points, by coordinate */
{
    const vec p = _mm256_loadu_pd(x), q = _mm256_loadu_pd(x + 4), r = _mm256_loadu_pd(x + 8);
    const vec s = _mm256_permute2f128_pd(p, q, 0x30), t = _mm256_permute2f128_pd(p, r, 0x21), u = _mm256_permute2f128_pd(q, r, 0x30);
    a[0] = _mm256_shuffle_pd(s, t, 10); a[1] = _mm256_shuffle_pd(s, u, 5); a[2] = _mm256_shuffle_pd(t, u, 10);
}
INLINE void less(const double *x, const double *v, vec *a) { three(x, a); ALL(c, 3) a[c] -= v[c]; }

/* limits has the limits of one kernel by level and place, and balls those of L1 and L2-1 at order 16. Eight targets go together, in two w. */
INLINE int classify_levels(int order, const double (*limits)[3], const double *balls, double on_surface, double unevenness, const double *uv, int m,
                           const double *edge_mid, const double *sx, const double *tx, const double *v, int32_t *group)
{
    enum { T = 2 };
    const int nv = order*(order + 1)/2, nf = order == 16 ? 6 : 3, nl = order == 16 ? 1 : 2;     /* nodes, foci, limits of a kernel */
    double e2[3], e3[3], S[3], N[3], in2[3], in3[3], bend[3][3], rise[3], full[3][36] = {{0}};
    if (nv % 4) {                                   /* order 4: two more nodes, at vertex 1, that add nothing to the sums over j */
        memcpy(full[0], uv, 2*nv*sizeof *uv); memcpy(full[1], edge_mid, 3*nv*sizeof *uv); memcpy(full[2], sx, 3*nv*sizeof *uv);
        for (int j = nv; j < 12; ++j) memcpy(full[2] + 3*j, v, 3*sizeof *v);
        uv = full[0]; edge_mid = full[1]; sx = full[2];
    }
    ALL(c, 3) { e2[c] = v[3 + c] - v[c]; e3[c] = v[6 + c] - v[c]; }
    cross(e2, e3, 1, S);
    const double S2 = dot(S, S), size = sqrt(S2);
    ALL(c, 3) N[c] = S[c]/size;
    cross(e3, S, 1/S2, in2);                        /* the barycentric coordinates of vertices 2 and 3 along x */
    cross(S, e2, 1/S2, in3);

    vec mid[3][3] = {{{0}}}, off2 = {0};
    for (int j = 0; j < nv; j += 4) {
        vec x[3], p[3];
        three(edge_mid + 3*j, p);
        less(sx + 3*j, v, x);
        ALL(b, 3) ALL(c, 3) mid[b][c] = _mm256_fmadd_pd(p[b], x[c], mid[b][c]);
    }
    ALL(c, 3) {                                     /* edges 31, 12 and 23 */
        ALL(b, 3) bend[b][c] = mid[b][c][0] + mid[b][c][1] + mid[b][c][2] + mid[b][c][3];
        bend[0][c] -= e3[c]/2;
        bend[1][c] -= e2[c]/2;
        bend[2][c] -= (e2[c] + e3[c])/2;
    }
    ALL(b, 3) rise[b] = dot(N, bend[b]);
    for (int j = 0; j < nv; j += 4) {
        const vec p = _mm256_loadu_pd(uv + 2*j), q = _mm256_loadu_pd(uv + 2*j + 4);
        const vec s = _mm256_permute2f128_pd(p, q, 0x20), t = _mm256_permute2f128_pd(p, q, 0x31);
        const vec l2 = _mm256_unpacklo_pd(s, t), l3 = _mm256_unpackhi_pd(s, t), l1 = 1 - l2 - l3;
        const vec h = 4*(rise[0]*l1*l3 + rise[1]*l1*l2 + rise[2]*l2*l3);
        vec x[3];
        less(sx + 3*j, v, x);
        ALL(c, 3) { const vec d = x[c] - l2*e2[c] - l3*e3[c] - h*N[c]; off2 = _mm256_fmadd_pd(d, d, off2); }
    }
    const double uneven = unevenness*(off2[0] + off2[1] + off2[2] + off2[3])/(nv*size);

    /* The ends of the edges, or of their halves, once around the patch, and one over the distance to the next. */
    double focus[6][3], per[6];
    ALL(c, 3) {
        const double vertex[4] = {0, e2[c], e3[c], 0};
        ALL(k, 3) if (nf == 6) { focus[2*k][c] = vertex[k]; focus[2*k + 1][c] = (vertex[k] + vertex[k + 1])/2; } else focus[k][c] = vertex[k];
    }
    ALL(k, nf) {
        double d[3];
        ALL(c, 3) d[c] = focus[(k + 1)%nf][c] - focus[k][c];
        per[k] = 1/sqrt(dot(d, d));
    }
    const double most = on_surface*larger(larger(fabs(rise[0]), fabs(rise[1])), larger(fabs(rise[2]), 1e-9/per[0]));
    vec limit[2][3];
    ALL(q, nl) ALL(k, 3) limit[q][k] = all(limits[q][k] + uneven);

    double center[4][3], far2[4];                   /* order 16: the balls of the rectangles and of the patch, up to the limit of their level */
    if (order == 16) ALL(k, 4) {
        double x[4][3], r2 = k < 3 ? size/12 : size/2;
        ALL(c, 3) {
            const double u[3] = {0, e2[c], e3[c]}, a = u[k%3], b = u[(k + 1)%3], d = u[(k + 2)%3], g = (a + b + d)/3;
            x[0][c] = a; x[1][c] = k < 3 ? (a + b)/2 : b; x[2][c] = k < 3 ? g : d; x[3][c] = k < 3 ? (a + d)/2 : a;
            center[k][c] = k < 3 ? (2*x[0][c] + x[1][c] + 2*x[2][c] + x[3][c])/6 : g;
        }
        ALL(i, 4) {
            double d[3];
            ALL(c, 3) d[c] = x[i][c] - center[k][c];
            r2 = larger(r2, dot(d, d));
        }
        far2[k] = balls[k < 3]*balls[k < 3]*r2;
    }

    for (int i = 0; i < m; i += 4*T) {
        const int n = m - i < 4*T ? m - i : 4*T;
        const double *t = tx + 3*i;
        double rest[12*T];
        int32_t g[4*T];
        if (n < 4*T) {
            for (int j = 0; j < 4*T; ++j) memcpy(rest + 3*j, t + 3*(j < n ? j : 0), 3*sizeof *t);
            t = rest;
        }
        ALL(w, T) {
            vec a[3], y[3], d[6];
            less(t + 12*w, v, a);
            const vec l2 = along(a, in2), l3 = along(a, in3), l1 = 1 - l2 - l3, zero = {0};
            /* moved by the bend at the point of the triangle next to it */
            const vec i1 = _mm256_max_pd(l1, zero), i2 = _mm256_max_pd(l2, zero), i3 = _mm256_max_pd(l3, zero), s = i1 + i2 + i3;
            const vec scale = 4/(s*s), p0 = scale*i1*i3, p1 = scale*i1*i2, p2 = scale*i2*i3;
            ALL(c, 3) y[c] = _mm256_fnmadd_pd(p2, all(bend[2][c]), _mm256_fnmadd_pd(p1, all(bend[1][c]), _mm256_fnmadd_pd(p0, all(bend[0][c]), a[c])));
            ALL(k, nf) d[k] = _mm256_sqrt_pd(square(y[0] - focus[k][0], y[1] - focus[k][1], y[2] - focus[k][2]));
            vec ratio = least((d[0] + d[1])*per[0], (d[1] + d[2])*per[1], (d[2] + d[3%nf])*per[2]);
            if (nf == 6) ratio = _mm256_min_pd(ratio, least((d[3] + d[4])*per[3], (d[4] + d[5])*per[4], (d[5] + d[0])*per[5]));

            const vec b2 = along(y, in2), b3 = along(y, in3), r = ratio - 1;
            const vec h = along(a, N) - 4*(rise[0]*l1*l3 + rise[1]*l1*l2 + rise[2]*l2*l3);
            const vec over = from(least(b2, b3, 1 - b2 - b3), zero), on = from(most*r*r, _mm256_andnot_pd(all(-0.), h));
            vec past[2], z;
            ALL(q, nl) past[q] = from(ratio, mix(mix(limit[q][0], limit[q][2], on), limit[q][1], over));
            if (order != 16) z = 3 - _mm256_and_pd(past[0], all(1)) - _mm256_and_pd(past[1], all(1));
            else {                                  /* group16: from its last case to its first */
                vec out[4];
                ALL(k, 4) out[k] = from(square(a[0] - center[k][0], a[1] - center[k][1], a[2] - center[k][2]), all(far2[k]));
                const vec q12 = _mm256_and_pd(out[0], out[1]), q31 = _mm256_and_pd(out[2], out[0]), q23 = _mm256_and_pd(out[1], out[2]);
                z = mix(mix(mix(all(2), all(1), q12), zero, q31), all(-1), q23);
                z = mix(mix(all(3), z, past[0]), all(-2), _mm256_and_pd(q12, out[2]));
                z = mix(z, all(-3), out[3]);
            }
            _mm_storeu_si128((__m128i *)(g + 4*w), _mm256_cvtpd_epi32(z));
        }
        memcpy(group + i, g, n*sizeof *g);
    }
    return 0;
}
#undef ALL
