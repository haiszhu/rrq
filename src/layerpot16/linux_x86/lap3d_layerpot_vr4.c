/* The Laplace direct sums of order 4 with AVX2, d = x - s and R = |d|. orders/vr4.f90 describes the arguments. One target
 * at a time takes four sources per vector: the 28, 66 or 105 sources of a level nearly fill the vectors. */
#include "direct_vr4.h"

/* What a source s = [s,|s|^2,-n/2,-s.n] or [s,|s|^2,q] adds at a target x: with x' = -2x, R^2 = |x|^2 + |s|^2 + x'.s and
 * n.d = -s.n - (n/2).x' take no differences. The rounding error of R^2 is relative to |x|^2, for targets that the levels
 * keep away from the sources. Four pairs per vector, of one target or of one source. */
typedef struct { __m256d x, y, z, square; } place;
INLINE __m256d square(const place *t, const __m256d *s) { return FMA(t->z, s[2], FMA(t->y, s[1], FMA(t->x, s[0], t->square + s[3]))); }
INLINE __m256d add(int dlp, const place *t, const __m256d *s, __m256d r2, __m256d y, __m256d sum)
{
    const __m256d y2 = y*y, h = _mm256_fnmadd_pd(r2, y2, ALL(1));
    if (dlp) return FMA((y*y2)*FMA(t->z, s[6], FMA(t->y, s[5], FMA(t->x, s[4], s[7]))), series3(h), sum);
    return FMA(y*s[4], series1(h), sum);
}

/* The potentials: V vectors of four targets take one source after the other. */
INLINE int by_targets(const int dlp, const int V, const int64_t *ids, int64_t left, const double *tx, const double *origin, int64_t n, const double *source, double *u)
{
    place t[2];
    __m256d sum[2] = {ALL(0), ALL(0)}, wrong = ALL(0), s[8];
#pragma GCC unroll 2
    for (int v = 0; v < V; v++) {
        const double *a[4];
#pragma GCC unroll 4
        for (int k = 0; k < LANES; k++) a[k] = tx + 3*(ids[4*v + k < left ? 4*v + k : left - 1] - 1);
        const __m256d x0 = _mm256_setr_pd(a[0][0], a[1][0], a[2][0], a[3][0]) - origin[0], x1 = _mm256_setr_pd(a[0][1], a[1][1], a[2][1], a[3][1]) - origin[1];
        const __m256d x2 = _mm256_setr_pd(a[0][2], a[1][2], a[2][2], a[3][2]) - origin[2], x = FMA(x0, x0, FMA(x1, x1, x2*x2));
        t[v] = (place){-2*x0, -2*x1, -2*x2, x};
        wrong = _mm256_or_pd(wrong, _mm256_or_pd(_mm256_cmp_pd(x, ALL(1e-30), _CMP_NGT_UQ), _mm256_cmp_pd(x, ALL(1e36), _CMP_NLT_UQ)));
    }
    if (_mm256_movemask_pd(wrong)) return 1;
    /* in two passes, as the estimates and what follows take long to arrive */
    __m256d r2[n + 1][2];
    for (int64_t j = 0; j < n; j++) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) s[k] = ALL(source[8*j + k]);
#pragma GCC unroll 2
        for (int v = 0; v < V; v++) r2[j][v] = square(t + v, s);
    }
    for (int64_t j = 0; j < n; j++) {
        __m256d y[2];
#pragma GCC unroll 8
        for (int k = 4; k < (dlp ? 8 : 5); k++) s[k] = ALL(source[8*j + k]);
        estimates(r2[j][0], r2[j][V - 1], y, y + 1);
#pragma GCC unroll 2
        for (int v = 0; v < V; v++) sum[v] = add(dlp, t + v, s, r2[j][v], y[v], sum[v]);
    }
    double *w = (double *)sum;
    for (int64_t k = 0; k < 4*V && k < left; k++) u[ids[k] - 1] = w[k];
    return 0;
}

/* The last one or two targets take four sources per vector. */
INLINE int by_sources(const int dlp, const int64_t *ids, int64_t left, const double *tx, const double *origin, int64_t n, const double *source, double *u)
{
    const int64_t vectors = (n + LANES - 1)/LANES;
    __m256d block[8*(vectors + 1)];
    for (int64_t b = 0; b < vectors; b++) {
        __m256d *s = block + 8*b;
        const double *a[4];
#pragma GCC unroll 4
        for (int k = 0; k < LANES; k++) a[k] = source + 8*(4*b + k < n ? 4*b + k : n - 1);
#pragma GCC unroll 4
        for (int k = 0; k < LANES; k++) { s[k] = _mm256_loadu_pd(a[k]); s[4 + k] = 4*b + k < n ? _mm256_loadu_pd(a[k] + 4) : ALL(0); }
        transpose(s, s + 1, s + 2, s + 3); transpose(s + 4, s + 5, s + 6, s + 7);
    }
    for (int64_t i = 0; i < left; i++) {
        const double *a = tx + 3*(ids[i] - 1), x = a[0] - origin[0], y = a[1] - origin[1], z = a[2] - origin[2], x2 = x*x + y*y + z*z;
        const place t = {ALL(-2*x), ALL(-2*y), ALL(-2*z), ALL(x2)};
        __m256d sum = ALL(0), e[2];
        if (!fits(x2)) return 1;
        for (int64_t b = 0; b < vectors; b += 2) {
            const __m256d *s = block + 8*b, r0 = square(&t, s), r1 = b + 1 < vectors ? square(&t, s + 8) : r0;
            estimates(r0, r1, e, e + 1);
            sum = add(dlp, &t, s, r0, e[0], sum);
            if (b + 1 < vectors) sum = add(dlp, &t, s + 8, r1, e[1], sum);
        }
        u[ids[i] - 1] = total(sum);
    }
    return 0;
}

INLINE int potential(const int dlp, int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                     const double *source, double *u)
{
    int wrong = 0;
    for (int64_t i = 0; i < m && !wrong;) {
        const int64_t left = m - i, V = left > 6 ? 2 : left > 2 ? 1 : 0;
        wrong = V == 2 ? by_targets(dlp, 2, ids + i, left, tx, origin, n, source, u) : V ? by_targets(dlp, 1, ids + i, left, tx, origin, n, source, u)
                       : by_sources(dlp, ids + i, left, tx, origin, n, source, u);
        i += V ? 4*V : left;
    }
    return wrong;
}

/* n.d/R^3, with n = -2 dipole(5:7) */
int lp4_lap3ddlp_direct(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                        const double *dipole, double *ud) { return potential(1, m, ids, tx, origin, n, dipole, ud); }
/* q/R */
int lp4_lap3dslp_direct(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                        const double *monopole, double *us) { return potential(0, m, ids, tx, origin, n, monopole, us); }

/* K outputs: 3 for the gradients, 6 for the Hessian of the DLP. v is the charge of the SLPn or the normal of the DLPs. */
enum { SLPN, DLPN, DLPNN };
INLINE int derivative(int kind, int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                      const double *sx, const double *v, double *out)
{
    const int K = kind == DLPNN ? 6 : 3, V = kind == SLPN ? 1 : 3;
    const int64_t blocks = n > 0 ? (n + LANES - 1)/LANES : 0;
    __m256d position[3*blocks + 1], value[V*blocks + 1], square[blocks + 1], y[2];
    if (n > 0) by_vectors(3, 3, n, sx, position), by_vectors(V, 0, n, v, value);
    for (int64_t i = 0; i < m; i++) {
        const double *t = tx + 3*(ids[i] - 1), x[3] = {t[0] - origin[0], t[1] - origin[1], t[2] - origin[2]};
        const __m256d X = ALL(x[0]), Y = ALL(x[1]), Z = ALL(x[2]);
        __m256d u[6] = {ALL(0), ALL(0), ALL(0), ALL(0), ALL(0), ALL(0)};
        if (!fits(x[0]*x[0] + x[1]*x[1] + x[2]*x[2])) return 1;
        squares(x, blocks, position, square);
        for (int64_t b = 0; b < blocks; b++) {
            const __m256d *s = position + 3*b, *nw = value + V*b, dx = X - s[0], dy = Y - s[1], dz = Z - s[2];
            if (!(b & 1)) estimates(square[b], square[b + 1], y, y + 1);
            const __m256d r1 = y[b & 1], y2 = r1*r1, h = _mm256_fnmadd_pd(square[b], y2, ALL(1));
            if (kind == SLPN) {
                /* -q d/R^3 */
                const __m256d w = ((r1*y2)*nw[0])*series3(h);
                u[0] = _mm256_fnmadd_pd(w, dx, u[0]);
                u[1] = _mm256_fnmadd_pd(w, dy, u[1]);
                u[2] = _mm256_fnmadd_pd(w, dz, u[2]);
                continue;
            }
            const __m256d dot = FMA(dz, nw[2], FMA(dy, nw[1], dx*nw[0])), i1 = r1*series1(h), i2 = i1*i1, i3 = i1*i2;
            if (kind == DLPN) {
                /* (n - 3 (n.d) d/R^2)/R^3 */
                const __m256d e = ALL(3)*(dot*i2);
                u[0] = FMA(i3, _mm256_fnmadd_pd(e, dx, nw[0]), u[0]);
                u[1] = FMA(i3, _mm256_fnmadd_pd(e, dy, nw[1]), u[1]);
                u[2] = FMA(i3, _mm256_fnmadd_pd(e, dz, nw[2]), u[2]);
                continue;
            }
            /* 3 (5 (n.d) d d/R^2 - n d - d n - (n.d) I)/R^5 of trace zero: with a = n - (5/2)(n.d) d/R^2 and D = d/R^5,
             * -3 (a D + D a + (n.d)/R^5 I). u[5] sums (n.d)/R^5, as zz follows from the trace. */
            const __m256d i5 = i3*i2, e = ALL(2.5)*(dot*i2), Dx = i5*dx, Dy = i5*dy, Dz = i5*dz;
            const __m256d ax = _mm256_fnmadd_pd(e, dx, nw[0]), ay = _mm256_fnmadd_pd(e, dy, nw[1]), az = _mm256_fnmadd_pd(e, dz, nw[2]);
            u[0] = FMA(ax, Dx, u[0]);
            u[1] = FMA(ay, Dx, FMA(ax, Dy, u[1]));
            u[2] = FMA(az, Dx, FMA(ax, Dz, u[2]));
            u[3] = FMA(ay, Dy, u[3]);
            u[4] = FMA(az, Dy, FMA(ay, Dz, u[4]));
            u[5] = FMA(i5, dot, u[5]);
        }
        double *a = out + K*(ids[i] - 1);
        for (int k = 0; k < K; k++) a[k] = total(u[k]);
        if (kind == DLPNN) {
            const double d = a[5];
            a[0] = -3*(2*a[0] + d);
            a[3] = -3*(2*a[3] + d);
            a[5] = -(a[0] + a[3]);
            a[1] *= -3;
            a[2] *= -3;
            a[4] *= -3;
        }
    }
    return 0;
}

/* The gradients gs(3,:) and gd(3,:), and the Hessian hd(6,:) in the order xx, xy, xz, yy, yz, zz */
int lp4_lap3dslpn_direct(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                         const double *sx, const double *q, double *gs) { return derivative(SLPN, m, ids, tx, origin, n, sx, q, gs); }
int lp4_lap3ddlpn_direct(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                         const double *sx, const double *sn, double *gd) { return derivative(DLPN, m, ids, tx, origin, n, sx, sn, gd); }
int lp4_lap3ddlpnn_direct(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                          const double *sx, const double *sn, double *hd) { return derivative(DLPNN, m, ids, tx, origin, n, sx, sn, hd); }
