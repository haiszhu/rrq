/* Order 8 in plain C, FP64: interpolation of a patch to its rules, and routing of the targets. orders/vr8.f90 describes
 * the arguments. Vectors hold two doubles. */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef double pair __attribute__((vector_size(16)));
typedef int64_t mask __attribute__((vector_size(16)));
typedef int32_t four __attribute__((vector_size(16)));
#define INLINE static inline __attribute__((always_inline))
#define LANE(b, i) __builtin_shufflevector((b), (b), (i), (i))

INLINE pair both(double a) { return (pair){a, a}; }
INLINE pair load(const double *x) { pair v; memcpy(&v, x, sizeof v); return v; }
INLINE void store(double *x, pair v) { memcpy(x, &v, sizeof v); }
INLINE pair root(pair a)
{
#ifdef __aarch64__
    pair r;
    __asm__("fsqrt %0.2d, %1.2d" : "=w"(r) : "w"(a));
    return r;
#else
    return (pair){sqrt(a[0]), sqrt(a[1])};
#endif
}

/* ---- Interpolation, unless the platform has its own. ---- */

#ifndef PG8_INTERPOLATE
enum { VR = 36, VR_EVEN = 20, VR_ODD = 16 };

/* R rows of a matrix p(ldp,n) times the F vectors of pairs f(F,n). */
INLINE void product(int F, int R, int n, const double *p, int ldp, const pair *f, pair *out)
{
    pair s[20];
#pragma GCC unroll 20
    for (int h = 0; h < R*F; ++h) s[h] = both(0);
    for (int j = 0; j < n; ++j, f += F, p += ldp) {
#pragma GCC unroll 2
        for (int b = 0; b < R/4; ++b) {
            const pair q0 = load(p + 4*b), q1 = load(p + 4*b + 2);
            pair *t = s + 4*F*b;
#pragma GCC unroll 5
            for (int c = 0; c < F; ++c) {
                t[c] += LANE(q0, 0)*f[c];
                t[F + c] += LANE(q0, 1)*f[c];
                t[2*F + c] += LANE(q1, 0)*f[c];
                t[3*F + c] += LANE(q1, 1)*f[c];
            }
        }
    }
#pragma GCC unroll 20
    for (int h = 0; h < R*F; ++h) out[h] = s[h];
}

/* F pairs of fields, R rows of the rule at a time. */
INLINE void interpolate(int F, int R, int nrho, const int32_t *vr_a, const int32_t *vr_b, int neven, int nodd, const double *even,
                        const double *odd, int ldp, const double *src, const double *x0, double *sx, double *rho, double *snx)
{
    pair sums[VR_EVEN*5], diffs[VR_ODD*5];
    for (int j = 0; j < VR_EVEN; ++j) {
        const double *a = src + 2*F*(vr_a[j] - 1), *b = src + 2*F*(vr_b[j] - 1);
        for (int f = 0; f < F; ++f) {
            sums[F*j + f] = j < VR_ODD ? load(a + 2*f) + load(b + 2*f) : load(a + 2*f);
            if (j < VR_ODD) diffs[F*j + f] = load(a + 2*f) - load(b + 2*f);
        }
    }
    const pair xy = load(x0);
    for (int i = 0; i < neven; i += R) {
        pair e[20], o[20];
        product(F, R, VR_EVEN, even + i, ldp, sums, e);
        if (i < nodd) product(F, R, VR_ODD, odd + i, ldp, diffs, o);
        else for (int h = 0; h < R*F; ++h) o[h] = both(0);
        for (int side = 0; side < 2; ++side)
            for (int q = 0; q < R && i + q < (side ? nodd : neven); ++q) {
                const int k = side*neven + i + q;
                pair g[5];
#pragma GCC unroll 5
                for (int f = 0; f < F; ++f) g[f] = side ? e[F*q + f] - o[F*q + f] : e[F*q + f] + o[F*q + f];
                const double *v = (const double *)g;
                store(sx + 3*k, g[0] + xy);
                sx[3*k + 2] = v[2] + x0[2];
#pragma GCC unroll 3
                for (int c = 0; c < nrho; ++c) rho[nrho*k + c] = v[3 + c];
#pragma GCC unroll 3
                for (int c = 0; snx && c < 3; ++c) snx[3*k + c] = v[3 + nrho + c];
            }
    }
}

/* Fields of the 36 nodes at a rule of neven+nodd nodes: src(nf,36) has the
 * positions less x0, nrho components of a density and, unless snx is null, a
 * normal, and a last zero if their number is odd. The reflection (u,v) -> (v,u)
 * pairs both node sets: p_even(ldp,20) and p_odd(ldp,16) act on the sums and
 * differences of the nodes vr_a and vr_b. ldp is a multiple of eight, with rows
 * repeated in p_even and zero in p_odd past their ends. It returns 1 for more
 * than three components. The result sx(3,.),
 * rho(nrho,.) and snx(3,.) has the first nodes of the neven pairs, then the
 * second ones of the nodd. */
int pg8_interpolate_r64(int64_t nf, int64_t nrho, const int32_t *vr_a, const int32_t *vr_b, int64_t neven, int64_t nodd,
                        const double *p_even, const double *p_odd, int64_t ldp, const double *src, const double *x0,
                        double *sx, double *rho, double *snx)
{
#define FIELDS(NRHO, F, R, SNX) interpolate(F, R, NRHO, vr_a, vr_b, (int)neven, (int)nodd, p_even, p_odd, (int)ldp, src, x0, sx, rho, SNX)
    if (nf == 4) { if (nrho) FIELDS(1, 2, 8, 0); else FIELDS(0, 2, 8, 0); }
    else if (nf == 6) { if (nrho == 0) FIELDS(0, 3, 4, snx); else if (nrho == 2) FIELDS(2, 3, 4, 0); else FIELDS(3, 3, 4, 0); }
    else if (nf == 8) { if (nrho == 1) FIELDS(1, 4, 4, snx); else FIELDS(2, 4, 4, snx); }
    else if (nf == 10 && nrho == 3) FIELDS(3, 5, 4, snx);
    else return 1;
#undef FIELDS
    return 0;
}
#endif

/* ---- Routing. ---- */

/* The groups of the targets, unless the platform has its own loop. Here orders/vr8_autogen.f90 does it, the generated code. */
#ifndef PG8_CLASSIFY
int pg8_classify_r64(void)
{
    return 1;
}
#endif

/* Class of each target from the sums of its distances to the ends of an edge
 * by the chord, the least over the three edges: 1 at least cut[0], 2 at least
 * cut[1] and 3 (near) below. A target over the
 * triangle sees all of a rule's nodes at its height and takes the cuts
 * over[0:1], none below those of cut. Self targets, with a nonzero group on
 * entry, are class 4. inward(3,3) points into the triangle: its product with t
 * less the vertex is the barycentric coordinate of the opposite one. counts(4)
 * are the class sizes.
 * With surf, a target beside the triangle takes the cuts surf[0:1] if it is
 * on the surface, continued quadratically from the patch, see
 * pg_surface_bend_r64. There the height over the vertex plane is the sum of the
 * products of two barycentric coordinates times bend[3:5], and bend[6]
 * (ratio-1)^2 is the tolerance: a target may be as close as (ratio-1)/2 chords.
 * bend[0:2] is the plane's unit normal.
 * Eight targets go together. Their ratios are compared by the upper halves of
 * the numbers, which moves a cut by at most one part in a million. */
INLINE four upper(pair a, pair b) { return __builtin_shufflevector((four)a, (four)b, 1, 3, 5, 7); }
INLINE four upper_both(double a) { return upper(both(a), both(a)); }
INLINE void route(int beside, int64_t m, const double *tx, const double *vertex, const double *inward,
                     const double *cut, const double *over, const double *surf, const double *bend,
                     int32_t *group, int64_t *counts)
{
    enum { T = 4, CUTS = 2 };       /* pairs of targets that go together, limits of the classes */
    double chord[3];
    four cuts[3][CUTS], below[CUTS] = {{0}}, own = {0};
    for (int e = 0; e < 3; ++e) {
        double l2 = 0;
        for (int c = 0; c < 3; ++c) {
            const double d = vertex[3*((e + 1)%3) + c] - vertex[3*e + c];
            l2 += d*d;
        }
        chord[e] = 1/sqrt(l2);
    }
    for (int q = 0; q < CUTS; ++q) {
        cuts[0][q] = upper_both(cut[q]);
        cuts[1][q] = upper_both(over[q] > cut[q] ? over[q] : cut[q]);
        if (beside) cuts[2][q] = upper_both(surf[q]);
    }
#define EACH _Pragma("GCC unroll 4") for (int w = 0; w < T; ++w)
    for (int64_t i = 0; i < m; i += 2*T) {
        const int n = m - i < 2*T ? (int)(m - i) : 2*T;
        const double *ti = tx + 3*i;
        const int32_t *si = group + i;
        double rest[6*T];
        int32_t mine[2*T];
        if (n < 2*T) {
            for (int j = 0; j < 2*T; ++j) {
                memcpy(rest + 3*j, ti + 3*(j < n ? j : n - 1), 3*sizeof(double));
                mine[j] = j < n ? si[j] : 0;
            }
            ti = rest; si = mine;
        }
        pair t[3][T], r[3][T], l[3][T], ratio[T], height[T];
        mask in[T];
        EACH {
            const pair a = load(ti + 6*w), b = load(ti + 6*w + 2), c = load(ti + 6*w + 4);
            t[0][w] = __builtin_shufflevector(a, b, 0, 3);
            t[1][w] = __builtin_shufflevector(a, c, 1, 2);
            t[2][w] = __builtin_shufflevector(b, c, 0, 3);
        }
#pragma GCC unroll 3
        for (int e = 0; e < 3; ++e) {
            const double *v = vertex + 3*e, *u = inward + 3*e;
            EACH {
                const pair a = t[0][w] - v[0], b = t[1][w] - v[1], c = t[2][w] - v[2];
                r[e][w] = root(a*a + b*b + c*c);
                l[e][w] = e < 2 ? a*u[0] + b*u[1] + c*u[2] : 1 - l[0][w] - l[1][w];
                const mask within = ~(mask)(l[e][w] < 0);
                in[w] = e ? in[w] & within : within;
                if (beside && !e) height[w] = a*bend[0] + b*bend[1] + c*bend[2];
            }
        }
        EACH ratio[w] = (r[0][w] + r[1][w])*chord[0];
#pragma GCC unroll 2
        for (int e = 1; e < 3; ++e) EACH {
            const pair a = (r[e][w] + r[(e + 1)%3][w])*chord[e];
            const mask less = a < ratio[w];
            ratio[w] = (pair)(((mask)a & less) | ((mask)ratio[w] & ~less));
        }
        const mask any = (in[0] | in[1]) | (in[2] | in[3]);
        const int inside = (any[0] | any[1]) != 0;
        four x[2], k[2], is[2], in4[2], on4[2];
        for (int h = 0; h < 2; ++h) {
            memcpy(is + h, si + 4*h, sizeof *is);
            is[h] = is[h] != 0;
            x[h] = upper(ratio[2*h], ratio[2*h + 1]) & ~is[h];
            k[h] = 1 - is[h];
            own -= is[h];
            in4[h] = upper((pair)in[2*h], (pair)in[2*h + 1]);
        }
        if (n < 2*T) for (int j = n; j < 2*T; ++j) x[j/4][j%4] = INT32_MAX;
        if (beside) {
            mask on[T];
            EACH {
                const pair h = height[w] - bend[3]*(l[1][w]*l[2][w]) - bend[4]*(l[2][w]*l[0][w]) - bend[5]*(l[0][w]*l[1][w]);
                const pair most = bend[6]*((ratio[w] - 1)*(ratio[w] - 1));
                on[w] = (h <= most) & (-h <= most);
            }
            for (int h = 0; h < 2; ++h) on4[h] = upper((pair)on[2*h], (pair)on[2*h + 1]);
        }
#pragma GCC unroll 2
        for (int q = 0; q < CUTS; ++q)
#pragma GCC unroll 2
            for (int h = 0; h < 2; ++h) {
                four c = cuts[0][q];
                if (beside) c = (cuts[2][q] & on4[h]) | (c & ~on4[h]);
                if (inside) c = (cuts[1][q] & in4[h]) | (c & ~in4[h]);
                const four less = x[h] < c;
                k[h] -= less;
                below[q] -= less;
            }
        memcpy(group + i, k, n*sizeof *group);
    }
#undef EACH
    int64_t more = m;
    for (int q = 0; q < CUTS; ++q) {
        const int64_t n = below[q][0] + below[q][1] + below[q][2] + below[q][3];
        counts[q] = more - n;
        more = n;
    }
    counts[CUTS + 1] = own[0] + own[1] + own[2] + own[3];
    counts[CUTS] = more - counts[CUTS + 1];
}

void pg8_route_r64(int64_t m, const double *tx, const double *vertex, const double *cut, const double *over,
                   const double *surf, const double *bend, int32_t *group, int64_t *counts)
{
    double u[3], v[3], axis[3], inward[9];
#define CROSS(a, b, c) (c[0] = a[1]*b[2] - a[2]*b[1], c[1] = a[2]*b[0] - a[0]*b[2], c[2] = a[0]*b[1] - a[1]*b[0])
    for (int c = 0; c < 3; ++c) { u[c] = vertex[3 + c] - vertex[c]; v[c] = vertex[6 + c] - vertex[c]; }
    CROSS(u, v, axis);
    const double area2 = axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2];
    for (int e = 0; e < 3; ++e) {
        double *w = inward + 3*e;
        for (int c = 0; c < 3; ++c) u[c] = vertex[3*((e + 1)%3) + c] - vertex[3*e + c];
        CROSS(axis, u, w);
        for (int c = 0; c < 3; ++c) w[c] /= area2;
    }
#undef CROSS
    if (surf) route(1, m, tx, vertex, inward, cut, over, surf, bend, group, counts);
    else route(0, m, tx, vertex, inward, cut, over, 0, 0, group, counts);
}
