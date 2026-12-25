/* FP64 order-8 Helmholtz layers near and on the patch, for e^(ikr)/(4 pi r)
 * and complex k: the order-8 counterpart of helm3d_close.f90, with its split.
 * With d = x-y, r = |d|, n the source normal and z = kr each kernel is a smooth
 * factor times its Laplace kernel plus a smooth remainder:
 *   S_k      = S cos z      + i sin(z)/(4 pi r)
 *   D_k      = D f          + i (d.n) q/(4 pi)
 *   grad S_k = grad S f     - i d q/(4 pi)
 *   grad D_k = grad D f     + d (D k^2 cos z + i (d.n) h/(4 pi)) + i n q/(4 pi),
 *   f = cos z + z sin z,  q = (sin z - z cos z)/r^3,  h = (k^2 sin(z)/r - 3q)/r^2.
 * The Laplace part takes the rows of the Laplace layer at the nodes and the
 * remainder the weights of the nodes. All factors are entire in r^2, so one
 * polynomial in r^2 per factor serves a patch, also at r = 0.
 *
 * Applied to a density sigma the Laplace part has the densities h = f(k|x-y|)
 * sigma(y) of y. On a patch of few waves these span few real functions for all
 * targets x, and the Laplace rows of these do for those of the 36 nodes. */
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef double v2 __attribute__((vector_size(16)));
typedef int64_t i2 __attribute__((vector_size(16)));
#define INLINE static inline __attribute__((always_inline))
#define ZIP(a, b, i) __builtin_shufflevector((a), (b), (i), (i) + 2)
enum { NV = 36, NP = NV/2, CHUNK = 64 };        /* nodes, in vectors of two */
enum { HELM_DLP = 6, HELM_SLP = 7, HELM_SLPN = 8, HELM_DLPN = 9 };

INLINE v2 both(double a) { return (v2){a, a}; }
INLINE v2 load(const double *p) { v2 v; memcpy(&v, p, sizeof v); return v; }
INLINE void store(double *p, v2 v) { memcpy(p, &v, sizeof v); }
INLINE double hsum(v2 v) { return v[0] + v[1]; }
INLINE v2 vmax(v2 a, v2 b) { const i2 m = a > b; return (v2)((m & (i2)a) | (~m & (i2)b)); }

#ifndef CMPLX
#define CMPLX(a, b) __builtin_complex((double)(a), (double)(b))
#endif

/* The longest distance times |k|. Beyond, an order-8 patch cannot resolve the
 * density times e^(ikr), and rrq8_mod.f90 gives info = -5. */
enum { NCHEB = 32, FACTORS = 4, TERMS = 40 };
#define WAVES 12.0
#define INV4PI 0.079577471545947667884

static double chebyshev_node(int j) { return cos(3.14159265358979323846*(j + 0.5)/NCHEB); }

/* Powers of t on [-1,1] for the values f at the nodes, to a relative tolerance:
 * c(2,stride,0:degree). Returns the degree. */
static int powers(const double _Complex *f, double tolerance, double *c, int stride)
{
    static _Thread_local double dct[NCHEB][NCHEB];
    double _Complex a[NCHEB];
    double most = 0, t[3][NCHEB + 1] = {{0}};
    int degree = 0;
    if (dct[0][0] == 0)
        for (int n = 0; n < NCHEB; ++n)
            for (int j = 0; j < NCHEB; ++j) dct[n][j] = cos(3.14159265358979323846*n*(j + 0.5)/NCHEB)*((n ? 2. : 1.)/NCHEB);
    for (int n = 0; n < NCHEB; ++n) {
        a[n] = 0;
        for (int j = 0; j < NCHEB; ++j) a[n] += f[j]*dct[n][j];
        most = fmax(most, cabs(a[n]));
        if (cabs(a[n]) > tolerance*most) degree = n;
    }
    for (int n = 0; n <= degree; ++n) {
        /* T_n = 2 t T_(n-1) - T_(n-2) */
        double *p = t[n%3], *p1 = t[(n + 2)%3], *p2 = t[(n + 1)%3];
        for (int i = 0; i <= n; ++i) {
            p[i] = n < 2 ? i == n : 2*(i ? p1[i - 1] : 0) - (i <= n - 2 ? p2[i] : 0);
            c[2*stride*i] += creal(a[n])*p[i];
            c[2*stride*i + 1] += cimag(a[n])*p[i];
        }
    }
    return degree;
}

/* The factors of a kernel for complex k and distances r up to longest: cos z or
 * f, sin(z)/r or q, then for the DLPn k^2 cos z and h, in powers of scale*r^2-1:
 * c(2,4,0:NCHEB-1), and their degrees. Returns -1 if |k| longest is above
 * WAVES. */
int lp8_helm3d_factors(int ikernel, const double *zk, double longest, int *degree, double *scale, double *c)
{
    const double _Complex k = CMPLX(zk[0], zk[1]);
    const int nf = ikernel == HELM_DLPN ? 4 : 2;
    double _Complex f[FACTORS][NCHEB];
    if (!(cabs(k)*longest <= WAVES)) return -1;
    for (int j = 0; j < NCHEB; ++j) {
        const double _Complex x = k*k*longest*longest*0.5*(1 + chebyshev_node(j));
        double _Complex s[FACTORS] = {0};
        for (int p = TERMS; p >= 0; --p) {
            /* the steps divide by (2p)! and (2p+1)! */
            const double even = p ? -1./((2.*p - 1)*(2.*p)) : 1, odd = p ? -1./((2.*p)*(2.*p + 1)) : 1;
            if (ikernel == HELM_SLP) {
                s[0] = (s[0]*x + 1)*even;
                s[1] = (s[1]*x + 1)*odd;
            } else {
                s[0] = (s[0]*x + (1 - 2.*p))*even;
                s[1] = (s[1]*x + 1/(2.*p + 3))*odd;
                s[2] = (s[2]*x + 1)*even;
                s[3] = (s[3]*x - 1/((2.*p + 3)*(2.*p + 5)))*odd;
            }
        }
        f[0][j] = s[0];
        f[1][j] = ikernel == HELM_SLP ? k*s[1] : k*k*k*s[1];
        f[2][j] = k*k*s[2];
        f[3][j] = k*k*k*k*k*s[3];
    }
    memset(c, 0, 2*FACTORS*NCHEB*sizeof(double));
    for (int h = 0; h < nf; ++h) degree[h] = powers(f[h], 1e-12, c + 2*h, FACTORS);
    *scale = 2/(longest*longest);
    return 0;
}

/* e^(ik s) in powers of s for |s| <= radius, c(2,0:NCHEB-1). Returns the degree. */
int lp8_helm3d_phase(const double *zk, double radius, double *c)
{
    double _Complex f[NCHEB];
    for (int j = 0; j < NCHEB; ++j) f[j] = cexp(I*CMPLX(zk[0], zk[1])*radius*chebyshev_node(j));
    memset(c, 0, 2*NCHEB*sizeof(double));
    const int degree = powers(f, 1e-12, c, 1);
    double scale = 1;
    for (int i = 0; i <= degree; ++i, scale /= radius) { c[2*i] *= scale; c[2*i + 1] *= scale; }
    return degree;
}

/* The factors for the near and self targets of a patch */
typedef struct {
    int ikernel, real, degree;
    double _Complex k;
    double longest, scale;
    double c[NCHEB][FACTORS][2];
} split_factors;

/* Those for distances up to longest, or null if they span too many waves. The
 * last few stay: the pieces of a patch and its neighbours have few lengths. */
static const split_factors *factors_setup(int ikernel, const double *k, double longest)
{
    enum { CACHE = 8 };
    static _Thread_local split_factors cache[CACHE];
    static _Thread_local int next;
    for (int i = 0; i < CACHE; ++i)
        if (cache[i].ikernel == ikernel && cache[i].k == CMPLX(k[0], k[1]) && cache[i].longest == longest) return cache + i;
    split_factors *q = cache + next;
    int degree[FACTORS] = {0};
    q->ikernel = 0;
    if (lp8_helm3d_factors(ikernel, k, longest, degree, &q->scale, q->c[0][0])) return 0;
    next = (next + 1)%CACHE;
    q->degree = 0;
    for (int h = 0; h < FACTORS; ++h) if (degree[h] > q->degree) q->degree = degree[h];
    q->ikernel = ikernel;
    q->real = k[1] == 0;
    q->k = CMPLX(k[0], k[1]);
    q->longest = longest;
    return q;
}

/* The nodes in vectors: positions, normals, weights/(4 pi) and the density. */
typedef struct { v2 x[3][NP], n[3][NP], w[NP], s[2][NP]; } node_vectors;

/* The entries e(K,2,NP) of one target y from its rows of the Laplace kernels. */
INLINE void split(int ikernel, int real, const split_factors *q, const double *y, const node_vectors *s,
                  const double (*row)[NV], v2 e[3][2][NP])
{
    enum { B = 6 };                       /* vectors a step */
    const int K = ikernel == HELM_DLP || ikernel == HELM_SLP ? 1 : 3, nf = ikernel == HELM_DLPN ? 4 : 2;
    for (int j0 = 0; j0 < NP; j0 += B) {
        v2 d[3][B], t[B], f[FACTORS][2][B];
#pragma GCC unroll 6
        for (int j = 0; j < B; ++j) {
            for (int c = 0; c < 3; ++c) d[c][j] = y[c] - s->x[c][j0 + j];
            t[j] = q->scale*(d[0][j]*d[0][j] + d[1][j]*d[1][j] + d[2][j]*d[2][j]) - 1;
        }
#pragma GCC unroll 4
        for (int k = 0; k < nf; ++k)
#pragma GCC unroll 2
            for (int h = 0; h < 2 - real; ++h) {
                v2 p[B];
                const v2 top = both(q->c[q->degree][k][h]);
#pragma GCC unroll 6
                for (int j = 0; j < B; ++j) p[j] = top;
                for (int i = q->degree - 1; i >= 0; --i) {
                    const v2 a = both(q->c[i][k][h]);
#pragma GCC unroll 6
                    for (int j = 0; j < B; ++j) p[j] = p[j]*t[j] + a;
                }
#pragma GCC unroll 6
                for (int j = 0; j < B; ++j) f[k][h][j] = p[j];
            }
#pragma GCC unroll 6
        for (int j = 0; j < B; ++j) {
            const int l = j0 + j;
            const v2 zero = both(0), w = s->w[l], fr = f[0][0][j], fi = real ? zero : f[0][1][j];
            v2 r = load(row[0] + 2*l), m[3][2];
            /* b = i w q, the remainder */
            const v2 gi = real ? zero : w*f[1][1][j];
            v2 br = -gi, bi = w*f[1][0][j];
            if (ikernel == HELM_DLP || ikernel == HELM_DLPN) {
                const v2 dn = d[0][j]*s->n[0][l] + d[1][j]*s->n[1][l] + d[2][j]*s->n[2][l];
                if (ikernel == HELM_DLP) { br *= dn; bi *= dn; }
                else {
                    const v2 u = load(row[3] + 2*l), v = w*dn;
                    v2 cr = u*f[2][0][j], ci = v*f[3][0][j];
                    if (!real) { cr -= v*f[3][1][j]; ci += u*f[2][1][j]; }
                    f[2][0][j] = cr;
                    f[2][1][j] = ci;
                }
            }
#pragma GCC unroll 3
            for (int c = 0; c < K; ++c) {
                if (c) r = load(row[c] + 2*l);
                m[c][0] = r*fr;
                m[c][1] = r*fi;
                if (K == 1) { m[c][0] += br; m[c][1] += bi; }
                else if (ikernel == HELM_SLPN) { m[c][0] -= d[c][j]*br; m[c][1] -= d[c][j]*bi; }
                else {
                    m[c][0] += d[c][j]*f[2][0][j] + s->n[c][l]*br;
                    m[c][1] += d[c][j]*f[2][1][j] + s->n[c][l]*bi;
                }
                e[c][0][l] = m[c][0];
                e[c][1][l] = m[c][1];
            }
        }
    }
}

/* The densities v(36,2) that the Laplace part of one target y has, and the
 * smooth remainder out(2,K). */
INLINE void split_density(int ikernel, int real, const split_factors *q, const double *y, const node_vectors *s, double *v, double *out)
{
    enum { B = 6 };
    const int K = ikernel == HELM_SLPN ? 3 : 1;
    v2 sum[3][2] = {{{0}}};
    for (int j0 = 0; j0 < NP; j0 += B) {
        v2 d[3][B], t[B], f[2][2][B];
#pragma GCC unroll 6
        for (int j = 0; j < B; ++j) {
            for (int c = 0; c < 3; ++c) d[c][j] = y[c] - s->x[c][j0 + j];
            t[j] = q->scale*(d[0][j]*d[0][j] + d[1][j]*d[1][j] + d[2][j]*d[2][j]) - 1;
        }
#pragma GCC unroll 2
        for (int k = 0; k < 2; ++k)
#pragma GCC unroll 2
            for (int h = 0; h < 2 - real; ++h) {
                v2 p[B];
                const v2 top = both(q->c[q->degree][k][h]);
#pragma GCC unroll 6
                for (int j = 0; j < B; ++j) p[j] = top;
                for (int i = q->degree - 1; i >= 0; --i) {
                    const v2 a = both(q->c[i][k][h]);
#pragma GCC unroll 6
                    for (int j = 0; j < B; ++j) p[j] = p[j]*t[j] + a;
                }
#pragma GCC unroll 6
                for (int j = 0; j < B; ++j) f[k][h][j] = p[j];
            }
#pragma GCC unroll 6
        for (int j = 0; j < B; ++j) {
            const int l = j0 + j;
            const v2 sr = s->s[0][l], si = s->s[1][l], fr = f[0][0][j];
            v2 w = s->w[l], br, bi, vr = fr*sr, vi = fr*si;
            if (!real) { vr -= f[0][1][j]*si; vi += f[0][1][j]*sr; }
            store(v + 2*l, vr);
            store(v + NV + 2*l, vi);
            if (ikernel == HELM_DLP) w *= d[0][j]*s->n[0][l] + d[1][j]*s->n[1][l] + d[2][j]*s->n[2][l];
            /* i w g sigma */
            const v2 gr = w*f[1][0][j];
            br = -gr*si; bi = gr*sr;
            if (!real) { const v2 gi = w*f[1][1][j]; br -= gi*sr; bi -= gi*si; }
            if (K == 1) { sum[0][0] += br; sum[0][1] += bi; }
            else
#pragma GCC unroll 3
                for (int c = 0; c < 3; ++c) { sum[c][0] -= d[c][j]*br; sum[c][1] -= d[c][j]*bi; }
        }
    }
    for (int c = 0; c < K; ++c) { out[2*c] = hsum(sum[c][0]); out[2*c + 1] = hsum(sum[c][1]); }
}
/* A bound on the distances of m targets from the nodes. */
double lp8_helm3ddlp_rmax(int64_t m, const double *tx, const double *sx)
{
    double center[3] = {0}, size = 0, longest = 0;
    for (int j = 0; j < NV; ++j) for (int c = 0; c < 3; ++c) center[c] += sx[3*j + c]/NV;
#define DISTANCE(a) sqrt(((a)[0] - center[0])*((a)[0] - center[0]) + ((a)[1] - center[1])*((a)[1] - center[1]) + ((a)[2] - center[2])*((a)[2] - center[2]))
    for (int j = 0; j < NV; ++j) size = fmax(size, DISTANCE(sx + 3*j));
    for (int64_t j = 0; j < m; ++j) longest = fmax(longest, DISTANCE(tx + 3*j));
#undef DISTANCE
    return exp2(ceil(4*log2(longest + size))/4);
}

/* The nodes in vectors and the factors for m targets, or null. */
static const split_factors *split_setup(int ikernel, const double *k, int64_t m, const double *tx, const double *sx, const double *snx,
                                        const double *sw, const double *sigma, node_vectors *s)
{
    for (int j = 0; j < NV; ++j) {
        for (int c = 0; c < 3; ++c) {
            ((double *)s->x[c])[j] = sx[3*j + c];
            ((double *)s->n[c])[j] = snx ? snx[3*j + c] : 0;
        }
        ((double *)s->w)[j] = INV4PI*sw[j];
        for (int c = 0; c < 2; ++c) ((double *)s->s[c])[j] = sigma ? sigma[2*j + c] : 1 - c;
    }
    return factors_setup(ikernel, k, lp8_helm3ddlp_rmax(m, tx, sx));
}

/* The rows of up to SAMPLES targets in the lanes of r[node][target], real and
 * imaginary parts, without their part along u. left gets their squares and the
 * result the largest. */
enum { SAMPLES = 24, MODES = 24, GROUP = 12, SIDES = 4 };
static double strip(int n, const double *u, v2 r[NV][SAMPLES], v2 left[SAMPLES])
{
    v2 largest = both(0);
    for (int i0 = 0; i0 < n; i0 += GROUP) {
        v2 p[GROUP], e[GROUP];
#pragma GCC unroll 12
        for (int i = 0; i < GROUP; ++i) p[i] = e[i] = both(0);
        for (int j = 0; j < NV; ++j)
#pragma GCC unroll 12
            for (int i = 0; i < GROUP; ++i) p[i] += r[j][i0 + i]*u[j];
        for (int j = 0; j < NV; ++j)
#pragma GCC unroll 12
            for (int i = 0; i < GROUP; ++i) { const v2 t = r[j][i0 + i] - p[i]*u[j]; r[j][i0 + i] = t; e[i] += t*t; }
#pragma GCC unroll 12
        for (int i = 0; i < GROUP; ++i) { left[i0 + i] = e[i]; largest = vmax(largest, e[i]); }
    }
    return fmax(largest[0], largest[1]);
}

/* u less its part in the span of b(36,nd) */
INLINE void normal_part(int nd, double b[][NV], double *u)
{
    double c[MODES];
    for (int i = 0; i < nd; ++i) {
        v2 p0 = both(0), p1 = p0, p2 = p0;
#pragma GCC unroll 6
        for (int j = 0; j < NV; j += 6) {
            p0 += load(b[i] + j)*load(u + j); p1 += load(b[i] + j + 2)*load(u + j + 2); p2 += load(b[i] + j + 4)*load(u + j + 4);
        }
        c[i] = hsum(p0 + p1 + p2);
    }
    for (int j = 0; j < NV; j += 6) {
        v2 p0 = load(u + j), p1 = load(u + j + 2), p2 = load(u + j + 4);
        for (int i = 0; i < nd; ++i) { p0 -= c[i]*load(b[i] + j); p1 -= c[i]*load(b[i] + j + 2); p2 -= c[i]*load(b[i] + j + 4); }
        store(u + j, p0); store(u + j + 2, p1); store(u + j + 4, p2);
    }
}

/* The targets whose densities leave the span of b(36,nd) by more than the square
 * root of limit, those that do most if there are more than SAMPLES: their number
 * and list. What a density v has outside is seen in its products with SIDES
 * vectors of signs less their part in the span. The mean of their squares is
 * that of the part for random signs. */
static int outside(int64_t m, const double *h, int nd, double b[][NV], double limit, int64_t *list)
{
    static const uint64_t signs[SIDES] = {0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89};
    double g[SIDES][NV] __attribute__((aligned(16))), most[SAMPLES];
    int n = 0;
    for (int t = 0; t < SIDES; ++t) {
        for (int j = 0; j < NV; ++j) g[t][j] = signs[t] >> j & 1 ? 1 : -1;
        normal_part(nd, b, g[t]);
    }
    for (int64_t i = 0; i < m; ++i) {
        const double *v = h + 2*NV*i;
        v2 p[2][SIDES], sum[2] = {{0}};
#pragma GCC unroll 4
        for (int t = 0; t < SIDES; ++t) p[0][t] = p[1][t] = both(0);
        for (int l = 0; l < NP; ++l)
#pragma GCC unroll 4
            for (int t = 0; t < SIDES; ++t) { const v2 a = load(g[t] + 2*l); p[0][t] += load(v + 2*l)*a; p[1][t] += load(v + NV + 2*l)*a; }
        for (int t = 0; t < SIDES; ++t) for (int c = 0; c < 2; ++c) { const v2 a = both(hsum(p[c][t])); sum[c] += a*a; }
        const double e = fmax(sum[0][0], sum[1][0])/SIDES;
        if (!(e > limit)) continue;
        int k = n;
        if (n < SAMPLES) ++n;
        else { k = 0; for (int l = 1; l < SAMPLES; ++l) if (most[l] < most[k]) k = l; if (most[k] >= e) continue; }
        most[k] = e;
        list[k] = i;
    }
    return n;
}

/* An orthonormal basis(36,nd) of the densities h(36,2,m) of m targets, up to the
 * tolerance: Gram-Schmidt with the largest row first, from SAMPLES of the
 * targets and then from those whose densities it misses, until there are none.
 * nd is made even by a zero function, and 0 where the basis would not be short.
 * RRQ16 takes the pivoted QR of samples here. */
int lp8_helm3d_split_basis(int64_t m, const double *h, double tolerance, int64_t *nbasis, double *basis)
{
    double b[MODES][NV] __attribute__((aligned(16)));
    int64_t list[SAMPLES];
    int n = m < SAMPLES ? (int)m : SAMPLES, nd = 0;
    double most = 0;
    *nbasis = 0;
    for (int i = 0; i < n; ++i) list[i] = (int64_t)((i + 0.5)*m/n);
    while (n) {
        const int ns = (n + GROUP - 1)/GROUP*GROUP, before = nd;
        v2 r[NV][SAMPLES], left[SAMPLES], largest = both(0);
        memset(r, 0, sizeof r);
        for (int i = 0; i < n; ++i) {
            const double *v = h + 2*NV*list[i];
            for (int j = 0; j < NV; j += 2) {
                const v2 re = load(v + j), im = load(v + NV + j);
                r[j][i] = ZIP(re, im, 0);
                r[j + 1][i] = ZIP(re, im, 1);
            }
        }
        for (int i = 0; i < ns; ++i) {
            left[i] = both(0);
            for (int j = 0; j < NV; ++j) left[i] += r[j][i]*r[j][i];
            largest = vmax(largest, left[i]);
        }
        double now = fmax(largest[0], largest[1]);
        most = fmax(most, now);
        for (int i = 0; i < nd; ++i) now = strip(ns, b[i], r, left);
        for (;; ++nd) {
            const double *l = (const double *)left;
            if (!(now > tolerance*tolerance*most)) break;
            if (nd == MODES) return 0;
            int top = 0;
            while (top < 2*ns - 1 && l[top] != now) ++top;
            double *u = b[nd];
            for (int j = 0; j < NV; ++j) u[j] = r[j][top >> 1][top & 1];
            /* once more against the others, whose part has grown */
            normal_part(nd, b, u);
            v2 a0 = both(0), a1 = a0, a2 = a0;
            for (int j = 0; j < NV; j += 6) { a0 += load(u + j)*load(u + j); a1 += load(u + j + 2)*load(u + j + 2); a2 += load(u + j + 4)*load(u + j + 4); }
            const double size = hsum(a0 + a1 + a2), a = size > 0 ? 1/sqrt(size) : 0;
            for (int j = 0; j < NV; ++j) u[j] *= a;
            now = strip(ns, u, r, left);
        }
        if (m <= SAMPLES || nd == before) break;
        n = outside(m, h, nd, b, tolerance*tolerance*most, list);
    }
    while (!nd || nd & 1) memset(b[nd++], 0, sizeof *b);
    memcpy(basis, b, nd*sizeof *b);
    *nbasis = nd;
    return 0;
}

/* The split of the layer of sigma(2,36) at m targets tx(3,m): h(36,2,m) are the
 * densities of the Laplace part and smooth(2,m,K) the smooth remainder. */
INLINE void split_apply(int ikernel, int64_t m, const double *tx, const double *sx, const double *snx, const double *sw,
                        const double *zk, const double *sigma, double *h, double *smooth)
{
    const int K = ikernel == HELM_SLPN ? 3 : 1;
    node_vectors s;
    const split_factors *q = split_setup(ikernel, zk, m, tx, sx, snx, sw, sigma, &s);
    for (int64_t j = 0; q && j < m; ++j) {
        double out[6];
        if (q->real) split_density(ikernel, 1, q, tx + 3*j, &s, h + 2*NV*j, out);
        else split_density(ikernel, 0, q, tx + 3*j, &s, h + 2*NV*j, out);
        for (int c = 0; c < K; ++c) { smooth[2*(m*c + j)] = out[2*c]; smooth[2*(m*c + j) + 1] = out[2*c + 1]; }
    }
}
int lp8_helm3ddlp_split_apply(int64_t m, const double *tx, const double *sx, const double *snx, const double *sw,
                                   const double *zk, const double *sigma, double *h, double *smooth)
{
    split_apply(HELM_DLP, m, tx, sx, snx, sw, zk, sigma, h, smooth);
    return 0;
}
int lp8_helm3dslp_split_apply(int64_t m, const double *tx, const double *sx, const double *sw,
                                   const double *zk, const double *sigma, double *h, double *smooth)
{
    split_apply(HELM_SLP, m, tx, sx, 0, sw, zk, sigma, h, smooth);
    return 0;
}
int lp8_helm3dslpn_split_apply(int64_t m, const double *tx, const double *sx, const double *sw,
                                    const double *zk, const double *sigma, double *h, double *smooth)
{
    split_apply(HELM_SLPN, m, tx, sx, 0, sw, zk, sigma, h, smooth);
    return 0;
}

/* The rows a(2,K*m,36) of the kernel from those of its Laplace kernel,
 * lap(K*m,36), K rows per target, and for the DLPn those of the DLP too,
 * alapd(m,36). */
INLINE void split_rows(int ikernel, int64_t m, const double *tx, const double *sx, const double *snx, const double *sw,
                       const double *zk, const double *lap, const double *alapd, double *a)
{
    const int K = ikernel == HELM_DLP || ikernel == HELM_SLP ? 1 : 3;
    const int64_t lda = K*m;
    node_vectors s;
    const split_factors *q = split_setup(ikernel, zk, m, tx, sx, snx, sw, 0, &s);
    static _Thread_local double rows[CHUNK][4][NV] __attribute__((aligned(16)));
    static _Thread_local v2 e[CHUNK][3][2][NP];
    for (int64_t j0 = 0; q && j0 < m; j0 += CHUNK) {
        const int n = m - j0 < CHUNK ? (int)(m - j0) : CHUNK;
        for (int l = 0; l < NV; ++l) {
            for (int j = 0; j < n; ++j) for (int c = 0; c < K; ++c) rows[j][c][l] = lap[lda*l + K*(j0 + j) + c];
            for (int j = 0; ikernel == HELM_DLPN && j < n; ++j) rows[j][3][l] = alapd[m*l + j0 + j];
        }
        for (int j = 0; j < n; ++j) {
            const double (*row)[NV] = (const double (*)[NV])rows[j], *t = tx + 3*(j0 + j);
            if (q->real) split(ikernel, 1, q, t, &s, row, e[j]); else split(ikernel, 0, q, t, &s, row, e[j]);
        }
        for (int l = 0; l < NV; ++l)
            for (int j = 0; j < n; ++j) {
                double *o = a + 2*(lda*l + K*(j0 + j));
                for (int c = 0; c < K; ++c) for (int h = 0; h < 2; ++h) o[2*c + h] = ((const double *)e[j][c][h])[l];
            }
    }
}
int lp8_helm3ddlp_split(int64_t m, const double *tx, const double *sx, const double *snx, const double *sw, const double *zk,
                             const double *alapd, double *ad)
{
    split_rows(HELM_DLP, m, tx, sx, snx, sw, zk, alapd, 0, ad);
    return 0;
}
int lp8_helm3dslp_split(int64_t m, const double *tx, const double *sx, const double *sw, const double *zk,
                             const double *alaps, double *as)
{
    split_rows(HELM_SLP, m, tx, sx, 0, sw, zk, alaps, 0, as);
    return 0;
}
int lp8_helm3dslpn_split(int64_t m, const double *tx, const double *sx, const double *sw, const double *zk,
                              const double *alapsn, double *asn)
{
    split_rows(HELM_SLPN, m, tx, sx, 0, sw, zk, alapsn, 0, asn);
    return 0;
}
int lp8_helm3ddlpn_split(int64_t m, const double *tx, const double *sx, const double *snx, const double *sw, const double *zk,
                              const double *alapdn, const double *alapd, double *adn)
{
    split_rows(HELM_DLPN, m, tx, sx, snx, sw, zk, alapdn, alapd, adn);
    return 0;
}
