/* Helmholtz kernels of one patch of a short VR rule for e^(ikr)/(4 pi r) and complex k, FP64 AVX2, four targets at a time, as in
 * apple_arm64/helm3d_layerpot_vr4.c. With d=x-y, r=|d|, n the source normal and z=kr, as in helm3d_close.f90, each kernel is its
 * Laplace kernel times a smooth factor plus a smooth remainder:
 *   S_k      = S C      + i P/(4 pi)
 *   D_k      = D F      + i (d.n) Q/(4 pi)
 *   grad S_k = grad S F - i d Q/(4 pi)
 *   grad D_k = grad D F + D K d + i (n Q + d (d.n) H)/(4 pi)
 *   C=cos z, P=sin(z)/r, F=cos z+z sin z, Q=(sin z-z cos z)/r^3, K=k^2 cos z, H=(k^2 sin(z)/r-3 Q)/r^2.
 * All are entire in r^2, so a few polynomials of low degree in r^2 serve a patch. The direct sums and matrices take the Laplace
 * kernels pointwise; the splits take rows of Laplace weights for the VR nodes, at any distance. */
#include "direct_vr4.h"
#include <complex.h>
#include <math.h>
#include <string.h>

enum { S, D, SN, DN };
enum { NCHEB = 32, NFACTOR = 4, HEAD = 8 };
#define WAVES 12.0      /* |k|r up to which the polynomials serve */
#define UNROLL _Pragma("GCC unroll 8")
typedef __m256d v4;
typedef struct { v4 re, im; } pair;

/* Factor i is a polynomial of degree deg-LOWER[i]: the remainder's factors weigh less than the singular part's, by powers of
 * |k|r, and converge faster. */
static const int LOWER[NFACTOR] = {0, 1, 1, 2};
/* The factors' tolerance against the singular part, by kind. The gradients' rules leave 6e-7 (SLPn) and 1e-5 (DLPn) of one pair,
 * the potentials' 3e-8. */
static const double TOL[4] = {1e-9, 1e-9, 1e-7, 1e-7};

/* ======== The factors ======== */

/* The factors in units of |k|: C or F, then P or Q, K and H over |k|, |k|^3, |k|^2 and |k|^5, at x=(|k|r)^2 for k=|k|e. */
static __attribute__((noinline)) void taylor(int kind, double _Complex e, double x, double _Complex *f)
{
    const double _Complex z2 = e*e*x;
    int terms = 2;
    for (double t = 1; t > 1e-18; ++terms) t *= x/((2.*terms - 3)*(2.*terms - 2));
    f[0] = f[1] = f[2] = f[3] = 0;
    for (int p = terms; p >= 0; --p) {
        /* Horner's rule divides by the factorials as it goes. */
        const double even = p ? -1/((2.*p - 1)*(2.*p)) : 1, odd = p ? -1/((2.*p)*(2.*p + 1)) : 1, a = 2.*p + 3, b = a + 2;
        if (kind == S) { f[0] = (f[0]*z2 + 1)*even; f[1] = (f[1]*z2 + 1)*odd; continue; }
        f[0] = (f[0]*z2 + (1 - 2.*p))*even;
        f[1] = (f[1]*z2 + 1/a)*odd;
        f[2] = (f[2]*z2 + 1)*even;
        f[3] = (f[3]*z2 - 1/(a*b))*odd;
    }
    f[1] *= kind == S ? e : e*e*e;
    f[2] *= e*e;
    f[3] *= e*e*e*e*e;
}
/* The same without a bound on |k|r. */
static __attribute__((noinline)) void factors_at(int kind, double _Complex e, double x, double _Complex *f)
{
    if (x < 1) { taylor(kind, e, x, f); return; }
    const double r = sqrt(x);
    const double _Complex z = e*r, c = ccos(z), s = csin(z);
    if (kind == S) { f[0] = c; f[1] = s/r; return; }
    f[0] = c + z*s; f[1] = (s - z*c)/(r*x); f[2] = e*e*c; f[3] = (e*e*s/r - 3*f[1])/x;
}

/* c(0:7) = kind+1, k/|k|, the longest |k|r, the degree or -1 without polynomials, 1/longest^2; then c(8:) the coefficients of
 * (r/longest)^2p, (2,NFACTOR) for each p from 0. Kept while the longest |k|r of a call lies between half and all of theirs, so
 * that most patches find theirs: k/|k| changes by rounding alone, as every patch scales k to its frame. */
static void renew(int kind, const double *zk, double longest, double *c)
{
    const double size = hypot(zk[0], zk[1]), e0 = size > 0 ? zk[0]/size : 1, e1 = size > 0 ? zk[1]/size : 0;
    const double kr = size*longest, step = kr > WAVES ? kr : fmin(1.2*fmax(kr, 1e-3), WAVES);
    if (c[0] == kind + 1 && fabs(c[1] - e0) < 1e-15 && fabs(c[2] - e1) < 1e-15 && c[3] >= kr && c[3] <= 2*step) return;
    const double _Complex e = e0 + I*e1;
    c[0] = kind + 1; c[1] = e0; c[2] = e1; c[3] = step; c[4] = -1; c[5] = 1/(step*step);
    if (!(step <= WAVES)) return;
    const double pi = acos(-1.);
    const int nf = kind == DN ? 4 : 2;
    /* The two parts of a kernel grow as e^|Im z| and their sum may fall as e^-|Im z|. */
    const double tol = fmax(TOL[kind]*exp(-2*fabs(e1)*step), 1e-15);
    double _Complex f[NCHEB][4], a[NCHEB][4];
    double x[NCHEB], cn[NCHEB], cm[NCHEB];      /* T_1, T_n and T_(n-1) at the nodes */
    for (int j = 0; j < NCHEB; j++) {
        cm[j] = x[j] = cos(pi*(j + 0.5)/NCHEB); cn[j] = 1;
        taylor(kind, e, 0.5*step*step*(1 + x[j]), f[j]);
    }
    /* The remainder's factors against the singular part's F/r, F/r^3 or F/r^5. */
    const double weight[4] = {1, kind == S ? step : step*step*step, step*step, step*step*step*step*step};
    int degree = 3;
    double most = 0;
    for (int n = 0; n < NCHEB; n++) {
        for (int i = 0; i < nf; i++) {
            a[n][i] = 0;
            for (int j = 0; j < NCHEB; j++) a[n][i] += f[j][i]*cn[j];
            a[n][i] *= (n ? 2. : 1.)/NCHEB;
            if (i == 0) most = fmax(most, cabs(a[n][i]));
            if (cabs(a[n][i])*fmin(1, weight[i]) > tol*most && n + LOWER[i] > degree) degree = n + LOWER[i];
        }
        for (int j = 0; j < NCHEB; j++) { const double next = 2*x[j]*cn[j] - cm[j]; cm[j] = cn[j]; cn[j] = next; }
    }
    if (degree > NCHEB - 1) degree = NCHEB - 1;
    /* T_n(2u-1) in powers of u=(r/longest)^2. */
    double t0[NCHEB + 1] = {0}, t1[NCHEB + 1] = {0}, t2[NCHEB + 1] = {0}, *out = c + HEAD;
    memset(out, 0, 2*NFACTOR*NCHEB*sizeof *out);
    for (int n = 0; n <= degree; n++) {
        for (int p = 0; p <= n; p++) t2[p] = n == 0 ? 1 : n == 1 ? 3*p - 1 : 4*(p ? t1[p - 1] : 0) - 2*t1[p] - t0[p];
        for (int p = 0; p <= n; p++) for (int i = 0; i < nf; i++) if (n <= degree - LOWER[i]) {
            out[2*(NFACTOR*p + i)] += creal(a[n][i])*t2[p];
            out[2*(NFACTOR*p + i) + 1] += cimag(a[n][i])*t2[p];
        }
        memcpy(t0, t1, sizeof t0); memset(t1, 0, sizeof t1); memcpy(t1, t2, (size_t)(n + 1)*sizeof *t2);
    }
    c[4] = degree;
}

/* The factors of one call: the coefficients times their powers of |k|. */
typedef struct { int kind, real, degree; double _Complex e; double size, power[4]; v4 c[NCHEB][NFACTOR][2]; } phase;

/* The longest |x-o| of the points x(3,n), or of the n points ids of x. */
static double farthest(int64_t n, const int64_t *ids, const double *x, const double *o)
{
    double most = 0;
    for (int64_t i = 0; i < n; i++) {
        const double *p = x + 3*(ids ? ids[i] - 1 : i), a = p[0] - o[0], b = p[1] - o[1], c = p[2] - o[2], r2 = a*a + b*b + c*c;
        most = r2 > most ? r2 : most;
    }
    return sqrt(most);
}

/* The factors c, renewed for distances up to longest; nonzero where this file declines. */
static int phase_setup(int kind, const double *zk, double longest, double *c, phase *q)
{
    if (!fits(longest*longest)) return 1;
    renew(kind, zk, longest, c);
    const double k = hypot(zk[0], zk[1]), k3 = k*k*k;
    *q = (phase){.kind = kind, .real = c[2] == 0, .degree = (int)c[4], .e = c[1] + I*c[2], .size = k, .power = {1, kind == S ? k : k3, k*k, k3*k*k}};
    double scale = 1;
    for (int p = 0; p <= q->degree; p++, scale *= c[5]*k*k) for (int i = 0; i < (kind == DN ? 4 : 2); i++)
        for (int part = 0; part < 2; part++) q->c[p][i][part] = ALL(c[HEAD + 2*(NFACTOR*p + i) + part]*q->power[i]*scale);
    return 0;
}

/* The factors without polynomials, for |k|r above WAVES. */
static __attribute__((noinline)) void far_phases(const phase *q, v4 r2, pair *f)
{
    for (int l = 0; l < LANES; l++) {
        double _Complex a[4] = {0};
        factors_at(q->kind, q->e, q->size*q->size*r2[l], a);
        for (int i = 0; i < (q->kind == DN ? 4 : 2); i++) { f[i].re[l] = q->power[i]*creal(a[i]); f[i].im[l] = q->power[i]*cimag(a[i]); }
    }
}

/* The factors at squared distances r2, by polynomials of the degree deg known at compile time or, for deg=-1, of q. */
INLINE void phases(const int kind, const int real, const int deg, const phase *q, v4 r2, pair *f)
{
    const int nf = kind == DN ? 4 : 2;
    if (deg < 0 && q->degree < 0) { far_phases(q, r2, f); return; }
    UNROLL for (int i = 0; i < nf; i++) {
        const int top = (deg < 0 ? q->degree : deg) - LOWER[i];
        v4 re = q->c[top][i][0], im = real ? ALL(0) : q->c[top][i][1];
#define HORNER for (int p = top - 1; p >= 0; --p) { re = FMA(re, r2, q->c[p][i][0]); if (!real) im = FMA(im, r2, q->c[p][i][1]); }
        if (deg < 0) HORNER
        else UNROLL HORNER
#undef HORNER
        f[i] = (pair){re, im};
    }
}

/* f(kind,real,deg,...) compiled for the usual degrees; the others share deg=-1. */
#define BY_DEGREE(f, kind, ...) if (q.real) CASES(f, kind, 1, __VA_ARGS__) else CASES(f, kind, 0, __VA_ARGS__)
#define CASES(f, kind, real, ...) \
    switch (q.degree) { \
        case 3: f(kind, real, 3, __VA_ARGS__); break; \
        case 4: f(kind, real, 4, __VA_ARGS__); break; \
        case 5: f(kind, real, 5, __VA_ARGS__); break; \
        case 6: f(kind, real, 6, __VA_ARGS__); break; \
        case 7: f(kind, real, 7, __VA_ARGS__); break; \
        default: f(kind, real, -1, __VA_ARGS__); \
    }

/* ======== One source at four targets ======== */

/* a real times the factor f plus i b g, g the remainder's */
INLINE pair both(const int real, v4 a, pair f, v4 b, pair g)
{
    if (real) return (pair){a*f.re, b*g.re};
    return (pair){_mm256_fmsub_pd(a, f.re, b*g.im), FMA(a, f.im, b*g.re)};
}
INLINE pair times(pair a, const v4 *c) { return (pair){_mm256_fmsub_pd(a.re, c[0], a.im*c[1]), FMA(a.re, c[1], a.im*c[0])}; }
INLINE void more(pair *u, pair a, v4 x) { u->re = FMA(a.re, x, u->re); u->im = FMA(a.im, x, u->im); }

/* The kernel of a source of weight w, or weighted normal n, at the distances d. The potentials are A; the gradients are
 * A n + B d and, from the Laplace rows l, l f0 on top, with the DLP l[3] for the DLPn. Without rows the Laplace part is pointwise. */
typedef struct { pair f0, A, B; } parts;
INLINE parts source_at(const int kind, const int real, const int deg, const int rows, const phase *q, const v4 *d, const v4 *n, v4 w, const v4 *l)
{
    const v4 r2 = FMA(d[2], d[2], FMA(d[1], d[1], d[0]*d[0])), one = ALL(1), zero = ALL(0);
    pair f[NFACTOR];
    parts o;
    phases(kind, real, deg, q, r2, f);
    o.f0 = f[0];
    v4 y = one, y2 = one, h = zero, g = zero, dot = w;
    if (!rows) y = estimate(r2, &y2, &h);
    if (!rows) g = kind == S ? y*series1(h) : y*y2*series3(h);
    if (kind == D || kind == DN) dot = FMA(d[2], n[2], FMA(d[1], n[1], d[0]*n[0]));
    if (kind <= D) {
        v4 laplace = dot*g;
        if (rows) laplace = l[0];
        o.A = both(real, laplace, f[0], dot, f[1]);
        return o;
    }
    if (kind == SN) { o.B = both(real, -(w*g), f[0], -w, f[1]); return o; }     /* g = 0 with rows */
    o.A = both(real, g, f[0], one, f[1]);
    if (rows) { o.B = both(real, l[3], f[2], dot, f[3]); return o; }
    /* d (d.n) (K/r^3 - 3 F/r^5 + iH) */
    const v4 g5 = y*y2*y2*series5(h)*3.;
    pair k = {_mm256_fmsub_pd(g, f[2].re, g5*f[0].re), zero};
    if (!real) k.im = _mm256_fmsub_pd(g, f[2].im, g5*f[0].im);
    o.B = both(real, dot, k, dot, f[3]);
    return o;
}

/* ======== Four targets in and out ======== */

INLINE int by_kind(int kind) { return kind <= D ? 1 : 3; }
/* v(k) of the columns p, K = 1, 3 or 4 of them, without reading past their ends */
INLINE void columns(const int K, const double *const p[4], v4 *v)
{
    if (K == 1) { v[0] = _mm256_setr_pd(*p[0], *p[1], *p[2], *p[3]); return; }
#define HALVES(a, b, at) _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(p[a] + at)), _mm_loadu_pd(p[b] + at), 1)
    const v4 a = HALVES(0, 2, 0), b = HALVES(1, 3, 0);
    v[0] = _mm256_unpacklo_pd(a, b); v[1] = _mm256_unpackhi_pd(a, b);
    if (K == 3) { v[2] = _mm256_setr_pd(p[0][2], p[1][2], p[2][2], p[3][2]); return; }
    const v4 c = HALVES(0, 2, 2), e = HALVES(1, 3, 2);
    v[2] = _mm256_unpacklo_pd(c, e); v[3] = _mm256_unpackhi_pd(c, e);
#undef HALVES
}
/* The complex u(k) to the columns p. */
INLINE void put(const int K, const pair *u, double *const p[4])
{
    UNROLL for (int k = 0; k < K; k++) {
        const v4 a = _mm256_unpacklo_pd(u[k].re, u[k].im), b = _mm256_unpackhi_pd(u[k].re, u[k].im);
        _mm_storeu_pd(p[3] + 2*k, _mm256_extractf128_pd(b, 1));     /* a repeated target gets the same values */
        _mm_storeu_pd(p[2] + 2*k, _mm256_extractf128_pd(a, 1));
        _mm_storeu_pd(p[1] + 2*k, _mm256_castpd256_pd128(b));
        _mm_storeu_pd(p[0] + 2*k, _mm256_castpd256_pd128(a));
    }
}
/* Columns t to t+3 of v(by,m), the last one repeated past the end. */
#define FOUR(v, by) {(v) + (by)*AT(0), (v) + (by)*AT(1), (v) + (by)*AT(2), (v) + (by)*AT(3)}

/* ======== The kernels ======== */

INLINE void direct(const int kind, const int real, const int deg, const phase *q, int64_t m, const int64_t *ids, const double *tx,
                   const double *origin, int64_t n, const double *sx, const double *sn, const double *rho, double *out)
{
    const int nout = by_kind(kind);
    v4 src[n + 1][8];                   /* position, density and normal */
    for (int64_t j = 0; j < n; j++) {
        for (int k = 0; k < 3; k++) { src[j][k] = ALL(sx[3*j + k]); src[j][5 + k] = kind == D || kind == DN ? ALL(sn[3*j + k]) : ALL(0); }
        for (int k = 0; k < 2; k++) src[j][3 + k] = ALL(rho[2*j + k]);
    }
#define AT(l) (ids[t + (l) < m ? t + (l) : m - 1] - 1)
    for (int64_t t = 0; t < m; t += LANES) {
        const double *const px[4] = FOUR(tx, 3);
        double *const po[4] = FOUR(out, 2*nout);
        v4 x[3];
        pair u[3];
        columns(3, px, x);
        UNROLL for (int k = 0; k < 3; k++) { x[k] -= ALL(origin[k]); u[k] = (pair){ALL(0), ALL(0)}; }
        for (int64_t j = 0; j < n; j++) {
            const v4 *s = src[j], d[3] = {x[0] - s[0], x[1] - s[1], x[2] - s[2]};
            const parts o = source_at(kind, real, deg, 0, q, d, s + 5, ALL(1), 0);
            if (nout == 1) { const pair a = times(o.A, s + 3); u[0].re += a.re; u[0].im += a.im; continue; }
            const pair b = times(o.B, s + 3);
            UNROLL for (int k = 0; k < 3; k++) more(u + k, b, d[k]);
            if (kind == DN) { const pair a = times(o.A, s + 3); UNROLL for (int k = 0; k < 3; k++) more(u + k, a, s[5 + k]); }
        }
        put(nout, u, po);
    }
#undef AT
}
#define DIRECT(name, kind) \
int name(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n, const double *sx, \
         const double *sn, const double *rho, const double *zk, double *factors, double *out) \
{ \
    const double zero[3] = {0}; \
    phase q; \
    if (m <= 0) return 0; \
    if (phase_setup(kind, zk, farthest(m, ids, tx, origin) + farthest(n, 0, sx, zero), factors, &q)) return 1; \
    BY_DEGREE(direct, kind, &q, m, ids, tx, origin, n, sx, sn, rho, out) \
    return 0; \
}
/* sx(3,n) are the source positions minus origin and sn(3,n) the normals scaled by weight and 1/(4 pi); rho(n) the density,
 * complex, for the SLP and SLPn times weight and 1/(4 pi). The targets are the columns ids(m), from 1, of tx and of the complex
 * results out(:) or, for the gradients, out(3,:). No target may sit on a source. */
DIRECT(lp4_helm3dslp_direct, S)
DIRECT(lp4_helm3ddlp_direct, D)
DIRECT(lp4_helm3dslpn_direct, SN)
DIRECT(lp4_helm3ddlpn_direct, DN)

#define AT(l) (t + (l) < m ? t + (l) : m - 1)

INLINE void split_apply(const int kind, const int real, const int deg, const phase *q, int64_t m, const double *tx, int64_t n,
                        const double *sx, const double *sn, const double *sw, const double *lap, const double *lapd, const double *sigma, double *out)
{
    const int nout = by_kind(kind);
    for (int64_t t = 0; t < m; t += LANES) {
        const double *const px[4] = FOUR(tx, 3), *const pl[4] = FOUR(lap, nout*n), *const pd[4] = FOUR(lapd, kind == DN ? n : 0);
        double *const po[4] = FOUR(out, 2*nout);
        v4 x[3];
        pair u[3];
        columns(3, px, x);
        UNROLL for (int k = 0; k < 3; k++) u[k] = (pair){ALL(0), ALL(0)};
        for (int64_t j = 0; j < n; j++) {
            const v4 c[2] = {ALL(sigma[2*j]), ALL(sigma[2*j + 1])}, w = ALL(sw[j]);
            const v4 d[3] = {x[0] - sx[3*j], x[1] - sx[3*j + 1], x[2] - sx[3*j + 2]};
            v4 l[4], s[3] = {w, w, w};
            const double *const p[4] = {pl[0] + nout*j, pl[1] + nout*j, pl[2] + nout*j, pl[3] + nout*j};
            columns(nout, p, l);
            if (kind == DN) { const double *const e[4] = {pd[0] + j, pd[1] + j, pd[2] + j, pd[3] + j}; columns(1, e, l + 3); }
            if (kind == D || kind == DN) UNROLL for (int k = 0; k < 3; k++) s[k] = w*sn[3*j + k];
            const parts o = source_at(kind, real, deg, 1, q, d, s, w, l);
            if (nout == 1) { const pair a = times(o.A, c); u[0].re += a.re; u[0].im += a.im; continue; }
            const pair a = times(o.f0, c), b = times(o.B, c);
            UNROLL for (int k = 0; k < 3; k++) { more(u + k, a, l[k]); more(u + k, b, d[k]); }
            if (kind == DN) { const pair e = times(o.A, c); UNROLL for (int k = 0; k < 3; k++) more(u + k, e, s[k]); }
        }
        put(nout, u, po);
    }
}
#define SPLIT_APPLY(name, kind) \
int name(int64_t m, const double *tx, int64_t n, const double *sx, const double *sn, const double *sw, const double *zk, \
         double *factors, const double *lap, const double *lapd, const double *sigma, double *out) \
{ \
    phase q; \
    if (m <= 0) return 0; \
    if (phase_setup(kind, zk, farthest(m, 0, tx, sx) + farthest(n, 0, sx, sx), factors, &q)) return 1; \
    BY_DEGREE(split_apply, kind, &q, m, tx, n, sx, sn, sw, lap, lapd, sigma, out) \
    return 0; \
}
/* The layer potentials times 4 pi at tx(3,m) of the density sigma(n), from Laplace rows lap(nout,n,m) times 4 pi and for the
 * DLPn those of the DLP, lapd(n,m): nodes sx, unit normals sn and weights sw. */
SPLIT_APPLY(lp4_helm3dslp_split_apply, S)
SPLIT_APPLY(lp4_helm3ddlp_split_apply, D)
SPLIT_APPLY(lp4_helm3dslpn_split_apply, SN)
SPLIT_APPLY(lp4_helm3ddlpn_split_apply, DN)

/* The kernel itself, u(k) for the source s of weight w and weighted normal n. */
INLINE void entries(const int kind, const int real, const int deg, const int rows, const phase *q, const v4 *x, const double *s,
                    const double *n, double w, const v4 *l, pair *u)
{
    const v4 d[3] = {x[0] - s[0], x[1] - s[1], x[2] - s[2]}, nv[3] = {ALL(n[0]), ALL(n[1]), ALL(n[2])};
    const parts o = source_at(kind, real, deg, rows, q, d, nv, ALL(w), l);
    if (kind <= D) { u[0] = o.A; return; }
    UNROLL for (int k = 0; k < 3; k++) {
        u[k] = (pair){o.B.re*d[k], o.B.im*d[k]};
        if (rows) more(u + k, o.f0, l[k]);
        if (kind == DN) more(u + k, o.A, nv[k]);
    }
}
static const double over_4pi = 0.079577471545947667884;

INLINE void split(const int kind, const int real, const int deg, const phase *q, int64_t m, const double *tx, int64_t n,
                  const double *sx, const double *sn, const double *sw, const double *lap, double *out)
{
    const int nout = by_kind(kind), nlap = kind == DN ? 4 : nout;
    for (int64_t j = 0; j < n; j++) {
        const double w = sw[j]*over_4pi, normal = kind == D || kind == DN, s[3] = {normal ? w*sn[3*j] : 0, normal ? w*sn[3*j + 1] : 0, normal ? w*sn[3*j + 2] : 0};
        for (int64_t t = 0; t < m; t += LANES) {
            const double *const px[4] = FOUR(tx, 3), *const pl[4] = FOUR(lap + nlap*m*j, nlap);
            double *const po[4] = FOUR(out + 2*nout*m*j, 2*nout);
            v4 x[3], l[4];
            pair u[3];
            columns(3, px, x);
            columns(nlap, pl, l);
            entries(kind, real, deg, 1, q, x, sx + 3*j, s, w, l, u);
            put(nout, u, po);
        }
    }
}
#define SPLIT(name, kind) \
int name(int64_t m, const double *tx, int64_t n, const double *sx, const double *sn, const double *sw, const double *zk, \
         double *factors, const double *lap, double *out) \
{ \
    phase q; \
    if (m <= 0) return 0; \
    if (phase_setup(kind, zk, farthest(m, 0, tx, sx) + farthest(n, 0, sx, sx), factors, &q)) return 1; \
    BY_DEGREE(split, kind, &q, m, tx, n, sx, sn, sw, lap, out) \
    return 0; \
}
/* The Helmholtz matrix out(nout*m,n), complex, from the Laplace one, lap(nout*m,n), for the DLPn lap(4*m,n) with the DLP after
 * x, y and z. */
SPLIT(lp4_helm3dslp_split, S)
SPLIT(lp4_helm3ddlp_split, D)
SPLIT(lp4_helm3dslpn_split, SN)
SPLIT(lp4_helm3ddlpn_split, DN)

INLINE void paired_matrix(const int kind, const int real, const int deg, const phase *q, int64_t m, const double *tx, const double *sx,
                          const double *sn, const double *sw, const int *pair_a, const int *pair_b, int neven, int nodd, double *K)
{
    const int nout = by_kind(kind), normal = kind == D || kind == DN;
    for (int j = 0; j < neven; j++) {
        const int both = j < nodd, at[2] = {pair_a[j] - 1, pair_b[j] - 1};
        double n[2][3] = {{0}}, w[2] = {0};
        for (int i = 0; i < 1 + both; i++) {
            if (normal) for (int k = 0; k < 3; k++) n[i][k] = over_4pi*sn[3*at[i] + k];
            else w[i] = over_4pi*sw[at[i]];
        }
        for (int64_t t = 0; t < m; t += LANES) {
            const double *const px[4] = FOUR(tx, 3);
            double *const pe[4] = FOUR(K + 2*nout*m*j, 2*nout);
            v4 x[3];
            pair u[3];
            columns(3, px, x);
            entries(kind, real, deg, 0, q, x, sx + 3*at[0], n[0], w[0], 0, u);
            if (both) {
                double *const po[4] = FOUR(K + 2*nout*m*(neven + j), 2*nout);
                pair v[3], o[3];
                entries(kind, real, deg, 0, q, x, sx + 3*at[1], n[1], w[1], 0, v);
                UNROLL for (int k = 0; k < nout; k++) {
                    o[k] = (pair){u[k].re - v[k].re, u[k].im - v[k].im};
                    u[k] = (pair){u[k].re + v[k].re, u[k].im + v[k].im};
                }
                put(nout, o, po);
            }
            put(nout, u, pe);
        }
    }
}
#define PAIRED(name, kind) \
int name(int64_t m, const double *tx, int64_t n, const double *sx, const double *sn, const double *sw, const double *zk, \
         double *factors, const int *pair_a, const int *pair_b, int neven, int nodd, double *K) \
{ \
    const double zero[3] = {0}; \
    phase q; \
    if (m <= 0) return 0; \
    if (phase_setup(kind, zk, farthest(m, 0, tx, zero) + farthest(n, 0, sx, zero), factors, &q)) return 1; \
    BY_DEGREE(paired_matrix, kind, &q, m, tx, sx, sn, sw, pair_a, pair_b, neven, nodd, K) \
    return 0; \
}
/* The columns of lp16_helm3d*_paired_matrix_r64, sums and differences of the sources pair_a and pair_b, with the direct sums'
 * factors: sn(3,n) the weighted normals of the DLP and DLPn, sw(n) the weights of the others. */
PAIRED(lp4_helm3dslp_paired_matrix, S)
PAIRED(lp4_helm3ddlp_paired_matrix, D)
PAIRED(lp4_helm3dslpn_paired_matrix, SN)
PAIRED(lp4_helm3ddlpn_paired_matrix, DN)
