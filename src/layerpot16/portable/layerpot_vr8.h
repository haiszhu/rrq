/* Direct sums and paired matrix columns of the Laplace, Stokes and Helmholtz
 * layers for the short rules of RRQ8, FP64: the order-8 counterparts of the
 * lp16_*_direct_r64 and lp16_*_paired_matrix_r64 routines, with their
 * arguments. The Laplace and Helmholtz kernels carry the factor 1/(4 pi), the
 * Stokes kernels 1/(8 pi) or 3/(4 pi) for unit viscosity. No target may sit on a
 * source. Vectors hold LANES doubles, two or what the platform's file asks for:
 * as many sources of a sum, or the two nodes of a pair of columns for each of
 * EACH targets. */
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef LANES
#define LANES 2
#endif
enum { EACH = LANES/2 };
typedef double pair __attribute__((vector_size(8*LANES)));
#define INLINE static inline __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))
enum { DLP = 1, SLPN = 2, SLP = 3, DLPN = 4, DLPNN = 5, HELM_DLP = 6, HELM_SLP = 7, HELM_SLPN = 8, HELM_DLPN = 9, STO_DLP = 10, STO_SLP = 11, STO_SLPN = 12, STO_DLPN = 13 };
static const double pi4 = 0.079577471545947667884;

INLINE pair both(double a) { return a - (pair){0}; }
INLINE pair load(const double *x) { pair v; memcpy(&v, x, sizeof v); return v; }
INLINE void store(double *x, pair v) { memcpy(x, &v, sizeof v); }
INLINE pair root(pair a)
{
#ifdef __aarch64__
    pair r;
    __asm__("fsqrt %0.2d, %1.2d" : "=w"(r) : "w"(a));
    return r;
#elif LANES == 4
    return _mm256_sqrt_pd(a);
#else
    return (pair){sqrt(a[0]), sqrt(a[1])};
#endif
}
INLINE double total(pair a)
{
    double s = a[0] + a[1];
    for (int l = 2; l < LANES; l += 2) s += a[l] + a[l + 1];
    return s;
}
/* a/r^p for p = 1, 3 or 5, and top/r^5 with top/r^2 in i2. A file for vectors of
 * four has an inverse_root, for the distances of points in_range. */
INLINE pair over(pair a, pair r2, int p)
{
#if LANES == 4
    const pair y = inverse_root(r2), y2 = y*y;
    return p == 1 ? a*y : p == 3 ? (a*y)*y2 : (a*y)*(y2*y2);
#else
    const pair r = root(r2);
    return a/(p == 1 ? r : p == 3 ? r2*r : r2*r2*r);
#endif
}
INLINE pair over5(double top, pair r2, pair *i2)
{
#if LANES == 4
    const pair y = inverse_root(r2), y2 = y*y;
    *i2 = top*y2;
    return *i2*(y2*y);
#else
    const pair r = root(r2), i5 = top/(r2*r2*r);
    *i2 = i5*(r2*r);
    return i5;
#endif
}
#if LANES != 4
#define in_range(m, tx, n, sx) 1
#endif
/* a and b for each target, and coordinate c of the EACH targets x for both */
INLINE pair couple(double a, double b) { pair v; for (int l = 0; l < LANES; ++l) v[l] = l & 1 ? b : a; return v; }
INLINE pair targets(const double *x, int c) { pair v; for (int l = 0; l < LANES; ++l) v[l] = x[3*(l/2) + c]; return v; }

/* Values of a kernel at a target for one source. The Stokes tensors have the
 * six components xx,xy,xz,yy,yz,zz, as the Hessian of the Laplace double layer,
 * the traction of the double layer nine. The
 * Helmholtz kernels have pairs of real and imaginary parts. */
INLINE int helmholtz(int ikernel) { return ikernel >= HELM_DLP && ikernel <= HELM_DLPN; }
INLINE int outputs(int ikernel)
{
    if (helmholtz(ikernel)) return ikernel == HELM_SLPN || ikernel == HELM_DLPN ? 6 : 2;
    return ikernel == STO_DLPN ? 9 : ikernel >= STO_DLP || ikernel == DLPNN ? 6 : ikernel == SLPN || ikernel == DLPN ? 3 : 1;
}
INLINE int double_layer(int ikernel)
{
    return ikernel == DLP || ikernel == DLPN || ikernel == DLPNN || ikernel == HELM_DLP || ikernel == HELM_DLPN || ikernel == STO_DLP || ikernel == STO_DLPN;
}

/* d = target - source. n is the weighted normal, w the weight: the double
 * layers use only n, the single layers only w. */
INLINE void kernel(int ikernel, const pair d[3], const pair n[3], pair w, pair *out)
{
    const pair r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
    if (ikernel == SLP) { out[0] = over(w, r2, 1); return; }
    if (ikernel == SLPN) {
        const pair q = over(w, r2, 3);
        for (int k = 0; k < 3; ++k) out[k] = -q*d[k];
        return;
    }
    const pair dot = d[0]*n[0] + d[1]*n[1] + d[2]*n[2];
    if (ikernel == DLP) { out[0] = over(dot, r2, 3); return; }
    pair i2;
    const pair i5 = over5(1, r2, &i2), i3 = i5*r2, q = 3*dot*i5;
    if (ikernel == DLPN) {
        for (int k = 0; k < 3; ++k) out[k] = i3*n[k] - q*d[k];
        return;
    }
    /* p d' + d p' - q I, traceless */
    const pair c = 2.5*q*i2, e = 3*i5;
    const pair p0 = c*d[0] - e*n[0], p1 = c*d[1] - e*n[1], p2 = c*d[2] - e*n[2];
    out[0] = 2*p0*d[0] - q; out[1] = p0*d[1] + d[0]*p1; out[2] = p0*d[2] + d[0]*p2;
    out[3] = 2*p1*d[1] - q; out[4] = p1*d[2] + d[1]*p2; out[5] = -(out[0] + out[3]);
}

/* The Stokes tensors K(i,j) of a unit force j, with the target normal a. */
INLINE void stokes_tensor(int ikernel, const pair d[3], const pair n[3], pair w, const pair a[3], pair *out)
{
    const pair r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
    if (ikernel != STO_DLPN) {
        pair q, p = both(0);
        if (ikernel == STO_SLP) { q = over(0.5*w, r2, 3); p = q*r2; }
        else {
            const pair *v = ikernel == STO_DLP ? n : a;
            const pair dot = d[0]*v[0] + d[1]*v[1] + d[2]*v[2];
            q = over(ikernel == STO_DLP ? 3*dot : -3*w*dot, r2, 5);
        }
        const pair q0 = q*d[0], q1 = q*d[1], q2 = q*d[2];
        out[0] = q0*d[0] + p; out[1] = q0*d[1]; out[2] = q0*d[2];
        out[3] = q1*d[1] + p; out[4] = q1*d[2]; out[5] = q2*d[2] + p;
        return;
    }
    pair i2;
    const pair i5 = over5(1, r2, &i2), i3 = i5*r2, da = d[0]*a[0] + d[1]*a[1] + d[2]*a[2], dn = d[0]*n[0] + d[1]*n[1] + d[2]*n[2];
    const pair an = a[0]*n[0] + a[1]*n[1] + a[2]*n[2], q = 3*i5, qa = q*da, qn = q*dn, m = qa*dn, c = q*an - 10*m*i2;
    for (int i = 0; i < 3; ++i) {
        const pair g = 2*i3*a[i], h = c*d[i] + qa*n[i], e = qn*d[i];
        for (int j = 0; j < 3; ++j) out[i + 3*j] = g*n[j] + h*d[j] + e*a[j] + (i == j ? m : both(0));
    }
}

/* ---- Laplace ---- */

/* Sources in blocks of LANES, block(LANES,6): x, y, z, then the normal times the
 * weight for a double layer or the weight for a single layer, all times the
 * density and 1/(4 pi). */
enum { BLOCK = 6*LANES };
INLINE void put_block(double *block, const pair x[3], const pair n[3], pair w, int normals)
{
    for (int c = 0; c < 3; ++c) store(block + LANES*c, x[c]);
    if (!normals) { store(block + 3*LANES, w); return; }
    for (int c = 0; c < 3; ++c) store(block + LANES*(3 + c), w*n[c]);
}

/* The K components of LANES consecutive points, the last of the left ones
 * repeated, and as many weights, with zeros */
INLINE void points(int K, const double *x, int left, pair *v)
{
    for (int c = 0; c < K; ++c) {
        v[c] = both(0);
        for (int l = 0; l < LANES; ++l) v[c][l] = x[K*(l < left ? l : left - 1) + c];
    }
}
INLINE pair weights(const double *w, int left)
{
    pair v = both(0);
    if (left >= LANES) return load(w);
    for (int l = 0; l < left; ++l) v[l] = w[l];
    return v;
}

/* Blocks of the n nodes sx(3,n), sn(3,n), sw(n) with density rho(n). An
 * incomplete block gets duplicates of weight zero. */
INLINE void sources(int ikernel, int n, const double *sx, const double *sn, const double *sw, const double *rho, double *block)
{
    for (int k = 0; k < n; k += LANES) {
        pair x[3], v[3];
        points(3, sx + 3*k, n - k, x);
        points(3, sn + 3*k, n - k, v);
        put_block(block + BLOCK*(k/LANES), x, v, pi4*(weights(sw + k, n - k)*weights(rho + k, n - k)), double_layer(ikernel));
    }
}

/* The kernel at the targets t from the sources of a block. a
 * is the target normal of a Stokes traction. */
INLINE void at_block(int ikernel, const pair t[3], const pair a[3], const double *s, pair *out)
{
    const pair d[3] = {t[0] - load(s), t[1] - load(s + LANES), t[2] - load(s + 2*LANES)};
    const pair n[3] = {load(s + 3*LANES), load(s + 4*LANES), load(s + 5*LANES)};
    if (ikernel >= STO_DLP) stokes_tensor(ikernel, d, n, n[0], a, out);
    else kernel(ikernel, d, n, n[0], out);
}

/* pot(K,T) of n blocks of sources at the T targets tx. */
INLINE void direct(int ikernel, int T, const double *tx, int n, const double *block, double *pot)
{
    const int K = outputs(ikernel);
    pair sum[4][6], t[4][3];
    for (int j = 0; j < T; ++j) {
        for (int c = 0; c < K; ++c) sum[j][c] = both(0);
        for (int c = 0; c < 3; ++c) t[j][c] = both(tx[3*j + c]);
    }
    for (const double *s = block; s < block + BLOCK*n; s += BLOCK) {
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j) {
            pair out[6];
            at_block(ikernel, t[j], 0, s, out);
            for (int c = 0; c < K; ++c) sum[j][c] += out[c];
        }
    }
    for (int j = 0; j < T; ++j)
        for (int c = 0; c < K; ++c) pot[K*j + c] = total(sum[j][c]);
}

/* pot(K,m) of the n sources sx(3,n), snx(3,n), sw(n) with density sigma(n) */
INLINE int laplace(int ikernel, int T, int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw,
                    const double *sigma, double *pot)
{
    if (!in_range(m, tx, n, sx)) return 1;
    const int K = outputs(ikernel), blocks = (int)((n + LANES - 1)/LANES);
    double block[BLOCK*blocks];
    int64_t i = 0;
    sources(ikernel, (int)n, sx, snx, sw, sigma, block);
    for (; i + T <= m; i += T) direct(ikernel, T, tx + 3*i, blocks, block, pot + K*i);
    for (; i < m; ++i) direct(ikernel, 1, tx + 3*i, blocks, block, pot + K*i);
    return 0;
}
int lp8_lap3ddlp_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *sigma, double *ud)
{
    return laplace(DLP, 4, m, tx, n, sx, snx, sw, sigma, ud);
}
int lp8_lap3dslp_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, const double *sigma, double *us)
{
    return laplace(SLP, 4, m, tx, n, sx, sx, sw, sigma, us);
}
int lp8_lap3dslpn_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, const double *sigma, double *gs)
{
    return laplace(SLPN, 4, m, tx, n, sx, sx, sw, sigma, gs);
}
int lp8_lap3ddlpn_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *sigma, double *gd)
{
    return laplace(DLPN, 2, m, tx, n, sx, snx, sw, sigma, gd);
}
int lp8_lap3ddlpnn_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *sigma, double *hd)
{
    return laplace(DLPNN, 2, m, tx, n, sx, snx, sw, sigma, hd);
}

/* ---- Paired matrix columns ----
 *
 * The columns of the nodes a = pair_a(1:neven) and b = pair_b(1:nodd), which a
 * reflection of the rule exchanges, as sums a+b in the first neven columns of
 * mat(K*m,neven+nodd) and differences a-b in the last nodd. The nodes on the
 * axis, a past nodd, have only a sum. */
enum { TARGETS = 4 };
INLINE void pair_nodes(int k, int nodd, const double *sx, const double *snx, const double *sw, const int32_t *pair_a, const int32_t *pair_b,
                       pair x[3], pair v[3], pair *w)
{
    const int64_t a = pair_a[k] - 1, b = k < nodd ? pair_b[k] - 1 : a;
    for (int c = 0; c < 3; ++c) {
        x[c] = couple(sx[3*a + c], sx[3*b + c]);
        v[c] = couple(snx[3*a + c], snx[3*b + c]);
    }
    *w = couple(sw[a], k < nodd ? sw[b] : 0);
}
/* The K values of T vectors of targets for one pair, rows j*K on */
INLINE void put_pair(int K, int T, pair out[][9], double *sum, double *diff)
{
#if LANES == 4
#define PART(a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
#define HALF(p, a, i) do { const __typeof__(PART(a, a, 0, 1)) h_ = PART(a, a, i, (i) + 1); memcpy(p, &h_, sizeof h_); } while (0)
    /* two targets in a vector: two of their rows at a time, or a row of four targets */
    if (K == 1) {
#pragma GCC unroll 2
        for (int j = 0; j < T; j += 2) {
            const int next = j + 1 < T ? j + 1 : j;
            const pair a = PART(out[j][0], out[next][0], 0, 2, 4, 6), b = PART(out[j][0], out[next][0], 1, 3, 5, 7), s = a + b, d = a - b;
            if (next > j) store(sum + 2*j, s); else HALF(sum + 2*j, s, 0);
            if (!diff) continue;
            if (next > j) store(diff + 2*j, d); else HALF(diff + 2*j, d, 0);
        }
        return;
    }
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j, sum += 2*K, diff += diff ? 2*K : 0) {
#pragma GCC unroll 4
        for (int c = 0; c + 1 < K; c += 2) {
            const pair a = PART(out[j][c], out[j][c + 1], 0, 4, 2, 6), b = PART(out[j][c], out[j][c + 1], 1, 5, 3, 7), s = a + b, d = a - b;
            HALF(sum + c, s, 0); HALF(sum + K + c, s, 2);
            if (diff) { HALF(diff + c, d, 0); HALF(diff + K + c, d, 2); }
        }
        if (K%2 == 0) continue;
        const pair g = out[j][K - 1];
        sum[K - 1] = g[0] + g[1]; sum[2*K - 1] = g[2] + g[3];
        if (diff) { diff[K - 1] = g[0] - g[1]; diff[2*K - 1] = g[2] - g[3]; }
    }
#undef HALF
#undef PART
#else
    pair g[TARGETS*9 + 1];
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j)
#pragma GCC unroll 9
        for (int c = 0; c < K; ++c) g[K*j + c] = out[j][c];
    g[K*T] = both(0);
#pragma GCC unroll 18
    for (int c = 0; c + 1 < K*T; c += 2) {
        const pair a = __builtin_shufflevector(g[c], g[c + 1], 0, 2), b = __builtin_shufflevector(g[c], g[c + 1], 1, 3);
        store(sum + c, a + b);
        if (diff) store(diff + c, a - b);
    }
    if (K*T%2) {
        sum[K*T - 1] = g[K*T - 1][0] + g[K*T - 1][1];
        if (diff) diff[K*T - 1] = g[K*T - 1][0] - g[K*T - 1][1];
    }
#endif
}
/* The rows of the last target of an incomplete vector */
#define LAST(K, i, m, call) do { \
    double s_[EACH*9], d_[EACH*9]; \
    if (EACH*(i) >= (m)) break; \
    call; \
    memcpy(sum + (K)*EACH*(i), s_, (K)*sizeof *s_); \
    if (diff) memcpy(diff + (K)*EACH*(i), d_, (K)*sizeof *d_); \
} while (0)
INLINE void pair_targets(int ikernel, int T, const pair (*t)[3], const pair (*a)[3], const double *block, double *sum, double *diff)
{
    pair out[TARGETS][9];
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) at_block(ikernel, t[j], a[j], block, out[j]);
    put_pair(outputs(ikernel), T, out, sum, diff);
}
INLINE int paired_matrix(int ikernel, int64_t m, const double *tx, const double *tnx, const double *sx, const double *snx, const double *sw,
                          const int32_t *pair_a, const int32_t *pair_b, int neven, int nodd, double *mat)
{
    if (!in_range(m, tx, 1, sx)) return 1;
    enum { BATCH = 256 };
    const int K = outputs(ikernel);
    const int64_t nrow = K*m;
    pair t[BATCH/EACH][3], b[BATCH/EACH][3];   /* each target twice, and its normal */
    const pair (*tc)[3] = (const pair (*)[3])t, (*bc)[3] = (const pair (*)[3])(tnx ? b : t);
    for (int64_t j0 = 0; j0 < m; j0 += BATCH) {
        const int n = m - j0 < BATCH ? (int)(m - j0) : BATCH;
        for (int j = 0; j < (n + EACH - 1)/EACH; ++j)
            for (int l = 0; l < LANES; ++l) {
                const int64_t id = j0 + (EACH*j + l/2 < n ? EACH*j + l/2 : n - 1);
                for (int c = 0; c < 3; ++c) {
                    t[j][c][l] = tx[3*id + c];
                    if (tnx) b[j][c][l] = tnx[3*id + c];
                }
            }
        for (int k = 0; k < neven; ++k) {
            pair x[3], v[3], w;
            double block[BLOCK];
            pair_nodes(k, nodd, sx, snx, sw, pair_a, pair_b, x, v, &w);
            put_block(block, x, v, pi4*w, double_layer(ikernel));
            double *sum = mat + nrow*k + K*j0, *diff = k < nodd ? mat + nrow*(neven + k) + K*j0 : 0;
            int i = 0;
            for (; i + TARGETS <= n/EACH; i += TARGETS)
                pair_targets(ikernel, TARGETS, tc + i, bc + i, block, sum + K*EACH*i, diff ? diff + K*EACH*i : 0);
            for (; i < n/EACH; ++i) pair_targets(ikernel, 1, tc + i, bc + i, block, sum + K*EACH*i, diff ? diff + K*EACH*i : 0);
            LAST(K, i, n, pair_targets(ikernel, 1, tc + i, bc + i, block, s_, d_));
        }
    }
    return 0;
}
#define PAIRS const int32_t *pair_a, const int32_t *pair_b, int neven, int nodd, double *mat
int lp8_lap3ddlp_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(DLP, m, tx, 0, sx, snx, sw, pair_a, pair_b, neven, nodd, mat);
}
int lp8_lap3dslp_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(SLP, m, tx, 0, sx, sx, sw, pair_a, pair_b, neven, nodd, mat);
}
int lp8_lap3dslpn_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(SLPN, m, tx, 0, sx, sx, sw, pair_a, pair_b, neven, nodd, mat);
}
int lp8_lap3ddlpn_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(DLPN, m, tx, 0, sx, snx, sw, pair_a, pair_b, neven, nodd, mat);
}
int lp8_lap3ddlpnn_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(DLPNN, m, tx, 0, sx, snx, sw, pair_a, pair_b, neven, nodd, mat);
}

/* ---- Stokes ---- */

/* The Stokes kernels for a vector density. The blocks hold x, then f times the
 * weight and the kernel's factor for a single layer, block(LANES,6), or f and the
 * normal times both, block(LANES,9). Those of the DLPn hold x and the tensor of
 * stress_direct. */
INLINE int stokes_block(int ikernel) { return (double_layer(ikernel) ? 9 : 6)*LANES; }
INLINE double stokes_factor(int ikernel)
{
    return pi4*(ikernel == STO_SLP ? 0.5 : ikernel == STO_SLPN ? -3 : ikernel == STO_DLP ? 3 : 1.2);
}
INLINE void put_stokes_block(int ikernel, double *block, const pair x[3], const pair f[3], const pair n[3], pair w)
{
    const int normals = double_layer(ikernel);
    if (ikernel == STO_DLPN) {
        const pair g[3] = {w*f[0], w*f[1], w*f[2]};
        for (int c = 0; c < 3; ++c) store(block + LANES*c, x[c]);
        store(block + 3*LANES, 2*g[0]*n[0]);
        store(block + 4*LANES, g[0]*n[1] + g[1]*n[0]);
        store(block + 5*LANES, g[0]*n[2] + g[2]*n[0]);
        store(block + 6*LANES, 2*g[1]*n[1]);
        store(block + 7*LANES, g[1]*n[2] + g[2]*n[1]);
        store(block + 8*LANES, 2*g[2]*n[2]);
        return;
    }
    for (int c = 0; c < 3; ++c) {
        store(block + LANES*c, x[c]);
        store(block + LANES*(3 + c), normals ? f[c] : w*f[c]);
        if (normals) store(block + LANES*(6 + c), w*n[c]);
    }
}

/* sources for a vector density rho(3,n) */
INLINE void stokes_sources(int ikernel, int n, const double *sx, const double *sn, const double *sw, const double *rho, double *block)
{
    for (int k = 0; k < n; k += LANES) {
        pair x[3], v[3], f[3];
        points(3, sx + 3*k, n - k, x);
        points(3, sn + 3*k, n - k, v);
        points(3, rho + 3*k, n - k, f);
        put_stokes_block(ikernel, block + stokes_block(ikernel)*(k/LANES), x, f, v, stokes_factor(ikernel)*weights(sw + k, n - k));
    }
}

INLINE void stokes_direct(int ikernel, int T, const double *tx, const double *tnx, int n, const double *block, double *pot)
{
    pair sum[4][3], t[4][3], a[4][3];
    for (int j = 0; j < T; ++j)
        for (int c = 0; c < 3; ++c) {
            sum[j][c] = both(0);
            t[j][c] = both(tx[3*j + c]);
            if (ikernel == STO_SLPN) a[j][c] = both(tnx[3*j + c]);
        }
    for (int k = 0; k < n; ++k, block += stokes_block(ikernel)) {
        const pair x[3] = {load(block), load(block + LANES), load(block + 2*LANES)};
        const pair f[3] = {load(block + 3*LANES), load(block + 4*LANES), load(block + 5*LANES)};
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j) {
            const pair d[3] = {t[j][0] - x[0], t[j][1] - x[1], t[j][2] - x[2]};
            const pair r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2], df = d[0]*f[0] + d[1]*f[1] + d[2]*f[2];
            if (ikernel == STO_SLP) {
                const pair i3 = over(both(1), r2, 3), i1 = i3*r2, q = df*i3;
                for (int c = 0; c < 3; ++c) sum[j][c] += i1*f[c] + q*d[c];
                continue;
            }
            pair v[3];
            for (int c = 0; c < 3; ++c) v[c] = ikernel == STO_DLP ? load(block + LANES*(6 + c)) : a[j][c];
            const pair q = over(df*(d[0]*v[0] + d[1]*v[1] + d[2]*v[2]), r2, 5);
            for (int c = 0; c < 3; ++c) sum[j][c] += q*d[c];
        }
    }
    for (int j = 0; j < T; ++j)
        for (int c = 0; c < 3; ++c) pot[3*j + c] = total(sum[j][c]);
}

/* The traction of the double layer from its stress tensor. The blocks hold x
 * and the six different entries of M = (6/5) (f n' + n f') times the weight. With
 * v = M d the tensor is tr(M) I/r^3 (5/6) + d w' + w d', w = 5/2 (v - 5/2 (d.v) d/r^2)/r^5. */
INLINE void stress_direct(int T, const double *tx, const double *tnx, int n, const double *block, double *pot)
{
    pair g[2], sum[2][6], t[2][3];
    for (int j = 0; j < T; ++j) {
        g[j] = both(0);
        for (int c = 0; c < 6; ++c) sum[j][c] = both(0);
        for (int c = 0; c < 3; ++c) t[j][c] = both(tx[3*j + c]);
    }
    for (int k = 0; k < n; ++k, block += 9*LANES) {
        const pair x[3] = {load(block), load(block + LANES), load(block + 2*LANES)};
        const pair xx = load(block + 3*LANES), xy = load(block + 4*LANES), xz = load(block + 5*LANES);
        const pair yy = load(block + 6*LANES), yz = load(block + 7*LANES), zz = load(block + 8*LANES);
        const pair trace = xx + yy + zz;
#pragma GCC unroll 2
        for (int j = 0; j < T; ++j) {
            const pair d[3] = {t[j][0] - x[0], t[j][1] - x[1], t[j][2] - x[2]};
            pair i2;
            const pair r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2], q = over5(2.5, r2, &i2);
            const pair v[3] = {xx*d[0] + xy*d[1] + xz*d[2], xy*d[0] + yy*d[1] + yz*d[2], xz*d[0] + yz*d[1] + zz*d[2]};
            const pair c = (d[0]*v[0] + d[1]*v[1] + d[2]*v[2])*i2;
            const pair w[3] = {v[0] - c*d[0], v[1] - c*d[1], v[2] - c*d[2]}, e[3] = {q*d[0], q*d[1], q*d[2]};
            pair *s = sum[j];
            g[j] += trace*(q*r2);
            s[0] += e[0]*w[0]; s[1] = s[1] + e[0]*w[1] + e[1]*w[0]; s[2] = s[2] + e[0]*w[2] + e[2]*w[0];
            s[3] += e[1]*w[1]; s[4] = s[4] + e[1]*w[2] + e[2]*w[1]; s[5] += e[2]*w[2];
        }
    }
    for (int j = 0; j < T; ++j) {
        const double *a = tnx + 3*j;
        double s[6], *u = pot + 3*j;
        const double h = total(g[j])/6;
        for (int c = 0; c < 6; ++c) s[c] = total(sum[j][c]);
        u[0] = 2*(h + s[0])*a[0] + s[1]*a[1] + s[2]*a[2];
        u[1] = s[1]*a[0] + 2*(h + s[3])*a[1] + s[4]*a[2];
        u[2] = s[2]*a[0] + s[4]*a[1] + 2*(h + s[5])*a[2];
    }
}

INLINE int stokes(int ikernel, int64_t m, const double *tx, const double *tnx, int64_t n, const double *sx, const double *snx, const double *sw,
                   const double *sigma, double *pot)
{
    if (!in_range(m, tx, n, sx)) return 1;
    const int blocks = (int)((n + LANES - 1)/LANES);
    double block[stokes_block(ikernel)*blocks];
    int64_t i = 0;
    stokes_sources(ikernel, (int)n, sx, snx, sw, sigma, block);
    if (ikernel == STO_DLPN) {
        for (; i + 2 <= m; i += 2) stress_direct(2, tx + 3*i, tnx + 3*i, blocks, block, pot + 3*i);
        if (i < m) stress_direct(1, tx + 3*i, tnx + 3*i, blocks, block, pot + 3*i);
        return 0;
    }
    for (; i + 4 <= m; i += 4) stokes_direct(ikernel, 4, tx + 3*i, tnx + 3*i, blocks, block, pot + 3*i);
    for (; i < m; ++i) stokes_direct(ikernel, 1, tx + 3*i, tnx + 3*i, blocks, block, pot + 3*i);
    return 0;
}
int lp8_sto3ddlp_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *sigma, double *ud)
{
    return stokes(STO_DLP, m, tx, tx, n, sx, snx, sw, sigma, ud);
}
int lp8_sto3dslp_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, const double *sigma, double *us)
{
    return stokes(STO_SLP, m, tx, tx, n, sx, sx, sw, sigma, us);
}
int lp8_sto3dslpn_direct(int64_t m, const double *tx, const double *tnx, int64_t n, const double *sx, const double *sw, const double *sigma, double *usn)
{
    return stokes(STO_SLPN, m, tx, tnx, n, sx, sx, sw, sigma, usn);
}
int lp8_sto3ddlpn_direct(int64_t m, const double *tx, const double *tnx, int64_t n, const double *sx, const double *snx, const double *sw, const double *sigma, double *udn)
{
    return stokes(STO_DLPN, m, tx, tnx, n, sx, snx, sw, sigma, udn);
}
/* Six rows per target, xx, xy, xz, yy, yz, zz, or for the double layer's
 * traction nine, the 3x3 tensor by columns, as from lp16. */
int lp8_sto3ddlp_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(STO_DLP, m, tx, 0, sx, snx, sw, pair_a, pair_b, neven, nodd, mat);
}
int lp8_sto3dslp_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(STO_SLP, m, tx, 0, sx, sx, sw, pair_a, pair_b, neven, nodd, mat);
}
int lp8_sto3dslpn_paired_matrix(int64_t m, const double *tx, const double *tnx, int64_t n, const double *sx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(STO_SLPN, m, tx, tnx, sx, sx, sw, pair_a, pair_b, neven, nodd, mat);
}
int lp8_sto3ddlpn_paired_matrix(int64_t m, const double *tx, const double *tnx, int64_t n, const double *sx, const double *snx, const double *sw, PAIRS)
{
    (void)n;
    return paired_matrix(STO_DLPN, m, tx, tnx, sx, snx, sw, pair_a, pair_b, neven, nodd, mat);
}

/* ---- Helmholtz sums of e^(ikr)/(4 pi r). ----
 *
 * For real k a kernel is its Laplace kernel times a smooth factor plus i times
 * a smooth kernel, see helm3d_close_vr8.c. Both have polynomials in r^2. In a matrix
 * the mid rule takes the first and the nodes of the patch the second.
 *
 * For complex k these parts grow like e^(|Im k| r) and cancel, so the rule sums
 * the kernel as it is, as for real k where a target is many waves away. With r0
 * the distance of the target to the center of the sources, |r-r0| is at most the
 * distance of a source to the center: one polynomial in r-r0 gives e^(ik(r-r0)),
 * and e^(ik r0) multiplies the sums. */
enum { TERMS = 32, FACTORS = 4, CACHE = 8 };
#define WAVES 6.0   /* the most of |k| times the radius of a patch */
int lp8_helm3d_factors(int ikernel, const double *k, double longest, int *degree, double *scale, double *c);
int lp8_helm3d_phase(const double *k, double radius, double *c);

/* The factors for distances up to longest: cos(kr) or f, sin(kr)/r or q, then
 * for the DLPn k^2 cos(kr) and h, in powers of scale*r^2-1. */
typedef struct {
    int ikernel, degree[FACTORS];
    double k, longest, scale;
    pair c[TERMS][FACTORS];
} factors;

typedef struct { double x[3], radius; } ball;

/* The center of n blocks of sources, stride doubles apart, and the longest
 * distance from it */
static ball source_ball(int n, const double *block, int stride)
{
    ball q;
    double far2 = 0;
    for (int c = 0; c < 3; ++c) {
        pair s = both(0);
        for (int j = 0; j < n; ++j) s += load(block + stride*j + LANES*c);
        q.x[c] = total(s)/(LANES*n);
    }
    for (int j = 0; j < n; ++j) {
        const double *x = block + stride*j;
        const pair a = load(x) - q.x[0], b = load(x + LANES) - q.x[1], c = load(x + 2*LANES) - q.x[2], r2 = a*a + b*b + c*c;
        for (int l = 0; l < LANES; ++l) far2 = fmax(far2, r2[l]);
    }
    q.radius = sqrt(far2);
    return q;
}
INLINE double center_distance(const ball *q, const double *x)
{
    const double a = x[0] - q->x[0], b = x[1] - q->x[1], c = x[2] - q->x[2];
    return sqrt(a*a + b*b + c*c);
}

/* The factors for m targets, from a few recent ones, or null for complex k and
 * for distances of many waves */
static const factors *factors_for(int ikernel, const double *zk, const ball *q, int64_t m, const double *tx)
{
    const double k = zk[0];
    static _Thread_local factors stored[CACHE];
    static _Thread_local int next;
    double longest = 0, c[TERMS][FACTORS][2];
    if (zk[1] != 0) return 0;
    for (int64_t i = 0; i < m; ++i) longest = fmax(longest, center_distance(q, tx + 3*i));
    longest = exp2(ceil(4*log2(longest + q->radius))/4);
    for (int i = 0; i < CACHE; ++i)
        if (stored[i].ikernel == ikernel && stored[i].k == k && stored[i].longest == longest) return stored + i;
    factors *f = stored + next;
    f->ikernel = 0;
    if (lp8_helm3d_factors(ikernel, zk, longest, f->degree, &f->scale, c[0][0])) return 0;
    for (int i = 0; i < TERMS; ++i) for (int h = 0; h < FACTORS; ++h) f->c[i][h] = both(c[i][h][0]);
    f->ikernel = ikernel;
    f->k = k;
    f->longest = longest;
    next = (next + 1)%CACHE;
    return f;
}

/* One factor at T targets */
INLINE void horner(int T, const factors *q, int h, const pair *t, pair *p)
{
    const pair top = q->c[q->degree[h]][h];
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) p[j] = top;
    for (int i = q->degree[h] - 1; i >= 0; --i) {
        const pair a = q->c[i][h];
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j) p[j] = p[j]*t[j] + a;
    }
}

/* The parts of a kernel for real k: REAL, IMAG or both, at T targets for one
 * block with d = target - source and v the weighted normal or first the weight.
 * Adds them times the density f to o(2,K), or without one to o(K), one part. */
enum { REAL = 1, IMAG = 2 };
INLINE void helm_parts(int ikernel, int part, int T, const factors *q, pair d[][3], const pair v[3], const pair *f, pair o[][6])
{
    const int re = part & REAL, im = part & IMAG;
    pair r2[4], t[4], a[4], b[4], g[4], h[4];
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) {
        r2[j] = d[j][0]*d[j][0] + d[j][1]*d[j][1] + d[j][2]*d[j][2];
        t[j] = q->scale*r2[j] - 1;
        a[j] = b[j] = g[j] = h[j] = both(0);
    }
    if (re) horner(T, q, 0, t, a);
    if (im) horner(T, q, 1, t, b);
    if (re && ikernel == HELM_DLPN) horner(T, q, 2, t, g);
    if (im && ikernel == HELM_DLPN) horner(T, q, 3, t, h);
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) {
        const pair w = f && !double_layer(ikernel) ? both(1) : v[0];
        pair x = a[j], y = b[j], dot = both(0);
        if (double_layer(ikernel)) dot = d[j][0]*v[0] + d[j][1]*v[1] + d[j][2]*v[2];
        if (ikernel == HELM_DLPN) {
            pair p = both(0), u = both(0);
            if (re) {
                const pair i5 = over(both(1), r2[j], 5);
                p = (dot*i5)*(r2[j]*g[j] - 3*x);
                x *= i5*r2[j];
            }
            if (im) u = dot*h[j];
            /* v (x+iy) + d (p+iu) */
            if (f && re && im) {
                const pair x1 = x*f[0] - y*f[1], y1 = x*f[1] + y*f[0], p1 = p*f[0] - u*f[1], u1 = p*f[1] + u*f[0];
#pragma GCC unroll 3
                for (int c = 0; c < 3; ++c) { o[j][2*c] += x1*v[c] + p1*d[j][c]; o[j][2*c + 1] += y1*v[c] + u1*d[j][c]; }
                continue;
            }
#pragma GCC unroll 3
            for (int c = 0; c < 3; ++c) {
                const pair e = re ? x*v[c] + p*d[j][c] : y*v[c] + u*d[j][c];
                if (!f) o[j][c] += e;
                else if (re) { o[j][2*c] += e*f[0]; o[j][2*c + 1] += e*f[1]; }
                else { o[j][2*c] -= e*f[1]; o[j][2*c + 1] += e*f[0]; }
            }
            continue;
        }
        const pair m = ikernel == HELM_DLP ? dot : w;
        if (re) x *= over(m, r2[j], ikernel == HELM_SLP ? 1 : 3);
        if (im) y *= m;
        if (!f) {
            const pair e = re ? x : y;
            if (ikernel != HELM_SLPN) o[j][0] += e;
            else for (int c = 0; c < 3; ++c) o[j][c] -= e*d[j][c];
            continue;
        }
        pair s0, s1;
        if (re && im) { s0 = x*f[0] - y*f[1]; s1 = x*f[1] + y*f[0]; }
        else if (re) { s0 = x*f[0]; s1 = x*f[1]; }
        else { s0 = -y*f[1]; s1 = y*f[0]; }
        if (ikernel != HELM_SLPN) { o[j][0] += s0; o[j][1] += s1; continue; }
#pragma GCC unroll 3
        for (int c = 0; c < 3; ++c) { o[j][2*c] -= s0*d[j][c]; o[j][2*c + 1] -= s1*d[j][c]; }
    }
}

/* The polynomial of e^(ik(r-r0)) for complex k */
typedef struct {
    double _Complex k;
    ball q;
    double radius;
    int terms;                             /* even and odd powers each */
    pair c[TERMS/2][4];                    /* even re, odd im, even im, odd re */
} phase;
INLINE double _Complex number(double re, double im)
{
    const double v[2] = {re, im};
    double _Complex z;
    memcpy(&z, v, sizeof z);
    return z;
}

/* Returns -1 if the patch spans too many waves. */
static int phase_setup(const double *zk, const ball *b, phase *p)
{
    const double _Complex k = number(zk[0], zk[1]);
    p->q = *b;
    if (!(cabs(k)*b->radius <= WAVES)) return -1;
    if (p->k == k && p->radius >= b->radius && p->radius < 1.25*b->radius) return 0;
    double c[TERMS][2] = {{0}};
    p->radius = 1.05*b->radius;
    p->k = k;
    p->terms = lp8_helm3d_phase(zk, p->radius, c[0])/2 + 1;
    for (int i = 0; i < p->terms; ++i) {
        p->c[i][0] = both(c[2*i][0]);
        p->c[i][1] = both(c[2*i + 1][1]);
        p->c[i][2] = both(c[2*i][1]);
        p->c[i][3] = both(c[2*i + 1][0]);
    }
    return 0;
}

/* The kernel over e^(ik r0) for T targets and a block: d = target - source, v the
 * weighted normal or first the weight, times the factors f, a density for all
 * targets or, with own, a factor for each: those of a single layer include the
 * weight. */
INLINE void helm_kernel(int ikernel, int T, const phase *q, pair d[][3], const pair *r0, const pair n[3], const pair fs[][2], int own, pair out[][6])
{
    const pair kr = both(creal(q->k)), ki = both(cimag(q->k)), k2r = both(creal(q->k*q->k)), k2i = both(cimag(q->k*q->k));
    pair r[4], r2[4], t[4], t2[4], p[4][4];
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) {
        r2[j] = d[j][0]*d[j][0] + d[j][1]*d[j][1] + d[j][2]*d[j][2];
        r[j] = root(r2[j]);
        t[j] = r[j] - r0[j];
        t2[j] = t[j]*t[j];
#pragma GCC unroll 4
        for (int h = 0; h < 4; ++h) p[j][h] = q->c[q->terms - 1][h];
    }
    for (int i = q->terms - 2; i >= 0; --i)
#pragma GCC unroll 4
        for (int h = 0; h < 4; ++h) {
            const pair a = q->c[i][h];
#pragma GCC unroll 4
            for (int j = 0; j < T; ++j) p[j][h] = p[j][h]*t2[j] + a;
        }
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) {
        const pair *f = fs[own*j];
        const pair c = p[j][0] + t[j]*p[j][3], s = p[j][2] + t[j]*p[j][1], m = kr*r[j], u = 1 + ki*r[j];
        /* e, for the other kernels times 1-ikr */
        pair *o = out[j], a = ikernel == HELM_SLP ? c : u*c + m*s, b = ikernel == HELM_SLP ? s : u*s - m*c, dot = both(0);
        if (double_layer(ikernel)) dot = d[j][0]*n[0] + d[j][1]*n[1] + d[j][2]*n[2];
        if (ikernel == HELM_DLPN) {
            /* n (1-ikr) e/r^3 - d (d.n) (3 (1-ikr) - (kr)^2) e/r^5 */
            const pair i5 = 1/(r2[j]*r2[j]*r[j]), i3 = i5*r2[j], g = i5*dot;
            pair v0 = g*(3*a - r2[j]*(k2r*c - k2i*s)), v1 = g*(3*b - r2[j]*(k2r*s + k2i*c));
            a *= i3; b *= i3;
            pair x = a*f[0] - b*f[1]; b = a*f[1] + b*f[0]; a = x;
            x = v0*f[0] - v1*f[1]; v1 = v0*f[1] + v1*f[0]; v0 = x;
#pragma GCC unroll 3
            for (int l = 0; l < 3; ++l) { o[2*l] = a*n[l] - v0*d[j][l]; o[2*l + 1] = b*n[l] - v1*d[j][l]; }
            continue;
        }
        const pair g = ikernel == HELM_SLP ? 1/r[j] : (ikernel == HELM_DLP ? dot : both(1))/(r2[j]*r[j]), x = a*f[0] - b*f[1];
        b = (a*f[1] + b*f[0])*g; a = x*g;
        if (ikernel != HELM_SLPN) { o[0] = a; o[1] = b; continue; }
#pragma GCC unroll 3
        for (int l = 0; l < 3; ++l) { o[2*l] = -a*d[j][l]; o[2*l + 1] = -b*d[j][l]; }
    }
}

/* Blocks of sources: x, then the density times the weight for a single layer,
 * block(LANES,5), or the weighted normal and the density, block(LANES,8). All
 * have the factor 1/(4 pi). */
INLINE int helm_block(int ikernel) { return (double_layer(ikernel) ? 8 : 5)*LANES; }
INLINE void put_helm_block(double *block, const pair x[3], const pair f[2], const pair n[3], pair w, int normals)
{
    for (int c = 0; c < 3; ++c) {
        store(block + LANES*c, x[c]);
        if (normals) store(block + LANES*(3 + c), w*n[c]);
    }
    for (int c = 0; c < 2; ++c) store(block + LANES*((normals ? 6 : 3) + c), normals ? f[c] : w*f[c]);
}

/* sources for a complex density rho(2,n) */
INLINE void helmholtz_sources(int ikernel, int n, const double *sx, const double *sn, const double *sw, const double *rho, double *block)
{
    for (int k = 0; k < n; k += LANES) {
        pair x[3], v[3], f[2];
        points(3, sx + 3*k, n - k, x);
        points(3, sn + 3*k, n - k, v);
        points(2, rho + 2*k, n - k, f);
        put_helm_block(block + helm_block(ikernel)*(k/LANES), x, f, v, pi4*weights(sw + k, n - k), double_layer(ikernel));
    }
}

/* The sums at T targets over the blocks. */
INLINE void helm_direct(int ikernel, int T, const factors *f, const phase *z, const double *tx, int n, const double *block,
                        double _Complex *pot)
{
    const int K = outputs(ikernel), size = helm_block(ikernel);
    pair sum[4][6], t[4][3], r0[4];
    double far[4];
    for (int j = 0; j < T; ++j) {
        far[j] = f ? 0 : center_distance(&z->q, tx + 3*j);
        r0[j] = both(far[j]);
        for (int c = 0; c < 3; ++c) t[j][c] = both(tx[3*j + c]);
        for (int c = 0; c < K; ++c) sum[j][c] = both(0);
    }
    for (const double *b = block; b < block + size*n; b += size) {
        const pair x[3] = {load(b), load(b + LANES), load(b + 2*LANES)}, g[1][2] = {{load(b + size - 2*LANES), load(b + size - LANES)}};
        pair d[4][3], v[1][3] = {{{0}}};
        if (double_layer(ikernel)) for (int c = 0; c < 3; ++c) v[0][c] = load(b + LANES*(3 + c));
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j)
            for (int c = 0; c < 3; ++c) d[j][c] = t[j][c] - x[c];
        if (f) {
            helm_parts(ikernel, REAL | IMAG, T, f, d, v[0], g[0], sum);
            continue;
        }
        pair out[4][6];
        helm_kernel(ikernel, T, z, d, r0, v[0], g, 0, out);
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j)
#pragma GCC unroll 6
            for (int c = 0; c < K; ++c) sum[j][c] += out[j][c];
    }
    for (int j = 0; j < T; ++j) {
        const double _Complex e = f ? 1 : cexp(I*z->k*far[j]);
        for (int c = 0; c < K/2; ++c) {
            const double _Complex s = number(total(sum[j][2*c]), total(sum[j][2*c + 1]));
            pot[K/2*j + c] = f ? s : e*s;
        }
    }
}

/* The density sigma is complex. info = -1 if the patch spans too many waves. */
enum { NV = 36 };
INLINE int helmholtz_direct(int ikernel, int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw,
                             const double *zk, const double *sigma, double _Complex *pot, int *info)
{
    if (!in_range(m, tx, n, sx)) return 1;
    static _Thread_local phase z;
    const int K = outputs(ikernel)/2, blocks = (int)((n + LANES - 1)/LANES), size = helm_block(ikernel);
    double block[size*blocks];
    int64_t i = 0;
    helmholtz_sources(ikernel, (int)n, sx, snx, sw, sigma, block);
    const ball q = source_ball(blocks, block, size);
    const factors *f = factors_for(ikernel, zk, &q, m, tx);
    *info = 0;
    if (!f && phase_setup(zk, &q, &z)) { *info = -1; return 0; }
    if (f) {
        for (; i + 4 <= m; i += 4) helm_direct(ikernel, 4, f, 0, tx + 3*i, blocks, block, pot + K*i);
        for (; i < m; ++i) helm_direct(ikernel, 1, f, 0, tx + 3*i, blocks, block, pot + K*i);
        return 0;
    }
    for (; i + 3 <= m; i += 3) helm_direct(ikernel, 3, 0, &z, tx + 3*i, blocks, block, pot + K*i);
    for (; i < m; ++i) helm_direct(ikernel, 1, 0, &z, tx + 3*i, blocks, block, pot + K*i);
    return 0;
}
int lp8_helm3ddlp_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *zk, const double *sigma,
                              double _Complex *ud, int *info)
{
    return helmholtz_direct(HELM_DLP, m, tx, n, sx, snx, sw, zk, sigma, ud, info);
}
int lp8_helm3dslp_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, const double *zk, const double *sigma,
                              double _Complex *us, int *info)
{
    return helmholtz_direct(HELM_SLP, m, tx, n, sx, sx, sw, zk, sigma, us, info);
}
int lp8_helm3dslpn_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, const double *zk, const double *sigma,
                               double _Complex *gs, int *info)
{
    return helmholtz_direct(HELM_SLPN, m, tx, n, sx, sx, sw, zk, sigma, gs, info);
}
int lp8_helm3ddlpn_direct(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *zk, const double *sigma,
                               double _Complex *gd, int *info)
{
    return helmholtz_direct(HELM_DLPN, m, tx, n, sx, snx, sw, zk, sigma, gd, info);
}

/* The kernel of one pair of nodes at T vectors of targets: both parts in turn, or one part of them */
INLINE void helm_values(int ikernel, int part, int T, const factors *f, const phase *z, const pair *far, const pair *er, const pair *ei,
                        const double *tx, const pair x[3], pair v[][3], pair out[][9])
{
    const int K = outputs(ikernel);
    pair d[TARGETS][3], o[TARGETS][6];
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) for (int c = 0; c < 3; ++c) d[j][c] = targets(tx + 3*EACH*j, c) - x[c];
    if (f) {
        pair g[TARGETS][6];
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j) for (int c = 0; c < K/2; ++c) o[j][c] = g[j][c] = both(0);
        if (part & REAL) helm_parts(ikernel, REAL, T, f, d, v[0], 0, o);
        if (part & IMAG) helm_parts(ikernel, IMAG, T, f, d, v[0], 0, g);
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j)
            for (int c = 0; c < K/2; ++c) {
                if (part == (REAL | IMAG)) { out[j][2*c] = o[j][c]; out[j][2*c + 1] = g[j][c]; }
                else out[j][c] = part == REAL ? o[j][c] : g[j][c];
            }
        return;
    }
    pair e[TARGETS][2];
    const pair w = double_layer(ikernel) ? both(1) : v[0][0];
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j) { e[j][0] = w*er[j]; e[j][1] = w*ei[j]; }
    helm_kernel(ikernel, T, z, d, far, v[0], e, 1, o);
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j)
        for (int c = 0; c < K/2; ++c) {
            if (part == (REAL | IMAG)) { out[j][2*c] = o[j][2*c]; out[j][2*c + 1] = o[j][2*c + 1]; }
            else out[j][c] = o[j][part == REAL ? 2*c : 2*c + 1];
        }
}
INLINE void helm_pair_targets(int ikernel, int split, int T, const factors *f, const phase *z, const pair *far, const pair *er, const pair *ei,
                              const double *tx, const pair x[3], pair v[][3], double *sum, double *diff)
{
    pair out[TARGETS][9];
    if (split) {
        helm_values(ikernel, REAL, T, f, z, far, er, ei, tx, x, v, out);
        put_pair(outputs(ikernel)/2, T, out, sum, diff);
    } else {
        const int K = outputs(ikernel);
        helm_values(ikernel, REAL | IMAG, T, f, z, far, er, ei, tx, x, v, out);
#pragma GCC unroll 4
        for (int j = 0; j < T; ++j) put_pair(K, 1, out + j, sum + K*EACH*j, diff ? diff + K*EACH*j : 0);
    }
}
/* The imaginary part for unit densities at two nodes of the patch, columns a and b */
INLINE void helm_node_targets(int ikernel, int T, const factors *f, const phase *z, const pair *far, const pair *er, const pair *ei,
                              const double *tx, const pair x[3], pair v[][3], double *a, double *b)
{
    const int K = outputs(ikernel)/2;
    pair out[TARGETS][9];
    helm_values(ikernel, IMAG, T, f, z, far, er, ei, tx, x, v, out);
#pragma GCC unroll 4
    for (int j = 0; j < T; ++j)
        for (int c = 0; c < K; ++c)
            for (int e = 0; e < EACH; ++e) { a[K*(EACH*j + e) + c] = out[j][c][2*e]; b[K*(EACH*j + e) + c] = out[j][c][2*e + 1]; }
}

/* Real and imaginary parts in turn, 2 or 6 rows per target. With the nodes of
 * the patch, vr_sx(3,36) to vr_sw(36), and a real zk mat has the real parts alone, 1
 * or 3 rows, and vr_mat(.,36) the smooth imaginary parts for unit densities at
 * these nodes. */
INLINE int helmholtz_paired_matrix(int ikernel, int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw,
                                    const double *zk, const int32_t *pair_a, const int32_t *pair_b, int neven, int nodd, double *mat, int *info,
                                    const double *vr_sx, const double *vr_snx, const double *vr_sw, double *vr_mat)
{
    if (!in_range(m, tx, n, sx)) return 1;
    static _Thread_local phase z;
    const int split = vr_sx != 0, K = outputs(ikernel)/(split ? 2 : 1), blocks = (int)((n + LANES - 1)/LANES);
    const int64_t nrow = K*m;
    double block[BLOCK*blocks], unit[n];
    for (int64_t i = 0; i < n; ++i) unit[i] = 1;
    sources(ikernel, (int)n, sx, snx, sw, unit, block);
    const ball q = source_ball(blocks, block, BLOCK);
    const factors *f = factors_for(ikernel, zk, &q, m, tx);
    *info = 0;
    if (!f && phase_setup(zk, &q, &z)) { *info = -1; return 0; }
    /* for the kernel as it is, the distance to the center and e^(ik) of it */
    pair at[f ? 1 : (m + EACH - 1)/EACH][3];
    if (!f) for (int64_t i = 0; i < m; ++i) {
        const double r = center_distance(&z.q, tx + 3*i);
        const double _Complex e = cexp(I*z.k*r);
        pair *q = at[i/EACH];
        if (i%EACH == 0) { q[0] = both(r); q[1] = both(creal(e)); q[2] = both(cimag(e)); }
        else for (int l = LANES - 2; l < LANES; ++l) { q[0][l] = r; q[1][l] = creal(e); q[2][l] = cimag(e); }
    }
    /* whole vectors of targets, and the last target as often as one holds */
    const int64_t whole = m/EACH;
    double txl[3*EACH];
    for (int c = 0; c < 3*EACH; ++c) txl[c] = tx[3*(m - 1) + c%3];
#define AT(T) pair far[TARGETS], er[TARGETS], ei[TARGETS]; \
    if (!f) for (int j = 0; j < T; ++j) { far[j] = at[i + j][0]; er[j] = at[i + j][1]; ei[j] = at[i + j][2]; }
    for (int k = 0; k < neven; ++k) {
        pair x[3], v[1][3], w;
        pair_nodes(k, nodd, sx, snx, sw, pair_a, pair_b, x, v[0], &w);
        for (int c = 0; c < 3; ++c) v[0][c] = double_layer(ikernel) ? pi4*w*v[0][c] : pi4*w;
        double *sum = mat + nrow*k, *diff = k < nodd ? mat + nrow*(neven + k) : 0;
        int64_t i = 0;
        for (; f && i + TARGETS <= whole; i += TARGETS) {
            AT(TARGETS)
            if (split) helm_pair_targets(ikernel, 1, TARGETS, f, 0, far, er, ei, tx + 3*EACH*i, x, v, sum + K*EACH*i, diff ? diff + K*EACH*i : 0);
            else helm_pair_targets(ikernel, 0, TARGETS, f, 0, far, er, ei, tx + 3*EACH*i, x, v, sum + K*EACH*i, diff ? diff + K*EACH*i : 0);
        }
        /* three targets fill the registers with the factors of the complex exponential */
        for (; !f && i + 3 <= whole; i += 3) {
            AT(3)
            helm_pair_targets(ikernel, split, 3, 0, &z, far, er, ei, tx + 3*EACH*i, x, v, sum + K*EACH*i, diff ? diff + K*EACH*i : 0);
        }
        for (; i < whole; ++i) {
            AT(1)
            helm_pair_targets(ikernel, split, 1, f, &z, far, er, ei, tx + 3*EACH*i, x, v, sum + K*EACH*i, diff ? diff + K*EACH*i : 0);
        }
        if (whole*EACH < m) {
            AT(1)
            LAST(K, i, m, helm_pair_targets(ikernel, split, 1, f, &z, far, er, ei, txl, x, v, s_, d_));
        }
    }
    if (!split) return 0;
    for (int k = 0; k < NV; k += 2) {
        pair x[3], v[1][3];
        for (int c = 0; c < 3; ++c) {
            x[c] = couple(vr_sx[3*k + c], vr_sx[3*k + 3 + c]);
            v[0][c] = couple(vr_snx[3*k + c], vr_snx[3*k + 3 + c]);
        }
        const pair w = couple(vr_sw[k], vr_sw[k + 1]);
        for (int c = 0; c < 3; ++c) v[0][c] = double_layer(ikernel) ? pi4*w*v[0][c] : pi4*w;
        double *sum = vr_mat + nrow*k, *diff = sum + nrow;
        int64_t i = 0;
        for (; i + TARGETS <= whole; i += TARGETS) {
            AT(TARGETS)
            if (f) helm_node_targets(ikernel, TARGETS, f, 0, far, er, ei, tx + 3*EACH*i, x, v, sum + K*EACH*i, diff + K*EACH*i);
            else helm_node_targets(ikernel, TARGETS, 0, &z, far, er, ei, tx + 3*EACH*i, x, v, sum + K*EACH*i, diff + K*EACH*i);
        }
        for (; i < whole; ++i) {
            AT(1)
            helm_node_targets(ikernel, 1, f, &z, far, er, ei, tx + 3*EACH*i, x, v, sum + K*EACH*i, diff + K*EACH*i);
        }
        if (whole*EACH < m) {
            AT(1)
            LAST(K, i, m, helm_node_targets(ikernel, 1, f, &z, far, er, ei, txl, x, v, s_, d_));
        }
    }
#undef AT
    return 0;
}
#define NODES const double *vr_sx, const double *vr_snx, const double *vr_sw, double *vr_mat
int lp8_helm3ddlp_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *zk, PAIRS, int *info, NODES)
{
    return helmholtz_paired_matrix(HELM_DLP, m, tx, n, sx, snx, sw, zk, pair_a, pair_b, neven, nodd, mat, info, vr_sx, vr_snx, vr_sw, vr_mat);
}
int lp8_helm3ddlpn_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *snx, const double *sw, const double *zk, PAIRS, int *info, NODES)
{
    return helmholtz_paired_matrix(HELM_DLPN, m, tx, n, sx, snx, sw, zk, pair_a, pair_b, neven, nodd, mat, info, vr_sx, vr_snx, vr_sw, vr_mat);
}
#undef NODES
#define NODES const double *vr_sx, const double *vr_sw, double *vr_mat
int lp8_helm3dslp_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, const double *zk, PAIRS, int *info, NODES)
{
    return helmholtz_paired_matrix(HELM_SLP, m, tx, n, sx, sx, sw, zk, pair_a, pair_b, neven, nodd, mat, info, vr_sx, vr_sx, vr_sw, vr_mat);
}
int lp8_helm3dslpn_paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *sw, const double *zk, PAIRS, int *info, NODES)
{
    return helmholtz_paired_matrix(HELM_SLPN, m, tx, n, sx, sx, sw, zk, pair_a, pair_b, neven, nodd, mat, info, vr_sx, vr_sx, vr_sw, vr_mat);
}
