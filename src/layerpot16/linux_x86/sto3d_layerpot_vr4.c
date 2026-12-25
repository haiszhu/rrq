/* The Stokes direct sums of order 4 in plain C, with d = x - s and R = |d|, unit viscosity. Placeholder: AVX2 to be written
 * and timed on Linux x86-64, as apple_arm64/sto3d_layerpot_vr4.c does it in NEON. For now it is faster than the plain Fortran of sto3d_layerpot.f90. orders/vr4.f90
 * describes the arguments. */
#include <math.h>
#include <stdint.h>

/* The target x of column ids[i], relative to the origin. */
static void target(const double *tx, const double *origin, int64_t id, double *x) {
    for (int c = 0; c < 3; c++) x[c] = tx[3*(id - 1) + c] - origin[c];
}

static double difference(const double *x, const double *s, double *d) {
    for (int c = 0; c < 3; c++) d[c] = x[c] - s[c];
    return d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
}

static double dot(const double *a, const double *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

/* (R^2 f + (d.f) d)/R^3 */
int lp4_sto3ds(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
               const double *sx, const double *f, double *u) {
    for (int64_t i = 0; i < m; i++) {
        double x[3], d[3], v[3] = {0};
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double r2 = difference(x, sx + 3*j, d), w = 1/(r2*sqrt(r2)), df = dot(d, f + 3*j);
            for (int c = 0; c < 3; c++) v[c] += w*(r2*f[3*j + c] + df*d[c]);
        }
        for (int c = 0; c < 3; c++) u[3*(ids[i] - 1) + c] = v[c];
    }
    return 0;
}

/* (d.n) (d.f) d/R^5 */
int lp4_sto3dd(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
               const double *sx, const double *sn, const double *f, double *u) {
    for (int64_t i = 0; i < m; i++) {
        double x[3], d[3], v[3] = {0};
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double r2 = difference(x, sx + 3*j, d), w = dot(d, sn + 3*j)*dot(d, f + 3*j)/(r2*r2*sqrt(r2));
            for (int c = 0; c < 3; c++) v[c] += w*d[c];
        }
        for (int c = 0; c < 3; c++) u[3*(ids[i] - 1) + c] = v[c];
    }
    return 0;
}

/* (d.a) (d.f) d/R^5 with the target's normal a */
int lp4_sto3dsn(int64_t m, const int64_t *ids, const double *tx, const double *tnx, const double *origin, int64_t n,
                const double *sx, const double *f, double *u) {
    for (int64_t i = 0; i < m; i++) {
        const double *a = tnx + 3*(ids[i] - 1);
        double x[3], d[3], v[3] = {0};
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double r2 = difference(x, sx + 3*j, d), w = dot(d, a)*dot(d, f + 3*j)/(r2*r2*sqrt(r2));
            for (int c = 0; c < 3; c++) v[c] += w*d[c];
        }
        for (int c = 0; c < 3; c++) u[3*(ids[i] - 1) + c] = v[c];
    }
    return 0;
}

/* (d g^T + g d^T + 2/3 (n.f) R^2 I) a/R^5 with g = (d.f) n + (d.n) f - 5 (d.n) (d.f) d/R^2 */
int lp4_sto3ddn(int64_t m, const int64_t *ids, const double *tx, const double *tnx, const double *origin, int64_t n,
                const double *sx, const double *sn, const double *f, double *u) {
    for (int64_t i = 0; i < m; i++) {
        const double *a = tnx + 3*(ids[i] - 1);
        double x[3], d[3], g[3], v[3] = {0};
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double *nw = sn + 3*j, *fj = f + 3*j, r2 = difference(x, sx + 3*j, d), w = 1/(r2*r2*sqrt(r2));
            const double dn = dot(d, nw), df = dot(d, fj), da = dot(d, a), nf = dot(nw, fj);
            for (int c = 0; c < 3; c++) g[c] = df*nw[c] + dn*fj[c] - 5*dn*df*d[c]/r2;
            const double ga = dot(g, a);
            for (int c = 0; c < 3; c++) v[c] += w*(d[c]*ga + g[c]*da + 2*nf*r2*a[c]/3);
        }
        for (int c = 0; c < 3; c++) u[3*(ids[i] - 1) + c] = v[c];
    }
    return 0;
}
