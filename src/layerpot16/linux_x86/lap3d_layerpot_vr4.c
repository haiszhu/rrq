/* The Laplace direct sums of order 4 in plain C, with d = x - s and R = |d|. Placeholder: AVX2 to be written and timed
 * on Linux x86-64, as apple_arm64/lap3d_layerpot_vr4.c does it in NEON. For now it is faster than the plain Fortran of lap3d_layerpot.f90. orders/vr4.f90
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

/* n.d/R^3, with n = -2 dipole(5:7) */
int lp4_lap3dd(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
               const double *dipole, double *ud) {
    for (int64_t i = 0; i < m; i++) {
        double x[3], d[3], u = 0;
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double r2 = difference(x, dipole + 8*j, d);
            u -= 2*dot(dipole + 8*j + 4, d)/(r2*sqrt(r2));
        }
        ud[ids[i] - 1] = u;
    }
    return 0;
}

/* q/R */
int lp4_lap3ds(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
               const double *monopole, double *us) {
    for (int64_t i = 0; i < m; i++) {
        double x[3], d[3], u = 0;
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) u += monopole[8*j + 4]/sqrt(difference(x, monopole + 8*j, d));
        us[ids[i] - 1] = u;
    }
    return 0;
}

/* -q d/R^3 */
int lp4_lap3dsn(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                const double *sx, const double *q, double *gs) {
    for (int64_t i = 0; i < m; i++) {
        double x[3], d[3], u[3] = {0};
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double r2 = difference(x, sx + 3*j, d), w = q[j]/(r2*sqrt(r2));
            for (int c = 0; c < 3; c++) u[c] -= w*d[c];
        }
        for (int c = 0; c < 3; c++) gs[3*(ids[i] - 1) + c] = u[c];
    }
    return 0;
}

/* (n - 3 (n.d) d/R^2)/R^3 */
int lp4_lap3ddn(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                const double *sx, const double *sn, double *gd) {
    for (int64_t i = 0; i < m; i++) {
        double x[3], d[3], u[3] = {0};
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double *nw = sn + 3*j, r2 = difference(x, sx + 3*j, d), w = 1/(r2*sqrt(r2)), e = 3*dot(nw, d)/r2;
            for (int c = 0; c < 3; c++) u[c] += w*(nw[c] - e*d[c]);
        }
        for (int c = 0; c < 3; c++) gd[3*(ids[i] - 1) + c] = u[c];
    }
    return 0;
}

/* 3 (5 (n.d) d d/R^2 - n d - d n - (n.d) I)/R^5, in the order xx, xy, xz, yy, yz, zz */
int lp4_lap3ddnn(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n,
                 const double *sx, const double *sn, double *hd) {
    for (int64_t i = 0; i < m; i++) {
        double x[3], d[3], u[6] = {0};
        target(tx, origin, ids[i], x);
        for (int64_t j = 0; j < n; j++) {
            const double *nw = sn + 3*j, r2 = difference(x, sx + 3*j, d), w = 3/(r2*r2*sqrt(r2)), nd = dot(nw, d);
            for (int a = 0, k = 0; a < 3; a++)
                for (int b = a; b < 3; b++, k++)
                    u[k] += w*(5*nd*d[a]*d[b]/r2 - nw[a]*d[b] - d[a]*nw[b] - (a == b ? nd : 0));
        }
        for (int k = 0; k < 6; k++) hd[6*(ids[i] - 1) + k] = u[k];
    }
    return 0;
}
