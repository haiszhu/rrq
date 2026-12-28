/* The Stokes direct sums of order 4 with AVX2, d = x - s and R = |d|, unit viscosity, one target at a time as in
 * lap3d_layerpot_vr4.c. orders/vr4.f90 describes the arguments. */
#include "direct_vr4.h"
enum { SLP, DLP, SLPN, DLPN };

INLINE __m256d dot3(const __m256d *a, const __m256d *b) { return FMA(a[2], b[2], FMA(a[1], b[1], a[0]*b[0])); }

INLINE int stokes(int kind, int64_t m, const int64_t *ids, const double *tx, const double *tnx, const double *origin, int64_t n,
                  const double *sx, const double *sn, const double *f, double *out)
{
    const int normals = kind == DLP || kind == DLPN;
    const int64_t blocks = n > 0 ? (n + LANES - 1)/LANES : 0;
    __m256d position[3*blocks + 1], force[3*blocks + 1], normal[normals ? 3*blocks + 1 : 1], square[blocks + 1], y[2];
    if (n > 0) by_vectors(3, 3, n, sx, position), by_vectors(3, 0, n, f, force);
    if (n > 0 && normals) by_vectors(3, 0, n, sn, normal);
    for (int64_t i = 0; i < m; i++) {
        const double *t = tx + 3*(ids[i] - 1), x[3] = {t[0] - origin[0], t[1] - origin[1], t[2] - origin[2]};
        const double *a = kind == SLPN || kind == DLPN ? tnx + 3*(ids[i] - 1) : x;
        const __m256d X = ALL(x[0]), Y = ALL(x[1]), Z = ALL(x[2]), A[3] = {ALL(a[0]), ALL(a[1]), ALL(a[2])};
        __m256d u[7] = {ALL(0), ALL(0), ALL(0), ALL(0), ALL(0), ALL(0), ALL(0)};
        if (!fits(x[0]*x[0] + x[1]*x[1] + x[2]*x[2])) return 1;
        squares(x, blocks, position, square);
        for (int64_t b = 0; b < blocks; b++) {
            const __m256d *s = position + 3*b, *g = force + 3*b, d[3] = {X - s[0], Y - s[1], Z - s[2]};
            if (!(b & 1)) estimates(square[b], square[b + 1], y, y + 1);
            const __m256d r1 = y[b & 1], y2 = r1*r1, h = _mm256_fnmadd_pd(square[b], y2, ALL(1)), df = dot3(d, g);
            if (kind == SLP) {
                /* f/R + (d.f) d/R^3 */
                const __m256d i1 = r1*series1(h), q = (i1*i1)*(i1*df);
                for (int c = 0; c < 3; c++) u[c] = FMA(q, d[c], FMA(i1, g[c], u[c]));
                continue;
            }
            if (kind != DLPN) {
                /* (d.n) (d.f) d/R^5, with the target's normal for the SLPn */
                const __m256d w = ((r1*(y2*y2))*(dot3(d, kind == DLP ? normal + 3*b : A)*df))*series5(h);
                for (int c = 0; c < 3; c++) u[c] = FMA(w, d[c], u[c]);
                continue;
            }
            /* The stress (d e + e d + 2/3 (n.f) R^2 I)/R^5 with e = (d.f) n + (d.n) f - 5 (d.n) (d.f) d/R^2, by its entries
             * xx, xy, xz, yy, yz, zz, half of the diagonal, and u[6] = (n.f)/R^3 */
            const __m256d *nw = normal + 3*b, i1 = r1*series1(h), i2 = i1*i1, i3 = i1*i2, i5 = i3*i2;
            const __m256d dn = i5*dot3(d, nw), wf = i5*df, p = ALL(5)*(i2*(dn*df));
            __m256d e[3];
            for (int c = 0; c < 3; c++) e[c] = _mm256_fnmadd_pd(p, d[c], FMA(wf, nw[c], dn*g[c]));
            u[0] = FMA(d[0], e[0], u[0]);
            u[1] = FMA(d[1], e[0], FMA(d[0], e[1], u[1]));
            u[2] = FMA(d[2], e[0], FMA(d[0], e[2], u[2]));
            u[3] = FMA(d[1], e[1], u[3]);
            u[4] = FMA(d[2], e[1], FMA(d[1], e[2], u[4]));
            u[5] = FMA(d[2], e[2], u[5]);
            u[6] = FMA(i3, dot3(nw, g), u[6]);
        }
        double *v = out + 3*(ids[i] - 1);
        if (kind != DLPN) {
            for (int c = 0; c < 3; c++) v[c] = total(u[c]);
            continue;
        }
        const double p = total(u[6])*(2./3), xx = 2*total(u[0]) + p, xy = total(u[1]), xz = total(u[2]);
        const double yy = 2*total(u[3]) + p, yz = total(u[4]), zz = 2*total(u[5]) + p;
        v[0] = xx*a[0] + xy*a[1] + xz*a[2];
        v[1] = xy*a[0] + yy*a[1] + yz*a[2];
        v[2] = xz*a[0] + yz*a[1] + zz*a[2];
    }
    return 0;
}

int lp4_sto3dslp_direct(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n, const double *sx,
                        const double *f, double *u) { return stokes(SLP, m, ids, tx, 0, origin, n, sx, 0, f, u); }
int lp4_sto3ddlp_direct(int64_t m, const int64_t *ids, const double *tx, const double *origin, int64_t n, const double *sx,
                        const double *sn, const double *f, double *u) { return stokes(DLP, m, ids, tx, 0, origin, n, sx, sn, f, u); }
/* The tractions along the targets' normals tnx */
int lp4_sto3dslpn_direct(int64_t m, const int64_t *ids, const double *tx, const double *tnx, const double *origin, int64_t n,
                         const double *sx, const double *f, double *u) { return stokes(SLPN, m, ids, tx, tnx, origin, n, sx, 0, f, u); }
int lp4_sto3ddlpn_direct(int64_t m, const int64_t *ids, const double *tx, const double *tnx, const double *origin, int64_t n,
                         const double *sx, const double *sn, const double *f, double *u) { return stokes(DLPN, m, ids, tx, tnx, origin, n, sx, sn, f, u); }
