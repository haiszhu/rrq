/* Order 4 in plain C, FP64. orders/vr4.f90 describes the arguments. apple_arm64/vr4.c has the same functions with NEON,
 * and more on the method. Results of the two differ by rounding. */
#include <math.h>
#include <stdint.h>

/* The groups of the targets. Here orders/vr4_autogen.f90 does it, the generated code. */
int pg4_classify_r64(void)
{
    return 1;
}

/* The VR4 nodes by even and odd parts, and the bubbles of the degree-4 positions. */
enum { NE = 6, NO = 4, NPE = 3, NPO = 2, NLEVEL = 6, NGROUP = NLEVEL + 2 };

/* The sources of one level: row pair_a(k) is pe(k,:) se + po(k,:) so, and pair_b(k), k <= nodd, their difference. The
 * columns past NE and NO move the positions only. With rho the generated code does it, in orders/vr4_autogen.f90. */
void pg4_interpolate_r64(int64_t neven, int64_t nodd, int64_t ldp, const double *pe, const double *po,
                            const double *se, const double *so, const int32_t *pair_a, const int32_t *pair_b,
                            const double *w, double scale, double *x, double *nw, double *q, double *dipole, double *monopole,
                            int32_t *info, const double *x0, double *rho)
{
    (void)x0;
    int bad = 0;
    if (rho) { *info = 2; return; }
    for (int64_t k = 0; k < neven; ++k) {
        double e[7] = {0}, o[7] = {0};
        for (int j = 0; j < NE + NPE; ++j)
            for (int c = 0; c < (j < NE ? 7 : 3); ++c) e[c] += pe[k + j*ldp]*se[8*j + c];
        if (k < nodd)
            for (int j = 0; j < NO + NPO; ++j)
                for (int c = 0; c < (j < NO ? 7 : 3); ++c) o[c] += po[k + j*ldp]*so[8*j + c];
        for (int side = k < nodd; side >= 0; --side) {
            const int64_t i = (side ? pair_b[k] : pair_a[k]) - 1;
            double v[7];
            for (int c = 0; c < 7; ++c) v[c] = side ? e[c] - o[c] : e[c] + o[c];
            const double n2 = v[3]*v[3] + v[4]*v[4] + v[5]*v[5], s = scale*w[i]*v[6];
            bad |= !(n2 > 0 && n2 < INFINITY);
            if (dipole || monopole) {
                double *b = (dipole ? dipole : monopole) + 8*i;
                for (int c = 0; c < 3; ++c) b[c] = v[c];
                b[3] = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
                if (dipole) {
                    for (int c = 0; c < 3; ++c) b[4 + c] = -0.5*s*v[3 + c];
                    b[7] = 2*(v[0]*b[4] + v[1]*b[5] + v[2]*b[6]);
                } else {
                    b[4] = b[5] = s*sqrt(n2);
                }
                continue;
            }
            for (int c = 0; c < 3; ++c) x[3*i + c] = v[c];
            if (nw) for (int c = 0; c < 3; ++c) nw[3*i + c] = s*v[3 + c];
            else q[i] = s*sqrt(n2);
        }
    }
    *info = bad;
}

/* rho(nc,i) = scale w(i) density, from the even and odd parts de(3,6) and dod(3,4). */
void pg4_density_r64(int64_t nc, int64_t neven, int64_t ldp, const double *pe, const double *po,
                     const double *de, const double *dod, const int32_t *pair_a, const int32_t *pair_b,
                     const double *w, double scale, double *rho)
{
    for (int64_t k = 0; k < neven; ++k) {
        const int64_t a = pair_a[k] - 1, b = pair_b[k] - 1;
        for (int c = 0; c < nc; ++c) {
            double e = 0, o = 0;
            for (int j = 0; j < NE; ++j) e += pe[k + j*ldp]*de[c + 3*j];
            for (int j = 0; j < NO; ++j) o += po[k + j*ldp]*dod[c + 3*j];
            /* A row on the diagonal is its own mirror, and po is zero there. */
            rho[nc*b + c] = scale*w[b]*(e - o);
            rho[nc*a + c] = scale*w[a]*(e + o);
        }
    }
}

/* Off the surface S: by the height over its quadric, and for tilt < 1 also by the normal n. */
static int off_surface(const double *S, double reach, double tilt, const double d[3], const double *n)
{
    double a = 0, b = 0, c = 0, r2 = 0;
    for (int i = 0; i < 3; ++i) { a += d[i]*S[i]; b += d[i]*S[3 + i]; c += d[i]*S[6 + i]; r2 += d[i]*d[i]; }
    const double pa = S[9]*a + S[10]*b, pb = S[11]*b, s = c - a*pa - b*pb, far = reach*r2, w = far*far > 1 ? far*far : 1;
    if (fabs(s) > w) return 1;
    if (!n || !(tilt < 1)) return 0;
    const double ga = pa + S[9]*a, gb = pb + S[11]*b + S[10]*a, t = tilt*w;
    double gg = 0, ng = 0;
    for (int i = 0; i < 3; ++i) {
        const double g = S[6 + i] - ga*S[i] - gb*S[3 + i];
        gg += g*g;
        ng += g*n[i];
    }
    return ng*ng < (1 - t*t)*gg;
}

/* The group of each target: the first level whose ellipses around the edges and medians all exclude it, then near, then
 * self. ids has the groups one after another, in input order. */
void pg4_route_r64(int64_t m, const double *tx, const double *tnx, const double *x0, const int32_t *self,
                   const double *points, const double *rho, const double *rho_off, const double *surface, double reach, double tilt,
                   int32_t *group, int64_t *counts, int64_t *ids)
{
    /* Edges 12, 23, 31, then the medians from 1, 2 and 3. */
    static const int8_t from[6] = {0, 1, 2, 0, 1, 2}, to[6] = {1, 2, 0, 5, 3, 4};
    double cut[2][NLEVEL], ratio[6];
    int64_t at[NGROUP];
    for (int l = 0; l < NLEVEL; ++l) {
        cut[0][l] = 0.5*(rho[l] + 1/rho[l]);
        cut[1][l] = 0.5*(rho_off[l] + 1/rho_off[l]);
    }
    for (int i = 0; i < 6; ++i) {
        const double *u = points + 3*from[i], *w = points + 3*to[i];
        const double x = u[0] - w[0], y = u[1] - w[1], z = u[2] - w[2];
        ratio[i] = (i < 3 ? 1 : 0.5)/sqrt(x*x + y*y + z*z);
    }
    for (int g = 0; g < NGROUP; ++g) counts[g] = 0;
    for (int64_t i = 0; i < m; ++i) {
        const double d[3] = {tx[3*i] - x0[0], tx[3*i + 1] - x0[1], tx[3*i + 2] - x0[2]};
        double r[6], t = INFINITY;
        int g = 0;
        for (int k = 0; k < 6; ++k) {
            const double x = d[0] - points[3*k], y = d[1] - points[3*k + 1], z = d[2] - points[3*k + 2];
            r[k] = sqrt(x*x + y*y + z*z);
        }
        for (int k = 0; k < 6; ++k) {
            const double e = (k < 3 ? 0 : 0.5) + (r[from[k]] + r[to[k]])*ratio[k];
            if (!(e >= t)) t = e;
        }
        if (self[i]) {
            g = NLEVEL + 1;
        } else {
            const double *limit = cut[surface && off_surface(surface, reach, tilt, d, tnx ? tnx + 3*i : 0)];
            while (g < NLEVEL && t <= limit[g]) ++g;
        }
        group[i] = g;
        ++counts[g];
    }
    at[0] = 0;
    for (int g = 1; g < NGROUP; ++g) at[g] = at[g - 1] + counts[g - 1];
    for (int64_t i = 0; i < m; ++i) ids[at[group[i]]++] = i + 1;
}
