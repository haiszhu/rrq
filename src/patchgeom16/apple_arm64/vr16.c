/* Order 16 on Apple ARM64. orders/vr16.f90 describes the arguments. The interpolation to the levels and the groups of the
 * targets are here. The other two functions are the generic version for now, to be optimized. */
#define PG16_INTERPOLATE
#define PG16_CLASSIFY
#include "../portable/vr16.c"
#include "../orders/vr16_autogen.h"
#include "classify.h"

int pg16_classify_r64(const double *uv, int ikernel, int m, const double *edge_mid, const double *sx, const double *tx,
                             const double *v, int32_t *group)
{
    return classify(16, LIMIT[ikernel - 1], BALLS[ikernel - 1], ON_SURFACE, UNEVEN, uv, m, edge_mid, sx, tx, v, group);
}

/* The compiler makes the NEON vectors, and the products are BLAS. L2-2 comes from L2-1 by one 24 x 16 matrix in both directions of a
 * rectangle, which is exact for these polynomials. */
int pg16_interpolate_r64(const int *made, int nin, const double *p, int ldp, const int *row, const double *half,
                                const double *weight, const double *sx, const double *normal, const double *sigma,
                                const int *first, double *x, double *nx, double *rho)
{
    enum { NV = 136, G = 16, H = 24 };
    static const int size[3] = {210, 3*G*G, 3*H*H};
    const int nf = 6 + nin, nv = NV, g = G, h = H, across = G*3*nf;
    const double one = 1, zero = 0;
    double src[NV*nf], coarse[3*G*G*nf], fine[3*H*H*nf], rows[H*across];
    for (int i = 0; i < NV; ++i) {
        for (int c = 0; c < 3; ++c) {
            src[i + NV*c] = sx[3*i + c] - sx[c];
            src[i + NV*(3 + c)] = normal[3*i + c];
        }
        for (int k = 0; k < nin; ++k) src[i + NV*(6 + k)] = sigma[nin*i + k];
    }
    for (int l = 0; l < 3; ++l) {
        const int n = size[l];
        double *restrict f = l == 1 ? coarse : fine;
        if (l < 2 && (made[l] || (l == 1 && made[2])))
            dgemm_("N", "N", &n, &nf, &nv, &one, p + row[l], &ldp, src, &nv, &zero, f, &n);
        if (!made[l]) continue;
        if (l == 2) {
            dgemm_("N", "N", &h, &across, &g, &one, half, &h, coarse, &g, &zero, rows, &h);
            for (int i = 0; i < 3*nf; ++i)
                dgemm_("N", "T", &h, &h, &g, &one, rows + H*G*i, &h, half, &h, &zero, f + H*H*i, &h);
        }
        const double *restrict w = weight + row[l];
        double *restrict y = x + 3*first[l], *restrict a = nx + 3*first[l], *restrict r = rho + nin*first[l];
        for (int i = 0; i < n; ++i) {
            y[3*i] = sx[0] + f[i];
            y[3*i + 1] = sx[1] + f[i + n];
            y[3*i + 2] = sx[2] + f[i + 2*n];
        }
        for (int i = 0; i < n; ++i) {
            a[3*i] = w[i]*f[i + 3*n];
            a[3*i + 1] = w[i]*f[i + 4*n];
            a[3*i + 2] = w[i]*f[i + 5*n];
        }
        if (nin == 1) memcpy(r, f + 6*n, n*sizeof *r);
        else for (int i = 0; i < n; ++i) for (int k = 0; k < nin; ++k) r[nin*i + k] = f[i + n*(6 + k)];
    }
    return 0;
}
