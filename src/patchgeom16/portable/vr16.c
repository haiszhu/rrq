/* Order 16 in plain C. orders/vr16.f90 describes the arguments. The vr16.c of another platform has the same functions. */
#include <math.h>
#include <stdint.h>
#include <string.h>

void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *, const double *, const int *,
            const double *, const int *, const double *, double *, const int *);

/* geo(ldg,9) = p(ldp,nv) src(nv,9), the first m rows. */
void pg16_upsample_r64(int m, int nv, const double *p, int ldp, const double *src, double *geo, int ldg)
{
    const int nine = 9;
    const double one = 1, zero = 0;
    dgemm_("N", "N", &m, &nine, &nv, &one, p, &ldp, src, &nv, &zero, geo, &ldg);
}

/* The interpolation to the levels and the groups of the targets, unless the platform has its own. Here orders/vr16_autogen.f90 does them,
 * the generated code. */
#ifndef PG16_INTERPOLATE
int pg16_interpolate_r64(void)
{
    return 1;
}
#endif

#ifndef PG16_CLASSIFY
int pg16_classify_r64(void)
{
    return 1;
}
#endif

static inline double distance2(const double *a, const double *b)
{
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x*x + y*y + z*z;
}

/* Counts first, then the zero-based ids in input order within each group: levels 1 to 4, near and self. The caller has
 * checked the ranges. With balls around each width targets, a group outside the candidate ball c, r2 is skipped. */
void pg16_route_grouped_r64(int n, const double *tx, int self0, int nself, const double *c, double r2, const int *offsets,
                       const double *centers, const double *radii2, int *counts, int *ids, int *info, int width,
                       const double *balls)
{
    *info = 1;
    memset(counts, 0, 6*sizeof *counts);
    for (int pass = 0; pass < 2; ++pass) {
        int cursor[6] = {0};
        for (int l = 1; l < 6; ++l) cursor[l] = cursor[l - 1] + counts[l - 1];
        for (int64_t a = 0, g = 0; a < n; a += width, ++g) {
            const int64_t end = a + width < n ? a + width : n;
            if (balls && (!nself || end <= self0 || a >= self0 + nself)) {
                const double r = sqrt(r2) + balls[4*g + 3];
                if (distance2(balls + 4*g, c) > r*r*(1 + 1e-14)) continue;
            }
            for (int64_t i = a; i < end; ++i) {
                const double *y = tx + 3*i;
                int l = 0;
                if (!pass && !(isfinite(y[0]) && isfinite(y[1]) && isfinite(y[2]))) return;
                if (i >= self0 && i < self0 + nself) {
                    l = 5;
                } else {
                    if (distance2(y, c) >= r2) continue;
                    for (; l < 4; ++l) {
                        int k = offsets[l];
                        while (k < offsets[l + 1] && !(distance2(y, centers + 3*k) < radii2[k])) ++k;
                        if (k == offsets[l + 1]) break;
                    }
                }
                if (pass) ids[cursor[l]++] = (int)i;
                else ++counts[l];
            }
        }
    }
    *info = 0;
}
