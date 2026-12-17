#include "geometry.h"
#include "laplace_backend.h"

int lp16_lap3d_scalar_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                          const double *sn, const double *sw, const double *rho,
                          double *us, double *ud)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;

    for (size_t t = 0; t < (size_t)m; ++t) {
        long double single = 0, double_layer = 0;
        for (size_t j = 0; j < (size_t)n; ++j) {
            lp16_displacement d = lp16_geometry(tx + 3*t, sx + 3*j);
            long double weight = lp16_inv_4pi * sw[j] * rho[j] * d.inverse;
            if (us) single += weight;
            if (ud) double_layer += weight * d.inverse * lp16_dot3(d.direction, sn + 3*j);
        }
        if (us) us[t] = single;
        if (ud) ud[t] = double_layer;
    }
    return 0;
}

int lp16_lap3dn_shifted_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                           const double *sn, const double *sw, const double *rho,
                           const double *sigma_x, double *gs, double *gd)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;

    for (size_t t = 0; t < (size_t)m; ++t) {
        long double single[3] = {0}, double_layer[3] = {0};
        for (size_t j = 0; j < (size_t)n; ++j) {
            lp16_displacement d = lp16_geometry(tx + 3*t, sx + 3*j);
            long double weight = lp16_inv_4pi * sw[j] * rho[j] * d.inverse * d.inverse;
            if (gs) {
                for (int a = 0; a < 3; ++a) single[a] -= weight * d.direction[a];
            }
            if (gd) {
                if (sigma_x) {
                    long double relative = (long double)rho[j] - sigma_x[t];
                    weight = lp16_inv_4pi * sw[j] * relative * d.inverse * d.inverse;
                }
                const double *normal = sn + 3*j;
                long double projection = lp16_dot3(d.direction, normal);
                for (int a = 0; a < 3; ++a) {
                    double_layer[a] += weight * d.inverse * (normal[a] - 3*projection*d.direction[a]);
                }
            }
        }
        for (int a = 0; a < 3; ++a) {
            if (gs) gs[3*t+a] = single[a];
            if (gd) gd[3*t+a] = double_layer[a];
        }
    }
    return 0;
}

int lp16_lap3dn_scalar_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                           const double *sn, const double *sw, const double *rho,
                           double *gs, double *gd)
{
    return lp16_lap3dn_shifted_r64(m, tx, n, sx, sn, sw, rho, NULL, gs, gd);
}
