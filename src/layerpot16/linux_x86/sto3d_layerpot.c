#include "geometry.h"

int lp16_sto3d_backend_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                          const double *sn, const double *sw, const double *sigma,
                          double *us, double *ud)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;

    for (size_t t = 0; t < (size_t)m; ++t) {
        long double single[3] = {0}, double_layer[3] = {0};
        for (size_t j = 0; j < (size_t)n; ++j) {
            lp16_displacement d = lp16_geometry(tx + 3*t, sx + 3*j);
            const double *density = sigma + 3*j;
            long double radial_density = lp16_dot3(d.direction, density);
            long double weight = (lp16_inv_4pi / 2) * sw[j] * d.inverse;
            if (us) {
                for (int a = 0; a < 3; ++a) {
                    single[a] += weight * (density[a] + radial_density*d.direction[a]);
                }
            }
            if (ud) {
                long double projection = lp16_dot3(d.direction, sn + 3*j);
                long double coefficient = 6 * weight * d.inverse * projection * radial_density;
                for (int a = 0; a < 3; ++a) double_layer[a] += coefficient * d.direction[a];
            }
        }
        for (int a = 0; a < 3; ++a) {
            if (us) us[3*t+a] = single[a];
            if (ud) ud[3*t+a] = double_layer[a];
        }
    }
    return 0;
}

int lp16_sto3dn_backend_r64(int64_t m, const double *tx, const double *tn, int64_t n,
                           const double *sx, const double *sn, const double *sw,
                           const double *sigma, const double *sigma_x, double *us, double *ud)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;

    for (size_t t = 0; t < (size_t)m; ++t) {
        const double *target_normal = tn + 3*t;
        long double single[3] = {0}, double_layer[3] = {0};
        for (size_t j = 0; j < (size_t)n; ++j) {
            lp16_displacement d = lp16_geometry(tx + 3*t, sx + 3*j);
            const double *density = sigma + 3*j;
            long double target_radial = lp16_dot3(d.direction, target_normal);
            long double radial_density = lp16_dot3(d.direction, density);
            long double weight = lp16_inv_4pi * sw[j] * d.inverse * d.inverse;
            long double target_product = target_radial * radial_density;
            if (us) {
                long double coefficient = -3 * weight * target_product;
                for (int a = 0; a < 3; ++a) single[a] += coefficient * d.direction[a];
            }
            if (ud) {
                double shifted[3];
                if (sigma_x) {
                    for (int a = 0; a < 3; ++a) shifted[a] = density[a] - sigma_x[3*t+a];
                    density = shifted;
                    radial_density = lp16_dot3(d.direction, density);
                    target_product = target_radial * radial_density;
                }
                const double *source_normal = sn + 3*j;
                long double source_radial = lp16_dot3(d.direction, source_normal);
                long double normal_product = 0, target_density = 0, source_density = 0;
                for (int a = 0; a < 3; ++a) {
                    normal_product += (long double)target_normal[a] * source_normal[a];
                    target_density += (long double)target_normal[a] * density[a];
                    source_density += (long double)source_normal[a] * density[a];
                }
                long double radial = normal_product*radial_density + source_radial*target_density
                                     - 10*source_radial*target_product;
                for (int a = 0; a < 3; ++a) {
                    long double value = 2*target_normal[a]*source_density + 3*d.direction[a]*radial
                        + 3*source_normal[a]*target_product + 3*density[a]*target_radial*source_radial;
                    double_layer[a] += weight * d.inverse * value;
                }
            }
        }
        for (int a = 0; a < 3; ++a) {
            if (us) us[3*t+a] = single[a];
            if (ud) ud[3*t+a] = double_layer[a];
        }
    }
    return 0;
}
