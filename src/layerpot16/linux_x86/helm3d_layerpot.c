#include <complex.h>

#include "geometry.h"

// The series preserves the small imaginary terms that cancel in the direct
// exponential formulas. The second radial factor is needed only for Dn.
static void radial_factors(long double complex z, long double complex *f,
                           long double complex *b)
{
    if (cabsl(z) >= 0.125L) {
        long double complex exponential = cexpl(z);
        *f = exponential * (1 - z);
        if (b) *b = exponential * (z*z - 3*z + 3);
        return;
    }

    *f = 1;
    if (b) *b = 3;
    long double complex term = z;
    for (int k = 2; k <= 16; ++k) {
        term *= z / k;
        *f += (1 - k) * term;
        if (b) *b += (k - 1) * (k - 3) * term;
    }
}

int lp16_helm3d_backend_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                           const double *sn, const double *sw, const double complex *zk,
                           const double complex *sigma, double complex *us, double complex *ud)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;
    long double complex wave = I * (long double complex)*zk;

    for (size_t t = 0; t < (size_t)m; ++t) {
        long double complex single = 0, double_layer = 0;
        for (size_t j = 0; j < (size_t)n; ++j) {
            lp16_displacement d = lp16_geometry(tx + 3*t, sx + 3*j);
            long double complex z = wave * d.distance;
            long double complex weight =
                lp16_inv_4pi * sw[j] * (long double complex)sigma[j] * d.inverse;
            if (us) single += weight * cexpl(z);
            if (ud) {
                long double complex f;
                radial_factors(z, &f, NULL);
                double_layer += weight * f * d.inverse * lp16_dot3(d.direction, sn + 3*j);
            }
        }
        if (us) us[t] = single;
        if (ud) ud[t] = double_layer;
    }
    return 0;
}

int lp16_helm3dn_backend_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                            const double *sn, const double *sw, const double complex *zk,
                            const double complex *sigma, const double complex *sigma_x,
                            double complex *gs, double complex *gd)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double complex))) return 2;
    long double complex wave = I * (long double complex)*zk;

    for (size_t t = 0; t < (size_t)m; ++t) {
        long double complex single[3] = {0}, double_layer[3] = {0};
        for (size_t j = 0; j < (size_t)n; ++j) {
            lp16_displacement d = lp16_geometry(tx + 3*t, sx + 3*j);
            long double complex weight =
                lp16_inv_4pi * sw[j] * (long double complex)sigma[j] * d.inverse * d.inverse;
            long double complex f, b;
            radial_factors(wave * d.distance, &f, gd ? &b : NULL);
            if (gs) {
                for (int a = 0; a < 3; ++a) single[a] -= weight * f * d.direction[a];
            }
            if (gd) {
                const double *normal = sn + 3*j;
                long double projection = lp16_dot3(d.direction, normal);
                for (int a = 0; a < 3; ++a) {
                    long double complex term = weight * (f*normal[a] - b*projection*d.direction[a]);
                    // Maue subtracts the Laplace gradient of 1, even at nonzero k.
                    if (sigma_x) term -= lp16_inv_4pi * sw[j] * (long double complex)sigma_x[t]
                        * d.inverse * d.inverse * (normal[a] - 3*projection*d.direction[a]);
                    double_layer[a] += term * d.inverse;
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
