#ifndef LP16_X86_LAPLACE_BACKEND_H
#define LP16_X86_LAPLACE_BACKEND_H

#include <stddef.h>
#include <stdint.h>

typedef int lp16_laplace_kernel(int64_t m, const double *tx, int64_t n, const double *sx,
                               const double *sn, const double *sw, const double *rho,
                               double *single, double *double_layer);

lp16_laplace_kernel lp16_lap3d_scalar_r64;
lp16_laplace_kernel lp16_lap3dn_scalar_r64;
lp16_laplace_kernel lp16_lap3d_backend_r64;
typedef int lp16_laplace_derivative(int64_t m, const double *tx, int64_t n, const double *sx,
                                    const double *sn, const double *sw, const double *rho,
                                    const double *sigma_x, double *single, double *double_layer);

lp16_laplace_derivative lp16_lap3dn_backend_r64;
lp16_laplace_derivative lp16_lap3dn_shifted_r64;

int lp16_x86_avx2_enabled(void);
int lp16_laplace_avx2(size_t m, const double *tx, size_t n, const double *sx, const double *sn,
                     const double *q, double *single, double *double_layer, int gradient);
void lp16_lap3ddlpnn_avx2_r64(int64_t m, const double *tx, int64_t n, const double *sx, const double *sn,
                              const double *sw, const double *sigma, double *restrict hd);
void lp16_interpolate136_avx2(size_t n, const double *p, const double *sigma, double *rho);

#endif
