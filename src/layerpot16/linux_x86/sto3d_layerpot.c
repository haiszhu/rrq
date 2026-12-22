#include "geometry.h"
#include <immintrin.h>
#include <string.h>

#pragma GCC target("avx2,fma")

typedef __m256d vec;

static inline vec dot(const vec x[3], const vec y[3])
{
    return _mm256_fmadd_pd(x[2], y[2], _mm256_fmadd_pd(x[1], y[1], x[0]*y[0]));
}

static inline double sum4(vec v)
{
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return s[0] + s[1];
}

// Keep the extended-range sums below for data that could overflow or
// underflow the FP64 distance powers or the packed weight times density.
static int in_range(const double *v, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        double a = fabs(v[i]);
        if (a > 0x1p120 || (a != 0 && a < 0x1p-120)) return 0;
    }
    return 1;
}

// Like the NEON direct kernels, pack weighted sources once per block.
// One vector holds four sources. A partial vector repeats a valid point
// with zero weight so it needs no separate kernel.
static inline __attribute__((always_inline))
int stokes_avx2(size_t m, const double *tx, const double *tn, size_t n,
                const double *sx, const double *sn, const double *sw, const double *sigma,
                const double *sigma_x, double *us, double *ud)
{
    if (!m) return 1;
    if (!n || (sigma_x && us)) return 0;
    if (!in_range(tx, 3*m) || !in_range(sx, 3*n) || !in_range(sw, n) ||
        !in_range(sigma, 3*n) || (sigma_x && !in_range(sigma_x, 3*m))) return 0;

    enum { block = 384 };  // At most 30 KiB of packed sources in L1.
    _Alignas(32) double x[3][block], normal[3][block], q[3][block], w[block];
    const double scale = (double)lp16_inv_4pi * (tn ? 1 : 0.5);
    if (us) memset(us, 0, 3*m*sizeof(double));
    if (ud) memset(ud, 0, 3*m*sizeof(double));

    for (size_t start = 0; start < n; start += block) {
        size_t count = n-start < block ? n-start : block;
        for (size_t j = 0; j < (count+3)/4*4; ++j) {
            size_t i = start + (j < count ? j : 0);
            double weight = j < count ? sw[i]*scale : 0;
            // DLPn with sigma_x subtracts the target density before weighting.
            if (sigma_x) w[j] = weight;
            for (int a = 0; a < 3; ++a) {
                x[a][j] = sx[3*i+a];
                if (ud) normal[a][j] = sn[3*i+a];
                q[a][j] = sigma_x ? sigma[3*i+a] : weight*sigma[3*i+a];
            }
        }

        for (size_t t = 0; t < m; ++t) {
            vec target[3], nt[3] = {0}, s[3] = {0}, d[3] = {0};
            for (int a = 0; a < 3; ++a) {
                target[a] = _mm256_set1_pd(tx[3*t+a]);
                if (tn) nt[a] = _mm256_set1_pd(tn[3*t+a]);
            }
            for (size_t j = 0; j < count; j += 4) {
                vec r[3], f[3], ns[3] = {0};
                for (int a = 0; a < 3; ++a) {
                    r[a] = target[a] - _mm256_load_pd(x[a]+j);
                    f[a] = _mm256_load_pd(q[a]+j);
                    if (ud) ns[a] = _mm256_load_pd(normal[a]+j);
                    if (sigma_x) f[a] = (f[a] - sigma_x[3*t+a])*_mm256_load_pd(w+j);
                }
                vec inv = _mm256_set1_pd(1) / _mm256_sqrt_pd(dot(r, r));
                vec inv2 = inv*inv;
                if (!tn || us) {
                    vec radial = dot(r, f)*inv*inv2;
                    if (!tn && us) {
                        for (int a = 0; a < 3; ++a)
                            s[a] = _mm256_fmadd_pd(r[a], radial, _mm256_fmadd_pd(f[a], inv, s[a]));
                    }
                    // DLP and SLPn use opposite signs and different normals.
                    if (tn || ud) {
                        vec b = (tn ? -3.0 : 6.0)*radial*(dot(r, tn ? nt : ns)*inv2);
                        vec *sum = tn ? s : d;
                        for (int a = 0; a < 3; ++a) sum[a] = _mm256_fmadd_pd(r[a], b, sum[a]);
                    }
                }
                if (tn && ud) {
                    // DLPn uses the unit direction and four vector coefficients.
                    for (int a = 0; a < 3; ++a) r[a] *= inv;
                    vec rt = dot(r, nt), rn = dot(r, ns), rf = dot(r, f);
                    vec cn = 3.0*rt*rf, cf = 3.0*rt*rn, ct = 2.0*dot(ns, f);
                    vec cr = 3.0*_mm256_fmadd_pd(rn, dot(nt, f), dot(nt, ns)*rf) - 10.0*rn*cn;
                    for (int a = 0; a < 3; ++a) {
                        vec v = _mm256_fmadd_pd(r[a], cr, nt[a]*ct);
                        v = _mm256_fmadd_pd(ns[a], cn, v);
                        v = _mm256_fmadd_pd(f[a], cf, v);
                        d[a] = _mm256_fmadd_pd(v, inv*inv2, d[a]);
                    }
                }
            }
            for (int a = 0; a < 3; ++a) {
                if (us) us[3*t+a] += sum4(s[a]);
                if (ud) ud[3*t+a] += sum4(d[a]);
            }
        }
    }
    return 1;
}

int lp16_sto3d_backend_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                          const double *sn, const double *sw, const double *sigma,
                          double *us, double *ud)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;
    if (stokes_avx2(m, tx, NULL, n, sx, sn, sw, sigma, NULL, us, ud)) return 0;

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
    if (stokes_avx2(m, tx, tn, n, sx, sn, sw, sigma, sigma_x, us, ud)) return 0;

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
