#include "geometry.h"
#include "laplace_backend.h"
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

    enum { block = 320 };  // At most 25 KiB of packed sources in L1.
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

        // Two targets share the four-source vectors. DLPn already fills the
        // FMA pipelines, so use hardware sqrt for both of its targets.
        enum { tile = 2 };
        for (size_t t = 0; t < m; t += tile) {
            vec target[tile][3], nt[tile][3] = {0}, s[tile][3] = {0}, d[tile][3] = {0};
            size_t idx[tile];
            for (int h = 0; h < tile; ++h) {
                idx[h] = t+h < m ? t+h : t;
                for (int a = 0; a < 3; ++a) {
                    target[h][a] = _mm256_set1_pd(tx[3*idx[h]+a]);
                    if (tn) nt[h][a] = _mm256_set1_pd(tn[3*idx[h]+a]);
                }
            }
            for (size_t j = 0; j < count; j += 4) {
                #pragma GCC unroll 2
                for (int h = 0; h < tile; ++h) {
                    vec r[3], f[3], ns[3] = {0};
                    for (int a = 0; a < 3; ++a) {
                        r[a] = target[h][a] - _mm256_load_pd(x[a]+j);
                        f[a] = _mm256_load_pd(q[a]+j);
                        if (ud) ns[a] = _mm256_load_pd(normal[a]+j);
                        if (sigma_x) f[a] = (f[a] - sigma_x[3*idx[h]+a])*_mm256_load_pd(w+j);
                    }
                    vec inv = lp16_inverse_distance(dot(r, r), h && !(tn && ud));
                    vec inv2 = inv*inv;
                    if (!tn || us) {
                        vec radial = dot(r, f)*inv*inv2;
                        if (!tn && us) {
                            for (int a = 0; a < 3; ++a)
                                s[h][a] = _mm256_fmadd_pd(r[a], radial, _mm256_fmadd_pd(f[a], inv, s[h][a]));
                        }
                        // DLP and SLPn use opposite signs and different normals.
                        if (tn || ud) {
                            vec b = (tn ? -3.0 : 6.0)*radial*(dot(r, tn ? nt[h] : ns)*inv2);
                            vec *sum = tn ? s[h] : d[h];
                            for (int a = 0; a < 3; ++a) sum[a] = _mm256_fmadd_pd(r[a], b, sum[a]);
                        }
                    }
                    if (tn && ud) {
                        // Fold the unit-direction factors into the coefficients.
                        vec rt = dot(r, nt[h]), rn = dot(r, ns), rf = dot(r, f);
                        vec scale_n = 3.0*rt*inv2;
                        vec cn = scale_n*rf, cf = scale_n*rn, ct = 2.0*dot(ns, f);
                        vec cr = inv2*(3.0*_mm256_fmadd_pd(rn, dot(nt[h], f), dot(nt[h], ns)*rf) - 10.0*rn*cn);
                        for (int a = 0; a < 3; ++a) {
                            vec v = _mm256_fmadd_pd(r[a], cr, nt[h][a]*ct);
                            v = _mm256_fmadd_pd(ns[a], cn, v);
                            v = _mm256_fmadd_pd(f[a], cf, v);
                            d[h][a] = _mm256_fmadd_pd(v, inv*inv2, d[h][a]);
                        }
                    }
                }
            }
            for (int h = 0; h < tile && t+h < m; ++h) {
                for (int a = 0; a < 3; ++a) {
                    if (us) us[3*(t+h)+a] += sum4(s[h][a]);
                    if (ud) ud[3*(t+h)+a] += sum4(d[h][a]);
                }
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
    if (!ud) {
        if (stokes_avx2(m, tx, NULL, n, sx, sn, sw, sigma, NULL, us, NULL)) return 0;
    } else if (!us) {
        if (stokes_avx2(m, tx, NULL, n, sx, sn, sw, sigma, NULL, NULL, ud)) return 0;
    } else if (stokes_avx2(m, tx, NULL, n, sx, sn, sw, sigma, NULL, us, ud)) return 0;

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

static inline void cross(vec c[3], const vec x[3], const vec y[3])
{
    for (int i = 0; i < 3; ++i) c[i] = x[(i+1)%3]*y[(i+2)%3] - x[(i+2)%3]*y[(i+1)%3];
}

// Adds one edge's part of the double layer's traction at a target. fe has the density, the normal and the density's
// normal derivative at the n nodes, w3 and w5 the weights of 1/R^3 and 1/R^5.
int lp16_sto3ddlpn_edge_r64(int64_t n, const double *tx, const double *tn, const double *fx, const double *sx,
                            const double *dsx, const double *fe, const double *w3, const double *w5, double *line)
{
    if (n % 4 || !lp16_x86_avx2_enabled()) return 1;
    vec sum[3] = {{0}}, a[3];
    for (int c = 0; c < 3; ++c) a[c] = _mm256_set1_pd(tn[c]);
    for (int64_t k = 0; k < n; k += 4) {
        vec r[3], t[3], f[3], normal[3], g[3], rt[3], q[3], ng[3];
        for (int c = 0; c < 3; ++c) {
            const double *x = sx + 3*k + c, *y = dsx + 3*k + c, *v = fe + 9*k + c;
            r[c] = _mm256_setr_pd(x[0], x[3], x[6], x[9]) - tx[c];
            t[c] = _mm256_setr_pd(y[0], y[3], y[6], y[9]);
            f[c] = _mm256_setr_pd(v[0], v[9], v[18], v[27]) - fx[c];
            normal[c] = _mm256_setr_pd(v[3], v[12], v[21], v[30]);
            g[c] = _mm256_setr_pd(v[6], v[15], v[24], v[33]);
        }
        cross(rt, r, t);
        cross(q, t, f);
        cross(ng, normal, g);
        const vec inv = 1.0/_mm256_sqrt_pd(dot(r, r)), inv2 = inv*inv, ra = dot(r, a);
        const vec third = _mm256_loadu_pd(w3+k)*(inv*inv2), fifth = _mm256_loadu_pd(w5+k)*(inv*inv2*inv2);
        const vec cr = (dot(a, q) - 2.0*ra*dot(ng, t))*third - 6.0*ra*dot(f, rt)*fifth;
        const vec crt = (2.0*ra*dot(normal, g) - dot(a, f))*third, cq = ra*third, cf = dot(a, rt)*third;
        for (int c = 0; c < 3; ++c) sum[c] += cr*r[c] + crt*rt[c] + cq*q[c] - cf*f[c];
    }
    for (int c = 0; c < 3; ++c) line[c] += sum4(sum[c]);
    return 0;
}

int lp16_sto3dn_backend_r64(int64_t m, const double *tx, const double *tn, int64_t n,
                           const double *sx, const double *sn, const double *sw,
                           const double *sigma, const double *sigma_x, double *us, double *ud)
{
    if (!lp16_valid_counts(m, n, 3 * sizeof(double))) return 2;
    if (!ud) {
        if (stokes_avx2(m, tx, tn, n, sx, sn, sw, sigma, sigma_x, us, NULL)) return 0;
    } else if (!us) {
        if (stokes_avx2(m, tx, tn, n, sx, sn, sw, sigma, sigma_x, NULL, ud)) return 0;
    } else if (stokes_avx2(m, tx, tn, n, sx, sn, sw, sigma, sigma_x, us, ud)) return 0;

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

// Six symmetric entries in xx, xy, xz, yy, yz, zz order, or all nine
// column-major entries for DLP traction with independent normals.
enum stokes_layer { SLP, DLP, SLPN, DLPN };

static inline __attribute__((always_inline))
void matrix_weight(enum stokes_layer op, const vec t[3], const vec a[3], int j,
                   const double *sx, const double *sn, const double *sw, vec h[9])
{
    const vec one = _mm256_set1_pd(1);
    vec d[3];
    for (int k = 0; k < 3; ++k) d[k] = t[k]-sx[3*j+k];
    const vec rr = dot(d,d), keep = _mm256_cmp_pd(rr,_mm256_set1_pd(1e-300),_CMP_GT_OQ);
    const vec inv = _mm256_and_pd(keep,one/_mm256_sqrt_pd(_mm256_blendv_pd(one,rr,keep)));
    for (int k = 0; k < 3; ++k) d[k] *= inv;
    const double w = (double)lp16_inv_4pi*sw[j];
    if (op == DLPN) {
        const double *n = sn+3*j;
        const vec da = dot(d,a), dn = d[0]*n[0]+d[1]*n[1]+d[2]*n[2];
        const vec an = a[0]*n[0]+a[1]*n[1]+a[2]*n[2], diag = da*dn;
        const vec scale = w*(inv*inv)*inv;
        for (int col = 0; col < 3; ++col) {
            const vec b = (an-10.0*diag)*d[col]+dn*a[col], p = da*d[col];
            for (int row = 0; row < 3; ++row) {
                vec v = d[row]*b+n[row]*p;
                if (row == col) v += diag;
                h[3*col+row] = scale*(2.0*a[row]*n[col]+3.0*v);
            }
        }
        return;
    }
    vec scale = (0.5*w)*inv;
    if (op == DLP) {
        const double *n = sn+3*j;
        scale = (3.0*w)*(inv*inv)*(d[0]*n[0]+d[1]*n[1]+d[2]*n[2]);
    }
    if (op == SLPN) scale = (-3.0*w)*(inv*inv)*dot(d,a);
    int q = 0;
    for (int row = 0; row < 3; ++row)
        for (int col = row; col < 3; ++col)
            h[q++] = scale*(d[row]*d[col]+(op == SLP && row == col ? 1.0 : 0.0));
}

static inline __attribute__((always_inline))
void paired_matrix(enum stokes_layer op, int64_t m, const double *tx, const double *tn, int64_t n,
                   const double *sx, const double *sn, const double *sw, const int *pair_a, const int *pair_b,
                   int neven, int nodd, double *k)
{
    if (m <= 0 || n <= 0) return;
    const int width = op == DLPN ? 9 : 6;
    for (int j = 0; j < neven; ++j) {
        double *even = k+width*m*j;
        for (int64_t i = 0; i < m; i += 4) {
            const int live = m-i < 4 ? (int)(m-i) : 4;
            vec t[3], a[3] = {0}, f[9], g[9];
            for (int c = 0; c < 3; ++c) {
                const double *p = tx+3*i+c;
                t[c] = _mm256_setr_pd(p[0],p[live>1 ? 3 : 0],p[live>2 ? 6 : 0],p[live>3 ? 9 : 0]);
                if (tn) {
                    p = tn+3*i+c;
                    a[c] = _mm256_setr_pd(p[0],p[live>1 ? 3 : 0],p[live>2 ? 6 : 0],p[live>3 ? 9 : 0]);
                }
            }
            matrix_weight(op,t,a,pair_a[j]-1,sx,sn,sw,f);
            if (j < nodd) {
                matrix_weight(op,t,a,pair_b[j]-1,sx,sn,sw,g);
                for (int c = 0; c < width; ++c) {
                    const vec diff = f[c]-g[c];
                    f[c] += g[c];
                    g[c] = diff;
                }
            }
            for (int l = 0; l < live; ++l)
                for (int c = 0; c < width; ++c) {
                    const int64_t row = width*(i+l)+c;
                    even[row] = f[c][l];
                    if (j < nodd) even[width*m*neven+row] = g[c][l];
                }
        }
    }
}

int lp16_sto3dslp_paired_matrix_r64(int64_t m, const double *tx, int64_t n,
        const double *sx, const double *sw, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(SLP,m,tx,NULL,n,sx,NULL,sw,pair_a,pair_b,neven,nodd,k);
    return 0;
}

int lp16_sto3ddlp_paired_matrix_r64(int64_t m, const double *tx, int64_t n,
        const double *sx, const double *sn, const double *sw, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(DLP,m,tx,NULL,n,sx,sn,sw,pair_a,pair_b,neven,nodd,k);
    return 0;
}

int lp16_sto3dslpn_paired_matrix_r64(int64_t m, const double *tx, const double *tn, int64_t n,
        const double *sx, const double *sw, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(SLPN,m,tx,tn,n,sx,NULL,sw,pair_a,pair_b,neven,nodd,k);
    return 0;
}

int lp16_sto3ddlpn_paired_matrix_r64(int64_t m, const double *tx, const double *tn, int64_t n,
        const double *sx, const double *sn, const double *sw, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(DLPN,m,tx,tn,n,sx,sn,sw,pair_a,pair_b,neven,nodd,k);
    return 0;
}
