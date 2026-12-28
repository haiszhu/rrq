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

// 1/R, or 1/R^5 for power 5, from R^2 for two vectors at once. They share one estimate y of 1/R with 12 bits: the upper halves of the
// doubles become floats by a shift and another bias, and y goes back the same way. With h = 1 - R^2 y^2, |h| < H = 7.4e-4,
// R^(-p) = y^p (1-h)^(-p/2). The series goes to h^4, for p = 5 with h^5 replaced by 5/4 H^2 h^3 - 5/16 H^4 h, and leaves 2e-16.
// R^2 has to be a normal float, which range = {least, most} of the shifted halves shows afterwards.
static inline __attribute__((always_inline))
void inverse_powers(int power, vec r[2], __m256i range[2])
{
    const __m256i bias = _mm256_set1_epi32(896 << 20), zero = _mm256_setzero_si256();
    const __m256i high = _mm256_sub_epi32(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castpd_ps(r[0]), _mm256_castpd_ps(r[1]), 0xDD)), bias);
    const __m256 e = _mm256_rsqrt_ps(_mm256_castsi256_ps(_mm256_slli_epi32(high, 3)));
    const __m256i back = _mm256_add_epi32(_mm256_srli_epi32(_mm256_castps_si256(e), 3), bias);
    const double H2 = 7.4e-4*7.4e-4, five = 3003./256;
    const double c[4] = {power == 5 ? 5./2 - five*5/16*H2*H2 : 1./2, power == 5 ? 35./8 : 3./8,
                         power == 5 ? 105./16 + five*5/4*H2 : 5./16, power == 5 ? 1155./128 : 35./128};
    range[0] = _mm256_min_epu32(high, range[0]);
    range[1] = _mm256_max_epu32(high, range[1]);
    #pragma GCC unroll 2
    for (int k = 0; k < 2; ++k) {
        const vec y = _mm256_castsi256_pd(k ? _mm256_unpackhi_epi32(zero, back) : _mm256_unpacklo_epi32(zero, back)), y2 = y*y;
        const vec h = _mm256_fnmadd_pd(r[k], y2, _mm256_set1_pd(1)), z = power == 5 ? (vec)(y*(y2*y2)) : y;
        vec p = _mm256_fmadd_pd(h, _mm256_set1_pd(c[3]), _mm256_set1_pd(c[2]));
        p = _mm256_fmadd_pd(h, p, _mm256_set1_pd(c[1]));
        p = _mm256_fmadd_pd(h, p, _mm256_set1_pd(c[0]));
        r[k] = _mm256_fmadd_pd(z*h, p, z);
    }
}
// The same with a division and a root for any R^2, and 0 for a node on the target.
static inline vec inverse_power(int power, vec rr)
{
    const vec one = _mm256_set1_pd(1), keep = _mm256_cmp_pd(rr, _mm256_set1_pd(1e-300), _CMP_GT_OQ);
    const vec inv = _mm256_and_pd(keep, one/_mm256_sqrt_pd(_mm256_blendv_pd(one, rr, keep)));
    return power == 5 ? (vec)(inv*(inv*inv)*(inv*inv)) : inv;
}

// h(width) of four targets to out(width,4).
static inline __attribute__((always_inline))
void store_targets(int width, const vec *h, double *out)
{
    if (width == 6) {
        vec lo[3], hi[3];
        #pragma GCC unroll 3
        for (int q = 0; q < 3; ++q) { lo[q] = _mm256_unpacklo_pd(h[2*q], h[2*q+1]); hi[q] = _mm256_unpackhi_pd(h[2*q], h[2*q+1]); }
        _mm256_storeu_pd(out, _mm256_permute2f128_pd(lo[0], lo[1], 0x20));
        _mm256_storeu_pd(out+4, _mm256_permute2f128_pd(lo[2], hi[0], 0x20));
        _mm256_storeu_pd(out+8, _mm256_permute2f128_pd(hi[1], hi[2], 0x20));
        _mm256_storeu_pd(out+12, _mm256_permute2f128_pd(lo[0], lo[1], 0x31));
        _mm256_storeu_pd(out+16, _mm256_permute2f128_pd(lo[2], hi[0], 0x31));
        _mm256_storeu_pd(out+20, _mm256_permute2f128_pd(hi[1], hi[2], 0x31));
        return;
    }
    #pragma GCC unroll 2
    for (int q = 0; q < 8; q += 4) {
        const vec l0 = _mm256_unpacklo_pd(h[q], h[q+1]), h0 = _mm256_unpackhi_pd(h[q], h[q+1]);
        const vec l1 = _mm256_unpacklo_pd(h[q+2], h[q+3]), h1 = _mm256_unpackhi_pd(h[q+2], h[q+3]);
        _mm256_storeu_pd(out+q, _mm256_permute2f128_pd(l0, l1, 0x20));
        _mm256_storeu_pd(out+q+9, _mm256_permute2f128_pd(h0, h1, 0x20));
        _mm256_storeu_pd(out+q+18, _mm256_permute2f128_pd(l0, l1, 0x31));
        _mm256_storeu_pd(out+q+27, _mm256_permute2f128_pd(h0, h1, 0x31));
    }
    const __m128d low = _mm256_castpd256_pd128(h[8]), high = _mm256_extractf128_pd(h[8], 1);
    _mm_storel_pd(out+8, low); _mm_storeh_pd(out+17, low); _mm_storel_pd(out+26, high); _mm_storeh_pd(out+35, high);
}

// K(a)+K(b) and K(a)-K(b) at four targets, with d = target-source not scaled by 1/R, the weights w and n = w normal:
//   SLP    w/(8 pi) (I/R + d d^T/R^3);
//   DLP    3/(4 pi) (d.n) d d^T/R^5, and SLPn -3w/(4 pi) (d.a) d d^T/R^5 with the target's normal a;
//   DLPn   1/(4 pi) (2 a n^T/R^3 + 3 (d ((a.n - 10 (d.a)(d.n)/R^2) d + (d.n) a)^T + (d.a) n d^T + (d.a)(d.n) I)/R^5).
// inv has 1/R for SLP and DLPn, 1/R^5 for the others.
static inline __attribute__((always_inline))
void node_pair(enum stokes_layer op, const vec d[2][3], const vec a[3], const double n[2][3], const double w[2], const vec inv[2],
               vec sum[9], vec diff[9])
{
    vec iso[2] = {{0}}, col[2][3], p[2][3], q[2][3];
    #pragma GCC unroll 2
    for (int k = 0; k < 2; ++k) {
        vec s, normal[3] = {{0}};
        if (op == DLP || op == DLPN) { for (int c = 0; c < 3; ++c) normal[c] = _mm256_set1_pd(n[k][c]); }
        if (op == SLP) {
            iso[k] = w[k]*inv[k];
            s = iso[k]*(inv[k]*inv[k]);
        } else if (op == SLPN) {
            s = dot(d[k], a)*(w[k]*inv[k]);
        } else if (op == DLP) {
            s = dot(d[k], normal)*inv[k];
        } else {
            const vec inv2 = inv[k]*inv[k], third = inv[k]*inv2, fifth = third*inv2;
            const vec dn = dot(d[k], normal), g = fifth*dot(d[k], a);
            s = fifth*dn;
            iso[k] = g*dn;
            const vec along = _mm256_fnmadd_pd(10.0*inv2, iso[k], fifth*dot(a, normal));
            #pragma GCC unroll 3
            for (int c = 0; c < 3; ++c) {
                col[k][c] = _mm256_fmadd_pd(along, d[k][c], s*a[c]);
                p[k][c] = g*d[k][c];
                q[k][c] = third*(2./3*n[k][c]);
            }
        }
        if (op != DLPN) {
            #pragma GCC unroll 3
            for (int c = 0; c < 3; ++c) col[k][c] = s*d[k][c];
        }
    }
    const vec plus = iso[0] + iso[1], minus = iso[0] - iso[1];
    int at = 0;
    #pragma GCC unroll 3
    for (int c = 0; c < 3; ++c)
        #pragma GCC unroll 3
        for (int r = op == DLPN ? 0 : c; r < 3; ++r) {
            vec u, v;
            if (op == DLPN) {
                const vec f = _mm256_fmadd_pd(d[0][r], col[0][c], n[0][r]*p[0][c]), g = _mm256_fmadd_pd(d[1][r], col[1][c], n[1][r]*p[1][c]);
                u = _mm256_fmadd_pd(a[r], q[0][c] + q[1][c], f + g);
                v = _mm256_fmadd_pd(a[r], q[0][c] - q[1][c], f - g);
            } else {
                const vec g = d[1][r]*col[1][c];
                u = _mm256_fmadd_pd(d[0][r], col[0][c], g);
                v = _mm256_fmsub_pd(d[0][r], col[0][c], g);
            }
            sum[at] = (op == SLP || op == DLPN) && r == c ? (vec)(u + plus) : u;
            diff[at++] = (op == SLP || op == DLPN) && r == c ? (vec)(v + minus) : v;
        }
}

static inline __attribute__((always_inline))
void paired_matrix(enum stokes_layer op, int64_t m, const double *tx, const double *tn, int64_t n,
                   const double *sx, const double *sn, const double *sw, const int *pair_a, const int *pair_b,
                   int neven, int nodd, double *k)
{
    if (m <= 0 || n <= 0) return;
    enum { block = 256 };
    const int width = op == DLPN ? 9 : 6, power = op == DLP || op == SLPN ? 5 : 1;
    const double scale = (double)lp16_inv_4pi*(op == SLP ? 0.5 : op == SLPN ? -3.0 : 3.0);
    _Alignas(32) double t[3][block], a[3][block];
    struct { vec d[2][3], r[2]; } v[block/4];
    for (int64_t first = 0; first < m; first += block) {
        const int count = m-first < block ? (int)(m-first) : block;
        // The targets by component. A partial vector repeats the last one.
        for (int i = 0; i < (count+3)/4*4; ++i) {
            const int64_t l = first + (i < count ? i : count-1);
            for (int c = 0; c < 3; ++c) { t[c][i] = tx[3*l+c]; if (tn) a[c][i] = tn[3*l+c]; }
        }
        for (int j = 0; j < neven; ++j) {
            const int paired = j < nodd, node[2] = {pair_a[j]-1, paired ? pair_b[j]-1 : pair_a[j]-1};
            double *even = k+width*(m*j+first), *odd = even+width*m*neven, w[2], normal[2][3] = {{0}};
            const double *const x[2] = {sx+3*node[0], sx+3*node[1]};
            for (int h = 0; h < 2; ++h) {
                w[h] = (paired ? 1 : 0.5)*scale*sw[node[h]];        // a node alone is its own partner
                if (sn) for (int c = 0; c < 3; ++c) normal[h][c] = w[h]*sn[3*node[h]+c];
            }
            // The distances and their powers first: they take long, and in one loop with the rest it would wait for them.
            __m256i range[2] = {_mm256_set1_epi32(-1), _mm256_setzero_si256()};
            for (int i = 0; i < count; i += 4) {
                #pragma GCC unroll 2
                for (int h = 0; h < 2; ++h) {
                    vec d[3];
                    #pragma GCC unroll 3
                    for (int c = 0; c < 3; ++c) v[i/4].d[h][c] = d[c] = _mm256_load_pd(t[c]+i) - x[h][c];
                    v[i/4].r[h] = dot(d, d);
                }
                inverse_powers(power, v[i/4].r, range);
            }
            const __m256i least = _mm256_set1_epi32(1 << 20), most = _mm256_set1_epi32((255 << 20) - 1);
            if (_mm256_movemask_epi8(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_max_epu32(range[0], least), range[0]),
                                                      _mm256_cmpeq_epi32(_mm256_min_epu32(range[1], most), range[1]))) != -1)
                for (int i = 0; i < count; i += 4) for (int h = 0; h < 2; ++h) v[i/4].r[h] = inverse_power(power, dot(v[i/4].d[h], v[i/4].d[h]));
            for (int i = 0; i < count; i += 4) {
                vec an[3] = {{0}}, sum[9], diff[9];
                if (tn) { for (int c = 0; c < 3; ++c) an[c] = _mm256_load_pd(a[c]+i); }
                node_pair(op, (const vec (*)[3])v[i/4].d, an, (const double (*)[3])normal, w, v[i/4].r, sum, diff);
                if (i+4 <= count) {
                    store_targets(width, sum, even+width*i);
                    if (paired) store_targets(width, diff, odd+width*i);
                } else {
                    double part[36];
                    store_targets(width, sum, part);
                    memcpy(even+width*i, part, width*(count-i)*sizeof *part);
                    store_targets(width, diff, part);
                    if (paired) memcpy(odd+width*i, part, width*(count-i)*sizeof *part);
                }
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
