#include <complex.h>
#include <immintrin.h>
#include <string.h>

#include "geometry.h"

#pragma GCC target("avx2,fma")

typedef __m256d vec;
typedef struct { vec re, im; } complex4;

static inline double sum4(vec v)
{
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return s[0] + s[1];
}

// Four-wide GNU libm vector functions on Linux x86-64.
extern vec exp4(vec) __asm__("_ZGVdN4v_exp");
extern vec sin4(vec) __asm__("_ZGVdN4v_sin");
extern vec cos4(vec) __asm__("_ZGVdN4v_cos");

// sin(t), cos(t), sin(t)-t cos(t) and 3(sin(t)-t cos(t))-t^2 sin(t).
// Keep the cubic and quintic imaginary parts even for tiny wavenumbers.
static inline void phase4(vec t, vec *s, vec *c, vec *f, vec *b)
{
    // q = (sin(t)-t cos(t))/t^3 and h = (3t^3 q - t^2 sin(t))/t^5.
    const double sinc[] = {1, -1./6, 1./120, -1./5040, 1./362880, -1./39916800, 1./6227020800,
        -1./1307674368000, 1./355687428096000, -1./121645100408832000};
    vec u = t*t, p = {0}, q = {0}, h = {0};
    #pragma GCC unroll 10
    for (int i = 9; i >= 0; --i) {
        p = _mm256_fmadd_pd(p, u, _mm256_set1_pd(sinc[i]));
        q = _mm256_fmadd_pd(q, u, _mm256_set1_pd(sinc[i]/(2*i+3)));
        if (b) h = _mm256_fmadd_pd(h, u, _mm256_set1_pd(sinc[i]/((2*i+3)*(2*i+5))));
    }
    *s = t*p;
    *c = _mm256_fnmadd_pd(u, q, p);
    *f = t*u*q;
    if (b) *b = t*u*u*h;
    // Blend only the large lanes so mixed vectors retain the series limits.
    vec large = _mm256_cmp_pd(u, _mm256_set1_pd(1.25*1.25), _CMP_GT_OQ);
    if (__builtin_expect(_mm256_movemask_pd(large), 0)) {
        *s = _mm256_blendv_pd(*s, sin4(t), large);
        *c = _mm256_blendv_pd(*c, cos4(t), large);
        *f = _mm256_blendv_pd(*f, _mm256_fnmadd_pd(t, *c, *s), large);
        if (b) *b = _mm256_blendv_pd(*b, _mm256_fnmadd_pd(u, *s, 3.0 * (*f)), large);
    }
}

static inline complex4 product(vec re, vec im, vec wr, vec wi)
{
    return (complex4){_mm256_fmsub_pd(re, wr, im*wi), _mm256_fmadd_pd(im, wr, re*wi)};
}

static int in_range(const double *v, size_t count)
{
    for (size_t j = 0; j < count; ++j) {
        double a = fabs(v[j]);
        if (a > 0x1p96 || (a != 0 && a < 0x1p-96)) return 0;
    }
    return 1;
}

// Pack four sources per vector, sharing the radial factors for joint S/D calls.
// Retain the extended-range sums below for extreme scales, phases and decay.
static inline __attribute__((always_inline))
int helm_avx2(size_t m, const double *tx, size_t n, const double *sx, const double *sn,
              const double *sw, double complex k, const double complex *sigma,
              const double complex *sigma_x, double complex *us, double complex *ud, int grad)
{
    if (!m) return 1;
    if (!ud) sigma_x = NULL;
    if (!n || !in_range(tx, 3*m) || !in_range(sx, 3*n) || !in_range(sw, n) ||
        !in_range((const double *)sigma, 2*n) || (sigma_x && !in_range((const double *)sigma_x, 2*m))) return 0;
    if (!in_range((const double *)&k, 2)) return 0;
    const double kr = creal(k), ki = cimag(k);
    const double k2 = kr*kr + ki*ki;
    // Bound |kr| before forming the exponential or powers of the phase.
    const double limit = 256.0*256.0 / fmax(k2, 0x1p-256);
    enum { block = 192 };  // 18 KiB including radial work arrays.
    _Alignas(32) double x[3][block], normal[3][block], qr[block], qi[block], w[block];
    int axes = grad ? 3 : 1;
    if (us) memset(us, 0, m*axes*sizeof(*us));
    if (ud) memset(ud, 0, m*axes*sizeof(*ud));

    for (size_t start = 0; start < n; start += block) {
        size_t count = n-start < block ? n-start : block;
        for (size_t j = 0; j < (count+7)/8*8; ++j) {
            // Repeat valid geometry with zero weight in the unused lanes.
            size_t i = start + (j < count ? j : 0);
            double weight = j < count ? sw[i]*(double)lp16_inv_4pi : 0;
            for (int a = 0; a < 3; ++a) {
                x[a][j] = sx[3*i+a];
                if (ud) normal[a][j] = sn[3*i+a];
            }
            qr[j] = weight*creal(sigma[i]);
            qi[j] = weight*cimag(sigma[i]);
            if (sigma_x) w[j] = weight;
        }

        for (size_t t = 0; t < m; ++t) {
            complex4 single[3] = {0}, dual[3] = {0};
            // Compute two four-source distance vectors before each pair of exp4 calls.
            // Keep the complex accumulators out of the vector libm calls.
            vec radius[block/4], inverse[block/4], weight[block/4];
            for (size_t base = 0; base < count; base += 8) {
                #pragma GCC unroll 2
                for (int h = 0; h < 2; ++h) {
                    size_t j = base + 4*h;
                    vec rr = {0};
                    for (int a = 0; a < 3; ++a) {
                        vec d = _mm256_set1_pd(tx[3*t+a]) - _mm256_load_pd(x[a]+j);
                        rr = _mm256_fmadd_pd(d, d, rr);
                    }
                    if (_mm256_movemask_pd(_mm256_cmp_pd(rr, _mm256_set1_pd(limit), _CMP_GT_OQ))) return 0;
                    vec r = _mm256_sqrt_pd(rr), inv = _mm256_set1_pd(1)/r;
                    radius[j/4] = r;
                    inverse[j/4] = inv;
                }
                #pragma GCC unroll 2
                for (int h = 0; h < 2; ++h) {
                    size_t v = base/4+h;
                    weight[v] = inverse[v];
                    if (ki != 0) weight[v] *= exp4(-ki*radius[v]);
                }
            }
            #pragma GCC unroll 2
            for (size_t j = 0; j < count; j += 4) {
                vec d[3], ns[3] = {0}, dn = {0};
                for (int a = 0; a < 3; ++a) {
                    d[a] = _mm256_set1_pd(tx[3*t+a]) - _mm256_load_pd(x[a]+j);
                    if (ud) {
                        ns[a] = _mm256_load_pd(normal[a]+j);
                        dn = _mm256_fmadd_pd(d[a], ns[a], dn);
                    }
                }
                vec r = radius[j/4], inv = inverse[j/4], scale = weight[j/4];
                vec theta = kr*r, beta = ki*r, s, c, f, b = {0};
                phase4(theta, &s, &c, &f, grad && ud ? &b : NULL);
                vec wr = scale*_mm256_load_pd(qr+j), wi = scale*_mm256_load_pd(qi+j);
                if (!grad && us) {
                    complex4 v = product(c, s, wr, wi);
                    single[0].re += v.re;
                    single[0].im += v.im;
                }
                if (!grad && !ud) continue;
                // F = (1-z) exp(z), z = -beta+i*theta. The weight includes exp(-beta)/r.
                vec fr = _mm256_fmadd_pd(theta, s, _mm256_fmadd_pd(beta, c, c));
                vec fi = _mm256_fmadd_pd(beta, s, f);
                vec inv2 = inv*inv;
                wr *= inv2;
                wi *= inv2;
                complex4 a = product(fr, fi, wr, wi);
                if (!grad) {
                    dual[0].re = _mm256_fmadd_pd(dn, a.re, dual[0].re);
                    dual[0].im = _mm256_fmadd_pd(dn, a.im, dual[0].im);
                    continue;
                }
                if (us) for (int l = 0; l < 3; ++l) {
                    single[l].re = _mm256_fnmadd_pd(d[l], a.re, single[l].re);
                    single[l].im = _mm256_fnmadd_pd(d[l], a.im, single[l].im);
                }
                if (ud) {
                    // B = (3-3z+z^2) exp(z). The target-density correction is Laplace.
                    vec br = _mm256_fmadd_pd(2.0*beta*theta, s, _mm256_fmadd_pd(beta*beta-theta*theta, c, 3.0*fr));
                    vec bi = _mm256_fmadd_pd(2.0*beta, f, _mm256_fmadd_pd(beta, _mm256_fmadd_pd(beta, s, s), b));
                    complex4 h = product(br, bi, wr, wi);
                    if (sigma_x) {
                        vec lap = _mm256_load_pd(w+j)*inv*inv2;
                        vec lr = lap*creal(sigma_x[t]), li = lap*cimag(sigma_x[t]);
                        a.re -= lr;
                        a.im -= li;
                        h.re -= 3.0*lr;
                        h.im -= 3.0*li;
                    }
                    h.re *= dn*inv2;
                    h.im *= dn*inv2;
                    for (int l = 0; l < 3; ++l) {
                        dual[l].re = _mm256_fnmadd_pd(d[l], h.re, _mm256_fmadd_pd(ns[l], a.re, dual[l].re));
                        dual[l].im = _mm256_fnmadd_pd(d[l], h.im, _mm256_fmadd_pd(ns[l], a.im, dual[l].im));
                    }
                }
            }
            for (int a = 0; a < axes; ++a) {
                if (us) us[t*axes+a] += CMPLX(sum4(single[a].re), sum4(single[a].im));
                if (ud) ud[t*axes+a] += CMPLX(sum4(dual[a].re), sum4(dual[a].im));
            }
        }
    }
    return 1;
}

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
    if (helm_avx2(m, tx, n, sx, sn, sw, *zk, sigma, NULL, us, ud, 0)) return 0;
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
    if (helm_avx2(m, tx, n, sx, sn, sw, *zk, sigma, sigma_x, gs, gd, 1)) return 0;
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

// Four targets per vector. Repeat the first target in unused tail lanes.
static inline vec target4(const double *x, int count)
{
    return _mm256_setr_pd(x[0], count > 1 ? x[3] : x[0],
                         count > 2 ? x[6] : x[0], count > 3 ? x[9] : x[0]);
}

double lp16_helm3ddlp_rmax_r64(int64_t m, const double *tx, const double *sx)
{
    vec maxrr = _mm256_setzero_pd();
    for (int64_t i = 0; i < m; i += 4) {
        int count = m-i < 4 ? m-i : 4;
        vec x = target4(tx+3*i, count), y = target4(tx+3*i+1, count), z = target4(tx+3*i+2, count);
        for (int j = 0; j < 136; ++j) {
            vec dx = x-sx[3*j], dy = y-sx[3*j+1], dz = z-sx[3*j+2];
            vec rr = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, dx*dx));
            maxrr = _mm256_max_pd(maxrr, rr);
        }
    }
    return sqrt(fmax(fmax(maxrr[0], maxrr[1]), fmax(maxrr[2], maxrr[3])));
}

static inline complex4 polynomial(const double complex *c, int n, vec u)
{
    complex4 v = {_mm256_set1_pd(creal(c[n-1])), _mm256_set1_pd(cimag(c[n-1]))};
    for (int i = n-2; i >= 0; --i) {
        v.re = _mm256_fmadd_pd(v.re, u, _mm256_set1_pd(creal(c[i])));
        v.im = _mm256_fmadd_pd(v.im, u, _mm256_set1_pd(cimag(c[i])));
    }
    return v;
}

enum layer { SLP, DLP, SLPN, DLPN };

// QR32 stores F-1 and sums the smooth term against sigma. The full-basis
// path applies F directly, rotating the Laplace rows for gradients.
static inline __attribute__((always_inline))
void split(enum layer op, int64_t m, const double *tx, const double *sx, const double *sn,
           const double *sw, double complex k, const double complex *sigma, double *phase,
           const double *rot, const double *lap, double complex *out)
{
    if (m <= 0) return;
    const int axes = op == SLP || op == DLP ? 1 : 3;
    const int64_t rows = op == DLPN ? 4*m : m, ld = cimag(k) == 0 ? rows : 2*rows;
    const double ksq = creal(k)*creal(k) + cimag(k)*cimag(k);
    const double complex k2 = k*k, step = ksq == 0 ? 0 : k2/ksq;
    double complex fc[10], gc[9], bc[10], hc[9], weight[136];

    // Series in |kr|^2, including the finite limits at coincident nodes.
    // F = cos(z) for SLP, cos(z)+z sin(z) otherwise. DLPn also uses
    // B = k^2 cos(z) and H = (i k^2 sin(z)/r - 3 G)/r^2, z = kr.
    double complex c = 1;
    for (int n = 0; n < 10; ++n) {
        fc[n] = (op == SLP ? 1 : 1-2*n)*c;
        if (op == DLPN) bc[n] = k2*c;
        if (n < 9) {
            gc[n] = I*k*c/(2*n+1);
            if (op != SLP) gc[n] *= k2/(2*n+3);
            if (op == DLPN) hc[n] = -k2*gc[n]/(2*n+5);
        }
        c *= -step/((2*n+1)*(2*n+2));
    }
    for (int j = 0; j < 136; ++j) {
        weight[j] = (double)lp16_inv_4pi*sw[j];
        if (!lap) weight[j] *= sigma[j];
    }

    for (int64_t i = 0; i < m; i += 4) {
        int count = m-i < 4 ? m-i : 4;
        __m256i mask = _mm256_cmpgt_epi64(_mm256_set1_epi64x(count), _mm256_setr_epi64x(0,1,2,3));
        vec target[3];
        complex4 sum[3] = {0};
        for (int a = 0; a < 3; ++a) target[a] = target4(tx+3*i+a, count);
        for (int j = 0; j < 136; ++j) {
            vec d[3], rr = {0}, dn = {0};
            for (int a = 0; a < 3; ++a) {
                d[a] = target[a]-sx[3*j+a];
                rr = _mm256_fmadd_pd(d[a], d[a], rr);
                if (sn) dn = _mm256_fmadd_pd(d[a], _mm256_set1_pd(sn[3*j+a]), dn);
            }
            vec phase2 = rr*ksq, u = _mm256_min_pd(phase2, _mm256_set1_pd(1));
            complex4 f = polynomial(fc+1, 9, u), g = polynomial(gc, 9, u), b, h;
            f.re = f.re*u + (lap ? 1.0 : 0.0);
            f.im *= u;
            if (op == DLPN) {
                b = polynomial(bc, 10, u);
                h = polynomial(hc, 9, u);
            }

            // The QR cutoff is 1.25. Only lanes above the series cutoff
            // of 1 need trigonometric functions, even in a mixed self batch.
            int large = _mm256_movemask_pd(_mm256_cmp_pd(phase2, _mm256_set1_pd(1), _CMP_GT_OQ));
            while (large) {
                int l = __builtin_ctz(large);
                large &= large-1;
                double r = sqrt(rr[l]);
                double complex z = k*r, s = csin(z), cs = ccos(z);
                double complex fv = (op == SLP ? cs : cs+z*s) - (lap ? 0.0 : 1.0);
                double complex gv = op == SLP ? I*s/r : I*(s-z*cs)/(r*r*r);
                f.re[l] = creal(fv); f.im[l] = cimag(fv);
                g.re[l] = creal(gv); g.im[l] = cimag(gv);
                if (op == DLPN) {
                    double complex bv = k2*cs, hv = (I*k2*s/r-3.0*gv)/rr[l];
                    b.re[l] = creal(bv); b.im[l] = cimag(bv);
                    h.re[l] = creal(hv); h.im[l] = cimag(hv);
                }
            }

            double *col = lap ? NULL : phase+j*ld+i;
            vec local[4];
            if (!lap) {
                _mm256_maskstore_pd(col, mask, f.re);
                if (ld != rows) _mm256_maskstore_pd(col+rows, mask, f.im);
            } else {
                const int blocks = op == DLPN ? 4 : axes;
                const double *src = lap+blocks*m*j+i;
                for (int a = 0; a < blocks; ++a) local[a] = _mm256_maskload_pd(src+a*m, mask);
            }
            for (int a = 0; a < axes; ++a) {
                complex4 v = g;
                if (op == DLP || op == SLPN) {
                    vec scale = op == DLP ? dn : -d[a];
                    v.re *= scale;
                    v.im *= scale;
                } else if (op == DLPN) {
                    v.re = _mm256_fmadd_pd(d[a]*dn, h.re, sn[3*j+a]*g.re);
                    v.im = _mm256_fmadd_pd(d[a]*dn, h.im, sn[3*j+a]*g.im);
                }
                double wr = creal(weight[j]), wi = cimag(weight[j]);
                if (!lap) {
                    if (op == DLPN) {
                        _mm256_maskstore_pd(col+(a+1)*m, mask, d[a]*b.re);
                        if (ld != rows) _mm256_maskstore_pd(col+rows+(a+1)*m, mask, d[a]*b.im);
                    }
                    sum[a].re += wr*v.re - wi*v.im;
                    sum[a].im += wr*v.im + wi*v.re;
                } else {
                    vec grad = local[0];
                    if (axes == 3) grad = rot[3*a]*local[0] + rot[3*a+1]*local[1] + rot[3*a+2]*local[2];
                    vec re = _mm256_fmadd_pd(grad, f.re, wr*v.re);
                    vec im = _mm256_fmadd_pd(grad, f.im, wr*v.im);
                    if (op == DLPN) {
                        re = _mm256_fmadd_pd(d[a]*local[3], b.re, re);
                        im = _mm256_fmadd_pd(d[a]*local[3], b.im, im);
                    }
                    for (int l = 0; l < count; ++l) out[axes*(m*j+i+l)+a] = CMPLX(re[l], im[l]);
                }
            }
        }
        if (!lap)
            for (int a = 0; a < axes; ++a)
                for (int l = 0; l < count; ++l) out[a*m+i+l] = CMPLX(sum[a].re[l], sum[a].im[l]);
    }
}

int lp16_helm3ddlp_split_apply_r64(int64_t m, const double *tx, const double *sx, const double *sn,
        const double *sw, const double complex *k, const double complex *sigma, double *phase, double complex *smooth)
{
    split(DLP, m, tx, sx, sn, sw, *k, sigma, phase, NULL, NULL, smooth);
    return 0;
}

int lp16_helm3dslp_split_apply_r64(int64_t m, const double *tx, const double *sx, const double *sw,
        const double complex *k, const double complex *sigma, double *phase, double complex *smooth)
{
    split(SLP, m, tx, sx, NULL, sw, *k, sigma, phase, NULL, NULL, smooth);
    return 0;
}

int lp16_helm3dslpn_split_apply_r64(int64_t m, const double *tx, const double *sx, const double *sw,
        const double complex *k, const double complex *sigma, double *phase, double complex *smooth)
{
    split(SLPN, m, tx, sx, NULL, sw, *k, sigma, phase, NULL, NULL, smooth);
    return 0;
}

int lp16_helm3ddlpn_split_apply_r64(int64_t m, const double *tx, const double *sx, const double *sn,
        const double *sw, const double complex *k, const double complex *sigma, double *phase, double complex *smooth)
{
    split(DLPN, m, tx, sx, sn, sw, *k, sigma, phase, NULL, NULL, smooth);
    return 0;
}

int lp16_helm3dslp_split_r64(int64_t m, const double *tx, const double *sx, const double *sw,
        const double complex *k, const double *lap, double complex *rows)
{
    split(SLP, m, tx, sx, NULL, sw, *k, NULL, NULL, NULL, lap, rows);
    return 0;
}

int lp16_helm3ddlp_split_r64(int64_t m, const double *tx, const double *sx, const double *sn,
        const double *sw, const double complex *k, const double *lap, double complex *rows)
{
    split(DLP, m, tx, sx, sn, sw, *k, NULL, NULL, NULL, lap, rows);
    return 0;
}

int lp16_helm3dslpn_split_r64(int64_t m, const double *tx, const double *sx, const double *sw,
        const double complex *k, const double *rot, const double *lap, double complex *rows)
{
    split(SLPN, m, tx, sx, NULL, sw, *k, NULL, NULL, rot, lap, rows);
    return 0;
}

int lp16_helm3ddlpn_split_r64(int64_t m, const double *tx, const double *sx, const double *sn,
        const double *sw, const double complex *k, const double *rot, const double *lap, double complex *rows)
{
    split(DLPN, m, tx, sx, sn, sw, *k, NULL, NULL, rot, lap, rows);
    return 0;
}

// One complex entry per component at each of four targets. Use the same
// small-argument phase functions as the direct kernel, before pairing.
static inline __attribute__((always_inline))
void matrix_weight(enum layer op, const vec t[3], int j, const double *sx, const double *sn,
                   const double *sw, double complex k, complex4 value[3])
{
    const vec one = _mm256_set1_pd(1);
    vec d[3], rr = {0}, dn = {0};
    for (int a = 0; a < 3; ++a) {
        d[a] = t[a]-sx[3*j+a];
        rr = _mm256_fmadd_pd(d[a],d[a],rr);
        if (op == DLP || op == DLPN) dn = _mm256_fmadd_pd(d[a],_mm256_set1_pd(sn[3*j+a]),dn);
    }
    const vec keep = _mm256_cmp_pd(rr,_mm256_set1_pd(1e-300),_CMP_GT_OQ);
    const vec r = _mm256_sqrt_pd(_mm256_blendv_pd(one,rr,keep)), inv = one/r;
    const vec theta = creal(k)*r, beta = cimag(k)*r;
    vec s, c, f, b = {0};
    phase4(theta,&s,&c,&f,op == DLPN ? &b : NULL);
    vec w = ((double)lp16_inv_4pi*sw[j])*inv;
    if (cimag(k) != 0) w *= exp4(-beta);
    w = _mm256_and_pd(keep,w);
    if (op == SLP) {
        value[0] = (complex4){w*c,w*s};
        return;
    }
    const vec fr = _mm256_fmadd_pd(theta,s,_mm256_fmadd_pd(beta,c,c));
    const vec fi = _mm256_fmadd_pd(beta,s,f);
    const vec inv2 = inv*inv;
    w *= inv2;
    if (op == DLP) {
        value[0] = (complex4){w*dn*fr,w*dn*fi};
    } else if (op == SLPN) {
        for (int a = 0; a < 3; ++a) value[a] = (complex4){-w*d[a]*fr,-w*d[a]*fi};
    } else {
        const vec br = _mm256_fmadd_pd(2.0*beta*theta,s,_mm256_fmadd_pd(beta*beta-theta*theta,c,3.0*fr));
        const vec bi = _mm256_fmadd_pd(2.0*beta,f,_mm256_fmadd_pd(beta,_mm256_fmadd_pd(beta,s,s),b));
        for (int a = 0; a < 3; ++a) {
            const vec v = dn*inv2*d[a];
            value[a] = (complex4){w*(sn[3*j+a]*fr-v*br),w*(sn[3*j+a]*fi-v*bi)};
        }
    }
}

static inline __attribute__((always_inline))
void paired_matrix(enum layer op, int64_t m, const double *tx, int64_t n, const double *sx, const double *sn,
                   const double *sw, double complex zk, const int *pair_a, const int *pair_b,
                   int neven, int nodd, double *k)
{
    if (m <= 0 || n <= 0) return;
    const int axes = op == SLP || op == DLP ? 1 : 3;
    for (int j = 0; j < neven; ++j) {
        double *even = k+2*axes*m*j;
        for (int64_t i = 0; i < m; i += 4) {
            const int live = m-i < 4 ? (int)(m-i) : 4;
            vec t[3];
            for (int a = 0; a < 3; ++a) t[a] = target4(tx+3*i+a,live);
            complex4 f[3], g[3];
            matrix_weight(op,t,pair_a[j]-1,sx,sn,sw,zk,f);
            if (j < nodd) {
                matrix_weight(op,t,pair_b[j]-1,sx,sn,sw,zk,g);
                for (int a = 0; a < axes; ++a) {
                    const complex4 diff = {f[a].re-g[a].re,f[a].im-g[a].im};
                    f[a].re += g[a].re;
                    f[a].im += g[a].im;
                    g[a] = diff;
                }
            }
            for (int l = 0; l < live; ++l)
                for (int a = 0; a < axes; ++a) {
                    const int64_t row = 2*(axes*(i+l)+a);
                    even[row] = f[a].re[l];
                    even[row+1] = f[a].im[l];
                    if (j < nodd) {
                        even[2*axes*m*neven+row] = g[a].re[l];
                        even[2*axes*m*neven+row+1] = g[a].im[l];
                    }
                }
        }
    }
}

int lp16_helm3dslp_paired_matrix_r64(int64_t m, const double *tx, int64_t n,
        const double *sx, const double *sw, const double complex *zk, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(SLP,m,tx,n,sx,NULL,sw,*zk,pair_a,pair_b,neven,nodd,k);
    return 0;
}

int lp16_helm3ddlp_paired_matrix_r64(int64_t m, const double *tx, int64_t n,
        const double *sx, const double *sn, const double *sw, const double complex *zk, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(DLP,m,tx,n,sx,sn,sw,*zk,pair_a,pair_b,neven,nodd,k);
    return 0;
}

int lp16_helm3dslpn_paired_matrix_r64(int64_t m, const double *tx, int64_t n,
        const double *sx, const double *sw, const double complex *zk, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(SLPN,m,tx,n,sx,NULL,sw,*zk,pair_a,pair_b,neven,nodd,k);
    return 0;
}

int lp16_helm3ddlpn_paired_matrix_r64(int64_t m, const double *tx, int64_t n,
        const double *sx, const double *sn, const double *sw, const double complex *zk, const int *pair_a, const int *pair_b,
        int neven, int nodd, double *k)
{
    paired_matrix(DLPN,m,tx,n,sx,sn,sw,*zk,pair_a,pair_b,neven,nodd,k);
    return 0;
}
