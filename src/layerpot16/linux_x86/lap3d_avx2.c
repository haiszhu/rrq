
#include "laplace_backend.h"
#include "geometry.h"

typedef __m256d vec;

// Two four-target vectors reuse each source. Repeat a valid coordinate in
// unused lanes and write only the requested components of real targets.
static inline __attribute__((always_inline))
int derivatives(size_t m, const double *tx, size_t n, const double *sx, const double *sn,
                const double *q, const double *sigma, double *single, double *dual, double *hessian)
{
    const double factor = 3.0 / (4.0 * M_PI);
    for (size_t t = 0; t < m; t += 8) {
        vec target[2][3];
        vec s[2][3] = {0}, d[2][3] = {0}, h[2][6] = {0};
        size_t count = m-t < 8 ? m-t : 8;
        for (int b = 0; b < 2; ++b) {
            size_t i = 4*b;
            for (int a = 0; a < 3; ++a) {
                const double *p = tx + 3*t+a;
                target[b][a] = _mm256_setr_pd(p[i < count ? 3*i : 0], p[i+1 < count ? 3*(i+1) : 0],
                                              p[i+2 < count ? 3*(i+2) : 0], p[i+3 < count ? 3*(i+3) : 0]);
            }
        }

        #pragma GCC unroll 2
        for (size_t j = 0; j < n; ++j) {
            #pragma GCC unroll 2
            for (int b = 0; b < 2; ++b) {
                vec x = target[b][0]-sx[3*j], y = target[b][1]-sx[3*j+1], z = target[b][2]-sx[3*j+2];
                vec rr = _mm256_fmadd_pd(z, z, _mm256_fmadd_pd(y, y, x*x));
                if (!hessian && _mm256_movemask_pd(_mm256_cmp_pd(rr, _mm256_set1_pd(0x1p-100), _CMP_LT_OQ))) return 0;
                vec inv = lp16_inverse_distance(rr, (j & 1) && !hessian);
                vec inv2 = inv*inv;
                if (single) {
                    vec w = q[j]*inv*inv2;
                    s[b][0] = _mm256_fnmadd_pd(x, w, s[b][0]);
                    s[b][1] = _mm256_fnmadd_pd(y, w, s[b][1]);
                    s[b][2] = _mm256_fnmadd_pd(z, w, s[b][2]);
                }
                if (!dual && !hessian) continue;
                vec nx = _mm256_set1_pd(sn[3*j]), ny = _mm256_set1_pd(sn[3*j+1]), nz = _mm256_set1_pd(sn[3*j+2]);
                if (hessian) {
                    x *= inv;
                    y *= inv;
                    z *= inv;
                }
                vec dot = _mm256_fmadd_pd(z,nz,_mm256_fmadd_pd(y,ny,x*nx));
                if (dual) {
                    vec w = q[j]*inv*inv2, r = (3.0*dot)*inv2;
                    d[b][0] = _mm256_fmadd_pd(w, _mm256_fnmadd_pd(r,x,nx), d[b][0]);
                    d[b][1] = _mm256_fmadd_pd(w, _mm256_fnmadd_pd(r,y,ny), d[b][1]);
                    d[b][2] = _mm256_fmadd_pd(w, _mm256_fnmadd_pd(r,z,nz), d[b][2]);
                }
                if (hessian) {
                    vec w = (factor*q[j]*sigma[j])*(inv2*inv2);
                    // H_ij / w = (5 dot x_i - n_i) x_j - x_i n_j - dot delta_ij.
                    vec r = 5.0*dot;
                    vec ax = _mm256_fmsub_pd(r, x, nx);
                    vec ay = _mm256_fmsub_pd(r, y, ny);
                    vec az = _mm256_fmsub_pd(r, z, nz);
                    h[b][0] = _mm256_fmadd_pd(w, _mm256_fmsub_pd(ax-nx,x,dot), h[b][0]);
                    h[b][3] = _mm256_fmadd_pd(w, _mm256_fmsub_pd(ay-ny,y,dot), h[b][3]);
                    h[b][5] = _mm256_fmadd_pd(w, _mm256_fmsub_pd(az-nz,z,dot), h[b][5]);
                    h[b][1] = _mm256_fmadd_pd(w, _mm256_fmsub_pd(ax,y,x*ny), h[b][1]);
                    h[b][2] = _mm256_fmadd_pd(w, _mm256_fmsub_pd(ax,z,x*nz), h[b][2]);
                    h[b][4] = _mm256_fmadd_pd(w, _mm256_fmsub_pd(ay,z,y*nz), h[b][4]);
                }
            }
        }
        for (size_t i = 0; i < count; ++i) {
            if (single) for (int a = 0; a < 3; ++a) single[3*(t+i)+a] = s[i/4][a][i%4];
            if (dual) for (int a = 0; a < 3; ++a) dual[3*(t+i)+a] = d[i/4][a][i%4];
            if (hessian) for (int a = 0; a < 6; ++a) hessian[6*(t+i)+a] = h[i/4][a][i%4];
        }
    }
    return 1;
}

// r2^(-power/2) for power 1 or 3: the RSQRTPS estimate v, with e = 1 - r2 v^2 at most 7.4e-4, times the
// series of (1-e)^(-power/2). Its term in e^5 is spread over those in e and e^3, which leaves 4e-17.
static inline vec inverse_power(vec r2, int power)
{
    const double E2 = 7.4e-4*7.4e-4, c5 = power == 3 ? 2.70703125 : 0.24609375;
    const vec one = _mm256_set1_pd(1.0);
    vec v = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(r2))), v2 = v*v, e = _mm256_fnmadd_pd(r2, v2, one);
    vec s = _mm256_set1_pd(power == 3 ? 2.4609375 : 0.2734375);
    s = _mm256_fmadd_pd(s, e, _mm256_set1_pd((power == 3 ? 2.1875 : 0.3125) + 1.25*c5*E2));
    s = _mm256_fmadd_pd(s, e, _mm256_set1_pd(power == 3 ? 1.875 : 0.375));
    s = _mm256_fmadd_pd(s, e, _mm256_set1_pd((power == 3 ? 1.5 : 0.5) - 0.3125*c5*E2*E2));
    s = _mm256_fmadd_pd(s, e, one);
    return power == 3 ? v*(v2*s) : v*s;
}

// Two AVX2 vectors of targets share each source, with the density folded into its normal. The last
// targets repeat one in the unused lanes. A distance below the range of the estimate gives a sum that
// is not finite, and then the result is 0.
static inline __attribute__((always_inline))
int potentials(size_t m, const double *tx, size_t n, const double *sx, const double *sn,
               const double *q, double *single, double *double_layer)
{
    enum { block = 512 };  // 32 KiB of packed sources.
    _Alignas(64) double g[block][8];
    int bad = 0;
    for (size_t lo = 0; lo < n; lo += block) {
        size_t count = n-lo < block ? n-lo : block;
        for (size_t j = 0; j < count; ++j) {
            for (int a = 0; a < 3; ++a) {
                g[j][a] = sx[3*(lo+j)+a];
                if (double_layer) g[j][4+a] = q[lo+j]*sn[3*(lo+j)+a];
            }
            g[j][3] = q[lo+j];
        }
        for (size_t t = 0; t < m; t += 8) {
            const size_t left = m-t < 8 ? m-t : 8;
            _Alignas(32) double c[5][8] = {0};
            for (size_t i = 0; i < 8; ++i)
                for (int a = 0; a < 3; ++a) c[a][i] = tx[3*(t + (i < left ? i : 0))+a];
            vec s[2] = {0}, d[2] = {0};
            #pragma GCC unroll 3
            for (size_t j = 0; j < count; ++j) {
                const double *f = g[j];
                #pragma GCC unroll 2
                for (int i = 0; i < 2; ++i) {
                    vec x = _mm256_load_pd(c[0]+4*i)-f[0], y = _mm256_load_pd(c[1]+4*i)-f[1], z = _mm256_load_pd(c[2]+4*i)-f[2];
                    vec r2 = _mm256_fmadd_pd(z, z, _mm256_fmadd_pd(y, y, x*x));
                    // Division and square root have their own unit: one source of three goes there.
                    vec root = r2;
                    if (j%3 == 0) root = _mm256_sqrt_pd(r2);
                    if (single) {
                        vec inv = j%3 ? inverse_power(r2, 1) : (vec)(1.0/root);
                        s[i] = _mm256_fmadd_pd(_mm256_set1_pd(f[3]), inv, s[i]);
                    }
                    if (double_layer) {
                        vec dot = _mm256_fmadd_pd(z, _mm256_set1_pd(f[6]), _mm256_fmadd_pd(y, _mm256_set1_pd(f[5]), x*f[4]));
                        if (j%3) d[i] = _mm256_fmadd_pd(dot, inverse_power(r2, 3), d[i]);
                        else d[i] += dot/(r2*root);
                    }
                }
            }
            for (int i = 0; i < 2; ++i) {
                bad |= _mm256_movemask_pd(_mm256_cmp_pd(s[i]-s[i], d[i]-d[i], _CMP_NEQ_UQ));
                _mm256_store_pd(c[3]+4*i, s[i]);
                _mm256_store_pd(c[4]+4*i, d[i]);
            }
            for (size_t i = 0; i < left; ++i) {
                if (single) single[t+i] = (lo ? single[t+i] : 0) + c[3][i];
                if (double_layer) double_layer[t+i] = (lo ? double_layer[t+i] : 0) + c[4][i];
            }
        }
    }
    return !bad;
}

int lp16_laplace_avx2(size_t m, const double *tx, size_t n, const double *sx, const double *sn,
                     const double *q, double *single, double *double_layer, int gradient)
{
    if (gradient) {
        if (!single) return derivatives(m, tx, n, sx, sn, q, NULL, NULL, double_layer, NULL);
        if (!double_layer) return derivatives(m, tx, n, sx, sn, q, NULL, single, NULL, NULL);
        return derivatives(m, tx, n, sx, sn, q, NULL, single, double_layer, NULL);
    }
    if (!single) return potentials(m, tx, n, sx, sn, q, NULL, double_layer);
    if (!double_layer) return potentials(m, tx, n, sx, sn, q, single, NULL);
    return potentials(m, tx, n, sx, sn, q, single, double_layer);
}

// Each lane accumulates one target in source order. Output is xx, xy, xz, yy, yz, zz.
void lp16_lap3ddlpnn_avx2_r64(int64_t m, const double *tx, int64_t n, const double *sx,
                              const double *sn, const double *sw, const double *sigma,
                              double *restrict hd)
{
    if (m > 0) derivatives(m, tx, n > 0 ? n : 0, sx, sn, sw, sigma, NULL, NULL, hd);
}

// Matrix columns retain each physical quadrature weight until pairing.
// Specialize the same four-target loop for the five Laplace operators.
static inline __attribute__((always_inline))
void matrix_weight(const __m256d t[3], const double *s, const double *normal, double weight,
                   int components, int single, __m256d f[6])
{
    const double pi4 = 1.0 / (4.0 * M_PI);
    __m256d x = t[0]-s[0], y = t[1]-s[1], z = t[2]-s[2];
    const __m256d r2 = x*x + y*y + z*z, one = _mm256_set1_pd(1.0);
    const __m256d keep = _mm256_cmp_pd(r2, _mm256_set1_pd(1.e-300), _CMP_GT_OQ);
    const __m256d safe = _mm256_blendv_pd(one, r2, keep), r = _mm256_sqrt_pd(safe);
    if (single) {
        __m256d denom = r;
        if (components == 3) denom *= safe;
        const __m256d w = _mm256_and_pd(keep, _mm256_set1_pd(pi4*weight)/denom);
        if (components == 1) f[0] = w;
        else { f[0] = -x*w; f[1] = -y*w; f[2] = -z*w; }
        return;
    }
    const double nx = normal[0], ny = normal[1], nz = normal[2];
    if (components == 1) {
        f[0] = _mm256_and_pd(keep, pi4*(x*nx+y*ny+z*nz)*(one/(r*safe))*weight);
        return;
    }
    const __m256d inv = one/r;
    x *= inv;
    y *= inv;
    z *= inv;
    const __m256d dot = x*nx + y*ny + z*nz;
    if (components == 3) {
        const __m256d w = _mm256_and_pd(keep, pi4*weight*inv*inv*inv), q = -3.0*dot;
        f[0] = w*_mm256_fmadd_pd(q,x,_mm256_set1_pd(nx));
        f[1] = w*_mm256_fmadd_pd(q,y,_mm256_set1_pd(ny));
        f[2] = w*_mm256_fmadd_pd(q,z,_mm256_set1_pd(nz));
    } else {
        const __m256d inv2 = inv*inv, w = _mm256_and_pd(keep, (3.0*pi4*weight)*(inv2*inv2));
        f[0] = w*(dot*(5.0*x*x-1.0)-x*nx-nx*x);
        f[1] = w*(dot*(5.0*x*y)    -x*ny-nx*y);
        f[2] = w*(dot*(5.0*x*z)    -x*nz-nx*z);
        f[3] = w*(dot*(5.0*y*y-1.0)-y*ny-ny*y);
        f[4] = w*(dot*(5.0*y*z)    -y*nz-ny*z);
        f[5] = w*(dot*(5.0*z*z-1.0)-z*nz-nz*z);
    }
}

static inline __attribute__((always_inline))
void paired_matrix(int64_t m, const double *tx, int64_t n, const double *sx, const double *sn,
                   const double *sw, const int *pair_a, const int *pair_b, int neven, int nodd,
                   double *k, int components, int single)
{
    if (m <= 0 || n <= 0) return;
    const int64_t stride = m*components;
    for (int j = 0; j < neven; ++j) {
        const int a = pair_a[j]-1, b = j < nodd ? pair_b[j]-1 : a;
        double *even = k + stride*j;
        for (int64_t i = 0; i < m; i += 4) {
            const int live = m-i < 4 ? (int)(m-i) : 4;
            __m256d t[3], f[6], g[6];
            for (int c = 0; c < 3; ++c) {
                const double *p = tx + 3*i+c;
                t[c] = _mm256_setr_pd(p[0],p[live>1 ? 3 : 0],p[live>2 ? 6 : 0],p[live>3 ? 9 : 0]);
            }
            matrix_weight(t,sx+3*a,single ? NULL : sn+3*a,sw[a],components,single,f);
            if (j < nodd) {
                matrix_weight(t,sx+3*b,single ? NULL : sn+3*b,sw[b],components,single,g);
                for (int c = 0; c < components; ++c) {
                    const __m256d diff = f[c]-g[c];
                    f[c] += g[c];
                    g[c] = diff;
                }
            }
            for (int lane = 0; lane < live; ++lane)
                for (int c = 0; c < components; ++c) {
                    const int64_t row = components*(i+lane)+c;
                    even[row] = f[c][lane];
                    if (j < nodd) even[stride*neven+row] = g[c][lane];
                }
        }
    }
}

int lp16_lap3ddlp_paired_matrix_r64(int64_t m, const double *tx, int64_t n, const double *sx,
        const double *sn, const double *sw, const int *pair_a, const int *pair_b, int neven, int nodd, double *k)
{
    paired_matrix(m,tx,n,sx,sn,sw,pair_a,pair_b,neven,nodd,k,1,0);
    return 0;
}

int lp16_lap3dslp_paired_matrix_r64(int64_t m, const double *tx, int64_t n, const double *sx,
        const double *sw, const int *pair_a, const int *pair_b, int neven, int nodd, double *k)
{
    paired_matrix(m,tx,n,sx,NULL,sw,pair_a,pair_b,neven,nodd,k,1,1);
    return 0;
}

int lp16_lap3dslpn_paired_matrix_r64(int64_t m, const double *tx, int64_t n, const double *sx,
        const double *sw, const int *pair_a, const int *pair_b, int neven, int nodd, double *k)
{
    paired_matrix(m,tx,n,sx,NULL,sw,pair_a,pair_b,neven,nodd,k,3,1);
    return 0;
}

int lp16_lap3ddlpn_paired_matrix_r64(int64_t m, const double *tx, int64_t n, const double *sx,
        const double *sn, const double *sw, const int *pair_a, const int *pair_b, int neven, int nodd, double *k)
{
    paired_matrix(m,tx,n,sx,sn,sw,pair_a,pair_b,neven,nodd,k,3,0);
    return 0;
}

int lp16_lap3ddlpnn_paired_matrix_r64(int64_t m, const double *tx, int64_t n, const double *sx,
        const double *sn, const double *sw, const int *pair_a, const int *pair_b, int neven, int nodd, double *k)
{
    paired_matrix(m,tx,n,sx,sn,sw,pair_a,pair_b,neven,nodd,k,6,0);
    return 0;
}
