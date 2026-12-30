/* Order 4 with AVX2, FP64. orders/vr4.f90 describes the arguments, and apple_arm64/vr4.c has the same functions with NEON
 * and more on the method. Results differ from those of portable/vr4.c by rounding. */
#pragma GCC target("avx2,fma")
#include "../orders/vr4_autogen.h"
#include "classify.h"

int pg4_classify_r64(const double *uv, int ikernel, int m, const double *edge_mid, const double *sx, const double *tx, const double *v,
                     int32_t *group)
{
    return classify_levels(4, LIMIT[ikernel - 1], 0, ON_SURFACE, UNEVEN, uv, m, edge_mid, sx, tx, v, group);
}

typedef __m256d v4;
#define ALL _mm256_set1_pd
#define FMA _mm256_fmadd_pd
#define FNMA _mm256_fnmadd_pd
/* The VR4 nodes by even and odd parts, and the bubbles of the degree-4 positions. */
enum { LANES = 4, NE = 6, NO = 4, NPE = 3, NPO = 2, NLEVEL = 6, NGROUP = NLEVEL + 2 };
enum { NORMALS, CHARGES, DIPOLES, MONOPOLES, NODES };

INLINE void transpose(v4 a, v4 b, v4 c, v4 d, v4 out[4])
{
    const v4 p = _mm256_unpacklo_pd(a, b), q = _mm256_unpackhi_pd(a, b), r = _mm256_unpacklo_pd(c, d), s = _mm256_unpackhi_pd(c, d);
    out[0] = _mm256_permute2f128_pd(p, r, 0x20); out[1] = _mm256_permute2f128_pd(q, s, 0x20);
    out[2] = _mm256_permute2f128_pd(p, r, 0x31); out[3] = _mm256_permute2f128_pd(q, s, 0x31);
}

/* Four rows of p times src(1:7,:): the last npos columns enter x only. */
INLINE void columns(const double *p, int64_t ldp, const double *src, int nsrc, int npos, v4 sum[7])
{
    for (int c = 0; c < 7; ++c) sum[c] = _mm256_loadu_pd(p)*ALL(src[c]);
    for (int j = 1; j < nsrc + npos; ++j) {
        const v4 a = _mm256_loadu_pd(p + j*ldp);
        for (int c = 0; c < (j < nsrc ? 7 : 3); ++c) sum[c] = FMA(a, ALL(src[8*j + c]), sum[c]);
    }
}

/* The rows row[0:n-1] from the interpolated x-x0, N and sigma of up to four; returns a bit for each |N|^2 that is not
 * positive or not finite. */
INLINE int finish(int kind, const v4 v[7], double scale, const double *w, int n, const int32_t *row, double *x, double *out,
                  const double *x0, double *rho)
{
    double weight[LANES] = {0};
    v4 first[4], last[4];
    for (int l = 0; l < n; ++l) weight[l] = scale*w[row[l] - 1];
    v4 s = _mm256_loadu_pd(weight);
    if (kind != NODES) s = s*v[6];
    const v4 n2 = FMA(v[5], v[5], FMA(v[4], v[4], v[3]*v[3]));
    const v4 xx = FMA(v[2], v[2], FMA(v[1], v[1], v[0]*v[0]));
    if (kind == NODES) transpose(ALL(x0[0]) + v[0], ALL(x0[1]) + v[1], ALL(x0[2]) + v[2], v[6], first);
    else transpose(v[0], v[1], v[2], xx, first);
    if (kind != CHARGES && kind != MONOPOLES) {
        const v4 h = s*ALL(kind == DIPOLES ? -0.5 : 1), mx = h*v[3], my = h*v[4], mz = h*v[5];
        const v4 xm = FMA(v[2], mz, FMA(v[1], my, v[0]*mx));
        transpose(mx, my, mz, xm + xm, last);
    } else {
        const v4 q = s*_mm256_sqrt_pd(n2);
        transpose(q, q, q, q, last);
    }
    for (int l = 0; l < n; ++l) {
        const int64_t i = row[l] - 1;
        if (kind == DIPOLES || kind == MONOPOLES) {
            _mm256_storeu_pd(out + 8*i, first[l]);
            if (kind == DIPOLES) _mm256_storeu_pd(out + 8*i + 4, last[l]);
            else _mm_storeu_pd(out + 8*i + 4, _mm256_castpd256_pd128(last[l]));
            continue;
        }
        _mm_storeu_pd(x + 3*i, _mm256_castpd256_pd128(first[l]));
        _mm_store_sd(x + 3*i + 2, _mm256_extractf128_pd(first[l], 1));
        if (kind == NODES) _mm_storeh_pd(rho + i, _mm256_extractf128_pd(first[l], 1));
        if (kind == CHARGES) { _mm_store_sd(out + i, _mm256_castpd256_pd128(last[l])); continue; }
        _mm_storeu_pd(out + 3*i, _mm256_castpd256_pd128(last[l]));
        _mm_store_sd(out + 3*i + 2, _mm256_extractf128_pd(last[l], 1));
    }
    const v4 good = _mm256_and_pd(_mm256_cmp_pd(n2, ALL(0), _CMP_GT_OQ), _mm256_cmp_pd(n2, ALL(INFINITY), _CMP_LT_OQ));
    return ~_mm256_movemask_pd(good) & ((1 << n) - 1);
}

INLINE int interpolate(int kind, int64_t neven, int64_t nodd, int64_t ldp, const double *pe, const double *po,
                       const double *se, const double *so, const int32_t *pair_a, const int32_t *pair_b,
                       const double *w, double scale, double *x, double *out, const double *x0, double *rho)
{
    int bad = 0;
    for (int64_t k = 0; k < neven; k += LANES) {
        const int n = neven - k < LANES ? (int)(neven - k) : LANES;
        v4 e[7], o[7], v[7];
        columns(pe + k, ldp, se, NE, NPE, e);
        if (k < nodd) {
            /* po is zero past nodd, where a row is its own mirror. */
            columns(po + k, ldp, so, NO, NPO, o);
            for (int c = 0; c < 7; ++c) v[c] = e[c] - o[c];
            bad |= finish(kind, v, scale, w, nodd - k < LANES ? (int)(nodd - k) : LANES, pair_b + k, x, out, x0, rho);
            for (int c = 0; c < 7; ++c) e[c] = e[c] + o[c];
        }
        bad |= finish(kind, e, scale, w, n, pair_a + k, x, out, x0, rho);
    }
    return bad;
}

/* The sources of one level: row pair_a(k) is pe(k,:) se + po(k,:) so, and pair_b(k), k <= nodd, their difference. The
 * columns past NE and NO move the positions only. pe and po have ldp rows, a multiple of four, those of po past nodd zero.
 * Given rho, x has x0 added, nw = scale w N, and rho is the density on its own. */
void pg4_interpolate_r64(int64_t neven, int64_t nodd, int64_t ldp, const double *pe, const double *po,
                         const double *se, const double *so, const int32_t *pair_a, const int32_t *pair_b,
                         const double *w, double scale, double *x, double *nw, double *q, double *dipole, double *monopole,
                         int32_t *info, const double *x0, double *rho)
{
#define LEVEL(kind, out) interpolate(kind, neven, nodd, ldp, pe, po, se, so, pair_a, pair_b, w, scale, x, out, x0, rho)
    *info = (rho ? LEVEL(NODES, nw) : dipole ? LEVEL(DIPOLES, dipole) : monopole ? LEVEL(MONOPOLES, monopole) :
             nw ? LEVEL(NORMALS, nw) : LEVEL(CHARGES, q)) != 0;
#undef LEVEL
}

/* rho(nc,i) = scale w(i) density, from the even and odd parts de(3,6) and dod(3,4). */
void pg4_density_r64(int64_t nc, int64_t neven, int64_t ldp, const double *pe, const double *po,
                     const double *de, const double *dod, const int32_t *pair_a, const int32_t *pair_b,
                     const double *w, double scale, double *rho)
{
    for (int64_t k = 0; k < neven; k += LANES) {
        double plus[3][LANES], minus[3][LANES];
        for (int c = 0; c < nc; ++c) {
            v4 e = ALL(0), o = e;
            for (int j = 0; j < NE; ++j) e = FMA(_mm256_loadu_pd(pe + k + j*ldp), ALL(de[c + 3*j]), e);
            for (int j = 0; j < NO; ++j) o = FMA(_mm256_loadu_pd(po + k + j*ldp), ALL(dod[c + 3*j]), o);
            _mm256_storeu_pd(plus[c], e + o);
            _mm256_storeu_pd(minus[c], e - o);
        }
        for (int l = 0; l < LANES && k + l < neven; ++l) {
            /* A row on the diagonal is its own mirror, and po is zero there. */
            const int64_t a = pair_a[k + l] - 1, b = pair_b[k + l] - 1;
            for (int c = 0; c < nc; ++c) rho[nc*b + c] = scale*w[b]*minus[c][l];
            for (int c = 0; c < nc; ++c) rho[nc*a + c] = scale*w[a]*plus[c][l];
        }
    }
}

/* n <= 4 vectors t(3,n) by coordinate, the first one again past the last */
INLINE void load(const double *t, int n, v4 v[3])
{
    const double *a[LANES];
    for (int l = 0; l < LANES; ++l) a[l] = t + 3*(l < n ? l : 0);
    for (int c = 0; c < 3; ++c) v[c] = _mm256_set_pd(a[3][c], a[2][c], a[1][c], a[0][c]);
}

/* sqrt(a) from an estimate y of a^(-1/2) with 12 bits: h = 1 - a y^2 is below 2^-10 */
INLINE v4 root(v4 a)
{
    const v4 y = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(a))), ay = a*y, h = FNMA(ay, y, ALL(1));
    return FMA(ay*h, FMA(FMA(ALL(5./16), h, ALL(3./8)), h, ALL(0.5)), ay);
}

/* Off the surface S: by the height over its quadric, and for tilt < 1 also by the normal n. */
INLINE v4 off_surface(const double *S, double reach, double tilt, const v4 d[3], const v4 *n)
{
    const v4 one = ALL(1), sign = ALL(-0.0);
    v4 along[3];
    for (int i = 0; i < 3; ++i) along[i] = FMA(d[2], ALL(S[3*i + 2]), FMA(d[1], ALL(S[3*i + 1]), d[0]*ALL(S[3*i])));
    const v4 a = along[0], b = along[1], pa = FMA(b, ALL(S[10]), a*ALL(S[9])), pb = b*ALL(S[11]);
    const v4 s = FNMA(b, pb, FNMA(a, pa, along[2])), far = FMA(d[2], d[2], FMA(d[1], d[1], d[0]*d[0]))*ALL(reach);
    const v4 w = _mm256_max_pd(far*far, one), high = _mm256_cmp_pd(_mm256_andnot_pd(sign, s), w, _CMP_GT_OQ);
    if (!n) return high;
    const v4 ga = FMA(a, ALL(S[9]), pa), gb = FMA(a, ALL(S[10]), FMA(b, ALL(S[11]), pb)), t = w*ALL(tilt);
    v4 gg = ALL(0), ng = gg;
    for (int i = 0; i < 3; ++i) {
        const v4 g = FNMA(gb, ALL(S[3 + i]), FNMA(ga, ALL(S[i]), ALL(S[6 + i])));
        gg = FMA(g, g, gg);
        ng = FMA(g, n[i], ng);
    }
    return _mm256_or_pd(high, _mm256_cmp_pd(ng*ng, FNMA(t, t, one)*gg, _CMP_LT_OQ));
}

/* The group of each target: the first level whose ellipses around the edges and medians all exclude it, then near, then
 * self. ids has the groups one after another, in input order. For a chord pq the ratio of a target y is
 * (|y - p| + |y - q|)/|p - q|, at least twice its distance from the chord's midpoint over |p - q|: beyond a sphere around
 * x0 every ratio passes level 1, and most targets need no more than that test. */
void pg4_route_r64(int64_t m, const double *tx, const double *tnx, const double *x0, const int32_t *self,
                   const double *points, const double *rho, const double *rho_off, const double *surface, double reach, double tilt,
                   int32_t *group, int64_t *counts, int64_t *ids)
{
    /* Edges 12, 23, 31, then the medians from 1, 2 and 3. */
    static const int8_t from[6] = {0, 1, 2, 0, 1, 2}, to[6] = {1, 2, 0, 5, 3, 4};
    const int normals = surface && tnx && tilt < 1;
    double on[NLEVEL], off[NLEVEL], ratio[6], most = 0, size2 = 0;
    int64_t at[NGROUP];
    for (int l = 0; l < NLEVEL; ++l) {
        on[l] = 0.5*(rho[l] + 1/rho[l]);
        off[l] = surface ? 0.5*(rho_off[l] + 1/rho_off[l]) : on[l];
    }
    for (int i = 0; i < 6; ++i) {
        const double *u = points + 3*from[i], *w = points + 3*to[i];
        double chord = 0, middle = 0;
        for (int c = 0; c < 3; ++c) {
            chord += (u[c] - w[c])*(u[c] - w[c]);
            middle += 0.25*(u[c] + w[c])*(u[c] + w[c]);
        }
        ratio[i] = (i < 3 ? 1 : 0.5)/sqrt(chord);
        const double radius = sqrt(middle) + 0.5*(fmax(on[0], off[0]) - (i < 3 ? 0 : 0.5))/ratio[i];
        if (!(radius <= most)) most = radius;
        size2 = fmax(size2, chord);
    }
    /* A target on a vertex counts as 1e-12 chords away. For sizes whose squares leave the range of single precision, in
     * which root makes its estimate, the square roots are exact. */
    const v4 far2 = ALL(most*most*(1 + 1e-12)), least = ALL(1e-24*size2), half = ALL(0.5);
    const int exact = !(size2 > 1e-12 && most < 1e18);
    const v4 ox = ALL(x0[0]), oy = ALL(x0[1]), oz = ALL(x0[2]);
    for (int g = 0; g < NGROUP; ++g) counts[g] = 0;
    for (int64_t i = 0; i < m; i += LANES) {
        const int n = m - i < LANES ? (int)(m - i) : LANES;
        v4 d[3];
        __m128i g = _mm_setzero_si128();
        int32_t own[LANES] = {0};
        load(tx + 3*i, n, d);
        d[0] = d[0] - ox; d[1] = d[1] - oy; d[2] = d[2] - oz;
        const v4 d2 = FMA(d[2], d[2], FMA(d[1], d[1], d[0]*d[0]));
        const v4 beyond = _mm256_cmp_pd(d2, far2, _CMP_GT_OQ);
        if (_mm256_movemask_pd(beyond) != 15) {
            v4 r[6], t[2] = {ALL(INFINITY), ALL(INFINITY)}, level = ALL(0), out = level;
            for (int k = 0; k < 6; ++k) {
                const v4 x = d[0] - ALL(points[3*k]), y = d[1] - ALL(points[3*k + 1]), z = d[2] - ALL(points[3*k + 2]);
                const v4 r2 = _mm256_max_pd(FMA(z, z, FMA(y, y, x*x)), least);
                r[k] = exact ? _mm256_sqrt_pd(r2) : root(r2);
            }
            for (int k = 0; k < 6; ++k) t[k/3] = _mm256_min_pd((r[from[k]] + r[to[k]])*ALL(ratio[k]), t[k/3]);
            t[0] = _mm256_min_pd(t[1] + half, t[0]);
            if (surface) {
                v4 a[3];
                if (normals) load(tnx + 3*i, n, a);
                out = off_surface(surface, reach, tilt, d, normals ? a : 0);
            }
            /* The limits do not increase with the level. */
            for (int l = 0; l < NLEVEL; ++l)
                level = level + _mm256_and_pd(_mm256_cmp_pd(t[0], _mm256_blendv_pd(ALL(on[l]), ALL(off[l]), out), _CMP_LE_OQ), ALL(1));
            g = _mm256_cvttpd_epi32(_mm256_andnot_pd(beyond, level));
        }
        for (int l = 0; l < n; ++l) own[l] = self[i + l];
        const __m128i other = _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i *)own), _mm_setzero_si128());
        g = _mm_blendv_epi8(_mm_set1_epi32(NLEVEL + 1), g, other);
        _mm_storeu_si128((__m128i *)own, g);
        for (int l = 0; l < n; ++l) group[i + l] = own[l];
        for (int l = 0; l < n; ++l) ++counts[own[l]];
    }
    at[0] = 0;
    for (int g = 1; g < NGROUP; ++g) at[g] = at[g - 1] + counts[g - 1];
    for (int64_t i = 0; i < m; ++i) ids[at[group[i]]++] = i + 1;
}
