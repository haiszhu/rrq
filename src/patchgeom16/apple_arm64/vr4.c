/* Order 4 with NEON, FP64. orders/vr4.f90 describes the arguments. */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>

enum { NORMALS, CHARGES, DIPOLES, MONOPOLES, NODES };
/* The VR4 nodes by even and odd parts, and the bubbles of the degree-4 positions. */
enum { NE = 6, NO = 4, NPE = 3, NPO = 2 };

/* Four rows of p times src(1:7,:): the last npos columns enter x only. */
static inline __attribute__((always_inline))
void columns(const double *p, int64_t ldp, const double *src, int nsrc, int npos, float64x2_t lo[7], float64x2_t hi[7])
{
    const float64x2_t a0 = vld1q_f64(p), b0 = vld1q_f64(p + 2);
    float64x2_t s[4];
    for (int i = 0; i < 4; ++i) s[i] = vld1q_f64(src + 2*i);
#pragma clang loop unroll(full)
    for (int c = 0; c < 7; ++c) {
        lo[c] = c & 1 ? vmulq_laneq_f64(a0, s[c/2], 1) : vmulq_laneq_f64(a0, s[c/2], 0);
        hi[c] = c & 1 ? vmulq_laneq_f64(b0, s[c/2], 1) : vmulq_laneq_f64(b0, s[c/2], 0);
    }
#pragma clang loop unroll(full)
    for (int j = 1; j < nsrc + npos; ++j) {
        const int nc = j < nsrc ? 7 : 3;
        const float64x2_t a = vld1q_f64(p + j*ldp), b = vld1q_f64(p + j*ldp + 2);
#pragma clang loop unroll(full)
        for (int c = 0; c < nc; c += 2) {
            const float64x2_t v = vld1q_f64(src + 8*j + c);
            lo[c] = vfmaq_laneq_f64(lo[c], a, v, 0); hi[c] = vfmaq_laneq_f64(hi[c], b, v, 0);
            if (c + 1 == nc) continue;
            lo[c + 1] = vfmaq_laneq_f64(lo[c + 1], a, v, 1); hi[c + 1] = vfmaq_laneq_f64(hi[c + 1], b, v, 1);
        }
    }
}
/* Rows r1 and r0, from the interpolated x-x0, N and sigma in the two lanes. */
static inline __attribute__((always_inline))
void finish(const int kind, float64x2_t v[7], float64x2_t w, int64_t r0, int64_t r1,
            double *x, double *out, const double *x0, double *rho, float64x2_t range[2])
{
    const float64x2_t s = kind == NODES ? w : vmulq_f64(w, v[6]);
    const float64x2_t n2 = vfmaq_f64(vfmaq_f64(vmulq_f64(v[3], v[3]), v[4], v[4]), v[5], v[5]);
    range[0] = vminq_f64(range[0], n2);
    range[1] = vmaxq_f64(range[1], n2);
    if (kind == DIPOLES || kind == MONOPOLES) {
        const float64x2_t xx = vfmaq_f64(vfmaq_f64(vmulq_f64(v[0], v[0]), v[1], v[1]), v[2], v[2]);
        double *b1 = out + 8*r1, *b0 = out + 8*r0;
        vst1q_f64(b1, vzip2q_f64(v[0], v[1])); vst1q_f64(b1 + 2, vzip2q_f64(v[2], xx));
        vst1q_f64(b0, vzip1q_f64(v[0], v[1])); vst1q_f64(b0 + 2, vzip1q_f64(v[2], xx));
        if (kind == MONOPOLES) {
            const float64x2_t q = vmulq_f64(s, vsqrtq_f64(n2));
            vst1q_f64(b1 + 4, vzip2q_f64(q, q));
            vst1q_f64(b0 + 4, vzip1q_f64(q, q));
        } else {
            /* w holds the factor -1/2. */
            const float64x2_t mx = vmulq_f64(s, v[3]), my = vmulq_f64(s, v[4]), mz = vmulq_f64(s, v[5]);
            const float64x2_t xm = vfmaq_f64(vfmaq_f64(vmulq_f64(v[0], mx), v[1], my), v[2], mz), d = vaddq_f64(xm, xm);
            vst1q_f64(b1 + 4, vzip2q_f64(mx, my)); vst1q_f64(b1 + 6, vzip2q_f64(mz, d));
            vst1q_f64(b0 + 4, vzip1q_f64(mx, my)); vst1q_f64(b0 + 6, vzip1q_f64(mz, d));
        }
        return;
    }
    if (kind == NODES) {
        for (int c = 0; c < 3; ++c) v[c] = vaddq_f64(vdupq_n_f64(x0[c]), v[c]);
        vst1q_lane_f64(rho + r1, v[6], 1); vst1q_lane_f64(rho + r0, v[6], 0);
    }
    vst1q_f64(x + 3*r1, vzip2q_f64(v[0], v[1])); vst1q_lane_f64(x + 3*r1 + 2, v[2], 1);
    if (kind != CHARGES) {
        const float64x2_t nx = vmulq_f64(s, v[3]), ny = vmulq_f64(s, v[4]), nz = vmulq_f64(s, v[5]);
        vst1q_f64(out + 3*r1, vzip2q_f64(nx, ny)); vst1q_lane_f64(out + 3*r1 + 2, nz, 1);
        vst1q_f64(out + 3*r0, vzip1q_f64(nx, ny)); vst1q_lane_f64(out + 3*r0 + 2, nz, 0);
    } else {
        const float64x2_t q = vmulq_f64(s, vsqrtq_f64(n2));
        vst1q_lane_f64(out + r1, q, 1);
        vst1q_lane_f64(out + r0, q, 0);
    }
    vst1q_f64(x + 3*r0, vzip1q_f64(v[0], v[1])); vst1q_lane_f64(x + 3*r0 + 2, v[2], 0);
}

static inline __attribute__((always_inline))
int32_t interpolate(const int kind, int64_t neven, int64_t nodd, int64_t ldp, const double *pe, const double *po,
                    const double *se, const double *so, const int32_t *pair_a, const int32_t *pair_b,
                    const double *w, double scale, double *x, double *out, const double *x0, double *rho)
{
    float64x2_t range[2] = {vdupq_n_f64(INFINITY), vdupq_n_f64(0)};
    if (kind == DIPOLES) scale *= -0.5;
    for (int64_t k = 0; k < neven; k += 4) {
        float64x2_t e[2][7], o[2][7];
        columns(pe + k, ldp, se, NE, NPE, e[0], e[1]);
        if (k < nodd) columns(po + k, ldp, so, NO, NPO, o[0], o[1]);
#pragma clang loop unroll(full)
        for (int h = 0; h < 2; ++h) {
            if (k + 2*h >= neven) break;
            const int64_t k0 = k + 2*h, k1 = k0 + 1 < neven ? k0 + 1 : k0;
            /* An odd count stores its last row twice. */
            if (k1 == k0)
                for (int c = 0; c < 7; ++c) {
                    e[h][c] = vdupq_laneq_f64(e[h][c], 0);
                    o[h][c] = vdupq_laneq_f64(o[h][c], 0);
                }
            const int64_t a0 = pair_a[k0] - 1, a1 = pair_a[k1] - 1;
            const float64x2_t weight = vmulq_n_f64(vld1q_lane_f64(w + a1, vld1q_dup_f64(w + a0), 1), scale);
            if (k0 >= nodd) {
                finish(kind, e[h], weight, a0, a1, x, out, x0, rho, range);
                continue;
            }
            float64x2_t plus[7], minus[7];
            for (int c = 0; c < 7; ++c) {
                plus[c] = vaddq_f64(e[h][c], o[h][c]);
                minus[c] = vsubq_f64(e[h][c], o[h][c]);
            }
            finish(kind, minus, weight, pair_b[k0] - 1, pair_b[k1] - 1, x, out, x0, rho, range);
            finish(kind, plus, weight, a0, a1, x, out, x0, rho, range);
        }
    }
    return !(vminvq_f64(range[0]) > 0 && vmaxvq_f64(range[1]) < INFINITY);
}

/* Mid-node sources of one level. The rule and the sources are symmetric in
 * (u,v) -> (v,u), which swaps rows pair_a(k) and pair_b(k) (from 1) for
 * k <= nodd and keeps the rows pair_a(k), nodd < k <= neven. So the
 * interpolation splits into its even and odd parts, half the products:
 *   row pair_a(k) = pe(k,:) se + po(k,:) so, pair_b(k) = pe(k,:) se - po(k,:) so.
 * se(8,9) and so(8,6) hold [x-x0, N, sigma, unused], N = rt x rp, columns 7:9
 * and 5:6, the bubbles, moving x only. From the interpolated values,
 *   x(:,i) = x-x0, with nw(:,i) = scale w(i) sigma N or q(i) = scale w(i) sigma |N|
 * for the row weights w, whichever is given. The packed sources of layerpot16's
 * potentials take the place of both,
 *   dipole(:,i) = [x, |x|^2, -nw/2, -x.nw] or monopole(:,i) = [x, |x|^2, q, q, unused],
 * and x is not set. Given rho, x(:,i) = x0+(x-x0), nw(:,i) = scale w(i) N and rho(i) = sigma. pe and po have ldp rows, a multiple of four, those
 * of po past nodd zero. Four pairs at a time, the fourteen column sums of a
 * part in registers. info is 1 for an |N| that is not positive or not finite. */
void pg4_interpolate_r64(int64_t neven, int64_t nodd, int64_t ldp, const double *pe, const double *po,
                             const double *se, const double *so, const int32_t *pair_a, const int32_t *pair_b,
                             const double *w, double scale,
                             double *x, double *nw, double *q, double *dipole, double *monopole, int32_t *info,
                             const double *x0, double *rho)
{
#define LEVEL(kind, out) interpolate(kind, neven, nodd, ldp, pe, po, se, so, pair_a, pair_b, w, scale, x, out, x0, rho)
    *info = rho ? LEVEL(NODES, nw) : dipole ? LEVEL(DIPOLES, dipole) : monopole ? LEVEL(MONOPOLES, monopole) : nw ? LEVEL(NORMALS, nw) : LEVEL(CHARGES, q);
#undef LEVEL
}

/* nc components at the rows pair_a and pair_b from their even and odd parts. */
static inline __attribute__((always_inline))
void density_rows(const int nc, int64_t neven, int64_t ldp, const double *pe, const double *po,
                  const double *de, const double *dod, const int32_t *pair_a, const int32_t *pair_b,
                  const double *w, double scale, double *rho)
{
    for (int64_t k = 0; k < neven; k += 2) {
        const int64_t k1 = k + 1 < neven ? k + 1 : k;
        const int64_t a0 = pair_a[k] - 1, a1 = pair_a[k1] - 1, b0 = pair_b[k] - 1, b1 = pair_b[k1] - 1;
        const float64x2_t wa = vmulq_n_f64(vld1q_lane_f64(w + a1, vld1q_dup_f64(w + a0), 1), scale);
        const float64x2_t wb = vmulq_n_f64(vld1q_lane_f64(w + b1, vld1q_dup_f64(w + b0), 1), scale);
        float64x2_t a[3], b[3];
        for (int c = 0; c < nc; ++c) {
            float64x2_t e = vmulq_n_f64(vld1q_f64(pe + k), de[c]), o = vmulq_n_f64(vld1q_f64(po + k), dod[c]);
            for (int j = 1; j < NE; ++j) e = vfmaq_n_f64(e, vld1q_f64(pe + k + j*ldp), de[c + 3*j]);
            for (int j = 1; j < NO; ++j) o = vfmaq_n_f64(o, vld1q_f64(po + k + j*ldp), dod[c + 3*j]);
            a[c] = vmulq_f64(wa, vaddq_f64(e, o));
            b[c] = vmulq_f64(wb, vsubq_f64(e, o));
        }
        /* A row on the diagonal is its own mirror, and an odd count stores
         * its last row twice: the row k last. */
        vst1q_f64(rho + nc*b1, vzip2q_f64(b[0], b[1])); if (nc == 3) vst1q_lane_f64(rho + 3*b1 + 2, b[2], 1);
        vst1q_f64(rho + nc*a1, vzip2q_f64(a[0], a[1])); if (nc == 3) vst1q_lane_f64(rho + 3*a1 + 2, a[2], 1);
        vst1q_f64(rho + nc*b0, vzip1q_f64(b[0], b[1])); if (nc == 3) vst1q_lane_f64(rho + 3*b0 + 2, b[2], 0);
        vst1q_f64(rho + nc*a0, vzip1q_f64(a[0], a[1])); if (nc == 3) vst1q_lane_f64(rho + 3*a0 + 2, a[2], 0);
    }
}

/* The density of nc = 2 or 3 components at the mid nodes of one level,
 * rho(nc,i) = scale w(i) density, by the same even and odd parts as
 * pg4_interpolate_r64: de(3,6) and dod(3,4) at the VR4 nodes, against the
 * first columns of pe and po. */
void pg4_density_r64(int64_t nc, int64_t neven, int64_t ldp, const double *pe, const double *po,
                      const double *de, const double *dod, const int32_t *pair_a, const int32_t *pair_b,
                      const double *w, double scale, double *rho)
{
    if (nc == 2) density_rows(2, neven, ldp, pe, po, de, dod, pair_a, pair_b, w, scale, rho);
    else density_rows(3, neven, ldp, pe, po, de, dod, pair_a, pair_b, w, scale, rho);
}

/* Four targets, from the source point, in two pairs. */
typedef struct { float64x2_t x[2], y[2], z[2]; } quad_r64;

/* The targets off the surface S, with normals n when given. */
static inline __attribute__((always_inline))
void quad_off(const double *S, double reach, double tilt, const quad_r64 *q, const quad_r64 *n, uint64x2_t off[2])
{
    const float64x2_t one = vdupq_n_f64(1);
    for (int h = 0; h < 2; ++h) {
        const float64x2_t x = q->x[h], y = q->y[h], z = q->z[h];
#define ALONG(k, x, y, z) vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(x, S[3*(k)]), y, S[3*(k) + 1]), z, S[3*(k) + 2])
        const float64x2_t a = ALONG(0, x, y, z), b = ALONG(1, x, y, z), c = ALONG(2, x, y, z);
        const float64x2_t pa = vfmaq_n_f64(vmulq_n_f64(a, S[9]), b, S[10]), pb = vmulq_n_f64(b, S[11]);
        const float64x2_t s = vfmsq_f64(vfmsq_f64(c, a, pa), b, pb);
        const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(x, x), y, y), z, z);
        const float64x2_t far = vmulq_n_f64(r2, reach), w = vmaxq_f64(one, vmulq_f64(far, far));
        off[h] = vcagtq_f64(s, w);
        if (n) {
            const float64x2_t ga = vfmaq_n_f64(pa, a, S[9]), gb = vfmaq_n_f64(vfmaq_n_f64(pb, b, S[11]), a, S[10]);
            const float64x2_t m[3] = {n->x[h], n->y[h], n->z[h]};
            float64x2_t gg = vdupq_n_f64(0), ng = gg;
            for (int i = 0; i < 3; ++i) {
                const float64x2_t g = vfmsq_n_f64(vfmsq_n_f64(vdupq_n_f64(S[6 + i]), ga, S[i]), gb, S[3 + i]);
                gg = vfmaq_f64(gg, g, g);
                ng = vfmaq_f64(ng, g, m[i]);
            }
            const float64x2_t t = vmulq_n_f64(w, tilt);
            off[h] = vorrq_u64(off[h], vcltq_f64(vmulq_f64(ng, ng), vmulq_f64(vfmsq_f64(one, t, t), gg)));
        }
#undef ALONG
    }
}

enum { NLEVEL = 6, NGROUP = NLEVEL + 2, GROUP1 = -3 };
/* The tests of a target off the surface: none, by height, or by height and normal. */
enum { ANY, HEIGHT, TILT };

static inline __attribute__((always_inline))
void route(const int test, int64_t m, const double *tx, const double *tnx, const double *x0, const int32_t *self,
           const double *points, const double *rho, const double *rho_off, const double *surface, double reach, double tilt,
           int32_t *group, int64_t *counts, int64_t *ids)
{
    /* Without counts, group(m) has each target's group, and ids is scratch. */
    const int lists = counts != 0;
    /* Edges 12, 23, 31, then the medians from 1, 2 and 3. */
    static const int8_t from[6] = {0, 1, 2, 0, 1, 2}, to[6] = {1, 2, 0, 5, 3, 4};
    double on[NLEVEL], off_t[NLEVEL], c[6], p[6][3], ratio[6];
    for (int l = 0; l < NLEVEL; ++l) {
        on[l] = 0.5*(rho[l] + 1/rho[l]);
        off_t[l] = test ? 0.5*(rho_off[l] + 1/rho_off[l]) : on[l];
    }
    for (int i = 0; i < 6; ++i) {
        const double *v = points + 3*i, *u = points + 3*from[i], *w = points + 3*to[i];
        const double d[3] = {u[0] - w[0], u[1] - w[1], u[2] - w[2]};
        ratio[i] = (i < 3 ? 1 : 0.5)/sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
        c[i] = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
        for (int k = 0; k < 3; ++k) p[i][k] = -2*v[k];
    }
    const float64x2_t zero = vdupq_n_f64(0), half = vdupq_n_f64(0.5);
    const float64x2_t ox = vdupq_n_f64(x0[0]), oy = vdupq_n_f64(x0[1]), oz = vdupq_n_f64(x0[2]);
    const int32x4_t lane = {1, 2, 3, 4};
    /* Bytes that move the set bits' words to the front, and their number. */
#define WORD(k) 4*(k), 4*(k) + 1, 4*(k) + 2, 4*(k) + 3
#define PACK(a, b, c, d) {WORD(a), WORD(b), WORD(c), WORD(d)}
    static const uint8_t pack[16][16] = {PACK(0,0,0,0), PACK(0,0,0,0), PACK(1,0,0,0), PACK(0,1,0,0),
        PACK(2,0,0,0), PACK(0,2,0,0), PACK(1,2,0,0), PACK(0,1,2,0), PACK(3,0,0,0), PACK(0,3,0,0),
        PACK(1,3,0,0), PACK(0,1,3,0), PACK(2,3,0,0), PACK(0,2,3,0), PACK(1,2,3,0), PACK(0,1,2,3)};
#undef PACK
#undef WORD
    static const uint8_t members[16] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4};
    const int64_t stride = m + 3;
    static const int32_t yes = 1;
    const int32x4_t bit = {0, 1, 2, 3};
    int64_t at[NGROUP] = {0}, left = m;
    int32_t *list = lists ? group + NGROUP*stride : (int32_t *)ids;
    const int32x4_t level1 = vdupq_n_s32(GROUP1);
    if (test == ANY) {
        /* |y - p| + |y - q| is at least twice the distance from the chord's
         * midpoint, so every ratio passes level 1 beyond this sphere. */
        double far = 0;
        for (int i = 0; i < 6; ++i) {
            const double *u = points + 3*from[i], *w = points + 3*to[i];
            const double b[3] = {0.5*(u[0] + w[0]), 0.5*(u[1] + w[1]), 0.5*(u[2] + w[2])};
            const double radius = sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2]) + 0.5*(i < 3 ? on[0] : on[0] - 0.5)/ratio[i];
            if (!(radius <= far)) far = radius;
        }
        const float64x2_t far2 = vdupq_n_f64(far*far*(1 + 1e-12));
        const uint32x4_t one = {1, 2, 4, 8};
        int64_t i = 0;
        left = 0;
        for (; i + 4 <= m; i += 4) {
            const float64x2x3_t ta = vld3q_f64(tx + 3*i), tb = vld3q_f64(tx + 3*i + 6);
            const uint32x4_t sf = vld1q_u32((const uint32_t *)self + i);
            const float64x2_t xa = vsubq_f64(ta.val[0], ox), ya = vsubq_f64(ta.val[1], oy), za = vsubq_f64(ta.val[2], oz);
            const float64x2_t xb = vsubq_f64(tb.val[0], ox), yb = vsubq_f64(tb.val[1], oy), zb = vsubq_f64(tb.val[2], oz);
            const uint64x2_t a = vcgtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(xa, xa), ya, ya), za, za), far2);
            const uint64x2_t b = vcgtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(xb, xb), yb, yb), zb, zb), far2);
            const uint32x4_t out = vbicq_u32(vuzp1q_u32(vreinterpretq_u32_u64(a), vreinterpretq_u32_u64(b)), vtstq_u32(sf, sf));
            const uint32_t of = vaddvq_u32(vandq_u32(out, one));
            const uint8x16_t id = vreinterpretq_u8_s32(vaddq_s32(vdupq_n_s32((int32_t)i), lane));
            if (lists) vst1q_u8((uint8_t *)(group + at[0]), vqtbl1q_u8(id, vld1q_u8(pack[of])));
            else vst1q_s32(group + i, level1);
            vst1q_u8((uint8_t *)(list + left), vqtbl1q_u8(id, vld1q_u8(pack[15 - of])));
            at[0] += members[of];
            left += 4 - members[of];
        }
        for (; i < m; ++i) list[left++] = (int32_t)i + 1;
        for (int k = 0; k < 3; ++k) list[left + k] = 0;
    }
    for (int64_t i = 0; i < left; i += 4) {
        /* Past the last target, self targets at the source point. */
        float64x2x3_t ta, tb;
        uint32x4_t sf;
        int32x4_t id = vaddq_s32(vdupq_n_s32((int32_t)i), lane);
        const int64_t n = left - i < 4 ? left - i : 4;
        if (test == ANY) {
            /* The list ends with zeros, which stand for self targets at the source point. */
            const int32_t *l = list + i;
            const double *y[4];
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) y[k] = l[k] > 0 ? tx + 3*(int64_t)(l[k] - 1) : x0;
            const float64x2_t a = vld1q_f64(y[0]), b = vld1q_f64(y[1]), c1 = vld1q_f64(y[2]), d = vld1q_f64(y[3]);
            ta.val[0] = vzip1q_f64(a, b);
            ta.val[1] = vzip2q_f64(a, b);
            ta.val[2] = vld1q_lane_f64(y[1] + 2, vld1q_dup_f64(y[0] + 2), 1);
            tb.val[0] = vzip1q_f64(c1, d);
            tb.val[1] = vzip2q_f64(c1, d);
            tb.val[2] = vld1q_lane_f64(y[3] + 2, vld1q_dup_f64(y[2] + 2), 1);
            id = vld1q_s32(l);
            sf = vld1q_dup_u32((const uint32_t *)(l[0] > 0 ? self + l[0] - 1 : &yes));
            sf = vld1q_lane_u32((const uint32_t *)(l[1] > 0 ? self + l[1] - 1 : &yes), sf, 1);
            sf = vld1q_lane_u32((const uint32_t *)(l[2] > 0 ? self + l[2] - 1 : &yes), sf, 2);
            sf = vld1q_lane_u32((const uint32_t *)(l[3] > 0 ? self + l[3] - 1 : &yes), sf, 3);
        } else if (n == 4) {
            ta = vld3q_f64(tx + 3*i);
            tb = vld3q_f64(tx + 3*i + 6);
            sf = vld1q_u32((const uint32_t *)self + i);
        } else {
            double t[12];
            uint32_t f[4] = {1, 1, 1, 1};
            for (int k = 0; k < 12; ++k) t[k] = k < 3*n ? tx[3*i + k] : x0[k % 3];
            for (int k = 0; k < n; ++k) f[k] = (uint32_t)self[i + k];
            ta = vld3q_f64(t);
            tb = vld3q_f64(t + 6);
            sf = vld1q_u32(f);
        }
        sf = vtstq_u32(sf, sf);
        const quad_r64 q = {{vsubq_f64(ta.val[0], ox), vsubq_f64(tb.val[0], ox)}, {vsubq_f64(ta.val[1], oy), vsubq_f64(tb.val[1], oy)},
                            {vsubq_f64(ta.val[2], oz), vsubq_f64(tb.val[2], oz)}};
        uint64x2_t off[2] = {vdupq_n_u64(0), vdupq_n_u64(0)};
        if (test == TILT) {
            double t[12] = {0};
            const double *u = tnx + 3*i;
            if (n < 4) {
                for (int64_t k = 0; k < 3*n; ++k) t[k] = u[k];
                u = t;
            }
            const float64x2x3_t na = vld3q_f64(u), nb = vld3q_f64(u + 6);
            const quad_r64 v = {{na.val[0], nb.val[0]}, {na.val[1], nb.val[1]}, {na.val[2], nb.val[2]}};
            quad_off(surface, reach, tilt, &q, &v, off);
        } else if (test == HEIGHT) {
            quad_off(surface, reach, tilt, &q, 0, off);
        }
        float64x2_t t[2];
        for (int h = 0; h < 2; ++h) {
            const float64x2_t d2 = vfmaq_f64(vfmaq_f64(vmulq_f64(q.x[h], q.x[h]), q.y[h], q.y[h]), q.z[h], q.z[h]);
            float64x2_t r[6], e[6];
#pragma clang loop unroll(full)
            for (int k = 0; k < 6; ++k) {
                const float64x2_t a = vfmaq_n_f64(vaddq_f64(d2, vdupq_n_f64(c[k])), q.x[h], p[k][0]);
                r[k] = vsqrtq_f64(vmaxq_f64(zero, vfmaq_n_f64(vfmaq_n_f64(a, q.y[h], p[k][1]), q.z[h], p[k][2])));
            }
#pragma clang loop unroll(full)
            for (int k = 0; k < 6; ++k) e[k] = vmulq_n_f64(vaddq_f64(r[from[k]], r[to[k]]), ratio[k]);
            t[h] = vminq_f64(vminq_f64(vminq_f64(e[0], e[1]), e[2]),
                             vaddq_f64(half, vminq_f64(vminq_f64(e[3], e[4]), e[5])));
        }
        uint32x4_t g = vdupq_n_u32(0);
#pragma clang loop unroll(full)
        for (int l = 0; l < NLEVEL; ++l) {
            uint64x2_t in[2];
            for (int h = 0; h < 2; ++h) in[h] = vcleq_f64(t[h], vbslq_f64(off[h], vdupq_n_f64(off_t[l]), vdupq_n_f64(on[l])));
            g = vsubq_u32(g, vuzp1q_u32(vreinterpretq_u32_u64(in[0]), vreinterpretq_u32_u64(in[1])));
        }
        g = vbslq_u32(sf, vdupq_n_u32(NLEVEL + 1), g);
        if (!lists) {
            int32_t l[4], k4[4];
            const int32x4_t to = vaddq_s32(vreinterpretq_s32_u32(g), level1);
            if (test != ANY && n == 4) {
                vst1q_s32(group + i, to);
                continue;
            }
            vst1q_s32(l, id); vst1q_s32(k4, to);
            for (int k = 0; k < n; ++k) group[l[k] - 1] = k4[k];
            continue;
        }
        uint32_t of = vaddvq_u32(vshlq_u32(vdupq_n_u32(1), vaddq_s32(vreinterpretq_s32_u32(vshlq_n_u32(g, 2)), bit)));
        if (n < 4) of &= 0x11111111u*((1u << n) - 1);
#pragma clang loop unroll(full)
        for (int l = 0; l < NGROUP; ++l, of >>= 4) {
            vst1q_u8((uint8_t *)(group + l*stride + at[l]), vqtbl1q_u8(vreinterpretq_u8_s32(id), vld1q_u8(pack[of & 15])));
            at[l] += members[of & 15];
        }
    }
    if (!lists) return;
    for (int l = 0; l < NGROUP; ++l) {
        for (int64_t k = 0; k < at[l]; ++k) ids[k] = group[l*stride + k];
        ids += counts[l] = at[l];
    }
}

/* The groups of one source's m targets by the Bernstein ellipses of the
 * source's edges and medians. For a chord pq a target y has the ratio
 * (|y - p| + |y - q|)/|p - q|, 1 on the chord and (rho + 1/rho)/2 on its
 * ellipse of parameter rho: a rule on the source converges with rho, since
 * the kernel's singularities nearest to a side of the source lie at those
 * points of the side's complex line. t(y) is the smallest ratio of the edges
 * and 1 + (ratio - 1)/2 of the medians, which close the gap at the centre.
 * points(3,6) holds the vertices 1:3 and the midpoints of the edges 31, 12
 * and 23, all from the source point x0.
 * A target takes the first level l = 1..6 with t > (r + 1/r)/2 for
 * r = rho(l), nonincreasing, 7 when there is none and 8 when self. counts(8)
 * and ids(m), one-based; group(m+3,9) is scratch and m < 2^31. Without counts,
 * group(m) has the level less 4 of each target, and ids(m+3) is scratch.
 * Given surface, r = rho_off(l) for a target off the source's surface, that
 * is |s| > w, with d = x - x0, a = surface(:,1).d, b = surface(:,2).d and
 * s = surface(:,3).d - a (S1 a + S2 b) - S3 b^2, S = surface(:,4): the
 * height over the source's quadric in units of the caller's threshold. For
 * tilt < 1 it is also off with a sine of tilt w or more between its unit
 * normal tnx and grad s. w = max(1, (reach |d|^2)^2) loosens both far from
 * the source.
 * Without surface, targets outside a sphere around every ellipse of level 1
 * take that level by their distance from x0 alone, ahead of its others.
 * Four targets at a time, without branches. Each four append their ids to
 * the columns of group: one sum over the four holds a nibble per group with the
 * bits of its members, and a table moves those to the front. */
void pg4_route_r64(int64_t m, const double *tx, const double *tnx, const double *x0, const int32_t *self,
                    const double *points, const double *rho, const double *rho_off, const double *surface, double reach, double tilt,
                    int32_t *group, int64_t *counts, int64_t *ids)
{
#define ROUTE(test) route(test, m, tx, tnx, x0, self, points, rho, rho_off, surface, reach, tilt, group, counts, ids)
    if (!surface) ROUTE(ANY);
    else if (tnx && tilt < 1) ROUTE(TILT);
    else ROUTE(HEIGHT);
#undef ROUTE
}
