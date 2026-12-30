/* Step 2 on Apple ARM64: the group of each target. The math is classify in python/pg_operators.py, with all points taken from vertex 1.
 * vr16.c, vr8.c and vr4.c call it with the numbers of their order, from orders/vr16_autogen.h, vr8_autogen.h and vr4_autogen.h. */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef double two __attribute__((vector_size(16)));
#define INLINE static inline __attribute__((always_inline))
#define FUSED _Pragma("clang fp contract(fast)")      /* also where the file is built without fused multiply-adds */
#define ALL(k, n) _Pragma("clang loop unroll(full)") for (int k = 0; k < (n); ++k)

INLINE double dot(const double *a, const double *b) { FUSED return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
INLINE two along(const two *a, const double *b) { FUSED return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
INLINE two square(two a, two b, two c) { FUSED return a*a + b*b + c*c; }
INLINE two least(two a, two b, two c) { return vminq_f64(vminq_f64(a, b), c); }
INLINE void cross(const double *a, const double *b, double s, double *c)
{
    FUSED
    c[0] = s*(a[1]*b[2] - a[2]*b[1]); c[1] = s*(a[2]*b[0] - a[0]*b[2]); c[2] = s*(a[0]*b[1] - a[1]*b[0]);
}
INLINE void less(const double *x, const double *v, two *a)
{
    const float64x2x3_t t = vld3q_f64(x);
    ALL(c, 3) a[c] = (two)t.val[c] - v[c];
}

/* limits has the limits of one kernel by level and place, and balls those of L1 and L2-1 at order 16. Eight targets go together, in pairs w. */
INLINE int classify(int order, const double (*limits)[3], const double *balls, double on_surface, double unevenness, const double *uv, int m,
                    const double *edge_mid, const double *sx, const double *tx, const double *v, int32_t *group)
{
    FUSED
    enum { T = 4 };
    const int nv = order*(order + 1)/2, nf = order == 16 ? 6 : 3, nl = order == 16 ? 1 : 2;     /* nodes, foci, limits of a kernel */
    double e2[3], e3[3], S[3], N[3], in2[3], in3[3], bend[3][3], rise[3];
    ALL(c, 3) { e2[c] = v[3 + c] - v[c]; e3[c] = v[6 + c] - v[c]; }
    cross(e2, e3, 1, S);
    const double S2 = dot(S, S), size = sqrt(S2);
    ALL(c, 3) N[c] = S[c]/size;
    cross(e3, S, 1/S2, in2);                        /* the barycentric coordinates of vertices 2 and 3 along x */
    cross(S, e2, 1/S2, in3);

    two mid[3][3] = {{{0}}}, off2 = {0};
    for (int j = 0; j < nv; j += 2) {
        const float64x2x3_t p = vld3q_f64(edge_mid + 3*j);
        two x[3];
        less(sx + 3*j, v, x);
        ALL(b, 3) ALL(c, 3) mid[b][c] += (two)p.val[b]*x[c];
    }
    ALL(c, 3) {                                     /* edges 31, 12 and 23 */
        bend[0][c] = mid[0][c][0] + mid[0][c][1] - e3[c]/2;
        bend[1][c] = mid[1][c][0] + mid[1][c][1] - e2[c]/2;
        bend[2][c] = mid[2][c][0] + mid[2][c][1] - (e2[c] + e3[c])/2;
    }
    ALL(b, 3) rise[b] = dot(N, bend[b]);
    for (int j = 0; j < nv; j += 2) {
        const float64x2x2_t l = vld2q_f64(uv + 2*j);
        const two l2 = l.val[0], l3 = l.val[1], l1 = 1 - l2 - l3, h = 4*(rise[0]*l1*l3 + rise[1]*l1*l2 + rise[2]*l2*l3);
        two x[3];
        less(sx + 3*j, v, x);
        ALL(c, 3) { const two d = x[c] - l2*e2[c] - l3*e3[c] - h*N[c]; off2 += d*d; }
    }
    const double uneven = unevenness*(off2[0] + off2[1])/(nv*size);

    /* The ends of the edges, or of their halves, once around the patch, and one over the distance to the next. */
    double focus[6][3], per[6];
    ALL(c, 3) {
        const double vertex[4] = {0, e2[c], e3[c], 0};
        ALL(k, 3) if (nf == 6) { focus[2*k][c] = vertex[k]; focus[2*k + 1][c] = (vertex[k] + vertex[k + 1])/2; } else focus[k][c] = vertex[k];
    }
    ALL(k, nf) {
        double d[3];
        ALL(c, 3) d[c] = focus[(k + 1)%nf][c] - focus[k][c];
        per[k] = 1/sqrt(dot(d, d));
    }
    const double most = on_surface*fmax(fmax(fabs(rise[0]), fabs(rise[1])), fmax(fabs(rise[2]), 1e-9/per[0]));
    two limit[2][3];
    ALL(q, nl) ALL(k, 3) limit[q][k] = vdupq_n_f64(limits[q][k] + uneven);

    double center[4][3], far2[4];                   /* order 16: the balls of the rectangles and of the patch, up to the limit of their level */
    if (order == 16) ALL(k, 4) {
        double x[4][3], r2 = k < 3 ? size/12 : size/2;
        ALL(c, 3) {
            const double u[3] = {0, e2[c], e3[c]}, a = u[k%3], b = u[(k + 1)%3], d = u[(k + 2)%3], g = (a + b + d)/3;
            x[0][c] = a; x[1][c] = k < 3 ? (a + b)/2 : b; x[2][c] = k < 3 ? g : d; x[3][c] = k < 3 ? (a + d)/2 : a;
            center[k][c] = k < 3 ? (2*x[0][c] + x[1][c] + 2*x[2][c] + x[3][c])/6 : g;
        }
        ALL(i, 4) {
            double d[3];
            ALL(c, 3) d[c] = x[i][c] - center[k][c];
            r2 = fmax(r2, dot(d, d));
        }
        far2[k] = balls[k < 3]*balls[k < 3]*r2;
    }

    for (int i = 0; i < m; i += 2*T) {
        const int n = m - i < 2*T ? m - i : 2*T;
        const double *t = tx + 3*i;
        double rest[6*T];
        int32_t g[2*T];
        if (n < 2*T) {
            for (int j = 0; j < 2*T; ++j) memcpy(rest + 3*j, t + 3*(j < n ? j : 0), 3*sizeof *t);
            t = rest;
        }
        two a[T][3], l1[T], l2[T], l3[T], y[T][3], ratio[T];
        int64x2_t is[T];
        ALL(w, T) {
            less(t + 6*w, v, a[w]);
            l2[w] = along(a[w], in2); l3[w] = along(a[w], in3); l1[w] = 1 - l2[w] - l3[w];
        }
        ALL(w, T) {                                 /* moved by the bend at the point of the triangle next to it */
            const two zero = {0}, i1 = vmaxq_f64(l1[w], zero), i2 = vmaxq_f64(l2[w], zero), i3 = vmaxq_f64(l3[w], zero), s = i1 + i2 + i3;
            const two scale = 4/(s*s), p0 = scale*i1*i3, p1 = scale*i1*i2, p2 = scale*i2*i3;
            ALL(c, 3) y[w][c] = a[w][c] - p0*bend[0][c] - p1*bend[1][c] - p2*bend[2][c];
        }
        ALL(w, T) {
            two d[6];
            ALL(k, nf) d[k] = vsqrtq_f64(square(y[w][0] - focus[k][0], y[w][1] - focus[k][1], y[w][2] - focus[k][2]));
            ratio[w] = least((d[0] + d[1])*per[0], (d[1] + d[2])*per[1], (d[2] + d[3%nf])*per[2]);
            if (nf == 6) ratio[w] = vminq_f64(ratio[w], least((d[3] + d[4])*per[3], (d[4] + d[5])*per[4], (d[5] + d[0])*per[5]));
        }
        ALL(w, T) {
            const two b2 = along(y[w], in2), b3 = along(y[w], in3), r = ratio[w] - 1;
            const two h = along(a[w], N) - 4*(rise[0]*l1[w]*l3[w] + rise[1]*l1[w]*l2[w] + rise[2]*l2[w]*l3[w]);
            const uint64x2_t over = vcgezq_f64(least(b2, b3, 1 - b2 - b3)), on = vcaleq_f64(h, most*r*r);
            uint64x2_t past[2];
            ALL(q, nl) past[q] = vcgeq_f64(ratio[w], vbslq_f64(over, limit[q][1], vbslq_f64(on, limit[q][2], limit[q][0])));
            if (order != 16) is[w] = vaddq_s64(vdupq_n_s64(3), vreinterpretq_s64_u64(vaddq_u64(past[0], past[1])));
            else {                                  /* group16: from its last case to its first */
                uint64x2_t out[4];
                ALL(k, 4) out[k] = vcgeq_f64(square(a[w][0] - center[k][0], a[w][1] - center[k][1], a[w][2] - center[k][2]), vdupq_n_f64(far2[k]));
                const uint64x2_t q12 = vandq_u64(out[0], out[1]), q31 = vandq_u64(out[2], out[0]), q23 = vandq_u64(out[1], out[2]);
                int64x2_t z = vbslq_s64(q12, vdupq_n_s64(1), vdupq_n_s64(2));
                z = vbslq_s64(q31, vdupq_n_s64(0), z);
                z = vbslq_s64(q23, vdupq_n_s64(-1), z);
                z = vbslq_s64(past[0], z, vdupq_n_s64(3));
                z = vbslq_s64(vandq_u64(q12, out[2]), vdupq_n_s64(-2), z);
                is[w] = vbslq_s64(out[3], vdupq_n_s64(-3), z);
            }
        }
        ALL(w, T) vst1_s32(g + 2*w, vmovn_s64(is[w]));
        memcpy(group + i, g, n*sizeof *g);
    }
    return 0;
}
#undef FUSED
#undef ALL
