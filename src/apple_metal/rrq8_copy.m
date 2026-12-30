// Orders 8 and 4 on Metal: the host rounds each patch in its own frame, and copies a group's inputs to the GPU and the result back.
#import <Metal/Metal.h>
#import "rrq8_metal.h"
#include <math.h>
#include <string.h>

static double dot(const double *a, const double *b)
{
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
static void cross(const double *a, const double *b, double *c)
{
    c[0] = a[1]*b[2] - a[2]*b[1];
    c[1] = a[2]*b[0] - a[0]*b[2];
    c[2] = a[0]*b[1] - a[1]*b[0];
}

bool rrq8_metal_finite(const double *x, size_t n)
{
    double zero = 0;
    for (size_t i = 0; i < n; ++i) zero += 0*x[i]; // NaN from an infinite x[i] or a NaN
    return zero == 0;
}

// The frame of a patch with nv nodes: the axis e1 from the vertices' mean to the first
// vertex, e3 their plane's normal, the origin c below the patch's lowest node and
// the unit of length 1/alpha = sqrt(2 area)/1.25. It is what a patch of either order starts with on the GPU, 26 floats:
// m, m_lo, c, c_lo, alpha and orientation. False if the patch is degenerate or not finite.
static bool pack_frame(int nv, const double *sx, const double *snx, const double *sw, const double *vertex, struct patch_frame *out,
                       double c[3], double e[3][3], double mean[3], double *area, double *alpha)
{
    if (!rrq8_metal_finite(sx, 3*nv) || !rrq8_metal_finite(snx, 3*nv) || !rrq8_metal_finite(sw, nv) || !rrq8_metal_finite(vertex, 9))
        return false;
    double u[3], v[3], normal[3] = {0}, lowest = 0;
    *area = mean[0] = mean[1] = mean[2] = 0;
    for (int k = 0; k < 3; ++k) {
        c[k] = (vertex[k] + vertex[3 + k] + vertex[6 + k])/3;
        u[k] = vertex[3 + k] - vertex[k];
        v[k] = vertex[6 + k] - vertex[k];
        e[0][k] = vertex[k] - c[k];
    }
    cross(u, v, e[2]);
    const double plane = sqrt(dot(e[2], e[2])), first = sqrt(dot(e[0], e[0]));
    for (int k = 0; k < 3; ++k) { e[2][k] /= plane; e[0][k] /= first; }
    cross(e[2], e[0], e[1]);
    for (int j = 0; j < nv; ++j) {
        *area += sw[j];
        double h = 0;
        for (int k = 0; k < 3; ++k) {
            normal[k] += snx[3*j + k];
            mean[k] += sx[3*j + k]/nv;
            h += e[2][k]*(sx[3*j + k] - c[k]);
        }
        if (h < lowest) lowest = h;
    }
    if (!(plane > 0) || !(*area > 0)) return false;
    *alpha = 1.25/sqrt(2 * *area);
    for (int k = 0; k < 3; ++k) c[k] += 1.25*lowest*e[2][k];
    for (int k = 0; k < 3; ++k) {
        split(c[k], &out->c[k], &out->c_lo[k]);
        for (int i = 0; i < 3; ++i) split(*alpha*e[i][k], &out->m[i][k], &out->m_lo[i][k]);
    }
    out->alpha = (float)*alpha;
    out->orientation = dot(e[2], normal) < 0 ? -1 : 1;
    return true;
}

// A patch of order 8. False if it is degenerate or not finite.
bool rrq8_metal_pack(const rrq8_metal_sources *a, const rrq8_metal_tables *t, int q, struct patch *p, bool *bent)
{
    const double *sx = a->sx + 3*NV*(size_t)q, *snx = a->snx + 3*NV*(size_t)q, *sw = a->sw + NV*(size_t)q;
    const double *vertex = a->vertices + 9*(size_t)q;
    double c[3], e[3][3], area, mean[3], alpha;
    if (!pack_frame(NV, sx, snx, sw, vertex, &p->frame, c, e, mean, &area, &alpha) ||
        !rrq8_metal_finite(a->sxbd + 3*NE*(size_t)q, 3*NE) || !rrq8_metal_finite(a->dsxbd + 3*NE*(size_t)q, 3*NE) ||
        (a->ball && !rrq8_metal_finite(a->ball + 4*(size_t)q, 4)))
        return false;
    for (int k = 0; k < 3; ++k) {
        split(a->ball ? a->ball[4*(size_t)q + k] : mean[k], &p->ball[k], &p->ball_lo[k]);
    }
    split(a->ball ? a->ball[4*(size_t)q + 3] : 2.5*2.5*area, &p->ball_r2, &p->ball_r2_lo);

    // alpha R (y - c), or without c
#define LOCAL(i, y, c) (alpha*(e[i][0]*((y)[0] - (c)[0]) + e[i][1]*((y)[1] - (c)[1]) + e[i][2]*((y)[2] - (c)[2])))
    static const double zero[3];
    double w[3][3], l[NV][3], height[NV], g[3][3] = {{0}}, b[3] = {0};
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < 3; ++i) {
            w[k][i] = LOCAL(i, vertex + 3*k, c);
            split(w[k][i], &p->corner[k][i], &p->corner_lo[k][i]);
        }
    const double twice = (w[1][0] - w[0][0])*(w[2][1] - w[0][1]) - (w[1][1] - w[0][1])*(w[2][0] - w[0][0]);
    for (int k = 0; k < 3; ++k) {
        const double dx = w[(k + 1)%3][0] - w[k][0], dy = w[(k + 1)%3][1] - w[k][1];
        p->chord[k] = (float)(1/hypot(dx, dy));
        p->inward[k][0] = (float)(-dy/twice);
        p->inward[k][1] = (float)(dx/twice);
    }
    for (int j = 0; j < NV; ++j) {
        double x[3];
        for (int i = 0; i < 3; ++i) {
            x[i] = LOCAL(i, sx + 3*j, c);
            p->x[j][i] = (float)x[i];
            p->n[j][i] = (float)(LOCAL(i, snx + 3*j, zero)/alpha);
        }
        p->jacobian[j] = (float)(alpha*alpha*sw[j]/t->mid_weights[j]);
        // The barycentric coordinates over the vertex plane and the height, for the quadratic through the vertices
        // that is nearest to the nodes.
        for (int k = 0; k < 3; ++k)
            l[j][k] = ((x[1] - w[k][1])*(w[(k + 1)%3][0] - w[k][0]) - (x[0] - w[k][0])*(w[(k + 1)%3][1] - w[k][1]))/twice;
        height[j] = x[2] - w[0][2];
        const double s[3] = {l[j][1]*l[j][2], l[j][2]*l[j][0], l[j][0]*l[j][1]};
        for (int k = 0; k < 3; ++k) {
            b[k] += height[j]*s[k];
            for (int i = 0; i < 3; ++i) g[k][i] += s[k]*s[i];
        }
    }
    // Too bent for one fit, by the rule of patchgeom16's order 8 on CUDA: a rise over the vertex plane above 0.2 of the
    // shortest altitude, or normals at two vertices more than 40 degrees apart. An edge's tangent at an end is the sum
    // of its Legendre coefficients, for t=-1 with alternating signs.
    double rise = 0, longest = 0, end[3][2][3] = {{{0}}}, n[3][3];
    for (int j = 0; j < NV; ++j) rise = fmax(rise, fabs(height[j]));
    for (int k = 0; k < 3; ++k) longest = fmax(longest, 1/(double)p->chord[k]);
    *bent = rise*longest > 0.2*fabs(twice);
    for (int k = 0; k < 3; ++k)
        for (int j = 0; j < 8; ++j)
            for (int m = 0; m < 8; ++m)
                for (int i = 0; i < 3; ++i) {
                    const double s = t->leg[m + 8*j]*a->dsxbd[3*(j + 8*(k + 3*(size_t)q)) + i];
                    end[k][1][i] += s;
                    end[k][0][i] += m & 1 ? -s : s;
                }
    for (int k = 0; k < 3; ++k) {
        cross(end[k][1], end[(k + 1)%3][0], n[k]);
        const double size = sqrt(dot(n[k], n[k]));
        for (int i = 0; i < 3; ++i) n[k][i] /= size;
    }
    for (int k = 0; k < 3; ++k) *bent |= dot(n[k], n[(k + 1)%3]) < 0.76604444311897804; // cos 40 degrees

    double most = 1e-9/p->chord[0], r[3][3];
    for (int k = 0; k < 3; ++k) cross(g[(k + 1)%3], g[(k + 2)%3], r[k]);
    for (int k = 0; k < 3; ++k) {
        const double bend = dot(b, r[k])/dot(g[0], r[0]);
        p->bend[k] = (float)bend;
        if (fabs(bend) > most) most = fabs(bend);
    }
    // A target is on the surface if its height over it is below a tenth of the patch's rise over its distance.
    p->bend[3] = (float)(0.1*most/4);

    for (int k = 0; k < 3; ++k) {
        double y[8][3], legendre[3][8] = {{0}};
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 3; ++i) {
                const size_t at = 3*(j + 8*(k + 3*(size_t)q));
                y[j][i] = LOCAL(i, a->sxbd + at, c);
                split(y[j][i], &p->y[8*k + j][i], &p->y_lo[8*k + j][i]);
                p->dy[8*k + j][i] = (float)LOCAL(i, a->dsxbd + at, zero);
                for (int n = 0; n < 8; ++n) legendre[i][n] += t->leg[n + 8*j]*y[j][i];
            }
        for (int i = 0; i < 3; ++i) {
            double s[8];
            pg8_metal_powers(legendre[i], s);
            for (int n = 0; n < 8; ++n) split(s[n], &p->edge[k][n][i], &p->edge_lo[k][n][i]);
        }
    }
#undef LOCAL
    return isfinite(p->bend[3]) && isfinite(p->ball_r2);
}

// A patch of order 4: the caller's arrays in the patch's frame, and the edges as rrq_edge_r64 has them, with their eight nodes
// for the weights and the powers of t through those. A target is close to these, so they are made in FP64.
static bool pack4(const rrq8_metal_sources *a, const rrq8_metal_tables *t, size_t q, struct patch4 *p)
{
    const double *nodes[4] = {a->sx + 3*NV4*q, a->rts + 3*NV4*q, a->rps + 3*NV4*q, a->snx + 3*NV4*q};
    const double *edges[2] = {a->sxbd + 3*NE4*q, a->dsxbd + 3*NE4*q};
    double c[3], e[3][3], area, mean[3], alpha;
    if (!pack_frame(NV4, nodes[0], nodes[3], a->sw + NV4*q, a->vertices + 9*q, &p->frame, c, e, mean, &area, &alpha) ||
        !rrq8_metal_finite(nodes[1], 3*NV4) || !rrq8_metal_finite(nodes[2], 3*NV4) || !rrq8_metal_finite(edges[0], 3*NE4) ||
        !rrq8_metal_finite(edges[1], 3*NE4)) return false;
    // alpha R (y - c), or without c
    static const double zero[3];
#define LOCAL(i, y, c) (alpha*(e[i][0]*((y)[0] - (c)[0]) + e[i][1]*((y)[1] - (c)[1]) + e[i][2]*((y)[2] - (c)[2])))
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < NV4; ++j) {
            p->x[j][i] = (float)LOCAL(i, nodes[0] + 3*j, c);
            p->rts[j][i] = (float)LOCAL(i, nodes[1] + 3*j, zero);
            p->rps[j][i] = (float)LOCAL(i, nodes[2] + 3*j, zero);
            p->n[j][i] = (float)(LOCAL(i, nodes[3] + 3*j, zero)/alpha);
        }
        for (int k = 0; k < 3; ++k) {
            double y[8] = {0}, legendre[8] = {0}, s[8];
            split(LOCAL(i, a->vertices + 9*q + 3*k, c), &p->corner[k][i], &p->corner_lo[k][i]);
            for (int j = 0; j < 4; ++j) {
                const double v = LOCAL(i, edges[0] + 3*(4*k + j), c), slope = LOCAL(i, edges[1] + 3*(4*k + j), zero);
                p->four[4*k + j][i] = (float)v;
                p->slope[4*k + j][i] = (float)slope;
                for (int n = 0; n < 8; ++n) y[n] += t->hermite8[n + 8*j]*v + t->hermite8[n + 8*(4 + j)]*slope;
            }
            for (int n = 0; n < 8; ++n) for (int j = 0; j < 8; ++j) legendre[n] += t->leg[n + 8*j]*y[j];
            pg8_metal_powers(legendre, s);
            for (int n = 0; n < 8; ++n) {
                double slope = 0;
                for (int m = 7; m > 0; --m) slope = slope*t->gl[n] + m*s[m];
                split(s[n], &p->edge[k][n][i], &p->edge_lo[k][n][i]);
                split(y[n], &p->y[8*k + n][i], &p->y_lo[8*k + n][i]);
                p->dy[8*k + n][i] = (float)slope;
            }
        }
    }
#undef LOCAL
    return true;
}

// ---- Copy in and copy out, for the steps one by one. ----

int rrq16_metal_copy_out_r64(const void *u, int64_t m, const int *ids, int nout, int nt, double *pot);

int rrq8_metal_copy_in_r32(const rrq8_metal_sources *a, const rrq8_metal_tables *t, const int64_t *local_start, int64_t m,
                           const double *tx, const double *tnx, const int *self, const int *hself, int nin,
                           const double *sigma, int64_t address[7])
{
    const size_t P = a->patches, M = m, nv = a->rts ? NV4 : NV, size = a->rts ? sizeof(struct patch4) : sizeof(struct patch);
    const double bytes[7] = {8.*M, 24.*M, 12.*M, 4.*M, 4.*M, (double)size*P, 4.*nin*nv*P};
    // Reading contents keeps an array until the pool ends, and Fortran and MEX callers have no pool.
    @autoreleasepool {
        void *at[7];
        for (int i = 0; i < 7; ++i) {
            pg_gpu_reserve(bytes[i], &address[i]);
            if (!address[i]) return -4;
            at[i] = ARRAY(address[i]).contents;
        }
        for (size_t q = 0; q < P; ++q) {
            bool bent = false;
            if (!(a->rts ? pack4(a, t, q, (struct patch4 *)at[5] + q) : rrq8_metal_pack(a, t, (int)q, (struct patch *)at[5] + q, &bent)) ||
                bent) {
                pg_gpu_free();
                return bent ? -100 : -1;
            }
            for (int64_t i = local_start[q] - 1; i < local_start[q + 1] - 1; ++i) {
                ((int *)at[0])[2*i] = (int)q;
                ((int *)at[0])[2*i + 1] = (int)i;
            }
        }
        for (size_t i = 0; i < 3*M; ++i) {
            split(tx[i], (float *)at[1] + i, (float *)at[1] + 3*M + i);
            ((float *)at[2])[i] = (float)tnx[i];
        }
        memcpy(at[3], self, 4*M);
        memcpy(at[4], hself, 4*M);
        for (size_t i = 0; i < nin*nv*P; ++i) ((float *)at[6])[i] = (float)sigma[i];
        return 0;
    }
}

int rrq8_metal_copy_out_r32(const void *u, int64_t m, const int *ids, int nout, int nt, double *pot)
{
    @autoreleasepool {
        if (u && pg_gpu_parts(u).count) return rrq16_metal_copy_out_r64(u, m, ids, nout, nt, pot); // order 16: what its step 8 says
        int info = pg_gpu_wait() ? -100 : u ? 0 : -3;
        if (!info) {
            const float *v = ARRAY(u).contents;
            memset(pot, 0, sizeof(double)*nout*nt);
            for (int64_t i = 0; i < m; ++i)
                for (int k = 0; k < nout; ++k) pot[nout*(size_t)(ids[i] - 1) + k] += v[nout*i + k];
        }
        pg_gpu_free();
        return info;
    }
}
