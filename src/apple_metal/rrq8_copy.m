// Order 8 on Metal: the host rounds each patch in its own frame, and copies a group's inputs to the GPU and the result back.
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

// A patch in its frame: the axis e1 from the vertices' mean to the first
// vertex, e3 their plane's normal, the origin below the patch's lowest node and
// the unit of length sqrt(2 area)/1.25. False if it is degenerate or not finite.
bool rrq8_metal_pack(const rrq8_metal_sources *a, const rrq8_metal_tables *t, int q, struct patch *p, bool *bent)
{
    const double *sx = a->sx + 3*NV*(size_t)q, *snx = a->snx + 3*NV*(size_t)q, *sw = a->sw + NV*(size_t)q;
    const double *vertex = a->vertices + 9*(size_t)q;
    if (!rrq8_metal_finite(sx, 3*NV) || !rrq8_metal_finite(snx, 3*NV) || !rrq8_metal_finite(sw, NV) || !rrq8_metal_finite(vertex, 9) ||
        !rrq8_metal_finite(a->sxbd + 3*NE*(size_t)q, 3*NE) || !rrq8_metal_finite(a->dsxbd + 3*NE*(size_t)q, 3*NE) ||
        (a->ball && !rrq8_metal_finite(a->ball + 4*(size_t)q, 4)))
        return false;
    double c[3], u[3], v[3], e[3][3], area = 0, normal[3] = {0}, mean[3] = {0}, lowest = 0;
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
    for (int j = 0; j < NV; ++j) {
        area += sw[j];
        double h = 0;
        for (int k = 0; k < 3; ++k) {
            normal[k] += snx[3*j + k];
            mean[k] += sx[3*j + k]/NV;
            h += e[2][k]*(sx[3*j + k] - c[k]);
        }
        if (h < lowest) lowest = h;
    }
    if (!(plane > 0) || !(area > 0)) return false;
    const double alpha = 1.25/sqrt(2*area);
    for (int k = 0; k < 3; ++k) c[k] += 1.25*lowest*e[2][k];
    p->alpha = (float)alpha;
    p->orientation = dot(e[2], normal) < 0 ? -1 : 1;
    for (int k = 0; k < 3; ++k) {
        split(c[k], &p->c[k], &p->c_lo[k]);
        for (int i = 0; i < 3; ++i) split(alpha*e[i][k], &p->m[i][k], &p->m_lo[i][k]);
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

// ---- Copy in and copy out, for the steps one by one. ----

int rrq16_metal_copy_out_r64(const void *u, int64_t m, const int *ids, int nout, int nt, double *pot);

int rrq8_metal_copy_in_r32(const rrq8_metal_sources *a, const rrq8_metal_tables *t, const int64_t *local_start, int64_t m,
                           const double *tx, const double *tnx, const int *self, const int *hself, int nin,
                           const double *sigma, int64_t address[7])
{
    const size_t P = a->patches, M = m;
    const double bytes[7] = {8.*M, 24.*M, 12.*M, 4.*M, 4.*M, (double)sizeof(struct patch)*P, 4.*nin*NV*P};
    // Reading contents keeps an array until the pool ends, and Fortran and MEX callers have no pool.
    @autoreleasepool {
        void *at[7];
        for (int i = 0; i < 7; ++i) {
            pg_gpu_reserve(bytes[i], &address[i]);
            if (!address[i]) return -4;
            at[i] = ARRAY(address[i]).contents;
        }
        for (size_t q = 0; q < P; ++q) {
            bool bent;
            if (!rrq8_metal_pack(a, t, (int)q, (struct patch *)at[5] + q, &bent) || bent) {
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
        for (size_t i = 0; i < (size_t)nin*NV*P; ++i) ((float *)at[6])[i] = (float)sigma[i];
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
