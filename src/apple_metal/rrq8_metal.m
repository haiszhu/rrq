// Order 8 of the local Laplace, Helmholtz and Stokes DLP, SLP, SLPn and DLPn on an
// Apple GPU in FP32, one plan for all twelve layers (rrq8_metal.metal).
//
// Setup. The host rounds each patch in its local frame. The GPU then lists each
// patch's targets by class. For the close targets it fits the 36 Koornwinder modes
// on each patch, with one quaternion LU, and forms a row of 36 numbers a component
// of the Laplace layer for each target. The LU, the edge tables and the modes'
// coefficients are kept for a window of patches at a time. Stokes keeps no rows: it
// keeps each patch's inverse fit and each close pair's edge weights.
//
// A density runs the mid sums, the close pairs and the gather onto the targets, in
// one command buffer. The mid sums take each patch and its density to a rule's nodes
// on the way. Only the interpolation in the parameter plane is stored for them.
#import <Metal/Metal.h>
#import "rrq8_metal.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Patches whose close rows are formed at a time.
#ifndef RRQ8_METAL_WINDOW
#define RRQ8_METAL_WINDOW 512
#endif
// Windows in one command buffer, which keeps it short on a large mesh.
#define WINDOWS 8
// Threads that share a patch's targets of one mid rule.
#ifndef RRQ8_METAL_MID_THREADS
#define RRQ8_METAL_MID_THREADS 64
#endif
// Threads that share a patch's Stokes densities and close targets.
#ifndef RRQ8_METAL_CLOSE_THREADS
#define RRQ8_METAL_CLOSE_THREADS 128
#endif
// The Bernstein ellipse of the singularity swap. The plain rule has an error of
// about rho^-16 for 1/R outside it, and the moments lose digits inside.
#ifndef RRQ8_METAL_RHO
#define RRQ8_METAL_RHO 3.0
#endif

enum { NV = 36, NMID = 654, RULES = 6, NE = 24, BLOCK = 36, TERMS = 10 };
enum { LAPLACE, HELMHOLTZ, STOKES };
static const int nodes[RULES] = {36, 45, 66, 105, 171, 231};

// Limits of the classes, a target's distances to the ends of an edge by the
// edge, by layer: those of the CPU's order 8. The Laplace SLPn has the DLP's, the
// Helmholtz layers have the Laplace ones' and the last four are the Stokes ones'.
static const double cut[8][RULES] = {{2.22, 1.97, 1.69, 1.32, 1.22, 1.145}, {2.05, 1.76, 1.57, 1.245, 1.14, 1.12},
                                     {2.22, 1.97, 1.69, 1.32, 1.22, 1.145}, {2.18, 1.97, 1.74, 1.355, 1.255, 1.20},
                                     {2.32, 1.99, 1.74, 1.39, 1.235, 1.17}, {1.93, 1.72, 1.49, 1.22, 1.14, 1.09},
                                     {2.35, 2.03, 1.76, 1.39, 1.24, 1.17},  {2.62, 2.28, 1.92, 1.505, 1.325, 1.24}};
static const double over[8][RULES] = {{2.33, 2.00, 1.70, 1.43, 1.31, 1.26}, {2.12, 1.80, 1.60, 1.36, 1.25, 1.20},
                                      {2.33, 2.00, 1.70, 1.43, 1.31, 1.26}, {2.30, 2.00, 1.74, 1.48, 1.34, 1.29},
                                      {2.33, 2.00, 1.76, 1.47, 1.33, 1.265}, {1.95, 1.74, 1.51, 1.35, 1.25, 1.20},
                                      {2.38, 2.06, 1.79, 1.47, 1.33, 1.265}, {2.65, 2.28, 1.95, 1.60, 1.40, 1.33}};
// The DLPs on the surface, Stokes last.
static const double surface[2][RULES] = {{1.70, 1.57, 1.32, 1.14, 1.085, 1.07}, {1.70, 1.52, 1.33, 1.16, 1.095, 1.065}};

// The structures of rrq8_metal.metal.
struct patch {
    float m[3][3], m_lo[3][3], c[3], c_lo[3];
    float alpha, orientation;
    float ball[3], ball_lo[3], ball_r2, ball_r2_lo;
    float corner[3][3], corner_lo[3][3], chord[3], inward[3][2];
    float bend[4];
    float x[NV][3], n[NV][3], jacobian[NV];
    float y[NE][3], y_lo[NE][3], dy[NE][3];
    float edge[3][8][3], edge_lo[3][8][3];
};
struct tables {
    float t[8], t_lo[8], w[8], lambda[8], leg[8][8];
    float cut[RULES], over[RULES], surface[RULES];
    float ellipse[2];
    float mode[NV][NV], to_mode[NV][NV];
    float du[NV][NV], dv[NV][NV], edge[NE][NV];
    float power[8][8];
    float wave[2], wave2, series[5][TERMS][2];
    int terms;
};
struct call {
    int targets, blocks;
    int patches, rule, node, nodes;
    int first, base, close;
};

extern const char rrq8_metal_source[];

static _Thread_local char message[256];

static int fail(const char *why)
{
    snprintf(message, sizeof message, "%s", why);
    return 1;
}

const char *rrq8_metal_last_error(void)
{
    return message;
}

enum { route_count, route_fill, edge_tables, fit, close_rows, mid_sum, close_sum, gather, KERNELS };

@interface RRQ8MetalPlan : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> kernel[KERNELS];
    int patches, targets, layer, equation, failures;
    int in, out;           // floats of a density at a node and of a result at a target
    long long pairs[8];
    size_t mid, close;     // pairs, the mid ones first and by rule
    id<MTLBuffer> tables, interp, weight;     // the same for all patches
    id<MTLBuffer> patch, x, x_lo, normal, self, pair; // pair by class and patch
    id<MTLBuffer> first, start, list;         // first pair of a patch's classes, pairs of a target
    id<MTLBuffer> rows, inverse;              // of the close pairs, and for Stokes of a patch's fit
    id<MTLBuffer> sigma, values, u;
}
@end
@implementation RRQ8MetalPlan
@end

// ---- Set up on the host. ----

static void split(double v, float *hi, float *lo)
{
    *hi = (float)v;
    *lo = (float)(v - *hi);
}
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

// The coefficients of t^n, n < 8, from those of the Legendre polynomials.
static void powers(const double l[8], double s[8])
{
    s[0] = l[0] - 0.5*l[2] + 0.375*l[4] - 0.3125*l[6];
    s[1] = l[1] - 1.5*l[3] + 1.875*l[5] - 2.1875*l[7];
    s[2] = 1.5*l[2] - 3.75*l[4] + 6.5625*l[6];
    s[3] = 2.5*l[3] - 8.75*l[5] + 19.6875*l[7];
    s[4] = 4.375*l[4] - 19.6875*l[6];
    s[5] = 7.875*l[5] - 43.3125*l[7];
    s[6] = 14.4375*l[6];
    s[7] = 26.8125*l[7];
}

static bool all_finite(const double *x, size_t n)
{
    double zero = 0;
    for (size_t i = 0; i < n; ++i) zero += 0*x[i]; // NaN from an infinite x[i] or a NaN
    return zero == 0;
}

// A patch in its frame: the axis e1 from the vertices' mean to the first
// vertex, e3 their plane's normal, the origin below the patch's lowest node and
// the unit of length sqrt(2 area)/1.25. False if it is degenerate or not finite.
static bool pack(const rrq8_metal_sources *a, const rrq8_metal_tables *t, int q, struct patch *p, bool *bent)
{
    const double *sx = a->sx + 3*NV*(size_t)q, *snx = a->snx + 3*NV*(size_t)q, *sw = a->sw + NV*(size_t)q;
    const double *vertex = a->vertices + 9*(size_t)q;
    if (!all_finite(sx, 3*NV) || !all_finite(snx, 3*NV) || !all_finite(sw, NV) || !all_finite(vertex, 9) ||
        !all_finite(a->sxbd + 3*NE*(size_t)q, 3*NE) || !all_finite(a->dsxbd + 3*NE*(size_t)q, 3*NE) ||
        (a->ball && !all_finite(a->ball + 4*(size_t)q, 4)))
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
            powers(legendre[i], s);
            for (int n = 0; n < 8; ++n) split(s[n], &p->edge[k][n][i], &p->edge_lo[k][n][i]);
        }
    }
#undef LOCAL
    return isfinite(p->bend[3]) && isfinite(p->ball_r2);
}

// The series of rrq8_metal.metal's phase in y = |k r|^2 and the number of
// their terms, for r up to reach.
static void pack_waves(const double *zk, double reach, struct tables *t)
{
    const double size = hypot(zk[0], zk[1]), re = size > 0 ? zk[0]/size : 1, im = size > 0 ? zk[1]/size : 0;
    const double y = fmin(4, pow(size*reach, 2)), step[2] = {-(re*re - im*im), -2*re*im}; // -(k/|k|)^2
    t->wave[0] = (float)zk[0];
    t->wave[1] = (float)zk[1];
    t->wave2 = (float)(size*size);
    double p[2] = {1, 0}, factorial = 1, most = 1; // of 2n, and y^n
    t->terms = TERMS;
    for (int n = 0; n < TERMS; ++n) {
        if (n) factorial *= (2*n - 1)*(2*n);
        if (n) most *= y;
        const double odd = factorial*(2*n + 1), next = odd*(2*n + 2)*(2*n + 3);
        const double c[5] = {1/factorial, 1/odd, (1 - 2*n)/factorial, (2*n + 2)/next, (2*n + 2)/((2*n + 5)*next)};
        for (int f = 0; f < 5; ++f)
            for (int k = 0; k < 2; ++k) t->series[f][n][k] = (float)(c[f]*p[k]);
        if (n && t->terms == TERMS && most*(2*n - 1)/factorial < 1e-9) t->terms = n;
        const double q = p[0]*step[0] - p[1]*step[1];
        p[1] = p[0]*step[1] + p[1]*step[0];
        p[0] = q;
    }
}

static void pack_tables(const rrq8_metal_tables *a, int layer, double margin, struct tables *t)
{
    const int row = layer < RRQ8_STO_DLP ? layer%4 : layer - 4;
    for (int i = 0; i < 8; ++i) {
        split(a->gl[i], &t->t[i], &t->t_lo[i]);
        t->w[i] = (float)a->wgl[i];
        t->lambda[i] = (float)(sqrt((1 - a->gl[i]*a->gl[i])*a->wgl[i])*(i & 1 ? -1 : 1));
        for (int k = 0; k < 8; ++k) t->leg[i][k] = (float)a->leg[k + 8*i];
    }
    for (int q = 0; q < RULES; ++q) {
#define FAR(v) (float)(1 + margin*((v) - 1))
        t->cut[q] = FAR(cut[row][q]);
        t->over[q] = FAR(fmax(cut[row][q], over[row][q]));
        t->surface[q] = FAR(surface[row > 3][q]);
#undef FAR
    }
    t->ellipse[0] = (float)pow(2/(RRQ8_METAL_RHO + 1/RRQ8_METAL_RHO), 2);
    t->ellipse[1] = (float)pow(2/(RRQ8_METAL_RHO - 1/RRQ8_METAL_RHO), 2);
    for (int m = 0; m < NV; ++m)
        for (int j = 0; j < NV; ++j) {
            t->mode[m][j] = (float)a->koorn_v[j + NV*m];
            t->to_mode[m][j] = (float)a->koorn_u[m + NV*j];
            t->du[m][j] = (float)a->koorn_du[m + NV*j];
            t->dv[m][j] = (float)a->koorn_dv[m + NV*j];
            if (m < NE) t->edge[m][j] = (float)a->edge_interp[m + NE*j];
        }
    for (int j = 0; j < 8; ++j) {
        double s[8];
        powers(a->leg + 8*j, s);
        for (int n = 0; n < 8; ++n) t->power[n][j] = (float)s[n];
    }
}

// ---- On the GPU. ----

// The kernels of one layer, compiled once a process.
static int compile(RRQ8MetalPlan *p)
{
    static NSMutableDictionary<NSNumber *, NSArray *> *compiled;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ compiled = [NSMutableDictionary new]; });
    NSString *names[KERNELS] = {@"route_count", @"route_fill", @"edge_tables", @"fit",
                                @"close_rows",  @"mid",        @"close",       @"gather"};
    @synchronized (compiled) {
        NSArray *kernels = compiled[@(p->layer)];
        if (!kernels) {
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe; // the two-float sums need their order
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            options.preprocessorMacros = @{@"EQUATION": @(p->equation), @"LAYER": @(p->layer%4)};
            NSError *error = nil;
            id<MTLLibrary> library = [p->device newLibraryWithSource:@(rrq8_metal_source) options:options error:&error];
            if (!library) {
                snprintf(message, sizeof message, "order-8 kernels: %s", error.localizedDescription.UTF8String);
                return 1;
            }
            NSMutableArray *all = [NSMutableArray new];
            for (int i = 0; i < KERNELS; ++i) {
                id<MTLComputePipelineState> state =
                    [p->device newComputePipelineStateWithFunction:[library newFunctionWithName:names[i]] error:&error];
                if (!state || (i == fit && state.maxTotalThreadsPerThreadgroup < 2*NV))
                    return fail("the device cannot run the order-8 kernels");
                [all addObject:state];
            }
            compiled[@(p->layer)] = kernels = all;
        }
        for (int i = 0; i < KERNELS; ++i) p->kernel[i] = kernels[i];
    }
    return 0;
}

static id<MTLBuffer> buffer(RRQ8MetalPlan *p, size_t bytes, bool host)
{
    return [p->device newBufferWithLength:bytes ? bytes : 16
                                  options:host ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
}

static int finish(id<MTLCommandBuffer> commands, const char *stage)
{
    if (commands.status < MTLCommandBufferStatusCommitted) [commands commit];
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusCompleted) return 0;
    snprintf(message, sizeof message, "%s: %s", stage,
             commands.error ? commands.error.localizedDescription.UTF8String : "the GPU did not finish");
    return 1;
}

#define BIND(pass, ...)                                                                                     \
    do {                                                                                                    \
        id<MTLBuffer> list_[] = {__VA_ARGS__};                                                              \
        for (int i_ = 0; i_ < (int)(sizeof list_/sizeof *list_); ++i_) [pass setBuffer:list_[i_] offset:0 atIndex:i_]; \
    } while (0)

static void run(id<MTLComputeCommandEncoder> pass, RRQ8MetalPlan *p, int kernel, size_t width, size_t height)
{
    if (!width || !height) return;
    [pass setComputePipelineState:p->kernel[kernel]];
    [pass dispatchThreads:MTLSizeMake(width, height, 1)
        threadsPerThreadgroup:MTLSizeMake(p->kernel[kernel].threadExecutionWidth, 1, 1)];
}

// Each patch's targets by class, and the pairs of each target.
static int list_targets(RRQ8MetalPlan *p, const rrq8_metal_targets *b)
{
    const size_t count = b->targets, blocks = (count + BLOCK - 1)/BLOCK;
    id<MTLBuffer> balls = buffer(p, 16*blocks, true);
    p->first = buffer(p, 32*(size_t)p->patches, true);
    p->pair = buffer(p, 8, true);
    if (!balls || !p->first || !p->pair) return fail("out of memory");
    for (size_t q = 0; q < blocks; ++q) {
        const size_t first = q*BLOCK, last = first + BLOCK < count ? first + BLOCK : count;
        double c[3] = {0}, r2 = 0, size = 0;
        for (size_t j = first; j < last; ++j)
            for (int k = 0; k < 3; ++k) c[k] += b->xyz[3*j + k]/(double)(last - first);
        for (size_t j = first; j < last; ++j) {
            const double d[3] = {b->xyz[3*j] - c[0], b->xyz[3*j + 1] - c[1], b->xyz[3*j + 2] - c[2]};
            r2 = fmax(r2, dot(d, d));
        }
        float *ball = (float *)balls.contents + 4*q;
        for (int k = 0; k < 3; ++k) { ball[k] = (float)c[k]; size += fabs(c[k]); }
        ball[3] = (float)((sqrt(r2) + 1e-6*size)*(1 + 1e-6)); // what the test on the GPU rounds
    }
    struct call call = {.targets = b->targets, .blocks = (int)blocks};
    int *n = p->first.contents;
    for (int pass_ = 0; pass_ < 2; ++pass_) {
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
        BIND(pass, p->patch, p->x, p->x_lo, balls, p->tables);
        [pass setBytes:&call length:sizeof call atIndex:5];
        [pass setBuffer:p->self offset:0 atIndex:6];
        [pass setBuffer:p->first offset:0 atIndex:7];
        [pass setBuffer:p->pair offset:0 atIndex:8];
        run(pass, p, pass_ ? route_fill : route_count, p->patches, 1);
        [pass endEncoding];
        if (finish(commands, "target lists")) return 1;
        if (pass_) break;
        // Counts to starts: the mid pairs by rule, then by patch, and the close ones by patch.
        long long at = 0;
        for (int c = 0; c < RULES; ++c)
            for (int q = 0; q < p->patches; ++q) {
                const int m = n[8*q + c];
                n[8*q + c] = (int)at;
                at += m;
                p->pairs[c] += m;
            }
        p->mid = at;
        for (int q = 0; q < p->patches; ++q)
            for (int c = RULES; c < 8; ++c) {
                const int m = n[8*q + c];
                n[8*q + c] = (int)at;
                at += m;
                p->pairs[c] += m;
            }
        p->close = at - p->mid;
        if (at > INT_MAX/3) return fail("too many pairs for one plan");
        p->pair = buffer(p, 8*(size_t)at, true);
        if (!p->pair) return fail("out of memory");
    }
    const size_t pairs = p->mid + p->close;
    p->start = buffer(p, 4*(count + 2), true);
    p->list = buffer(p, 4*pairs, true);
    if (!p->start || !p->list) return fail("out of memory");
    int *start = p->start.contents, *list = p->list.contents;
    const int (*pair)[2] = p->pair.contents;
    for (size_t i = 0; i < pairs; ++i) ++start[pair[i][1] + 2];
    for (size_t j = 0; j < count; ++j) start[j + 2] += start[j + 1];
    for (size_t i = 0; i < pairs; ++i) list[start[pair[i][1] + 1]++] = (int)i;
    return 0;
}

// The close pairs' rows, a window of patches at a time. For Stokes the inverse
// fits, which stay, and the pairs' edge weights.
static int create_rows(RRQ8MetalPlan *p)
{
    const int layer = p->layer%4, top = layer == RRQ8_SLP ? 8 : 7;
    const int degree = p->layer == RRQ8_DLPN ? 6 : top; // the Helmholtz DLPn has a row of D as well
    const size_t components = (layer == RRQ8_SLPN || layer == RRQ8_DLPN ? 3 : 1) + (p->layer == RRQ8_HELM_DLPN);
    const bool stokes = p->equation == STOKES;
    const size_t window = p->patches < RRQ8_METAL_WINDOW ? p->patches : RRQ8_METAL_WINDOW;
    const size_t values = stokes ? 0 : 2*(top + 1)*(top + 1)*NE, moments = stokes ? 0 : 2*degree*(degree + 1)*NE;
    const size_t coefficients =
        stokes ? 0 : NV*(components*((degree + 1)*(degree + 1) + NE) + (layer == RRQ8_DLPN ? 4*NE : 0));
    p->rows = buffer(p, 4*(stokes ? layer == RRQ8_SLP ? NE + 1 : NE + 10 : NV*components)*p->close, false);
    p->inverse = buffer(p, stokes ? 16*NV*NV*(size_t)p->patches : 0, false);
    id<MTLBuffer> value = buffer(p, 4*values*window, false), moment = buffer(p, 4*moments*window, false),
                  coefficient = buffer(p, 4*coefficients*window, false), failures = buffer(p, 4, true);
    if (!p->rows || !p->inverse || !value || !moment || !coefficient || !failures) return fail("out of memory");
    *(int *)failures.contents = 0;

    NSMutableArray<id<MTLCommandBuffer>> *all = [NSMutableArray arrayWithObject:[p->queue commandBuffer]];
    id<MTLComputeCommandEncoder> pass = [all.lastObject computeCommandEncoder];
    const int (*pair)[2] = p->pair.contents;
    size_t at = p->mid;
    for (int first = 0; first < p->patches; first += (int)window) {
        if (first && first/window % WINDOWS == 0) {
            [pass endEncoding];
            [all.lastObject commit];
            [all addObject:[p->queue commandBuffer]];
            pass = [all.lastObject computeCommandEncoder];
        }
        const int end = first + (int)window < p->patches ? first + (int)window : p->patches;
        size_t next = at;
        for (size_t hi = p->mid + p->close; next < hi;) { // the first pair of patch end
            const size_t half = next + (hi - next)/2;
            if (pair[half][0] < end) next = half + 1;
            else hi = half;
        }
        struct call call = {.first = first};
        BIND(pass, p->patch, value, moment);
        [pass setBytes:&call length:sizeof call atIndex:3];
        if (!stokes) run(pass, p, edge_tables, NE, end - first);

        BIND(pass, p->patch, value, p->tables);
        [pass setBytes:&call length:sizeof call atIndex:3];
        [pass setBuffer:stokes ? p->inverse : coefficient offset:0 atIndex:4];
        [pass setComputePipelineState:p->kernel[fit]];
        [pass setThreadgroupMemoryLength:16*NV*NV atIndex:0];
        [pass setThreadgroupMemoryLength:layer == RRQ8_SLP && !stokes ? 4*NV*NV : 16 atIndex:1];
        [pass setThreadgroupMemoryLength:4*NV atIndex:2];
        [pass dispatchThreadgroups:MTLSizeMake(end - first, 1, 1) threadsPerThreadgroup:MTLSizeMake(2*NV, 1, 1)];

        call = (struct call){.first = (int)at, .base = first, .close = (int)p->mid};
        BIND(pass, p->patch, p->x, p->x_lo, p->pair, p->self, p->tables);
        [pass setBytes:&call length:sizeof call atIndex:6];
        [pass setBuffer:moment offset:0 atIndex:7];
        [pass setBuffer:coefficient offset:0 atIndex:8];
        [pass setBuffer:p->rows offset:0 atIndex:9];
        [pass setBuffer:failures offset:0 atIndex:10];
        run(pass, p, close_rows, next - at, 1);
        at = next;
    }
    [pass endEncoding];
    [all.lastObject commit];
    for (id<MTLCommandBuffer> commands in all)
        if (finish(commands, "close rows")) return 1;
    p->failures = *(int *)failures.contents;
    return 0;
}

int rrq8_metal_create_r32(rrq8_metal_plan **out, const rrq8_metal_sources *a, const rrq8_metal_tables *t,
                          const rrq8_metal_targets *b, int layer)
{
    if (!out) return fail("null plan");
    *out = NULL;
    if (!a || !t || !b || a->patches < 1 || b->targets < 1 || layer < RRQ8_DLP || layer > RRQ8_STO_DLPN || !(a->margin >= 0))
        return fail("invalid geometry or layer");
    if (!a->sx || !a->snx || !a->sw || !a->vertices || !a->sxbd || !a->dsxbd || !b->xyz || !b->self0 != !b->nself ||
        !t->mid_interp || !t->mid_weights || !t->gl || !t->wgl || !t->leg || !t->koorn_v || !t->koorn_u ||
        !t->koorn_du || !t->koorn_dv || !t->edge_interp)
        return fail("missing geometry or table");
    const bool traction = layer == RRQ8_STO_SLPN || layer == RRQ8_STO_DLPN;
    if (traction && !b->normals) return fail("a Stokes traction needs the targets' normals");
    // Without a number: rrq orders the targets by patch.
    if (!all_finite(b->xyz, 3*(size_t)b->targets) || (traction && !all_finite(b->normals, 3*(size_t)b->targets)))
        return fail("a target is not finite");
    if (layer/4 == HELMHOLTZ && (!isfinite(a->zk[0]) || !isfinite(a->zk[1]))) return fail("invalid wavenumber");
    @autoreleasepool {
        RRQ8MetalPlan *p = [RRQ8MetalPlan new];
        p->device = MTLCreateSystemDefaultDevice();
        p->queue = [p->device newCommandQueue];
        if (!p->queue) return fail("no Metal device");
        p->patches = a->patches;
        p->targets = b->targets;
        p->layer = layer;
        p->equation = layer/4;
        p->in = p->equation + 1;
        p->out = (p->equation == STOKES || layer%4 == RRQ8_SLPN || layer%4 == RRQ8_DLPN ? 3 : 1)*
                 (p->equation == HELMHOLTZ ? 2 : 1);
        if (compile(p)) return 1;

        const size_t patches = a->patches, targets = b->targets;
        p->tables = buffer(p, sizeof(struct tables), true);
        p->patch = buffer(p, sizeof(struct patch)*patches, true);
        p->x = buffer(p, 12*targets, true);
        p->x_lo = buffer(p, 12*targets, true);
        p->normal = buffer(p, traction ? 12*targets : 0, true);
        p->self = buffer(p, 8*patches, true);
        p->interp = buffer(p, 4*NV*NMID, true);
        p->weight = buffer(p, 4*NMID, true);
        if (!p->tables || !p->patch || !p->x || !p->x_lo || !p->normal || !p->self || !p->interp || !p->weight)
            return fail("out of memory");
        pack_tables(t, layer, a->margin > 0 ? a->margin : 1, p->tables.contents);
        for (int i = 0; i < NMID; ++i) {
            ((float *)p->weight.contents)[i] = (float)t->mid_weights[i];
            for (int j = 0; j < NV; ++j) ((float *)p->interp.contents)[NV*i + j] = (float)t->mid_interp[i + NMID*j];
        }
        double reach = 0;
        int bent = 0, first_bent = 0;
        char why[160];
        for (size_t q = 0; q < patches; ++q) {
            bool cut;
            struct patch *patch = (struct patch *)p->patch.contents + q;
            if (!pack(a, t, (int)q, patch, &cut)) {
                snprintf(why, sizeof why, "patch %d is degenerate or not finite", (int)q);
                return fail(why);
            }
            if (cut && !bent++) first_bent = (int)q;
            // The ball's radius and more than the patch's size about its center.
            double size = 0;
            for (int j = 0; j < NV; ++j)
                for (int k = 0; k < 3; ++k) size = fmax(size, fabs(a->sx[3*(NV*q + j) + k] - patch->ball[k]));
            reach = fmax(reach, sqrt(patch->ball_r2) + 2*size);
            int *self = (int *)p->self.contents + 2*q;
            self[0] = b->self0 ? b->self0[q] : 0;
            self[1] = b->self0 ? b->nself[q] : 0;
            if (self[0] < 0 || self[1] < 0 || self[0] > b->targets - self[1]) return fail("self targets out of range");
        }
        if (bent) {
            snprintf(why, sizeof why, "%d patches are too bent or stretched for order 8, the first is %d (from 0). "
                     "Refine the mesh there", bent, first_bent);
            return fail(why);
        }
        if (p->equation == HELMHOLTZ) pack_waves(a->zk, reach, p->tables.contents);
        for (size_t i = 0; traction && i < 3*targets; ++i) ((float *)p->normal.contents)[i] = (float)b->normals[i];
        for (size_t i = 0; i < 3*targets; ++i)
            split(b->xyz[i], (float *)p->x.contents + i, (float *)p->x_lo.contents + i);
        if (list_targets(p, b) || create_rows(p)) return 1;

        p->sigma = buffer(p, 4*p->in*NV*patches, true);
        p->values = buffer(p, 4*p->out*(p->mid + p->close), false);
        p->u = buffer(p, 4*p->out*targets, true);
        if (!p->sigma || !p->values || !p->u) return fail("out of memory");
        *out = (rrq8_metal_plan *)CFBridgingRetain(p);
    }
    return 0;
}

static int apply(rrq8_metal_plan *plan, const float *sigma, float *u, bool helmholtz)
{
    if (!plan || !sigma || !u) return fail("null argument");
    @autoreleasepool {
        RRQ8MetalPlan *p = (__bridge RRQ8MetalPlan *)plan;
        if ((p->equation == HELMHOLTZ) != helmholtz)
            return fail("a Helmholtz plan takes complex densities, the others real ones");
        memcpy(p->sigma.contents, sigma, p->sigma.length);
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
        struct call call = {.patches = p->patches, .close = (int)p->mid};
        const bool two = p->layer%4 == RRQ8_DLP || p->layer%4 == RRQ8_DLPN;
        const size_t parts = p->equation == STOKES ? 2 + two : p->equation == HELMHOLTZ || two ? 2 : 1;
        BIND(pass, p->patch, p->x, p->x_lo, p->pair, p->first, p->interp, p->weight, p->sigma, p->values);
        [pass setBuffer:p->normal offset:0 atIndex:10];
        [pass setBuffer:p->tables offset:0 atIndex:11];
        [pass setComputePipelineState:p->kernel[mid_sum]];
        [pass setThreadgroupMemoryLength:16*parts*NV atIndex:0];
        for (int c = 0; c < RULES; ++c) {
            call.rule = c;
            call.nodes = nodes[c];
            call.first += (int)p->pairs[c];
            [pass setBytes:&call length:sizeof call atIndex:9];
            [pass setThreadgroupMemoryLength:16*parts*(size_t)nodes[c] atIndex:1];
            if (p->pairs[c])
                [pass dispatchThreadgroups:MTLSizeMake(p->patches, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(RRQ8_METAL_MID_THREADS, 1, 1)];
            call.node += nodes[c];
        }
        if (p->equation == STOKES) {
            // The group's memory: LINES, ROOM and the most that a step has in it.
            const size_t bytes = 16*(p->layer == RRQ8_STO_SLP ? 3*(81 + NE) + 36*NE : 3*(64 + NE) + 4*NE + 7*(NV + 64));
            const NSUInteger most = p->kernel[close_sum].maxTotalThreadsPerThreadgroup;
            const NSUInteger threads = most < RRQ8_METAL_CLOSE_THREADS ? most : RRQ8_METAL_CLOSE_THREADS;
            call.first = (int)(p->mid + p->close);
            BIND(pass, p->patch, p->x, p->x_lo, p->pair, p->first, p->rows, p->inverse, p->sigma, p->values);
            [pass setBytes:&call length:sizeof call atIndex:9];
            [pass setBuffer:p->normal offset:0 atIndex:10];
            [pass setBuffer:p->tables offset:0 atIndex:11];
            [pass setComputePipelineState:p->kernel[close_sum]];
            [pass setThreadgroupMemoryLength:bytes atIndex:0];
            [pass dispatchThreadgroups:MTLSizeMake(p->patches, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            BIND(pass, p->pair, p->rows, p->sigma, p->values);
            [pass setBytes:&call length:sizeof call atIndex:4];
            if (p->equation == HELMHOLTZ) {
                [pass setBuffer:p->patch offset:0 atIndex:5];
                [pass setBuffer:p->x offset:0 atIndex:6];
                [pass setBuffer:p->x_lo offset:0 atIndex:7];
                [pass setBuffer:p->tables offset:0 atIndex:8];
                [pass setBuffer:p->weight offset:0 atIndex:9];
            }
            run(pass, p, close_sum, p->close, 1);
        }
        BIND(pass, p->start, p->list, p->values, p->u);
        run(pass, p, gather, p->targets, 1);
        [pass endEncoding];
        if (finish(commands, "apply")) return 1;
        memcpy(u, p->u.contents, p->u.length);
    }
    return 0;
}

int rrq8_metal_apply_r32(rrq8_metal_plan *plan, const float *sigma, float *u)
{
    return apply(plan, sigma, u, false);
}
int rrq8_metal_apply_c32(rrq8_metal_plan *plan, const float *sigma, float *u)
{
    return apply(plan, sigma, u, true);
}

void rrq8_metal_pairs(const rrq8_metal_plan *plan, long long pairs[8])
{
    for (int c = 0; c < 8; ++c) pairs[c] = plan ? ((__bridge const RRQ8MetalPlan *)plan)->pairs[c] : 0;
}

int rrq8_metal_root_failures(const rrq8_metal_plan *plan)
{
    return plan ? ((__bridge const RRQ8MetalPlan *)plan)->failures : -1;
}

void rrq8_metal_destroy(rrq8_metal_plan *plan)
{
    if (plan) CFBridgingRelease(plan);
}
