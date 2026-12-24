// The local scalar Laplace DLP, SLP, SLPn or DLPn on an Apple GPU, after
// src/linux_cuda/rrq16_plan.cpp: the six libraries' Metal stages in the CUDA
// plan's order, in float pairs (_r64) or in FP32 (_r32) and for the layer the
// plan was created with. Setup packs each patch in a frame centred on its VR
// nodes, then runs the patch setup, the quaternion factor, the target map,
// the roots, the line and swap weights and the solid angles. A density runs
// the mid evaluation, the fit, the fused translation and edge integrands, the
// sum over each close pair and the gathers onto the targets, in one command
// buffer. The pair sums are those of lp16_lap3ddlp_closepanel_r64,
// lp16_lap3dslp_closepanel_r64, lp16_lap3dslpn_closepanel_r64 and
// lp16_lap3ddlpn_closepanel_r64 (rrq16_close.metal); the FP32 sums are the
// CUDA contraction
// (rrq16_close_r32.metal). The SLP shares the DLP's routing, roots, weights,
// solid angles and gathers, and keeps the VR normals, the frames and the
// harmonics' values for its two fits. SLPn, the SLP's target gradient, has
// three components a target: it keeps the normals and the frames for its one
// fit, the DLP's harmonics, and the roots and the edge geometry for its sum.
// DLPn, the DLP's target gradient, has the DLP's setup and fit, the fifth
// power of the line and swap weights, and SLPn's three components and gathers.
//
// The Stokes plan, after src/linux_cuda/rrq16_stokes.cu, has a mask of fields:
// the single layer's velocity S (1), the double layer's velocity D (2), the
// single layer's traction Sn (4) and, in pairs only, the double layer's
// traction Dn (8), whose edge term takes DLPn's fifth power. Its density is a vector, its result
// three components a target and field, and its close stage Laplace fits and
// projections of the density's components and their combinations, summed by
// the plain contractions of rrq16_stokes.metal in both precisions.
//
// A Helmholtz plan is one of the first four layers with a complex wave number,
// in pairs only. Its close kernel is the Laplace one times a phase of the
// target and the source node, so setup forms each close pair's row of the
// matrix (rrq16_helmholtz.metal) and frees what the rows are made from. A
// density runs the mid evaluation, the rows and the gathers. Its density and
// result are real and imaginary parts.
#import <Metal/Metal.h>
#import "rrq16_metal.h"
#import "../layerpot16/apple_metal/lp16_metal.h"
#import "../../external/LineQuaaadrature/src/linepot16/apple_metal/linepot16_metal.h"
#import "../../external/QuatApproximation/src/quatapprox16/apple_metal/qa16_metal.h"
#import "../../external/LineQuaaadrature/src/rootfinder16/apple_metal/rf16_metal.h"
#import "../../external/LineQuaaadrature/src/solidangle16/apple_metal/sa16_metal.h"
#import "../../external/LineQuaaadrature/src/ssqmoments16/apple_metal/ssq16_metal.h"
#include <complex.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Threads in a threadgroup of the close sum (a multiple of 32), one a pair.
#ifndef RRQ16_METAL_CLOSE
#define RRQ16_METAL_CLOSE 256
#endif
// The same for the FP32 sum, eight a pair.
#ifndef RRQ16_METAL_CLOSE_R32
#define RRQ16_METAL_CLOSE_R32 128
#endif

// The most close pairs whose rows a Helmholtz plan forms at a time, unless one
// patch has more, and the most patches.
#ifndef RRQ16_METAL_WINDOW
#define RRQ16_METAL_WINDOW 16384, 256
#endif

extern const char rrq16_metal_source[], rrq16_metal_source_r32[], rrq16_stokes_source[], rrq16_helmholtz_source[];

// The layer of a plan, after Operator of src/linux_cuda/rrq16_cuda.hpp.
enum { dlp, slp, slpn, dlpn, stokes };

// What a kernel of rrq16_stokes.metal is called with: its struct Call. The
// constants are 2 pi and 1/(4 pi), a pair each or the two floats.
struct call {
    int count, mode, order, flag;
    float constants[4];
};

// What a setup kernel of rrq16_helmholtz.metal is called with: its struct Rows.
struct rows {
    int first, base;
};

// What makes a scalar layer Helmholtz's: the wave number and the Koornwinder
// polynomials' values at the VR nodes with their inverse.
struct helmholtz {
    const double *k, *koorn_v, *koorn_u;
};

static _Thread_local char message[256];

static int fail(const char *why)
{
    snprintf(message, sizeof message, "%s", why);
    return 1;
}

const char *rrq16_metal_last_error(void)
{
    return message;
}

@interface RRQ16MetalPlan : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    int patches, targets, order, fallbacks;
    bool single;       // an FP32 plan
    int layer;         // dlp, slp, slpn or dlpn
    size_t close, mid; // pairs
    id<MTLComputePipelineState> contract, gather, project_swaps;
    // The close sum's constants, as rrq16_close.metal declares them.
    struct {
        float gl[24][2], lambda[24][2], two_pi[2], scale[2], gl_low[24];
    } constants;
    qa16_metal_kernels *qa;
    rf16_metal_kernels *rf;
    linepot16_metal_kernels *line;
    ssq16_metal_kernels *ssq;
    sa16_metal_kernels *sa;
    qa16_metal_fused_plan *fused;
    lp16_metal_mid_plan *mid_plan;
    id<MTLBuffer> sigma;
    // Close: what setup leaves for every density, then one density's work.
    id<MTLBuffer> q, lu, pivots, info, local_tx, local_edge, local_deriv, harmonics, roots, levels, w1, w3, omega;
    id<MTLBuffer> offsets, is_self, frame, root_line, root_sx, root_sx_low, coeff, coeff_low, tx, tx_low, start, pair;
    // SLPn: g1 its fields and gas its linear terms. DLPn: g1 its field, g3
    // its dot and gas its linear terms, with the fifth power's weights.
    id<MTLBuffer> a, g1, g3, gas, f0, values, w5;
    id<MTLBuffer> deriv, deriv_low;           // DLPn in pairs: the tangents in the caller's axes
    id<MTLBuffer> swap_slot, cubic, jacobian; // DLPn: the swap edges' projections, as CUDA's plan names them
    id<MTLBuffer> normal, fm;                 // SLP, and SLPn without fm
    id<MTLBuffer> gl, wgl;                    // SLPn, DLPn and Stokes in FP32
    id<MTLBuffer> mid_sx, mid_snx, mid_sw, mid_p, mid_tx, mid_q, mid_values, mid_axes;
    id<MTLBuffer> result;
    // Stokes, after StokesClose and Stokes of src/linux_cuda/rrq16_stokes.hpp:
    // the fields' bits and their number, the kernels of rrq16_stokes.metal,
    // the vector (SLPn) and scalar (DLP) projection plans beside fused, the
    // SLP's, and the arrays. A fit, a right-hand side and a trace's component
    // have a buffer each where CUDA offsets a pointer.
    int mask, pages;
    struct call call;
    id<MTLComputePipelineState> memcpy2d, component, centered_density, combination, rotate_density,
        traction_coefficients, surface_rhs, insert_component, normalize_trace, contract_scalar, contract_vector,
        contract_joint, finish_close, dlpn_density, finish_dlpn;
    qa16_metal_fused_plan *vector, *scalar;
    id<MTLBuffer> sx, tnx, ids, mid_ids;      // the packed VR nodes, the target normals and each pair's target
    id<MTLBuffer> h;                          // the SLP setup's harmonics cut to the 256 columns of the other two
    id<MTLBuffer> scalar_rhs, vector_rhs[4];  // (136,P), four (3,136,P)
    id<MTLBuffer> slp_fit, fit, fits[3];      // the SLP's two fits, one fit, the three components' fits
    id<MTLBuffer> combined;                   // four fits, one after another
    id<MTLBuffer> coefs, work;                // (4,m) translation coefficients, (3,m) one sum
    id<MTLBuffer> fields, linear;             // the vector projection: (4,rows,m) and (4,m), four sets when joint
    id<MTLBuffer> boundary, boundary_low, tangent; // (3,5n,3,P): each edge's base panel and four level-2 panels
    id<MTLBuffer> df[3], ef[3], dn[3], en[3]; // traces of a density's and of the normal's components
    id<MTLBuffer> g, dg[3], eg[3];            // Dn: its density g(3,136,P) and that density's traces
    // Helmholtz: the wave number, the kernels of rrq16_helmholtz.metal, the
    // VR nodes' weights (its nodes are in sx) and the close pairs' complex
    // rows(136,1 or 3,m).
    bool helmholtz;
    double wave[2];
    const double *koorn_v, *koorn_u; // the caller's, during setup
    id<MTLComputePipelineState> edge_weights, phase_rows;
    id<MTLBuffer> node_sw, rows;
}
@end

@implementation RRQ16MetalPlan
- (void)dealloc
{
    qa16_metal_fused_destroy(fused);
    qa16_metal_fused_destroy(vector);
    qa16_metal_fused_destroy(scalar);
    qa16_metal_destroy(qa);
    rf16_metal_destroy(rf);
    linepot16_metal_destroy(line);
    ssq16_metal_destroy(ssq);
    sa16_metal_destroy(sa);
    lp16_metal_mid_destroy(mid_plan);
}
@end

// Metal refuses empty buffers. An int takes a float's four bytes.
#define FLOATS(count) \
    [device newBufferWithLength:((count) ? (count) : 1) * sizeof(float) options:MTLResourceStorageModeShared]
#define PAIR(array, i) ((double)(array)[2 * (i)] + (array)[2 * (i) + 1])
// A pair plan's array of third floats; an FP32 plan has none.
#define LOW(buffer, at) (p->single ? NULL : (float *)(buffer).contents + (at))

// count doubles, less shift's three components in turn when given, in
// double: as float pairs (width 2), where low takes each value's third
// float, or rounded to float (width 1).
static void pack(const double *v, size_t count, const double *shift, int width, float *out, float *low)
{
    for (size_t i = 0; i < count; ++i) {
        const double x = shift ? v[i] - shift[i % 3] : v[i];
        const float high = (float)x;
        out[width * i] = high;
        if (width == 1) continue;
        const float next = (float)(x - high);
        out[2 * i + 1] = next;
        if (low) low[i] = (float)(x - high - next);
    }
}

// x - a - b t to the last bit: an edge sample less its line is about 50 times
// smaller than either, and the close sum interpolates the difference.
static double less_line(double x, double a, double b, double t)
{
    const double p = b * t, low = fma(b, t, -p);
    const double s = x - a, u = s - x, first = (x - (s - u)) - (a + u);
    const double v = s - p, w = v - s, second = (s - (v - w)) - (p + w);
    return v + (first + second - low);
}

// The mean VR node of a patch, sx(3,136): the origin of its packing frame
// and CUDA's centroid.
static void centroid(const double *sx, double *center)
{
    center[0] = center[1] = center[2] = 0;
    for (size_t i = 0; i < 408; ++i) center[i % 3] += sx[i] / 136;
}

// The close sum and the gather of rrq16_close.metal. A Stokes plan compiles
// rrq16_stokes.metal after it and takes that file's kernels.
static int compile(RRQ16MetalPlan *p)
{
    const int threads = p->single ? RRQ16_METAL_CLOSE_R32 : RRQ16_METAL_CLOSE;
    if (threads < 32 || threads % 32) return fail("invalid RRQ16_METAL_CLOSE");
    MTLCompileOptions *options = [MTLCompileOptions new];
    // The float pairs and the compensated sums need every operation rounded
    // as written.
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    options.preprocessorMacros = p->layer == stokes && !p->single ? @{@"THREADS": @(threads), @"PAIRS": @1}
                                                                   : @{@"THREADS": @(threads)};
    NSError *error = nil;
    NSString *source = @(p->single ? rrq16_metal_source_r32 : rrq16_metal_source);
    if (p->layer == stokes) source = [source stringByAppendingString:@(rrq16_stokes_source)];
    if (p->helmholtz) source = [source stringByAppendingString:@(rrq16_helmholtz_source)];
    id<MTLLibrary> library = [p->device newLibraryWithSource:source options:options error:&error];
    if (!library) {
        snprintf(message, sizeof message, "close kernels: %s", error.localizedDescription.UTF8String);
        return 1;
    }
    if (p->layer == stokes) {
        NSString *names[] = {@"memcpy2d", @"component", @"centered_density", @"combination", @"rotate_density",
                             @"traction_coefficients", @"surface_rhs", @"insert_component", @"normalize_trace",
                             @"contract_scalar", @"contract_vector", @"contract_joint", @"finish_close",
                             @"gather_slpn"};
        id<MTLComputePipelineState> __strong *kernels[] = {&p->memcpy2d, &p->component, &p->centered_density,
                                                           &p->combination, &p->rotate_density,
                                                           &p->traction_coefficients, &p->surface_rhs,
                                                           &p->insert_component, &p->normalize_trace,
                                                           &p->contract_scalar, &p->contract_vector,
                                                           &p->contract_joint, &p->finish_close, &p->gather};
        for (int i = 0; i < 14; ++i) {
            id<MTLFunction> function = [library newFunctionWithName:names[i]];
            *kernels[i] = function ? [p->device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!*kernels[i] || (int)(*kernels[i]).maxTotalThreadsPerThreadgroup < (threads > 256 ? threads : 256))
                return fail("the device cannot run the Stokes kernels");
        }
        if (!(p->mask & 8)) return 0;
        p->dlpn_density = [p->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"dlpn_density"]
                                                                   error:&error];
        NSString *last = [NSString stringWithFormat:@"finish%d_dlpn", p->order];
        p->finish_dlpn = [p->device newComputePipelineStateWithFunction:[library newFunctionWithName:last] error:&error];
        if (!p->dlpn_density || !p->finish_dlpn || (int)p->finish_dlpn.maxTotalThreadsPerThreadgroup < threads)
            return fail("the device cannot run the Stokes kernels");
        return 0;
    }
    const char *suffix[] = {"", "_slp", "_slpn", "_dlpn"};
    if (p->helmholtz) {
        const bool gradient = p->layer == slpn || p->layer == dlpn;
        NSString *names[] = {[NSString stringWithFormat:@"edge_weights%d%s", p->order,
                                                        p->layer == slpn || p->layer == dlp ? "_dlp" : suffix[p->layer]],
                             [NSString stringWithFormat:@"phase_rows%s", p->layer == dlp ? "_dlp" : suffix[p->layer]],
                             gradient ? @"apply_rows_gradient" : @"apply_rows_scalar",
                             gradient ? @"gather_complex_gradient" : @"gather_complex",
                             [NSString stringWithFormat:@"project_swaps%d", p->order]};
        id<MTLComputePipelineState> __strong *kernels[] = {&p->edge_weights, &p->phase_rows, &p->contract,
                                                           &p->gather, &p->project_swaps};
        for (int i = 0; i < (p->layer == dlpn ? 5 : 4); ++i) {
            id<MTLFunction> function = [library newFunctionWithName:names[i]];
            *kernels[i] = function ? [p->device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!*kernels[i] || (int)(*kernels[i]).maxTotalThreadsPerThreadgroup < (threads > 256 ? threads : 256))
                return fail("the device cannot run the Helmholtz kernels");
        }
        return 0;
    }
    NSString *name = [NSString stringWithFormat:@"contract%d%s", p->order, suffix[p->layer]];
    p->contract = [p->device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
    name = p->layer == slpn || p->layer == dlpn ? @"gather_slpn" : @"gather";
    p->gather = [p->device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
    if (!p->contract || !p->gather || (int)p->contract.maxTotalThreadsPerThreadgroup < threads)
        return fail("the device cannot run the close kernels");
    if (p->layer != dlpn) return 0;
    name = [NSString stringWithFormat:@"project_swaps%d", p->order];
    p->project_swaps = [p->device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
    if (!p->project_swaps || (int)p->project_swaps.maxTotalThreadsPerThreadgroup < threads)
        return fail("the device cannot run the close kernels");
    return 0;
}

static int finish(id<MTLCommandBuffer> commands, const char *stage)
{
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status == MTLCommandBufferStatusCompleted) return 0;
    snprintf(message, sizeof message, "%s: %s", stage,
             commands.error ? commands.error.localizedDescription.UTF8String : "the GPU did not finish");
    return 1;
}

// One pass of a kernel of rrq16_stokes.metal: its buffers from index 0, then
// with run its call and its threads. A buffer the mask does not have is nil:
// the first one stands in, so that every index is bound, and is not read.
static id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> commands, id<MTLComputePipelineState> kernel)
{
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:kernel];
    return pass;
}

#define BIND(pass, ...)                                                           \
    do {                                                                          \
        id<MTLBuffer> list_[] = {__VA_ARGS__};                                    \
        for (int i_ = 0; i_ < (int)(sizeof list_ / sizeof *list_); ++i_)          \
            [pass setBuffer:list_[i_] ? list_[i_] : list_[0] offset:0 atIndex:i_]; \
    } while (0)

// count threads, 256 a threadgroup; or with patches one threadgroup a patch.
static void run(id<MTLComputeCommandEncoder> pass, const RRQ16MetalPlan *p, size_t count, int mode, int flag,
                int index, bool patches)
{
    struct call call = p->call;
    call.count = (int)count;
    call.mode = mode;
    call.flag = flag;
    [pass setBytes:&call length:sizeof call atIndex:index];
    if (patches)
        [pass dispatchThreadgroups:MTLSizeMake(p->patches, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(p->single ? RRQ16_METAL_CLOSE_R32 : RRQ16_METAL_CLOSE, 1, 1)];
    else
        [pass dispatchThreadgroups:MTLSizeMake((count + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [pass endEncoding];
}

// cudaMemcpy2D on the device: rows of width floats, row i from
// src[first + i pitch] to dst[first + i pitch].
static void memcpy2d(const RRQ16MetalPlan *p, id<MTLCommandBuffer> commands, id<MTLBuffer> dst, size_t dst_first,
                     size_t dst_pitch, id<MTLBuffer> src, size_t src_first, size_t src_pitch, size_t width,
                     size_t rows)
{
    const unsigned copy[] = {(unsigned)(width * rows), (unsigned)width,     (unsigned)src_first,
                             (unsigned)src_pitch,      (unsigned)dst_first, (unsigned)dst_pitch};
    id<MTLComputeCommandEncoder> pass = begin(commands, p->memcpy2d);
    BIND(pass, src, dst);
    [pass setBytes:copy length:sizeof copy atIndex:2];
    [pass dispatchThreadgroups:MTLSizeMake((width * rows + 255) / 256, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [pass endEncoding];
}

// trace_components of rrq16_stokes.cu: each fit's surface gradient at the VR
// nodes, grads[c](3,136,P), and values on the edges' five panels,
// edges[c](5n,3,P).
static int trace_components(RRQ16MetalPlan *p, id<MTLBuffer> __strong *a, id<MTLBuffer> __strong *grads,
                            id<MTLBuffer> __strong *edges, id<MTLCommandBuffer> commands)
{
    for (int c = 0; c < 3; ++c)
        if ((p->single ? qa16_metal_fit_trace_r32 : qa16_metal_fit_trace_r64)(
                p->qa, p->patches, p->order, p->frame, p->sx, p->normal, p->boundary, a[c], grads[c], edges[c],
                commands))
            return fail("a surface trace refused its arguments");
    return 0;
}

// traction_traces of rrq16_stokes.cu, for a vector sigma(3,136,P): its vector
// fit, the coefficients of that fit's three scalar traces, and their traces.
static int traction_traces(RRQ16MetalPlan *p, id<MTLBuffer> sigma, id<MTLBuffer> __strong *grads,
                           id<MTLBuffer> __strong *edges, id<MTLCommandBuffer> commands)
{
    const size_t nodes = 136 * (size_t)p->patches;
    id<MTLComputeCommandEncoder> pass = begin(commands, p->rotate_density);
    BIND(pass, p->frame, sigma, p->vector_rhs[0]);
    run(pass, p, nodes, 0, 0, 3, false);
    if ((p->single ? qa16_metal_vector_fit_r32 : qa16_metal_vector_fit_r64)(
            p->qa, p->patches, p->q, p->vector_rhs[0], p->lu, p->pivots, p->info, p->fit, commands))
        return fail("the traction vector fit refused its arguments");
    pass = begin(commands, p->traction_coefficients);
    BIND(pass, p->frame, p->fit, p->fits[0], p->fits[1], p->fits[2]);
    run(pass, p, nodes, 0, 0, 5, false);
    return trace_components(p, p->fits, grads, edges, commands);
}

// The rest of a Stokes plan's close setup, after Stokes<T>::setup of
// rrq16_stokes.cu: each pair's target, the density's scratch, for S the 256
// columns the vector and DLP projections read, for D, Sn and Dn each edge's
// base panel and four level-2 panels, and for Sn and Dn the traces of the
// normal.
static int create_stokes(RRQ16MetalPlan *p, const rrq16_geometry *g)
{
    const size_t P = (size_t)g->patches, n = (size_t)g->order, q = 29 * n, rows = 3 * n, m = p->close,
                 nodes = 136 * P;
    const int w = p->single ? 1 : 2, mask = p->mask;
    // The three traction fits and the centred fit of S share one projection.
    const size_t sets = (mask & 5) == 5 ? 4 : 1;
    id<MTLDevice> device = p->device;
    p->ids = FLOATS(m);
    p->scalar_rhs = FLOATS(w * nodes);
    p->fit = FLOATS(4 * w * nodes);
    p->combined = FLOATS(16 * w * nodes);
    p->coefs = FLOATS(4 * w * m);
    p->work = FLOATS(3 * w * m);
    p->fields = FLOATS(4 * w * rows * m * sets);
    p->linear = FLOATS(4 * w * m * sets);
    if (!p->ids || !p->scalar_rhs || !p->fit || !p->combined || !p->coefs || !p->work || !p->fields || !p->linear)
        return fail("the device cannot hold the Stokes arrays");
    memcpy(p->ids.contents, g->close_ids, m * sizeof(int));
    if (mask & 1) {
        // S keeps degree 16. The other two projections read 256 columns: the
        // first 255 of the SLP setup's and a column of zeros.
        p->slp_fit = FLOATS(8 * w * nodes);
        p->h = FLOATS(w * rows * 256 * P);
        if (!p->slp_fit || !p->h) return fail("the device cannot hold the Stokes arrays");
        const size_t column = w * rows * sizeof(float);
        for (size_t b = 0; b < P; ++b) {
            char *to = (char *)p->h.contents + 256 * column * b;
            memcpy(to, (const char *)p->harmonics.contents + 288 * column * b, 255 * column);
            memset(to + 255 * column, 0, column);
        }
    }
    if (!(mask & 14)) return 0;
    p->boundary = FLOATS(w * 45 * n * P);
    p->boundary_low = FLOATS(p->single ? 0 : 45 * n * P);
    p->tangent = FLOATS(w * 45 * n * P);
    if (!p->boundary || !p->boundary_low || !p->tangent) return fail("the device cannot hold the Stokes arrays");
    for (size_t c = 0; c < 4; ++c) {
        p->vector_rhs[c] = FLOATS(3 * w * nodes);
        if (!p->vector_rhs[c]) return fail("the device cannot hold the Stokes arrays");
    }
    for (size_t c = 0; c < 3; ++c) {
        p->fits[c] = FLOATS(4 * w * nodes);
        p->df[c] = FLOATS(3 * w * nodes);
        p->ef[c] = FLOATS(w * 15 * n * P);
        p->dn[c] = mask & 12 ? FLOATS(3 * w * nodes) : nil;
        p->en[c] = mask & 12 ? FLOATS(w * 15 * n * P) : nil;
        if (!p->fits[c] || !p->df[c] || !p->ef[c] || ((mask & 12) && (!p->dn[c] || !p->en[c])))
            return fail("the device cannot hold the Stokes arrays");
        if (!(mask & 8)) continue;
        p->dg[c] = FLOATS(3 * w * nodes);
        p->eg[c] = FLOATS(w * 15 * n * P);
        if (!p->dg[c] || !p->eg[c]) return fail("the device cannot hold the Stokes arrays");
    }
    p->g = mask & 8 ? FLOATS(3 * w * nodes) : nil;
    for (size_t b = 0; b < P; ++b) {
        double origin[3];
        centroid(g->sx + 408 * b, origin);
        for (size_t r = 3 * b; r < 3 * b + 3; ++r) {
            pack(g->sxbd + 3 * q * r, 15 * n, origin, w, (float *)p->boundary.contents + w * 15 * n * r,
                 LOW(p->boundary_low, 15 * n * r));
            pack(g->dsxbd + 3 * q * r, 15 * n, NULL, w, (float *)p->tangent.contents + w * 15 * n * r, NULL);
        }
    }
    if (!(mask & 12)) return 0;
    id<MTLCommandBuffer> commands = [p->queue commandBuffer];
    if (traction_traces(p, p->normal, p->dn, p->en, commands)) return 1;
    id<MTLComputeCommandEncoder> pass = begin(commands, p->normalize_trace);
    BIND(pass, p->en[0], p->en[1], p->en[2]);
    run(pass, p, 15 * n * P, 0, 0, 3, false);
    return finish(commands, "the normal's traces");
}

// DLPn's swap edges, after prepare_swaps of src/linux_cuda/rrq16_close.cu:
// a slot for each level-4 edge with a nonreal root, its coefficients for the
// close sum, and its node vectors, bound to the fused translation.
static int prepare_swaps(RRQ16MetalPlan *p)
{
    const size_t m = p->close, n = (size_t)p->order, w = p->single ? 1 : 2;
    id<MTLDevice> device = p->device;
    p->swap_slot = FLOATS(3 * m);
    if (!p->swap_slot) return fail("the device cannot hold the close arrays");
    const int *levels = p->levels.contents;
    const float *roots = p->roots.contents;
    int *slot = p->swap_slot.contents, count = 0;
    // roots holds a pair plan's Re and Im z in two floats each.
    for (size_t i = 0; i < 3 * m; ++i) slot[i] = levels[i] == 4 && roots[2 * w * i + w] != 0 ? count++ : -1;
    p->cubic = FLOATS(w * 3 * n * (size_t)count);
    p->jacobian = FLOATS(w * (9 * n + 12) * (size_t)count);
    if (!p->cubic || !p->jacobian) return fail("the device cannot hold the close arrays");
    if (count) {
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
        [pass setComputePipelineState:p->project_swaps];
        id<MTLBuffer> pairs[] = {p->offsets,   p->swap_slot, p->roots,     p->w1,      p->w3,
                                 p->w5,        p->local_deriv, p->deriv,   p->deriv_low, p->frame,
                                 p->root_line, p->root_sx,   p->root_sx_low, p->coeff, p->coeff_low,
                                 p->tx,        p->tx_low,    p->cubic,     p->jacobian},
                      floats[] = {p->offsets, p->swap_slot, p->roots, p->w1, p->w3, p->w5, p->local_deriv,
                                  p->local_edge, p->local_tx, p->gl, p->wgl, nil, nil, nil, nil, nil, nil,
                                  p->cubic, p->jacobian};
        for (int i = 0; i < 19; ++i) {
            id<MTLBuffer> buffer = p->single ? floats[i] : pairs[i];
            if (buffer) [pass setBuffer:buffer offset:0 atIndex:i];
        }
        if (!p->single) [pass setBytes:&p->constants length:sizeof p->constants atIndex:19];
        [pass dispatchThreadgroups:MTLSizeMake(p->patches, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(p->single ? RRQ16_METAL_CLOSE_R32 : RRQ16_METAL_CLOSE, 1, 1)];
        [pass endEncoding];
        if (finish(commands, "swap edges")) return 1;
    }
    // A Helmholtz plan has no fused plan: its rows take the projections.
    if (p->helmholtz) return 0;
    return qa16_metal_fused_bind_cubic(p->fused, p->swap_slot, p->cubic) ? fail("fused plan") : 0;
}

// The phase's constants, as rrq16_helmholtz.metal declares them: with u = k/|k|
// the coefficients of x^q, x = |k|^2 r^2, in cos z, cos z + z sin z,
// k sin z/z, g/r^3 with g = sin z - z cos z, and (k^2 sin z/r - 3 g/r^3)/r^2.
struct wave {
    float k[2][2], square[2][2], size[2], quarter[2], series[5][14][2][2];
};

static void fill_wave(struct wave *out, const double k[2])
{
    const double _Complex z = CMPLX(k[0], k[1]), square = z * z;
    const double length = cabs(z), size = k[0] * k[0] + k[1] * k[1], quarter = 1 / (4 * M_PI);
    const double _Complex u = length > 0 ? z / length : 1;
    pack((const double *)&z, 2, NULL, 2, out->k[0], NULL);
    pack((const double *)&square, 2, NULL, 2, out->square[0], NULL);
    pack(&size, 1, NULL, 2, out->size, NULL);
    pack(&quarter, 1, NULL, 2, out->quarter, NULL);
    double _Complex power = 1;  // u^(2q)
    double even = 1;            // (-1)^q/(2q)!
    for (int q = 0; q < 14; ++q, power *= u * u, even /= -(2.0 * q) * (2 * q - 1)) {
        const double odd = even / (2 * q + 1), a = (2 * q + 2) * (2 * q + 3), b = (2 * q + 4) * (2 * q + 5);
        const double _Complex value[] = {
            even * power,
            even * (1 - 2 * q) * power,
            odd * length * power * u,
            odd * (2 * q + 2) / a * length * length * length * power * u * u * u,
            -odd * (2 * q + 2) * (2 * q + 4) / (a * b) * pow(length, 5) * power * u * u * u * u * u};
        for (int f = 0; f < 5; ++f) pack((const double *)(value + f), 2, NULL, 2, out->series[f][q][0], NULL);
    }
}

// The complex rows of a Helmholtz plan's close pairs, a window of patches at a
// time: the weights at the edge nodes, their projection onto the density and
// the phase.
static int create_rows(RRQ16MetalPlan *p)
{
    static const int window[] = {RRQ16_METAL_WINDOW};
    const size_t P = (size_t)p->patches, m = p->close, rows = 3 * (size_t)p->order,
                 sets = p->layer == dlpn ? 4 : p->layer == slp ? 2 : 1, components = p->layer == slpn || p->layer == dlpn ? 3 : 1,
                 out = p->layer == dlpn ? 4 : components;
    id<MTLDevice> device = p->device;
    const int *offsets = p->offsets.contents;
    int chunk = 0, most = 0;
    for (int first = 0, last; first < p->patches; first = last) {
        for (last = first + 1; last < p->patches && last - first < window[1] &&
                               offsets[last + 1] - offsets[first] <= window[0]; ++last) {}
        if (last - first > chunk) chunk = last - first;
        if (offsets[last] - offsets[first] > most) most = offsets[last] - offsets[first];
    }
    const size_t held = (size_t)most, pair = 2 * sizeof(float);
    const MTLResourceOptions private = MTLResourceStorageModePrivate;
    id<MTLBuffer> weights = [device newBufferWithLength:3 * rows * sets * held * pair options:private],
                  linear = [device newBufferWithLength:4 * sets * held * pair options:private],
                  laplace = [device newBufferWithLength:136 * out * held * pair options:private];
    p->rows = [device newBufferWithLength:2 * 136 * components * m * pair options:private];
    if (!weights || !linear || !laplace || !p->rows)
        return fail("the device cannot hold the Helmholtz rows");

    int *counts = malloc(P * sizeof(int));
    if (!counts) return fail("host allocation");
    for (size_t b = 0; b < P; ++b) counts[b] = offsets[b + 1] - offsets[b];
    qa16_metal_backward_plan *backward = NULL;
    const int refused = qa16_metal_backward_create(p->qa, &backward, p->layer, p->patches, p->order, counts, chunk,
                                                   most, p->koorn_v, p->koorn_u);
    free(counts);
    if (refused) return fail("backward plan");
    struct wave wave;
    fill_wave(&wave, p->wave);
    int status = 0;
    for (int first = 0, last; first < p->patches && !status; first = last) {
        for (last = first + 1; last < p->patches && last - first < window[1] &&
                               offsets[last + 1] - offsets[first] <= window[0]; ++last) {}
        if (offsets[last] == offsets[first]) continue;
        const struct rows call = {first, offsets[first]};
        const MTLSize patches = MTLSizeMake(last - first, 1, 1), threads = MTLSizeMake(RRQ16_METAL_CLOSE, 1, 1);
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        id<MTLComputeCommandEncoder> pass = begin(commands, p->edge_weights);
        BIND(pass, p->offsets, p->is_self, p->w1, p->w3, p->w5, p->omega, p->roots, p->levels, p->local_deriv, p->frame,
             p->root_line, p->root_sx, p->root_sx_low, p->coeff, p->coeff_low, p->tx, p->tx_low, p->deriv, p->deriv_low,
             p->swap_slot, p->cubic, p->jacobian, weights, linear);
        [pass setBytes:&p->constants length:sizeof p->constants atIndex:24];
        [pass setBytes:&call length:sizeof call atIndex:25];
        [pass dispatchThreadgroups:patches threadsPerThreadgroup:threads];
        [pass endEncoding];
        status = qa16_metal_backward_rows_r64(backward, first, last - first, p->local_tx, p->harmonics,
                                              weights, linear, p->lu, p->pivots, p->normal, p->frame, p->fm, laplace,
                                              commands);
        if (status) {
            fail("the backward projection refused its arguments");
            break;
        }
        pass = begin(commands, p->phase_rows);
        BIND(pass, p->offsets, laplace, p->frame, p->tx, p->sx, p->normal, p->node_sw, p->rows);
        [pass setBytes:&wave length:sizeof wave atIndex:8];
        [pass setBytes:&call length:sizeof call atIndex:9];
        [pass dispatchThreadgroups:patches threadsPerThreadgroup:threads];
        [pass endEncoding];
        status = finish(commands, "Helmholtz rows");
    }
    qa16_metal_backward_destroy(backward);
    p->koorn_v = p->koorn_u = NULL;
    if (status) return 1;
    // The rows are all a density needs, with offsets and the gather's lists.
    p->q = p->lu = p->pivots = p->info = p->local_tx = p->local_edge = p->local_deriv = p->harmonics = p->roots = nil;
    p->levels = p->w1 = p->w3 = p->w5 = p->omega = p->is_self = p->frame = p->root_line = p->root_sx = nil;
    p->root_sx_low = p->coeff = p->coeff_low = p->tx = p->tx_low = p->a = p->deriv = p->deriv_low = nil;
    p->swap_slot = p->cubic = p->jacobian = p->normal = p->fm = p->sx = p->node_sw = nil;
    qa16_metal_destroy(p->qa);
    p->qa = NULL;
    return 0;
}

static int create_close(RRQ16MetalPlan *p, const rrq16_geometry *g)
{
    const size_t P = (size_t)g->patches, n = (size_t)g->order, q = 29 * n, rows = 3 * n;
    // Floats a value: a pair, or one in an FP32 plan.
    const int w = p->single ? 1 : 2;
    if (!g->offsets || g->offsets[0] != 0) return fail("invalid offsets");
    for (size_t b = 0; b < P; ++b)
        if (g->offsets[b] > g->offsets[b + 1]) return fail("decreasing offsets");
    const size_t m = (size_t)g->offsets[P];
    p->close = m;
    if (!m) return 0;
    if (m > INT_MAX / 3) return fail("too many close edges");
    if (!g->close_ids || !g->self || !g->targets_xyz) return fail("missing close_ids, self or targets_xyz");
    for (size_t j = 0; j < m; ++j) {
        if (g->close_ids[j] < 0 || g->close_ids[j] >= g->targets) return fail("invalid close_ids");
        if (g->self[j] != 0 && g->self[j] != 1) return fail("invalid self flag");
    }
    if (!g->sx || !g->snx || !g->sw || !g->vertices || !g->sxbd || !g->dsxbd || !g->wparam || !g->interp || !g->gl ||
        !g->wgl || !g->leg)
        return fail("missing close geometry");
    // Given n samples an edge, make the 4n, 8n and 16n as rrq16_apply_r64
    // does: keep the n, and interpolate positions less the first VR node.
    rrq16_geometry refined = *g;
    if (g->edge_nodes == g->order) {
        NSMutableData *all = [NSMutableData dataWithLength:18 * q * P * sizeof(double)];
        if (!all) return fail("the host cannot hold the edge samples");
        double *x = all.mutableBytes, *dx = x + 9 * q * P;
        for (size_t r = 0; r < 3 * P; ++r, x += 3 * q, dx += 3 * q) {
            const double *x0 = g->sx + 408 * (r / 3), *s = g->sxbd + 3 * n * r, *ds = g->dsxbd + 3 * n * r;
            for (size_t i = 0; i < n; ++i)
                for (size_t j = n; j < q; ++j)
                    for (size_t c = 0; c < 3; ++c) {
                        x[3 * j + c] += g->interp[q * i + j] * (s[3 * i + c] - x0[c]);
                        dx[3 * j + c] += g->interp[q * i + j] * ds[3 * i + c];
                    }
            for (size_t j = 3 * n; j < 3 * q; ++j) x[j] += x0[j % 3];
            memcpy(x, s, 3 * n * sizeof(double));
            memcpy(dx, ds, 3 * n * sizeof(double));
        }
        refined.sxbd = all.mutableBytes;
        refined.dsxbd = refined.sxbd + 9 * q * P;
        g = &refined;
    }
    // The pair close sum's nodes, with their barycentric weights up to a common factor.
    for (size_t k = 0; k < n; ++k) {
        const double lambda = sqrt((1 - g->gl[k] * g->gl[k]) * g->wgl[k]) * (k % 2 ? 1 : -1);
        pack(g->gl + k, 1, NULL, 2, p->constants.gl[k], p->constants.gl_low + k);
        pack(&lambda, 1, NULL, 2, p->constants.lambda[k], NULL);
    }
    const double two_pi = 2 * M_PI, scale = -1 / (4 * M_PI);
    pack(&two_pi, 1, NULL, 2, p->constants.two_pi, NULL);
    pack(&scale, 1, NULL, 2, p->constants.scale, NULL);

    id<MTLDevice> device = p->device;
    if (qa16_metal_create(&p->qa, device) || rf16_metal_create(&p->rf, device) ||
        linepot16_metal_create(&p->line, device) || ssq16_metal_create(&p->ssq, device) ||
        sa16_metal_create(&p->sa, device))
        return fail("the device cannot compile the close kernels");

    // Setup inputs, in each stage's layout. The pair close sum reads the
    // targets, the base rule's samples and their line again for every density.
    id<MTLBuffer> sx = FLOATS(w * 408 * P), sw = FLOATS(w * 136 * P), vertices = FLOATS(w * 9 * P),
                  edge = FLOATS(w * 3 * rows * P), deriv = FLOATS(w * 3 * rows * P), sxbd = FLOATS(w * 9 * q * P),
                  dsxbd = FLOATS(w * 9 * q * P), wparam = FLOATS(w * q), interp = FLOATS(w * q * n),
                  ends = FLOATS(w * 18 * P), gauge = FLOATS(w * 3 * P);
    id<MTLBuffer> offsets = p->offsets = FLOATS(P + 1), tx = p->tx = FLOATS(w * 3 * m),
                  root_sx = p->root_sx = FLOATS(w * 9 * n * P), coeff = p->coeff = FLOATS(w * 144 * P),
                  frame = p->frame = FLOATS(w * 13 * P);
    // A pair plan: the positions' third floats, the samples less their line
    // and the fields of the swap remainder.
    id<MTLBuffer> sxbd_low = FLOATS(p->single ? 0 : 9 * q * P), ends_low = FLOATS(p->single ? 0 : 18 * P),
                  tx_low = p->tx_low = FLOATS(p->single ? 0 : 3 * m),
                  root_sx_low = p->root_sx_low = FLOATS(p->single ? 0 : 9 * n * P),
                  coeff_low = p->coeff_low = FLOATS(p->single ? 0 : 18 * P);
    // A Stokes plan with S takes the SLP's patch setup, its 288 harmonics and fm.
    const bool vector = p->layer == stokes, single_layer = p->layer == slp || (vector && (p->mask & 1));
    // Every sum takes the swap remainder, the DLP's, the SLP's and the Stokes
    // scalar ones from their three fields. SLPn and DLPn have three components
    // and Stokes three a field.
    const bool fifth = p->layer == dlpn, gradient = p->layer == slpn || fifth, forward = !p->helmholtz,
               field = vector ? p->mask & 3 : forward && !gradient, power5 = fifth || (vector && (p->mask & 8));
    p->root_line = FLOATS(p->single ? 0 : 18 * n * P);
    // DLPn's pair sum and the Helmholtz rows turn the tangents into the frame
    // themselves, in three floats, and Dn's edge term takes them as they are.
    if (!p->single && (power5 || p->helmholtz)) {
        p->deriv = deriv;
        p->deriv_low = FLOATS(3 * rows * P);
    }
    p->f0 = field ? FLOATS(3 * w * rows * m) : nil;
    // An FP32 plan: the base rule on the device, which its sums read too.
    id<MTLBuffer> gl = FLOATS(p->single ? n : 0), wgl = FLOATS(p->single ? n : 0), leg = FLOATS(p->single ? n * n : 0);
    if (p->single) {
        p->gl = gl;
        p->wgl = wgl;
    }
    // Setup outputs that no density needs.
    id<MTLBuffer> setup_info = FLOATS(P), steps = FLOATS(3 * m), ssq_info = FLOATS(3 * m), angle_info = FLOATS(m);
    p->is_self = FLOATS(m);
    p->start = FLOATS((size_t)g->targets + 1);
    p->pair = FLOATS(m);
    p->values = FLOATS(w * (vector ? 3 * (size_t)p->pages : (gradient ? 3 : 1) * (p->helmholtz ? 2 : 1)) * m);
    p->q = FLOATS(w * 4 * 136 * 136 * P);
    p->lu = FLOATS(w * 4 * 136 * 136 * P);
    p->pivots = FLOATS(136 * P);
    p->info = FLOATS(P);
    p->local_tx = FLOATS(w * 3 * m);
    p->local_edge = FLOATS(w * 3 * rows * P);
    p->local_deriv = FLOATS(w * 3 * rows * P);
    p->harmonics = FLOATS(w * rows * (single_layer ? 288 : 256) * P);
    p->roots = FLOATS(w * 6 * m);
    p->levels = FLOATS(3 * m);
    p->w1 = FLOATS(w * 3 * n * m);
    p->w3 = FLOATS(w * 3 * n * m);
    p->w5 = power5 ? FLOATS(w * 3 * n * m) : nil;
    p->omega = FLOATS(w * m);
    // A Stokes plan has its own fits.
    p->a = vector || p->helmholtz ? nil : FLOATS(w * (p->layer == slp ? 8 : 4) * 136 * P);
    if (p->layer == slp || p->layer == slpn || vector || p->helmholtz) {
        p->normal = FLOATS(w * 408 * P);
        p->fm = single_layer ? FLOATS(w * 136 * 136 * P) : nil;
        if (!p->normal || (single_layer && !p->fm)) return fail("the device cannot hold the close arrays");
        pack(g->snx, 408 * P, NULL, w, p->normal.contents, NULL);
    }
    // SLPn: four fields an edge node and four linear terms a pair. DLPn: the
    // field's and the dot's three components an edge node and the linear terms
    // of four coefficient sets a pair. Stokes: the scalar projections of S
    // and D here, and the vector one in fields and linear. Helmholtz: none.
    const bool third = forward && p->layer != slpn;
    const size_t scalar = vector && !(p->mask & 3) ? 0 : 1;
    p->g1 = forward ? FLOATS(w * (fifth ? 3 : gradient ? 4 : scalar) * rows * m) : nil;
    p->g3 = third ? FLOATS(w * (fifth ? 3 : scalar) * rows * m) : nil;
    p->gas = forward ? FLOATS(w * (fifth ? 16 : gradient ? 4 : scalar) * m) : nil;
    if (!sxbd || !dsxbd || !tx || !steps || !ssq_info || !p->q || !p->lu || !p->harmonics || !p->roots ||
        !p->levels || !p->w1 || !p->w3 || (power5 && !p->w5) || (forward && !p->g1) || (third && !p->g3) ||
        (field && !p->f0) || !p->root_line || !p->start || !p->pair || !p->values)
        return fail("the device cannot hold the close arrays");

    memcpy(offsets.contents, g->offsets, (P + 1) * sizeof(int));
    memcpy(p->is_self.contents, g->self, m * sizeof(int));
    // Each target's close pairs, in pair order, for the gather.
    int *start = p->start.contents, *pair = p->pair.contents;
    memset(start, 0, ((size_t)g->targets + 1) * sizeof(int));
    for (size_t j = 0; j < m; ++j) ++start[g->close_ids[j] + 1];
    for (int t = 0; t < g->targets; ++t) start[t + 1] += start[t];
    for (size_t j = 0; j < m; ++j) pair[start[g->close_ids[j]]++] = (int)j;
    for (int t = g->targets; t > 0; --t) start[t] = start[t - 1];
    start[0] = 0;
    pack(g->sw, 136 * P, NULL, w, sw.contents, NULL);
    pack(g->dsxbd, 9 * q * P, NULL, w, dsxbd.contents, NULL);
    pack(g->wparam, q, NULL, w, wparam.contents, NULL);
    if (p->single) {
        // The FP32 line weights take the interpolation matrix by row.
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < q; ++j) ((float *)interp.contents)[j * n + i] = (float)g->interp[i * q + j];
        pack(g->gl, n, NULL, 1, gl.contents, NULL);
        pack(g->wgl, n, NULL, 1, wgl.contents, NULL);
        pack(g->leg, n * n, NULL, 1, leg.contents, NULL);
    } else {
        pack(g->interp, q * n, NULL, 2, interp.contents, NULL);
    }
    for (size_t b = 0; b < P; ++b) {
        // The origin is the mean VR node and the gauge the mean normal.
        double origin[3], normal[3] = {0, 0, 0};
        centroid(g->sx + 408 * b, origin);
        for (size_t i = 0; i < 408; ++i) normal[i % 3] += g->snx[408 * b + i];
        const double norm = sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
        if (!(norm > 0) || !isfinite(norm)) return fail("invalid normal sum");
        for (int c = 0; c < 3; ++c) normal[c] /= norm;
        pack(normal, 3, NULL, w, (float *)gauge.contents + w * 3 * b, NULL);
        pack(g->sx + 408 * b, 408, origin, w, (float *)sx.contents + w * 408 * b, NULL);
        pack(g->vertices + 9 * b, 9, origin, w, (float *)vertices.contents + w * 9 * b, NULL);
        pack(g->sxbd + 9 * q * b, 9 * q, origin, w, (float *)sxbd.contents + w * 9 * q * b, LOW(sxbd_low, 9 * q * b));
        for (size_t j = (size_t)g->offsets[b]; j < (size_t)g->offsets[b + 1]; ++j)
            pack(g->targets_xyz + 3 * (size_t)g->close_ids[j], 3, origin, w, (float *)tx.contents + w * 3 * j,
                 LOW(tx_low, 3 * j));
        for (size_t e = 0; e < 3; ++e) {
            const size_t r = 3 * b + e;
            // An edge runs from the vertex before its own to its own.
            pack(g->vertices + 9 * b + 3 * ((e + 2) % 3), 3, origin, w, (float *)ends.contents + w * 6 * r,
                 LOW(ends_low, 6 * r));
            pack(g->vertices + 9 * b + 3 * e, 3, origin, w, (float *)ends.contents + w * (6 * r + 3),
                 LOW(ends_low, 6 * r + 3));
            // The base rule: its nodes and tangents, then per component its
            // samples and their first 16 Legendre coefficients. A pair plan
            // adds the samples less the line of the first two and the third
            // floats the level-4 polish and the close sum read.
            pack(g->sxbd + 3 * q * r, 3 * n, origin, w, (float *)edge.contents + w * 3 * n * r, NULL);
            pack(g->dsxbd + 3 * q * r, 3 * n, NULL, w, (float *)deriv.contents + w * 3 * n * r,
                 p->deriv_low ? (float *)p->deriv_low.contents + 3 * n * r : NULL);
            for (size_t c = 0; c < 3; ++c) {
                double x[24], k16[16] = {0}, line[24];
                float low[16];
                for (size_t j = 0; j < n; ++j) {
                    x[j] = g->sxbd[3 * (q * r + j) + c] - origin[c];
                    for (size_t k = 0; k < 16; ++k) k16[k] += g->leg[n * j + k] * x[j];
                }
                pack(x, n, NULL, w, (float *)root_sx.contents + w * n * (3 * r + c), LOW(root_sx_low, n * (3 * r + c)));
                pack(k16, 16, NULL, w, (float *)coeff.contents + w * 16 * (3 * r + c), low);
                if (p->single) continue;
                memcpy((float *)coeff_low.contents + 2 * (3 * r + c), low, 2 * sizeof(float));
                for (size_t j = 0; j < n; ++j) line[j] = less_line(x[j], k16[0], k16[1], g->gl[j]);
                pack(line, n, NULL, 2, (float *)p->root_line.contents + 2 * n * (3 * r + c), NULL);
            }
        }
    }

    const int count = (int)P, order = (int)n;
    id<MTLCommandBuffer> commands = [p->queue commandBuffer];
    if (single_layer
            ? (p->single ? qa16_metal_lap3dslp_precompute_r32 : qa16_metal_lap3dslp_precompute_r64)(
                  p->qa, count, order, sx, sw, vertices, edge, deriv, frame, p->q, p->lu, p->fm, p->local_edge,
                  p->local_deriv, p->harmonics, setup_info, commands)
            : (p->single ? qa16_metal_lap3ddlp_precompute_r32 : qa16_metal_lap3ddlp_precompute_r64)(
                  p->qa, count, order, sx, sw, vertices, edge, deriv, frame, p->q, p->lu, p->local_edge,
                  p->local_deriv, p->harmonics, setup_info, commands))
        return fail("patch setup refused its arguments");
    if (finish(commands, "patch setup")) return 1;
    for (size_t b = 0; b < P; ++b)
        if (((const int *)setup_info.contents)[b]) return fail("invalid patch geometry");

    commands = [p->queue commandBuffer];
    if (p->single
            ? qa16_metal_quaternion_factor_f32_rows(p->qa, count, p->lu, p->pivots, p->info, commands) ||
                  qa16_metal_local_targets_r32(p->qa, count, offsets, frame, tx, p->local_tx, commands) ||
                  rf16_metal_roots_ssq_r32(p->rf, count, order, offsets, tx, gl, root_sx, coeff, p->roots, steps,
                                           p->levels, nil, nil, nil, commands) ||
                  (power5 ? linepot16_metal_uniform5_r32(p->line, count, order, offsets, tx, sxbd, wparam, interp,
                                                        p->levels, p->w1, p->w3, p->w5, commands) ||
                               ssq16_metal_weights5_r32(p->ssq, count, order, offsets, p->levels, p->roots, gl, leg,
                                                        p->w1, p->w3, p->w5, ssq_info, commands)
                         : linepot16_metal_uniform_r32(p->line, count, order, offsets, tx, sxbd, wparam, interp,
                                                       p->levels, p->w1, p->w3, commands) ||
                               ssq16_metal_weights_r32(p->ssq, count, order, offsets, p->levels, p->roots, gl, leg,
                                                       p->w1, p->w3, ssq_info, commands)) ||
                  sa16_metal_angle_r32(p->sa, count, order, offsets, tx, sxbd, dsxbd, wparam, ends, gauge, gl, wgl,
                                       leg, p->levels, p->roots, p->omega, angle_info, commands)
            : qa16_metal_quaternion_factor(p->qa, count, p->lu, p->pivots, p->info, commands) ||
                  qa16_metal_local_targets_r64(p->qa, count, offsets, frame, tx, p->local_tx, commands) ||
                  rf16_metal_roots_ssq_r64(p->rf, count, order, offsets, tx, tx_low, g->gl, root_sx, root_sx_low,
                                           coeff, coeff_low, p->roots, steps, p->levels, nil, nil, nil, commands) ||
                  (power5 ? linepot16_metal_uniform5_r64(p->line, count, order, offsets, tx, sxbd, wparam, interp,
                                                        p->levels, p->w1, p->w3, p->w5, commands) ||
                               ssq16_metal_weights5_r64(p->ssq, count, order, offsets, p->levels, p->roots, g->gl,
                                                        g->leg, p->w1, p->w3, p->w5, ssq_info, commands)
                         : linepot16_metal_uniform_r64(p->line, count, order, offsets, tx, sxbd, wparam, interp,
                                                       p->levels, p->w1, p->w3, commands) ||
                               ssq16_metal_weights_r64(p->ssq, count, order, offsets, p->levels, p->roots, g->gl,
                                                       g->leg, p->w1, p->w3, ssq_info, commands)) ||
                  sa16_metal_angle_r64(p->sa, count, order, offsets, tx, tx_low, sxbd, sxbd_low, dsxbd, wparam, ends,
                                       ends_low, gauge, g->gl, p->levels, p->roots, p->omega, angle_info, commands))
        return fail("a close setup stage refused its arguments");
    if (finish(commands, "close setup")) return 1;
    for (size_t b = 0; b < P; ++b)
        if (((const int *)p->info.contents)[b]) return fail("singular quaternion factor");
    for (size_t i = 0; i < 3 * m; ++i) {
        // A failed solve falls back to the level-3 rule.
        p->fallbacks += ((const int *)steps.contents)[i] == 0;
        if (((const int *)ssq_info.contents)[i]) return fail("singularity-swap weights failed");
    }
    for (size_t j = 0; j < m; ++j)
        if (((const int *)angle_info.contents)[j]) return fail("solid angle failed");
    if (compile(p)) return 1;
    if (p->helmholtz) {
        p->sx = sx;
        p->node_sw = sw;
        return (fifth && prepare_swaps(p)) || create_rows(p);
    }

    int *counts = malloc(P * sizeof(int));
    if (!counts) return fail("host allocation");
    for (size_t b = 0; b < P; ++b) counts[b] = g->offsets[b + 1] - g->offsets[b];
    // DLPn takes the DLP's fused plan. Stokes: the SLP's for S, the vector
    // (SLPn) one for every field and the scalar (DLP) one for D.
    int status;
    if (vector)
        status = ((p->mask & 1) && qa16_metal_slp_fused_create(p->qa, &p->fused, count, order, counts)) ||
                 qa16_metal_slpn_fused_create(p->qa, &p->vector, count, order, counts) ||
                 ((p->mask & 2) && qa16_metal_fused_create(p->qa, &p->scalar, count, order, counts));
    else
        status = (p->layer == slp    ? qa16_metal_slp_fused_create
                  : p->layer == slpn ? qa16_metal_slpn_fused_create
                                     : qa16_metal_fused_create)(p->qa, &p->fused, count, order, counts);
    free(counts);
    if (status) return fail("fused plan");
    if (fifth) return prepare_swaps(p);
    if (vector) {
        p->sx = sx;
        return create_stokes(p, g);
    }
    return 0;
}

static int create_mid(RRQ16MetalPlan *p, const rrq16_geometry *g)
{
    const size_t P = (size_t)g->patches;
    const int w = p->single ? 1 : 2;
    if (!g->mid_counts) return fail("missing mid_counts");
    size_t nodes = 0, rows = 0, pairs = 0, most = 0;
    for (int l = 0; l < 4; ++l) {
        if (g->mid_nodes[l] < 0) return fail("negative mid_nodes");
        nodes += (size_t)g->mid_nodes[l];
    }
    for (size_t b = 0; b < P; ++b) {
        size_t here = 0;
        for (int l = 0; l < 4; ++l) {
            const int count = g->mid_counts[4 * b + l];
            if (count < 0) return fail("negative mid_counts");
            if (count && g->mid_nodes[l] <= 0) return fail("empty active mid rule");
            if (count) rows += (size_t)g->mid_nodes[l];
            here += (size_t)count;
        }
        pairs += here;
        if (here > most) most = here;
    }
    p->mid = pairs;
    if (!pairs) return 0;
    if (nodes > INT_MAX / 136 || rows > INT_MAX || pairs > INT_MAX) return fail("mid extent overflow");
    if (!g->mid_ids || !g->targets_xyz || !g->mid_sx || !g->mid_snx || !g->mid_sw || !g->mid_interp)
        return fail("missing mid geometry");
    for (size_t j = 0; j < pairs; ++j)
        if (g->mid_ids[j] < 0 || g->mid_ids[j] >= g->targets) return fail("invalid mid_ids");
    double *tx = malloc(3 * most * sizeof(double));
    if (!tx) return fail("host allocation");
    id<MTLDevice> device = p->device;
    if (lp16_metal_mid_create(&p->mid_plan, device, (int)P, g->mid_nodes, g->mid_counts, g->targets, g->mid_ids)) {
        free(tx);
        return fail("mid plan");
    }
    // Stokes: D and Dn read the normals; a vector scratch and three components a field.
    const bool vector = p->layer == stokes;
    const bool normals = p->layer == dlp || p->layer == dlpn || (vector && (p->mask & 10)),
               gradient = p->layer == slpn || p->layer == dlpn || vector;
    p->mid_sx = FLOATS(w * 3 * rows);
    p->mid_snx = normals ? FLOATS(w * 3 * rows) : nil;
    p->mid_sw = FLOATS(w * rows);
    p->mid_p = FLOATS(w * 136 * nodes);
    p->mid_tx = FLOATS(w * 3 * pairs);
    const size_t numbers = p->helmholtz ? 2 : 1; // reals in a value
    p->mid_q = FLOATS(w * (vector ? 3 : numbers) * rows);
    p->mid_values = FLOATS(w * (vector ? 3 * (size_t)p->pages : (gradient ? 3 : 1) * numbers) * pairs);
    // A gradient or a vector in FP32 turns back from each patch's packing frame.
    p->mid_axes = gradient && p->single ? FLOATS(9 * P) : nil;
    // Sn and Dn read each pair's target for its normal.
    p->mid_ids = vector ? FLOATS(pairs) : nil;
    if (!p->mid_sx || (normals && !p->mid_snx) || !p->mid_tx || !p->mid_q || !p->mid_values ||
        (gradient && p->single && !p->mid_axes) || (vector && !p->mid_ids)) {
        free(tx);
        return fail("the device cannot hold the mid arrays");
    }
    if (vector) memcpy(p->mid_ids.contents, g->mid_ids, pairs * sizeof(int));
    pack(g->mid_sw, rows, NULL, w, p->mid_sw.contents, NULL);
    pack(g->mid_interp, 136 * nodes, NULL, w, p->mid_p.contents, NULL);
    size_t row = 0, pair = 0;
    int status = 0;
    for (size_t b = 0; b < P && !status; ++b) {
        size_t nr = 0, nt = 0;
        for (int l = 0; l < 4; ++l) {
            if (g->mid_counts[4 * b + l]) nr += (size_t)g->mid_nodes[l];
            nt += (size_t)g->mid_counts[4 * b + l];
        }
        if (!nt) continue;
        for (size_t j = 0; j < nt; ++j)
            memcpy(tx + 3 * j, g->targets_xyz + 3 * (size_t)g->mid_ids[pair + j], 3 * sizeof(double));
        status = (p->single ? lp16_metal_mid_pack_patch_r32 : lp16_metal_mid_pack_patch_r64)(
            (int)nr, (int)nt, g->mid_sx + 3 * row, g->mid_snx + 3 * row, tx, (float *)p->mid_sx.contents + w * 3 * row,
            normals ? (float *)p->mid_snx.contents + w * 3 * row : NULL, (float *)p->mid_tx.contents + w * 3 * pair);
        if (p->mid_axes) {
            // The FP32 packing frame's axes, as lp16_metal.h states them: n
            // the unit sum of the normals, n x e normalised and n x that.
            double normal[3] = {0, 0, 0}, u[3] = {0, 0, 0};
            for (size_t j = 0; j < 3 * nr; ++j) normal[j % 3] += g->mid_snx[3 * row + j];
            const double length = sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
            for (int a = 0; a < 3; ++a) normal[a] = length == 0 ? a == 2 : normal[a] / length;
            const int e = fabs(normal[0]) < 0.7 ? 0 : 1;
            u[(e + 1) % 3] = normal[(e + 2) % 3];
            u[(e + 2) % 3] = -normal[(e + 1) % 3];
            const double scale = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            float *axes = (float *)p->mid_axes.contents + 9 * b;
            for (int a = 0; a < 3; ++a) {
                axes[a] = (float)(u[a] / scale);
                axes[3 + a] =
                    (float)((normal[(a + 1) % 3] * u[(a + 2) % 3] - normal[(a + 2) % 3] * u[(a + 1) % 3]) / scale);
                axes[6 + a] = (float)normal[a];
            }
        }
        row += nr;
        pair += nt;
    }
    free(tx);
    return status ? fail("mid packing failed") : 0;
}

// The values a target has: three a field for Stokes, a gradient's three, or
// one, each a real and an imaginary part for Helmholtz.
static size_t parts(const RRQ16MetalPlan *p)
{
    if (p->layer == stokes) return 3 * (size_t)p->pages;
    return (p->layer == slpn || p->layer == dlpn ? 3 : 1) * (p->helmholtz ? 2 : 1);
}

// The values of a density: a vector's three a node for Stokes, and two parts
// for Helmholtz.
static size_t density(const RRQ16MetalPlan *p)
{
    return (p->layer == stokes ? 408 : p->helmholtz ? 272 : 136) * (size_t)p->patches;
}

// After create_packed of src/linux_cuda/rrq16_api.cpp, with the plan's
// precision and layer. rrq16_sources.f90 calls it too. The Stokes layer takes
// its mask of fields, 1 to 15, or to 7 in FP32, and with Sn (4) or Dn (8) the
// targets' unit normals tnx(3,targets); any other layer takes a zero mask. A wave
// makes a scalar layer Helmholtz's.
int rrq16_create_packed(rrq16_metal_plan **out, const rrq16_geometry *g, int single, int layer, const double *tnx,
                        int mask, const struct helmholtz *wave)
{
    if (!out) return fail("missing plan");
    *out = NULL;
    if (!g || g->patches <= 0 || g->patches > INT_MAX / 136 || g->targets <= 0) return fail("invalid batch size");
    if (g->order != 16 && g->order != 24) return fail("invalid GL order");
    if (g->edge_nodes && g->edge_nodes != g->order && g->edge_nodes != 29 * g->order)
        return fail("edge_nodes must be n or q");
    if ((layer == stokes) != (mask != 0) || mask < 0 || mask > (single ? 7 : 15) || ((mask & 12) && !tnx))
        return fail("invalid Stokes plan");
    if (wave && (single || layer < dlp || layer > dlpn || !isfinite(wave->k[0]) || !isfinite(wave->k[1]) ||
                 !wave->koorn_v || !wave->koorn_u))
        return fail("invalid Helmholtz plan");
    @autoreleasepool {
        RRQ16MetalPlan *p = [RRQ16MetalPlan new];
        id<MTLDevice> device = p->device = MTLCreateSystemDefaultDevice();
        if (!device) return fail("no Metal device");
        p->queue = [device newCommandQueue];
        p->patches = g->patches;
        p->targets = g->targets;
        p->order = g->order;
        p->single = single;
        p->layer = layer;
        p->mask = mask;
        p->helmholtz = wave != NULL;
        if (wave) {
            memcpy(p->wave, wave->k, sizeof p->wave);
            p->koorn_v = wave->koorn_v;
            p->koorn_u = wave->koorn_u;
        }
        p->pages = (mask & 1) + (mask >> 1 & 1) + (mask >> 2 & 1) + (mask >> 3 & 1);
        const size_t w = single ? 1 : 2;
        p->sigma = FLOATS(w * density(p));
        p->result = FLOATS(w * parts(p) * (size_t)g->targets);
        if (!p->sigma || !p->result) return fail("the device cannot hold the density or the result");
        if (layer == stokes) {
            const double constants[] = {2 * M_PI, 1 / (4 * M_PI)};
            p->call.order = g->order;
            pack(constants, 2, NULL, (int)w, p->call.constants, NULL);
            if (mask & 12) {
                p->tnx = FLOATS(w * 3 * (size_t)g->targets);
                if (!p->tnx) return fail("the device cannot hold the target normals");
                pack(tnx, 3 * (size_t)g->targets, NULL, (int)w, p->tnx.contents, NULL);
            }
        }
        if (create_close(p, g) || create_mid(p, g)) return 1;
        *out = (rrq16_metal_plan *)(__bridge_retained void *)p;
    }
    return 0;
}

int rrq16_metal_create_r64(rrq16_metal_plan **out, const rrq16_geometry *g)
{
    return rrq16_create_packed(out, g, 0, dlp, NULL, 0, NULL);
}

int rrq16_metal_create_r32(rrq16_metal_plan **out, const rrq16_geometry *g)
{
    return rrq16_create_packed(out, g, 1, dlp, NULL, 0, NULL);
}

// The local plans of src/linux_cuda/rrq16_sources.cu. rrq16_sources.f90
// classifies the targets on the host and creates the plan on its lists: a
// negative status is geometry that patchgeom16 rejects.
int rrq16_local_plan(rrq16_metal_plan **out, const rrq16_metal_sources *a, const double *du, const double *dv,
                     const double *mid_weights, const rrq16_metal_targets *b, int single, int layer,
                     const double *tnx, int mask, const struct helmholtz *wave);

static int wave_plan(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_vr_sources *vr,
                     const rrq16_metal_targets *b, int single, int layer, const double *tnx, int mask,
                     const struct helmholtz *wave)
{
    if (!out) return fail("missing plan");
    *out = NULL;
    if (vr) a = &vr->base;
    if (!a || !b) return fail("missing sources or targets");
    if ((layer == stokes) != (mask != 0) || mask < 0 || mask > (single ? 7 : 15) || ((mask & 12) && !tnx))
        return fail("invalid Stokes plan");
    if (a->patches <= 0 || a->patches > INT_MAX / 136 || b->targets <= 0) return fail("invalid batch size");
    if (a->order != 16 && a->order != 24) return fail("invalid GL order");
    long rows = 0, groups = 0;
    for (int l = 0; l < 4; ++l) {
        if (a->mid_nodes[l] <= 0 || a->mid_groups[l] <= 0) return fail("invalid L1-L4 sizes");
        rows += a->mid_nodes[l];
        groups += a->mid_groups[l];
    }
    if (rows > INT_MAX / 136 || groups > rows) return fail("invalid L1-L4 sizes");
    if (!a->mid_offsets || !a->mid_types || !a->mid_interp || !a->wparam || !a->interp || !a->gl || !a->wgl || !a->leg)
        return fail("missing quadrature tables");
    if (!a->sx || !a->snx || !a->sw || !a->vertices || !a->sxbd || !a->dsxbd || !b->xyz)
        return fail("missing source or target geometry");
    if (!b->self0 != !b->nself) return fail("self0 and nself go together");
    const bool mapped = a->mid_sx || a->mid_snx || a->mid_sw;
    if (vr && (mapped || !vr->du || !vr->dv || !vr->mid_weights)) return fail("a VR source takes du, dv and mid_weights only");
    if (!vr && !(a->mid_sx && a->mid_snx && a->mid_sw)) return fail("missing mapped mid geometry");
    const int status = rrq16_local_plan(out, a, vr ? vr->du : NULL, vr ? vr->dv : NULL, vr ? vr->mid_weights : NULL, b,
                                        single, layer, tnx, mask, wave);
    return status < 0 ? fail("sources or targets rejected by patchgeom16") : status;
}

static int local_plan(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_vr_sources *vr,
                      const rrq16_metal_targets *b, int single, int layer, const double *tnx, int mask)
{
    return wave_plan(out, a, vr, b, single, layer, tnx, mask, NULL);
}

int rrq16_metal_create_local_helmholtz_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                           const rrq16_metal_targets *b, int layer, const double k[2],
                                           const double *koorn_v, const double *koorn_u)
{
    if (layer < dlp || layer > dlpn || !k) return out ? (*out = NULL, fail("invalid Helmholtz plan")) : fail("missing plan");
    return wave_plan(out, a, NULL, b, 0, layer, NULL, 0, &(struct helmholtz){k, koorn_v, koorn_u});
}

int rrq16_metal_create_vr_helmholtz_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                        const rrq16_metal_targets *b, int layer, const double k[2],
                                        const double *koorn_v, const double *koorn_u)
{
    if (layer < dlp || layer > dlpn || !k) return out ? (*out = NULL, fail("invalid Helmholtz plan")) : fail("missing plan");
    return wave_plan(out, NULL, a, b, 0, layer, NULL, 0, &(struct helmholtz){k, koorn_v, koorn_u});
}

int rrq16_metal_create_local_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 0, dlp, NULL, 0);
}

int rrq16_metal_create_local_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 1, dlp, NULL, 0);
}

int rrq16_metal_create_vr_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 0, dlp, NULL, 0);
}

int rrq16_metal_create_vr_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 1, dlp, NULL, 0);
}

int rrq16_metal_create_local_slp_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                     const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 0, slp, NULL, 0);
}

int rrq16_metal_create_local_slp_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                     const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 1, slp, NULL, 0);
}

int rrq16_metal_create_vr_slp_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                  const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 0, slp, NULL, 0);
}

int rrq16_metal_create_vr_slp_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                  const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 1, slp, NULL, 0);
}

int rrq16_metal_create_local_slpn_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                      const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 0, slpn, NULL, 0);
}

int rrq16_metal_create_local_slpn_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                      const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 1, slpn, NULL, 0);
}

int rrq16_metal_create_vr_slpn_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                   const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 0, slpn, NULL, 0);
}

int rrq16_metal_create_vr_slpn_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                   const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 1, slpn, NULL, 0);
}

int rrq16_metal_create_local_dlpn_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                      const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 0, dlpn, NULL, 0);
}

int rrq16_metal_create_local_dlpn_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                      const rrq16_metal_targets *b)
{
    return local_plan(out, a, NULL, b, 1, dlpn, NULL, 0);
}

int rrq16_metal_create_vr_dlpn_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                   const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 0, dlpn, NULL, 0);
}

int rrq16_metal_create_vr_dlpn_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                   const rrq16_metal_targets *b)
{
    return local_plan(out, NULL, a, b, 1, dlpn, NULL, 0);
}

int rrq16_metal_create_local_stokes_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                        const rrq16_metal_targets *b, const double *tnx, int mask)
{
    return local_plan(out, a, NULL, b, 0, stokes, tnx, mask);
}

int rrq16_metal_create_local_stokes_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                        const rrq16_metal_targets *b, const double *tnx, int mask)
{
    return local_plan(out, a, NULL, b, 1, stokes, tnx, mask);
}

int rrq16_metal_create_vr_stokes_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                     const rrq16_metal_targets *b, const double *tnx, int mask)
{
    return local_plan(out, NULL, a, b, 0, stokes, tnx, mask);
}

int rrq16_metal_create_vr_stokes_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                     const rrq16_metal_targets *b, const double *tnx, int mask)
{
    return local_plan(out, NULL, a, b, 1, stokes, tnx, mask);
}

void rrq16_metal_destroy(rrq16_metal_plan *plan)
{
    if (plan) (void)(__bridge_transfer RRQ16MetalPlan *)(void *)plan;
}

int rrq16_metal_fallback_edges(const rrq16_metal_plan *plan)
{
    return plan ? ((__bridge RRQ16MetalPlan *)(void *)plan)->fallbacks : -1;
}

// The calls of the plan's precision.
#define QA(name) (p->single ? qa16_metal_##name##_r32 : qa16_metal_##name##_r64)

// The buffers of rrq16_stokes.metal's SWAP_BUFFERS, from index 16.
static void bind_swaps(id<MTLComputeCommandEncoder> pass, const RRQ16MetalPlan *p)
{
    id<MTLBuffer> list[] = {p->w1, p->w3, p->roots, p->levels, p->local_deriv, p->frame,
                            p->single ? p->local_edge : p->root_sx, p->single ? p->local_tx : p->tx,
                            p->single ? p->gl : p->root_sx_low, p->single ? p->wgl : p->tx_low,
                            p->root_line, p->coeff, p->coeff_low};
    for (int i = 0; i < (p->single ? 10 : 13); ++i) [pass setBuffer:list[i] offset:0 atIndex:16 + i];
    if (!p->single) [pass setBytes:&p->constants length:sizeof p->constants atIndex:29];
}

// One field's close pairs from the combination of its four fits in combined,
// as finish in Stokes<T>::apply: the pairs' translation coefficients, the
// combined projection, the vector contraction and the last step with the
// extra edge term, into page of values. op is the field's bit. With joint the
// projection also returns the three traction fits' fields, and the
// contraction their vectors on the target normals, in traction's page.
static int finish_close(RRQ16MetalPlan *p, int op, size_t page, bool joint, size_t traction,
                        id<MTLCommandBuffer> commands)
{
    const size_t m = p->close, bytes = 3 * m * (p->single ? 1 : 2) * sizeof(float);
    id<MTLBuffer> modes = p->mask & 1 ? p->h : p->harmonics;
    id<MTLComputeCommandEncoder> pass = begin(commands, p->combination);
    BIND(pass, p->tx, p->tnx, p->ids, p->coefs);
    run(pass, p, m, op, 0, 4, false);
    if ((joint ? QA(combine_components) : QA(combine_fused))(p->vector, p->local_tx, modes, p->combined, p->coefs,
                                                              p->fields, p->linear, commands))
        return fail("the combined projection refused its arguments");
    pass = begin(commands, joint ? p->contract_joint : p->contract_vector);
    BIND(pass, p->offsets, p->is_self, p->fields, p->linear, p->omega, p->work, p->tnx, p->ids, nil);
    if (joint) [pass setBuffer:p->values offset:traction * bytes atIndex:8];
    bind_swaps(pass, p);
    run(pass, p, m, 0, 0, 9, true);
    if (op == 8) {
        pass = begin(commands, p->finish_dlpn);
        BIND(pass, p->offsets, p->work, nil, p->deriv, p->deriv_low, p->ef[0], p->ef[1], p->ef[2], p->en[0], p->en[1],
             p->en[2], p->eg[0], p->eg[1], p->eg[2], p->tnx, p->ids);
        [pass setBuffer:p->values offset:page * bytes atIndex:2];
        bind_swaps(pass, p);
        [pass setBuffer:p->w5 offset:0 atIndex:30];
        [pass dispatchThreadgroups:MTLSizeMake(p->patches, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(RRQ16_METAL_CLOSE, 1, 1)];
        [pass endEncoding];
        return 0;
    }
    pass = begin(commands, p->finish_close);
    BIND(pass, p->offsets, p->work, nil, p->boundary, p->tangent, p->ef[0], p->ef[1], p->ef[2], p->en[0], p->en[1],
         p->en[2], p->tnx, p->ids, nil, p->boundary_low, p->tx);
    [pass setBuffer:p->values offset:page * bytes atIndex:2];
    bind_swaps(pass, p);
    run(pass, p, m, op, 0, 13, true);
    return 0;
}

// The close pairs' values onto their targets, on the mid ones' if there are any.
static void gather_close(const RRQ16MetalPlan *p, id<MTLComputeCommandEncoder> pass)
{
    const struct {
        unsigned targets;
        int add;
    } arguments = {(unsigned)p->targets, p->mid != 0};
    [pass setComputePipelineState:p->gather];
    id<MTLBuffer> lists[] = {p->start, p->pair, p->values, p->result};
    for (int i = 0; i < 4; ++i) [pass setBuffer:lists[i] offset:0 atIndex:i];
    [pass setBytes:&arguments length:sizeof arguments atIndex:4];
    [pass dispatchThreadgroups:MTLSizeMake(((size_t)p->targets + 255) / 256, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// The traces of a vector sigma(3,136,P) from a scalar fit of each component,
// the DLP's, left in fits. lp16_sto3ddlpn_closepanel_r64 takes the density and
// g this way for Dn. The traces of one vector fit, as Sn takes them, agree with
// these only as far as the patch resolves the density.
static int component_traces(RRQ16MetalPlan *p, id<MTLBuffer> sigma, id<MTLBuffer> __strong *grads,
                            id<MTLBuffer> __strong *edges, id<MTLCommandBuffer> commands)
{
    for (int c = 0; c < 3; ++c) {
        id<MTLComputeCommandEncoder> pass = begin(commands, p->component);
        BIND(pass, sigma, p->scalar_rhs);
        run(pass, p, 136 * (size_t)p->patches, c, 0, 2, false);
        if (QA(lap3ddlp_fit)(p->qa, p->patches, p->q, p->scalar_rhs, p->lu, p->pivots, p->info, p->fits[c], commands))
            return fail("a component fit refused its arguments");
    }
    return trace_components(p, p->fits, grads, edges, commands);
}

// The Maue density of field op: its four vector right-hand sides from sigma
// and the surface gradients df and dn, and their fits in combined. Dn also
// subtracts the gradients of the density itself, in p->df.
static int maue_fits(RRQ16MetalPlan *p, int op, id<MTLBuffer> sigma, id<MTLBuffer> __strong *df,
                     id<MTLBuffer> __strong *dn, id<MTLCommandBuffer> commands)
{
    const size_t nodes = 136 * (size_t)p->patches, fit = 4 * (p->single ? 1 : 2) * nodes;
    id<MTLComputeCommandEncoder> pass = begin(commands, p->surface_rhs);
    BIND(pass, p->frame, p->sx, p->normal, sigma, df[0], df[1], df[2], dn[0], dn[1], dn[2], p->vector_rhs[0],
         p->vector_rhs[1], p->vector_rhs[2], p->vector_rhs[3], nil, p->df[0], p->df[1], p->df[2]);
    run(pass, p, nodes, op, 0, 14, false);
    int status = 0;
    for (size_t c = 0; c < 4 && !status; ++c) {
        status = QA(vector_fit)(p->qa, p->patches, p->q, p->vector_rhs[c], p->lu, p->pivots, p->info, p->fit, commands);
        memcpy2d(p, commands, p->combined, c * fit, fit, p->fit, 0, fit, fit, 1);
    }
    return status;
}

// One Stokes density, after Stokes<T>::apply of src/linux_cuda/rrq16_stokes.cu
// and evaluate_stokes of rrq16_plan.cpp: the mid evaluation of the mask's
// fields, then for the close pairs the Laplace fits and projections of the
// density's components and of their combinations. values(3,m,pages) and
// result(3,targets,pages) hold S, D, Sn and Dn in bit order. The projections run
// over all the pairs at once: CUDA bounds them by a window of pairs.
static int encode_stokes(RRQ16MetalPlan *p, bool gather, id<MTLCommandBuffer> commands)
{
    const size_t P = (size_t)p->patches, m = p->close, nodes = 136 * P, w = p->single ? 1 : 2;
    // Floats of one fit and of one field's pairs.
    const size_t fit = 4 * w * nodes, bytes = 3 * m * w * sizeof(float);
    const int mask = p->mask;
    if (p->mid &&
        ((p->single ? lp16_metal_stokes_mid_r32 : lp16_metal_stokes_mid_r64)(
             p->mid_plan, mask, (int)p->mid, p->mid_sx, p->mid_snx, p->mid_axes, p->mid_sw, p->mid_p, p->mid_tx,
             p->mid_ids, p->tnx, p->sigma, p->mid_q, p->mid_values, commands) ||
         (gather && (p->single ? lp16_metal_stokes_gather_r32 : lp16_metal_stokes_gather_r64)(
                        p->mid_plan, mask, p->mid_values, p->result, commands))))
        return fail("the mid evaluation refused its arguments");
    if (!m) return 0;
    const bool S = mask & 1, D = mask & 2, Sn = mask & 4, Dn = mask & 8;
    // The three normal-weighted SLP fits also supply the traction.
    const bool share = S && Sn;
    const size_t page_d = S, page_n = (size_t)S + D, page_dn = page_n + Sn;
    id<MTLBuffer> modes = S ? p->h : p->harmonics;
    id<MTLComputeCommandEncoder> pass;
    int status = 0;
    if (S || Sn) {
        for (int c = 0; c < 3 && !status; ++c) {
            pass = begin(commands, p->component);
            BIND(pass, p->sigma, p->scalar_rhs);
            run(pass, p, nodes, c, 0, 2, false);
            if (S) {
                status = QA(lap3dslp_fit)(p->qa, p->patches, p->q, p->scalar_rhs, p->lu, p->pivots, p->info,
                                          p->normal, p->frame, p->fm, p->slp_fit, commands);
                // The second half of the SLP fit is the normal-weighted fit
                // of the traction and of the centred gradient terms.
                memcpy2d(p, commands, p->combined, c * fit, fit / P, p->slp_fit, fit / P, 2 * fit / P, fit / P, P);
                status = status || QA(lap3dslp_fused)(p->fused, p->local_tx, p->local_edge, p->local_deriv,
                                                      p->harmonics, p->slp_fit, p->g1, p->g3, p->gas, p->f0,
                                                      commands);
                pass = begin(commands, p->contract_scalar);
                BIND(pass, p->offsets, p->is_self, p->g1, p->g3, p->gas, p->omega, p->f0, p->work);
                bind_swaps(pass, p);
                run(pass, p, m, 0, 1, 8, true);
                pass = begin(commands, p->insert_component);
                BIND(pass, p->work, p->tnx, p->ids, p->values);
                run(pass, p, m, c, 0, 4, false);
            } else {
                status = QA(lap3dslpn_fit)(p->qa, p->patches, p->q, p->scalar_rhs, p->lu, p->pivots, p->info,
                                           p->normal, p->frame, p->fit, commands);
                memcpy2d(p, commands, p->combined, c * fit, fit, p->fit, 0, fit, fit, 1);
            }
            if (Sn && !share) {
                status = status || QA(lap3dslpn_fused)(p->vector, p->local_tx, modes, p->fit, p->fields, p->linear,
                                                       commands);
                pass = begin(commands, p->contract_vector);
                BIND(pass, p->offsets, p->is_self, p->fields, p->linear, p->omega, p->work, p->tnx, p->ids, nil);
                bind_swaps(pass, p);
                run(pass, p, m, 0, 0, 9, true);
                pass = begin(commands, p->insert_component);
                BIND(pass, p->work, p->tnx, p->ids);
                [pass setBuffer:p->values offset:page_n * bytes atIndex:3];
                run(pass, p, m, c, 1, 4, false);
            }
        }
        if (S && !status) {
            pass = begin(commands, p->centered_density);
            BIND(pass, p->sx, p->sigma, p->scalar_rhs);
            run(pass, p, nodes, 0, 0, 3, false);
            status = QA(lap3dslpn_fit)(p->qa, p->patches, p->q, p->scalar_rhs, p->lu, p->pivots, p->info, p->normal,
                                       p->frame, p->fit, commands);
            memcpy2d(p, commands, p->combined, 3 * fit, fit, p->fit, 0, fit, fit, 1);
            status = status || finish_close(p, 1, 0, share, page_n, commands);
        }
    }
    // D ends before the traction replaces its density gradients and edge values.
    for (int op = 2; op <= 4 && !status; op += 2) {
        if (!(mask & op)) continue;
        if (op == 2) {
            for (int c = 0; c < 3 && !status; ++c) {
                pass = begin(commands, p->component);
                BIND(pass, p->sigma, p->scalar_rhs);
                run(pass, p, nodes, c, 0, 2, false);
                status = QA(lap3ddlp_fit)(p->qa, p->patches, p->q, p->scalar_rhs, p->lu, p->pivots, p->info,
                                          p->fits[c], commands) ||
                         QA(lap3ddlp_fused)(p->scalar, p->local_tx, p->local_edge, p->local_deriv, modes, p->fits[c],
                                            p->g1, p->g3, p->gas, p->f0, commands);
                pass = begin(commands, p->contract_scalar);
                BIND(pass, p->offsets, p->is_self, p->g1, p->g3, p->gas, p->omega, p->f0, p->work);
                bind_swaps(pass, p);
                run(pass, p, m, 0, 0, 8, true);
                pass = begin(commands, p->insert_component);
                BIND(pass, p->work, p->tnx, p->ids);
                [pass setBuffer:p->values offset:page_d * bytes atIndex:3];
                run(pass, p, m, c, 0, 4, false);
            }
            if (status) break;
            if (trace_components(p, p->fits, p->df, p->ef, commands)) return 1;
        } else if (traction_traces(p, p->sigma, p->df, p->ef, commands)) {
            return 1;
        }
        status = maue_fits(p, op, p->sigma, p->df, op == 4 ? p->dn : p->df, commands);
        status = status || finish_close(p, op, op == 2 ? page_d : page_n, false, 0, commands);
    }
    if (Dn && !status) {
        // D alone leaves these traces of the density in df and ef.
        if ((Sn || !D) && component_traces(p, p->sigma, p->df, p->ef, commands)) return 1;
        pass = begin(commands, p->dlpn_density);
        BIND(pass, p->frame, p->normal, p->df[0], p->df[1], p->df[2], p->g, p->vector_rhs[0], p->vector_rhs[1],
             p->vector_rhs[2]);
        run(pass, p, nodes, 0, 0, 9, false);
        for (int c = 0; c < 3 && !status; ++c) {
            status = QA(vector_fit)(p->qa, p->patches, p->q, p->vector_rhs[c], p->lu, p->pivots, p->info, p->fit,
                                    commands) ||
                     QA(lap3dslpn_fused)(p->vector, p->local_tx, modes, p->fit, p->fields, p->linear, commands);
            pass = begin(commands, p->contract_vector);
            BIND(pass, p->offsets, p->is_self, p->fields, p->linear, p->omega, p->work, p->tnx, p->ids, nil);
            bind_swaps(pass, p);
            run(pass, p, m, 0, 0, 9, true);
            pass = begin(commands, p->insert_component);
            BIND(pass, p->work, p->tnx, p->ids);
            [pass setBuffer:p->values offset:page_dn * bytes atIndex:3];
            run(pass, p, m, c, 1, 4, false);
        }
        if (!status && component_traces(p, p->g, p->dg, p->eg, commands)) return 1;
        status = status || maue_fits(p, 8, p->g, p->dg, p->dn, commands) ||
                 finish_close(p, 8, page_dn, false, 0, commands);
    }
    if (status) return fail("a Stokes close stage refused its arguments");
    if (gather) {
        const struct {
            unsigned targets;
            int add;
        } arguments = {(unsigned)p->targets, p->mid != 0};
        for (size_t k = 0; k < (size_t)p->pages; ++k) {
            pass = begin(commands, p->gather);
            BIND(pass, p->start, p->pair);
            [pass setBuffer:p->values offset:k * bytes atIndex:2];
            [pass setBuffer:p->result offset:k * 3 * (size_t)p->targets * w * sizeof(float) atIndex:3];
            [pass setBytes:&arguments length:sizeof arguments atIndex:4];
            [pass dispatchThreadgroups:MTLSizeMake(((size_t)p->targets + 255) / 256, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [pass endEncoding];
        }
    }
    return 0;
}

// One density's passes on the density in the plan's sigma: the mid
// evaluation, the fit, the fused translation and edge integrands and the
// close sum, then with gather both sums onto the targets, the mid pairs first.
// A Helmholtz density: the mid evaluation, then the close pairs' rows.
static int encode_helmholtz(RRQ16MetalPlan *p, bool gather, id<MTLCommandBuffer> commands)
{
    if (p->mid && (lp16_metal_helmholtz_mid_r64(p->mid_plan, p->layer, p->wave, p->mid_sx, p->mid_snx, p->mid_sw,
                                                p->mid_p, p->mid_tx, p->sigma, p->mid_q, p->mid_values, commands) ||
                   (gather && lp16_metal_helmholtz_gather_r64(p->mid_plan, p->layer, p->mid_values, p->result,
                                                              commands))))
        return fail("the mid evaluation refused its arguments");
    if (!p->close) return 0;
    id<MTLComputeCommandEncoder> pass = begin(commands, p->contract);
    BIND(pass, p->offsets, p->rows, p->sigma, p->values);
    [pass dispatchThreadgroups:MTLSizeMake(p->patches, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(RRQ16_METAL_CLOSE, 1, 1)];
    if (gather) gather_close(p, pass);
    [pass endEncoding];
    return 0;
}

static int encode(RRQ16MetalPlan *p, bool gather, id<MTLCommandBuffer> commands)
{
    const bool fifth = p->layer == dlpn, gradient = p->layer == slpn || fifth;
    if (p->helmholtz) return encode_helmholtz(p, gather, commands);
    if (p->layer == stokes) return encode_stokes(p, gather, commands);
    if (p->mid) {
        int status;
        if (gradient)
            status = (fifth ? (p->single ? lp16_metal_lap3ddlpn_mid_r32 : lp16_metal_lap3ddlpn_mid_r64)(
                                  p->mid_plan, p->mid_sx, p->mid_snx, p->mid_axes, p->mid_sw, p->mid_p, p->mid_tx,
                                  p->sigma, p->mid_q, p->mid_values, commands)
                            : (p->single ? lp16_metal_lap3dslpn_mid_r32 : lp16_metal_lap3dslpn_mid_r64)(
                                  p->mid_plan, p->mid_sx, p->mid_axes, p->mid_sw, p->mid_p, p->mid_tx, p->sigma,
                                  p->mid_q, p->mid_values, commands)) ||
                     (gather && (p->single ? lp16_metal_slpn_gather_r32 : lp16_metal_slpn_gather_r64)(
                                    p->mid_plan, p->mid_values, p->result, commands));
        else
            status = (p->layer == slp
                          ? (p->single ? lp16_metal_lap3dslp_mid_r32 : lp16_metal_lap3dslp_mid_r64)(
                                p->mid_plan, p->mid_sx, p->mid_sw, p->mid_p, p->mid_tx, p->sigma, p->mid_q,
                                p->mid_values, commands)
                          : (p->single ? lp16_metal_lap3ddlp_mid_r32 : lp16_metal_lap3ddlp_mid_r64)(
                                p->mid_plan, p->mid_sx, p->mid_snx, p->mid_sw, p->mid_p, p->mid_tx, p->sigma,
                                p->mid_q, p->mid_values, commands)) ||
                     (gather && (p->single ? lp16_metal_mid_gather_r32 : lp16_metal_mid_gather_r64)(
                                    p->mid_plan, p->mid_values, p->result, commands));
        if (status) return fail("the mid evaluation refused its arguments");
    }
    if (!p->close) return 0;
    int status;
    if (p->layer == slp)
        status = (p->single ? qa16_metal_lap3dslp_fit_r32 : qa16_metal_lap3dslp_fit_r64)(
                     p->qa, p->patches, p->q, p->sigma, p->lu, p->pivots, p->info, p->normal, p->frame, p->fm, p->a,
                     commands) ||
                 (p->single ? qa16_metal_lap3dslp_fused_r32 : qa16_metal_lap3dslp_fused_r64)(
                     p->fused, p->local_tx, p->local_edge, p->local_deriv, p->harmonics, p->a, p->g1, p->g3, p->gas,
                     p->f0, commands);
    else if (fifth)
        status = (p->single ? qa16_metal_lap3ddlp_fit_r32 : qa16_metal_lap3ddlp_fit_r64)(
                     p->qa, p->patches, p->q, p->sigma, p->lu, p->pivots, p->info, p->a, commands) ||
                 (p->single ? qa16_metal_lap3ddlpn_fused_r32 : qa16_metal_lap3ddlpn_fused_r64)(
                     p->fused, p->local_tx, p->local_edge, p->local_deriv, p->harmonics, p->a, p->g1, p->g3, p->gas,
                     commands);
    else if (gradient)
        status = (p->single ? qa16_metal_lap3dslpn_fit_r32 : qa16_metal_lap3dslpn_fit_r64)(
                     p->qa, p->patches, p->q, p->sigma, p->lu, p->pivots, p->info, p->normal, p->frame, p->a,
                     commands) ||
                 (p->single ? qa16_metal_lap3dslpn_fused_r32 : qa16_metal_lap3dslpn_fused_r64)(
                     p->fused, p->local_tx, p->harmonics, p->a, p->g1, p->gas, commands);
    else
        status = (p->single ? qa16_metal_lap3ddlp_fit_r32 : qa16_metal_lap3ddlp_fit_r64)(
                     p->qa, p->patches, p->q, p->sigma, p->lu, p->pivots, p->info, p->a, commands) ||
                 (p->single ? qa16_metal_lap3ddlp_fused_r32 : qa16_metal_lap3ddlp_fused_r64)(
                     p->fused, p->local_tx, p->local_edge, p->local_deriv, p->harmonics, p->a, p->g1, p->g3, p->gas,
                     p->f0, commands);
    if (status) return fail("a close stage refused its arguments");
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:p->contract];
    if (p->single) {
        // The SLP's sum takes the frames for their scale and SLPn's for their
        // rotation. SLPn's fields and linear terms stand for g1 and gas,
        // DLPn's field, dot and linear terms for g1, g3 and gas. The last is
        // the field of the DLP's and the SLP's remainder, or DLPn's weights of
        // the fifth power.
        id<MTLBuffer> buffers[] = {p->offsets,     p->is_self,  p->g1,     p->g3,    p->gas,        p->w1,
                                   p->w3,          p->omega,    p->values, p->frame, p->local_edge,
                                   p->local_deriv, p->local_tx, p->levels, p->roots, p->gl,         p->wgl,
                                   fifth ? p->w5 : p->f0,
                                   p->swap_slot,   p->jacobian};
        for (int i = 0; i < 20; ++i)
            if (buffers[i]) [pass setBuffer:buffers[i] offset:0 atIndex:i];
    } else {
        // SLPn's sum has no g3 and no f0: it forms them from its fields and
        // the three-float positions. DLPn's has the fifth power's weights at
        // f0's index.
        id<MTLBuffer> buffers[] = {p->offsets,
                                   p->is_self,
                                   p->g1,
                                   p->g3,
                                   p->gas,
                                   fifth ? p->w5 : p->f0,
                                   p->w1,
                                   p->w3,
                                   p->omega,
                                   p->roots,
                                   p->levels,
                                   fifth ? p->deriv : p->local_deriv,
                                   p->frame,
                                   p->root_line,
                                   p->root_sx,
                                   p->root_sx_low,
                                   p->coeff,
                                   p->coeff_low,
                                   p->tx,
                                   p->tx_low,
                                   p->values};
        for (int i = 0; i < 21; ++i)
            if (buffers[i]) [pass setBuffer:buffers[i] offset:0 atIndex:i];
        [pass setBytes:&p->constants length:sizeof p->constants atIndex:21];
        if (fifth) {
            [pass setBuffer:p->deriv_low offset:0 atIndex:22];
            [pass setBuffer:p->swap_slot offset:0 atIndex:23];
            [pass setBuffer:p->jacobian offset:0 atIndex:24];
        }
    }
    [pass dispatchThreadgroups:MTLSizeMake(p->patches, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(p->single ? RRQ16_METAL_CLOSE_R32 : RRQ16_METAL_CLOSE, 1, 1)];
    if (gather) gather_close(p, pass);
    [pass endEncoding];
    return 0;
}

int rrq16_metal_apply_pairs_r64(rrq16_metal_plan *plan, const double *sigma, double *mid, double *close)
{
    if (!plan || !sigma) return fail("missing plan or density");
    RRQ16MetalPlan *p = (__bridge RRQ16MetalPlan *)(void *)plan;
    if (p->single) return fail("precision mismatch");
    if ((p->mid && !mid) || (p->close && !close)) return fail("missing pair output");
    @autoreleasepool {
        pack(sigma, density(p), NULL, 2, p->sigma.contents, NULL);
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        if (encode(p, false, commands) || finish(commands, "apply")) return 1;
        const float *values = p->mid_values.contents;
        for (size_t i = 0; i < parts(p) * p->mid; ++i) mid[i] = PAIR(values, i);
        values = p->values.contents;
        for (size_t j = 0; j < parts(p) * p->close; ++j) close[j] = PAIR(values, j);
    }
    return 0;
}

int rrq16_metal_apply_r64(rrq16_metal_plan *plan, const double *sigma, double *u)
{
    if (!plan || !sigma || !u) return fail("missing plan, density or output");
    RRQ16MetalPlan *p = (__bridge RRQ16MetalPlan *)(void *)plan;
    if (p->single) return fail("precision mismatch");
    const size_t count = parts(p) * (size_t)p->targets;
    if (!p->mid && !p->close) {
        memset(u, 0, count * sizeof(double));
        return 0;
    }
    @autoreleasepool {
        pack(sigma, density(p), NULL, 2, p->sigma.contents, NULL);
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        if (encode(p, true, commands) || finish(commands, "apply")) return 1;
        const float *result = p->result.contents;
        for (size_t t = 0; t < count; ++t) u[t] = PAIR(result, t);
    }
    return 0;
}

int rrq16_metal_apply_pairs_r32(rrq16_metal_plan *plan, const float *sigma, float *mid, float *close)
{
    if (!plan || !sigma) return fail("missing plan or density");
    RRQ16MetalPlan *p = (__bridge RRQ16MetalPlan *)(void *)plan;
    if (!p->single) return fail("precision mismatch");
    if ((p->mid && !mid) || (p->close && !close)) return fail("missing pair output");
    @autoreleasepool {
        memcpy(p->sigma.contents, sigma, density(p) * sizeof(float));
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        if (encode(p, false, commands) || finish(commands, "apply")) return 1;
        if (p->mid) memcpy(mid, p->mid_values.contents, parts(p) * p->mid * sizeof(float));
        if (p->close) memcpy(close, p->values.contents, parts(p) * p->close * sizeof(float));
    }
    return 0;
}

int rrq16_metal_apply_r32(rrq16_metal_plan *plan, const float *sigma, float *u)
{
    if (!plan || !sigma || !u) return fail("missing plan, density or output");
    RRQ16MetalPlan *p = (__bridge RRQ16MetalPlan *)(void *)plan;
    if (!p->single) return fail("precision mismatch");
    const size_t count = parts(p) * (size_t)p->targets;
    if (!p->mid && !p->close) {
        memset(u, 0, count * sizeof(float));
        return 0;
    }
    @autoreleasepool {
        memcpy(p->sigma.contents, sigma, density(p) * sizeof(float));
        id<MTLCommandBuffer> commands = [p->queue commandBuffer];
        if (encode(p, true, commands) || finish(commands, "apply")) return 1;
        memcpy(u, p->result.contents, count * sizeof(float));
    }
    return 0;
}
