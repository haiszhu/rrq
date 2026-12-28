// Order 8 of the local Laplace, Helmholtz and Stokes DLP, SLP, SLPn and DLPn on an
// Apple GPU in FP32, one plan for all twelve layers (rrq8_metal.S).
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
//
// The kernels here do several steps at once. rrq_apply_mesh_r64 has one a step, SEPARATE in the .metal files.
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

static const int nodes[RULES] = {36, 45, 66, 105, 171, 231};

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

enum {
    route_count, route_fill, edge_tables, fit, close_rows, mid_sum, close_sum, gather, KERNELS
};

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
            options.preprocessorMacros =
                @{@"EQUATION": @(p->equation), @"LAYER": @(p->layer%4), @"SEPARATE": @0};
            NSError *error = nil;
            id<MTLLibrary> library = [p->device newLibraryWithSource:@(rrq8_metal_source) options:options error:&error];
            if (!library) {
                snprintf(message, sizeof message, "order-8 kernels: %s", error.localizedDescription.UTF8String);
                return 1;
            }
            NSMutableArray *all = [NSMutableArray new];
            for (int i = 0; i < KERNELS; ++i) {
                if (![library.functionNames containsObject:names[i]]) { // of another equation
                    [all addObject:NSNull.null];
                    continue;
                }
                id<MTLComputePipelineState> state =
                    [p->device newComputePipelineStateWithFunction:[library newFunctionWithName:names[i]] error:&error];
                if (!state || (i == fit && state.maxTotalThreadsPerThreadgroup < 2*NV))
                    return fail("the device cannot run the order-8 kernels");
                [all addObject:state];
            }
            compiled[@(p->layer)] = kernels = all;
        }
        for (int i = 0; i < KERNELS; ++i) p->kernel[i] = kernels[i] == NSNull.null ? nil : kernels[i];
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
            r2 = fmax(r2, d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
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
static size_t first_pair(RRQ8MetalPlan *p, size_t at, int patch) // the first close pair from at on of patch or a later one
{
    const int (*pair)[2] = p->pair.contents;
    for (size_t hi = p->mid + p->close; at < hi;) {
        const size_t half = at + (hi - at)/2;
        if (pair[half][0] < patch) at = half + 1;
        else hi = half;
    }
    return at;
}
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
    size_t at = p->mid;
    for (int first = 0; first < p->patches; first += (int)window) {
        if (first && first/window % WINDOWS == 0) {
            [pass endEncoding];
            [all.lastObject commit];
            [all addObject:[p->queue commandBuffer]];
            pass = [all.lastObject computeCommandEncoder];
        }
        const int end = first + (int)window < p->patches ? first + (int)window : p->patches;
        const size_t next = first_pair(p, at, end);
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
    if (!rrq8_metal_finite(b->xyz, 3*(size_t)b->targets) || (traction && !rrq8_metal_finite(b->normals, 3*(size_t)b->targets)))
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
            if (!rrq8_metal_pack(a, t, (int)q, patch, &cut)) {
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
        pg8_metal_tables(t, layer, a->margin > 0 ? a->margin : 1, a->zk, reach, p->tables.contents);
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
