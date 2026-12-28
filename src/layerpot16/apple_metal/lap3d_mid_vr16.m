// Host side of lap3d_mid_vr16.metal: the plan, and the passes it encodes.
#import "lp16_metal.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>

// lap3d_mid_vr16.metal explains the layouts.
// Direct: threads in a threadgroup, threads in a team, targets per thread, and
// for FP32 the sources per compensated group.
#ifndef LP16_METAL_MID_R32
#define LP16_METAL_MID_R32 128, 8, 4, 16
#endif
#ifndef LP16_METAL_MID_R64
#define LP16_METAL_MID_R64 128, 16, 2
#endif
// Stokes direct: as the two layouts above.
#ifndef LP16_METAL_MID_S32
#define LP16_METAL_MID_S32 128, 8, 2, 16
#endif
#ifndef LP16_METAL_MID_S64
#define LP16_METAL_MID_S64 128, 16, 1
#endif
// Helmholtz direct: as LP16_METAL_MID_R64.
#ifndef LP16_METAL_MID_H64
#define LP16_METAL_MID_H64 128, 16, 1
#endif
// Interpolation: threads in a threadgroup, patches in it, rows per thread.
#ifndef LP16_METAL_MID_P32
#define LP16_METAL_MID_P32 256, 8, 2
#endif
#ifndef LP16_METAL_MID_P64
#define LP16_METAL_MID_P64 256, 4, 1
#endif

extern const char lp16_metal_mid_source[];

enum { levels = 4, vr = 136 };

typedef struct {
    int source, nodes, target, count;
} Region;

@interface LP16MetalMidPlan : NSObject {
@public
    int patches, rows, pairs, targets, matrix;
    id<MTLBuffer> regions, base, offset, pair;
    id<MTLComputePipelineState> interpolate32, direct32, direct32_slp, direct32_slpn, direct32_dlpn, gather32,
        gather32_slpn;
    id<MTLComputePipelineState> interpolate, direct, direct_slp, direct_slpn, direct_dlpn, gather, gather_slpn;
    // The Stokes and Helmholtz kernels, by name, each built when first asked for.
    id<MTLLibrary> library;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *named;
}
@end

@implementation LP16MetalMidPlan
@end

int lp16_metal_mid_create(lp16_metal_mid_plan **plan, id<MTLDevice> device, int patches,
                          const int *nodes, const int *counts, int targets, const int *ids)
{
    static const int r32[] = {LP16_METAL_MID_R32}, r64[] = {LP16_METAL_MID_R64};
    static const int p32[] = {LP16_METAL_MID_P32}, p64[] = {LP16_METAL_MID_P64};
    static const int s32[] = {LP16_METAL_MID_S32}, s64[] = {LP16_METAL_MID_S64};
    static const int h64[] = {LP16_METAL_MID_H64};
    if (!plan) return 1;
    *plan = NULL;
    if (!device || patches < 0 || targets < 0 || !nodes || (patches && !counts)) return 1;
    // Teams lie inside a 32-thread SIMD-group and split a staged tile evenly.
    if (r32[0] % 32 || 32 % r32[1] || r32[0] % (r32[1] * r32[3]) || r64[0] % 32 || 32 % r64[1]) return 2;
    if (s32[0] % 32 || 32 % s32[1] || s32[0] % (s32[1] * s32[3]) || s64[0] % 32 || 32 % s64[1]) return 2;
    if (h64[0] % 32 || 32 % h64[1]) return 2;
    long rows = 0, pairs = 0, matrix = 0;
    for (int l = 0; l < levels; ++l) {
        if (nodes[l] <= 0) return 1;
        matrix += (long)nodes[l] * vr;
    }
    for (long i = 0; i < (long)levels * patches; ++i) {
        if (counts[i] < 0) return 1;
        if (counts[i]) rows += nodes[i % levels];
        pairs += counts[i];
    }
    if (rows > INT_MAX || pairs > INT_MAX || matrix > INT_MAX || (targets && pairs && !ids)) return 1;
    for (long i = 0; targets && i < pairs; ++i)
        if (ids[i] < 0 || ids[i] >= targets) return 1;

    LP16MetalMidPlan *m = [LP16MetalMidPlan new];
    m->patches = patches;
    m->rows = (int)rows;
    m->pairs = (int)pairs;
    m->targets = targets;
    m->matrix = (int)matrix;
    const MTLResourceOptions shared = MTLResourceStorageModeShared;
    // New buffers are zero: the regions end with a tile of empty patches.
    m->regions = [device newBufferWithLength:sizeof(Region) * levels * ((size_t)patches + p32[1] + p64[1])
                                     options:shared];
    m->base = [device newBufferWithLength:sizeof(int) * levels options:shared];
    m->offset = [device newBufferWithLength:sizeof(int) * ((size_t)targets + 1) options:shared];
    m->pair = [device newBufferWithLength:sizeof(int) * (pairs ? pairs : 1) options:shared];
    if (!m->regions || !m->base || !m->offset || !m->pair) return 2;
    Region *region = m->regions.contents;
    int *base = m->base.contents, *offset = m->offset.contents, *pair = m->pair.contents;
    rows = pairs = 0;
    for (long i = 0; i < (long)levels * patches; ++i) {
        region[i] = (Region){(int)rows, nodes[i % levels], (int)pairs, counts[i]};
        if (counts[i]) rows += nodes[i % levels];
        pairs += counts[i];
    }
    base[0] = 0;
    for (int l = 1; l < levels; ++l)
        base[l] = base[l - 1] + nodes[l - 1] * vr;
    // The pairs of each destination, in pair order.
    for (int i = 0; i <= targets; ++i)
        offset[i] = 0;
    for (long i = 0; targets && i < pairs; ++i)
        ++offset[ids[i] + 1];
    for (int i = 0; i < targets; ++i)
        offset[i + 1] += offset[i];
    for (long i = 0; targets && i < pairs; ++i)
        pair[offset[ids[i]]++] = (int)i;
    for (int i = targets; i > 0; --i)
        offset[i] = offset[i - 1];
    offset[0] = 0;

    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    options.preprocessorMacros = @{
        @"THREADS32": @(r32[0]), @"LANES32": @(r32[1]), @"TARGETS32": @(r32[2]), @"GROUP32": @(r32[3]),
        @"THREADS64": @(r64[0]), @"LANES64": @(r64[1]), @"TARGETS64": @(r64[2]),
        @"PATCHES32": @(p32[1]), @"ROWS32": @(p32[2]), @"PATCHES64": @(p64[1]), @"ROWS64": @(p64[2]),
        @"STHREADS32": @(s32[0]), @"SLANES32": @(s32[1]), @"STARGETS32": @(s32[2]), @"SGROUP32": @(s32[3]),
        @"STHREADS64": @(s64[0]), @"SLANES64": @(s64[1]), @"STARGETS64": @(s64[2]),
        @"HTHREADS64": @(h64[0]), @"HLANES64": @(h64[1]), @"HTARGETS64": @(h64[2])};
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@(lp16_metal_mid_source) options:options error:&error];
    if (!library) {
        NSLog(@"lap3d_mid_vr16.metal: %@", error.localizedDescription);
        return 2;
    }
    id<MTLComputePipelineState> __strong *state[] = {
        &m->interpolate32, &m->direct32, &m->direct32_slp, &m->direct32_slpn, &m->direct32_dlpn, &m->gather32,
        &m->gather32_slpn, &m->interpolate, &m->direct, &m->direct_slp, &m->direct_slpn, &m->direct_dlpn,
        &m->gather, &m->gather_slpn};
    NSString *name[] = {@"interpolate32", @"direct32", @"direct32_slp", @"direct32_slpn", @"direct32_dlpn",
                        @"gather32", @"gather32_slpn", @"interpolate", @"direct", @"direct_slp", @"direct_slpn",
                        @"direct_dlpn", @"gather", @"gather_slpn"};
    const int threads[] = {p32[0], r32[0], r32[0], r32[0], r32[0], 1, 1, p64[0], r64[0], r64[0], r64[0], r64[0], 1, 1};
    for (int i = 0; i < 14; ++i) {
        *state[i] = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name[i]] error:&error];
        if (!*state[i] || (int)(*state[i]).maxTotalThreadsPerThreadgroup < threads[i]) {
            NSLog(@"lap3d_mid_vr16.metal %@: %@", name[i], error ? error.localizedDescription : @"threadgroup too large");
            return 2;
        }
    }
    m->library = library;
    m->named = [NSMutableDictionary new];
    *plan = (lp16_metal_mid_plan *)(__bridge_retained void *)m;
    return 0;
}

int lp16_metal_mid_all_rows(lp16_metal_mid_plan *plan)
{
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    Region *region = m->regions.contents;
    long rows = 0;
    for (long i = 0; i < (long)levels * m->patches; rows += region[i++].nodes) region[i].source = (int)rows;
    if (rows > INT_MAX) return 1;
    m->rows = (int)rows;
    return 0;
}

int lp16_metal_mid_destroy(lp16_metal_mid_plan *plan)
{
    if (plan) (void)(__bridge_transfer LP16MetalMidPlan *)(void *)plan;
    return 0;
}

// Interpolate, then the direct sum, in one compute pass. A scalar is a float
// or a float pair. SLP, SLPn and DLPn pass their own direct kernels; the
// buffer after sx holds the DLP's and DLPn's normals or the FP32 SLPn's axes,
// and axes those of the FP32 DLPn.
static int mid(const lp16_metal_mid_plan *plan, size_t scalar, const int *tile, int threads,
               id<MTLComputePipelineState> interpolate, id<MTLComputePipelineState> direct,
               id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> p,
               id<MTLBuffer> tx, id<MTLBuffer> sigma, id<MTLBuffer> q, id<MTLBuffer> values,
               id<MTLCommandBuffer> commands)
{
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    if (!m->pairs) return 0;
    const size_t rows = (size_t)m->rows * scalar, pairs = (size_t)m->pairs * scalar;
    const size_t frames = 9 * (size_t)m->patches * sizeof(float);
    const bool dlpn = direct == m->direct32_dlpn || direct == m->direct_dlpn;
    const bool gradient = dlpn || direct == m->direct32_slpn || direct == m->direct_slpn;
    const size_t second = direct == m->direct32_slpn ? frames
                          : dlpn || direct == m->direct32 || direct == m->direct ? 3 * rows : 0;
    if (direct != m->direct32_dlpn) axes = nil;
    if (!commands || sx.length < 3 * rows || (second && snx.length < second) || sw.length < rows || q.length < rows ||
        (direct == m->direct32_dlpn && axes.length < frames) ||
        p.length < (size_t)m->matrix * scalar || sigma.length < (size_t)m->patches * vr * scalar ||
        tx.length < 3 * pairs || values.length < (gradient ? 3 : 1) * pairs)
        return 1;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:interpolate];
    [pass setBuffer:m->regions offset:0 atIndex:0];
    [pass setBuffer:m->base offset:0 atIndex:1];
    [pass setBuffer:p offset:0 atIndex:2];
    [pass setBuffer:sw offset:0 atIndex:3];
    [pass setBuffer:sigma offset:0 atIndex:4];
    [pass setBuffer:q offset:0 atIndex:5];
    [pass dispatchThreadgroups:MTLSizeMake((m->patches + tile[1] - 1) / tile[1], levels, 1)
         threadsPerThreadgroup:MTLSizeMake(tile[0], 1, 1)];
    [pass setComputePipelineState:direct];
    [pass setBuffer:sx offset:0 atIndex:1];
    if (second) [pass setBuffer:snx offset:0 atIndex:2];
    [pass setBuffer:tx offset:0 atIndex:3];
    [pass setBuffer:q offset:0 atIndex:4];
    [pass setBuffer:values offset:0 atIndex:5];
    if (axes) [pass setBuffer:axes offset:0 atIndex:6];
    [pass dispatchThreadgroups:MTLSizeMake(m->patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [pass endEncoding];
    return 0;
}

// A scalar here is one target's or one pair's components.
static int gather(const lp16_metal_mid_plan *plan, size_t scalar, id<MTLComputePipelineState> state,
                  id<MTLBuffer> values, id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    if (!m->targets) return 0;
    if (!commands || result.length < (size_t)m->targets * scalar || values.length < (size_t)m->pairs * scalar ||
        values == result)
        return 1;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:state];
    [pass setBuffer:m->offset offset:0 atIndex:0];
    [pass setBuffer:m->pair offset:0 atIndex:1];
    [pass setBuffer:values ? values : m->pair offset:0 atIndex:2];
    [pass setBuffer:result offset:0 atIndex:3];
    [pass dispatchThreads:MTLSizeMake(m->targets, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(state.threadExecutionWidth, 1, 1)];
    [pass endEncoding];
    return 0;
}

int lp16_metal_lap3ddlp_mid_r64(const lp16_metal_mid_plan *plan,
                                id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P64}, layout[] = {LP16_METAL_MID_R64};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, 2 * sizeof(float), tile, layout[0], m->interpolate, m->direct, sx, snx, nil, sw, p, tx, sigma, q,
               values, commands);
}

int lp16_metal_lap3ddlp_mid_r32(const lp16_metal_mid_plan *plan,
                                id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P32}, layout[] = {LP16_METAL_MID_R32};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, sizeof(float), tile, layout[0], m->interpolate32, m->direct32, sx, snx, nil, sw, p, tx, sigma, q,
               values, commands);
}

int lp16_metal_lap3dslp_mid_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P64}, layout[] = {LP16_METAL_MID_R64};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, 2 * sizeof(float), tile, layout[0], m->interpolate, m->direct_slp, sx, nil, nil, sw, p, tx, sigma, q,
               values, commands);
}

int lp16_metal_lap3dslp_mid_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P32}, layout[] = {LP16_METAL_MID_R32};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, sizeof(float), tile, layout[0], m->interpolate32, m->direct32_slp, sx, nil, nil, sw, p, tx, sigma,
               q, values, commands);
}

int lp16_metal_lap3dslpn_mid_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> axes,
                                 id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                 id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P64}, layout[] = {LP16_METAL_MID_R64};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, 2 * sizeof(float), tile, layout[0], m->interpolate, m->direct_slpn, sx, axes, nil, sw, p, tx,
               sigma, q, values, commands);
}

int lp16_metal_lap3dslpn_mid_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> axes,
                                 id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                 id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P32}, layout[] = {LP16_METAL_MID_R32};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, sizeof(float), tile, layout[0], m->interpolate32, m->direct32_slpn, sx, axes, nil, sw, p, tx,
               sigma, q, values, commands);
}

int lp16_metal_lap3ddlpn_mid_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> snx,
                                 id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx,
                                 id<MTLBuffer> sigma, id<MTLBuffer> q, id<MTLBuffer> values,
                                 id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P64}, layout[] = {LP16_METAL_MID_R64};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, 2 * sizeof(float), tile, layout[0], m->interpolate, m->direct_dlpn, sx, snx, axes, sw, p, tx,
               sigma, q, values, commands);
}

int lp16_metal_lap3ddlpn_mid_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> snx,
                                 id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx,
                                 id<MTLBuffer> sigma, id<MTLBuffer> q, id<MTLBuffer> values,
                                 id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P32}, layout[] = {LP16_METAL_MID_R32};
    if (!plan) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    return mid(plan, sizeof(float), tile, layout[0], m->interpolate32, m->direct32_dlpn, sx, snx, axes, sw, p, tx,
               sigma, q, values, commands);
}

int lp16_metal_slpn_gather_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> values, id<MTLBuffer> result,
                               id<MTLCommandBuffer> commands)
{
    if (!plan) return 1;
    return gather(plan, 6 * sizeof(float), ((__bridge LP16MetalMidPlan *)(void *)plan)->gather_slpn, values, result,
                  commands);
}

int lp16_metal_slpn_gather_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> values, id<MTLBuffer> result,
                               id<MTLCommandBuffer> commands)
{
    if (!plan) return 1;
    return gather(plan, 3 * sizeof(float), ((__bridge LP16MetalMidPlan *)(void *)plan)->gather32_slpn, values, result,
                  commands);
}

int lp16_metal_mid_gather_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> values,
                              id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    if (!plan) return 1;
    return gather(plan, 2 * sizeof(float), ((__bridge LP16MetalMidPlan *)(void *)plan)->gather, values, result,
                  commands);
}

int lp16_metal_mid_gather_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> values,
                              id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    if (!plan) return 1;
    return gather(plan, sizeof(float), ((__bridge LP16MetalMidPlan *)(void *)plan)->gather32, values, result,
                  commands);
}

static id<MTLComputePipelineState> named_state(LP16MetalMidPlan *m, NSString *name, int threads)
{
    id<MTLComputePipelineState> state = m->named[name];
    if (state) return state;
    NSError *error = nil;
    state = [m->library.device newComputePipelineStateWithFunction:[m->library newFunctionWithName:name]
                                                             error:&error];
    if (!state || (int)state.maxTotalThreadsPerThreadgroup < threads) {
        NSLog(@"lap3d_mid_vr16.metal %@: %@", name, error ? error.localizedDescription : @"threadgroup too large");
        return nil;
    }
    m->named[name] = state;
    return state;
}

// The interpolation of the three components, then the mask's direct kernel,
// in one compute pass. A buffer the mask does not use is bound to the regions.
static int stokes_mid(const lp16_metal_mid_plan *plan, bool single, int mask, int pairs, id<MTLBuffer> sx,
                      id<MTLBuffer> snx, id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> interp,
                      id<MTLBuffer> tx, id<MTLBuffer> ids, id<MTLBuffer> tnx, id<MTLBuffer> density,
                      id<MTLBuffer> q, id<MTLBuffer> out, id<MTLCommandBuffer> commands)
{
    static const int p32[] = {LP16_METAL_MID_P32}, p64[] = {LP16_METAL_MID_P64};
    static const int s32[] = {LP16_METAL_MID_S32}, s64[] = {LP16_METAL_MID_S64};
    // The double layer's traction (8) is in pairs only.
    if (!plan || mask < 1 || mask > (single ? 7 : 15) || pairs < 0) return 1;
    if (!pairs) return 0;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    if (pairs != m->pairs) return 1;
    const size_t scalar = sizeof(float) * (single ? 1 : 2);
    const size_t rows = (size_t)m->rows * scalar, count = (size_t)pairs * scalar;
    const size_t fields = (mask & 1) + (mask >> 1 & 1) + (mask >> 2 & 1) + (mask >> 3 & 1);
    if (!commands || sx.length < 3 * rows || ((mask & 10) && snx.length < 3 * rows) ||
        (single && axes.length < 9 * (size_t)m->patches * sizeof(float)) || sw.length < rows ||
        interp.length < (size_t)m->matrix * scalar || tx.length < 3 * count ||
        ((mask & 12) && (ids.length < (size_t)pairs * sizeof(int) ||
                         tnx.length < 3 * scalar * (m->targets ? (size_t)m->targets : 1))) ||
        density.length < 3 * (size_t)m->patches * vr * scalar || q.length < 3 * rows ||
        out.length < 3 * fields * count)
        return 1;
    const int *tile = single ? p32 : p64, threads = single ? s32[0] : s64[0];
    id<MTLComputePipelineState> interpolate =
        named_state(m, single ? @"interpolate32_stokes" : @"interpolate_stokes", tile[0]);
    id<MTLComputePipelineState> direct =
        named_state(m, [NSString stringWithFormat:@"%@_%d", single ? @"stokes32" : @"stokes", mask], threads);
    if (!interpolate || !direct) return 2;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:interpolate];
    [pass setBuffer:m->regions offset:0 atIndex:0];
    [pass setBuffer:m->base offset:0 atIndex:1];
    [pass setBuffer:interp offset:0 atIndex:2];
    [pass setBuffer:sw offset:0 atIndex:3];
    [pass setBuffer:density offset:0 atIndex:4];
    [pass setBuffer:q offset:0 atIndex:5];
    [pass dispatchThreadgroups:MTLSizeMake((m->patches + tile[1] - 1) / tile[1], levels, 3)
         threadsPerThreadgroup:MTLSizeMake(tile[0], 1, 1)];
    [pass setComputePipelineState:direct];
    [pass setBuffer:sx offset:0 atIndex:1];
    [pass setBuffer:(mask & 10) ? snx : m->regions offset:0 atIndex:2];
    [pass setBuffer:tx offset:0 atIndex:3];
    [pass setBuffer:q offset:0 atIndex:4];
    [pass setBuffer:out offset:0 atIndex:5];
    if (single) [pass setBuffer:axes offset:0 atIndex:6];
    [pass setBuffer:(mask & 12) ? ids : m->regions offset:0 atIndex:7];
    [pass setBuffer:(mask & 12) ? tnx : m->regions offset:0 atIndex:8];
    const uint32_t total = (uint32_t)pairs;
    [pass setBytes:&total length:sizeof total atIndex:9];
    [pass dispatchThreadgroups:MTLSizeMake(m->patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [pass endEncoding];
    return 0;
}

int lp16_metal_stokes_mid_r64(const lp16_metal_mid_plan *plan, int mask, int pairs, id<MTLBuffer> sx,
                              id<MTLBuffer> snx, id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> interp,
                              id<MTLBuffer> tx, id<MTLBuffer> ids, id<MTLBuffer> tnx, id<MTLBuffer> density,
                              id<MTLBuffer> q, id<MTLBuffer> out, id<MTLCommandBuffer> commands)
{
    return stokes_mid(plan, false, mask, pairs, sx, snx, axes, sw, interp, tx, ids, tnx, density, q, out, commands);
}

int lp16_metal_stokes_mid_r32(const lp16_metal_mid_plan *plan, int mask, int pairs, id<MTLBuffer> sx,
                              id<MTLBuffer> snx, id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> interp,
                              id<MTLBuffer> tx, id<MTLBuffer> ids, id<MTLBuffer> tnx, id<MTLBuffer> density,
                              id<MTLBuffer> q, id<MTLBuffer> out, id<MTLCommandBuffer> commands)
{
    return stokes_mid(plan, true, mask, pairs, sx, snx, axes, sw, interp, tx, ids, tnx, density, q, out, commands);
}

// The vector gather of each of the mask's fields, at its place in both arrays.
static int stokes_gather(const lp16_metal_mid_plan *plan, size_t scalar, id<MTLComputePipelineState> state, int mask,
                         id<MTLBuffer> values, id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    if (mask < 1 || mask > (scalar == sizeof(float) ? 7 : 15)) return 1;
    if (!m->targets) return 0;
    const size_t fields = (mask & 1) + (mask >> 1 & 1) + (mask >> 2 & 1) + (mask >> 3 & 1);
    const size_t from = 3 * (size_t)m->pairs * scalar, to = 3 * (size_t)m->targets * scalar;
    if (!commands || result.length < fields * to || values.length < fields * from || values == result) return 1;
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:state];
    [pass setBuffer:m->offset offset:0 atIndex:0];
    [pass setBuffer:m->pair offset:0 atIndex:1];
    for (size_t field = 0; field < fields; ++field) {
        [pass setBuffer:values ? values : m->pair offset:values ? field * from : 0 atIndex:2];
        [pass setBuffer:result offset:field * to atIndex:3];
        [pass dispatchThreads:MTLSizeMake(m->targets, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(state.threadExecutionWidth, 1, 1)];
    }
    [pass endEncoding];
    return 0;
}

int lp16_metal_stokes_gather_r64(const lp16_metal_mid_plan *plan, int mask, id<MTLBuffer> values,
                                 id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    if (!plan) return 1;
    return stokes_gather(plan, 2 * sizeof(float), ((__bridge LP16MetalMidPlan *)(void *)plan)->gather_slpn, mask,
                         values, result, commands);
}

int lp16_metal_stokes_gather_r32(const lp16_metal_mid_plan *plan, int mask, id<MTLBuffer> values,
                                 id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    if (!plan) return 1;
    return stokes_gather(plan, sizeof(float), ((__bridge LP16MetalMidPlan *)(void *)plan)->gather32_slpn, mask,
                         values, result, commands);
}

int lp16_metal_helmholtz_mid_r64(const lp16_metal_mid_plan *plan, int layer, const double k[2], id<MTLBuffer> sx,
                                 id<MTLBuffer> snx, id<MTLBuffer> sw, id<MTLBuffer> interp, id<MTLBuffer> tx,
                                 id<MTLBuffer> density, id<MTLBuffer> q, id<MTLBuffer> values,
                                 id<MTLCommandBuffer> commands)
{
    static const int tile[] = {LP16_METAL_MID_P64}, h64[] = {LP16_METAL_MID_H64};
    static NSString *const name[] = {@"helmholtz_dlp", @"helmholtz_slp", @"helmholtz_slpn", @"helmholtz_dlpn"};
    if (!plan || layer < 0 || layer > 3 || !k) return 1;
    LP16MetalMidPlan *m = (__bridge LP16MetalMidPlan *)(void *)plan;
    if (!m->pairs) return 0;
    const bool normals = layer == LP16_HELMHOLTZ_DLP || layer == LP16_HELMHOLTZ_DLPN;
    const size_t scalar = 2 * sizeof(float), rows = (size_t)m->rows * scalar, pairs = (size_t)m->pairs * scalar;
    if (!commands || sx.length < 3 * rows || (normals && snx.length < 3 * rows) || sw.length < rows ||
        interp.length < (size_t)m->matrix * scalar || tx.length < 3 * pairs ||
        density.length < 2 * (size_t)m->patches * vr * scalar || q.length < 2 * rows ||
        values.length < (layer >= LP16_HELMHOLTZ_SLPN ? 6 : 2) * pairs)
        return 1;
    id<MTLComputePipelineState> interpolate = named_state(m, @"interpolate_helmholtz", tile[0]),
                                direct = named_state(m, name[layer], h64[0]);
    if (!interpolate || !direct) return 2;
    const float re = (float)k[0], im = (float)k[1], wave[] = {re, (float)(k[0] - re), im, (float)(k[1] - im)};
    id<MTLComputeCommandEncoder> pass = [commands computeCommandEncoder];
    [pass setComputePipelineState:interpolate];
    [pass setBuffer:m->regions offset:0 atIndex:0];
    [pass setBuffer:m->base offset:0 atIndex:1];
    [pass setBuffer:interp offset:0 atIndex:2];
    [pass setBuffer:sw offset:0 atIndex:3];
    [pass setBuffer:density offset:0 atIndex:4];
    [pass setBuffer:q offset:0 atIndex:5];
    [pass dispatchThreadgroups:MTLSizeMake((m->patches + tile[1] - 1) / tile[1], levels, 2)
         threadsPerThreadgroup:MTLSizeMake(tile[0], 1, 1)];
    [pass setComputePipelineState:direct];
    [pass setBuffer:sx offset:0 atIndex:1];
    [pass setBuffer:normals ? snx : m->regions offset:0 atIndex:2];
    [pass setBuffer:tx offset:0 atIndex:3];
    [pass setBuffer:q offset:0 atIndex:4];
    [pass setBuffer:values offset:0 atIndex:5];
    [pass setBytes:wave length:sizeof wave atIndex:6];
    [pass dispatchThreadgroups:MTLSizeMake(m->patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(h64[0], 1, 1)];
    [pass endEncoding];
    return 0;
}

int lp16_metal_helmholtz_gather_r64(const lp16_metal_mid_plan *plan, int layer, id<MTLBuffer> values,
                                    id<MTLBuffer> result, id<MTLCommandBuffer> commands)
{
    if (!plan || layer < 0 || layer > 3) return 1;
    const bool gradient = layer >= LP16_HELMHOLTZ_SLPN;
    id<MTLComputePipelineState> state =
        named_state((__bridge LP16MetalMidPlan *)(void *)plan,
                    gradient ? @"gather_helmholtz_gradient" : @"gather_helmholtz", 1);
    return state ? gather(plan, (gradient ? 6 : 2) * 2 * sizeof(float), state, values, result, commands) : 2;
}

int lp16_metal_mid_pack_patch_r64(int rows, int pairs, const double *sx, const double *snx,
                                  const double *tx, float *s, float *normal, float *t)
{
    if (!rows && !pairs) return 0;
    if (rows <= 0 || pairs <= 0 || !sx || !snx || !tx || !s || !t) return 1;
    double center[3] = {0, 0, 0};
    for (size_t j = 0; j < (size_t)rows * 3; ++j)
        center[j % 3] += sx[j] / rows;
    const double *from[] = {sx, snx, tx};
    float *to[] = {s, normal, t};
    for (int k = 0; k < 3; ++k)
        for (size_t i = 0; to[k] && i < (size_t)(k == 2 ? pairs : rows) * 3; ++i) {
            const double x = from[k][i] - (k == 1 ? 0 : center[i % 3]);
            to[k][2 * i] = (float)x;
            to[k][2 * i + 1] = (float)(x - (double)to[k][2 * i]);
        }
    return 0;
}

int lp16_metal_mid_pack_patch_r32(int rows, int pairs, const double *sx, const double *snx,
                                  const double *tx, float *s, float *normal, float *t)
{
    if (!rows && !pairs) return 0;
    if (rows <= 0 || pairs <= 0 || !sx || !snx || !tx || !s || !t) return 1;
    // Centre on the sources and turn axis 3 onto their mean normal.
    double center[3] = {0, 0, 0}, n[3] = {0, 0, 0}, u[3] = {0, 0, 0}, v[3];
    for (size_t j = 0; j < (size_t)rows * 3; j += 3)
        for (int a = 0; a < 3; ++a) {
            center[a] += sx[j + a];
            n[a] += snx[j + a];
        }
    const double length = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int a = 0; a < 3; ++a) {
        center[a] /= rows;
        n[a] = length == 0 ? a == 2 : n[a] / length;
    }
    const int axis = fabs(n[0]) < 0.7 ? 0 : 1;
    u[(axis + 1) % 3] = n[(axis + 2) % 3];
    u[(axis + 2) % 3] = -n[(axis + 1) % 3];
    const double scale = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (int a = 0; a < 3; ++a)
        u[a] /= scale;
    for (int a = 0; a < 3; ++a)
        v[a] = n[(a + 1) % 3] * u[(a + 2) % 3] - n[(a + 2) % 3] * u[(a + 1) % 3];
    const double *from[] = {sx, snx, tx};
    float *to[] = {s, normal, t};
    for (int k = 0; k < 3; ++k)
        for (size_t i = 0; to[k] && i < (size_t)(k == 2 ? pairs : rows) * 3; i += 3) {
            const double x = from[k][i] - (k == 1 ? 0 : center[0]);
            const double y = from[k][i + 1] - (k == 1 ? 0 : center[1]);
            const double z = from[k][i + 2] - (k == 1 ? 0 : center[2]);
            to[k][i] = (float)(x * u[0] + y * u[1] + z * u[2]);
            to[k][i + 1] = (float)(x * v[0] + y * v[1] + z * v[2]);
            to[k][i + 2] = (float)(x * n[0] + y * n[1] + z * n[2]);
        }
    return 0;
}
