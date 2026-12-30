// The launch of steps 1 and 2 at order 16. The kernels are in vr16.metal.
#import "launch.h"
#include "pack.h"
#include "../include/patchgeom16_cells.h"
#include <string.h>

extern const char pg16_metal_source[];

struct rule {
    int nodes[4], groups[4], first, last, ikernel;
};
static struct rule rule_of(const rrq16_metal_tables *t, int ikernel)
{
    const int last = ikernel == 1 || ikernel == 9 || ikernel == 13 ? 2 : 4;
    struct rule r = {.first = 3 - last, .last = last, .ikernel = ikernel};
    memcpy(r.nodes, t->nodes, sizeof r.nodes);
    memcpy(r.groups, t->groups, sizeof r.groups);
    return r;
}
static id<MTLBuffer> pairs(const double *from, size_t count)
{
    id<MTLBuffer> to = pg_gpu_new(2*count);
    if (to) pack(from, count, NULL, 2, to.contents, NULL);
    return to;
}

// Step 1. x has the parts x(3,R,P), n(3,R,P) and w(R,P), and for step 3, which interpolates the density itself, p(R,136)
// and sigma. nx gets the parts of the patches: it is rrq_frame_r64's and rrq_edge_r64's array too.
int pg16_gpu_interpolate_r64(const rrq16_metal_tables *t, int patches, const void *patch, const void *sigma, void *x, void *nx)
{
    if (!t) return -3;
    @autoreleasepool {
        const size_t R = t->nodes[0] + t->nodes[1] + t->nodes[2] + t->nodes[3], P = patches;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(patch), *b = pg_gpu_parts(x);
        id<MTLBuffer> rows = a[@"mid rows"];
        if (!rows) return -7;
        const size_t total = ((int *)rows.contents)[4*P];
        id<MTLComputeCommandEncoder> pass = pg_gpu_start(pg16_metal_source, @"upsample16", 0);
        if (!pass) return -4;
        b[@"p"] = pairs(t->interp, NV16*R);
        b[@"x"] = pg_gpu_new(6.*total);
        b[@"n"] = pg_gpu_new(6.*total);
        b[@"w"] = pg_gpu_new(2.*total);
        b[@"sigma"] = ARRAY(sigma);
        BIND(pass, ARRAY(patch), a[@"du"], a[@"dv"], b[@"p"], pairs(t->weights, R), b[@"x"], b[@"n"], b[@"w"]);
        [pass setBytes:t->nodes length:sizeof t->nodes atIndex:8];
        [pass setBuffer:rows offset:0 atIndex:9];
        [pass setThreadgroupMemoryLength:8*9*NV16 atIndex:0];
        [pass dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        pg_gpu_end(pass);
        [pg_gpu_parts(nx) addEntriesFromDictionary:a];
        return b[@"x"] && b[@"n"] && b[@"w"] ? 0 : -7;
    }
}

// Step 2. group has the lists of the next steps as parts: mid counts(4,P), mid(..) and mid tx(3,..) by patch and level, and for
// the targets near and on a patch near counts(P), offsets(P+1), near(..), near tx(3,..), near low(3,..) and near self(..).
// Their sizes are known only here, so the host waits for the counts.
int pg16_gpu_route_r64(int ikernel, const rrq16_metal_tables *t, const void *start, const void *tx, const void *hself,
                       const void *patch, void *group)
{
    if (!t) return -3;
    @autoreleasepool {
        const struct rule rule = rule_of(t, ikernel);
        const size_t P = ARRAY(patch).length/(24*NV16);
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(patch), *b = pg_gpu_parts(group);
        id<MTLComputeCommandEncoder> pass = pg_gpu_start(pg16_metal_source, @"route16", 0);
        id<MTLBuffer> found = pg_gpu_new(5*P), at = pg_gpu_new(5*P);
        if (!pass || !found || !at) return -4;
        memset(found.contents, 0, 20*P);
        if (!a[@"vertices"]) return -7;
        BIND(pass, a[@"vertices"], ARRAY(start), ARRAY(tx), ARRAY(hself), ARRAY(group), found);
        [pass setBytes:&rule length:sizeof rule atIndex:6];
        [pass setBytes:pg16_cells length:sizeof pg16_cells atIndex:7];
        [pass dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        pg_gpu_end(pass);
        if (pg_gpu_wait()) return -7;
        b[@"mid counts"] = pg_gpu_new(4*P);
        // Match the occupied rows of lp16_metal_mid_create, in patch and level order.
        a[@"mid rows"] = pg_gpu_new(4*P + 1);
        int *rows = a[@"mid rows"].contents, total = 0;
        if (!rows || P > (size_t)INT_MAX/(rule.nodes[0] + rule.nodes[1] + rule.nodes[2] + rule.nodes[3])) return -7;
        b[@"near counts"] = pg_gpu_new(P);
        b[@"offsets"] = pg_gpu_new(P + 1);
        const int *count = found.contents;
        int *first = at.contents, *mid = b[@"mid counts"].contents, *near = b[@"near counts"].contents,
            *offsets = b[@"offsets"].contents, m = 0, n = 0;
        for (size_t p = 0; p < P; ++p) {
            for (int l = 0; l < 4; ++l) {
                first[5*p + l] = m;
                m += mid[4*p + l] = count[5*p + l];
                rows[4*p + l] = mid[4*p + l] ? total : -1;
                if (mid[4*p + l]) total += rule.nodes[l];
            }
            first[5*p + 4] = offsets[p] = n;
            n += near[p] = count[5*p + 4];
        }
        offsets[P] = n;
        rows[4*P] = total;
        b[@"mid"] = pg_gpu_new(m);
        b[@"mid tx"] = pg_gpu_new(6.*m);
        b[@"near"] = pg_gpu_new(n);
        b[@"near tx"] = pg_gpu_new(6.*n);
        b[@"near low"] = pg_gpu_new(3.*n);
        b[@"near self"] = pg_gpu_new(n);
        pass = pg_gpu_start(pg16_metal_source, @"lists16", 0);
        if (!pass) return -4;
        BIND(pass, ARRAY(start), ARRAY(group), at, ARRAY(tx), pg_gpu_parts(tx)[@"low"], ARRAY(hself), b[@"mid"], b[@"mid tx"],
             b[@"near"], b[@"near tx"], b[@"near low"], b[@"near self"]);
        [pass setBytes:&rule length:sizeof rule atIndex:12];
        [pass dispatchThreads:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        pg_gpu_end(pass);
    }
    return 0;
}

int pg16_gpu_add_r64(id<MTLBuffer> ids, id<MTLBuffer> values, int count, int nout, void *pot)
{
    id<MTLComputeCommandEncoder> pass = pg_gpu_start(pg16_metal_source, @"add16", 0);
    if (!pass) return -4;
    BIND(pass, ids, values, ARRAY(pot));
    [pass setBytes:&nout length:sizeof nout atIndex:3];
    [pass dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    pg_gpu_end(pass);
    return 0;
}

int pg16_gpu_self_r64(const void *group, const void *self, id<MTLBuffer> omega, int count)
{
    NSMutableDictionary<NSString *, id<MTLBuffer>> *b = pg_gpu_parts(group);
    id<MTLComputeCommandEncoder> pass = pg_gpu_start(pg16_metal_source, @"self16", 0);
    if (!pass) return -4;
    BIND(pass, b[@"near"], ARRAY(self), omega, b[@"near self"]);
    [pass dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    pg_gpu_end(pass);
    return 0;
}

int pg16_gpu_stokes(const char *source, NSString *kernel, int patches, int count, int mode, int flag, int at,
                    const struct constants *constants, int narrays, id<MTLBuffer> const __strong *arrays)
{
    struct {
        int count, mode, order, flag;
        float constants[4];                                      // 2 pi and 1/(4 pi)
    } call = {count, mode, NG16, flag, {0}};
    const double values[2] = {2*M_PI, 1/(4*M_PI)};
    id<MTLComputeCommandEncoder> pass = pg_gpu_start(source, kernel, 0);
    if (!pass) return -4;
    pack(values, 2, NULL, 2, call.constants, NULL);
    for (int i = 0; i < narrays; ++i) [pass setBuffer:arrays[i] ? arrays[i] : arrays[0] offset:0 atIndex:i];
    if (at >= 0) [pass setBytes:&call length:sizeof call atIndex:at];
    if (constants) [pass setBytes:constants length:sizeof *constants atIndex:29];
    [pass dispatchThreadgroups:MTLSizeMake(patches ? patches : (count + 255)/256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    pg_gpu_end(pass);
    return 0;
}
