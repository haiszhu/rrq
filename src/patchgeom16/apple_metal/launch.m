// The host's side of the Metal kernels: one queue and the device arrays for all libraries, the tables of orders 8 and 4, and the
// launch of steps 1 and 2. The kernels are in vr8.metal.
#import "launch.h"
#import <objc/runtime.h>
#include <math.h>
#include <string.h>

extern const char pg8_metal_source[], pg4_metal_source[];

// ---- The queue and the arrays. ----

// One queue a process. The device keeps it, because each step can be a MEX file with its own copy of this code. The queue keeps
// the arrays and what was queued.
static id<MTLCommandQueue> queue(void)
{
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return nil;
    @synchronized (device) {
        SEL key = sel_registerName("pg_gpu_queue");
        id<MTLCommandQueue> q = objc_getAssociatedObject(device, key);
        if (!q) {
            q = [device newCommandQueue];
            objc_setAssociatedObject(q, sel_registerName("pg_gpu_arrays"), [NSMutableArray new], OBJC_ASSOCIATION_RETAIN);
            objc_setAssociatedObject(q, sel_registerName("pg_gpu_queued"), [NSMutableArray new], OBJC_ASSOCIATION_RETAIN);
            objc_setAssociatedObject(device, key, q, OBJC_ASSOCIATION_RETAIN);
        }
        return q;
    }
}
static NSMutableArray *arrays(void) { return objc_getAssociatedObject(queue(), sel_registerName("pg_gpu_arrays")); }
static NSMutableArray<id<MTLCommandBuffer>> *queued(void) { return objc_getAssociatedObject(queue(), sel_registerName("pg_gpu_queued")); }

void pg_gpu_reserve(double bytes, int64_t *address)
{
    id<MTLBuffer> array = [queue().device newBufferWithLength:bytes < 16 ? 16 : (NSUInteger)bytes
                                                      options:MTLResourceStorageModeShared];
    if (array) [arrays() addObject:array];
    *address = (int64_t)(__bridge void *)array;
}

int pg_gpu_copy(const void *from, void *to)
{
    @autoreleasepool { memcpy(ARRAY(to).contents, ARRAY(from).contents, MIN(ARRAY(from).length, ARRAY(to).length)); }
    return 0;
}

int pg_gpu_wait(void)
{
    int failed = 0;
    for (id<MTLCommandBuffer> commands in queued()) {
        [commands waitUntilCompleted];
        if (commands.status == MTLCommandBufferStatusCompleted) continue;
        NSLog(@"%@: %@", commands.label, commands.error.localizedDescription);
        failed = 1;
    }
    [queued() removeAllObjects];
    return failed;
}

NSMutableDictionary<NSString *, id<MTLBuffer>> *pg_gpu_parts(const void *array)
{
    SEL key = sel_registerName("pg_gpu_parts");
    NSMutableDictionary *parts = objc_getAssociatedObject(ARRAY(array), key);
    if (!parts) objc_setAssociatedObject(ARRAY(array), key, parts = [NSMutableDictionary new], OBJC_ASSOCIATION_RETAIN);
    return parts;
}

id<MTLBuffer> pg_gpu_new(double numbers)
{
    return [queue().device newBufferWithLength:numbers < 4 ? 16 : (NSUInteger)(4*numbers) options:MTLResourceStorageModeShared];
}

id<MTLCommandBuffer> pg_gpu_commands(NSString *step)
{
    id<MTLCommandBuffer> commands = [queue() commandBuffer];
    commands.label = step;
    if (commands) [queued() addObject:commands];
    return commands;
}

void pg_gpu_free(void)
{
    @autoreleasepool {
        // The parts first: the patches' array is one of its own.
        for (id<MTLBuffer> array in arrays()) [pg_gpu_parts((__bridge void *)array) removeAllObjects];
        [arrays() removeAllObjects];
    }
}

id<MTLComputeCommandEncoder> pg_gpu_start(const char *source, NSString *kernel, int layer)
{
    static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *compiled;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ compiled = [NSMutableDictionary new]; });
    id<MTLCommandQueue> q = queue();
    if (!q) return nil;
    NSString *name = [NSString stringWithFormat:@"%@, layer %d", kernel, layer];
    id<MTLComputePipelineState> state;
    @synchronized (compiled) {
        state = compiled[name];
        if (!state) {
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe; // the two-float sums need their order
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            options.preprocessorMacros = @{@"EQUATION": @(layer/4), @"LAYER": @(layer%4), @"SEPARATE": @1, @"THREADS": @256};
            NSError *error = nil;
            id<MTLFunction> f = [[q.device newLibraryWithSource:@(source) options:options error:&error] newFunctionWithName:kernel];
            state = f ? [q.device newComputePipelineStateWithFunction:f error:&error] : nil;
            if (!state) {
                NSLog(@"%@: %@", name, error.localizedDescription);
                return nil;
            }
            compiled[name] = state;
        }
    }
    id<MTLComputeCommandEncoder> pass = [pg_gpu_commands(name) computeCommandEncoder];
    [pass setComputePipelineState:state];
    return pass;
}

void pg_gpu_end(id<MTLComputeCommandEncoder> pass)
{
    [pass endEncoding];
    [queued().lastObject commit];
}

// ---- The tables of orders 8 and 4. ----

// The Bernstein ellipse of the singularity swap. The plain rule has an error of
// about rho^-16 for 1/R outside it, and the moments lose digits inside.
#ifndef RRQ8_METAL_RHO
#define RRQ8_METAL_RHO 3.0
#endif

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

int pg8_metal_layer(int ikernel)
{
    static const int layer[14] = {-1, RRQ8_DLP, RRQ8_SLPN, RRQ8_SLP, RRQ8_DLPN, -1, RRQ8_HELM_DLP, RRQ8_HELM_SLP,
                                  RRQ8_HELM_SLPN, RRQ8_HELM_DLPN, RRQ8_STO_DLP, RRQ8_STO_SLP, RRQ8_STO_SLPN, RRQ8_STO_DLPN};
    return ikernel < 1 || ikernel > 13 ? -1 : layer[ikernel];
}

// The coefficients of t^n, n < 8, from those of the Legendre polynomials.
void pg8_metal_powers(const double l[8], double s[8])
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

// The series of the kernels' phase in y = |k r|^2 and the number of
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

void pg8_metal_tables(const rrq8_metal_tables *a, int layer, double margin, const double *zk, double reach, struct tables *t)
{
    const int row = layer < RRQ8_STO_DLP ? layer%4 : layer - 4;
    static const int nodes[RULES + 1] = {0, 36, 81, 147, 252, 423, NMID};
    for (int q = 0; q < RULES; ++q) {
        const int k = RULES*layer + q;
        t->first[q] = a->first ? a->first[k] : nodes[q];
        t->last[q] = a->first ? a->last[k] : nodes[q + 1];
        if (!a->first) continue;
        t->cut[q] = (float)(0.5*(a->rho_off[k] + 1/a->rho_off[k]));
        t->surface[q] = (float)(0.5*(a->rho[k] + 1/a->rho[k]));
    }
    if (layer/4 == HELMHOLTZ) pack_waves(zk, reach, t);
    for (int i = 0; i < 8; ++i) {
        split(a->gl[i], &t->t[i], &t->t_lo[i]);
        t->w[i] = (float)a->wgl[i];
        t->lambda[i] = (float)(sqrt((1 - a->gl[i]*a->gl[i])*a->wgl[i])*(i & 1 ? -1 : 1));
        for (int k = 0; k < 8; ++k) t->leg[i][k] = (float)a->leg[k + 8*i];
    }
    if (a->first) {
        for (int i = 0; i < NPANEL4 + 8; ++i) {
            const double s = i < NPANEL4 ? a->panel[i] : a->gl[i - NPANEL4];
            for (int j = 0; j < 4; ++j) {
                double l = 1;
                for (int k = 0; k < 4; ++k) if (k != j) l *= (s - a->gl4[k])/(a->gl4[j] - a->gl4[k]);
                t->cubic[i][j] = (float)l;
            }
            if (i >= NPANEL4) continue;
            t->panel[i][0] = (float)s;
            t->panel[i][1] = (float)a->wparam[i];
        }
        for (int r = 0; r < 64*4; ++r) {
            t->harmonic[r/4][r%4] = (float)a->harmonic_value[r];
            t->place[r/4][r%4] = a->harmonic_index[r] - 1;
        }
        for (int j = 0; j < 3*NV4; ++j) {
            for (int k = 0; k < NQ4; ++k) t->hermite[k][j] = (float)a->hermite[k + NQ4*j];
            t->curvature[j/NV4][j%NV4] = (float)a->curvature[j];
        }
        for (int j = 0; j < 6*NV4; ++j) t->foci[j%6][j/6] = (float)a->foci[j];
        t->misfit = (float)*a->cubic;
        for (int j = 0; j < NV4; ++j)
            for (int m = 0; m < NE4; ++m) {
                t->edge[m][j] = (float)a->edge_interp[m + NE4*j];
                if (m >= NV4) continue;
                t->du[m][j] = (float)a->koorn_du[m + NV4*j];
                t->dv[m][j] = (float)a->koorn_dv[m + NV4*j];
            }
        for (int j = 0; j < 4; ++j) { // the cubic that is 1 at node j
            double s[4] = {1, 0, 0, 0};
            for (int k = 0; k < 4; ++k)
                for (int n = 3; n >= 0 && k != j; --n) s[n] = ((n ? s[n - 1] : 0) - a->gl4[k]*s[n])/(a->gl4[j] - a->gl4[k]);
            for (int n = 0; n < 4; ++n) t->power[n][j] = (float)s[n];
        }
        return;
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
        pg8_metal_powers(a->leg + 8*j, s);
        for (int n = 0; n < 8; ++n) t->power[n][j] = (float)s[n];
    }
}

// ---- Steps 1 and 2 at orders 8 and 4, order 16's are in launch_vr16.m. 0, -3 where there is no code yet, or -4 without a GPU.

// Step 1. patch and sigma are those of copy-in. x(PARTS,n,P), n = 654 at order 8, has the finer nodes in each patch's frame, with
// their normals, weights and densities, see nodal in vr8.metal, and nx the patches, for their frames.
int pg8_gpu_interpolate_r32(const int *ikernel, const rrq8_metal_tables *tables, const int *nv, const int *patches,
                            const void *patch, const int *nin, const void *sigma, void *x, void *nx)
{
    const int layer = pg8_metal_layer(*ikernel), equation = layer/4;
    if (*nv == NV16) return pg16_gpu_interpolate_r64((const void *)tables, *patches, patch, sigma, x, nx);
    NSString *kernel = *nv == NV4 ? @"interpolate4" : @"interpolate8";
    if (!tables || layer < 0 || *nin != (equation == LAPLACE ? 1 : equation + 1)) return -3;
    @autoreleasepool {
        id<MTLBuffer> occupied = pg_gpu_parts(patch)[@"occupied"];
        if (!occupied) { // standalone interpolation without routing
            occupied = pg_gpu_new(*patches);
            if (!occupied) return -4;
            memset(occupied.contents, 0xff, occupied.length);
        }
        id<MTLComputeCommandEncoder> pass = pg_gpu_start(*nv == NV4 ? pg4_metal_source : pg8_metal_source, kernel, layer);
        if (!pass) return -4;
        static const double none[2];
        id<MTLBuffer> t = pg_gpu_new(sizeof(struct tables)/4);
        const struct tables *s = t.contents;
        pg8_metal_tables(tables, layer, 1, none, 1, t.contents);
        const int columns = *nv == NV4 ? NQ4 : NV, rows = *nv == NV4 ? tables->rows : NMID;
        id<MTLBuffer> interp = pg_gpu_new((double)columns*s->last[RULES - 1]), weight = pg_gpu_new(s->last[RULES - 1]);
        for (int l = 0; l < RULES; ++l)
            for (int i = s->first[l]; i < s->last[l]; ++i) {
                const int row = i + (tables->shift ? tables->shift[RULES*layer + l] : 0);
                ((float *)weight.contents)[i] = (float)tables->mid_weights[row];
                for (int j = 0; j < columns; ++j)
                    ((float *)interp.contents)[columns*i + j] = (float)tables->mid_interp[row + rows*j];
            }
        BIND(pass, ARRAY(patch), interp, weight, ARRAY(sigma), ARRAY(x), occupied, t);
        [pass setThreadgroupMemoryLength:16*3*NV atIndex:0];
        [pass dispatchThreadgroups:MTLSizeMake(*patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        pg_gpu_end(pass);
        pg_gpu_copy(patch, nx);
    }
    return 0;
}

int pg8_gpu_targets(const char *source, NSString *kernel, int ikernel, const rrq8_metal_tables *tables, int nv, double margin,
                    const double *zk, int threads, int64_t m, const void *patch, const void *tx, const void *start,
                    const void *group, int count, const void *const *own)
{
    const int layer = pg8_metal_layer(ikernel);
    static const double none[2];
    if (!tables || layer < 0) return -3;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> pass = pg_gpu_start(source, kernel, layer);
        if (!pass) return -4;
        id<MTLBuffer> t = [pass.device newBufferWithLength:sizeof(struct tables) options:MTLResourceStorageModeShared];
        pg8_metal_tables(tables, layer, margin, zk ? zk : none, INFINITY, t.contents);
        BIND(pass, ARRAY(patch), ARRAY(tx), ARRAY(tx), ARRAY(start), ARRAY(group), t);
        if (tx) [pass setBufferOffset:12*(NSUInteger)m atIndex:2];
        for (int i = 0; i < count; ++i) [pass setBuffer:ARRAY(own[i]) offset:0 atIndex:6 + i];
        if (m) [pass dispatchThreads:MTLSizeMake(threads*(NSUInteger)m, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        pg_gpu_end(pass);
    }
    return 0;
}

// Step 2. start has the patch of each target, tx its position in two floats, and tnx its normal for the Stokes tractions.
int pg8_gpu_route_r32(const int *ikernel, const rrq8_metal_tables *tables, const double *margin, const int *nv, const int64_t *m,
                      const void *start, const void *tx, const void *hself, const void *patch, void *group, const void *tnx)
{
    if (*nv == NV16) return pg16_gpu_route_r64(*ikernel, (const void *)tables, start, tx, hself, patch, group);
    @autoreleasepool {
        id<MTLBuffer> occupied = pg_gpu_new(ARRAY(patch).length / (*nv == NV4 ? sizeof(struct patch4) : sizeof(struct patch)));
        if (!occupied) return -4;
        memset(occupied.contents, 0, occupied.length);
        pg_gpu_parts(patch)[@"occupied"] = occupied;
        return pg8_gpu_targets(*nv == NV4 ? pg4_metal_source : pg8_metal_source, *nv == NV4 ? @"route4" : @"route8", *ikernel,
                               tables, *nv, *margin, NULL, 1, *m, patch, tx, start, hself,
                               3, (const void *[]){group, (__bridge const void *)occupied, tnx});
    }
}
