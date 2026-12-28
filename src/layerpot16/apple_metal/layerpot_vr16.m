// The launch of step 3 at order 16. The kernels are in lap3d_mid_vr16.metal.
#import "patchgeom16/apple_metal/launch.h"
#import "lp16_metal.h"

// x, nx and group are steps 1 and 2's. pot(2,nout,m), in two floats, is 0 at the targets near and on their patch.
int lp16_gpu_direct_r64(int ikernel, const double *zk, const rrq16_metal_tables *t, const void *group, const void *x,
                        void *pot, const void *tnx)
{
    static const int stokes[14] = {[10] = 2, [11] = 1, [12] = 4, [13] = 8},
                     wave[14] = {[6] = LP16_HELMHOLTZ_DLP, [7] = LP16_HELMHOLTZ_SLP, [8] = LP16_HELMHOLTZ_SLPN,
                                 [9] = LP16_HELMHOLTZ_DLPN};
    if (!t || ikernel == 5) return -3;
    @autoreleasepool {
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(x), *b = pg_gpu_parts(group);
        const int P = (int)(b[@"mid counts"].length/16), R = t->nodes[0] + t->nodes[1] + t->nodes[2] + t->nodes[3],
                  *counts = b[@"mid counts"].contents, helmholtz = ikernel > 5 && ikernel < 10,
                  parts = ikernel > 9 ? 3 : helmholtz ? 2 : 1,
                  nout = ikernel > 9 || ikernel == 2 || ikernel == 4 ? 3 : ikernel > 7 ? 6 : parts;
        int pairs = 0, info;
        for (int i = 0; i < 4*P; ++i) pairs += counts[i];
        id<MTLCommandBuffer> commands = pg_gpu_commands(@"mid16");
        if (!commands) return -4;
        id<MTLBlitCommandEncoder> zero = [commands blitCommandEncoder];
        [zero fillBuffer:ARRAY(pot) range:NSMakeRange(0, ARRAY(pot).length) value:0];
        [zero endEncoding];
        lp16_metal_mid_plan *plan = NULL;
        info = lp16_metal_mid_create(&plan, commands.device, P, t->nodes, counts, 0, NULL) || lp16_metal_mid_all_rows(plan);
        id<MTLBuffer> q = pg_gpu_new(2.*parts*R*P), values = pg_gpu_new(2.*nout*pairs), sx = a[@"x"], n = a[@"n"],
                      w = a[@"w"], p = a[@"p"], sigma = a[@"sigma"], to = b[@"mid tx"];
        if (!info && ikernel == 1) info = lp16_metal_lap3ddlp_mid_r64(plan, sx, n, w, p, to, sigma, q, values, commands);
        if (!info && ikernel == 2) info = lp16_metal_lap3dslpn_mid_r64(plan, sx, nil, w, p, to, sigma, q, values, commands);
        if (!info && ikernel == 3) info = lp16_metal_lap3dslp_mid_r64(plan, sx, w, p, to, sigma, q, values, commands);
        if (!info && ikernel == 4) info = lp16_metal_lap3ddlpn_mid_r64(plan, sx, n, nil, w, p, to, sigma, q, values, commands);
        if (!info && helmholtz)
            info = lp16_metal_helmholtz_mid_r64(plan, wave[ikernel], zk, sx, n, w, p, to, sigma, q, values, commands);
        if (!info && ikernel > 9)
            info = lp16_metal_stokes_mid_r64(plan, stokes[ikernel], pairs, sx, n, nil, w, p, to, b[@"mid"], ARRAY(tnx), sigma, q,
                                             values, commands);
        lp16_metal_mid_destroy(plan);
        [commands commit];
        if (info) return -7;
        return pairs ? pg16_gpu_add_r64(b[@"mid"], values, pairs, nout, pot) : 0;
    }
}
