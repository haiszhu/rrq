// The launch of step 3 and of Helmholtz's step 4 at orders 8 and 4. The kernels are in layerpot_vr8.metal.
#import "patchgeom16/apple_metal/launch.h"

extern const char lp8_metal_source[], lp4_metal_source[];
int lp16_gpu_direct_r64(int ikernel, const double *zk, const rrq16_metal_tables *t, const void *group, const void *x,
                        void *pot, const void *tnx);

// 0, -3 where there is no code yet, or -4 without a GPU. x and nx are step 1's, patch, start, tx, tnx and sigma copy-in's.
// Step 3: pot(nout,m) is FP32.
int lp8_gpu_direct_r32(const int *ikernel, const double *zk, const rrq8_metal_tables *tables, const int *nv, const int64_t *m,
                       const void *start, const void *tx, const void *group, const void *x, const void *nx, void *pot,
                       const void *tnx)
{
    if (*nv == NV16) return lp16_gpu_direct_r64(*ikernel, zk, (const void *)tables, group, x, pot, tnx);
    return pg8_gpu_targets(*nv == NV4 ? lp4_metal_source : lp8_metal_source, *nv == NV4 ? @"direct4" : @"direct8", *ikernel,
                           tables, *nv, 1, zk, 1, *m, nx, tx, start, group, 3, (const void *[]){x, tnx, pot});
}

// Step 4 for Helmholtz: back(nback,m), as lp_helm3d_density_r64 has it with the nodes for the densities f, in FP32.
int lp8_gpu_helm3d_density_r32(const int *ikernel, const double *zk, const rrq8_metal_tables *tables, const int *nv,
                               const int64_t *m, const void *start, const void *tx, const void *group, const void *patch,
                               const void *sigma, void *back)
{
    @autoreleasepool {
        int64_t weight = 0;
        if (!tables) return -3;
        pg_gpu_reserve(4*NV, &weight);
        if (!weight) return -4;
        const double *w = *nv == NV4 ? tables->weights : tables->mid_weights; // at order 8 the first rule is the patch's own
        for (int j = 0; j < *nv; ++j) ((float *)ARRAY(weight).contents)[j] = (float)w[j];
        return pg8_gpu_targets(*nv == NV4 ? lp4_metal_source : lp8_metal_source, *nv == NV4 ? @"density4" : @"density8", *ikernel,
                               tables, *nv, 1, zk, 1, *m, patch, tx, start, group,
                               3, (const void *[]){sigma, (const void *)weight, back});
    }
}
