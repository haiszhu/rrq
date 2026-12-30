// Orders 8 and 4 on Metal: the launch of step 8. The kernel is in rrq8_close.metal.
#import "patchgeom16/apple_metal/launch.h"

extern const char rrq8_close_source[], rrq4_close_source[];

// 0, -3 where there is no code yet, or -4 without a GPU. values are step 7's, back lp8_gpu_helm3d_density_r32's. Adds to pot.
int rrq8_metal_close_r32(const int *ikernel, const rrq8_metal_tables *tables, const int *nv, const int64_t *m, const void *start,
                         const void *group, const void *patch, const void *values, const void *back, void *pot)
{
    return pg8_gpu_targets(*nv == NV4 ? rrq4_close_source : rrq8_close_source, *nv == NV4 ? @"close4" : @"close8", *ikernel,
                           tables, *nv, 1, NULL, 1, *m, patch, NULL, start, group, 3, (const void *[]){values, back, pot});
}
