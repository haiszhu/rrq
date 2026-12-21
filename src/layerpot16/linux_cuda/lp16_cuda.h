#ifndef LP16_CUDA_H
#define LP16_CUDA_H

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Host handle, bound to the current CUDA device. A plan owns or borrows routing
 * data and can be reused with new device buffers and independent streams. */
typedef struct lp16_cuda_mid_plan lp16_cuda_mid_plan;

/* Blocking setup. All inputs here are HOST arrays. In Fortran order:
 *   nodes(4)          rule sizes for L1..L4
 *   counts(4,patches) number of mid targets for each level and patch
 * Pack pairs by patch, then level, then target within the level.
 * If targets > 0, ids(sum(counts)) contains zero-based destination indices
 * for the optional stable gather. Use targets=0, ids=NULL for pairs only.
 * Counts, total source rows and total pairs must fit in a signed int.
 * The plan copies the layout. Host arrays may be released after setup.
 * A zero-patch or all-empty batch accepts NULL geometry and density. */
cudaError_t lp16_cuda_mid_create(lp16_cuda_mid_plan **plan, int patches,
                                const int *nodes, const int *counts,
                                int targets, const int *ids);

/* Bind prevalidated DEVICE routing without copying or scanning it.
 * nodes(4) is a HOST array of rule sizes. regions(4,patches) contains
 * int4 {first source row, nodes, first pair, count}, one entry even for
 * empty levels (nodes stays equal to its rule size). If targets > 0,
 * offsets(targets+1) and pair(total_pairs) hold the stable gather.
 * For pairs only, pass 0, NULL, NULL. Supply a nonempty batch. All index
 * arrays are borrowed, read-only and must outlive the plan. */
cudaError_t lp16_cuda_mid_create_device(lp16_cuda_mid_plan **plan, int patches,
                                       const int *nodes, const int4 *regions,
                                       int targets, const int *offsets, const int *pair);

/* Finish outstanding uses before destroying the plan. NULL is accepted. */
cudaError_t lp16_cuda_mid_destroy(lp16_cuda_mid_plan *plan);

/* Asynchronous FP64 Laplace DLP. All arrays below are DEVICE pointers.
 * Concatenate p_l(nodes(l),136) for the four levels, column-major.
 * For each nonempty (patch,level) append nodes(l) geometry rows to
 * sx(3,rows), snx(3,rows), sw(rows). Empty levels consume no rows.
 * tx(3,pairs) and values(pairs) use the packed pair order above.
 * sigma(136,patches) contains the VR densities. Provide scratch q(rows).
 * Use distinct input, scratch and output storage. Each target and its
 * source nodes must be in the same frame and separated (mid field).
 * Returns launch status. Synchronize before host reads or buffer reuse
 * outside this stream. No allocation or synchronization during evaluation. */
cudaError_t lp16_cuda_lap3ddlp_mid_r64(const lp16_cuda_mid_plan *plan,
                                       const double *sx, const double *snx,
                                       const double *sw, const double *p,
                                       const double *tx, const double *sigma,
                                       double *q, double *values, cudaStream_t stream);

/* SLP uses the same weighted density and layout, with kernel 1/r. */
cudaError_t lp16_cuda_lap3dslp_mid_r64(const lp16_cuda_mid_plan *plan,
                                       const double *sx,
                                       const double *sw, const double *p,
                                       const double *tx, const double *sigma,
                                       double *q, double *values, cudaStream_t stream);

/* Overwrite result(targets) in fixed source order. Empty sums give zero.
 * Requires a plan created with destination indices. Both arrays are on
 * device and must not overlap. Launch after the pair values are ready. */
cudaError_t lp16_cuda_mid_gather_r64(const lp16_cuda_mid_plan *plan,
                                     const double *values, double *result,
                                     cudaStream_t stream);

/* Optional one-time HOST preparation. Supply the total active rows and
 * pairs of ONE patch, across all levels, and distinct arrays (3,count).
 * Transform positions and normals into a common local frame in double
 * precision before conversion. Weights and interpolation are unchanged.
 * A patch with zero rows and zero pairs requires no buffers. */
cudaError_t lp16_cuda_mid_pack_patch_r32(int rows, int pairs, const double *sx,
                                          const double *snx, const double *tx,
                                          float *s, float *normal, float *t);

/* Same layout, stream and ownership as the FP64 calls, with all DEVICE
 * buffers in float. Use a common local frame per patch. Squared distances
 * must be finite positive normal FP32 values and weighted normals and
 * intermediate products must be representable. */
cudaError_t lp16_cuda_lap3ddlp_mid_r32(const lp16_cuda_mid_plan *plan,
                                       const float *sx, const float *snx,
                                       const float *sw, const float *p,
                                       const float *tx, const float *sigma,
                                       float *q, float *values, cudaStream_t stream);

/* SLP uses the same weighted density and layout, with kernel 1/r. */
cudaError_t lp16_cuda_lap3dslp_mid_r32(const lp16_cuda_mid_plan *plan,
                                       const float *sx,
                                       const float *sw, const float *p,
                                       const float *tx, const float *sigma,
                                       float *q, float *values, cudaStream_t stream);

/* Overwrite result(targets) in fixed source order. Empty sums give zero.
 * Requires a plan created with destination indices. Both arrays are on
 * device and must not overlap. Launch after the pair values are ready. */
cudaError_t lp16_cuda_mid_gather_r32(const lp16_cuda_mid_plan *plan,
                                     const float *values, float *result,
                                     cudaStream_t stream);

/* SLP target gradient. values(3,pairs) and result(3,targets) use global
 * axes. FP32 uses the columns of axes(3,3,patches) to undo mid packing.
 * FP64 uses global coordinates directly and ignores axes. */

/* DLP target gradient. Use the same vector gather as SLPn. FP64 ignores axes. */
cudaError_t lp16_cuda_lap3ddlpn_mid_r64(const lp16_cuda_mid_plan *plan,
    const double *sx, const double *normal, const double *axes, const double *sw, const double *p, const double *tx,
    const double *sigma, double *q, double *values, cudaStream_t stream);
cudaError_t lp16_cuda_lap3ddlpn_mid_r32(const lp16_cuda_mid_plan *plan,
    const float *sx, const float *normal, const float *axes, const float *sw, const float *p, const float *tx,
    const float *sigma, float *q, float *values, cudaStream_t stream);

cudaError_t lp16_cuda_lap3dslpn_mid_r64(const lp16_cuda_mid_plan *plan,
    const double *sx, const double *axes, const double *sw, const double *p, const double *tx,
    const double *sigma, double *q, double *values, cudaStream_t stream);
cudaError_t lp16_cuda_slpn_gather_r64(const lp16_cuda_mid_plan *plan,
    const double *values, double *result, cudaStream_t stream);

cudaError_t lp16_cuda_lap3dslpn_mid_r32(const lp16_cuda_mid_plan *plan,
    const float *sx, const float *axes, const float *sw, const float *p, const float *tx,
    const float *sigma, float *q, float *values, cudaStream_t stream);
cudaError_t lp16_cuda_slpn_gather_r32(const lp16_cuda_mid_plan *plan,
    const float *values, float *result, cudaStream_t stream);

/* Bitmask 1=Stokes SLP, 2=DLP, 4=SLP traction, 8=DLP traction (FP64). Vector density (3,136,P),
   scratch q(3,rows), output (3,pairs,popcount(mask)). Use the exact pair
   count of the plan. For traction supply pair IDs and global unit normals.
   FP32 requires the same axes as the Laplace gradient. */
cudaError_t lp16_cuda_stokes_mid_r64(const lp16_cuda_mid_plan *plan,int mask,int pairs,
    const double *sx,const double *snx,const double *axes,const double *sw,const double *interp,const double *tx,
    const int *ids,const double *tnx,const double *density,double *q,double *out,cudaStream_t stream);
/* Subtract sigma_x(3,targets) only for bit 8, after density interpolation. */
cudaError_t lp16_cuda_stokes_mid_shifted_r64(const lp16_cuda_mid_plan *plan,int mask,int pairs,
    const double *sx,const double *snx,const double *axes,const double *sw,const double *interp,const double *tx,
    const int *ids,const double *tnx,const double *density,const double *sigma_x,
    double *q,double *out,cudaStream_t stream);
cudaError_t lp16_cuda_stokes_mid_r32(const lp16_cuda_mid_plan *plan,int mask,int pairs,
    const float *sx,const float *snx,const float *axes,const float *sw,const float *interp,const float *tx,
    const int *ids,const float *tnx,const float *density,float *q,float *out,cudaStream_t stream);

#ifdef __cplusplus
}
#endif
#endif
