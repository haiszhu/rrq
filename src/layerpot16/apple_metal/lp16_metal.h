#ifndef LP16_METAL_H
#define LP16_METAL_H

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The interface of src/linux_cuda/lp16_cuda.h for Apple GPUs. A device array
 * is a shared-storage MTLBuffer and a stream is an MTLCommandBuffer.
 * Every call returns 0, 1 for an invalid argument, or 2 when the device
 * cannot compile the kernels or allocate. */

/* Host handle, bound to one device. A plan owns only routing data and can be
 * reused with new buffers and independent command buffers. */
typedef struct lp16_metal_mid_plan lp16_metal_mid_plan;

/* Blocking setup; it compiles the kernels. All inputs here are HOST arrays.
 * In Fortran order:
 *   nodes(4)          rule sizes for L1..L4
 *   counts(4,patches) number of mid targets for each level and patch
 * Pack pairs by patch, then level, then target within the level.
 * If targets > 0, ids(sum(counts)) contains zero-based destination indices
 * for the optional stable gather. Use targets=0, ids=NULL for pairs only.
 * Counts, total source rows and total pairs must fit in a signed int.
 * The plan copies the layout. Host arrays may be released after setup.
 * A zero-patch or all-empty batch accepts nil geometry and density. */
int lp16_metal_mid_create(lp16_metal_mid_plan **plan, id<MTLDevice> device, int patches,
                          const int *nodes, const int *counts, int targets, const int *ids);

/* For geometry rows of all four levels of every patch, one patch after another, whether a level has targets or not. */
int lp16_metal_mid_all_rows(lp16_metal_mid_plan *plan);

/* Finish outstanding uses before destroying the plan. NULL is accepted. */
int lp16_metal_mid_destroy(lp16_metal_mid_plan *plan);

/* Optional one-time HOST preparation for the pair calls. Supply the total
 * active rows and pairs of ONE patch, across all levels; the outputs are
 * float pairs, (6,count). Positions are centred on the patch's sources in
 * double precision before they are split, so the 48 bits describe offsets
 * relative to the patch center.
 * A patch with zero rows and zero pairs requires no buffers. normal may be
 * NULL when the SLP alone takes the patch. */
int lp16_metal_mid_pack_patch_r64(int rows, int pairs, const double *sx, const double *snx,
                                  const double *tx, float *s, float *normal, float *t);

/* Laplace DLP in float pairs. Metal has no double: every FP64 value x is two
 * floats, high = (float)x then low = (float)(x - high), about 48 bits.
 * Concatenate p_l(nodes(l),136) for the four levels, column-major.
 * For each nonempty (patch,level) append nodes(l) geometry rows to
 * sx(3,rows), snx(3,rows), sw(rows). Empty levels consume no rows.
 * tx(3,pairs) and values(pairs) use the packed pair order above.
 * sigma(136,patches) contains the VR densities. Provide scratch q(rows).
 * Use distinct input, scratch and output storage. Each target and its
 * source nodes must be in the same frame and separated (mid field); a
 * frame centred on the patch keeps the most bits.
 * Encodes one compute pass into commands and returns. Commit and wait
 * before host reads. No allocation or waiting during evaluation. */
int lp16_metal_lap3ddlp_mid_r64(const lp16_metal_mid_plan *plan,
                                id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values,
                                id<MTLCommandBuffer> commands);

/* SLP uses the same weighted density and layout, with kernel 1/r. */
int lp16_metal_lap3dslp_mid_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands);

/* Overwrite result(targets) in fixed source order. Empty sums give zero.
 * Requires a plan created with destination indices. The buffers must not
 * overlap. Encode after the pass that writes the pair values. */
int lp16_metal_mid_gather_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> values,
                              id<MTLBuffer> result, id<MTLCommandBuffer> commands);

/* Optional one-time HOST preparation. Supply the total active rows and
 * pairs of ONE patch, across all levels, and distinct arrays (3,count).
 * Transform positions and normals into a common local frame in double
 * precision before conversion. Weights and interpolation are unchanged.
 * A patch with zero rows and zero pairs requires no buffers. normal may be
 * NULL when the SLP or SLPn alone takes the patch; snx still sets the frame:
 * its origin is the mean source and its third axis n the unit sum of snx
 * (the z axis for a zero sum), its first n x e normalised, with e the x axis
 * when |n_x| < 0.7 and the y axis otherwise, and its second n x the first. */
int lp16_metal_mid_pack_patch_r32(int rows, int pairs, const double *sx, const double *snx,
                                  const double *tx, float *s, float *normal, float *t);

/* Same layout and ownership as the pair calls, with all buffers in float.
 * Use a common local frame per patch. Squared distances
 * must be finite positive normal FP32 values and weighted normals and
 * intermediate products must be representable. */
int lp16_metal_lap3ddlp_mid_r32(const lp16_metal_mid_plan *plan,
                                id<MTLBuffer> sx, id<MTLBuffer> snx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values,
                                id<MTLCommandBuffer> commands);

int lp16_metal_lap3dslp_mid_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> sw,
                                id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands);

int lp16_metal_mid_gather_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> values,
                              id<MTLBuffer> result, id<MTLCommandBuffer> commands);

/* SLP target gradient. values(3,pairs) and result(3,targets) use global
 * axes. FP32 uses the columns of axes(3,3,patches), the three axes of each
 * patch's packing frame in turn, to undo mid packing. The pair call's frames
 * keep the global axes and it ignores axes, which may be nil. */
int lp16_metal_lap3dslpn_mid_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> axes,
                                 id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                 id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands);

int lp16_metal_slpn_gather_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> values, id<MTLBuffer> result,
                               id<MTLCommandBuffer> commands);

int lp16_metal_lap3dslpn_mid_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> axes,
                                 id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx, id<MTLBuffer> sigma,
                                 id<MTLBuffer> q, id<MTLBuffer> values, id<MTLCommandBuffer> commands);

int lp16_metal_slpn_gather_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> values, id<MTLBuffer> result,
                               id<MTLCommandBuffer> commands);

/* DLP target gradient: the DLP's sources and normals, SLPn's values, axes
 * and gather. The pair call ignores axes, which may be nil. */
int lp16_metal_lap3ddlpn_mid_r64(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> snx,
                                 id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx,
                                 id<MTLBuffer> sigma, id<MTLBuffer> q, id<MTLBuffer> values,
                                 id<MTLCommandBuffer> commands);

int lp16_metal_lap3ddlpn_mid_r32(const lp16_metal_mid_plan *plan, id<MTLBuffer> sx, id<MTLBuffer> snx,
                                 id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> p, id<MTLBuffer> tx,
                                 id<MTLBuffer> sigma, id<MTLBuffer> q, id<MTLBuffer> values,
                                 id<MTLCommandBuffer> commands);

/* Stokes, as lp16_cuda_stokes_mid_r64 and _r32. The mask selects the single
 * layer's velocity (1), the double layer's velocity (2), the single layer's
 * traction (4) and, for _r64 only, the double layer's traction (8).
 * density(3,136,patches) and the scratch q(3,rows) are vectors in global axes,
 * and out(3,pairs,fields) holds the mask's fields in bit order, in global
 * axes. pairs is the plan's pair count. Bits 2 and 8 read the sources' unit
 * normals snx. Bits 4 and 8 read the pair's target, ids(pairs) as the plan was
 * given them, in an int buffer, and tnx(3,targets), the targets' unit normals
 * in global axes. FP32 takes sx, snx and tx in the patches'
 * packing frames and uses axes(3,3,patches) as the Laplace gradients do; the
 * pair call ignores axes, which may be nil. Buffers a mask does not use may
 * be nil. The kernels of a mask are compiled at its first call. */
int lp16_metal_stokes_mid_r64(const lp16_metal_mid_plan *plan, int mask, int pairs, id<MTLBuffer> sx,
                              id<MTLBuffer> snx, id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> interp,
                              id<MTLBuffer> tx, id<MTLBuffer> ids, id<MTLBuffer> tnx, id<MTLBuffer> density,
                              id<MTLBuffer> q, id<MTLBuffer> out, id<MTLCommandBuffer> commands);

int lp16_metal_stokes_mid_r32(const lp16_metal_mid_plan *plan, int mask, int pairs, id<MTLBuffer> sx,
                              id<MTLBuffer> snx, id<MTLBuffer> axes, id<MTLBuffer> sw, id<MTLBuffer> interp,
                              id<MTLBuffer> tx, id<MTLBuffer> ids, id<MTLBuffer> tnx, id<MTLBuffer> density,
                              id<MTLBuffer> q, id<MTLBuffer> out, id<MTLCommandBuffer> commands);

/* The vector gather of each field of the mask: values(3,pairs,fields) to
 * result(3,targets,fields). CUDA passes the vector gather each page by its
 * address; a buffer has none, so these two calls stand for that. */
int lp16_metal_stokes_gather_r64(const lp16_metal_mid_plan *plan, int mask, id<MTLBuffer> values,
                                 id<MTLBuffer> result, id<MTLCommandBuffer> commands);

int lp16_metal_stokes_gather_r32(const lp16_metal_mid_plan *plan, int mask, id<MTLBuffer> values,
                                 id<MTLBuffer> result, id<MTLCommandBuffer> commands);

/* Helmholtz in float pairs, kernel e^(ikr)/(4 pi r) with complex k, for one of
 * the four layers. The geometry is the Laplace pair calls'; the DLP and DLPn
 * read the sources' unit normals snx, which may be nil for the other two.
 * density(2,136,patches) holds real and imaginary parts, q(2,rows) is its
 * scratch, and values(2,pairs), or values(2,3,pairs) for the two gradients,
 * are in global axes. The gather overwrites result(2,targets) or
 * result(2,3,targets). The kernels of a layer are compiled at its first call. */
enum { LP16_HELMHOLTZ_DLP = 0, LP16_HELMHOLTZ_SLP = 1, LP16_HELMHOLTZ_SLPN = 2, LP16_HELMHOLTZ_DLPN = 3 };
int lp16_metal_helmholtz_mid_r64(const lp16_metal_mid_plan *plan, int layer, const double k[2], id<MTLBuffer> sx,
                                 id<MTLBuffer> snx, id<MTLBuffer> sw, id<MTLBuffer> interp, id<MTLBuffer> tx,
                                 id<MTLBuffer> density, id<MTLBuffer> q, id<MTLBuffer> values,
                                 id<MTLCommandBuffer> commands);

int lp16_metal_helmholtz_gather_r64(const lp16_metal_mid_plan *plan, int layer, id<MTLBuffer> values,
                                    id<MTLBuffer> result, id<MTLCommandBuffer> commands);

#ifdef __cplusplus
}
#endif
#endif
