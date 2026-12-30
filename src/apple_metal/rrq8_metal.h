#ifndef RRQ8_METAL_H
#define RRQ8_METAL_H
#include <stdbool.h>
#include "patchgeom16/apple_metal/launch.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The local Laplace, Helmholtz and Stokes DLP, SLP, SLPn and DLPn of order 8 on
   the system's default Apple GPU, in FP32: 36 VR8 nodes a patch, six mid rules on
   the whole patch and one GL8 panel an edge. A plan has one layer. Setup and
   apply run on the GPU. The host only rounds each patch in its own frame and
   sorts the lists. Exterior limits; for the interior flip the nodes and the
   normals.

   The Laplace SLPn and DLPn are gradients at the target, the Helmholtz ones too,
   with the kernel exp(ikr)/(4 pi r). The Stokes ones are tractions, with unit
   viscosity, the Stokeslet's 1/(8 pi) and the stresslet's 3/(4 pi). */

/* Host arrays, column-major and FP64, in one global frame. P=patches>0. They
   may be released as soon as create returns. The nodes are those of the
   reference triangle (0,0), (1,0), (0,1), whose corners are the vertices in
   this order, and an edge's t is linear in it. */
typedef struct rrq8_metal_sources {
    int patches;
    const double *sx, *snx, *sw;         /* (3,36,P) twice, (36,P): VR8 nodes, unit normals, area weights */
    const double *vertices;              /* (3,3,P) */
    const double *sxbd, *dsxbd;          /* (3,8,3,P): x(t), dx/dt at the GL8 nodes of the edges v3->v1, v1->v2, v2->v3 */
    const double *ball;                  /* (4,P) center and r2 of the patch's targets, NULL for 2.5 sqrt(area)
                                            about the mean of the nodes */
    double margin;                       /* scales the distance of the rules' cuts from the patch: more is more
                                            accurate and slower, 0 for 1 */
    double zk[2];                        /* the Helmholtz wavenumber, real and imaginary part */
    const double *rts, *rps;             /* (3,10,P) dx/du and dx/dv: order 4, for steps 1 to 8, with 10 nodes above and 4
                                            on an edge. NULL for order 8 */
} rrq8_metal_sources;

typedef struct rrq8_metal_targets {
    int targets;                         /* N>0 */
    const double *xyz;                   /* (3,N), output follows this order. Lists are shorter to make if
                                            consecutive targets are close to each other */
    const int *self0, *nself;            /* (P) zero-based start and length of each patch's own nodes,
                                            both NULL if there are none */
    const double *normals;               /* (3,N) unit normals of the Stokes tractions, else NULL */
} rrq8_metal_targets;

typedef struct rrq8_metal_plan rrq8_metal_plan;

/* Zero on success, nonzero on failure. Retrieve the diagnostic on the same host
   thread before the next operation. Failed creation sets *plan to NULL.
   Serialize the uses of a plan. A plan has one fit a patch, so create fails if a
   patch is too bent for it: normals at two vertices more than 40 degrees apart,
   or a rise over the vertex plane above 0.2 of the shortest altitude. It also
   fails on a patch or a target with a NaN or an infinity. */
int rrq8_metal_create_r32(rrq8_metal_plan **plan, const rrq8_metal_sources *sources, const rrq8_metal_tables *tables,
                          const rrq8_metal_targets *targets, int layer);

/* Synchronous. Host input sigma(36,P), output u(N), or u(3,N) for SLPn and
   DLPn. Stokes has sigma(3,36,P) and u(3,N). The sum over the targets in each
   patch's ball, |x-center|^2 < r2, and its own nodes: the caller adds that of the
   patches' nodes and weights over the others. Self targets get the principal
   value, for DLPn the mean of the two one-sided values. */
int rrq8_metal_apply_r32(rrq8_metal_plan *plan, const float *sigma, float *u);
/* The same for a Helmholtz plan, with complex sigma and u as pairs of floats. */
int rrq8_metal_apply_c32(rrq8_metal_plan *plan, const float *sigma, float *u);

/* A group's inputs for the steps one by one, copied to the GPU, and the result copied back. address has the device arrays
   start(2,m), the patch of each target and its number, tx(3,m,2), high and low parts, tnx(3,m), self(m) and hself(m), the
   patches, each in its own frame, and sigma(nin,36,P), or (nin,10,P) at order 4. -1 for a patch that is degenerate or not finite, -100 for one too
   bent, as above, -4 without a GPU. */
int rrq8_metal_copy_in_r32(const rrq8_metal_sources *sources, const rrq8_metal_tables *tables, const int64_t *local_start,
                           int64_t m, const double *tx, const double *tnx, const int *self, const int *hself, int nin,
                           const double *sigma, int64_t address[7]);
/* Waits for all steps, adds the values u(nout,m) of the patches up at the targets, ids(m) from 1, and frees the device arrays.
   -100 if a step failed, -3 for u=NULL. */
int rrq8_metal_copy_out_r32(const void *u, int64_t m, const int *ids, int nout, int nt, double *pot);

/* In rrq8_copy.m: patch q in its own frame, false if it is degenerate or not finite, and whether n numbers are finite. */
bool rrq8_metal_pack(const rrq8_metal_sources *sources, const rrq8_metal_tables *tables, int q, struct patch *patch, bool *bent);
bool rrq8_metal_finite(const double *x, size_t n);

/* Pairs of a patch and a target: the six mid rules, near and self. */
void rrq8_metal_pairs(const rrq8_metal_plan *plan, long long pairs[8]);
/* Edges next to a close target whose root did not converge. They have the plain
   Gauss rule, whose error is large there. A root that is not found for an edge
   farther away does not count, as that edge takes the plain rule anyway. -1 on
   NULL. */
int rrq8_metal_root_failures(const rrq8_metal_plan *plan);
const char *rrq8_metal_last_error(void);
void rrq8_metal_destroy(rrq8_metal_plan *plan);

#ifdef __cplusplus
}
#endif
#endif
