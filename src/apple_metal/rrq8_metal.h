#ifndef RRQ8_METAL_H
#define RRQ8_METAL_H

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
enum {
    RRQ8_DLP = 0, RRQ8_SLP = 1, RRQ8_SLPN = 2, RRQ8_DLPN = 3,
    RRQ8_HELM_DLP = 4, RRQ8_HELM_SLP = 5, RRQ8_HELM_SLPN = 6, RRQ8_HELM_DLPN = 7,
    RRQ8_STO_DLP = 8, RRQ8_STO_SLP = 9, RRQ8_STO_SLPN = 10, RRQ8_STO_DLPN = 11
};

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
} rrq8_metal_sources;

/* The same for all patches, from rrq8_metal_reference_r64 in rrq8_tables.f90.
   R=654, the nodes of VR orders 8, 9, 11, 14, 18 and 21. */
typedef struct rrq8_metal_tables {
    const double *mid_interp, *mid_weights; /* (R,36) from the VR8 nodes, (R) before the Jacobian */
    const double *gl, *wgl, *leg;        /* (8), (8), (8,8) GL8 values to Legendre coefficients */
    const double *koorn_v, *koorn_u;     /* (36,36) Koornwinder polynomials at the VR8 nodes, one a column, and the inverse */
    const double *koorn_du, *koorn_dv;   /* (36,36) derivatives in the reference triangle, from and at the VR8 nodes */
    const double *edge_interp;           /* (24,36) from the VR8 nodes to the GL8 nodes of the edges, in sxbd's order */
} rrq8_metal_tables;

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
