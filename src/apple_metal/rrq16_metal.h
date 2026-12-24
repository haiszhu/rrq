#ifndef RRQ16_METAL_H
#define RRQ16_METAL_H

#ifdef __cplusplus
extern "C" {
#endif

/* The local scalar Laplace DLP, SLP, SLPn and DLPn and the local Stokes layers
   of src/linux_cuda/rrq16_cuda.h, and the local Helmholtz DLP, SLP, SLPn and
   DLPn, on the system's default Apple GPU:
   rrq16_geometry and the calls on it, with the same arrays, in the two
   precisions of the CUDA plan. Metal has no double. In
   the _r64 plan a value travels as two floats, about 48 bits, and a position
   as three, the FP64 value exactly, in a frame centred on its source patch.
   The _r32 plan is FP32 throughout, as on CUDA, from the same host arrays
   rounded in that frame. */

/* Blocking setup from HOST arrays. All shapes are column-major. P=patches>0,
   N=targets>0, n=order (16 or 24), q=29*n. Use global Cartesian coordinates
   in a common frame. Storage may be released as soon as create returns.
   Supply the stated extents. All IDs, counts and offsets are zero-based int32. */
typedef struct rrq16_geometry {
    int patches, targets, order;
    int mid_nodes[4];                    /* L1..L4 rule sizes */
    const int *mid_counts;               /* (4,P), M=sum(mid_counts) */
    const int *mid_ids;                  /* (M), patch then level */
    const int *offsets;                  /* (P+1), offsets[0]=0, m=offsets[P] */
    const int *close_ids, *self;         /* (m), patch order, self=0 or 1 */
    const double *targets_xyz;           /* (3,N) */

    /* When M>0, append mid_nodes[l] rows for each active (patch,l) only.
       Concatenate all four interpolation tables, including inactive levels. */
    const double *mid_sx, *mid_snx;      /* (3,rows), positions and unit normals */
    const double *mid_sw, *mid_interp;   /* (rows), four (mid_nodes[l],136) */

    /* When m>0, supply geometry for all P patches. Traverse edges v3->v1,
       v1->v2, v2->v3. Each has n,4n,8n,16n successive samples, or the first
       n only, see edge_nodes. */
    const double *sx, *snx, *sw;         /* (3,136,P) twice, area weights (136,P) */
    const double *vertices;              /* (3,3,P) */
    const double *sxbd, *dsxbd;          /* (3,q,3,P) positions and d/dt */
    const double *wparam, *interp;       /* (q), (q,n) */
    const double *gl, *wgl, *leg;        /* (n), (n), (n,n) GL to Legendre */
    const double *hi, *lo;               /* (n,n) SSQ transform, not read here */
    int edge_nodes;                      /* samples per edge in sxbd and dsxbd: q, or n and the plan interpolates
                                            the rest with interp as the CPU does. 0 for q */
} rrq16_geometry;

typedef struct rrq16_metal_plan rrq16_metal_plan;

/* Local DLP or SLP from all mapped sources, without preclassified target lists:
   rrq16_cuda_sources, rrq16_cuda_vr_sources and rrq16_cuda_targets of
   src/linux_cuda/rrq16_cuda.h, field for field. Host geometry is double in
   both precisions. R=sum(mid_nodes), B=sum(mid_groups). Levels are
   concatenated L1..L4 within each patch, even for inactive levels. P, N, n
   and q use the same conventions as rrq16_geometry. */
typedef struct rrq16_metal_sources {
    int patches, order, mid_nodes[4], mid_groups[4];
    const int *mid_offsets, *mid_types;  /* (B+1) cumulative 0..R, (B) 1 halves area */
    const double *sx, *snx, *sw;         /* (3,136,P) twice, (136,P) */
    const double *vertices;              /* (3,3,P) */
    const double *sxbd, *dsxbd;          /* (3,q,3,P), or (3,n,3,P): x(t), dx/dt, -1 <= t <= 1 */
    const double *mid_sx, *mid_snx;      /* (3,R,P) twice */
    const double *mid_sw, *mid_interp;   /* (R,P), four (mid_nodes[l],136) */
    const double *wparam, *interp;       /* (q), (q,n) */
    const double *gl, *wgl, *leg;        /* (n), (n), (n,n) */
    const double *hi, *lo;               /* (n,n) SSQ transform, not read here */
    const double *ball;                  /* (4,P) center and r2 of the local ball, NULL for 1.75 sqrt(area) */
    int edge_nodes;                      /* as in rrq16_geometry */
} rrq16_metal_sources;

/* Generate L1..L4 from VR data during setup. In base, set mid_sx,
   mid_snx and mid_sw to NULL. Keep mid_interp and the original sampled
   boundary. du cross dv must agree with the orientation of base.snx. */
typedef struct rrq16_metal_vr_sources {
    rrq16_metal_sources base;
    const double *du, *dv;               /* (3,136,P) reference triangle derivatives */
    const double *mid_weights;           /* (R) shared reference weights, before Jacobian */
} rrq16_metal_vr_sources;

typedef struct rrq16_metal_targets {
    int targets;
    const double *xyz;                   /* (3,N), output follows this order */
    const int *self0, *nself;            /* (P) zero-based start and length per source,
                                            both NULL if there are no self targets */
} rrq16_metal_targets;

/* Zero on success, nonzero on failure. Retrieve the diagnostic on the same
   host thread before the next operation. Failed creation sets *out to NULL.
   The plan owns reusable scratch on the GPU. Serialize its uses. */
int rrq16_metal_create_r64(rrq16_metal_plan **out, const rrq16_geometry *geometry);
int rrq16_metal_create_r32(rrq16_metal_plan **out, const rrq16_geometry *geometry);

/* The same plan from sources and targets. The targets are classified and
   the L1..L4 rules of a VR source generated on the host, by patchgeom16's
   reference routines; the CUDA plan does both on the device. Use apply
   below; apply_pairs is for create_r64/r32 only. */
int rrq16_metal_create_local_r64(rrq16_metal_plan **out, const rrq16_metal_sources *, const rrq16_metal_targets *);
int rrq16_metal_create_local_r32(rrq16_metal_plan **out, const rrq16_metal_sources *, const rrq16_metal_targets *);
int rrq16_metal_create_vr_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *, const rrq16_metal_targets *);
int rrq16_metal_create_vr_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *, const rrq16_metal_targets *);

/* Scalar Laplace SLP. Same mapped/VR geometry and plan lifetime as DLP.
   The operator is fixed on creation. Reuse apply and destroy. */
int rrq16_metal_create_local_slp_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_local_slp_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_vr_slp_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_vr_slp_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b);

/* SLPn, the SLP's target gradient: three global components a target. Same
   mapped/VR geometry and plan lifetime as DLP. */
int rrq16_metal_create_local_slpn_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_local_slpn_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_vr_slpn_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_vr_slpn_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b);

/* DLPn, the DLP's target gradient: three global components a target. Same
   mapped/VR geometry and plan lifetime as DLP. Self targets get the mean of
   the two one-sided gradients. A level-4 edge closer to its target than about
   3e-10 of the edge's parameter fails setup: its fifth-power weights leave the
   float range. */
int rrq16_metal_create_local_dlpn_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_local_dlpn_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_vr_dlpn_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b);
int rrq16_metal_create_vr_dlpn_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a, const rrq16_metal_targets *b);

/* Stokes SLP velocity, DLP velocity, SLP traction and DLP traction in global
   axes, as rrq16_cuda_create_vr_stokes_r64 and its three siblings. mask is the
   sum of the fields wanted. Supply the targets' unit normals tnx(3,N) for a
   traction; without one tnx may be NULL. apply takes sigma(3,136,P) and
   returns u(3,N,popcount(mask)), S, D, Sn, Dn in bit order. The DLP traction
   needs an _r64 plan: _r32 refuses it. The projections of
   the close pairs run over all the pairs at once, where CUDA bounds them by
   a window: the plan holds four fields an edge node and pair, and four
   times that when S and Sn go together. FP32 is as accurate as CUDA's
   FP32, which is too little for D and Sn; use the _r64 plan for accuracy. */
enum { RRQ16_STOKES_SLP = 1, RRQ16_STOKES_DLP = 2, RRQ16_STOKES_SLPN = 4, RRQ16_STOKES_DLPN = 8 };
int rrq16_metal_create_vr_stokes_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                     const rrq16_metal_targets *b, const double *tnx, int mask);
int rrq16_metal_create_vr_stokes_r32(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                     const rrq16_metal_targets *b, const double *tnx, int mask);
int rrq16_metal_create_local_stokes_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                        const rrq16_metal_targets *b, const double *tnx, int mask);
int rrq16_metal_create_local_stokes_r32(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                        const rrq16_metal_targets *b, const double *tnx, int mask);

/* Helmholtz DLP, SLP and their target gradients, kernel e^(ikr)/(4 pi r) with
   the complex wave number k = k[0] + i k[1], in pairs only. apply takes
   sigma(2,136,P) and returns u(2,N), or u(2,3,N) for the two gradients: real
   and imaginary parts, a Fortran complex array's layout. The plan keeps the
   matrix of the close pairs, 2.2 KB a pair, or 6.5 KB for a gradient. Setup
   fits each patch to the 136 densities koorn_v(136,136), the Koornwinder
   polynomials at the VR nodes, one a column. koorn_u is its inverse. */
enum { RRQ16_HELMHOLTZ_DLP = 0, RRQ16_HELMHOLTZ_SLP = 1, RRQ16_HELMHOLTZ_SLPN = 2, RRQ16_HELMHOLTZ_DLPN = 3 };
int rrq16_metal_create_vr_helmholtz_r64(rrq16_metal_plan **out, const rrq16_metal_vr_sources *a,
                                        const rrq16_metal_targets *b, int layer, const double k[2],
                                        const double *koorn_v, const double *koorn_u);
int rrq16_metal_create_local_helmholtz_r64(rrq16_metal_plan **out, const rrq16_metal_sources *a,
                                           const rrq16_metal_targets *b, int layer, const double k[2],
                                           const double *koorn_v, const double *koorn_u);
const char *rrq16_metal_last_error(void);
int rrq16_metal_fallback_edges(const rrq16_metal_plan *plan); /* -1 on NULL */
void rrq16_metal_destroy(rrq16_metal_plan *plan);

/* Synchronous. Host input sigma(136,P), output u(N), or u(3,N) for SLPn and DLPn.
   For Stokes and Helmholtz use the shapes above.
   Uses the operator selected at setup, its local part only: mid + near +
   self. A target with no local contribution receives zero. Every
   pass, the sums and the gathers onto the targets included, runs on the GPU
   in one command buffer. A plan takes the calls of its own precision only. */
int rrq16_metal_apply_r64(rrq16_metal_plan *plan, const double *sigma, double *u);
int rrq16_metal_apply_r32(rrq16_metal_plan *plan, const float *sigma, float *u);

/* For create_r64/r32 only. Synchronous host pair output in input ID order.
   Provide sum(mid_counts) mid values and offsets[patches] close values.
   Buffers must be disjoint. Only an empty list may use a NULL output. */
int rrq16_metal_apply_pairs_r64(rrq16_metal_plan *plan, const double *sigma, double *mid, double *close);
int rrq16_metal_apply_pairs_r32(rrq16_metal_plan *plan, const float *sigma, float *mid, float *close);

#ifdef __cplusplus
}
#endif
#endif
