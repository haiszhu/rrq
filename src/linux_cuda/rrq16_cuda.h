#ifndef RRQ16_CUDA_H
#define RRQ16_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif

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
       v1->v2, v2->v3. Each has n,4n,8n,16n successive samples. */
    const double *sx, *snx, *sw;         /* (3,136,P) twice, area weights (136,P) */
    const double *vertices;              /* (3,3,P) */
    const double *sxbd, *dsxbd;          /* (3,q,3,P) positions and d/dt */
    const double *wparam, *interp;       /* (q), (q,n) */
    const double *gl, *wgl, *leg;        /* (n), (n), (n,n) GL to Legendre */
    const double *hi, *lo;               /* (n,n) SSQ transform, FP64 only */
} rrq16_geometry;

typedef struct rrq16_cuda_plan rrq16_cuda_plan;

/* Local DLP, SLP, SLPn or DLPn from all mapped sources, without preclassified target lists.
   Host geometry is double in both precisions. R=sum(mid_nodes), B=sum(mid_groups).
   Levels are concatenated L1..L4 within each patch, even for inactive levels.
   P, N, n and q use the same conventions as rrq16_geometry. */
typedef struct rrq16_cuda_sources {
    int patches, order, mid_nodes[4], mid_groups[4];
    const int *mid_offsets, *mid_types;  /* (B+1) cumulative 0..R, (B) 1 halves area */
    const double *sx, *snx, *sw;         /* (3,136,P) twice, (136,P) */
    const double *vertices;              /* (3,3,P) */
    const double *sxbd, *dsxbd;          /* (3,edge_nodes,3,P) x(t), dx/dt over the full edge */
    const double *mid_sx, *mid_snx;      /* (3,R,P) twice */
    const double *mid_sw, *mid_interp;   /* (R,P), four (mid_nodes[l],136) */
    const double *wparam, *interp;       /* (q), (q,n) */
    const double *gl, *wgl, *leg;        /* (n), (n), (n,n) */
    const double *hi, *lo;               /* (n,n) SSQ transform, FP64 only */
    const double *ball;                  /* optional (4,P) center and radius squared. NULL uses 1.75 sqrt(area) */
    int edge_nodes;                      /* n for base GL samples refined with interp, q or 0 for all q samples */
} rrq16_cuda_sources;

/* Generate L1..L4 from VR data during setup. In base, set mid_sx,
   mid_snx and mid_sw to NULL. Keep mid_interp and the original sampled
   boundary. du cross dv must agree with the orientation of base.snx. */
typedef struct rrq16_cuda_vr_sources {
    rrq16_cuda_sources base;
    const double *du, *dv;               /* (3,136,P) reference triangle derivatives */
    const double *mid_weights;           /* (R) shared reference weights, before Jacobian */
} rrq16_cuda_vr_sources;

typedef struct rrq16_cuda_targets {
    int targets;
    const double *xyz;                   /* (3,N), output follows this order */
    const int *self0, *nself;            /* (P) zero-based start and length per source,
                                            both NULL if there are no self targets */
} rrq16_cuda_targets;

/* One call, synchronous host buffers. sigma(136,P) and u_local(N) are distinct.
   Sums mid + near + self. A target with no local contribution receives zero. */
int rrq16_cuda_local_dlp_r64(const rrq16_cuda_sources *, const rrq16_cuda_targets *,
                            const double *sigma, double *u_local);
int rrq16_cuda_local_dlp_r32(const rrq16_cuda_sources *, const rrq16_cuda_targets *,
                            const float *sigma, float *u_local);

/* Reuse the GPU setup with apply or apply_device below. The private routes
   are for gathered output only. Host geometry can be released after setup. */
int rrq16_cuda_create_local_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *, const rrq16_cuda_targets *);
int rrq16_cuda_create_local_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *, const rrq16_cuda_targets *);

/* Same precision, output, error and plan lifetime rules as the mapped calls. */
int rrq16_cuda_vr_dlp_r64(const rrq16_cuda_vr_sources *, const rrq16_cuda_targets *,
                         const double *sigma, double *u_local);
int rrq16_cuda_vr_dlp_r32(const rrq16_cuda_vr_sources *, const rrq16_cuda_targets *,
                         const float *sigma, float *u_local);
int rrq16_cuda_create_vr_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *, const rrq16_cuda_targets *);
int rrq16_cuda_create_vr_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *, const rrq16_cuda_targets *);

/* Scalar Laplace SLP. Same mapped/VR geometry and plan lifetime as DLP.
   The operator is fixed on creation. Reuse apply, apply_device and destroy. */
int rrq16_cuda_create_local_slp_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_local_slp_r64(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const double *s, double *u);
int rrq16_cuda_create_local_slp_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_local_slp_r32(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const float *s, float *u);
int rrq16_cuda_create_vr_slp_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_vr_slp_r64(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const double *s, double *u);
int rrq16_cuda_create_vr_slp_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_vr_slp_r32(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const float *s, float *u);

/* SLPn is the global target gradient of SLP. u(3,N) has three adjacent
   components per target. Self targets get the principal value. */
int rrq16_cuda_create_local_slpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_local_slpn_r64(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const double *s, double *u);
int rrq16_cuda_create_local_slpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_local_slpn_r32(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const float *s, float *u);
int rrq16_cuda_create_vr_slpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_vr_slpn_r64(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const double *s, double *u);
int rrq16_cuda_create_vr_slpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_vr_slpn_r32(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const float *s, float *u);
/* DLPn is the global target gradient of DLP. u(3,N) has three adjacent
   components per target. Self targets get the mean of the traces. */
int rrq16_cuda_create_local_dlpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_local_dlpn_r64(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const double *s, double *u);
int rrq16_cuda_create_local_dlpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_local_dlpn_r32(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const float *s, float *u);
int rrq16_cuda_create_vr_dlpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_vr_dlpn_r64(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const double *s, double *u);
int rrq16_cuda_create_vr_dlpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b);
int rrq16_cuda_vr_dlpn_r32(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const float *s, float *u);

/* Zero on success, nonzero on failure. Retrieve the diagnostic on the same
   host thread before the next operation. Failed creation sets *out to NULL.
   The plan owns reusable scratch on the current GPU. Serialize uses and
   finish device work before changing streams, using apply or destroying it. */
int rrq16_cuda_create_r64(rrq16_cuda_plan **out, const rrq16_geometry *geometry);
int rrq16_cuda_create_r32(rrq16_cuda_plan **out, const rrq16_geometry *geometry);
const char *rrq16_cuda_last_error(void);
int rrq16_cuda_fallback_edges(const rrq16_cuda_plan *plan); /* -1 on NULL */
void rrq16_cuda_destroy(rrq16_cuda_plan *plan);

/* Stokes SLP velocity, DLP velocity and both tractions in global axes.
   Select one or more bits for one vector density. Pass host unit normals
   tnx(3,N) for traction. The existing apply and apply_device functions
   accept sigma(3,136,P) and u(3,N,popcount(mask)), S, D, Sn, Dn in bit order.
   Dn requires FP64 and both normals. Ordinary apply uses no density shift.

   Both precisions use all 136 VR16 nodes per patch. For close interactions,
   r64 uses the full quaternion LU solve. Experimental r32 uses a fixed QR
   least-squares fit with 36 coefficients through harmonic degree 8. On
   level-4 edges with nonreal roots both project the cubic term separately,
   for the fits and the extra edge term. Use r64 for densities with significant high-frequency content
   within a patch. The r32 fit discards higher modes. */
enum { RRQ16_STOKES_SLP=1, RRQ16_STOKES_DLP=2, RRQ16_STOKES_SLPN=4, RRQ16_STOKES_DLPN=8 };
int rrq16_cuda_create_vr_stokes_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask);
int rrq16_cuda_create_vr_stokes_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask);
int rrq16_cuda_create_local_stokes_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask);
int rrq16_cuda_create_local_stokes_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask);

/* One Helmholtz layer in FP64, with kernel exp(ikr)/(4 pi r) and any finite
   complex zk=(real,imaginary). Densities and potentials are (real,imaginary)
   pairs: sigma(2,136,P), and u(2,N) for DLP and SLP or u(2,3,N) for the global
   gradients SLPn and DLPn. The plan stores the Laplace weights of the 136 nodes
   for each close pair, 1.1 kB for DLP and SLP, 3.3 kB for SLPn and 4.4 kB for
   DLPn. They hold for all densities, so later applies skip the fit. Setup reads
   two HOST tables: values(136,136) of a polynomial basis at the nodes, one
   polynomial per column, and coefficients(136,136), its inverse. */
enum { RRQ16_HELMHOLTZ_DLP=1, RRQ16_HELMHOLTZ_SLP, RRQ16_HELMHOLTZ_SLPN, RRQ16_HELMHOLTZ_DLPN };
int rrq16_cuda_create_vr_helmholtz_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a,
    const rrq16_cuda_targets *b, int layer, const double *zk,
    const double *values, const double *coefficients);

/* Synchronous host apply. For Laplace pass sigma(136,P) and u(N) for
   DLP/SLP or u(3,N) for SLPn/DLPn. For Stokes and Helmholtz use the shapes above. */
int rrq16_cuda_apply_r64(rrq16_cuda_plan *plan, const double *sigma, double *u);
/* Only for Stokes plans including Dn. Subtract sigma_x(3,N) in Dn alone.
   Use the same shift for any separate far contribution. The device variant
   takes device pointers and enqueues the work on the given stream. */
int rrq16_cuda_apply_shifted_r64(rrq16_cuda_plan *plan, const double *sigma,
    const double *sigma_x, double *u);
int rrq16_cuda_apply_shifted_device_r64(rrq16_cuda_plan *plan, const double *sigma,
    const double *sigma_x, double *u, void *stream);
int rrq16_cuda_apply_r32(rrq16_cuda_plan *plan, const float *sigma, float *u);

/* For create_r64/r32 only. Synchronous host pair output in input ID order.
   Provide sum(mid_counts) mid values and offsets[patches] close values.
   Buffers must be disjoint. Only an empty list may use a NULL output.
   Keep the input IDs and offsets for accumulation across source batches. */
int rrq16_cuda_apply_pairs_r64(rrq16_cuda_plan *plan, const double *sigma, double *mid, double *close);
int rrq16_cuda_apply_pairs_r32(rrq16_cuda_plan *plan, const float *sigma, float *mid, float *close);

/* Asynchronous. Distinct device arrays, same layout. stream is cudaStream_t
   or NULL. Check stream synchronization for deferred CUDA errors. */
int rrq16_cuda_apply_device_r64(rrq16_cuda_plan *plan, const double *sigma, double *u, void *stream);
int rrq16_cuda_apply_device_r32(rrq16_cuda_plan *plan, const float *sigma, float *u, void *stream);

#ifdef __cplusplus
}
#endif
#endif
