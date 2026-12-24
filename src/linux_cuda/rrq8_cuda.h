#ifndef RRQ8_CUDA_H
#define RRQ8_CUDA_H

#ifdef __cplusplus
extern "C" {
#endif

/* The order-8 layers of rrq8_mod on the GPU: 36 VR8 nodes per patch, GL8 edges
   and a quaternion fit of degree 9. All arrays are column-major HOST arrays in
   double. P=patches>0, N=targets>0. */
enum { RRQ8_NODES=36, RRQ8_FIT_NODES=55, RRQ8_LEVELS=6, RRQ8_MID_NODES=654 };
/* The operators have the numbers of rrq8_mod. There is no Laplace DLPnn (5). */
enum { RRQ8_LAP_DLP=1, RRQ8_LAP_SLPN, RRQ8_LAP_SLP, RRQ8_LAP_DLPN,
       RRQ8_HELM_DLP=6, RRQ8_HELM_SLP, RRQ8_HELM_SLPN, RRQ8_HELM_DLPN,
       RRQ8_STO_DLP, RRQ8_STO_SLP, RRQ8_STO_SLPN, RRQ8_STO_DLPN };

/* Reference tables, from rrq8_cuda_tables_r64 in rrq8_cuda.f90. The comments
   give the Fortran shapes, reversed in C. */
typedef struct rrq8_cuda_tables {
    double gl[8], wgl[8], bary[8];       /* GL8 nodes, weights and barycentric weights */
    double legendre[8][8];               /* (8,8) GL values to Legendre coefficients */
    double swap[8][8];                   /* (8,8) moments of powers to GL weights */
    double koorn_u[36][36], koorn_v[36][36];  /* VR8 values to Koornwinder coefficients and back */
    double corners[36][3];               /* (3,36) VR8 values to vertices */
    double edge_p[36][24], edge_dp[36][24];   /* (24,36) to the edges 3->1, 1->2, 2->3 and d/dt */
    double fit_interp[36][55];           /* (55,36) VR8 values to the VR10 nodes of the fit */
    double fit_modes[36][55];            /* (55,36) Koornwinder polynomials there */
    double mid_p[36][654], mid_w[654];   /* (654,36) VR8 values to the mid rules, and their weights */
    int mid_nodes[6];                    /* nodes of the rules, the first is VR8 */
    double beside[9][6], over[9][6];     /* class limits by columns of the 9 kernel groups */
    double surface[2][6], on_surface;
} rrq8_cuda_tables;

typedef struct rrq8_cuda_sources {
    int patches;
    const double *sx, *snx;              /* (3,36,P), of the normals only the side counts */
    const double *du, *dv;               /* (3,36,P) derivatives on the reference triangle */
    const double *vertices;              /* optional (3,3,P) */
    const double *edge, *deriv;          /* optional (3,8,3,P) x(t) and dx/dt of the edges 3->1, 1->2, 2->3.
                                            Without them the edges come from sx, for 32 bytes less per node */
    const double *ball;                  /* optional (4,P) center and radius squared of the targets that are
                                            local to a patch. NULL uses 2.5 sqrt(area) about the mean node */
} rrq8_cuda_sources;

typedef struct rrq8_cuda_targets {
    int targets;
    const double *xyz, *normals;         /* (3,N), unit normals for the Stokes tractions only. If xyz is the
                                            sx of the sources and N=36 P, the plan keeps one copy */
    const int *self0, *nself;            /* (P) zero-based start and length of the targets on each patch,
                                            both NULL if there are none */
} rrq8_cuda_targets;

typedef struct rrq8_cuda_plan rrq8_cuda_plan;

/* One layer for these patches and targets. zk is (real,imaginary) for the
   Helmholtz kernels, else NULL. The bits are 32 or 64:
     apply_bits  densities, mid nodes, direct sums, stored weights and potentials,
     close_bits  the fit and the edge integrals of the near and self pairs.
   Class limits, frames and edge polynomials always use FP64. FP32 close pairs are
   wrong on curved patches. Use 64 with an FP32 apply, which is mixed precision.
   The plan keeps the geometry and a list of the targets by cell, and nothing for a
   pair. Host arrays can be released after the call.
   rrq8_mod cuts a patch that is too bent or stretched into pieces. This plan
   does not, and create fails for a mesh with such a patch.
   Zero on success. A failure sets *out to NULL and rrq8_cuda_last_error tells why
   on the same host thread. Serialize the uses of a plan. */
int rrq8_cuda_create(rrq8_cuda_plan **out, const rrq8_cuda_tables *tables, const rrq8_cuda_sources *sources,
                     const rrq8_cuda_targets *targets, int kernel, const double *zk, int close_bits, int apply_bits);

/* Optional, as rrq_store_matrix_r64. Keeps the pairs and 36 weights per component of
   each near and self pair, and every later apply multiplies by them. The mid pairs
   stay direct sums. A failure, such as too little memory, leaves the plan as it was. */
int rrq8_cuda_store_matrix(rrq8_cuda_plan *plan);

/* The whole matrix of the local part, on the host, as rrq_matrix_r64. Patch p has the
   m=start[p+1]-start[p] targets target[start[p]...], from 0 and in order, and the block
   (nout*m,nin*36) by columns from A[nout*nin*36*start[p]], components fastest. For
   Helmholtz each entry is (real,imaginary), so all offsets in A double.
   With NULL for target and A it only fills start(P+1). */
int rrq8_cuda_matrix_r32(rrq8_cuda_plan *plan, long long *start, int *target, float *A);
int rrq8_cuda_matrix_r64(rrq8_cuda_plan *plan, long long *start, int *target, double *A);

/* The local part of the potential, zero for a target that is local to no patch.
   Laplace: sigma(36,P), u(N) or for SLPn and DLPn u(3,N). Helmholtz: the same with
   (real,imaginary) pairs first. Stokes: sigma(3,36,P), u(3,N).
   The precision must be the apply_bits of the plan. Without a stored matrix an apply
   finds the pairs, fits the density of each patch and keeps nothing. It adds the pairs
   in no fixed order, so the last digits can change from one apply to the next.
   apply takes host arrays. apply_device takes device arrays and a cudaStream_t or
   NULL, and with a stored matrix it returns before the work is done. */
int rrq8_cuda_apply_r32(rrq8_cuda_plan *plan, const float *sigma, float *u);
int rrq8_cuda_apply_r64(rrq8_cuda_plan *plan, const double *sigma, double *u);
int rrq8_cuda_apply_device_r32(rrq8_cuda_plan *plan, const float *sigma, float *u, void *stream);
int rrq8_cuda_apply_device_r64(rrq8_cuda_plan *plan, const double *sigma, double *u, void *stream);

/* pairs and root_failures come from the last search for pairs, so they are 0 before the
   first apply or matrix. */
typedef struct rrq8_cuda_info {
    long long pairs[8];                  /* pairs of a patch and a target in the six rules, near and self */
    long long root_failures;             /* edges of close pairs without a root, on the plain rule */
    long long bytes;                     /* device memory the plan keeps */
} rrq8_cuda_info;
int rrq8_cuda_query(const rrq8_cuda_plan *plan, rrq8_cuda_info *info);
const char *rrq8_cuda_last_error(void);
void rrq8_cuda_destroy(rrq8_cuda_plan *plan);

#ifdef __cplusplus
}
#endif
#endif
