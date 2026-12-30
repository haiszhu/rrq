// What the libraries launch their CUDA kernels with, one kernel for each step of rrq at orders 8 and 4. launch.cu has the bodies.
#ifndef PG_LAUNCH_H
#define PG_LAUNCH_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { RRQ16_NODES=136, RRQ8_NODES=36, RRQ8_FIT_NODES=55, RRQ8_LEVELS=6, RRQ8_MID_NODES=654 };
enum { RRQ4_NODES=10, RRQ4_RULES=382, RRQ4_MID_NODES=244 };      /* the nodes of all mid rules, and the most of one kernel */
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

/* The tables of order 4, from rrq4_gpu_reference_r64 in rrq4_tables.f90, in their Fortran shapes. A layer is a kernel, in the
   order of rrq4_layer in launch.cuh. */
typedef struct rrq4_cuda_tables {
    const double *mid_interp, *mid_weights;      /* (rows,15) from the nodes and bubbles to the nodes of all rules, and (rows) */
    const double *gl, *wgl, *leg;                /* (8), (8), (8,8) values to Legendre coefficients */
    const int *first, *last, *shift;             /* (6,12) a rule's nodes among those of a layer, and where they are in mid_interp */
    const double *rho_off, *rho;                 /* (6,12) the rules' ellipses, away from the surface and on it */
    const double *hermite, *foci;                /* (15,30) and (6,10) */
    const double *curvature, *cubic;             /* (10,3) and one number */
    const double *gl4, *hermite8;                /* (4), (8,8) the edges' four nodes and slopes to eight nodes */
    const double *panel, *wparam;                /* (80) nodes of the edges' levels 0 to 3, and weights */
    const double *harmonic_value;                /* (4,64) */
    const int *harmonic_index;
    const double *koorn_du, *koorn_dv;           /* (10,10) */
    const double *edge_interp, *weights;         /* (12,10), (10) */
    const double *edge_dp, *corners;             /* (12,10), (3,10) */
    int rows;
} rrq4_cuda_tables;

/* ---- Device arrays. A step gets their addresses, and starts its kernel without waiting for it. ---- */

void pg_gpu_reserve(double bytes, int64_t *address);     /* 0 without a GPU or enough memory. It stays until pg_gpu_free */
double pg_gpu_size(const void *address);                 /* its bytes, or 0 */
int *pg_gpu_status(void);                                /* on the device: a kernel adds the bits of what failed */
int pg_gpu_wait(void);                                   /* for all that was started. 0, those bits, or -1 for an error of CUDA */
void pg_gpu_free(void);                                  /* all arrays */
enum { PG_GPU_SINGULAR=1, PG_GPU_NONFINITE=2, PG_GPU_WAVES=4 };   /* a singular fit, a result, |k| times a patch's size too large */

/* ---- Order 16. The order-8 entries of the libraries pass a step on to these. batch is the struct of launch16.h. ---- */

int pg16_gpu_interpolate_r64(void *batch);
int pg16_gpu_route_r64(void *batch);
int lp16_gpu_direct_r64(void *batch);
int qa16_gpu_build_fit_r64(void *batch);
int linepot16_gpu_build_ssq_weights_r64(void *batch);
int linepot16_gpu_line3weights_uniform_refinement_r64(void *batch);
int solidangle16_gpu_evaluate_solid_angle_integral_fast_r64(void *batch);
int qa16_gpu_translate_edge_integrand_r64(void *batch);
int rrq16_gpu_density_r64(const double *zk, void *batch);
int rrq16_gpu_close_r64(void *batch);
int rrq16_cuda_copy_out_r64(void *batch, const int *ids, int nt, double *pot);

#ifdef __cplusplus
}
#endif
#endif
