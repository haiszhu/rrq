// Order 16 on the device: the addresses of a group's arrays, in one struct on the host. rrq's copy-in passes it for each of the
// arrays between the steps, so every step finds what the earlier ones left. A step reserves the arrays that it writes, because
// their sizes depend on how many targets are near. All sums are in FP64.
#pragma once
#include "launch.h"
#include <cuda_runtime.h>
#include <cstddef>

struct qa16_cuda_fused_plan;

namespace rrq16 {
constexpr int vr=136,ng=16;                    // nodes of a patch, and of an edge at the plain rule
struct Batch {
    int kernel,outputs,patches,pairs;          // the operator, its values a target, P patches and m pairs of a target and a patch
    // From copy-in: the pairs, one patch after another, start(P+1) from 0, and the patches.
    const int *start,*pself,*hself;            // (P+1), (m), (m)
    const double *tx,*tnx,*sigma;              // (3,m), (3,m), (nin,136,P)
    double *du;                                // (3,136,P), step 1 turns it so that du x dv is along snx
    double *sx,*snx,*sw,*vertices;             // (3,136,P), (3,136,P), (136,P), (3,3,P)
    const double *dv,*samples,*tangents;       // (3,136,P), twice (3,samples_nr,3,P)
    int samples_nr;                            // 16, or 464 at all levels
    // The tables. The four mid levels have R nodes in all, in groups with a ball each.
    int nodes[4],groups[4],levels,R;
    const int *group_start,*group_type;
    const double *interp,*weight,*gl,*wgl,*leg,*hi,*lo,*wparam,*refine;
    const double *polynomials,*coefficients;   // for Helmholtz, on the host: 136 at the nodes, one a column, and the inverse
    double zk[2];                              // its wavenumber
    int *summary;                              // (2): not 0 if a step failed, and the edges with a singularity swap
    // Steps 1 to 3: the finer nodes, the mid and the close pairs, and the mid sums.
    double *x,*nx,*w;                          // (3,R,P), (3,R,P), (R,P)
    int mid,close;                             // M and C, with M+C=m
    int4 *regions;                             // (4,P): first node, nodes, first pair and pairs of a level
    int *mid_ids,*close_ids,*close_start,*self;    // (M) and (C) from 0 among the m pairs, (P+1), (C)
    double *mid_tx,*mid_values,*close_tx;      // (3,M), (nout,M), (3,C)
    // Step 4: the edges in the axes of the mesh, then the frames, the edges in them and the fits.
    double *edge,*deriv,*root_sx,*coeff,*sxbd,*dsxbd,*ends,*gauge;
    double *frame,*local_edge,*local_deriv,*harmonics,*grad,*lu,*fm,*fit;      // the last is for Laplace only
    int *pivots,*fit_info;
    // Steps 5 to 8, for the close pairs.
    int *rfc,*codes,*slots;                    // (3,C), (4,C), (3,C)
    double *roots,*w1,*w3,*w5,*correction,*omega;
    double *local_tx,*cubic,*jacobian,*swap_root,*g1,*g3,*gas,*values;
    qa16_cuda_fused_plan *fused;
};

template<class T> bool reserve(T *&p,size_t count)
{
    int64_t address;
    pg_gpu_reserve(double(count)*sizeof(T),&address);
    return (p=reinterpret_cast<T*>(address));
}
inline int started() { return cudaGetLastError()==cudaSuccess ? 0:-7; }
}
