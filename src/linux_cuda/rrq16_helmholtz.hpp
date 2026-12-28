#pragma once
#include "rrq16_cuda.hpp"

namespace rrq16::detail {
// FP64 Helmholtz layers with kernel exp(ikr)/(4 pi r), for any finite complex k.
// Each close kernel is its Laplace kernel times a smooth factor of kr, plus a
// smooth remainder (src/layerpot16/helm3d_close.f90). The factor changes with
// the source node, so setup stores the Laplace weights of the 136 VR nodes for
// each close pair. They do not depend on k or on the density.
//
// The weights come from the fits of 136 orthogonal polynomials, as on the CPU.
// The fits of unit densities are so large that a smooth density loses eight digits.
//
// Borrowed device arrays. The first group lasts as long as the plan. Setup
// and close read the rest, and a plan releases it after setup.
struct HelmholtzClose {
    int patches,n,m;
    const int *offsets;
    const double *sx,*snx,*sw,*tx;

    const int *self,*pivots,*info,*slot;
    const double *frame,*lu,*fm,*edge,*deriv,*harmonics,*local_tx;
    const double *w1,*w3,*w5,*omega,*cubic,*jacobian;
};
struct HelmholtzMid {
    int patches;
    int nodes[4];
    const int4 *regions;
    const double *sx,*snx,*sw,*interp,*tx;
};
struct HelmholtzGather {
    int targets;
    const int *mid_start,*mid_pair,*close_start,*close_pair;
};

struct Helmholtz {
    Operator op=Operator::dlp;
    double k[2]={};
    pg16::Array<double> rows,mid_values,close_values,q;

    // Laplace weights rows(136,components,m): the potential for DLP and SLP, the
    // global gradient for SLPn, and the global gradient, then the potential for DLPn.
    // Host tables values(136,136) of the polynomials at the nodes, one per column,
    // and coefficients(136,136), its inverse.
    void setup(const HelmholtzClose& p,const double *values,const double *coefficients);
    void setup(std::size_t source_rows,std::size_t mid_pairs);
    // close_values for one density. It makes the weights for some patches at a time and does not keep them.
    void close(const HelmholtzClose& p,const double *values,const double *coefficients,const double *sigma);
    // sigma(2,136,P) and out(2,components,targets) hold (real,imaginary).
    void apply(const HelmholtzClose& c,const HelmholtzMid& m,const HelmholtzGather& g,
               const double *sigma,double *out,cudaStream_t stream) const;
};
}
