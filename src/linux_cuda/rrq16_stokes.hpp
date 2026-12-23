#pragma once
#include "patchgeom16_cuda.hpp"
#include "../../external/QuatApproximation/src/quatapprox16/linux_cuda/qa16_cuda.h"

namespace rrq16::detail {
// Borrow the same geometry, factors, quadrature and ordered output lists as
// the scalar plan. All leading extents count nodes or pairs.
template<class T> struct StokesClose {
    int patches, n, targets, m, mask;
    const int *offsets,*start,*pairs,*self,*ids,*pivots,*info;
    const T *sx,*snx,*tx,*tnx,*frame,*grad,*lu,*fm;
    const T *edge,*deriv,*harmonics,*local_tx,*w1,*w3,*w5,*omega;
    const int *swap_slot;
    const T *cubic,*swap_root;
    const float *qr8;
    qa16_cuda_fused_plan *primary;
    T *field,*linear,*values;
};

template<class T> struct Stokes {
    using Array=pg16::Array<T>;
    using Fused=std::unique_ptr<qa16_cuda_fused_plan,decltype(&qa16_cuda_fused_destroy)>;
    Fused vector{nullptr,qa16_cuda_fused_destroy},scalar{nullptr,qa16_cuda_fused_destroy};
    Array h,center,scalar_rhs,vector_rhs,fits,combined,coefs,work;
    Array boundary,tangent,df,dn,ef,en,gl_nodes,lambda;
    // DLP traction keeps the second surface trace, and its quarters' weights
    // and root data.
    Array g,dg,eg,quarter_w3,quarter_w5,quarter_z;
    pg16::Array<int> slot,window;
    // At most 288 MiB for the four GL24 FP64 edge fields. All patch
    // offsets are rebased on the GPU, including a split within a patch.
    static constexpr int limit=131072;

    // Copy the panels of the density traces. With fifth, for the DLP
    // traction, also solve the quarters of the level-4 edges.
    int quarters(bool fifth,int patches,int n,int m,const int *offsets,const int *levels,
            const T *tx,const T *sxbd,const T *dsxbd,const T *gl,const T *leg,
            const T *interp,const T *wparam,const T *hi,const T *lo);
    void setup(const StokesClose<T>& p);
    void apply(const StokesClose<T>& p,const T *sigma,T *out,cudaStream_t stream,const T *sigma_x);
};
}
