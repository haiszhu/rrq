#pragma once
#include "quatapprox16/linux_cuda/swaps_vr16.hpp"

namespace rrq16::detail {
// Reuse a bounded projection workspace while keeping source-major output.
cudaError_t bound_offsets(int patches,const int *src,int *dst,int first,int count,cudaStream_t stream);

using qa16::summarize;
using qa16::prepare_swaps;

// Device arrays. offsets indexes close pairs by patch, start indexes pair
// indices by destination. A non-null result holds the gathered mid potential.
// A null result requests only the individual close contributions.
// Supply frame(13,P) for SLP normalization. DLP uses a null frame.
template<class T>
cudaError_t add_close(int patches, int order, int targets, const int *offsets,
                      const int *start, const int *pair, const int *self,
                      const T *g1, const T *g3, const T *gas,
                      const T *w1, const T *w3, const T *omega,
                      T *values, T *result, cudaStream_t stream, const T *slp_frame=nullptr);

template<class T>
cudaError_t gather_vector(int targets,const int *start,const int *pair,const T *v,T *u,cudaStream_t stream);

// Supply for four stacked Stokes projections. The first three are dotted
// with normals indexed by ids. The last is returned as the ordinary vector.
template<class T> struct TractionOutput {
    const int *ids;
    const T *normals;
    T *values;
};

// SLPn potentials and pair contributions are triples in global coordinates.
template<class T>
cudaError_t add_slpn(int patches,int order,int targets,const int *offsets,
                     const int *start,const int *pair,const int *self,
                     const T *fields,const T *linear,const T *w1,const T *w3,
                     const T *omega,const T *frame,const T *edge,const T *deriv,
                     const T *tx,const int *slot,const T *cubic,T *values,T *result,cudaStream_t stream,
                     TractionOutput<T> traction={});

template<class T>
cudaError_t add_dlpn(int patches,int order,const int *offsets,const int *self,
                     const T *fields,const T *dot,const T *linear,const T *w1,const T *w3,
                     const T *w5,const T *omega,const T *frame,const T *edge,const T *deriv,
                     const T *tx,const int *slot,const T *jac,T *values,cudaStream_t stream);
}
