#pragma once
#include <cuda_runtime_api.h>

namespace rrq16::detail {
// Reuse a bounded projection workspace while keeping source-major output.
cudaError_t bound_offsets(int patches,const int *src,int *dst,int first,int count,cudaStream_t stream);

// Blocking setup uses the default stream. Write the last bad index + 1 and
// the number of level-3 fallbacks into a zero-initialized two-int summary.
// During SSQ setup, slots also assigns compact indices to level-4 edges
// and returns their count in the second word.
cudaError_t summarize(int count, const int *info, const int *levels, int *summary, int *slots=nullptr);

// Project the cubic remainder of the nonreal level-4 edges into
// cubic(3,order,slots) and set their w3 to one. A Stokes plan also supplies
// root(16,slots) for its extra edge term. Other plans pass null. With dn, for
// the DLP traction, moments holds K3 and K5 and root has 32 rows.
template<class T>
cudaError_t prepare_swaps(int patches,int order,const int *offsets,int *slot,const T *roots,
    const T *gl,const T *wgl,const T *moments,const T *edge,const T *ds,
    const T *tx,const T *frame,const T *w1,T *w3,T *cubic,T *jac,int *status,T *root,bool dn=false);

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
