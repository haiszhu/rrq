#pragma once

// Internal contract between geometry packing and the CUDA execution plan.
// Column-major shapes, P patches, m close pairs, M mid pairs, n=order, q=29n.
#include "rrq16_cuda.h"
#include "../patchgeom16/include/patchgeom16_cuda.hpp"
#include <array>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>
#include <cuda_runtime_api.h>

namespace rrq16 {
// FP64 mid geometry already has the device layout. Borrow the large
// arrays only through blocking plan construction. FP32 needs conversion.
struct DoubleView {
    const double *ptr = nullptr;
    std::size_t count = 0;
    const double *data() const { return ptr; }
    std::size_t size() const { return count; }
};

template<class T> struct Packed {
    int patches = 0, targets = 0, order = 0;
    std::array<int,4> mid_nodes{};
    std::vector<int> mid_counts, mid_ids; // (4,P), (M)
    std::vector<int> offsets, close_ids, self; // (P+1), (m), (m)
    // Only active patch-level rows, followed in patch then level order.
    using MidArray = std::conditional_t<std::is_same_v<T,double>,DoubleView,std::vector<T>>;
    MidArray mid_sx, mid_snx, mid_sw;
    std::vector<T> mid_interp, mid_tx;
    // (3,136,P), (136,P), (3,3,P), (3,3*n,P) twice, (3,m)
    std::vector<T> sx, snx, sw, vertices, edge, deriv, tx;
    // (n,3,3,P), (16,3,3,P), (n)
    std::vector<T> root_sx, coeff, gl;
    // (3,q,3,P) twice, (q), (q,n) transposed to (n,q) for float
    std::vector<T> sxbd, dsxbd, wparam, interp;
    // (3,2,3,P), (3,P), (n), (n,n), (n,n) twice for double only
    std::vector<T> ends, gauge, wgl, leg, hi, lo;
};

template<class T> Packed<T> pack(const rrq16_geometry& g);

// Shared quadrature tables are still small host inputs. The large patchgeom16
// arrays transfer ownership directly into the plan on the creation device.
template<class T> struct DeviceBatch : pg16::Geometry<T> {
    std::vector<T> wparam, interp, gl, wgl, leg, hi, lo;
    pg16::Gather mid_index, close_index;
};
template<class T> DeviceBatch<T> attach(pg16::Geometry<T>&&, const rrq16_geometry& rules);

namespace detail {
template<class T> void prepare_routes(DeviceBatch<T>& b, bool gather);
}

// Retain the host route only if the caller wants source-major output.
// Construct from a built pg16 geometry before transferring it to Plan.
template<class T> struct PairBatch {
    const pg16::Batch layout;
    std::vector<T> mid,close;
    explicit PairBatch(const pg16::Geometry<T>& g)
        : layout(g.batch()),mid(layout.mid_ids.size()),close(layout.close_ids.size()) {}
    void accumulate(std::vector<T>& u) const {
        if(u.size()!=std::size_t(layout.targets)||mid.size()!=layout.mid_ids.size()||
           close.size()!=layout.close_ids.size()) throw std::invalid_argument("invalid pair extents");
        for(std::size_t p=0;p+1<layout.close_ptr.size();++p) {
            for(auto j=layout.mid_ptr[4*p];j<layout.mid_ptr[4*p+4];++j)
                u[layout.mid_ids[j]]+=mid[j];
            for(auto j=layout.close_ptr[p];j<layout.close_ptr[p+1];++j)
                u[layout.close_ids[j]]+=close[j];
        }
    }
};

enum class Operator { dlp, slp, slpn, dlpn, stokes };
enum class Output { gathered, pairs_only };
// Wavenumber (real,imaginary) and the host tables of detail::Helmholtz::setup.
struct Helmholtz { const double *zk,*values,*coefficients; };

template<class T> class Plan {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit Plan(const Packed<T>&, Operator op=Operator::dlp);
    // helmholtz selects that layer of op, in FP64 with gathered output. Then
    // densities and potentials are (real,imaginary) pairs.
    Plan(pg16::Geometry<T>&&, const rrq16_geometry& rules, Output output=Output::gathered,
         Operator op=Operator::dlp, int mask=0, const double *tnx=nullptr, const Helmholtz *helmholtz=nullptr);
    ~Plan();
    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    // SLPn and DLPn write three consecutive values per target or pair in global
    // coordinates. DLP and SLP write a single value.
    void apply(const T *sigma, T *potential, const T *sigma_x=nullptr);
    void apply_pairs(const T *sigma, T *mid, T *close);
    void apply_device(const T *d_sigma, T *d_potential, cudaStream_t stream, const T *d_sigma_x=nullptr);
    int fallback_edges() const;
};

template<class T,class Sources> std::unique_ptr<Plan<T>> local_plan(
    const Sources*,const rrq16_cuda_targets*,Operator op=Operator::dlp, int mask=0, const double *tnx=nullptr,
    const Helmholtz *helmholtz=nullptr);
}
