#pragma once
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace pg16 {
using Real = std::vector<double>;
using Int = std::vector<int>;
struct Rule {
    Real uv, weight;
    Int offsets, types;
};
struct Rules {
    Real vr_uv, vr_w, param, leg;
    std::array<Rule,4> mid;
};
struct Vec { double x,y,z; };
struct Sample { Vec x,du,dv; };

inline void check(cudaError_t status) {
    if(status!=cudaSuccess) throw std::runtime_error(std::string("patchgeom16 ") + cudaGetErrorString(status));
}

template<class T> class Array {
    struct Free { void operator()(T* ptr) const { cudaFree(ptr); } };
    std::unique_ptr<T,Free> ptr;
    std::size_t count=0;
public:
    Array()=default;
    explicit Array(std::size_t n) { resize(n); }
    explicit Array(const std::vector<T>& src):Array(src.data(),src.size()) {}
    Array(const T* src,std::size_t n):Array(n) {
        if(count) check(cudaMemcpy(data(),src,count*sizeof(T),cudaMemcpyHostToDevice));
    }
    void resize(std::size_t n) {
        if(n>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw std::length_error("allocation overflow");
        T *p=nullptr;
        if(n) check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
        ptr.reset(p);
        count=n;
    }
    T* data() const { return ptr.get(); }
    T* release() { count=0; return ptr.release(); }
    std::size_t size() const { return ptr ? count : 0; }
    bool empty() const { return size()==0; }
    std::vector<T> host() const {
        std::vector<T> v(size());
        if(size()) check(cudaMemcpy(v.data(),data(),size()*sizeof(T),cudaMemcpyDeviceToHost));
        return v;
    }
};

// Optional device index from each target to its source-ordered pairs.
struct Gather { Array<int> offsets,pair; };

// Optional host copy for returning pair values. Same segment ordering
// and zero-based IDs as Fortran pg16_batch. Keep this across density calls.
struct Batch {
    int targets;
    std::vector<std::int64_t> mid_ptr,close_ptr;
    Int mid_ids,close_ids,self;
};

// Fixed geometry independent of the potential and density. Targets are
// in the global frame. Other positions use the per-patch evaluation frame.
template<class T> struct Geometry {
    int device=-1, patches=0, targets=0, order=0;
    std::array<int,4> mid_nodes{};
    // One int4 per (source,level), including empty levels. The fields
    // are source row, node count, first mid pair and pair count.
    Array<int4> regions;
    Array<int> mid_ptr,mid_ids,offsets,close_ids,self;
    // Explicit, blocking download for serial summation or verification.
    Batch batch() const {
        int current;
        check(cudaGetDevice(&current));
        if(device!=current) throw std::invalid_argument("wrong source batch device");
        if(patches<1 || targets<1 || mid_ptr.size()!=4ull*patches+1 ||
           offsets.size()!=std::size_t(patches)+1 || self.size()!=close_ids.size())
            throw std::invalid_argument("invalid source batch extents");
        auto m=mid_ptr.host(), c=offsets.host();
        auto valid=[](const Int& ptr, std::size_t size) {
            return ptr.front()==0 && ptr.back()>=0 && std::size_t(ptr.back())==size &&
                   std::is_sorted(ptr.begin(),ptr.end());
        };
        if(!valid(m,mid_ids.size()) || !valid(c,close_ids.size()))
            throw std::invalid_argument("invalid source batch offsets");
        Batch b{targets,{m.begin(),m.end()},{c.begin(),c.end()},mid_ids.host(),close_ids.host(),self.host()};
        for(const auto& ids:{&b.mid_ids,&b.close_ids})
            for(int t:*ids) if(t<0 || t>=targets) throw std::invalid_argument("invalid target ID");
        for(int flag:b.self) if(flag!=0 && flag!=1) throw std::invalid_argument("invalid self flag");
        return b;
    }
    Array<double> targets_xyz;
    Array<T> mid_sx, mid_snx, mid_sw, mid_tx;
    // FP32 mid coordinates use a patch frame. Columns map vectors back
    // to the global axes. Empty for FP64 and inactive batches.
    Array<T> mid_axes;
    // Available for density evaluation when VR interpolation built the mid rows.
    Array<T> mid_interp;
    Array<T> sx,snx,sw,vertices,edge,deriv,tx,root_sx,coeff,sxbd,dsxbd,ends,gauge;
};
}
