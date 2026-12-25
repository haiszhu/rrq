#pragma once
#include "../include/patchgeom16_cuda.hpp"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <climits>

namespace pg16 {
namespace detail {
struct RouteView {
    int patches,targets,mid,rows,close;
    int nodes[4];
    const int4* regions;
    const int *mid_ptr,*offsets,*mid_ids,*close_ids,*self;
};

// Check boundaries before using these intervals to address any pair data.
static __global__ void check_segments(RouteView v,int* bad) {
    const int p=blockIdx.x;
    const int a=v.mid_ptr[4*p], b=v.mid_ptr[4*p+4];
    const int c=v.offsets[p], d=v.offsets[p+1];
    if(a<0 || b<a || b>v.mid || c<0 || d<c || d>v.close ||
       (!p && (a||c)) || (p+1==v.patches && (b!=v.mid || d!=v.close))) {
        if(threadIdx.x==0) atomicExch(bad,1);
        return;
    }
    if(threadIdx.x<4) {
        const int i=4*p+threadIdx.x;
        const auto r=v.regions[i];
        const int next=i+1==4*v.patches?v.rows:v.regions[i+1].x;
        if(r.x<0 || r.y!=v.nodes[threadIdx.x] || r.z<0 || r.w<0 ||
           (!i && r.x) || r.z!=v.mid_ptr[i] || static_cast<long long>(r.z)+r.w!=v.mid_ptr[i+1] ||
           static_cast<long long>(r.x)+(r.w?r.y:0)!=next) atomicExch(bad,1);
    }
    for(unsigned j=a+threadIdx.x;j<unsigned(b);j+=blockDim.x)
        if(unsigned(v.mid_ids[j])>=unsigned(v.targets)) atomicExch(bad,1);
    for(unsigned j=c+threadIdx.x;j<unsigned(d);j+=blockDim.x)
        if(unsigned(v.close_ids[j])>=unsigned(v.targets) || unsigned(v.self[j])>1) atomicExch(bad,1);
}

static __global__ void enumerate_pairs(int n,int* pos) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<unsigned(n)) pos[i]=int(i);
}

// Lower bounds handle repeated keys, missing targets and the final sentinel.
static __global__ void target_starts(int targets,int n,const int* sorted,int* offsets) {
    const unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>unsigned(targets)) return;
    int l=0,h=n;
    while(l<h) {
        const int k=l+(h-l)/2;
        if(sorted[k]<int(t)) l=k+1;
        else h=k;
    }
    offsets[t]=l;
}
} // namespace detail

// Only a single status word crosses to the host. Call at the handoff to
// a library which accepts prevalidated device descriptors.
template<class T> void validate_routes(const Geometry<T>& g) {
    int device;
    check(cudaGetDevice(&device));
    if(g.device!=device || g.patches<1 || g.patches>INT_MAX/4 || g.targets<1 ||
       g.mid_ids.size()>INT_MAX || g.close_ids.size()>INT_MAX/3 || g.mid_sw.size()>INT_MAX ||
       g.mid_ptr.size()!=4ull*g.patches+1 || g.regions.size()!=4ull*g.patches ||
       g.offsets.size()!=size_t(g.patches)+1 || g.self.size()!=g.close_ids.size())
        throw std::invalid_argument("invalid device route extents");
    detail::RouteView view{g.patches,g.targets,int(g.mid_ids.size()),int(g.mid_sw.size()),
        int(g.close_ids.size()),{},g.regions.data(),g.mid_ptr.data(),g.offsets.data(),
        g.mid_ids.data(),g.close_ids.data(),g.self.data()};
    for(int l=0;l<4;++l) view.nodes[l]=g.mid_nodes[l];
    Array<int> bad(1);
    check(cudaMemset(bad.data(),0,sizeof(int)));
    detail::check_segments<<<g.patches,128>>>(view,bad.data());
    check(cudaGetLastError());
    if(bad.host()[0]) throw std::invalid_argument("inconsistent device routes");
}

// Optional inverse index for on-device summation. Supply validated IDs.
// Stable sorting preserves source order for each target, including ties.
inline Gather make_gather(int targets,const Array<int>& ids) {
    if(targets<=0 || ids.size()>INT_MAX) throw std::invalid_argument("invalid gather size");
    const int n=int(ids.size());
    Gather g{Array<int>(size_t(targets)+1),Array<int>(n)};
    if(!n) {
        check(cudaMemset(g.offsets.data(),0,g.offsets.size()*sizeof(int)));
        return g;
    }
    Array<int> pos(n),sorted(n);
    detail::enumerate_pairs<<<(unsigned(n)+255)/256,256>>>(n,pos.data());
    check(cudaGetLastError());
    int bits=1;
    while((unsigned(targets-1)>>bits)!=0) ++bits;
    size_t bytes=0;
    auto sort=[&](void* tmp) {
        check(cub::DeviceRadixSort::SortPairs(tmp,bytes,ids.data(),sorted.data(),
                                               pos.data(),g.pair.data(),n,0,bits));
    };
    sort(nullptr);
    Array<unsigned char> temp(bytes);
    sort(temp.data());
    detail::target_starts<<<unsigned(targets)/256+1,256>>>(targets,n,sorted.data(),g.offsets.data());
    check(cudaGetLastError());
    return g;
}
} // namespace pg16
