// Orders 8 and 4 on the device: a group of patches, as rrq copies them in once, and the order of a patch's targets. All steps share these.
#pragma once
#include "launch.h"
#include "vr8_routes.cuh"
#include "rootfinder8.cuh"
#include "asvestas_solid_angle8.cuh"
#include "layerpot_vr8.cuh"
#include "vr4.cuh"
#include "line3_weights4.cuh"
#include <cstddef>
#include <type_traits>

namespace rrq8 {
template<class T> struct Patch { pg8::Frame<T> frame; rf8::Edge<T> edge[3]; sa8::Axes<T> axes; };

// The patches with the tables that their steps need. jn is the Jacobian times the normal at the nodes.
struct Source { Patch<double> patch; double jn[RRQ8_NODES][3]; unsigned occupied; };
struct Group {
    using real=double;                                 // of steps 5 to 8
    static constexpr int nv=RRQ8_NODES,ne=24,nmid=RRQ8_MID_NODES,largest=231;   // nodes, edge nodes, finer nodes, and the largest rule
    rrq8_cuda_tables tables;
    double fit[121+2*36*36+2*36*55];                   // qa8::Tables<double>
    float interp[RRQ8_NODES][RRQ8_MID_NODES],weight[RRQ8_MID_NODES];
    Source source[1];                                  // as many as there are patches
    __device__ const pg8::Frame<double>& frame(size_t p) const { return source[p].patch.frame; }
    // The nodes of rule l start at first
    template<int> __device__ int rule(int l,int& first) const
    {
        first=0;
        for(int k=0;k<l;++k) first+=tables.mid_nodes[k];
        return tables.mid_nodes[l];
    }
};
template<class G> constexpr size_t group_bytes(int patches) { return offsetof(G,source)+patches*sizeof(G::source[0]); }

// The finer nodes of step 1 have these numbers, in FP32: the position from the patch's center, for a double layer the normal
// times the Jacobian, and the density times the weight, for a single layer also times the Jacobian.
__host__ __device__ constexpr int geometry(int kernel) { return lp8::double_layer(kernel) ? 6:3; }
__host__ __device__ constexpr int density_size(int kernel) { return lp8::inputs(kernel)*lp8::parts(kernel); }
__host__ __device__ constexpr int node_size(int kernel) { return geometry(kernel)+density_size(kernel); }

// Step 2 lists the targets of a patch by class: 0 to 5 for the six rules, 6 near and 7 on the patch. An entry of group is the
// class and the target's place among those of the patch. The later steps keep a near target's results where its entry is.
constexpr int near_class=6,self_class=7,place_bits=28;
__device__ inline int class_of(unsigned entry) { return entry>>place_bits; }
__device__ inline unsigned place_of(unsigned entry) { return entry&((1u<<place_bits)-1); }
// The first entry of class c or a later one, between the entries a and b of a patch
__device__ inline long long first_of(const unsigned *group,long long a,long long b,int c)
{
    while(a<b) { const long long m=a+(b-a)/2; if(class_of(group[m])<c) a=m+1; else b=m; }
    return a;
}

inline bool known(int kernel) { return kernel>=1 && kernel<=13 && kernel!=5; }   // no Laplace DLPnn yet
// f with the kernel's number as a constant. It must be a known one.
template<class F> auto with_kernel(int kernel,F f)
{
#define RRQ8_CASE(k) case k: return f(std::integral_constant<int,k>{})
    switch(kernel) {
    RRQ8_CASE(RRQ8_LAP_SLPN); RRQ8_CASE(RRQ8_LAP_SLP); RRQ8_CASE(RRQ8_LAP_DLPN);
    RRQ8_CASE(RRQ8_HELM_DLP); RRQ8_CASE(RRQ8_HELM_SLP); RRQ8_CASE(RRQ8_HELM_SLPN); RRQ8_CASE(RRQ8_HELM_DLPN);
    RRQ8_CASE(RRQ8_STO_DLP); RRQ8_CASE(RRQ8_STO_SLP); RRQ8_CASE(RRQ8_STO_SLPN); RRQ8_CASE(RRQ8_STO_DLPN);
    default: RRQ8_CASE(RRQ8_LAP_DLP);
    }
#undef RRQ8_CASE
}

// The class limits of a kernel. The tables have the margin in them.
inline pg8::Cuts cuts_of(const rrq8_cuda_tables& t,int kernel)
{
    constexpr int column[]={0,0,1,2,3,4,0,2,1,3,5,6,7,8};
    const int c=column[kernel];
    pg8::Cuts cuts;
    for(int l=0;l<pg8::levels;++l) { cuts.beside[l]=t.beside[c][l]; cuts.over[l]=t.over[c][l]; cuts.surface[l]=t.surface[c==5][l]; }
    cuts.bent=c==0 || c==5;
    return cuts;
}
// The local coordinates of a target
template<class F,class T> __device__ inline void to_local(const F& f,const double *target,T *x)
{
    const double d[3]={target[0]-f.origin[0],target[1]-f.origin[1],target[2]-f.origin[2]};
    for(int k=0;k<3;++k) x[k]=T(f.scale*pg8::dot(f.rotation[k],d));
}

constexpr int threads=128;                             // of a block, which has one patch
inline int started() { return cudaGetLastError()==cudaSuccess ? 0:-7; }
}

// Order 4. The kernels have their own rules, and one with the nodes of the rule before shares them. real is the precision of steps 5 to
// 8. The fits are in FP64.
namespace rrq4 {
using real=float;
__host__ __device__ constexpr int layer(int kernel) { return kernel==1 ? 0:kernel==2 ? 2:kernel==3 ? 1:kernel==4 ? 3:kernel-2; }

struct Tables {
    float interp[RRQ4_RULES][pg4::nq],weight[RRQ4_RULES];
    int first[12][pg4::levels],last[12][pg4::levels],shift[12][pg4::levels];
    float cut[12][pg4::levels],surface[12][pg4::levels];
    double hermite[pg4::nq][30],hermite8[8][8],legendre[8][8],edge_p[12][10],edge_dp[12][10],foci[6][10],corners[3][10],curvature[3][10];
    double misfit,vr_w[10],du[10][10],dv[10][10],harmonic_value[64][4];
    int harmonic_index[64][4];                         // from 0
    line4::Tables<real> line;
};
struct Source { pg4::Frame<real> frame; unsigned occupied; };
struct Group {
    using real=rrq4::real;
    static constexpr int nv=RRQ4_NODES,ne=12,nmid=RRQ4_MID_NODES,largest=105;
    Tables tables;
    Source source[1];
    __device__ const pg4::Frame<real>& frame(size_t p) const { return source[p].frame; }
    template<int kernel> __device__ int rule(int l,int& first) const
    {
        first=tables.first[layer(kernel)][l];
        return tables.last[layer(kernel)][l]-first;
    }
};
}
