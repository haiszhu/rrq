// Steps 1 and 2 at order 16, in FP64. The kernels of vr16.cuh and vr16_mapped.cuh do the geometry, as in the plans of rrq16_cuda.h.
#include "launch16.h"
#include "vr16_mapped.cuh"
#include <vector>

namespace pg16 {
namespace detail {
namespace {
constexpr int near_class=4,self_class=5,classes=6;     // after the four mid levels

// Turns du of a patch so that du x dv is along its normals, as step 1 does on the CPU.
__global__ void orient(int patches,const double *snx,double *du,const double *dv,int *bad)
{
    const size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x,first=p*vr;
    if(p>=size_t(patches)) return;
    double s=0;
    for(int i=0;i<vr;++i) s+=dot(cross(point(du,first+i),point(dv,first+i)),point(snx,first+i));
    if(!(fabs(s)>0) || !isfinite(s)) atomicExch(bad,1);
    if(s<0) for(int i=0;i<3*vr;++i) du[3*first+i]=-du[3*first+i];
}

// A block finds the class of its patch's targets. All of them are in the patch's ball.
__global__ void classify_pairs(Layout layout,const int *start,const double *tx,const int *hself,const Candidate *candidates,
    const Ball *balls,unsigned char *kind,int *counts)
{
    const size_t p=blockIdx.x;
    Candidate patch=candidates[p];
    patch.b.r2=INFINITY;
    for(int j=start[p]+threadIdx.x;j<start[p+1];j+=blockDim.x) {
        const int c=hself[j] ? self_class:classify(point(tx,j),patch,balls+p*layout.ball[4],layout);
        kind[j]=(unsigned char)c;
        atomicAdd(counts+classes*p+c,1);
    }
}

// Lists them by class. next(6,P) has where a class of a patch starts, among the mid pairs or the close ones.
__global__ void list_pairs(const int *start,const double *tx,const unsigned char *kind,int *next,int *mid_ids,double *mid_tx,int *close_ids)
{
    const size_t p=blockIdx.x;
    for(int j=start[p]+threadIdx.x;j<start[p+1];j+=blockDim.x) {
        const int c=kind[j],k=atomicAdd(next+classes*p+c,1);
        if(c<near_class) { mid_ids[k]=j; put(mid_tx+3ull*k,point(tx,j)); }
        else close_ids[k]=j;
    }
}

Layout layout_of(const rrq16::Batch& g)
{
    Layout a{};
    for(int l=0;l<4;++l) { a.node[l+1]=a.node[l]+g.nodes[l]; a.ball[l+1]=a.ball[l]+g.groups[l]; }
    a.levels=g.levels;
    return a;
}
}
}
}

using rrq16::reserve;
using rrq16::started;

// All return 0, -1 for a degenerate patch, or -7 for not enough memory or another error of CUDA.
extern "C" {
int pg16_gpu_interpolate_r64(void *batch)
{
    using namespace pg16::detail;
    auto& g=*static_cast<rrq16::Batch*>(batch);
    if(!g.pairs) return 0;
    const size_t P=g.patches,n=P*g.R;
    if(!reserve(g.x,3*n) || !reserve(g.nx,3*n) || !reserve(g.w,n)) return -7;
    orient<<<(g.patches+31)/32,32>>>(g.patches,g.snx,g.du,g.dv,g.summary);
    upsample<<<g.patches,256>>>(layout_of(g),g.sx,g.du,g.dv,g.interp,g.weight,g.x,g.nx,g.w,g.summary);
    return started();
}

// The mid and the close pairs, each by patch, with the coordinates, and the edges of the patches for the close ones.
int pg16_gpu_route_r64(void *batch)
{
    using namespace pg16::detail;
    auto& g=*static_cast<rrq16::Batch*>(batch);
    if(!g.pairs) return 0;
    const Layout layout=layout_of(g);
    const NodeView base{g.sx,g.snx,g.sw},nodes{g.x,g.nx,g.w};
    const size_t P=g.patches;
    const int q=29*rrq16::ng;
    Candidate *candidates;
    Ball *balls;
    unsigned char *kind;
    int *counts;
    int2 *ranges;
    if(!reserve(candidates,P) || !reserve(balls,P*layout.ball[4]) || !reserve(kind,g.pairs) || !reserve(counts,classes*P) ||
       !reserve(ranges,P) || !reserve(g.regions,4*P) || !reserve(g.close_start,P+1)) return -7;
    cudaMemsetAsync(counts,0,classes*P*sizeof(int),0);
    bounds<<<g.patches,64>>>(layout,base,nodes,g.group_start,g.group_type,balls,candidates,g.summary,0,g.patches,(const double*)nullptr);
    classify_pairs<<<g.patches,128>>>(layout,g.start,g.tx,g.hself,candidates,balls,kind,counts);

    // Wait for the counts: they give the sizes of the arrays from here on.
    std::vector<int> n(classes*P),start(P+1);
    std::vector<int4> regions(4*P);
    std::vector<int2> on(P);
    int bad=0;
    if(cudaMemcpy(n.data(),counts,classes*P*sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess ||
       cudaMemcpy(&bad,g.summary,sizeof bad,cudaMemcpyDeviceToHost)!=cudaSuccess || started()) return -7;
    if(bad) return -1;
    g.mid=g.close=0;
    for(size_t p=0;p<P;++p) {
        int *c=&n[classes*p];
        for(int l=0;l<4;++l) {
            regions[4*p+l]={int(p*g.R)+layout.node[l],g.nodes[l],g.mid,c[l]};
            g.mid+=c[l]; c[l]=regions[4*p+l].z;
        }
        on[p]={0,c[self_class]};
        start[p]=g.close;
        g.close+=c[near_class]; c[near_class]=start[p]; c[self_class]=g.close; g.close+=on[p].y;
    }
    start[P]=g.close;
    const size_t M=g.mid,C=g.close;
    if(!reserve(g.mid_ids,M) || !reserve(g.mid_tx,3*M) || !reserve(g.close_ids,C)) return -7;
    cudaMemcpy(counts,n.data(),classes*P*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(g.regions,regions.data(),4*P*sizeof(int4),cudaMemcpyHostToDevice);
    cudaMemcpy(g.close_start,start.data(),(P+1)*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(ranges,on.data(),P*sizeof(int2),cudaMemcpyHostToDevice);
    list_pairs<<<g.patches,128>>>(g.start,g.tx,kind,counts,g.mid_ids,g.mid_tx,g.close_ids);
    if(!C) return started();

    if(!reserve(g.self,C) || !reserve(g.close_tx,3*C) || !reserve(g.edge,9*rrq16::ng*P) || !reserve(g.deriv,9*rrq16::ng*P) ||
       !reserve(g.root_sx,9*rrq16::ng*P) || !reserve(g.coeff,144*P) || !reserve(g.sxbd,9*q*P) || !reserve(g.dsxbd,9*q*P) ||
       !reserve(g.ends,18*P) || !reserve(g.gauge,3*P)) return -7;
    const Targets targets{g.pairs,g.tx,nullptr,ranges};
    const SampledBoundary boundary{g.vertices,g.samples,g.tangents,g.sx,g.refine,g.samples_nr};
    // It writes the nodes, weights and corners of a patch where they are already.
    pack_close<<<g.patches,256>>>(boundary,base,targets,candidates,g.close_start,g.self,g.close_ids,rrq16::ng,g.leg,
        pg16::detail::Close<double>{g.sx,g.snx,g.sw,g.vertices,g.edge,g.deriv,g.close_tx,g.root_sx,g.coeff,g.sxbd,g.dsxbd,g.ends,g.gauge},
        g.summary,0);
    return started();
}
}
