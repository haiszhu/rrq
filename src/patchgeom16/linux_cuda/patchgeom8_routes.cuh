// Order 8: the local targets of a patch and their classes, for device code. The CPU has the
// classes in patchgeom8.c. The classes 0 to 5 are the mid rules, 6 is near and 7 on the patch.
#pragma once
#include "patchgeom8.cuh"

namespace pg8 {
constexpr int levels=6,classes=8;

// Level 0 to 5 of the whole-triangle rules or 6 for a near target, from the least
// ratio of the distances to the ends of an edge and its length.
struct Cuts { double beside[levels],over[levels],surface[levels]; int bent; };
__device__ inline int route(const double *x,const double vertex[3][3],const double inward[3][3],const double *bend,const Cuts& cuts)
{
    using std::sqrt; using std::fabs;
    double r[3],l[3],height=0,ratio=1e300;
    for(int e=0;e<3;++e) {
        const double d[3]={x[0]-vertex[e][0],x[1]-vertex[e][1],x[2]-vertex[e][2]};
        r[e]=sqrt(dot(d,d));
        l[e]=e<2 ? dot(d,inward[e]):1-l[0]-l[1];
        if(!e) height=dot(d,bend);
    }
    for(int e=0;e<3;++e) {
        const int f=(e+1)%3;
        const double d[3]={vertex[f][0]-vertex[e][0],vertex[f][1]-vertex[e][1],vertex[f][2]-vertex[e][2]};
        const double a=(r[e]+r[f])/sqrt(dot(d,d));
        if(a<ratio) ratio=a;
    }
    const bool inside=l[0]>=0 && l[1]>=0 && l[2]>=0;
    const double *cut=cuts.beside;
    if(inside) cut=cuts.over;
    else if(cuts.bent) {
        const double h=height-bend[3]*l[1]*l[2]-bend[4]*l[2]*l[0]-bend[5]*l[0]*l[1];
        if(fabs(h)<=bend[6]*(ratio-1)*(ratio-1)) cut=cuts.surface;
    }
    int k=0;
    while(k<levels && ratio<cut[k]) ++k;
    return k;
}

// Cells of one size over the targets, which are listed by cell.
struct Cells {
    double origin[3],size;
    int n[3],targets;
    const unsigned *key;                               // of the targets in the list
    const int *order;
    __device__ int at(double x,int k) const { return max(0,min(n[k]-1,int(floor((x-origin[k])/size)))); }
    __device__ unsigned number(int x,int y,int z) const { return unsigned(x)+unsigned(n[0])*(unsigned(y)+unsigned(n[1])*unsigned(z)); }
    __device__ int first(unsigned cell) const          // the first target of this cell or a later one
    {
        int a=0,b=targets;
        while(a<b) { const int m=a+(b-a)/2; if(key[m]<cell) a=m+1; else b=m; }
        return a;
    }
};
static __global__ void cell_kernel(Cells cells,const double *xyz,unsigned *key,int *order)
{
    const size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(j>=size_t(cells.targets)) return;
    key[j]=cells.number(cells.at(xyz[3*j],0),cells.at(xyz[3*j+1],1),cells.at(xyz[3*j+2],2));
    order[j]=int(j);
}

struct Search {
    Cells cells;
    const double *xyz,*ball;
    const int *self0,*nself;                           // both or neither
    Cuts cuts;
    int rules[levels];                                 // nodes of the mid rules
    int sparse;
};

// The block calls hit(target) for the targets in the ball of patch p but not on it.
constexpr int runs=128;
template<class F> __device__ void visit(const Search& s,size_t p,int s0,int s1,int (*run)[2],F hit)
{
    const double *b=s.ball+4*p,r=sqrt(b[3]);
    int lo[3],hi[3];
    for(int k=0;k<3;++k) { lo[k]=s.cells.at(b[k]-r,k); hi[k]=s.cells.at(b[k]+r,k); }
    const int ny=hi[1]-lo[1]+1,all=ny*(hi[2]-lo[2]+1),me=threadIdx.x;
    for(int first=0;first<all;first+=runs) {
        const int n=min(runs,all-first);
        for(int i=me;i<n;i+=blockDim.x) {
            const int y=lo[1]+(first+i)%ny,z=lo[2]+(first+i)/ny;
            run[i][0]=s.cells.first(s.cells.number(lo[0],y,z));
            run[i][1]=s.cells.first(s.cells.number(hi[0],y,z)+1);
        }
        __syncthreads();
        for(int i=0;i<n;++i) for(int k=run[i][0]+me;k<run[i][1];k+=blockDim.x) {
            const int j=s.cells.order[k];
            const double *x=s.xyz+3*size_t(j),d[3]={x[0]-b[0],x[1]-b[1],x[2]-b[2]};
            if(dot(d,d)<b[3] && !(j>=s0 && j<s1)) hit(j);
        }
        __syncthreads();
    }
}

// The number of targets of each patch, with those on it.
static __global__ void count_kernel(Search s,int first,int *count)
{
    __shared__ int run[runs][2],total;
    const size_t p=size_t(first)+blockIdx.x;
    const int s0=s.self0 ? s.self0[p]:0,ns=s.self0 ? s.nself[p]:0;
    int n=0;
    if(!threadIdx.x) total=ns;
    __syncthreads();
    visit(s,p,s0,s0+ns,run,[&](int) { ++n; });
    atomicAdd(&total,n);
    __syncthreads();
    if(!threadIdx.x) count[blockIdx.x]=total;
}

// The targets of a patch by class, from start[patch] on. patches[i].frame is the Frame of patch
// first+i. ids has them by class, and class l starts at offsets[8i+l].
template<class P> __global__ void pair_kernel(Search s,int first,const P *patches,const long long *start,int *found,unsigned char *cls,
    int *ids,long long *offsets,unsigned long long *totals)
{
    __shared__ int run[runs][2],total,number[classes],next[classes],to[classes];
    const size_t p=size_t(first)+blockIdx.x;
    const int me=threadIdx.x,s0=s.self0 ? s.self0[p]:0,ns=s.self0 ? s.nself[p]:0;
    const long long base=start[blockIdx.x];
    const Frame<double>& f=patches[blockIdx.x].frame;
    found+=base; cls+=base; ids+=base;
    if(!me) { total=0; for(int l=0;l<classes;++l) { number[l]=0; to[l]=l; } number[classes-1]=ns; }
    __syncthreads();
    visit(s,p,s0,s0+ns,run,[&](int j) {
        const int k=atomicAdd(&total,1),l=route(s.xyz+3*size_t(j),f.vertex,f.inward,f.bend,s.cuts);
        found[k]=j; cls[k]=(unsigned char)l;
        atomicAdd(number+l,1);
    });
    if(!me) {
        // Interpolation to a rule costs as much as sparse targets to sum. A rule with
        // fewer savings than that gives its targets to the next one.
        for(int l=1;l<levels-1;++l) {
            if((long long)number[l]*(s.rules[l+1]-s.rules[l])>=(long long)s.sparse*s.rules[l]) continue;
            number[l+1]+=number[l];
            number[l]=0;
            for(int h=1;h<=l;++h) if(to[h]==l) to[h]=l+1;
        }
        int n=0;
        for(int l=0;l<classes;++l) {
            next[l]=n;
            offsets[classes*blockIdx.x+l]=base+n;
            n+=number[l];
            if(number[l]) atomicAdd(totals+l,(unsigned long long)number[l]);
        }
        offsets[classes*(blockIdx.x+1)]=base+n;
    }
    __syncthreads();
    for(int k=me;k<ns;k+=blockDim.x) ids[next[classes-1]+k]=s0+k;
    for(int k=me;k<total;k+=blockDim.x) ids[atomicAdd(next+to[cls[k]],1)]=found[k];
}
}
