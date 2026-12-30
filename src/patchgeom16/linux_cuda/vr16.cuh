#pragma once
#include "../include/patchgeom16_cuda.hpp"
#include "../include/patchgeom16_cells.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <cmath>
#include <climits>
#include <type_traits>

namespace pg16 {
struct EdgeSample { Vec x,dx; };
namespace detail {
constexpr int vr=136;
struct Node { Vec x,n; double w; };
struct Ball { Vec c; double r2; };
struct Candidate { Ball b; double target_radius; Vec gauge; };
struct Layout { int node[5],ball[5],levels=4; };     // a target that no used level takes is close
// One scan advances all three sparse arrays together. The mesh bounds
// constrain each input to int32, but the batch sums can be much larger.
struct Totals {
    long long mid,rows,close;
    __host__ __device__ Totals operator+(Totals b) const {
        return {mid+b.mid,rows+b.rows,close+b.close};
    }
};
inline Array<Totals> scan(const Array<Totals>& counts) {
    Array<Totals> prefix(counts.size());
    size_t bytes=0;
    auto run=[&](void* tmp) {
        check(cub::DeviceScan::InclusiveSum(tmp,bytes,counts.data(),prefix.data(),int(counts.size())));
    };
    run(nullptr);
    Array<unsigned char> temp(bytes);
    // CUB reads padded predecessor values for multiword scan items.
    check(cudaMemset(temp.data(),0,bytes));
    run(temp.data());
    return prefix;
}

inline void checked_totals(Totals t) {
    if(t.mid<0 || t.mid>=INT_MAX-256 || t.rows<0 || t.rows>=INT_MAX-256 ||
       t.close<0 || t.close>INT_MAX/3)
        throw std::invalid_argument("too many mid pairs, active rows or close pairs");
}

// Each source writes the four starts it owns. Only the final source
// writes the trailing sentinels. An inactive level consumes no rows.
static __global__ void describe(int patches,Layout layout,const int4* counts,
        const Totals* prefix,int* mid_ptr,int* offsets,int4* regions) {
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=patches) return;
    const auto base=p?prefix[p-1]:Totals{};
    const int4 v=counts[p];
    const int m[4]={v.x,v.y,v.z,v.w};
    int row=int(base.rows),pair=int(base.mid);
    offsets[p]=int(base.close);
    for(int l=0;l<4;++l) {
        const int n=layout.node[l+1]-layout.node[l];
        mid_ptr[4*p+l]=pair;
        regions[4*p+l]=make_int4(row,n,pair,m[l]);
        if(m[l]) row+=n;
        pair+=m[l];
    }
    if(p==patches-1) {
        mid_ptr[4*patches]=pair;
        offsets[patches]=int(prefix[p].close);
    }
}

__device__ inline Vec plus(Vec a,Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ inline Vec diff(Vec a,Vec b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ inline Vec scale(double a,Vec b){return {a*b.x,a*b.y,a*b.z};}
__device__ inline double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline Vec cross(Vec a,Vec b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
__device__ inline double square(Vec a){return dot(a,a);}
__device__ inline bool finite3(Vec a){return isfinite(a.x)&&isfinite(a.y)&&isfinite(a.z);}
__device__ inline Vec unit(Vec a){return scale(1./sqrt(square(a)),a);}
__device__ inline double component(Vec v,int a){return a==0?v.x:a==1?v.y:v.z;}
template<class T> __device__ void put(T* p,Vec v){p[0]=T(v.x);p[1]=T(v.y);p[2]=T(v.z);}

__device__ inline Node node(Sample s,double w,int* bad){
    const Vec normal=cross(s.du,s.dv);
    const double jac=sqrt(square(normal));
    if(!finite3(s.x)||!(jac>0)||!isfinite(jac*w)) atomicExch(bad,1);
    return {s.x,scale(1./jac,normal),jac*w};
}

// One block per source. Its expanded mid rows are transient, never uploaded.
template<class Chart>
__global__ void map_nodes(const Chart* charts,int rows,const double* uv,const double* w,
                          Node* base,Node* mid,double* xyz,int* bad,int first,int count) {
    const int p=blockIdx.x;
    const int local=p-first;
    const int end=vr+(local>=0 && local<count?rows:0);
    for(int j=threadIdx.x;j<end;j+=blockDim.x) {
        Node a=node(charts[p](uv[2*j],uv[2*j+1]),w[j],bad);
        if(j<vr) {
            base[p*vr+j]=a;
            put(xyz+3ull*(p*vr+j),a.x);
        } else mid[size_t(local)*rows+(j-vr)]=a;
    }
}

__device__ inline Vec point(const double* xyz,size_t i) {
    xyz+=3*i;
    return {xyz[0],xyz[1],xyz[2]};
}

template<class Nodes>
__global__ void bounds(Layout layout,Nodes base,Nodes mid,
        const int* offsets,const int* types,Ball* balls,Candidate* candidates,int* bad,int first,int count,
        const double* local_balls=nullptr,const double* vertices=nullptr,int ikernel=0) {
    const int p=blockIdx.x, nb=layout.ball[4];
    const int local=p-first;
    const bool active=local>=0 && local<count;
    if(active && vertices) {
        const Vec a=point(vertices,3*p),b=point(vertices,3*p+1),d=point(vertices,3*p+2);
        const double area=.5*sqrt(square(cross(diff(b,a),diff(d,a))));
        const bool stokes3=ikernel>=10 && ikernel<=12;
        if(threadIdx.x==0) {
            const double factor=ikernel==1 ? 1.4:stokes3 ? 1.5:1.35;
            const Vec c=scale(1./3,plus(plus(a,b),d)),z[3]={diff(a,c),diff(b,c),diff(d,c)};
            double r2=area;
            for(int k=0;k<3;++k) {
                r2=fmax(r2,square(z[k]));
                const Vec h=scale(5./12,z[k]);
                const double inner=fmax(fmax(area/6,square(diff(z[k],h))),
                    fmax(square(plus(h,scale(.5,z[(k+1)%3]))),square(plus(h,scale(.5,z[(k+2)%3])))));
                balls[local*nb+k+1]={plus(c,h),factor*factor*inner};
            }
            balls[local*nb]={c,1.4*1.4*r2};
            Vec n{};
            for(int j=0;j<vr;++j) n=plus(n,base[p*vr+j].n);
            if(!finite3(c)||!finite3(unit(n))||!isfinite(r2)) atomicExch(bad,1);
            candidates[p]={{c,INFINITY},0,unit(n)};
        }
        if(layout.levels>2 && threadIdx.x<40) {
            const int k=threadIdx.x;
            const auto *t=pg16_cells[k];
            const Vec u=scale(1./16,diff(b,a)),v=scale(1./16,diff(d,a));
            const Vec h=scale(t[3] ? .5:1./3,plus(u,v));
            const double r2=fmax(fmax(area/256,square(h)),fmax(square(diff(u,h)),square(diff(v,h))));
            const double factor=(stokes3 && k<10 ? 1.35:1.4)*t[2];
            const Vec c=plus(plus(plus(a,scale(t[0],u)),scale(t[1],v)),scale(t[2],h));
            balls[local*nb+k+4]={c,factor*factor*r2};
        }
        return;
    }
    if(active) mid+=size_t(local)*layout.node[4];
    base+=p*vr;
    for(int k=threadIdx.x;active && k<nb;k+=blockDim.x) {
        Vec c{};
        double area=0,r2=0;
        for(int j=offsets[k];j<offsets[k+1];++j) {
            c=plus(c,scale(mid[j].w,mid[j].x));
            area+=mid[j].w;
        }
        c=scale(1./area,c);
        for(int j=offsets[k];j<offsets[k+1];++j) r2=fmax(r2,square(diff(mid[j].x,c)));
        if(types[k]==1) area*=.5;
        r2=(1.4*1.4)*fmax(r2,area);
        if(!(area>0)||!isfinite(r2)||!finite3(c)) atomicExch(bad,1);
        balls[local*nb+k]={c,r2};
    }
    if(threadIdx.x==0) {
        Vec c{},n{};
        for(int j=0;j<vr;++j) {
            c=plus(c,base[j].x);
            n=plus(n,base[j].n);
        }
        c=scale(1./vr,c);
        double radius=0,area=0;
        for(int j=0;j<vr;++j) radius=fmax(radius,square(diff(base[j].x,c)));
        // Other patches participate only as target groups.
        if(!active) {
            candidates[p]={{c,0},sqrt(radius),{}};
            if(!finite3(c)||!isfinite(radius)) atomicExch(bad,1);
            return;
        }
        double r2;
        if(local_balls) {
            // The caller uses this same cutoff for the complementary far sum.
            const double* b=local_balls+4ull*local;
            c={b[0],b[1],b[2]};
            r2=b[3];
        } else {
            for(int j=0;j<layout.node[1];++j) area+=mid[j].w;
            r2=(1.75*1.75)*area;
        }
        if(!finite3(c)||!finite3(unit(n))||!(r2>0)||!isfinite(r2)||!isfinite(radius)) atomicExch(bad,1);
        candidates[p]={{c,r2},sqrt(radius),unit(n)};
    }
}

// Return -1 for far, 0..3 for mid or 4 for near. Self is appended separately.
__device__ inline int classify(Vec x,const Candidate& src,const Ball* balls,Layout layout) {
    if(square(diff(x,src.b.c))>=src.b.r2) return -1;
    for(int l=0;l<layout.levels;++l) {
        int k=layout.ball[l];
        for(;k<layout.ball[l+1];++k)
            if(square(diff(x,balls[k].c))<balls[k].r2) break;
        if(k==layout.ball[l+1]) return l;
    }
    return 4;
}

// A target group is only a spatial rejection aid. Membership never implies
// self for independent targets. The chart path uses its original VR ranges.
struct Targets {
    int n;
    const double* xyz;
    const Candidate* groups;
    const int2* ranges;
    __device__ int2 self(int p) const {return ranges?ranges[p]:make_int2(p*vr,vr);}
    __device__ Vec operator[](int i) const {return point(xyz,i);}
};

constexpr int warps=5;
// Count, then scatter with the same stable warp prefixes. Only a mask of
// candidate target patches is needed. There is no P x N interaction table.
template<bool write>
__global__ void route(int groups,int first,Layout layout,const Candidate* candidates,Targets targets,
        const Ball* balls,int4* counts,Totals* sizes,const int* mid_ptr,const int* offsets,
        int* mid,int* close) {
    const int p=blockIdx.x, j=threadIdx.x, warp=j/32, lane=j%32;
    const auto src=candidates[first+p];
    const int2 self=targets.self(first+p);
    balls+=p*layout.ball[4];
    __shared__ int scan[5][warps],next[5];
    __shared__ unsigned mask;
    if(j<5) next[j]=write?(j<4?mid_ptr[4*p+j]:offsets[p]):0;
    for(int tile=0;tile<groups;tile+=32) {
        if(warp==0) {
            int t=tile+lane;
            bool keep=false;
            if(t<groups && !(t*vr>=self.x && (t+1)*vr<=self.x+self.y)) {
                const auto dst=targets.groups[t];
                double limit=sqrt(src.b.r2)+dst.target_radius;
                keep=square(diff(dst.b.c,src.b.c))<=limit*limit*(1.+1e-14);
            }
            unsigned group=__ballot_sync(0xffffffffu,keep);
            if(!lane) mask=group;
        }
        __syncthreads();
        unsigned remaining=mask;
        __syncthreads();
        while(remaining) {
            int t=tile+__ffs(remaining)-1;
            remaining&=remaining-1;
            int id=t*vr+j;
            bool active=j<vr && id<targets.n && (id<self.x || id>=self.x+self.y);
            int l=active?classify(targets[id],src,balls,layout):-1;
            int rank=0;
            for(int k=0;k<5;++k) {
                unsigned votes=__ballot_sync(0xffffffffu,l==k);
                if(l==k) rank=__popc(votes&((1u<<lane)-1));
                if(lane==0) scan[k][warp]=__popc(votes);
            }
            __syncthreads();
            if(j<5) {
                int cur=next[j];
                for(int w=0;w<warps;++w) {
                    int n=scan[j][w];
                    scan[j][w]=cur;
                    cur+=n;
                }
                next[j]=cur;
            }
            __syncthreads();
            if(write && l>=0) (l<4?mid:close)[scan[l][warp]+rank]=id;
            __syncthreads();
        }
    }
    if(!write && j==0) {
        counts[p]=make_int4(next[0],next[1],next[2],next[3]);
        int rows=0;
        for(int l=0;l<4;++l) if(next[l]) rows+=layout.node[l+1]-layout.node[l];
        sizes[p]={next[0]+next[1]+next[2]+next[3],rows,next[4]+self.y};
    }
    if(write) for(int k=j;k<self.y;k+=blockDim.x) close[next[4]+k]=self.x+k;
}

template<class T,class Nodes>
__global__ void pack_mid(Layout layout,const int* mid_ptr,const int4* regions,Targets targets,Nodes mid,
        const int* ids,T* x,T* n,T* w,T* tx,T* axes) {
    const int p=blockIdx.x,j=threadIdx.x;
    const int* ptr=mid_ptr+4*p;
    if(ptr[4]==ptr[0]) return;
    mid+=size_t(p)*layout.node[4];
    __shared__ Vec center,u,v,normal;
    if constexpr(std::is_same_v<T,float>) {
        if(!j) {
            Vec c{},a{};
            int nr=0;
            for(int l=0;l<4;++l) if(ptr[l+1]>ptr[l])
                for(int i=layout.node[l];i<layout.node[l+1];++i) {
                    c=plus(c,mid[i].x);
                    a=plus(a,mid[i].n);
                    ++nr;
                }
            center=scale(1./nr,c);
            normal=square(a)>0?unit(a):Vec{0,0,1};
            Vec axis=fabs(normal.x)<.7?Vec{1,0,0}:Vec{0,1,0};
            u=unit(cross(normal,axis));
            v=cross(normal,u);
            put(axes+9ull*p,u);
            put(axes+9ull*p+3,v);
            put(axes+9ull*p+6,normal);
        }
        __syncthreads();
    }
    auto local=[&](Vec a,bool position) {
        if constexpr(std::is_same_v<T,float>) {
            if(position) a=diff(a,center);
            return Vec{dot(a,u),dot(a,v),dot(a,normal)};
        } else return a;
    };
    int row=regions[4*p].x;
    for(int l=0;l<4;++l) if(ptr[l+1]>ptr[l]) {
        int nr=layout.node[l+1]-layout.node[l];
        for(int k=j;k<nr;k+=blockDim.x) {
            Node a=mid[layout.node[l]+k];
            put(x+3ull*(row+k),local(a.x,true));
            put(n+3ull*(row+k),local(a.n,false));
            w[row+k]=T(a.w);
        }
        row+=nr;
    }
    for(int k=ptr[0]+j;k<ptr[4];k+=blockDim.x)
        put(tx+3ull*k,local(targets[ids[k]],true));
}

// A chart may overload edge_sample(chart,e,t) by ADL to use a direct
// parametrization. The default differentiates the reference triangle.
template<class Chart>
__device__ EdgeSample edge_sample(const Chart& chart,int e,double s) {
    double t=(1.+s)*.5;
    auto sample=chart(e==0?0:e==1?t:1.-t,e==0?1.-t:e==1?0:t);
    return {sample.x,scale(.5,e==0?scale(-1,sample.dv):e==1?sample.du:diff(sample.dv,sample.du))};
}

template<class T> struct Close {
    T *sx,*snx,*sw,*vertices,*edge,*deriv,*tx,*root_sx,*coeff,*sxbd,*dsxbd,*ends,*gauge;
};
template<class Chart> struct ChartBoundary {
    const Chart* charts;
    const double* param;
    __device__ Vec vertex(int p,int j) const {return charts[p](double(j==1),double(j==2)).x;}
    __device__ EdgeSample sample(int p,int e,int i) const {return edge_sample(charts[p],e,param[i]);}
};

template<class T,class Nodes,class Boundary>
__global__ void pack_close(Boundary boundary,Nodes base,Targets targets,const Candidate* candidates,
        const int* offsets,int* self,const int* ids,int n,const double* leg,
        Close<T> out,int* bad,int first) {
    const int p=blockIdx.x,j=threadIdx.x,q=29*n;
    const auto src=candidates[p];
    Vec origin{};
    if constexpr(std::is_same_v<T,float>) origin=src.b.c;
    if(j==0) put(out.gauge+3*p,src.gauge);
    if(j<vr) {
        const auto node=base[(first+p)*vr+j];
        put(out.sx+3ull*(p*vr+j),diff(node.x,origin));
        put(out.snx+3ull*(p*vr+j),node.n);
        out.sw[p*vr+j]=T(node.w);
    }
    for(int k=offsets[p]+j;k<offsets[p+1];k+=blockDim.x) {
        self[k]=(k>=offsets[p+1]-targets.self(first+p).y);
        put(out.tx+3ull*k,diff(targets[ids[k]],origin));
    }
    if(j<3) {
        Vec x=diff(boundary.vertex(first+p,j),origin);
        if(!finite3(x)) atomicExch(bad,1);
        put(out.vertices+9*p+3*j,x);
        put(out.ends+18*p+6*j+3,x);
        put(out.ends+18*p+6*((j+1)%3),x);
    }
    __shared__ Vec base_edge[3*24];
    for(int k=j;k<3*q;k+=blockDim.x) {
        const int e=k/q,i=k%q;
        auto sample=boundary.sample(first+p,e,i);
        Vec x=diff(sample.x,origin),dx=sample.dx;
        if(!finite3(x)||!finite3(dx)) atomicExch(bad,1);
        put(out.sxbd+3ull*(size_t(p)*3*q+k),x);
        put(out.dsxbd+3ull*(size_t(p)*3*q+k),dx);
        if(i<n) {
            base_edge[e*n+i]=x;
            put(out.edge+3ull*((3*p+e)*n+i),x);
            put(out.deriv+3ull*((3*p+e)*n+i),dx);
            for(int a=0;a<3;++a) out.root_sx[((3*p+e)*3+a)*n+i]=T(component(x,a));
        }
    }
    __syncthreads();
    if(j<144) {
        int e=j/48,a=(j/16)%3,k=j%16;
        double c=0;
        for(int i=0;i<n;++i) c+=leg[n*i+k]*component(base_edge[e*n+i],a);
        out.coeff[p*144+j]=T(c);
    }
}

template<class T> Close<T> allocate_close(Geometry<T>& g) {
    const size_t p=g.patches,n=g.order;
    g.sx.resize(3*vr*p);
    g.snx.resize(3*vr*p);
    g.sw.resize(vr*p);
    g.vertices.resize(9*p);
    g.edge.resize(9*n*p);
    g.deriv.resize(9*n*p);
    g.tx.resize(3ull*g.close_ids.size());
    g.root_sx.resize(9*n*p);
    g.coeff.resize(144*p);
    g.sxbd.resize(9*29*n*p);
    g.dsxbd.resize(9*29*n*p);
    g.ends.resize(18*p);
    g.gauge.resize(3*p);
    return {g.sx.data(),g.snx.data(),g.sw.data(),g.vertices.data(),g.edge.data(),g.deriv.data(),g.tx.data(),
            g.root_sx.data(),g.coeff.data(),g.sxbd.data(),g.dsxbd.data(),g.ends.data(),g.gauge.data()};
}

inline void require(bool ok,const char* why) {
    if(!ok) throw std::invalid_argument(why);
}
inline bool finite(const Real& x) {
    return std::all_of(x.begin(),x.end(),[](double a){return std::isfinite(a);});
}
struct Tables {
    Layout layout{};
    Real uv,w;
    Int offsets{0},types;
    explicit Tables(const Rules& r):uv(r.vr_uv),w(r.vr_w) {
        require(uv.size()==2*vr&&w.size()==vr&&finite(uv)&&finite(w),"invalid VR16 rule");
        auto n=r.param.size()/29;
        require((n==16||n==24)&&r.param.size()==29*n&&r.leg.size()==n*n&&finite(r.param)
                &&finite(r.leg)&&std::all_of(r.param.begin(),r.param.end(),[](double x){return std::abs(x)<=1;}),
                "invalid GL rule");
        for(int l=0;l<4;++l) {
            const auto& a=r.mid[l];
            require(!a.weight.empty()&&a.weight.size()<=INT_MAX/vr-w.size()&&
                    a.uv.size()==2*a.weight.size()&&finite(a.uv)&&finite(a.weight),"invalid mid rule");
            require(!a.types.empty()&&a.offsets.size()==a.types.size()+1&&a.offsets.front()==0&&
                    a.offsets.back()==int(a.weight.size()),"invalid offsets");
            for(size_t k=0;k<a.types.size();++k) {
                require(a.offsets[k+1]>a.offsets[k],"empty subregion");
                offsets.push_back(layout.node[l]+a.offsets[k+1]);
            }
            types.insert(types.end(),a.types.begin(),a.types.end());
            uv.insert(uv.end(),a.uv.begin(),a.uv.end());
            w.insert(w.end(),a.weight.begin(),a.weight.end());
            layout.node[l+1]=int(w.size())-vr;
            layout.ball[l+1]=int(types.size());
        }
    }
};

// Shared count, prefix scan, scatter and packing for both input formats.
template<class T,class Nodes,class Boundary>
void finish(Geometry<T>& g,Layout layout,Nodes base,Nodes mid,const Candidate* candidates,
            const Ball* balls,Targets targets,Boundary boundary,const double* leg,Array<int>& bad,int first) {
    const int p=g.patches,total=(targets.n+vr-1)/vr;
    Array<int4> counts(p);
    Array<Totals> sizes(p);
    require(!bad.host()[0],"invalid map, normal or area");
    route<false><<<p,32*warps>>>(total,first,layout,candidates,targets,balls,
                                 counts.data(),sizes.data(),nullptr,nullptr,nullptr,nullptr);
    check(cudaGetLastError());
    const auto prefix=scan(sizes);
    Totals totals;
    check(cudaMemcpy(&totals,prefix.data()+p-1,sizeof(totals),cudaMemcpyDeviceToHost));
    checked_totals(totals);
    const size_t pairs=totals.mid,rows=totals.rows,m=totals.close;
    g.mid_ptr.resize(4*p+1);
    g.offsets.resize(p+1);
    g.regions.resize(4*p);
    g.mid_ids.resize(pairs);
    g.close_ids.resize(m);
    g.self.resize(m);
    describe<<<(p+127)/128,128>>>(p,layout,counts.data(),prefix.data(),
                                   g.mid_ptr.data(),g.offsets.data(),g.regions.data());
    check(cudaGetLastError());
    route<true><<<p,32*warps>>>(total,first,layout,candidates,targets,balls,
                                nullptr,nullptr,g.mid_ptr.data(),g.offsets.data(),
                                g.mid_ids.data(),g.close_ids.data());
    check(cudaGetLastError());
    g.mid_sx.resize(3*rows);
    g.mid_snx.resize(3*rows);
    g.mid_sw.resize(rows);
    g.mid_tx.resize(3*pairs);
    if(pairs) {
        if constexpr(std::is_same_v<T,float>) g.mid_axes.resize(9ull*p);
        pack_mid<<<p,256>>>(layout,g.mid_ptr.data(),g.regions.data(),targets,mid,
                            g.mid_ids.data(),g.mid_sx.data(),g.mid_snx.data(),g.mid_sw.data(),g.mid_tx.data(),g.mid_axes.data());
        check(cudaGetLastError());
    }
    if(!m) return;
    auto out=allocate_close(g);
    pack_close<<<p,256>>>(boundary,base,targets,candidates+first,g.offsets.data(),g.self.data(),
                          g.close_ids.data(),g.order,leg,out,bad.data(),first);
    check(cudaGetLastError());
    require(!bad.host()[0],"invalid edge geometry");
}

} // namespace detail

// Blocking setup on the current GPU. Chart is trivially copyable and maps
// (u,v) to Sample in device code. Target order is the concatenation of VR
// nodes in patch order. Call batch() only for a host snapshot.
template<class T,class Chart>
Geometry<T> build(const std::vector<Chart>& patches,const Rules& r,int first=0,int count=-1) {
    using namespace detail;
    static_assert(std::is_trivially_copyable_v<Chart>);
    static_assert(std::is_same_v<T,float>||std::is_same_v<T,double>);
    Tables h(r);
    const auto layout=h.layout;
    require(!patches.empty()&&patches.size()<=size_t(INT_MAX/512)&&
            patches.size()*h.types.size()<=INT_MAX,"invalid patch count");
    const int total=int(patches.size()),n=int(r.param.size()/29);
    require(first>=0 && first<total,"invalid first patch");
    const int p=count==-1 ? total-first : count;
    require(p>0 && p<=total-first,"invalid source batch");
    Geometry<T> g;
    check(cudaGetDevice(&g.device));
    g.patches=p;
    g.order=n;
    g.targets=total*vr;
    for(int l=0;l<4;++l) g.mid_nodes[l]=layout.node[l+1]-layout.node[l];
    Array<Chart> charts(patches);
    Array<double> uv(h.uv),weights(h.w),param(r.param),leg(r.leg);
    Array<int> offsets(h.offsets),types(h.types),bad(1);
    Array<Node> base(g.targets),mid(size_t(p)*layout.node[4]);
    Array<Ball> balls(size_t(p)*layout.ball[4]);
    Array<Candidate> candidates(total);
    g.targets_xyz.resize(3ull*g.targets);
    check(cudaMemset(bad.data(),0,sizeof(int)));
    map_nodes<<<total,256>>>(charts.data(),layout.node[4],uv.data(),weights.data(),base.data(),
                         mid.data(),g.targets_xyz.data(),bad.data(),first,p);
    check(cudaGetLastError());
    bounds<<<total,64>>>(layout,base.data(),mid.data(),offsets.data(),types.data(),
                     balls.data(),candidates.data(),bad.data(),first,p);
    check(cudaGetLastError());
    Targets targets{g.targets,g.targets_xyz.data(),candidates.data(),nullptr};
    ChartBoundary<Chart> boundary{charts.data(),param.data()};
    finish(g,layout,base.data(),mid.data(),candidates.data(),balls.data(),targets,
           boundary,leg.data(),bad,first);
    return g;
}
} // namespace pg16
