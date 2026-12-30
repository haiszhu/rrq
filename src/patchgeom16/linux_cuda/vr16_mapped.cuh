#pragma once
#include "vr16.cuh"

namespace pg16 {
// Host views, column major. R=sum(nodes), B=sum(groups), q=29*order.
// Each mapped level and its subregions are contiguous within each source.
struct MappedSources {
    int patches,order;
    const int *nodes,*groups,*offsets,*types; // (4), (4), (B+1), (B)
    const double *sx,*snx,*sw;                // (3,136,P), (3,136,P), (136,P)
    const double *vertices,*edge,*deriv;      // (3,3,P), twice (3,q,3,P) or (3,order,3,P) with refine
    const double *mid_sx,*mid_snx,*mid_sw;    // (3,R,P), (3,R,P), (R,P)
    const double *leg;                        // (order,order)
    const double *ball=nullptr;               // optional (4,P) center and squared local radius
    const double *refine=nullptr;             // optional (q,order) for edges supplied at the base rule
    int levels=4;                             // use only the first levels. Supply all four rules
};
// Shared interpolation and reference weights use L1,L2,L3,L4 order.
// Derivatives are with respect to the reference triangle (du cross dv).
struct Upsampling {
    const double *du,*dv;     // (3,136,P) each
    const double *interp;     // four consecutive (nodes[l],136) matrices
    const double *weight;     // (R) reference weights before the Jacobian
};
struct TargetPoints {
    int count;
    const double* xyz;                        // (3,count)
    const int *self0,*nself;                  // (P) zero-based, or both null
};

namespace detail {
struct NodeView {
    const double *x,*n,*w;
    __device__ Node operator[](size_t i) const {return {point(x,i),point(n,i),w[i]};}
    __device__ void operator+=(size_t i) { x+=3*i; n+=3*i; w+=i; }
};
struct NodeStorage {
    Array<double> x,n,w;
    NodeStorage()=default;
    NodeStorage(const double* sx,const double* snx,const double* sw,size_t count)
        :x(sx,3*count),n(snx,3*count),w(sw,count) {}
    NodeView view() const {return {x.data(),n.data(),w.data()};}
};
// One source per block. Stage the nine VR columns once, then stream
// contiguous rows of each level's column-major P(n,136). Accumulate
// the two tangents before taking the cross product and normalizing.
static __global__ void upsample(Layout layout,const double* x,const double* du,const double* dv,
        const double* interp,const double* ref,double* mx,double* mn,double* mw,int* bad,const int4* regions=nullptr) {
    const int p=blockIdx.x;
    // Cancel row-sum error on the global translation as in pg_upsample_r64.
    const Vec origin=point(x,p*vr);
    __shared__ double source[9][vr];
    for(int i=threadIdx.x;i<vr;i+=blockDim.x) {
        const size_t j=3ull*(p*vr+i);
        #pragma unroll
        for(int a=0;a<3;++a) {
            source[a][i]=x[j+a]-component(origin,a);
            source[a+3][i]=du[j+a];
            source[a+6][i]=dv[j+a];
        }
    }
    __syncthreads();
    for(int l=0;l<4;++l) {
        if(regions && !regions[4*p+l].w) continue;
        const int offset=layout.node[l],n=layout.node[l+1]-offset;
        const double* matrix=interp+size_t(offset)*vr;
        for(int i=threadIdx.x;i<n;i+=blockDim.x) {
            double geo[9]{};
            #pragma unroll 4
            for(int k=0;k<vr;++k) {
                const double coeff=matrix[k*n+i];
                #pragma unroll
                for(int a=0;a<9;++a)
                    geo[a]=__fma_rn(coeff,source[a][k],geo[a]);
            }
            Sample s{plus(origin,{geo[0],geo[1],geo[2]}),{geo[3],geo[4],geo[5]},{geo[6],geo[7],geo[8]}};
            const Node v=node(s,ref[offset+i],bad);
            const size_t j=size_t(p)*layout.node[4]+offset+i;
            put(mx+3*j,v.x);
            put(mn+3*j,v.n);
            mw[j]=v.w;
        }
    }
}

static __global__ void float_table(const double* src,float* dst,unsigned n,int* bad) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        const float v=float(src[i]);
        if(!isfinite(v)) atomicExch(bad,1);
        dst[i]=v;
    }
}

template<class T>
void expand(const MappedSources& a,const Upsampling& v,Layout layout,NodeView base,
            NodeStorage& mid,Array<T>& table,int* bad) {
    const size_t rows=layout.node[4],count=size_t(a.patches)*rows;
    Array<double> du(v.du,3ull*vr*a.patches),dv(v.dv,3ull*vr*a.patches);
    Array<double> interp(v.interp,vr*rows),ref(v.weight,rows);
    mid.x.resize(3*count);
    mid.n.resize(3*count);
    mid.w.resize(count);
    upsample<<<a.patches,256>>>(layout,base.x,du.data(),dv.data(),interp.data(),ref.data(),
                                mid.x.data(),mid.n.data(),mid.w.data(),bad);
    check(cudaGetLastError());
    // Retain P for density evaluation. The FP32 plan casts it only once.
    if constexpr(std::is_same_v<T,double>) {
        table=std::move(interp);
    } else {
        table.resize(interp.size());
        float_table<<<(interp.size()+255)/256,256>>>(interp.data(),table.data(),unsigned(interp.size()),bad);
        check(cudaGetLastError());
    }
}

struct SampledBoundary {
    const double *vertices,*edge,*deriv,*sx,*refine;
    int rows;
    __device__ Vec vertex(int p,int j) const {return point(vertices,3*p+j);}
    __device__ EdgeSample sample(int p,int e,int i) const {
        const size_t k=size_t(3*p+e)*rows;
        if(i<rows) return {point(edge,k+i),point(deriv,k+i)};
        // As in the CPU fit, interpolate displacements from the first VR node.
        // Tangents already use the full edge parameter, including on subpanels.
        const Vec origin=point(sx,p*vr);
        Vec x{},dx{};
        for(int j=0;j<rows;++j) {
            const double w=refine[j*(29*rows)+i];
            x=plus(x,scale(w,diff(point(edge,k+j),origin)));
            dx=plus(dx,scale(w,point(deriv,k+j)));
        }
        return {plus(origin,x),dx};
    }
};
static __global__ void check_nodes(NodeView base,NodeView mid,int rows,int* bad) {
    const int p=blockIdx.x;
    for(int i=threadIdx.x;i<vr+rows;i+=blockDim.x) {
        const Node a=i<vr?base[p*vr+i]:mid[size_t(p)*rows+(i-vr)];
        if(!finite3(a.x)||!finite3(a.n)||!(square(a.n)>0)||!isfinite(a.w)) atomicExch(bad,1);
    }
}

// Consecutive groups may include unrelated patches and a short final group.
static __global__ void target_bounds(const double* x,int n,Candidate* dst,int* bad) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=(n+vr-1)/vr) return;
    const int first=k*vr,count=min(vr,n-first);
    Vec c{};
    for(int i=0;i<count;++i) c=plus(c,point(x,first+i));
    c=scale(1./count,c);
    double r2=0;
    for(int i=0;i<count;++i) r2=fmax(r2,square(diff(point(x,first+i),c)));
    if(!finite3(c)||!isfinite(r2)) atomicExch(bad,1);
    dst[k]={{c,0},sqrt(r2),{}};
}

inline Layout mapped_layout(const MappedSources& a,const Upsampling* v) {
    require(a.patches>0 && a.patches<=INT_MAX/512 && (a.order==16 || a.order==24),
            "invalid patch count or GL order");
    require(a.nodes && a.groups && a.offsets && a.types && a.offsets[0]==0,"missing mid rule or bad start");
    require(a.sx && a.snx && a.sw,"missing VR geometry");
    if(v) {
        require(v->du && v->dv && v->interp && v->weight,"missing VR derivatives or mid rule");
        require(!a.mid_sx && !a.mid_snx && !a.mid_sw,"ambiguous mid geometry");
    } else require(a.mid_sx && a.mid_snx && a.mid_sw,"missing mapped surface");
    require(a.vertices && a.edge && a.deriv && a.leg,"missing sampled boundary or Legendre rule");
    require(a.levels>0 && a.levels<=4,"invalid number of mid levels");
    Layout layout{};
    layout.levels=a.levels;
    for(int l=0;l<4;++l) {
        require(a.nodes[l]>0 && a.nodes[l]<=INT_MAX/vr-layout.node[l] &&
                a.groups[l]>0 && a.groups[l]<=a.nodes[l],"invalid mid level sizes");
        layout.node[l+1]=layout.node[l]+a.nodes[l];
        layout.ball[l+1]=layout.ball[l]+a.groups[l];
        require(a.offsets[layout.ball[l+1]]==layout.node[l+1],"misaligned mid subregions");
    }
    require(layout.ball[4]<=INT_MAX/a.patches,"too many subregions");
    for(int k=0;k<layout.ball[4];++k)
        require(a.offsets[k+1]>a.offsets[k],"empty or reversed mid subregion");
    return layout;
}

template<class T> Geometry<T> build_sources(const MappedSources& a,const TargetPoints& t,const Upsampling* v) {
    static_assert(std::is_same_v<T,float>||std::is_same_v<T,double>);
    const Layout layout=mapped_layout(a,v);
    const int p=a.patches,n=a.order,nb=layout.ball[4],rows=layout.node[4];
    require(t.count>0 && t.count<=INT_MAX-256 && t.xyz,"invalid target array");
    require(bool(t.self0)==bool(t.nself),"self0 and nself must be supplied together");
    std::vector<int2> ranges(p,make_int2(0,0));
    if(t.self0) for(int i=0;i<p;++i) {
        const int first=t.self0[i],count=t.nself[i];
        require(first>=0 && count>=0 && first<=t.count-count,"invalid self interval");
        ranges[i]=make_int2(first,count);
    }
    Geometry<T> g;
    check(cudaGetDevice(&g.device));
    g.patches=p;
    g.order=n;
    g.targets=t.count;
    std::copy_n(a.nodes,4,g.mid_nodes.begin());
    g.targets_xyz=Array<double>(t.xyz,3ull*t.count);
    Array<int2> self(ranges);
    Array<int> offsets(a.offsets,nb+1),types(a.types,nb),bad(1);
    check(cudaMemset(bad.data(),0,sizeof(int)));
    NodeStorage base(a.sx,a.snx,a.sw,size_t(p)*vr),mid;
    if(v) expand(a,*v,layout,base.view(),mid,g.mid_interp,bad.data());
    else mid=NodeStorage(a.mid_sx,a.mid_snx,a.mid_sw,size_t(p)*rows);
    const int groups=(t.count+vr-1)/vr;
    Array<Candidate> src(p),dst(groups);
    Array<Ball> balls(size_t(p)*nb);
    check_nodes<<<p,256>>>(base.view(),mid.view(),rows,bad.data());
    check(cudaGetLastError());
    Array<double> local_balls(a.ball,a.ball?4ull*p:0);
    bounds<<<p,64>>>(layout,base.view(),mid.view(),offsets.data(),types.data(),
                     balls.data(),src.data(),bad.data(),0,p,local_balls.data());
    check(cudaGetLastError());
    target_bounds<<<(groups+127)/128,128>>>(g.targets_xyz.data(),t.count,dst.data(),bad.data());
    check(cudaGetLastError());
    const int edge_rows=a.refine?n:29*n;
    Array<double> vertices(a.vertices,9ull*p),edge(a.edge,9ull*p*edge_rows),
                  deriv(a.deriv,9ull*p*edge_rows),leg(a.leg,n*n),
                  refine(a.refine,a.refine?29*n*n:0);
    Targets targets{t.count,g.targets_xyz.data(),dst.data(),self.data()};
    SampledBoundary boundary{vertices.data(),edge.data(),deriv.data(),base.x.data(),refine.data(),edge_rows};
    finish(g,layout,base.view(),mid.view(),src.data(),balls.data(),targets,boundary,leg.data(),bad,0);
    if(v && g.mid_ids.empty()) g.mid_interp.resize(0);
    return g;
}
} // namespace detail

template<class T> Geometry<T> build_mapped(const MappedSources& a,const TargetPoints& t) {
    return detail::build_sources<T>(a,t,nullptr);
}

// Set a.mid_sx, a.mid_snx and a.mid_sw to nullptr. Exact sampled edge
// positions, derivatives and vertices follow the same path as build_mapped.
template<class T> Geometry<T> build_upsampled(const MappedSources& a,const TargetPoints& t,const Upsampling& v) {
    return detail::build_sources<T>(a,t,&v);
}
} // namespace pg16
