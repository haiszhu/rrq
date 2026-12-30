// One patch and one target of the order-8 plan, for device code: the order in which it calls
// the headers of the submodules. T is the precision of the fit, the edge integrals and the
// weights. Frames and edge polynomials are always formed in FP64.
#pragma once
#include "rrq8_cuda.h"
#include "patchgeom16/linux_cuda/launch.cuh"
#include "edge_weights8.cuh"
#include "asvestas_solid_angle8.cuh"
#include "steps_vr8.cuh"
#include "helm3d_close_vr8.cuh"
#include <cstddef>

namespace rrq8 {
constexpr int nv=RRQ8_NODES,ng=24,levels=RRQ8_LEVELS,classes=pg8::classes;
constexpr double pi=3.141592653589793238462643383279502884;
using lp8::helmholtz; using lp8::stokes; using lp8::traction; using lp8::inputs; using lp8::outputs; using lp8::parts; using lp8::row_size;
using qa8::Layer; using qa8::Lane; using qa8::fit_of; using qa8::tensor_of; using qa8::densities; using qa8::local; using line8::Tensor;
static_assert(int(lp8::sto3ddlpn)==RRQ8_STO_DLPN && int(lp8::helm3ddlp)==RRQ8_HELM_DLP && int(lp8::lap3ddlpn)==RRQ8_LAP_DLPN);
static_assert(pg8::levels==levels && qa8::nf==RRQ8_FIT_NODES);

// The tables of the fit and the edges in the precision of the setup
template<class T> struct Tables {
    qa8::Tables<T> fit;
    T gl[8],wgl[8],bary[8],swap[8][8];
    explicit Tables(const rrq8_cuda_tables& t)
    {
        const auto copy=[](const auto& a,auto& b) {
            static_assert(sizeof a/sizeof(double)==sizeof b/sizeof(T));
            const double *from=reinterpret_cast<const double*>(&a);
            T *to=reinterpret_cast<T*>(&b);
            for(size_t i=0;i<sizeof a/sizeof(double);++i) to[i]=T(from[i]);
        };
        qa8::harmonic_steps(fit.steps);
        copy(t.koorn_u,fit.koorn_u); copy(t.koorn_v,fit.koorn_v); copy(t.fit_interp,fit.fit_interp); copy(t.fit_modes,fit.fit_modes);
        copy(t.gl,gl); copy(t.wgl,wgl); copy(t.bary,bary); copy(t.swap,swap);
    }
};

// False if the patch is degenerate.
__device__ inline bool make_patch(const rrq8_cuda_tables& t,pg8::Nodes g,Patch<double>& p)
{
    if(!pg8::frame({t.mid_w,t.corners,t.edge_p,t.edge_dp,t.on_surface},g,p.frame)) return false;   // the first mid rule is VR8
    for(int k=0;k<3;++k) rf8::fit_edge(t.legendre,p.frame.edge+8*k,p.edge[k]);
    sa8::project(t.gl,t.legendre,p.frame.q,p.frame.edge,p.axes);
    return true;
}

// The Jacobian times the normal jn(3,36) of g, on the side of the normals snx, and then the patch.
// 0, or 1 if it is degenerate and 2 if the CPU would cut it.
__device__ inline int load_patch(const rrq8_cuda_tables& t,const double *snx,const double *du,const double *dv,pg8::Nodes g,double *jn,Patch<double>& p)
{
    double orient=0;
    for(int l=0;l<nv;++l) { pg8::cross(du+3*l,dv+3*l,jn+3*l); orient+=pg8::dot(jn+3*l,snx+3*l); }
    if(orient<0) for(int k=0;k<3*nv;++k) jn[k]=-jn[k];
    if(!(fabs(orient)>0) || !make_patch(t,g,p)) return 1;
    return pg8::bent(t.corners,g.sx,du,dv) ? 2:0;
}

// The integrals of one target: left(integrals), the tensors w of the edges, and the
// target x and its normal a in the local frame. Returns the number of missing roots.
template<class T,int kernel>
__device__ inline int pair_integrals(const Tables<T>& tab,const Patch<T>& p,const T *tables,const double *target,const double *normal,bool self,
    T *x,T *a,T (*w)[ng],T *left)
{
    constexpr Tensor tensor=tensor_of(kernel);
    const pg8::Frame<T>& f=p.frame;
    to_local(f,target,x);
    if constexpr(traction(kernel)) for(int k=0;k<3;++k) a[k]=T(pg8::dot(f.rotation[k],normal));
    line8::Weights<T> e;
    T omega;
    int failures=line8::ssq_weights(tab.gl,tab.wgl,tab.swap,f.edge,p.edge,x,line8::power(tensor),e);
    failures+=sa8::solid_angle(tab.gl,tab.wgl,f.edge,f.end,p.axes,x,e.w1,e.swap,e.z,e.rfc,omega);
    if(self) omega+=T(2*pi);
    if constexpr(tensor!=Tensor::none) line8::tensor_weights<T,tensor>(tab.gl,tab.bary,f.edge,x,a,e,w);
    qa8::target_integrals<T,fit_of(kernel)>(tables,x,e.w1,w,omega,left);
    return failures;
}

// The potential u(outputs) of one target from the fit of its density, for the kernels
// with densities(kernel)<36. Returns the number of missing roots.
template<class T,int kernel>
__device__ inline int pair_value(const Tables<T>& tab,const Patch<T>& p,const T *tables,const T *coef,const double *target,bool self,T *u)
{
    constexpr Layer layer=fit_of(kernel);
    constexpr int M=densities(kernel),nw=line8::components(tensor_of(kernel));
    T x[3],a[3],left[qa8::integrals(layer)],w[nw ? nw:1][ng],h[qa8::rows(layer)][M];
    const int failures=pair_integrals<T,kernel>(tab,p,tables,target,nullptr,self,x,a,w,left);
    qa8::fields<T,layer,M>(coef,left,h);
    if constexpr(kernel==RRQ8_STO_SLP) qa8::sto3dslp_velocity(local(p.frame),x,h,u);
    else for(int k=0;k<qa8::rows(layer);++k) u[k]=h[k][0];
    return failures;
}

// One target of a patch: row(36,inputs,outputs) or row(2,36,outputs) for the
// Helmholtz kernels, in global axes. Returns the number of missing roots.
template<class T,class A,int kernel>
__device__ inline int pair_row(const Tables<T>& tab,const Patch<T>& p,const T *tables,const T *coef,const T *maps,
    const double *target,const double *normal,bool self,lp8::Complex<T> wave,Lane<A> row)
{
    constexpr Layer layer=fit_of(kernel);
    constexpr int nw=line8::components(tensor_of(kernel));
    const pg8::Frame<T>& f=p.frame;
    T x[3],a[3]={0,0,0},left[qa8::integrals(layer)],w[nw ? nw:1][ng],lap[qa8::rows(layer)][nv];
    const int failures=pair_integrals<T,kernel>(tab,p,tables,target,normal,self,x,a,w,left);
    qa8::nodal_rows<T,layer>(tab.fit,coef,left,lap);
    if constexpr(stokes(kernel)) qa8::sto3d_rows<T,A,layer>(local(f),maps,x,a,lap,w,row);
    else if constexpr(helmholtz(kernel)) {
        const T y[3]={T(target[0]-f.center[0]),T(target[1]-f.center[1]),T(target[2]-f.center[2])};
        lp8::helm3d_rows<T,kernel,nv>(y,f.y,f.normal,f.weight,wave,lap,row);
    } else for(int k=0;k<qa8::rows(layer);++k) for(int j=0;j<nv;++j) row[size_t(k)*nv+j]=A(lap[k][j]);
    return failures;
}
}
