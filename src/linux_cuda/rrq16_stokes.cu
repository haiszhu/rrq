#include "rrq16_stokes.hpp"
#include "rrq16_close.hpp"
#include "../../external/LineQuaaadrature/src/rootfinder16/linux_cuda/rf16_cuda.h"
#include "../../external/LineQuaaadrature/src/linepot16/linux_cuda/linepot16_cuda.h"
#include "../../external/LineQuaaadrature/src/ssqmoments16/linux_cuda/ssq16_cuda.h"
#include <cub/device/device_scan.cuh>
#include <thrust/complex.h>
#include <type_traits>
#include <climits>

namespace rrq16::detail {
namespace {
constexpr int N=136;
constexpr int block=128;
constexpr double inv4pi=0.079577471545947667884441881686257181;
void check(int err,const char *op) {
    if(err) throw std::runtime_error(std::string("Stokes ")+op+" "+cudaGetErrorString(cudaError_t(err)));
}
template<class T,class D,class F> constexpr auto pick(D d,F f) {
    if constexpr(std::is_same_v<T,double>) return d;
    else return f;
}

// Only the DLP traction's extra edge term uses subpanels. Compact both the
// targets that need a solve and the distinct edges that need storage.
__global__ void mark_quarters(int m,const int *levels,int *row,int *slot) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=unsigned(m)) return;
    int any=0;
    for(int e=0;e<3;e++) {
        const int keep=levels[3*j+e]==4;
        slot[3*j+e]=keep;
        any|=keep;
    }
    row[j]=any;
    if(!j) row[m]=slot[3*m]=0;
}

int scan(int count,int *v) {
    size_t bytes=0;
    check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,v,v,count+1),"size quarter scan");
    pg16::Array<unsigned char> temp(bytes);
    check(cub::DeviceScan::ExclusiveSum(temp.data(),bytes,v,v,count+1),"scan quarters");
    int n=0;
    check(cudaMemcpy(&n,v+count,sizeof(n),cudaMemcpyDeviceToHost),"quarter count");
    return n;
}

template<class T>
__global__ void compact_targets(int patches,const int *offsets,const int *row,const int *levels,
        const T *tx,int *slot,int *off,T *targets) {
    const int p=blockIdx.x;
    if(!threadIdx.x) {
        off[p]=row[offsets[p]];
        if(p+1==patches) off[patches]=row[offsets[patches]];
    }
    for(int j=offsets[p]+threadIdx.x;j<offsets[p+1];j+=blockDim.x) {
        if(row[j]!=row[j+1]) for(int c=0;c<3;c++) targets[3*row[j]+c]=tx[3*j+c];
        for(int e=0;e<3;e++) if(levels[3*j+e]!=4) slot[3*j+e]=-1;
    }
}

// One quarter of each of the three source edges per pass. The original
// level-2 samples are exact. Interpolate only the nested quadrature rules.
template<class T>
__global__ void quarter_geometry(int n,int quarter,const T *src,const T *leg,const T *interp,
        T *root,T *coeff,T *all) {
    const int q=n*29;
    const size_t p=blockIdx.x;
    for(int i=threadIdx.x;i<3*3*q;i+=blockDim.x) {
        const int c=i%3, j=i/3%q;
        const size_t e=p*3+i/(3*q);
        const T *x=src+3*(e*q+(quarter+1)*n)+c;
        T v=0;
        if(j<n) {
            v=x[3*j];
            root[(3*e+c)*n+j]=v;
            if(j<16) {
                T a=0;
                for(int k=0;k<n;k++) a=fma(leg[k*n+j],x[3*k],a);
                coeff[(3*e+c)*16+j]=a;
            }
        } else {
            for(int k=0;k<n;k++)
                v=fma(interp[(std::is_same_v<T,float> ? j*n+k : k*q+j)],x[3*k],v);
        }
        all[9*q*p+i]=v;
    }
}
// The root API solves all three edges of each compact target. Unused
// lanes are padding. Route them to the regular rule and exclude them
// from root failures and fallback counts. No active status is changed.
__global__ void discard_padding(int m,const int *row,const int *slot,int *codes,int *levels) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=unsigned(m) || row[j]==row[j+1]) return;
    for(int e=0;e<3;e++) if(slot[3*j+e]<0) {
        const int i=3*row[j]+e;
        codes[i]=1;
        levels[i]=0;
    }
}

template<class T>
__global__ void barycentric_weights(int n,const T *gl,T *lambda) {
    const int k=threadIdx.x;
    T prod=1;
    for(int i=0;i<n;i++) if(i!=k) prod*=gl[k]-gl[i];
    lambda[k]=1/prod;
}

template<class T>
__global__ void retain_quarters(int m,int n,int quarter,const int *row,const int *slot,
        const T *w3,T *all,const T *w5,T *fifth,const int *levels,const T *roots,T *z) {
    for(size_t i=blockDim.x*blockIdx.x+threadIdx.x;i<size_t(m)*3*n;i+=size_t(blockDim.x)*gridDim.x) {
        const int k=i%n, h=i/n, a=slot[h];
        if(a<0) continue;
        const size_t dst=size_t(a)*4+quarter, src=size_t(row[h/3])*3+h%3;
        all[dst*n+k]=w3[src*n+k];
        fifth[dst*n+k]=w5[src*n+k];
        if(!k) {
            z[2*dst]=levels[src]==4 ? roots[2*src] : 0;
            z[2*dst+1]=levels[src]==4 ? roots[2*src+1] : 0;
        }
    }
}
}

template<class T>
int Stokes<T>::quarters(bool fifth,int patches,int n,int m,const int *offsets,const int *levels,
        const T *tx,const T *sxbd,const T *dsxbd,const T *gl,const T *leg,
        const T *interp,const T *wparam,const T *hi,const T *lo) {
    if(m>=(INT_MAX/3)) throw std::length_error("too many Stokes close edges");
    // Retain the five original boundary panels per edge for density traces.
    boundary.resize(size_t(patches)*9*5*n);
    check(cudaMemcpy2D(boundary.data(),15*n*sizeof(T),sxbd,87*n*sizeof(T),15*n*sizeof(T),
                       size_t(patches)*3,cudaMemcpyDeviceToDevice),"copy boundary");
    tangent.resize(size_t(patches)*9*5*n);
    check(cudaMemcpy2D(tangent.data(),15*n*sizeof(T),dsxbd,87*n*sizeof(T),15*n*sizeof(T),
                       size_t(patches)*3,cudaMemcpyDeviceToDevice),"copy tangents");
    // The barycentric rule of the parent edges and the quarters.
    gl_nodes.resize(n);
    lambda.resize(n);
    check(cudaMemcpy(gl_nodes.data(),gl,n*sizeof(T),cudaMemcpyDeviceToDevice),"edge nodes");
    barycentric_weights<<<1,n>>>(n,gl,lambda.data());
    check(cudaGetLastError(),"barycentric weights");
    int fallback=0;
    if constexpr(std::is_same_v<T,double>) {
        if(!fifth) return 0;
        slot.resize(3ull*m+1);
        pg16::Array<int> row(m+1);
        mark_quarters<<<(m+255)/256,256>>>(m,levels,row.data(),slot.data());
        check(cudaGetLastError(),"mark quarters");
        const int count=scan(m,row.data()), edges=scan(3*m,slot.data());
        pg16::Array<int> off(patches+1);
        Array targets(3ull*count);
        compact_targets<<<patches,block>>>(patches,offsets,row.data(),levels,tx,slot.data(),off.data(),targets.data());
        check(cudaGetLastError(),"compact quarter pairs");
        if(!count) return 0;
        quarter_w3.resize(size_t(edges)*4*n);
        quarter_w5.resize(size_t(edges)*4*n);
        quarter_z.resize(size_t(edges)*8);
        Array base(9ull*n*patches),coeff(144ull*patches),all(9ull*29*n*patches);
        Array roots(6ull*count),w1(3ull*n*count),w3(3ull*n*count),w5(3ull*n*count);
        pg16::Array<int> codes(3*count),lev(3*count),stat(2);
        auto verify=[&](const int *l) {
            check(cudaMemset(stat.data(),0,2*sizeof(int)),"clear quarter status");
            check(summarize(3*count,codes.data(),l,stat.data()),"quarter status");
            auto result=stat.host();
            if(result[0]) throw std::runtime_error(l?"quarter root failure":"quarter SSQ failure");
            fallback+=result[1];
        };
        for(int q=0;q<4;q++) {
            quarter_geometry<<<patches,256>>>(n,q,sxbd,leg,interp,base.data(),coeff.data(),all.data());
            check(cudaGetLastError(),"map quarters");
            check(rf16_cuda_roots_ssq_r64(patches,n,off.data(),targets.data(),gl,base.data(),coeff.data(),roots.data(),
                        codes.data(),lev.data(),nullptr,nullptr,nullptr,nullptr),"quarter roots");
            discard_padding<<<(m+255)/256,256>>>(m,row.data(),slot.data(),codes.data(),lev.data());
            check(cudaGetLastError(),"skip unused quarter edges");
            verify(lev.data());
            check(linepot16_cuda_uniform5_r64(patches,n,off.data(),targets.data(),all.data(),wparam,
                  interp,lev.data(),w1.data(),w3.data(),w5.data(),nullptr),"quarter uniform Dn");
            check(ssq16_cuda_weights5_r64(patches,n,off.data(),lev.data(),roots.data(),gl,hi,lo,
                  w1.data(),w3.data(),w5.data(),codes.data(),nullptr),"quarter SSQ Dn");
            verify(nullptr);
            retain_quarters<<<patches,256>>>(m,n,q,row.data(),slot.data(),w3.data(),quarter_w3.data(),
                    w5.data(),quarter_w5.data(),lev.data(),roots.data(),quarter_z.data());
            check(cudaGetLastError(),"retain quarter weights");
        }
    }
    return fallback;
}

namespace {
template<class T> struct Vec { T x,y,z; };
template<class T> __device__ Vec<T> load(const T *v) {return {v[0],v[1],v[2]};}
template<class T> __device__ void put(T *v,Vec<T> x) {v[0]=x.x; v[1]=x.y; v[2]=x.z;}
template<class T> __device__ Vec<T> operator+(Vec<T> a,Vec<T> b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
template<class T> __device__ Vec<T> operator-(Vec<T> a,Vec<T> b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
template<class T> __device__ Vec<T> operator*(T k,Vec<T> a) {return {k*a.x,k*a.y,k*a.z};}
template<class T> __device__ T dot(Vec<T> a,Vec<T> b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
template<class T> __device__ Vec<T> cross(Vec<T> a,Vec<T> b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
template<class T> __device__ Vec<T> rotate(const T *R,Vec<T> v) {
    return v.x*load(R)+v.y*load(R+3)+v.z*load(R+6);
}
template<class T>
__global__ void centroid(const T *sx,T *center) {
    const size_t p=blockIdx.x;
    const int c=threadIdx.x;
    T sum=0;
    for(int i=0;i<N;i++) sum+=sx[3*(N*p+i)+c];
    center[3*p+c]=sum/T(N);
}
template<class T>
__global__ void component(const T *sigma,int c,T *mu) {
    const size_t i=N*blockIdx.x+threadIdx.x;
    mu[i]=sigma[3*i+c];
}
template<class T>
__global__ void normalize_trace(int rows,T *v) {
    const size_t count=size_t(gridDim.x)*rows;
    for(int i=threadIdx.x;i<rows;i+=blockDim.x) {
        T *q=v+size_t(blockIdx.x)*rows+i;
        const T inv=rsqrt(q[0]*q[0]+q[count]*q[count]+q[2*count]*q[2*count]);
        // Each component occupies a separate (5*n, 3, patches) slab.
        for(int c=0;c<3;c++) q[c*count]*=inv;
    }
}

template<class T>
void trace_components(const StokesClose<T>& p,const T *a,T *grads,T *edges,
                      const T *sxbd,cudaStream_t stream) {
    if constexpr(std::is_same_v<T,double>) {
        check(qa16_cuda_fit_trace3_r64(p.patches,p.n,p.frame,p.sx,p.snx,sxbd,a,grads,edges,stream),
              "three surface traces");
    } else for(size_t c=0;c<3;c++)
        check(qa16_cuda_fit_trace_r32(p.patches,p.n,p.frame,p.sx,p.snx,sxbd,a+4*N*c*p.patches,
                    grads+3*N*c*p.patches,edges+15*p.n*c*p.patches,stream),"surface trace");
}

template<class T>
__global__ void rotate_density(const T *frame,const T *sigma,T *rhs) {
    const size_t p=blockIdx.x, i=p*N+threadIdx.x;
    put(rhs+3*i,rotate(frame+13*p,load(sigma+3*i)));
}

// Scalar traces of the vector fit use the right quaternion product
// a * [0, -R(:,c)]. Separate scalar solves lose the cross terms.
template<class T>
__global__ void traction_coefficients(const T *frame,const T *fit,T *out) {
    const size_t p=blockIdx.x, i=p*N+threadIdx.x, stride=size_t(N)*gridDim.x;
    const T *a=fit+4*i;
    for(int c=0;c<3;c++) {
        const auto r=load(frame+13*p+3*c);
        T *b=out+4*(i+c*stride);
        b[0]= r.x*a[1]+r.y*a[2]+r.z*a[3];
        b[1]=-r.x*a[0]+r.y*a[3]-r.z*a[2];
        b[2]=-r.x*a[3]-r.y*a[0]+r.z*a[1];
        b[3]= r.x*a[2]-r.y*a[1]-r.z*a[0];
    }
}

// Every FP32 RHS uses the same fixed factor, including both SLP solves.
template<int kind,class T>
cudaError_t stokes_fit(const StokesClose<T>& p,const T *rhs,T *out,cudaStream_t stream) {
    if constexpr(std::is_same_v<T,float>) {
        return qa16_cuda_fit_qr8_r32(p.patches,kind,p.qr8,p.info,rhs,p.snx,p.frame,p.fm,out,stream);
    } else if constexpr(kind==QA16_FIT_SCALAR) {
        return qa16_cuda_lap3ddlp_fit_r64(p.patches,p.grad,rhs,p.lu,p.pivots,p.info,out,stream);
    } else if constexpr(kind==QA16_FIT_VECTOR) {
        return qa16_cuda_vector_fit_r64(p.patches,p.grad,rhs,p.lu,p.pivots,p.info,out,stream);
    } else if constexpr(kind==QA16_FIT_NORMAL) {
        return qa16_cuda_lap3dslpn_fit_r64(p.patches,p.grad,rhs,p.lu,p.pivots,p.info,p.snx,p.frame,out,stream);
    } else {
        static_assert(kind==QA16_FIT_SLP);
        return qa16_cuda_lap3dslp_fit_r64(p.patches,p.grad,rhs,p.lu,p.pivots,p.info,p.snx,p.frame,p.fm,out,stream);
    }
}

template<class T>
void traction_traces(const StokesClose<T>& p,Stokes<T>& scratch,const T *sigma,
                     T *grads,T *edges,cudaStream_t stream) {
    T *rhs=scratch.vector_rhs.data(), *a=scratch.combined.data(), *b=scratch.fits.data();
    rotate_density<<<p.patches,N,0,stream>>>(p.frame,sigma,rhs);
    check(cudaGetLastError(),"rotate traction density");
    check(stokes_fit<QA16_FIT_VECTOR>(p,rhs,a,stream),"traction vector fit");
    traction_coefficients<<<p.patches,N,0,stream>>>(p.frame,a,b);
    check(cudaGetLastError(),"reconstruct traction coefficients");
    trace_components(p,b,grads,edges,scratch.boundary.data(),stream);
}

// One set of translation coefficients per pair. The first three
// columns multiply the Cartesian components, the last the centered fit.
template<class T>
__global__ void combination(int mode,StokesClose<T> b,const T *center,T *weights) {
    const int p=blockIdx.x;
    for(int j=b.offsets[p]+threadIdx.x;j<b.offsets[p+1];j+=blockDim.x) {
        Vec<T> xc=load(b.tx+3ull*j)-load(center+3*p);
        T *w=weights+4ull*j;
        if(mode==4 || mode==8) {
            Vec<T> a=load(b.tnx+3ull*b.ids[j]);
            put(w,a);
            w[3]=(mode==8 ? T(-2) : T(-1))*dot(a,xc);
        } else {
            put(w,T(-1)*xc);
            w[3]=T(1);
        }
    }
}

template<class T>
__global__ void centered_density(const T *sx,const T *center,const T *sigma,T *mu) {
    const size_t p=blockIdx.x, i=p*N+threadIdx.x;
    mu[i]=dot(load(sx+3*i)-load(center+3*p),load(sigma+3*i));
}

// First pass of lp16_sto3ddlpn_closepanel_r64. Store g in global axes
// for the second vector trace, and g_i n - F_i in the quaternion frame.
template<class T>
__global__ void dlpn_density(StokesClose<T> b,const T *df,T *g,T *rhs) {
    const size_t p=blockIdx.x, i=p*N+threadIdx.x, stride=size_t(N)*b.patches;
    const auto n=load(b.snx+3*i);
    const auto x=load(df+3*i), y=load(df+3*(i+stride)), z=load(df+3*(i+2*stride));
    put(g+3*i,n.x*x+n.y*y+n.z*z-(x.x+y.y+z.z)*n);
    for(int c=0;c<3;c++) {
        const size_t k=i+c*stride;
        put(rhs+3*k,rotate(b.frame+13*p,g[3*i+c]*n-load(df+3*k)));
    }
}

// For D use the columns grad_s f_i and their first moment. For Sn use
// G_i and W[f] of lp16_sto3dslpn_closepanel_r64, including curvature.
// Dn takes W[g] instead and subtracts the original F_i in Z_i.
template<class T>
__global__ void surface_rhs(int mode,StokesClose<T> b,const T *sigma,const T *center,
                           const T *df,const T *dn,T *rhs,const T *original_df) {
    const size_t p=blockIdx.x, i=p*N+threadIdx.x, stride=size_t(N)*b.patches;
    const T *R=b.frame+13*p;
    Vec<T> g[3],v{};
    for(int c=0;c<3;c++) g[c]=load(df+3*(i+c*stride));
    T sk=0;
    const auto n=load(b.snx+3*i);
    if(mode==4 || mode==8) {
        sk=dot(n,load(sigma+3*i));
        T kappa=0;
        for(int c=0;c<3;c++) {
            const T *r=dn+3*(i+c*stride);
            kappa+=r[c];
            v=v+b.snx[3*i+c]*g[c]+sigma[3*i+c]*load(r);
        }
        v=v+(g[0].x+g[1].y+g[2].z-kappa*sk)*n;
    }
    for(int c=0;c<3;c++) {
        const T x=b.sx[3*i+c]-center[3*p+c];
        Vec<T> col=g[c];
        if(mode==4 || mode==8) {
            const T scale=mode==8 ? T(2) : T(1);
            col=(scale*x)*v+(sigma[3*i+c]-T(2)*scale*b.snx[3*i+c]*sk)*n;
            if(mode==8) col=col-load(original_df+3*(i+c*stride));
            if(c==0) col.x+=scale*sk;
            if(c==1) col.y+=scale*sk;
            if(c==2) col.z+=scale*sk;
        } else v=v+x*g[c];
        put(rhs+3*(i+c*stride),rotate(R,col));
    }
    put(rhs+3*(i+3*stride),rotate(R,v));
}

// Store one Cartesian component of a scalar Laplace result or a
// projection on the target normal. Pair arrays stay source major.
template<class T>
__global__ void insert_component(int m,int c,const T *v,const T *tnx,const int *ids,T *out) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<unsigned(m))
        out[3ull*j+c]=tnx ? dot(load(tnx+3ull*ids[j]),load(v+3ull*j)) : v[j];
}

// All line terms use r=y-x in physical coordinates. Only level-4 parent
// edges use quarters. A nonreal level-4 quarter root further reduces the
// fifth power to the cubic rule plus the Fortran affine correction.
struct DnEdges {
    const double *x,*dy,*f,*normal,*g;
    const int *slot;
    const double *w3,*w5,*roots,*gl,*lambda;
};

__global__ void finish_dlpn(StokesClose<double> b,const double *volume,const double *sigma_x,
                             DnEdges d,double *out) {
    using C=thrust::complex<double>;
    const size_t p=blockIdx.x, stride=15ull*b.n*b.patches;
    for(size_t j=b.offsets[p]+threadIdx.x;j<size_t(b.offsets[p+1]);j+=blockDim.x) {
        const size_t id=b.ids[j];
        const auto x=load(b.tx+3*j), a=load(b.tnx+3*id);
        const auto fx=sigma_x ? load(sigma_x+3*id) : Vec<double>{};
        Vec<double> line{},err{};
        for(int e=0;e<3;e++) {
            const size_t h=3*j+e;
            const int slot=d.slot[h];
            const bool split=slot>=0;
            for(int q=0;q<(split?4:1);q++) {
                const size_t panel=split ? 4ull*slot+q : h;
                const double *w3=(split ? d.w3 : b.w3)+panel*b.n;
                const double *w5=(split ? d.w5 : b.w5)+panel*b.n;
                const double beta=split ? d.roots[2*panel+1] : 0;
                const C root(split ? d.roots[2*panel] : 0,beta);
                const size_t first=((3*p+e)*5+(split?q+1:0))*b.n;
                const double scale=split ? .25 : 1.;
                C sum{},rz[3]{},fz[3]{},kz[3]{};
                for(int k=0;k<b.n;k++) {
                    const size_t i=first+k;
                    const auto r=load(d.x+3*i)-x, dy=load(d.dy+3*i);
                    const auto f=Vec<double>{d.f[i],d.f[i+stride],d.f[i+2*stride]}-fx;
                    const Vec<double> n{d.normal[i],d.normal[i+stride],d.normal[i+2*stride]};
                    const Vec<double> g{d.g[i],d.g[i+stride],d.g[i+2*stride]};
                    const auto rd=cross(r,dy), v=cross(dy,f);
                    const double ra=dot(r,a), inv=rsqrt(dot(r,r)), inv3=inv*inv*inv, inv5=inv3*inv*inv;
                    const auto cubic=ra*v+dot(a,v)*r-dot(a,rd)*f-dot(a,f)*rd
                            -(2*ra)*(dot(cross(n,g),dy)*r-dot(n,g)*rd);
                    const auto term=(w3[k]*inv3)*cubic
                            -(6*ra*dot(f,rd)*(beta!=0?w3[k]:w5[k])*inv5)*r;
                    const auto y=scale*term-err, t=line+y;
                    err=(t-line)-y;
                    line=t;
                    if(beta!=0) {
                        const C weight=d.lambda[k]/(root-d.gl[k]);
                        const C delta=((w5[k]-w3[k])*inv5)*(d.gl[k]-thrust::conj(root));
                        sum+=weight;
                        rz[0]+=weight*r.x; rz[1]+=weight*r.y; rz[2]+=weight*r.z;
                        fz[0]+=weight*f.x; fz[1]+=weight*f.y; fz[2]+=weight*f.z;
                        kz[0]+=delta*rd.x; kz[1]+=delta*rd.y; kz[2]+=delta*rd.z;
                    }
                }
                if(beta!=0) {
                    const C fac=(rz[0]*a.x+rz[1]*a.y+rz[2]*a.z)*
                                (fz[0]*kz[0]+fz[1]*kz[1]+fz[2]*kz[2])/(sum*sum*sum);
                    const Vec<double> im{(fac*rz[0]).imag(),(fac*rz[1]).imag(),(fac*rz[2]).imag()};
                    const auto y=(-6*scale/beta)*im-err, t=line+y;
                    err=(t-line)-y;
                    line=t;
                }
            }
        }
        put(out+3*j,load(out+3*j)+load(volume+3*j)+inv4pi*line);
    }
}

// The extra edge terms of D and Sn. On a nonreal swapped edge the numerator
// has two factors of r, which nearly vanish at the root, so interpolating it
// under the direct cubic weights grows like (length/distance)^2. Take the
// 1/R weights at the nodes and add Im(m G(z)), as project_swaps does for the
// fits, with r(z), dy(z) and m from swap_root and the densities interpolated
// separately.
template<class T>
__global__ void finish_close(int op,StokesClose<T> b,const T *volume,
        const T *sxbd,const T *ds,const T *ef,const T *en,
        const T *gl,const T *lambda,T *out) {
    using C=thrust::complex<T>;
    const size_t p=blockIdx.x;
    const int n=b.n;
    const size_t stride=15ull*n*b.patches;
    for(size_t j=b.offsets[p]+threadIdx.x;j<size_t(b.offsets[p+1]);j+=blockDim.x) {
        const auto v=load(volume+3*j), s=load(out+3*j);
        if(op==1) {
            put(out+3*j,T(.5)*(s+v));
            continue;
        }
        Vec<T> line{},a{},correction{};
        if(op==4) a=load(b.tnx+3ull*b.ids[j]);
        const auto x=load(b.tx+3*j);
        for(int e=0;e<3;e++) {
            const size_t h=3*j+e;
            const int id=b.swap_slot[h];
            const T *weights=(id>=0 ? b.w1 : b.w3)+h*n;
            const T *z=id>=0 ? b.swap_root+16*size_t(id) : nullptr;
            const size_t first=(3*p+e)*5*n;
            C sum{};
            Vec<C> fz{},nz{};
            for(int k=0;k<n;k++) {
                const size_t i=first+k;
                const Vec<T> r=load(sxbd+3*i)-x;
                const Vec<T> dy=load(ds+3*i);
                const Vec<T> f{ef[i],ef[i+stride],ef[i+2*stride]};
                const T inv=rsqrt(dot(r,r));
                const T weight=weights[k]*inv*inv*inv;
                Vec<T> normal{};
                auto term=cross(r,dy);
                if(op==4) {
                    normal={en[i],en[i+stride],en[i+2*stride]};
                    term=(weight*dot(r,a))*(dot(cross(normal,f),dy)*r-dot(normal,f)*term);
                } else term=(weight*dot(r,f))*term;
                const auto y=term-correction, t=line+y;
                correction=(t-line)-y;
                line=t;
                if(z) {
                    const C w=lambda[k]/C(z[0]-gl[k],z[1]);
                    sum+=w;
                    fz=fz+Vec<C>{w*f.x,w*f.y,w*f.z};
                    if(op==4) nz=nz+Vec<C>{w*normal.x,w*normal.y,w*normal.z};
                }
            }
            if(z) {
                const Vec<C> r{C(z[2],z[3]),C(z[4],z[5]),C(z[6],z[7])};
                const Vec<C> dy{C(z[8],z[9]),C(z[10],z[11]),C(z[12],z[13])};
                const C m=C(z[14],z[15])/sum;
                auto term=cross(r,dy);
                if(op==4) {
                    const C ra=r.x*a.x+r.y*a.y+r.z*a.z;
                    term=(ra*(m/sum))*(dot(cross(nz,fz),dy)*r-dot(nz,fz)*term);
                } else term=(dot(r,fz)*m)*term;
                const auto y=Vec<T>{term.x.imag(),term.y.imag(),term.z.imag()}-correction, t=line+y;
                correction=(t-line)-y;
                line=t;
            }
        }
        put(out+3*j,(op==2?s-v:s+v)-T(inv4pi)*line);
    }
}
}

template<class T> void Stokes<T>::setup(const StokesClose<T>& p) {
    const size_t P=p.patches,m=p.m,stride=N*P;
    qa16_cuda_fused_plan *handle=nullptr;
    check(qa16_cuda_slpn_fused_create_device(&handle,P,p.n,std::min(p.m,limit),window.data()),"vector projection plan");
    vector.reset(handle);
    if(p.mask&2) {
        check(qa16_cuda_fused_create_device(&handle,P,p.n,std::min(p.m,limit),window.data()),"D projection plan");
        scalar.reset(handle);
    }
    if(p.mask&1) {
        // S retains degree 16. The vector and DLP maps use 256 columns.
        const size_t row=3*p.n*sizeof(T);
        h.resize(3*p.n*256*P);
        check(cudaMemcpy2D(h.data(),256*row,p.harmonics,288*row,255*row,P,
                           cudaMemcpyDeviceToDevice),"extract vector modes");
        check(cudaMemset2D(h.data()+255*3*p.n,256*row,0,row,P),"pad vector modes");
    }
    center.resize(3*P);
    centroid<<<P,3>>>(p.sx,center.data());
    check(cudaGetLastError(),"centers");
    scalar_rhs.resize(stride);
    fits.resize(12*stride);
    combined.resize(16*stride);
    coefs.resize(4*m);
    work.resize(3*m);
    if(p.mask&14) {
        vector_rhs.resize(12*stride);
        df.resize(9*stride);
        ef.resize(45*p.n*P);
    }
    if(p.mask&12) {
        if(p.mask&8) {
            g.resize(3*stride);
            dg.resize(9*stride);
            eg.resize(45*p.n*P);
        }
        dn.resize(9*stride);
        en.resize(45*p.n*P);
        traction_traces(p,*this,p.snx,dn.data(),en.data(),nullptr);
        normalize_trace<<<P,block>>>(15*p.n,en.data());
        check(cudaGetLastError(),"normalize fitted edge normals");
    }
}

template<class T>
void Stokes<T>::apply(const StokesClose<T>& p,const T *sigma,T *out,cudaStream_t stream,const T *sigma_x) {
    const int P=p.patches, n=p.n;
    const size_t m=p.m,stride=size_t(P)*N;
    const T *modes=h.empty()?p.harmonics:h.data();
    T *mu=scalar_rhs.data(), *a=fits.data(), *four=combined.data(), *v=work.data();
    T *S=(p.mask&1)?p.values:nullptr;
    T *D=(p.mask&2)?p.values+3*m*(S!=nullptr):nullptr;
    T *Sn=(p.mask&4)?p.values+3*m*((S!=nullptr)+(D!=nullptr)):nullptr;
    T *Dn=(p.mask&8)?p.values+3*m*((S!=nullptr)+(D!=nullptr)+(Sn!=nullptr)):nullptr;
    // Each projection and its contraction use a bounded slice of
    // source-major pairs. Preserve the final gather order across slices.
    // The three normal-weighted SLP fits also supply the traction.
    // Split the existing edge scratch four ways for their projections
    // and the centered SLP sum. Tiny plans can use the separate path.
    const bool share=S && Sn && m>=4;
    enum class Projection { dlp, slp, vector, joint };
    auto project=[&](auto emit,Projection kind) {
        const int fields=kind==Projection::joint ? 4:1;
        const int capacity=std::min(limit,p.m)/fields;
        for(int first=0;first<p.m;) {
            const int count=std::min(capacity,p.m-first);
            check(bound_offsets(P,p.offsets,window.data(),first,count,stream),"bound edge offsets");
            const size_t k=first;
            const size_t shift=3*n*k;
            const T *tx=p.local_tx+3*k;
            T *g3=p.field+3ull*n*count;
            emit(k,tx,g3);
            if(kind==Projection::vector || kind==Projection::joint) {
                TractionOutput<T> traction{};
                if(kind==Projection::joint) traction={p.ids+k,p.tnx,Sn+3*k};
                check(add_slpn<T>(P,n,p.targets,window.data(),nullptr,nullptr,p.self+k,
                    p.field,p.linear,p.w1+shift,p.w3+shift,p.omega+k,p.frame,p.edge,p.deriv,
                    tx,p.cubic ? p.swap_slot+3*k : nullptr,p.cubic,v+3*k,nullptr,stream,traction),"vector contraction");
            } else {
                check(add_close<T>(P,n,p.targets,window.data(),nullptr,nullptr,p.self+k,p.field,g3,
                    p.linear,p.w1+shift,p.w3+shift,p.omega+k,v+k,nullptr,stream,
                    kind==Projection::slp ? p.frame:nullptr),
                    "scalar contraction");
            }
            first+=count;
        }
    };
    // On the swapped edges the scalar projections emit weighted cubic terms.
    // Their slots follow the slice of pairs.
    auto bind=[&](qa16_cuda_fused_plan *plan,size_t k) {
        if(p.cubic) check(qa16_cuda_fused_bind_cubic(plan,p.swap_slot+3*k,p.cubic),"bind cubic projection");
    };
    auto insert=[&](int c,T *dst) {
        insert_component<<<(m+255)/256,256,0,stream>>>(p.m,c,v,(dst==Sn || dst==Dn)?p.tnx:nullptr,p.ids,dst);
        check(cudaGetLastError(),"pack vector");
    };
    auto finish=[&](int op,T *dst) {
        combination<<<P,block,0,stream>>>(op,p,center.data(),coefs.data());
        check(cudaGetLastError(),"combination weights");
        const bool joint=op==1 && share;
        const auto combine=joint ?
            pick<T>(qa16_cuda_combine_components_r64,qa16_cuda_combine_components_r32) :
            pick<T>(qa16_cuda_combine_fused_r64,qa16_cuda_combine_fused_r32);
        project([&](size_t k,const T *tx,T *) {
            check(combine(vector.get(),tx,modes,four,coefs.data()+4*k,p.field,p.linear,stream),
                  "combine translations");
        },joint ? Projection::joint:Projection::vector);
        if constexpr(std::is_same_v<T,double>) {
            if(op==8) {
                const DnEdges edges{boundary.data(),tangent.data(),ef.data(),en.data(),eg.data(),
                    slot.data(),quarter_w3.data(),quarter_w5.data(),quarter_z.data(),gl_nodes.data(),lambda.data()};
                finish_dlpn<<<P,block,0,stream>>>(p,v,sigma_x,edges,dst);
                check(cudaGetLastError(),"DLP traction edge integral");
                return;
            }
        }
        finish_close<<<P,block,0,stream>>>(op,p,v,boundary.data(),tangent.data(),ef.data(),en.data(),
                                           gl_nodes.data(),lambda.data(),dst);
        check(cudaGetLastError(),"complete close terms");
    };
    if(S || Sn) {
        for(int c=0;c<3;c++) {
            component<<<P,N,0,stream>>>(sigma,c,mu);
            check(cudaGetLastError(),"extract density");
            T *d=four+4*stride*c;
            if(S) {
                constexpr auto proj_s=pick<T>(qa16_cuda_lap3dslp_fused_r64,qa16_cuda_lap3dslp_fused_r32);
                check(stokes_fit<QA16_FIT_SLP>(p,mu,a,stream),"S fit");
                // The second half of the SLP fit is the normal-weighted fit
                // also used in the traction and centered gradient terms.
                check(cudaMemcpy2DAsync(d,4*N*sizeof(T),a+4*N,8*N*sizeof(T),4*N*sizeof(T),P,
                                       cudaMemcpyDeviceToDevice,stream),"share S fit");
                project([&](size_t k,const T *tx,T *g3) {
                    bind(p.primary,k);
                    check(proj_s(p.primary,tx,p.edge,p.deriv,p.harmonics,a,p.field,
                                 g3,p.linear,stream),"S edge");
                },Projection::slp);
                insert(c,S);
            } else {
                check(stokes_fit<QA16_FIT_NORMAL>(p,mu,d,stream),"Sn fit");
            }
            if(Sn && !share) {
                constexpr auto proj=pick<T>(qa16_cuda_lap3dslpn_fused_r64,qa16_cuda_lap3dslpn_fused_r32);
                project([&](size_t,const T *tx,T *) {
                    check(proj(vector.get(),tx,modes,d,p.field,p.linear,stream),"Sn edge");
                },Projection::vector);
                insert(c,Sn);
            }
        }
        if(S) {
            centered_density<<<P,N,0,stream>>>(p.sx,center.data(),sigma,mu);
            check(cudaGetLastError(),"center S density");
            check(stokes_fit<QA16_FIT_NORMAL>(p,mu,four+12*stride,stream),
                  "center S fit");
            finish(1,S);
        }
    }
    auto fit_vectors=[&](int columns) {
        if constexpr(std::is_same_v<T,double>) {
            check(qa16_cuda_vector_fit_many_r64(P,columns,p.grad,vector_rhs.data(),p.lu,
                                                p.pivots,p.info,four,stream),"Stokes vector fits");
        } else {
            for(int c=0;c<columns;c++)
                check(stokes_fit<QA16_FIT_VECTOR>(p,vector_rhs.data()+3*c*stride,
                                                 four+4*c*stride,stream),"Maue fit");
        }
    };
    // Complete DLP before traction replaces its density gradients and edge values.
    for(int op : {2,4}) if(p.mask&op) {
        if(op==2) {
            constexpr auto proj=pick<T>(qa16_cuda_lap3ddlp_fused_r64,qa16_cuda_lap3ddlp_fused_r32);
            for(int c=0;c<3;c++) {
                component<<<P,N,0,stream>>>(sigma,c,mu);
                check(cudaGetLastError(),"extract fitted component");
                T *d=a+4*c*stride;
                check(stokes_fit<QA16_FIT_SCALAR>(p,mu,d,stream),"component fit");
                project([&](size_t k,const T *tx,T *g3) {
                    bind(scalar.get(),k);
                    check(proj(scalar.get(),tx,p.edge,p.deriv,modes,d,p.field,g3,p.linear,stream),"D edge");
                },Projection::dlp);
                insert(c,D);
            }
            trace_components(p,a,df.data(),ef.data(),boundary.data(),stream);
        } else {
            traction_traces(p,*this,sigma,df.data(),ef.data(),stream);
        }
        surface_rhs<<<P,N,0,stream>>>(op,p,sigma,center.data(),df.data(),dn.data(),vector_rhs.data(),df.data());
        check(cudaGetLastError(),"construct Maue density");
        fit_vectors(4);
        finish(op,op==2?D:Sn);
    }
    if constexpr(std::is_same_v<T,double>) {
        if(Dn) {
            // Sn leaves f and its derivatives in the trace buffers.
            if(!Sn) traction_traces(p,*this,sigma,df.data(),ef.data(),stream);
            dlpn_density<<<P,N,0,stream>>>(p,df.data(),g.data(),vector_rhs.data());
            check(cudaGetLastError(),"DLP traction first densities");
            fit_vectors(3);
            for(int c=0;c<3;c++) {
                project([&](size_t,const T *tx,T *) {
                    check(qa16_cuda_lap3dslpn_fused_r64(vector.get(),tx,modes,four+4*c*stride,
                                                       p.field,p.linear,stream),"DLP traction projection");
                },Projection::vector);
                insert(c,Dn);
            }
            traction_traces(p,*this,g.data(),dg.data(),eg.data(),stream);
            surface_rhs<<<P,N,0,stream>>>(8,p,g.data(),center.data(),dg.data(),dn.data(),
                                         vector_rhs.data(),df.data());
            check(cudaGetLastError(),"DLP traction second densities");
            fit_vectors(4);
            finish(8,Dn);
        }
    }
    int k=0;
    for(int op : {1,2,4,8}) if(p.mask&op) {
        check(gather_vector<T>(p.targets,p.start,p.pairs,p.values+3*m*k,out+3ull*p.targets*k,stream),
              "gather close");
        ++k;
    }
}
template struct Stokes<double>;
template struct Stokes<float>;
} // namespace rrq16::detail
