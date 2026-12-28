#include "rrq16_stokes.hpp"
#include "rrq16_close.hpp"
#include <thrust/complex.h>
#include <type_traits>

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

template<class T>
__global__ void barycentric_weights(int n,const T *gl,T *lambda) {
    const int k=threadIdx.x;
    T prod=1;
    for(int i=0;i<n;i++) if(i!=k) prod*=gl[k]-gl[i];
    lambda[k]=1/prod;
}

}

template<class T>
void Stokes<T>::edges(int patches,int n,const T *sxbd,const T *dsxbd,const T *gl) {
    // Retain the five original boundary panels per edge for density traces.
    boundary.resize(size_t(patches)*9*5*n);
    check(cudaMemcpy2D(boundary.data(),15*n*sizeof(T),sxbd,87*n*sizeof(T),15*n*sizeof(T),
                       size_t(patches)*3,cudaMemcpyDeviceToDevice),"copy boundary");
    tangent.resize(size_t(patches)*9*5*n);
    check(cudaMemcpy2D(tangent.data(),15*n*sizeof(T),dsxbd,87*n*sizeof(T),15*n*sizeof(T),
                       size_t(patches)*3,cudaMemcpyDeviceToDevice),"copy tangents");
    // The barycentric rule of the edges.
    gl_nodes.resize(n);
    lambda.resize(n);
    check(cudaMemcpy(gl_nodes.data(),gl,n*sizeof(T),cudaMemcpyDeviceToDevice),"edge nodes");
    barycentric_weights<<<1,n>>>(n,gl,lambda.data());
    check(cudaGetLastError(),"barycentric weights");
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

template<class T>
void scalar_traces(const StokesClose<T>& p,Stokes<T>& scratch,const T *sigma,
                   T *grads,T *edges,cudaStream_t stream) {
    T *mu=scratch.scalar_rhs.data(), *a=scratch.fits.data();
    for(int c=0;c<3;c++) {
        component<<<p.patches,N,0,stream>>>(sigma,c,mu);
        check(cudaGetLastError(),"extract traction component");
        check(stokes_fit<QA16_FIT_SCALAR>(p,mu,a+4*size_t(c)*N*p.patches,stream),"traction component fit");
    }
    trace_components(p,a,grads,edges,scratch.boundary.data(),stream);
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

// All line terms use r=y-x in physical coordinates. A nonreal swapped edge
// takes the 1/R weights at its nodes and the remainders of the third and fifth
// powers at the root, as lp16_sto3ddlpn_closepanel_r64: r, the tangent and H are
// in root(32,slots), and the densities are interpolated to the root one by one.
struct DnEdges { const double *x,*dy,*f,*normal,*g,*gl,*lambda; };

__global__ void finish_dlpn(StokesClose<double> b,const double *volume,const double *sigma_x,
                             DnEdges d,double *out) {
    using C=thrust::complex<double>;
    const size_t p=blockIdx.x, stride=15ull*b.n*b.patches;
    const int n=b.n;
    for(size_t j=b.offsets[p]+threadIdx.x;j<size_t(b.offsets[p+1]);j+=blockDim.x) {
        const size_t id=b.ids[j];
        const auto x=load(b.tx+3*j), a=load(b.tnx+3*id);
        const auto fx=sigma_x ? load(sigma_x+3*id) : Vec<double>{};
        Vec<double> line{},err{};
        auto add=[&](Vec<double> term) {
            const auto y=term-err, t=line+y;
            err=(t-line)-y;
            line=t;
        };
        for(int e=0;e<3;e++) {
            const size_t h=3*j+e, first=(3*p+e)*5*n;
            const int slot=b.swap_slot[h];
            const double *z=slot>=0 ? b.swap_root+32*size_t(slot) : nullptr;
            // project_swaps moved the direct w3 of a real root to its slot.
            const double *w3=z ? b.w1+h*n : slot<-1 ? b.swap_root+32*size_t(-2-slot) : b.w3+h*n;
            const double *w5=(z ? b.w1 : b.w5)+h*n;
            auto density=[&](const double *v,int k) {
                const size_t i=first+k;
                return Vec<double>{v[i],v[i+stride],v[i+2*stride]};
            };
            C sum{},slope{};
            Vec<C> fz{},nz{},gz{};
            double largest=0;
            int anchor=0;
            for(int k=0;k<n;k++) {
                const auto r=load(d.x+3*(first+k))-x, dy=load(d.dy+3*(first+k));
                const auto f=density(d.f,k)-fx, m=density(d.normal,k), g=density(d.g,k);
                const auto rd=cross(r,dy), v=cross(dy,f);
                const double ra=dot(r,a), inv=rsqrt(dot(r,r)), inv3=inv*inv*inv, inv5=inv3*inv*inv;
                const auto cubic=ra*v+dot(a,v)*r-dot(a,rd)*f-dot(a,f)*rd
                        -(2*ra)*(dot(cross(m,g),dy)*r-dot(m,g)*rd);
                add((w3[k]*inv3)*cubic-(6*ra*dot(f,rd)*w5[k]*inv5)*r);
                if(z) {
                    const C iz=1./C(z[0]-d.gl[k],z[1]), w=d.lambda[k]*iz;
                    const double size=thrust::norm(w);
                    if(size>largest) { largest=size; anchor=k; }
                    sum+=w;
                    slope+=w*iz;
                    fz=fz+Vec<C>{w*f.x,w*f.y,w*f.z};
                    nz=nz+Vec<C>{w*m.x,w*m.y,w*m.z};
                    gz=gz+Vec<C>{w*g.x,w*g.y,w*g.z};
                }
            }
            if(!z) continue;
            const C scale=1./sum;
            slope*=scale;
            fz=scale*fz; nz=scale*nz; gz=scale*gz;
            // The derivatives of the cardinal functions sum to zero.
            Vec<C> fp{};
            const auto f0=density(d.f,anchor);
            for(int k=0;k<n;k++) {
                if(k==anchor) continue;
                const C iz=1./C(z[0]-d.gl[k],z[1]), w=d.lambda[k]*iz*scale*(slope-iz);
                const auto f=density(d.f,k)-f0;
                fp=fp+Vec<C>{w*f.x,w*f.y,w*f.z};
            }
            auto complex=[&](int i) { return Vec<C>{C(z[i],z[i+1]),C(z[i+2],z[i+3]),C(z[i+4],z[i+5])}; };
            const auto r=complex(2), dy=complex(8), rp=complex(16), rdp=complex(22);
            const Vec<C> ac{a.x,a.y,a.z};
            const auto rd=cross(r,dy), v=cross(dy,fz);
            const C ra=dot(r,ac), frd=dot(fz,rd), c3(z[14],z[15]), value(z[28],z[29]), change(z[30],z[31]);
            const auto cubic=ra*v+dot(ac,v)*r-dot(ac,rd)*fz-dot(ac,fz)*rd
                    -(2.*ra)*(dot(cross(nz,gz),dy)*r-dot(nz,gz)*rd);
            const auto term=c3*cubic+(value*ra*frd+change*(dot(rp,ac)*frd+ra*(dot(fp,rd)+dot(fz,rdp))))*r
                    +(change*ra*frd)*rp;
            add({term.x.imag(),term.y.imag(),term.z.imag()});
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
            const T *z=id>=0 ? b.swap_root+(b.mask&8 ? 32:16)*size_t(id) : nullptr;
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
                    gl_nodes.data(),lambda.data()};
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
            scalar_traces(p,*this,sigma,df.data(),ef.data(),stream);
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
            scalar_traces(p,*this,g.data(),dg.data(),eg.data(),stream);
            surface_rhs<<<P,N,0,stream>>>(8,p,g.data(),center.data(),dg.data(),dn.data(),
                                         vector_rhs.data(),df.data());
            check(cudaGetLastError(),"DLP traction second densities");
            fit_vectors(4);
            finish(8,Dn);
        }
    }
    if(!out) return;                                   // rrq16_steps.cu adds the values of the pairs itself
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
