// Order 8: the kernels of the direct sums, for device code. The CPU has them in layerpot_vr8.c.
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace lp8 {
constexpr int nv=36;                                   // VR8 nodes
constexpr double inv4pi=0.079577471545947667884441881686257181;

// Numbered as in rrq
enum Layer { lap3ddlp=1,lap3dslpn,lap3dslp,lap3ddlpn,helm3ddlp=6,helm3dslp,helm3dslpn,helm3ddlpn,sto3ddlp,sto3dslp,sto3dslpn,sto3ddlpn };
__host__ __device__ constexpr bool helmholtz(int k) { return k>=helm3ddlp && k<=helm3ddlpn; }
__host__ __device__ constexpr bool stokes(int k) { return k>=sto3ddlp; }
__host__ __device__ constexpr bool double_layer(int k)
{
    return k==lap3ddlp || k==lap3ddlpn || k==helm3ddlp || k==helm3ddlpn || k==sto3ddlp || k==sto3ddlpn;
}
__host__ __device__ constexpr bool traction(int k) { return k==sto3dslpn || k==sto3ddlpn; }
__host__ __device__ constexpr int inputs(int k) { return stokes(k) ? 3:1; }
__host__ __device__ constexpr int outputs(int k)
{
    return stokes(k) || k==lap3dslpn || k==lap3ddlpn || k==helm3dslpn || k==helm3ddlpn ? 3:1;
}
__host__ __device__ constexpr int parts(int k) { return helmholtz(k) ? 2:1; }
__host__ __device__ constexpr int row_size(int k) { return outputs(k)*inputs(k)*parts(k)*nv; }

template<class T> struct Complex { T re,im; };
template<class T> __device__ inline Complex<T> operator+(Complex<T> a,Complex<T> b) { return {a.re+b.re,a.im+b.im}; }
template<class T> __device__ inline Complex<T> operator-(Complex<T> a,Complex<T> b) { return {a.re-b.re,a.im-b.im}; }
template<class T> __device__ inline Complex<T> operator-(Complex<T> a) { return {-a.re,-a.im}; }
template<class T> __device__ inline Complex<T> operator*(Complex<T> a,Complex<T> b) { return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re}; }
template<class T> __device__ inline Complex<T> scale(T a,Complex<T> b) { return {a*b.re,a*b.im}; }
template<class T> __device__ inline T norm2(Complex<T> a) { return a.re*a.re+a.im*a.im; }
template<class A,class B> __device__ inline auto dot(const A *a,const B *b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

__host__ __device__ constexpr double layer_factor(int k)
{
    return inv4pi*(k==sto3dslp ? .5:k==sto3dslpn ? -3:k==sto3ddlp ? 3:k==lap3dslpn || k==helm3dslpn ? -1:1);
}

__device__ __forceinline__ float inverse_root(float a) { return rsqrtf(a); }
__device__ __forceinline__ double inverse_root(double a) { return 1/sqrt(a); }

// Adds a source with density f, which has the weight of a single layer, and the
// weighted normal n of a double layer. d = target-source, a the target normal.
template<class A,int kernel> __device__ __forceinline__ void add_source(const A *d,const A *n,const A *f,const A *a,Complex<A> k,A *u)
{
    const A r2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2],i1=inverse_root(r2),i2=i1*i1,i3=i1*i2;
    if constexpr(kernel==lap3dslp) u[0]+=f[0]*i1;
    else if constexpr(kernel==lap3dslpn) { const A q=f[0]*i3; for(int c=0;c<3;++c) u[c]+=q*d[c]; }
    else if constexpr(kernel==lap3ddlp) u[0]+=f[0]*i3*dot(d,n);
    else if constexpr(kernel==lap3ddlpn) {
        const A g=f[0]*i3,q=3*g*i2*dot(d,n);
        for(int c=0;c<3;++c) u[c]+=g*n[c]-q*d[c];
    } else if constexpr(helmholtz(kernel)) {
        const A r=r2*i1,kr=k.re*r,ki=k.im*r,decay=k.im==0 ? A(1):exp(-ki);
        A s,c;
        sincos(kr,&s,&c);
        const Complex<A> g=Complex<A>{decay*c,decay*s}*Complex<A>{f[0],f[1]};
        if constexpr(kernel==helm3dslp) { u[0]+=g.re*i1; u[1]+=g.im*i1; return; }
        const Complex<A> h=g*Complex<A>{1+ki,-kr};
        if constexpr(kernel==helm3dslpn) for(int l=0;l<3;++l) { u[2*l]+=i3*h.re*d[l]; u[2*l+1]+=i3*h.im*d[l]; }
        else {
            const A dn=dot(d,n);
            if constexpr(kernel==helm3ddlp) { u[0]+=i3*dn*h.re; u[1]+=i3*dn*h.im; }
            else {
                const Complex<A> z{kr,ki},q=scale(i3*i2*dn,scale(A(3),h)-z*z*g),v=scale(i3,h);
                for(int l=0;l<3;++l) { u[2*l]+=v.re*n[l]-q.re*d[l]; u[2*l+1]+=v.im*n[l]-q.im*d[l]; }
            }
        }
    } else {
        const A df=dot(d,f);
        if constexpr(kernel==sto3dslp) { const A q=df*i3; for(int c=0;c<3;++c) u[c]+=i1*f[c]+q*d[c]; }
        else if constexpr(kernel==sto3ddlp) { const A q=df*dot(d,n)*i3*i2; for(int c=0;c<3;++c) u[c]+=q*d[c]; }
        else if constexpr(kernel==sto3dslpn) { const A q=df*dot(d,a)*i3*i2; for(int c=0;c<3;++c) u[c]+=q*d[c]; }
        else {
            const A dn=dot(d,n),q=3*i3*i2,qa=q*dot(d,a),m=qa*dn,g=2*i3*dot(n,f);
            const A c=(q*dot(a,n)-10*m*i2)*df+q*dn*dot(a,f);
            for(int l=0;l<3;++l) u[l]+=g*a[l]+c*d[l]+qa*df*n[l]+m*f[l];
        }
    }
}
}
