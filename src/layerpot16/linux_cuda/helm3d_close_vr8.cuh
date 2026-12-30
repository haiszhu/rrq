// Orders 8 and 4: the Helmholtz layers near and on a patch from the Laplace layers, for device code.
// The CPU has them in helm3d_close_vr8.c, which gives the formulas.
#pragma once
#include "layerpot_vr8.cuh"

namespace lp8 {
// The split loses its digits when |k| times the longest distance is above this.
constexpr int helm3d_waves=12;
template<class T> __device__ inline bool helm3d_too_long(Complex<T> k,T longest) { return !(norm2(k)*longest*longest<=T(helm3d_waves*helm3d_waves)); }

// The factors of the Helmholtz split at z = kr: f = cos z + z sin z or cos z,
// q = (sin z - z cos z)/r^3 or sin(z)/r, and h = (k^2 sin(z)/r-3q)/r^2.
template<class T> __device__ inline void sine(Complex<T> z,Complex<T>& s,Complex<T>& c)
{
    using std::sin; using std::cos; using std::exp;
    const T a=sin(z.re),b=cos(z.re);
    if(z.im==0) { s={a,0}; c={b,0}; return; }
    const T e=exp(z.im),ch=T(.5)*(e+1/e),sh=T(.5)*(e-1/e);
    s={a*ch,b*sh};
    c={b*ch,-a*sh};
}
template<class T> __device__ inline void split_factors(Complex<T> k,T r2,Complex<T>& c,Complex<T>& zs,Complex<T>& sinc,Complex<T>& q,Complex<T>& h)
{
    using std::sqrt;
    const T r=sqrt(r2);
    const Complex<T> z=scale(r,k),z2=z*z,k2=k*k;
    Complex<T> s;
    sine(z,s,c);
    zs=z*s;
    if(norm2(z)<1) {
        // Series in z^2 of sin(z)/z, (sin z-z cos z)/z^3 and (sin(z)/z-3(sin z-z cos z)/z^3)/z^2
        Complex<T> a{0,0},b{0,0},d{0,0};
        for(int p=9;p>=0;--p) {
            const T odd=p ? T(-1)/T((2*p)*(2*p+1)):T(1);
            a=a*z2; a.re+=1; a=scale(odd,a);
            b=b*z2; b.re+=T(1)/T(2*p+3); b=scale(odd,b);
            d=d*z2; d.re-=T(1)/T((2*p+3)*(2*p+5)); d=scale(odd,d);
        }
        sinc=k*a;
        q=k2*k*b;
        h=k2*k2*k*d;
    } else {
        const T inv=1/r,inv2=inv*inv;
        sinc=scale(inv,s);
        q=scale(inv2*inv,s-z*c);
        h=scale(inv2,k2*sinc-scale(T(3),q));
    }
}

// row(2,nv,outputs) at the target x from the rows lap(.,nv) of the Laplace layer, and for the
// DLPn also of the DLP in lap[3]. x and the nodes y have one origin. normal are the unit
// normals and weight the quadrature weights over 4 pi.
template<class T,int kernel,int nv,class Row> __device__ inline void helm3d_rows(const T *x,const T (*y)[3],const T (*normal)[3],const T *weight,Complex<T> k,
    const T (*lap)[nv],Row row)
{
    const Complex<T> k2=k*k;
    for(int j=0;j<nv;++j) {
        const T r[3]={x[0]-y[j][0],x[1]-y[j][1],x[2]-y[j][2]},*n=normal[j],w=weight[j];
        const T dn=dot(r,n);
        Complex<T> c,zs,sinc,q,h,out[3];
        split_factors(k,dot(r,r),c,zs,sinc,q,h);
        const auto times_i=[](Complex<T> v) { return Complex<T>{-v.im,v.re}; };
        if constexpr(kernel==helm3dslp) out[0]=scale(lap[0][j],c)+times_i(scale(w,sinc));
        else {
            const Complex<T> f=c+zs,rest=times_i(scale(w,q));
            if constexpr(kernel==helm3ddlp) out[0]=scale(lap[0][j],f)+scale(dn,rest);
            else {
                Complex<T> radial=-rest;
                if constexpr(kernel==helm3ddlpn) radial=scale(lap[3][j],k2*c)+times_i(scale(w*dn,h));
                for(int l=0;l<3;++l) {
                    out[l]=scale(lap[l][j],f)+scale(r[l],radial);
                    if constexpr(kernel==helm3ddlpn) out[l]=out[l]+scale(n[l],rest);
                }
            }
        }
        for(int l=0;l<outputs(kernel);++l) {
            row[2*(size_t(l)*nv+j)]=out[l].re;
            row[2*(size_t(l)*nv+j)+1]=out[l].im;
        }
    }
}
}
