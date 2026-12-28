#include "rrq16_helmholtz.hpp"
#include "quatapprox16/linux_cuda/launch.h"
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <memory>
#include <string>
#include <vector>

namespace rrq16::detail {
namespace {
constexpr int vr=136, modes=4*vr;
constexpr int fields=4+3*255, primary_fields=4+3*288;   // of qa16_cuda_backward_r64
constexpr double pi=3.141592653589793238462643383279502884;
constexpr int tile=8;                                   // pairs of one patch in a block of row_kernel

template<Operator op> constexpr bool gradient=op==Operator::slpn || op==Operator::dlpn;
template<Operator op> constexpr int components=gradient<op> ? 3:1;
template<Operator op> constexpr int row_components=op==Operator::dlpn ? 4:components<op>;
template<Operator op> constexpr int sets=op==Operator::dlpn ? 4:op==Operator::slp ? 2:1;
template<Operator op> constexpr int moment_count=op==Operator::dlpn ? 4*fields:op==Operator::slp ? primary_fields+fields:fields;

// Build with --fmad=false to keep the corrections.
struct Sum {
    double value=0,correction=0;
    __device__ __forceinline__ void add(double x) {
        const double y=x-correction,next=value+y;
        correction=(next-value)-y;
        value=next;
    }
};

// ---- Setup: the Laplace weights of each close pair ----

// Factors of the translated fields in the value(s) at one target, the reverse of
// add_close, add_slpn and add_dlpn before their constant factors and rotation.
// SLPn takes the DLP moments. One warp owns one pair.
template<Operator op,int n>
__global__ void moment_kernel(HelmholtzClose p,int first,const int *patches,double *out)
{
    constexpr int rows=3*n, count=op==Operator::dlpn ? 4:op==Operator::slp ? 2:1;
    constexpr int columns=op==Operator::slp ? 288:256;
    __shared__ double V[rows][count][3], L[rows][count][4];
    const size_t j=size_t(first)+blockIdx.x, patch=patches[j];
    const int lane=threadIdx.x;
    out+=size_t(blockIdx.x)*moment_count<op>;
    const double *t=p.local_tx+3*j;
    #pragma unroll 1
    for(int i=lane;i<rows;i+=blockDim.x) {
        const int e=i/n,k=i%n,id=p.slot[3*j+e];
        const size_t h=(3*j+e)*n+k;
        const double *y=p.edge+3*(patch*rows+i),*d=p.deriv+3*(patch*rows+i);
        const double r[3]={y[0]-t[0],y[1]-t[1],y[2]-t[2]};
        const double rr=r[0]*r[0]+r[1]*r[1]+r[2]*r[2],rt=r[0]*d[0]+r[1]*d[1]+r[2]*d[2];
        const double inv=rsqrt(rr),inv3=inv*inv*inv;
        const double a1=inv*p.w1[h],a3=inv3*p.w3[h];
        const double xx=r[0]*r[0],yy=r[1]*r[1],zz=r[2]*r[2],xy=r[0]*r[1],xz=r[0]*r[2],yz=r[1]*r[2];
        const double g[3]={-(yy+zz)*d[0]+xy*d[1]+xz*d[2],xy*d[0]-(xx+zz)*d[1]+yz*d[2],
                           xz*d[0]+yz*d[1]-(xx+yy)*d[2]};
        const double cross[3]={r[1]*d[2]-r[2]*d[1],r[2]*d[0]-r[0]*d[2],r[0]*d[1]-r[1]*d[0]};
        const double *cubic=id>=0 ? p.cubic+3*(size_t(id)*n+k):nullptr;
        #pragma unroll
        for(int c=0;c<3;++c) {
            L[i][0][c]=a1*d[c];
            V[i][0][c]=cubic ? cubic[c]:a3*g[c];
        }
        L[i][0][3]=0;
        if constexpr(op==Operator::slp) {
            #pragma unroll
            for(int c=0;c<3;++c) L[i][1][c]=V[i][1][c]=a1*cross[c];
            L[i][1][3]=0;
        }
        if constexpr(op==Operator::dlpn) {
            const double *df=id>=0 ? p.jacobian+size_t(id)*(9*n+12):nullptr;
            const double a5=3*inv3*inv*inv*p.w5[h];
            #pragma unroll
            for(int c=0;c<3;++c) {
                #pragma unroll
                for(int l=0;l<3;++l) {
                    if(df) {
                        // The two terms of the whole edge go with its first node.
                        L[i][c+1][l]=k ? 0:df[9*n+3*c+l];
                        V[i][c+1][l]=df[9*k+3*c+l];
                    } else {
                        L[i][c+1][l]=a3*r[c]*d[l];
                        V[i][c+1][l]=a3*(2*r[c]*d[l]-d[c]*r[l]-(c==l ? rt:0.))+a5*r[c]*(rt*r[l]-rr*d[l]);
                    }
                }
                L[i][c+1][3]=df ? (k ? 0:df[9*n+9+c]):a3*cross[c];
            }
        }
    }
    __syncthreads();
    if(lane<4*count) {
        Sum sum;
        for(int i=0;i<rows;++i) sum.add(L[i][lane/4][lane%4]);
        if(lane==3) sum.add(p.omega[j]+(p.self[j] ? 2*pi:0.));
        const int set=lane/4;
        out[(set ? (op==Operator::slp ? primary_fields:set*fields):0)+lane%4]=sum.value;
    }
    const double *h=p.harmonics+patch*rows*columns;
    #pragma unroll 1
    for(int k=lane;k<columns;k+=blockDim.x) {
        double sum[count][3]={};
        #pragma unroll 4
        for(int i=0;i<rows;++i) {
            const double a=h[size_t(k)*rows+i];
            #pragma unroll
            for(int s=0;s<count;++s)
                #pragma unroll
                for(int c=0;c<3;++c) sum[s][c]=fma(a,V[i][s][c],sum[s][c]);
        }
        #pragma unroll
        for(int s=0;s<count;++s) {
            const bool primary=op==Operator::slp && !s;
            if(k>=(primary ? 288:255)) continue;
            const int start=s ? (op==Operator::slp ? primary_fields:s*fields):0;
            #pragma unroll
            for(int c=0;c<3;++c) out[start+4+3*k+c]=sum[s][c];
        }
    }
}

// Multiply the coefficient weights w by the fits of the 136 polynomials,
// fits(modes,sets,patches,136), then change from polynomials to nodes. Each thread
// owns one polynomial, then one node. The factors and the rotation to global axes
// are those of the matching Laplace evaluation.
struct Tile { int patch,first,count; };
template<Operator op>
__global__ void row_kernel(const Tile *tiles,int first_pair,int first_patch,int patches,
    const double *frame,const double *w,const double *fits,const double *coefficients,double *rows)
{
    constexpr int halves=op==Operator::slp ? 2:1, parts=op==Operator::dlpn ? 4:1;
    constexpr int values=op==Operator::slpn ? 3:1, width=row_components<op>;
    __shared__ double W[tile][modes];
    const Tile b=tiles[blockIdx.x];
    const int k=threadIdx.x;
    const double *R=frame+13*size_t(b.patch);
    w+=size_t(b.first-first_pair)*sets<op>*modes;
    #pragma unroll 1
    for(int part=0;part<parts;++part) {
        double sum[tile][values]={};
        #pragma unroll 1
        for(int half=0;half<halves;++half) {
            #pragma unroll 1
            for(int i=k;i<b.count*modes;i+=blockDim.x) {
                const int t=i/modes,m=i%modes;
                const double *v=w+size_t(t)*sets<op>*modes+m;
                double x;
                if constexpr(op==Operator::dlpn)
                    x=part==3 ? -v[0]/(4*pi) : -R[12]*(R[3*part]*v[modes]+R[3*part+1]*v[2*modes]
                                                      +R[3*part+2]*v[3*modes])/(4*pi);
                else if constexpr(op==Operator::slp) x=v[half*modes]/(4*pi*R[12]);
                else if constexpr(op==Operator::slpn) x=v[0]/(4*pi);
                else x=-v[0]/(4*pi);
                W[t][m]=x;
            }
            __syncthreads();
            const double *fit=fits+((size_t(k)*patches+b.patch-first_patch)*halves+half)*modes;
            #pragma unroll 1
            for(int m=0;m<modes;m+=4) {
                const double c0=fit[m],c1=fit[m+1],c2=fit[m+2],c3=fit[m+3];
                #pragma unroll
                for(int t=0;t<tile;++t) {
                    const double *v=W[t]+m;
                    if constexpr(op==Operator::slpn) {
                        // The imaginary part of conj(v)*fit.
                        sum[t][0]=fma(v[0],c1,fma(-v[1],c0,fma(-v[2],c3,fma(v[3],c2,sum[t][0]))));
                        sum[t][1]=fma(v[0],c2,fma(v[1],c3,fma(-v[2],c0,fma(-v[3],c1,sum[t][1]))));
                        sum[t][2]=fma(v[0],c3,fma(-v[1],c2,fma(v[2],c1,fma(-v[3],c0,sum[t][2]))));
                    } else
                        sum[t][0]=fma(v[0],c0,fma(v[1],c1,fma(v[2],c2,fma(v[3],c3,sum[t][0]))));
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for(int t=0;t<tile;++t)
            #pragma unroll
            for(int c=0;c<values;++c) { W[t][c*vr+k]=sum[t][c]; sum[t][c]=0; }
        __syncthreads();
        #pragma unroll 1
        for(int m=0;m<vr;++m) {
            const double a=coefficients[k*vr+m];
            #pragma unroll
            for(int t=0;t<tile;++t)
                #pragma unroll
                for(int c=0;c<values;++c) sum[t][c]=fma(a,W[t][c*vr+m],sum[t][c]);
        }
        __syncthreads();
        #pragma unroll 1
        for(int t=0;t<b.count;++t) {
            double *out=rows+((size_t(b.first)+t)*width+part)*vr+k;
            if constexpr(op==Operator::slpn) {
                #pragma unroll
                for(int c=0;c<3;++c)
                    out[c*vr]=R[3*c]*sum[t][0]+R[3*c+1]*sum[t][1]+R[3*c+2]*sum[t][2];
            } else out[0]=sum[t][0];
        }
    }
}

// ---- Evaluation ----

struct Complex { double re,im; };
__device__ __forceinline__ Complex operator+(Complex a,Complex b) { return {a.re+b.re,a.im+b.im}; }
__device__ __forceinline__ Complex operator-(Complex a,Complex b) { return {a.re-b.re,a.im-b.im}; }
__device__ __forceinline__ Complex operator*(double a,Complex b) { return {a*b.re,a*b.im}; }
__device__ __forceinline__ Complex operator*(Complex a,double b) { return b*a; }
__device__ __forceinline__ Complex operator*(Complex a,Complex b) {
    return {fma(a.re,b.re,-a.im*b.im),fma(a.re,b.im,a.im*b.re)};
}
__device__ __forceinline__ Complex times_i(Complex a) { return {-a.im,a.re}; }
__device__ __forceinline__ double plus(double a,double b) { return a+b; }
__device__ __forceinline__ Complex plus(Complex a,double b) { return {a.re+b,a.im}; }

// Real k keeps the phases of the close split real.
template<bool real> using Phase=std::conditional_t<real,double,Complex>;
template<bool real> struct Wave { Phase<real> k,k2,k3,k5; double norm2; };
template<bool real> __device__ __forceinline__ void sine(Phase<real> z,Phase<real>& s,Phase<real>& c)
{
    if constexpr(real) sincos(z,&s,&c);
    else {
        double a,b;
        sincos(z.re,&a,&b);
        const double e=exp(z.im),ch=.5*(e+1/e),sh=.5*(e-1/e);
        s={a*ch,b*sh};
        c={b*ch,-a*sh};
    }
}

// Taylor coefficients in z^2 of sin(z)/z, g=(sin z-z cos z)/z^3 and (sin(z)/z-3g)/z^2.
constexpr int terms=11;
constexpr double taylor(int kind,int q)
{
    double f=q%2 ? -1:1;
    for(int i=2;i<=2*q+1;++i) f/=i;
    if(kind>0) f/=2*q+3;
    if(kind>1) f/=-(2*q+5);
    return f;
}
#define ROW(k) {taylor(k,0),taylor(k,1),taylor(k,2),taylor(k,3),taylor(k,4),taylor(k,5), \
                taylor(k,6),taylor(k,7),taylor(k,8),taylor(k,9),taylor(k,10)}
__constant__ double coefficients[3][terms]={ROW(0),ROW(1),ROW(2)};
#undef ROW
template<bool real> __device__ __forceinline__ Phase<real> horner(int kind,Phase<real> z2)
{
    Phase<real> sum{};
    #pragma unroll
    for(int q=terms-1;q>=0;--q) sum=plus(sum*z2,coefficients[kind][q]);
    return sum;
}

// Near and self targets. One block owns one patch, and eight lanes one pair.
template<Operator op,bool real>
__global__ void close_kernel(HelmholtzClose p,const double *rows,Wave<real> w,const double *sigma,double *values)
{
    constexpr int lanes=8,nc=components<op>,width=row_components<op>;
    __shared__ double S[vr][9];                          // x, normal, sw/(4 pi), density
    const size_t patch=blockIdx.x;
    for(int i=threadIdx.x;i<vr;i+=blockDim.x) {
        const size_t s=patch*vr+i;
        #pragma unroll
        for(int c=0;c<3;++c) { S[i][c]=p.sx[3*s+c]; S[i][3+c]=p.snx[3*s+c]; }
        S[i][6]=p.sw[s]/(4*pi); S[i][7]=sigma[2*s]; S[i][8]=sigma[2*s+1];
    }
    __syncthreads();
    const int lane=threadIdx.x%lanes;
    const unsigned mask=0xffu<<(threadIdx.x%32-lane);
    for(size_t j=p.offsets[patch]+threadIdx.x/lanes;j<size_t(p.offsets[patch+1]);j+=blockDim.x/lanes) {
        const double *t=p.tx+3*j,*row=rows+j*width*vr;
        Sum sum[2*nc];
        #pragma unroll 1
        for(int i=lane;i<vr;i+=lanes) {
            const double *y=S[i];
            const double d[3]={t[0]-y[0],t[1]-y[1],t[2]-y[2]};
            const double rr=fma(d[0],d[0],fma(d[1],d[1],d[2]*d[2])),r=sqrt(rr);
            const Phase<real> z=w.k*r;
            Phase<real> s,c,sinc{},g3{},h5{};
            sine<real>(z,s,c);
            // A self target is a source node, where only the series is finite.
            if(w.norm2*rr<1) {
                const Phase<real> z2=z*z;
                if constexpr(op==Operator::slp) sinc=w.k*horner<real>(0,z2);
                else g3=w.k3*horner<real>(1,z2);
                if constexpr(op==Operator::dlpn) h5=w.k5*horner<real>(2,z2);
            } else {
                const double inv=1/r;
                if constexpr(op==Operator::slp) sinc=s*inv;
                else g3=(s-z*c)*(inv*inv*inv);
                if constexpr(op==Operator::dlpn) h5=(w.k2*s*inv-3.*g3)*(inv*inv);
            }
            const Complex q{y[7],y[8]};
            const double weight=y[6],dn=fma(d[0],y[3],fma(d[1],y[4],d[2]*y[5]));
            Complex v[nc];
            if constexpr(op==Operator::slp) v[0]=row[i]*(c*q)+times_i(weight*(sinc*q));
            else {
                const Complex main=(c+z*s)*q,rest=times_i(weight*(g3*q));
                if constexpr(op==Operator::dlp) v[0]=row[i]*main+dn*rest;
                else {
                    Complex radial=-1.*rest;
                    if constexpr(op==Operator::dlpn)
                        radial=row[3*vr+i]*(w.k2*(c*q))+times_i((weight*dn)*(h5*q));
                    #pragma unroll
                    for(int a=0;a<3;++a) {
                        v[a]=row[a*vr+i]*main+d[a]*radial;
                        if constexpr(op==Operator::dlpn) v[a]=v[a]+y[3+a]*rest;
                    }
                }
            }
            #pragma unroll
            for(int a=0;a<nc;++a) { sum[2*a].add(v[a].re); sum[2*a+1].add(v[a].im); }
        }
        #pragma unroll
        for(int a=0;a<2*nc;++a) {
            double v=sum[a].value;
            #pragma unroll
            for(int l=lanes/2;l;l/=2) v+=__shfl_down_sync(mask,v,l,lanes);
            if(!lane) values[2*nc*j+a]=v;
        }
    }
}

// Mid targets use the direct sum over a finer rule. q holds the interpolated
// density times sw/(4 pi). One block owns one level of one patch.
__global__ void interpolate(HelmholtzMid m,const double *sigma,double *q)
{
    const int level=blockIdx.y;
    const int4 region=m.regions[4*blockIdx.x+level];
    if(!region.w) return;
    size_t base=0;
    for(int l=0;l<level;++l) base+=size_t(m.nodes[l])*vr;
    const double *P=m.interp+base;
    sigma+=2*size_t(vr)*blockIdx.x;
    for(int i=threadIdx.x;i<region.y;i+=blockDim.x) {
        Sum re,im;
        #pragma unroll 4
        for(int k=0;k<vr;++k) {
            const double a=P[size_t(k)*region.y+i];
            re.add(a*sigma[2*k]);
            im.add(a*sigma[2*k+1]);
        }
        const size_t s=size_t(region.x)+i;
        const double weight=m.sw[s]/(4*pi);
        q[2*s]=weight*re.value;
        q[2*s+1]=weight*im.value;
    }
}

template<Operator op,bool real>
__global__ void mid_kernel(HelmholtzMid m,Wave<real> w,const double *density,double *values)
{
    constexpr int lanes=16,nc=components<op>;
    const int lane=threadIdx.x%lanes;
    const unsigned mask=0xffffu<<(threadIdx.x%32-lane);
    #pragma unroll 1
    for(int l=0;l<4;++l) {
        const int4 region=m.regions[4*blockIdx.x+l];
        for(int k=threadIdx.x/lanes;k<region.w;k+=blockDim.x/lanes) {
            const size_t j=size_t(region.z)+k;
            const double *t=m.tx+3*j;
            Sum sum[2*nc];
            #pragma unroll 1
            for(int i=lane;i<region.y;i+=lanes) {
                const size_t s=size_t(region.x)+i;
                const double *y=m.sx+3*s;
                const double d[3]={t[0]-y[0],t[1]-y[1],t[2]-y[2]};
                const double rr=fma(d[0],d[0],fma(d[1],d[1],d[2]*d[2])),inv=rsqrt(rr),r=rr*inv;
                const Phase<real> z=w.k*r;
                Complex e;
                if constexpr(real) sincos(z,&e.im,&e.re);
                else {
                    sincos(z.re,&e.im,&e.re);
                    e=exp(-z.im)*e;
                }
                const Complex q=inv*(e*Complex{density[2*s],density[2*s+1]});
                Complex v[nc];
                if constexpr(op==Operator::slp) v[0]=q;
                else {
                    Complex u;                           // ikr
                    if constexpr(real) u={0,z}; else u=times_i(z);
                    const double inv2=inv*inv;
                    const Complex a=inv2*(q-u*q);
                    double dn=0;
                    if constexpr(op!=Operator::slpn) {
                        const double *normal=m.snx+3*s;
                        dn=fma(d[0],normal[0],fma(d[1],normal[1],d[2]*normal[2]));
                    }
                    if constexpr(op==Operator::dlp) v[0]=dn*a;
                    else {
                        Complex radial=-1.*a;
                        if constexpr(op==Operator::dlpn)
                            radial=(-dn*inv2)*(3.*a+inv2*(u*(u*q)));
                        #pragma unroll
                        for(int c=0;c<3;++c) {
                            v[c]=d[c]*radial;
                            if constexpr(op==Operator::dlpn) v[c]=v[c]+m.snx[3*s+c]*a;
                        }
                    }
                }
                #pragma unroll
                for(int c=0;c<nc;++c) { sum[2*c].add(v[c].re); sum[2*c+1].add(v[c].im); }
            }
            #pragma unroll
            for(int c=0;c<2*nc;++c) {
                double v=sum[c].value;
                #pragma unroll
                for(int h=lanes/2;h;h/=2) v+=__shfl_down_sync(mask,v,h,lanes);
                if(!lane) values[2*nc*j+c]=v;
            }
        }
    }
}

// Sum the mid and the close pairs of each target in patch order, then add both.
template<int width>
__global__ void gather(HelmholtzGather g,const double *mid,const double *close,double *out)
{
    const size_t t=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(t>=size_t(g.targets)) return;
    #pragma unroll 1
    for(int c=0;c<width;++c) {
        Sum a,b;
        if(mid) for(int i=g.mid_start[t];i<g.mid_start[t+1];++i) a.add(mid[size_t(g.mid_pair[i])*width+c]);
        if(close) for(int i=g.close_start[t];i<g.close_start[t+1];++i) b.add(close[size_t(g.close_pair[i])*width+c]);
        out[t*width+c]=a.value+b.value;
    }
}

void check(cudaError_t status,const char *stage)
{
    if(status!=cudaSuccess) throw std::runtime_error(std::string(stage)+": "+cudaGetErrorString(status));
}

// rows is for all pairs, or empty: then it is filled anew for each window of patches, and done(first,count,rows) uses it.
template<Operator op,class F>
void build_rows(const HelmholtzClose& p,const double *values,const double *coefficients,double *rows,F done)
{
    using pg16::Array;
    constexpr int halves=op==Operator::slp ? 2:1;
    constexpr int patch_window=128, pair_window=4096;
    std::vector<int> offsets(size_t(p.patches)+1),owner(p.m);
    check(cudaMemcpy(offsets.data(),p.offsets,offsets.size()*sizeof(int),cudaMemcpyDeviceToHost),"read pair offsets");
    for(int i=0;i<p.patches;++i) std::fill(owner.begin()+offsets[i],owner.begin()+offsets[i+1],i);
    const int window=std::min(p.patches,patch_window),capacity=std::min(p.m,pair_window);
    const Array<double> polynomials(values,size_t(vr)*vr),change(coefficients,size_t(vr)*vr);
    Array<double> part;
    if(!rows) {
        int most=0;
        for(int first=0;first<p.patches;first+=window)
            most=std::max(most,offsets[std::min(first+window,p.patches)]-offsets[first]);
        part.resize(size_t(most)*row_components<op>*vr);
    }
    const Array<double> fits(size_t(halves)*modes*vr*window);
    const Array<double> moments(size_t(capacity)*moment_count<op>),weights(size_t(capacity)*sets<op>*modes);
    const Array<int> patches(owner);

    qa16_cuda_backward_plan *raw=nullptr;
    check(qa16_cuda_backward_create(&raw,op==Operator::slp ? QA16_BACKWARD_SLP :
          op==Operator::dlpn ? QA16_BACKWARD_DLPN : QA16_BACKWARD_DLP),"create backward translation");
    const std::unique_ptr<qa16_cuda_backward_plan,decltype(&qa16_cuda_backward_destroy)> plan(raw,qa16_cuda_backward_destroy);
    const auto moment=p.n==16 ? moment_kernel<op,16>:moment_kernel<op,24>;
    for(int first=0;first<p.patches;first+=window) {
        const int count=std::min(window,p.patches-first);
        const int begin=offsets[first],end=offsets[first+count];
        if(begin==end) continue;
        const size_t f=first;
        double *window_rows=rows ? rows:part.data()-size_t(begin)*row_components<op>*vr;     // from the first pair of all
        check(qa16_cuda_polynomial_fit_r64(count,op==Operator::slp ? QA16_FIT_SLP:op==Operator::slpn ? QA16_FIT_NORMAL:QA16_FIT_SCALAR,
            polynomials.data(),p.lu+4*vr*vr*f,p.pivots+vr*f,p.info+f,p.snx+3*vr*f,p.frame+13*f,op==Operator::slp ? p.fm+vr*vr*f:nullptr,
            fits.data(),nullptr),"fit polynomials");
        for(int j=begin;j<end;j+=capacity) {
            const int m=std::min(capacity,end-j);
            std::vector<Tile> host;
            for(int i=j;i<j+m;) {
                const int stop=std::min({i+tile,j+m,offsets[owner[i]+1]});
                host.push_back({owner[i],i,stop-i});
                i=stop;
            }
            const Array<Tile> tiles(host);
            moment<<<m,32>>>(p,j,patches.data(),moments.data());
            check(cudaGetLastError(),"moments of the edge rule");
            check(qa16_cuda_backward_r64(plan.get(),m,p.local_tx+3*size_t(j),moments.data(),weights.data(),nullptr),
                  "translate backwards");
            row_kernel<op><<<int(host.size()),vr>>>(tiles.data(),j,first,count,p.frame,weights.data(),fits.data(),change.data(),window_rows);
            check(cudaGetLastError(),"Laplace weights");
            check(cudaDeviceSynchronize(),"Laplace weights");
        }
        done(first,count,window_rows);
    }
}

template<class F> void dispatch(Operator op,F f)
{
    switch(op) {
    case Operator::dlp: f(std::integral_constant<Operator,Operator::dlp>{}); break;
    case Operator::slp: f(std::integral_constant<Operator,Operator::slp>{}); break;
    case Operator::slpn: f(std::integral_constant<Operator,Operator::slpn>{}); break;
    case Operator::dlpn: f(std::integral_constant<Operator,Operator::dlpn>{}); break;
    default: throw std::invalid_argument("not a Helmholtz layer");
    }
}

template<bool real>
Wave<real> powers(const double *k)
{
    Wave<real> w;
    w.norm2=k[0]*k[0]+k[1]*k[1];
    if constexpr(real) w.k=k[0];
    else w.k={k[0],k[1]};
    const auto product=[](auto a,auto b) {
        if constexpr(real) return a*b;
        else return Complex{a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re};
    };
    w.k2=product(w.k,w.k); w.k3=product(w.k2,w.k); w.k5=product(w.k3,w.k2);
    return w;
}

template<Operator op,bool real>
void evaluate(const Helmholtz& h,const HelmholtzClose& c,const HelmholtzMid& m,const HelmholtzGather& g,
              const double *sigma,double *out,cudaStream_t stream)
{
    const Wave<real> w=powers<real>(h.k);
    if(!h.mid_values.empty()) {
        interpolate<<<dim3(m.patches,4),128,0,stream>>>(m,sigma,h.q.data());
        check(cudaGetLastError(),"interpolate Helmholtz density");
        mid_kernel<op,real><<<m.patches,128,0,stream>>>(m,w,h.q.data(),h.mid_values.data());
        check(cudaGetLastError(),"evaluate Helmholtz mid");
    }
    if(!h.rows.empty()) {
        close_kernel<op,real><<<c.patches,128,0,stream>>>(c,h.rows.data(),w,sigma,h.close_values.data());
        check(cudaGetLastError(),"evaluate Helmholtz close");
    }
    if(!g.targets) return;                             // rrq16_steps.cu adds the values of the pairs itself
    gather<2*components<op>><<<(unsigned(g.targets)+127)/128,128,0,stream>>>(
        g,h.mid_values.data(),h.close_values.data(),out);
    check(cudaGetLastError(),"gather Helmholtz");
}
}

void Helmholtz::setup(const HelmholtzClose& p,const double *values,const double *coefficients)
{
    dispatch(op,[&](auto tag) {
        constexpr Operator layer=decltype(tag)::value;
        rows.resize(size_t(p.m)*row_components<layer>*vr);
        close_values.resize(size_t(p.m)*2*components<layer>);
        build_rows<layer>(p,values,coefficients,rows.data(),[](int,int,const double*) {});
    });
}

void Helmholtz::close(const HelmholtzClose& p,const double *values,const double *coefficients,const double *sigma)
{
    dispatch(op,[&](auto tag) {
        constexpr Operator layer=decltype(tag)::value;
        close_values.resize(size_t(p.m)*2*components<layer>);
        build_rows<layer>(p,values,coefficients,nullptr,[&](int first,int count,const double *part) {
            HelmholtzClose c=p;                        // the pairs keep their numbers
            const size_t f=size_t(vr)*first;
            c.offsets+=first; c.sx+=3*f; c.snx+=3*f; c.sw+=f;
            if(k[1]==0) close_kernel<layer,true><<<count,128>>>(c,part,powers<true>(k),sigma+2*f,close_values.data());
            else close_kernel<layer,false><<<count,128>>>(c,part,powers<false>(k),sigma+2*f,close_values.data());
            check(cudaGetLastError(),"evaluate Helmholtz close");
        });
    });
}

void Helmholtz::setup(size_t source_rows,size_t pairs)
{
    q.resize(2*source_rows);
    mid_values.resize(pairs*(op==Operator::slpn || op==Operator::dlpn ? 6:2));
}

void Helmholtz::apply(const HelmholtzClose& c,const HelmholtzMid& m,const HelmholtzGather& g,
                      const double *sigma,double *out,cudaStream_t stream) const
{
    dispatch(op,[&](auto tag) {
        constexpr Operator layer=decltype(tag)::value;
        if(k[1]==0) evaluate<layer,true>(*this,c,m,g,sigma,out,stream);
        else evaluate<layer,false>(*this,c,m,g,sigma,out,stream);
    });
}
}
