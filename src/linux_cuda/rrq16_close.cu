#include "rrq16_close.hpp"

namespace rrq16::detail {
namespace {
constexpr unsigned threads = 128;
constexpr unsigned lanes = 8;

__global__ void rebase(int patches,const int *src,int *dst,int first,int count) {
    const unsigned p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<=unsigned(patches)) dst[p]=min(count,max(0,src[p]-first));
}

// Compensate both the local dot products and the ordered sum over patches.
// Build with --fmad=false to keep the residual arithmetic explicit.
template<class T> struct Sum {
    T value = 0, correction = 0;
    __device__ void add(T x)
    {
        const T y = x - correction;
        const T next = value + y;
        correction = (next - value) - y;
        value = next;
    }
};

// One block per patch. Eight adjacent lanes visit the 48 or 72 contiguous
// edge nodes of one pair. Other groups can finish their patch independently.
template<class T, int rows>
__global__ void contract(const int *offsets, const int *self, const T *g1, const T *g3,
                         const T *gas, const T *w1, const T *w3, const T *omega, T *values, const T *slp_frame)
{
    constexpr T pi = T(3.141592653589793238462643383279502884);
    const unsigned lane = threadIdx.x % lanes;
    const unsigned mask = 0xffu << (threadIdx.x % warpSize - lane);
    const unsigned end = offsets[blockIdx.x+1];
    for (unsigned j = offsets[blockIdx.x] + threadIdx.x / lanes; j < end; j += threads / lanes) {
        Sum<T> a, b;
        #pragma unroll
        for (unsigned k = 0; k < rows; k += lanes) {
            const size_t i = size_t(j)*rows + k + lane;
            a.add(g1[i]*w1[i]);
            b.add(g3[i]*w3[i]);
        }
        T s1 = a.value, s3 = b.value;
        #pragma unroll
        for (int d = lanes/2; d; d /= 2) {
            s1 += __shfl_down_sync(mask, s1, d, lanes);
            s3 += __shfl_down_sync(mask, s3, d, lanes);
        }
        if (!lane) {
            const T angle = omega[j] + (self[j] ? T(2)*pi : T(0));
            const T moment=s1+s3+gas[j]*angle;
            values[j] = slp_frame ? moment/(T(4)*pi*slp_frame[13ull*blockIdx.x+12])
                                  : -moment/(T(4)*pi);
        }
    }
}

// Three left quaternion products, shared by the real contractions
// and the projected cubic weights.
template<class T>
__device__ void products(const T *v,const T *f,T *out)
{
    out[0]=v[0]*f[3]-v[1]*f[2]+v[2]*f[1];
    out[1]=v[0]*f[2]+v[1]*f[3]-v[2]*f[0];
    out[2]=v[1]*f[0]-v[0]*f[1]+v[2]*f[3];
}

// Four compensated vector integrals per target require more registers in FP64.
template<class T> constexpr unsigned joint_threads=sizeof(T)==8 ? 192:384;

// A block owns one source patch. The joint Stokes path reuses each edge
// node's geometry and weights for three traction fits and the centered SLP.
// Preserve the independent compensated sums and the order of edge nodes.
template<class T,int n,bool joint=false>
__global__ void __launch_bounds__(joint ? joint_threads<T> : threads)
contract_slpn(const int *offsets,const int *self,const T *fields,
    const T *linear,const T *w1,const T *w3,const T *omega,const T *frame,
    const T *edge,const T *deriv,const T *tx,const int *slot,const T *cubic,T *values,
    TractionOutput<T> traction)
{
    constexpr T pi=T(3.141592653589793238462643383279502884);
    constexpr int count=joint ? 4:1;
    const size_t p=blockIdx.x;
    // Window offsets are rebased. The final window can be shorter than
    // the scratch capacity, so use its actual pair count as the field stride.
    const size_t pitch=joint ? offsets[gridDim.x]:0;
    edge+=p*9*n;
    deriv+=p*9*n;
    frame+=p*13;
    for(size_t j=offsets[p]+threadIdx.x;j<size_t(offsets[p+1]);j+=blockDim.x) {
        const T *t=tx+3*j;
        Sum<T> a[count][3],b[count][3];
        T f[count][4];
        #pragma unroll
        for(int r=0;r<count;++r) {
            const T *l=linear+4*(r*pitch+j);
            f[r][0]=l[0]; f[r][1]=l[1]; f[r][2]=l[2]; f[r][3]=-l[3];
        }
        #pragma unroll 1
        for(int e=0;e<3;++e) {
            const size_t q=3*j+e, start=q*n;
            const int id=slot ? slot[q]:-1;
            // Limit live registers when carrying four sets of compensated sums.
            constexpr int unroll_nodes=joint ? 1:2;
            #pragma unroll unroll_nodes
            for(int k=0;k<n;++k) {
                const T *node=edge+3*(e*n+k), *d=deriv+3*(e*n+k);
                const T x=node[0]-t[0],y=node[1]-t[1],z=node[2]-t[2];
                const T xx=x*x,yy=y*y,zz=z*z,xy=x*y,xz=x*z,yz=y*z;
                const T inv=T(1)/sqrt(xx+yy+zz);
                const T g[3]={-(yy+zz)*d[0]+xy*d[1]+xz*d[2],
                              xy*d[0]-(xx+zz)*d[1]+yz*d[2],
                              xz*d[0]+yz*d[1]-(xx+yy)*d[2]};
                const size_t h=start+k;
                const T weight1=w1[h],weight3=id>=0 ? T(0):w3[h];
                const T inv3=inv*inv*inv;
                const T *moment=id>=0 ? cubic+3*(size_t(id)*n+k):g;
                #pragma unroll
                for(int r=0;r<count;++r) {
                    T v1[3],v3[3];
                    products(d,f[r],v1);
                    products(moment,fields+4*(r*pitch*3*n+h),v3);
                    #pragma unroll
                    for(int c=0;c<3;++c) {
                        a[r][c].add(inv*v1[c]*weight1);
                        b[r][c].add(id>=0 ? v3[c] : inv3*v3[c]*weight3);
                    }
                }
            }
        }
        const T angle=omega[j]+(self[j] ? T(2)*pi : T(0));
        #pragma unroll
        for(int r=0;r<count;++r) {
            T local[3]={},global[3];
            #pragma unroll
            for(int c=0;c<3;++c) local[c]+=a[r][c].value+b[r][c].value+f[r][c]*angle;
            #pragma unroll
            for(int c=0;c<3;++c) {
                const T *v=frame+3*c;
                global[c]=(v[0]*local[0]+v[1]*local[1]+v[2]*local[2])/(T(4)*pi);
            }
            if(r+1<count) {
                const T *normal=traction.normals+3ull*traction.ids[j];
                traction.values[3*j+r]=normal[0]*global[0]+normal[1]*global[1]+normal[2]*global[2];
            } else {
                #pragma unroll
                for(int c=0;c<3;++c) values[3*j+c]=global[c];
            }
        }
    }
}

// T.F^[c] is already projected on the swapped edges. Add D.F, U.L and
// c J there. Uniform and real-exterior edges retain their direct powers.
// All distances here are in the local frame. Its solid-angle gradient
// is R grad(Omega) / alpha, so the final -alpha R^T applies to all terms.
template<class T,int n>
__global__ void contract_dlpn(const int *offsets,const int *self,const T *fields,
    const T *dot,const T *linear,const T *w1,const T *w3,const T *w5,
    const T *omega,const T *frame,const T *edge,const T *deriv,const T *tx,
    const int *slot,const T *jac,T *values)
{
    constexpr T pi=T(3.141592653589793238462643383279502884);
    const size_t p=blockIdx.x;
    edge+=p*9*n;
    deriv+=p*9*n;
    frame+=p*13;
    const unsigned i=threadIdx.x;
    for(size_t j=offsets[p]+i;j<size_t(offsets[p+1]);j+=blockDim.x) {
        const T *l=linear+16*j,*t=tx+3*j;
        Sum<T> integrals[3],gradomega[3];
        T local[3]={};
        #pragma unroll 1
        for(int e=0;e<3;++e) {
            const size_t q=3*j+e,start=q*n;
            if(slot[q]>=0) {
                const T *df=jac+size_t(slot[q])*(9*n+12);
                #pragma unroll
                for(int c=0;c<3;++c) {
                    const T *u=df+9*n+3*c;
                    integrals[c].add(u[0]*l[0]+u[1]*l[1]+u[2]*l[2]);
                    gradomega[c].add(df[9*n+9+c]);
                }
                #pragma unroll 1
                for(int k=0;k<n;++k) {
                    const size_t h=start+k;
                    const T *y=edge+3*(e*n+k), *d=deriv+3*(e*n+k), *f=fields+3*h;
                    const T x=y[0]-t[0],v=y[1]-t[1],z=y[2]-t[2];
                    const T base=w1[h]/sqrt(x*x+v*v+z*z);
                    #pragma unroll
                    for(int c=0;c<3;++c) {
                        const T *lc=l+4*(c+1), *a=df+9*k+3*c;
                        integrals[c].add(base*(d[0]*lc[0]+d[1]*lc[1]+d[2]*lc[2])+dot[3*h+c]
                            +a[0]*f[0]+a[1]*f[1]+a[2]*f[2]);
                    }
                }
                continue;
            }
            #pragma unroll 1
            for(int k=0;k<n;++k) {
                const size_t h=start+k;
                const T *y=edge+3*(e*n+k), *d=deriv+3*(e*n+k), *f=fields+3*h;
                T r[3],rr=0,rt=0,rf=0,tf=0,tl=0;
                #pragma unroll
                for(int c=0;c<3;++c) {
                    r[c]=y[c]-t[c];
                    rr+=r[c]*r[c];
                    rt+=r[c]*d[c];
                    rf+=r[c]*f[c];
                    tf+=d[c]*f[c];
                    tl+=d[c]*l[c];
                }
                const T inv=T(1)/sqrt(rr),inv3=inv*inv*inv;
                const T bf=rt*rf-rr*tf;
                #pragma unroll
                for(int c=0;c<3;++c) {
                    const T *lc=l+4*(c+1);
                    const int a=(c+1)%3,b=(c+2)%3;
                    gradomega[c].add((r[a]*d[b]-r[b]*d[a])*inv3*w3[h]);
                    const T g1=(d[0]*lc[0]+d[1]*lc[1]+d[2]*lc[2])*inv;
                    const T g3=(dot[3*h+c]+r[c]*tl-f[c]*rt-d[c]*rf+2*r[c]*tf)*inv3;
                    const T g5=3*r[c]*bf*inv3*inv*inv;
                    integrals[c].add(g1*w1[h]+g3*w3[h]+g5*w5[h]);
                }
            }
        }
        const T angle=omega[j]+(self[j] ? T(2)*pi : T(0));
        #pragma unroll
        for(int c=0;c<3;++c)
            local[c]+=integrals[c].value+l[4*c+7]*angle+l[3]*gradomega[c].value;
        #pragma unroll
        for(int c=0;c<3;++c) {
            const T *v=frame+3*c;
            values[3*j+c]=-frame[12]*(v[0]*local[0]+v[1]*local[1]+v[2]*local[2])/(T(4)*pi);
        }
    }
}

template<int components,class T>
__global__ void gather(unsigned targets, const int *start, const int *pair,
                       const T *values, T *result)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= targets) return;
    Sum<T> total[components];
    for (int i = start[t]; i < start[t+1]; ++i)
        for (int c=0;c<components;++c) total[c].add(values[components*size_t(pair[i])+c]);
    for (int c=0;c<components;++c) result[components*size_t(t)+c] += total[c].value;
}
}

template<class T>
cudaError_t gather_vector(int targets,const int *start,const int *pair,const T *v,T *u,cudaStream_t stream)
{
    gather<3><<<(unsigned(targets)+threads-1)/threads,threads,0,stream>>>(targets,start,pair,v,u);
    return cudaGetLastError();
}
template cudaError_t gather_vector<double>(int,const int*,const int*,const double*,double*,cudaStream_t);
template cudaError_t gather_vector<float>(int,const int*,const int*,const float*,float*,cudaStream_t);

cudaError_t bound_offsets(int patches,const int *src,int *dst,int first,int count,cudaStream_t stream)
{
    rebase<<<(patches+256)/256,256,0,stream>>>(patches,src,dst,first,count);
    return cudaGetLastError();
}


template<class T>
cudaError_t add_close(int patches, int order, int targets, const int *offsets,
                      const int *start, const int *pair, const int *self,
                      const T *g1, const T *g3, const T *gas,
                      const T *w1, const T *w3, const T *omega,
                      T *values, T *result, cudaStream_t stream, const T *slp_frame)
{
    if (order == 16)
        contract<T,48><<<patches,threads,0,stream>>>(offsets,self,g1,g3,gas,w1,w3,omega,values,slp_frame);
    else if (order == 24)
        contract<T,72><<<patches,threads,0,stream>>>(offsets,self,g1,g3,gas,w1,w3,omega,values,slp_frame);
    else
        return cudaErrorInvalidValue;
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess || !result) return status;
    const unsigned blocks = (unsigned(targets) + threads - 1) / threads;
    gather<1><<<blocks,threads,0,stream>>>(targets,start,pair,values,result);
    return cudaGetLastError();
}

template cudaError_t add_close<double>(int,int,int,const int*,const int*,const int*,const int*,
    const double*,const double*,const double*,const double*,const double*,const double*,
    double*,double*,cudaStream_t,const double*);
template cudaError_t add_close<float>(int,int,int,const int*,const int*,const int*,const int*,
    const float*,const float*,const float*,const float*,const float*,const float*,
    float*,float*,cudaStream_t,const float*);

template<class T>
cudaError_t add_slpn(int patches,int order,int targets,const int *offsets,
                     const int *start,const int *pair,const int *self,
                     const T *fields,const T *linear,const T *w1,const T *w3,
                     const T *omega,const T *frame,const T *edge,const T *deriv,
                     const T *tx,const int *slot,const T *cubic,T *values,T *result,cudaStream_t stream,
                     TractionOutput<T> traction)
{
    if(order!=16 && order!=24) return cudaErrorInvalidValue;
    auto kernel=order==16 ? contract_slpn<T,16> : contract_slpn<T,24>;
    unsigned block=threads;
    if(traction.values) {
        kernel=order==16 ? contract_slpn<T,16,true> : contract_slpn<T,24,true>;
        block=joint_threads<T>;
    }
    kernel<<<patches,block,0,stream>>>(offsets,self,fields,linear,w1,w3,omega,
        frame,edge,deriv,tx,slot,cubic,values,traction);
    const auto status=cudaGetLastError();
    if(status!=cudaSuccess || !result) return status;
    const unsigned blocks=(unsigned(targets)+threads-1)/threads;
    gather<3><<<blocks,threads,0,stream>>>(targets,start,pair,values,result);
    return cudaGetLastError();
}

template cudaError_t add_slpn<double>(int,int,int,const int*,const int*,const int*,const int*,
    const double*,const double*,const double*,const double*,const double*,const double*,
    const double*,const double*,const double*,const int*,const double*,
    double*,double*,cudaStream_t,TractionOutput<double>);
template cudaError_t add_slpn<float>(int,int,int,const int*,const int*,const int*,const int*,
    const float*,const float*,const float*,const float*,const float*,const float*,
    const float*,const float*,const float*,const int*,const float*,
    float*,float*,cudaStream_t,TractionOutput<float>);

template<class T>
cudaError_t add_dlpn(int patches,int order,const int *offsets,const int *self,
                     const T *fields,const T *dot,const T *linear,const T *w1,const T *w3,
                     const T *w5,const T *omega,const T *frame,const T *edge,const T *deriv,
                     const T *tx,const int *slot,const T *jac,T *values,cudaStream_t stream)
{
    if(order==16)
        contract_dlpn<T,16><<<patches,threads,0,stream>>>(offsets,self,fields,dot,linear,w1,w3,w5,omega,
            frame,edge,deriv,tx,slot,jac,values);
    else if(order==24)
        contract_dlpn<T,24><<<patches,threads,0,stream>>>(offsets,self,fields,dot,linear,w1,w3,w5,omega,
            frame,edge,deriv,tx,slot,jac,values);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

template cudaError_t add_dlpn<double>(int,int,const int*,const int*,
    const double*,const double*,const double*,const double*,const double*,const double*,const double*,const double*,
    const double*,const double*,const double*,const int*,const double*,
    double*,cudaStream_t);
template cudaError_t add_dlpn<float>(int,int,const int*,const int*,
    const float*,const float*,const float*,const float*,const float*,const float*,const float*,const float*,
    const float*,const float*,const float*,const int*,const float*,
    float*,cudaStream_t);
}
