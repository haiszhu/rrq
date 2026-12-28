// The host's side of the CUDA kernels: the device arrays for all libraries, and steps 1 and 2 at order 8. All kernels run in
// the default stream, one after another. This process has one GPU, the current one of its host thread.
#include "launch.cuh"
#include <vector>

// ---- The arrays. ----
namespace {
struct Array { void *p; double bytes; };
std::vector<Array> arrays;
int *status=nullptr;

// The memory of freed arrays stays with the process for the next apply.
bool keep_memory()
{
    int device;
    cudaMemPool_t pool;
    if(cudaGetDevice(&device)!=cudaSuccess || cudaDeviceGetDefaultMemPool(&pool,device)!=cudaSuccess) return false;
    unsigned long long all=~0ull;
    return cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&all)==cudaSuccess;
}
}

extern "C" {
void pg_gpu_reserve(double bytes,int64_t *address)
{
    void *p=nullptr;
    if(arrays.empty() && !keep_memory()) { *address=0; return; }
    if(cudaMallocAsync(&p,size_t(bytes>0 ? bytes:1),0)!=cudaSuccess) { cudaGetLastError(); p=nullptr; }
    else arrays.push_back({p,bytes});
    *address=reinterpret_cast<int64_t>(p);
}
double pg_gpu_size(const void *address)
{
    for(const Array& a:arrays) if(a.p==address) return a.bytes;
    return 0;
}
int *pg_gpu_status(void)
{
    if(!status) {
        int64_t address;
        pg_gpu_reserve(sizeof(int),&address);
        status=reinterpret_cast<int*>(address);
        if(status) cudaMemsetAsync(status,0,sizeof(int),0);
    }
    return status;
}
int pg_gpu_wait(void)
{
    int code=0;
    const cudaError_t error=status ? cudaMemcpy(&code,status,sizeof code,cudaMemcpyDeviceToHost):cudaStreamSynchronize(0);
    return error==cudaSuccess && cudaGetLastError()==cudaSuccess ? code:-1;
}
void pg_gpu_free(void)
{
    for(const Array& a:arrays) cudaFreeAsync(a.p,0);
    arrays.clear();
    status=nullptr;
}
}

// ---- Steps 1 and 2. 0, -3 where there is no code yet, or -7 if CUDA cannot start the kernel. ----
namespace rrq8 {
namespace {
constexpr int nv=RRQ8_NODES,nmid=RRQ8_MID_NODES;

// Step 1. A block takes one patch to the nodes of all six rules, of which the first is VR8 itself.
template<int kernel> __global__ void interpolate_kernel(const Group *g,const float *sigma,float *x)
{
    constexpr int in=density_size(kernel),geo=geometry(kernel),columns=geo>3 ? 6:4,size=node_size(kernel);
    constexpr bool normals=geo>3;
    constexpr double factor=lp8::layer_factor(kernel);
    __shared__ float vr[nv][columns],density[nv][in];
    const size_t p=blockIdx.x;
    const Source& s=g->source[p];
    sigma+=p*nv*in; x+=p*nmid*size;
    for(int i=threadIdx.x;i<nv;i+=blockDim.x) {
        const double *y=s.patch.frame.y[i],*jn=s.jn[i];
        for(int k=0;k<3;++k) vr[i][k]=float(y[k]);
        if constexpr(normals) for(int k=0;k<3;++k) vr[i][3+k]=float(factor*jn[k]);
        else vr[i][3]=float(factor*sqrt(lp8::dot(jn,jn)));
        for(int c=0;c<in;++c) density[i][c]=sigma[i*in+c];
    }
    __syncthreads();
    for(int k=threadIdx.x;k<nmid;k+=blockDim.x) {
        float a[geo],f[in];
        for(int c=0;c<geo;++c) a[c]=0;
        for(int c=0;c<in;++c) f[c]=0;
        for(int i=k<nv ? k:0;i<(k<nv ? k+1:nv);++i) {
            const float w=k<nv ? 1.f:g->interp[i][k],*v=vr[i],h=normals ? w:w*v[3];
            for(int c=0;c<geo;++c) a[c]+=w*v[c];
            for(int c=0;c<in;++c) f[c]+=h*density[i][c];
        }
        const float weight=g->weight[k];
        for(int c=0;c<geo;++c) x[k*size+c]=a[c];
        for(int c=0;c<in;++c) x[k*size+geo+c]=weight*f[c];
    }
}

// Step 2. A block finds the class of its patch's targets and lists them by class.
__global__ void route_kernel(const Group *g,const long long *start,const double *tx,const int *self,pg8::Cuts cuts,
    unsigned char *classes,unsigned *group)
{
    __shared__ int number[pg8::classes],next[pg8::classes];
    const size_t p=blockIdx.x;
    const int me=threadIdx.x;
    const long long a=start[p],b=start[p+1];
    const pg8::Frame<double>& f=g->source[p].patch.frame;
    if(me<pg8::classes) number[me]=0;
    __syncthreads();
    for(long long j=a+me;j<b;j+=blockDim.x) {
        const int c=self[j] ? self_class:pg8::route(tx+3*j,f.vertex,f.inward,f.bend,cuts);
        classes[j]=(unsigned char)c;
        atomicAdd(number+c,1);
    }
    __syncthreads();
    if(!me) for(int c=0,n=0;c<pg8::classes;++c) { next[c]=n; n+=number[c]; }
    __syncthreads();
    for(long long j=a+me;j<b;j+=blockDim.x)
        group[a+atomicAdd(next+classes[j],1)]=unsigned(classes[j])<<place_bits|unsigned(j-a);
}
}
}

// sx is copy-in's group of patches and sigma its densities. x(node_size,654,P) gets the finer nodes. nx gets the patches again:
// the arrays of the frames and the edges are the same one, so that step 4 has nothing left to compute for them.
extern "C" int pg8_gpu_interpolate_r32(const int *ikernel,const void *tables,const int *nv,const int *npatches,
    const rrq8::Group *sx,const int *nin,const float *sigma,float *x,void *nx)
{
    if(*nv==RRQ16_NODES) return pg16_gpu_interpolate_r64(x);
    if(!tables || *nv!=RRQ8_NODES || !rrq8::known(*ikernel) || *nin!=rrq8::density_size(*ikernel)) return -3;
    if(!*npatches) return 0;
    rrq8::with_kernel(*ikernel,[&](auto k) { rrq8::interpolate_kernel<k><<<*npatches,rrq8::threads>>>(sx,sigma,x); });
    cudaMemcpyAsync(nx,sx,rrq8::group_bytes(*npatches),cudaMemcpyDeviceToDevice,0);
    return rrq8::started();
}

// start(P+1), tx(3,m) and hself(m) are copy-in's. The limits in the tables have the margin already.
extern "C" int pg8_gpu_route_r32(const int *ikernel,const rrq8_cuda_tables *tables,const double *margin,const int *nv,const int64_t *m,
    const long long *start,const double *tx,const int *hself,const rrq8::Group *sx,unsigned *group)
{
    (void)margin;
    if(*nv==RRQ16_NODES) return pg16_gpu_route_r64(group);
    const int patches=int(pg_gpu_size(start)/sizeof *start)-1;
    if(!tables || *nv!=RRQ8_NODES || !rrq8::known(*ikernel) || patches<0) return -3;
    if(!*m) return 0;
    int64_t classes;
    pg_gpu_reserve(double(*m),&classes);
    if(!classes) return -7;
    rrq8::route_kernel<<<patches,rrq8::threads>>>(sx,start,tx,hself,rrq8::cuts_of(*tables,*ikernel),
        reinterpret_cast<unsigned char*>(classes),group);
    return rrq8::started();
}
