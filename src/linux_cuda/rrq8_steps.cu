// Order 8, for the step-by-step flow of rrq.f90: the copies in and out, the arrays between the steps, and rrq's own steps, which
// are the density of step 4 and step 8. Sums and potentials are in FP32, frames, fits and edge integrals in FP64.
#include "rrq8_patch.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

namespace rrq8 {
namespace {
using lp8::Complex;
constexpr int patch_threads=32;                        // of a block that packs as many patches

__global__ void patch_kernel(int patches,const double *snx,const double *du,const double *dv,pg8::Nodes n,Group *g,int *code)
{
    const size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(p>=size_t(patches)) return;
    const auto at=[&](const double *a,size_t size) { return a ? a+size*p:nullptr; };
    Source& s=g->source[p];
    const int c=load_patch(g->tables,snx+3*nv*p,du+3*nv*p,dv+3*nv*p,
        {at(n.sx,3*nv),s.jn[0],at(n.vertices,9),at(n.edge,3*ng),at(n.deriv,3*ng)},s.jn[0],s.patch);
    if(c) atomicMax(code,c);
}

// Step 8. A block takes the near targets of one patch. uc is step 7's. For Helmholtz back has the wavenumber and the density.
template<int kernel> __global__ void close_kernel(const long long *start,const unsigned *group,const Group *g,const double *uc,
    const double *back,float *u,int *status)
{
    constexpr int out=outputs(kernel),size=out*parts(kernel);
    const size_t p=blockIdx.x;
    const long long a=start[p],b=start[p+1];
    const pg8::Frame<double>& f=g->source[p].patch.frame;
    int failed=0;
    for(long long j=first_of(group,a,b,near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        const double *r=uc+j*qa8::result_size(kernel);
        float *to=u+size*(a+place_of(group[j]));
        double v[size],sum=0;
        if constexpr(helmholtz(kernel)) {
            constexpr int K=qa8::rows(fit_of(kernel));
            double row[row_size(kernel)];
            const double *x=r+K*nv;
            const Complex<double> k{back[0],back[1]};
            const float *s=reinterpret_cast<const float*>(back+2)+p*nv*2;
            lp8::helm3d_rows<double,kernel>(x,f.y,f.normal,f.weight,k,reinterpret_cast<const double (*)[nv]>(r),Lane<double>{row,1});
            for(int c=0;c<size;++c) v[c]=0;
            for(int o=0;o<out;++o) for(int l=0;l<nv;++l) {
                const Complex<double> h=Complex<double>{row[2*(o*nv+l)],row[2*(o*nv+l)+1]}*Complex<double>{double(s[2*l]),double(s[2*l+1])};
                v[2*o]+=h.re; v[2*o+1]+=h.im;
            }
            if(lp8::helm3d_too_long(k,sqrt(pg8::dot(x,x))+f.size)) failed|=PG_GPU_WAVES;
        } else for(int c=0;c<size;++c) v[c]=r[c];
        for(int c=0;c<size;++c) { sum+=v[c]*0; to[c]+=float(v[c]); }
        if(!(sum==0)) failed|=PG_GPU_NONFINITE;
    }
    if(failed) atomicOr(status,failed);
}

// Adds up the patches' values at each target, in FP64.
__global__ void gather_kernel(long long m,const int *ids,int nout,const float *u,double *pot)
{
    for(long long j=(long long)blockIdx.x*blockDim.x+threadIdx.x;j<m;j+=(long long)gridDim.x*blockDim.x)
        for(int c=0;c<nout;++c) atomicAdd(pot+size_t(ids[j]-1)*nout+c,double(u[size_t(j)*nout+c]));
}

template<class T> T *reserve(size_t count)
{
    int64_t address;
    pg_gpu_reserve(double(count)*sizeof(T),&address);
    return reinterpret_cast<T*>(address);
}
template<class T> T *upload(const T *host,size_t count)
{
    T *p=reserve<T>(count);
    return p && cudaMemcpy(p,host,count*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess ? p:nullptr;
}
template<class T> int64_t address_of(const T *p) { return reinterpret_cast<int64_t>(p); }
}
}

// All return 0, or one of
//   -1  a degenerate patch     -2  a wrong size of an input     -3  no code yet     -7  not enough memory, or another error of CUDA
//   -100  a patch that the CPU would cut: refine the mesh there     -100 minus the bits of pg_gpu_status, from the copy out
extern "C" {
// The arrays between the steps: x, the patches (nx, frame, qhat, edge and deriv), group, u, f, back, fit, the weights, omega and uc.
// Arrays of an apply that failed go first.
int rrq8_cuda_reserve_r32(const int *ikernel,const int *npatches,const int64_t *m,int64_t *address)
{
    using namespace rrq8;
    if(!known(*ikernel)) return -3;
    pg_gpu_free();
    const size_t P=*npatches,M=*m;
    with_kernel(*ikernel,[&](auto k) {
        const size_t density=P*nv*density_size(k);
        double *back=reserve<double>(helmholtz(k) ? 2+(density+1)/2:1);
        const int64_t a[]={address_of(reserve<float>(P*RRQ8_MID_NODES*node_size(k))),address_of(reserve<char>(group_bytes(*npatches))),
            address_of(reserve<unsigned>(M)),address_of(reserve<float>(M*outputs(k)*parts(k))),address_of(reserve<float>(density)),
            address_of(back),address_of(reserve<double>(P*qa8::fit_size(k))),address_of(reserve<line8::Weights<double>>(M)),
            address_of(reserve<double>(M)),address_of(reserve<double>(M*qa8::result_size(k)))};
        std::copy(std::begin(a),std::end(a),address);
    });
    return std::find(address,address+10,0)==address+10 ? 0:-7;
}

// The group of patches, the densities in FP32, and the targets of all patches, one patch after another. address: start, tx, tnx,
// self, hself, the patches and the densities. edge and deriv are null if the edges come from the nodes.
int rrq8_cuda_copy_in_r32(const rrq8_cuda_tables *t,const rrq8_cuda_sources *s,const long long *start,const int64_t *m,const double *tx,
    const double *tnx,const int *self,const int *hself,const int *nin,const double *sigma,int64_t *address)
{
    using namespace rrq8;
    const size_t P=s->patches,M=*m,density=P*nv*size_t(*nin);
    std::vector<char> head(offsetof(Group,source));
    Group *host=reinterpret_cast<Group*>(head.data());
    const Tables<double> fit(*t);
    static_assert(sizeof fit.fit==sizeof host->fit);
    host->tables=*t;
    std::copy_n(reinterpret_cast<const double*>(&fit.fit),sizeof host->fit/sizeof(double),host->fit);
    std::copy_n(t->mid_p[0],nv*RRQ8_MID_NODES,host->interp[0]);
    std::copy_n(t->mid_w,RRQ8_MID_NODES,host->weight);
    std::vector<long long> first(start,start+P+1);
    for(long long& i:first) --i;
    const std::vector<float> values(sigma,sigma+density);

    Group *g=reinterpret_cast<Group*>(reserve<char>(group_bytes(s->patches)));
    int *code=reserve<int>(1);
    const double *sx=upload(s->sx,3*nv*P),*snx=upload(s->snx,3*nv*P),*du=upload(s->du,3*nv*P),*dv=upload(s->dv,3*nv*P);
    const double *vertices=upload(s->vertices,9*P),*edge=s->edge ? upload(s->edge,3*ng*P):nullptr,*deriv=s->deriv ? upload(s->deriv,3*ng*P):nullptr;
    const double *points=upload(tx,3*M),*normals=*nin==3 ? upload(tnx,3*M):points;       // only Stokes traction reads normals
    const int64_t a[]={address_of(upload(first.data(),P+1)),address_of(points),address_of(normals),
        address_of(upload(self,M)),address_of(upload(hself,M)),address_of(g),address_of(upload(values.data(),density))};
    if(std::find(std::begin(a),std::end(a),0)!=std::end(a) || !code || !sx || !snx || !du || !dv || !vertices || (s->edge && !edge) ||
       (s->deriv && !deriv)) return -7;
    std::copy(std::begin(a),std::end(a),address);
    if(!P) return 0;
    int bad=0;
    cudaMemcpy(g,host,head.size(),cudaMemcpyHostToDevice);
    cudaMemsetAsync(code,0,sizeof(int),0);
    patch_kernel<<<int((P+patch_threads-1)/patch_threads),patch_threads>>>(s->patches,snx,du,dv,{sx,nullptr,vertices,edge,deriv},g,code);
    if(cudaMemcpy(&bad,code,sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess || started()) return -7;
    return bad==2 ? -100:bad ? -1:0;
}

int rrq8_cuda_copy_out_r32(const float *u,const int64_t *m,const int *ids,const int *nout,const int *nt,double *pot)
{
    using namespace rrq8;
    int info=rrq16_cuda_copy_out_r64(const_cast<float*>(u),ids,*nt,pot);      // -3 if u is not of order 16
    if(info!=-3) return info;
    const size_t n=size_t(*nt)*size_t(*nout);
    info=0;
    if(*m) {
        const int *list=upload(ids,*m);
        double *sum=reserve<double>(n);
        if(list && sum) {
            cudaMemsetAsync(sum,0,n*sizeof(double),0);
            gather_kernel<<<int(std::min<int64_t>((*m+255)/256,65536)),256>>>(*m,list,*nout,u,sum);
            const int code=pg_gpu_wait();
            info=code<0 || cudaMemcpy(pot,sum,n*sizeof(double),cudaMemcpyDeviceToHost)!=cudaSuccess ? -7:code ? -100-code:0;
        } else info=-7;
    } else std::fill_n(pot,n,0.);
    pg_gpu_free();
    return info;
}

// Step 4, the densities to fit: the density itself. The GPU fits all modes for Helmholtz, and back keeps the wavenumber and
// the density for step 8.
int rrq8_gpu_density_r32(const int *ikernel,const double *zk,const int *nv,const int *npatches,const float *sigma,float *f,double *back)
{
    if(*nv==RRQ16_NODES) return rrq16_gpu_density_r64(zk,f);
    if(*nv!=RRQ8_NODES || !rrq8::known(*ikernel)) return -3;
    const size_t bytes=size_t(*npatches)*RRQ8_NODES*(lp8::inputs(*ikernel)*lp8::parts(*ikernel))*sizeof(float);
    cudaMemcpyAsync(f,sigma,bytes,cudaMemcpyDeviceToDevice,0);
    if(lp8::helmholtz(*ikernel)) {
        cudaMemcpy(back,zk,2*sizeof(double),cudaMemcpyHostToDevice);
        cudaMemcpyAsync(back+2,sigma,bytes,cudaMemcpyDeviceToDevice,0);
    }
    return rrq8::started();
}

// Step 8. frame has the patches, and u(nout,m) the far sums, to which this adds.
int rrq8_gpu_close_r32(const int *ikernel,const int *nv,const int *npatches,const int64_t *m,const long long *start,const unsigned *group,
    const rrq8::Group *frame,const double *uc,const double *back,float *u)
{
    if(*nv==RRQ16_NODES) return rrq16_gpu_close_r64(u);
    if(*nv!=RRQ8_NODES || !rrq8::known(*ikernel)) return -3;
    int *status=pg_gpu_status();
    if(!status) return -7;
    if(!*m) return 0;
    rrq8::with_kernel(*ikernel,[&](auto k) {
        rrq8::close_kernel<k><<<*npatches,rrq8::threads>>>(start,group,frame,uc,back,u,status);
    });
    return rrq8::started();
}
}
