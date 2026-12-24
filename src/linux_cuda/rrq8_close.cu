// The near and self pairs of the order-8 plan. A block fits a patch in shared memory,
// then a block evaluates its targets, for one density or as rows of weights.
#include "rrq8_plan.hpp"
#include "rrq8_patch.cuh"
#include <algorithm>
#include <memory>
#include <type_traits>

namespace rrq8 {
namespace {
using lp8::Complex; using qa8::nf;
constexpr int threads=128;
__host__ __device__ constexpr int edge_table(int k) { return ng*qa8::moments(fit_of(k)); }     // numbers of a patch
// Codes of a patch: 1 singular fit. counts: roots, nonfinite results, long waves.
struct Status { int code,patch,roots,nonfinite,waves; };

struct Block {
#ifdef __CUDA_ARCH__
    __host__ __device__ int id() const { return threadIdx.x; }
    __host__ __device__ int size() const { return blockDim.x; }
    __host__ __device__ void sync() const { __syncthreads(); }
#else
    __host__ __device__ int id() const { return 0; }
    __host__ __device__ int size() const { return 1; }
    __host__ __device__ void sync() const {}
#endif
};

// The fits of a batch
template<class S> struct Fits {
    const Tables<S> *tables;
    const Patch<S> *patches;
    S *fields,*edge,*coef,*maps;
    Complex<S> wave;
    const double *xyz,*normals;
    Status *status;
};

// The matrix of a fit takes 97 KB of shared memory in FP64, so one block runs on each
// SM. The right side joins it if there is only one.
extern __shared__ double memory[];
template<class S> constexpr size_t shared_bytes(int columns)
{
    return sizeof(S)*(4*nf*nf+(columns==1 ? qa8::right_side(1):0))+nf*sizeof(long long)+nf*sizeof(int);
}
__host__ __device__ constexpr int fields_size(int k,int columns)
{
    return (columns==1 ? 0:qa8::right_side(columns))+qa8::field(columns)+qa8::second_field(fit_of(k),columns);
}

template<class S,class A,int kernel,int M>
__global__ void fit_kernel(Fits<S> f,const Patch<double> *frames,Patch<S> *patches,const long long *offsets,const A *sigma)
{
    constexpr Layer layer=fit_of(kernel);
    const int i=blockIdx.x,me=threadIdx.x;
    if(offsets[classes*i+levels]==offsets[classes*(i+1)]) return;
    const Block team;
    if constexpr(!std::is_same_v<S,double>) {
        // FP64 up to R, then S
        constexpr size_t head=offsetof(pg8::Frame<double>,R),n=(sizeof(Patch<double>)-head)/sizeof(double);
        static_assert(offsetof(pg8::Frame<S>,R)==head && sizeof(Patch<S>)==head+n*sizeof(S));
        const auto *from=reinterpret_cast<const char*>(frames+i);
        auto *to=reinterpret_cast<char*>(patches+i);
        for(size_t k=me;k<head/sizeof(double);k+=blockDim.x) reinterpret_cast<double*>(to)[k]=reinterpret_cast<const double*>(from)[k];
        for(size_t k=me;k<n;k+=blockDim.x) reinterpret_cast<S*>(to+head)[k]=S(reinterpret_cast<const double*>(from+head)[k]);
        __syncthreads();
    }
    const qa8::Local<S> p=local(f.patches[i].frame);
    S *a=reinterpret_cast<S*>(memory),*x=f.fields+size_t(i)*fields_size(kernel,M),*next=a+4*nf*nf,*field1=x;
    if constexpr(M==1) { x=next; next+=qa8::right_side(1); }
    else field1+=qa8::right_side(M);
    long long *key=reinterpret_cast<long long*>(next);
    const qa8::Work<S> work{{a,1},reinterpret_cast<int*>(key+nf),key,{x,1},{field1,1},{field1+qa8::field(M),1}};
    S d[nv][M<nv ? M:1];
    for(int l=0;l<nv;++l) {
        if constexpr(M==nv) d[l][0]=0;
        else if constexpr(kernel==RRQ8_STO_SLP) qa8::sto3dslp_densities(p,l,sigma+3*(size_t(i)*nv+l),d[l]);
        else d[l][0]=S(sigma[size_t(i)*nv+l]);
    }
    const int code=qa8::fit_patch<S,layer,M>(team,f.tables->fit,p,[&](int l,int s) { return d[l][M<nv ? s:0]; },work,
        f.edge+size_t(i)*edge_table(kernel),f.coef+size_t(i)*qa8::coefficients(layer,M));
    if constexpr(qa8::maps_size(layer)>0) if(!code) qa8::fit_maps<S,layer>(team,f.tables->fit,p,work,f.maps+size_t(i)*qa8::maps_size(layer));
    if(code && !me && atomicCAS(&f.status->code,0,code)==0) f.status->patch=i;
}

template<class S> __device__ bool too_long(const double *x,const pg8::Frame<S>& p,Complex<S> wave)
{
    const double d[3]={x[0]-p.center[0],x[1]-p.center[1],x[2]-p.center[2]};
    return lp8::helm3d_too_long(wave,S(sqrt(pg8::dot(d,d)))+p.size);
}

template<class S,class A,int kernel>
__global__ void value_kernel(Fits<S> f,const long long *offsets,const int *ids,const A *sigma,A *u)
{
    constexpr int M=densities(kernel),in=inputs(kernel),out=outputs(kernel),size=out*parts(kernel);
    const size_t i=blockIdx.x;
    const long long *off=offsets+classes*i;
    const Patch<S>& p=f.patches[i];
    const S *edge=f.edge+i*edge_table(kernel),*coef=f.coef+i*qa8::coefficients(fit_of(kernel),M);
    int roots=0,bad=0,waves=0;
    for(long long j=off[levels]+threadIdx.x;j<off[classes];j+=blockDim.x) {
        const size_t t=ids[j];
        const double *x=f.xyz+3*t;
        const bool self=j>=off[levels+1];
        S v[size],sum=0;
        if constexpr(M<nv) roots+=pair_value<S,kernel>(*f.tables,p,edge,coef,x,self,v);
        else {
            S row[row_size(kernel)];
            const A *s=sigma+i*nv*in*parts(kernel);
            roots+=pair_row<S,S,kernel>(*f.tables,p,edge,coef,f.maps+i*qa8::maps_size(fit_of(kernel)),x,f.normals ? f.normals+3*t:nullptr,self,f.wave,Lane<S>{row,1});
            for(int c=0;c<size;++c) v[c]=0;
            if constexpr(helmholtz(kernel)) {
                for(int o=0;o<out;++o) for(int l=0;l<nv;++l) {
                    const Complex<S> h=Complex<S>{row[2*(o*nv+l)],row[2*(o*nv+l)+1]}*Complex<S>{S(s[2*l]),S(s[2*l+1])};
                    v[2*o]+=h.re; v[2*o+1]+=h.im;
                }
                waves+=too_long(x,p.frame,f.wave);
            } else for(int o=0;o<out;++o) for(int c=0;c<in;++c) for(int l=0;l<nv;++l) v[o]+=row[(o*in+c)*nv+l]*S(s[in*l+c]);
        }
        for(int c=0;c<size;++c) { sum+=v[c]*S(0); atomicAdd(u+size*t+c,A(v[c])); }
        bad+=!(sum==0);
    }
    if(roots) atomicAdd(&f.status->roots,roots);
    if(bad) atomicAdd(&f.status->nonfinite,bad);
    if(waves) atomicAdd(&f.status->waves,waves);
}

template<class S,class A,int kernel>
__global__ void row_kernel(Fits<S> f,const long long *offsets,const int *ids,const long long *place,A *rows)
{
    const size_t i=blockIdx.x;
    const long long *off=offsets+classes*i;
    const Patch<S>& p=f.patches[i];
    int roots=0,bad=0,waves=0;
    for(long long j=off[levels]+threadIdx.x;j<off[classes];j+=blockDim.x) {
        const size_t t=ids[j],c=place[i]+(j-off[levels]);
        const Lane<A> row{rows+c/pack*pack*row_size(kernel)+c%pack,pack};
        roots+=pair_row<S,A,kernel>(*f.tables,p,f.edge+i*edge_table(kernel),f.coef+i*qa8::coefficients(fit_of(kernel),nv),
            f.maps+i*qa8::maps_size(fit_of(kernel)),f.xyz+3*t,f.normals ? f.normals+3*t:nullptr,j>=off[levels+1],f.wave,row);
        A sum=0;
        for(int k=0;k<row_size(kernel);++k) sum+=row[k]*A(0);
        bad+=!(sum==0);
        if constexpr(helmholtz(kernel)) waves+=too_long(f.xyz+3*t,p.frame,f.wave);
    }
    if(roots) atomicAdd(&f.status->roots,roots);
    if(bad) atomicAdd(&f.status->nonfinite,bad);
    if(waves) atomicAdd(&f.status->waves,waves);
}

template<class S,class A,int kernel> class Evaluator final : public Close<A> {
    static constexpr int M=densities(kernel);
    int patches;
    Buffer<Tables<S>> tables;
    Buffer<Patch<S>> rounded;
    Buffer<S> fields,edge,coef,maps;
    Buffer<Status> state;
    Fits<S> f{};

    template<int columns> void fit(const Batch& b,const A *sigma,cudaStream_t stream)
    {
        const size_t n=std::min(patches,most(columns==nv));
        const auto reserve=[&](auto& buffer,size_t size) { if(buffer.size()<size) buffer.allocate(size); };
        reserve(fields,n*fields_size(kernel,columns));
        reserve(edge,n*edge_table(kernel));
        reserve(coef,n*qa8::coefficients(fit_of(kernel),columns));
        reserve(maps,n*qa8::maps_size(fit_of(kernel)));
        f.fields=fields.data(); f.edge=edge.data(); f.coef=coef.data(); f.maps=maps.data();
        if constexpr(std::is_same_v<S,double>) f.patches=b.frames;
        else { reserve(rounded,n); f.patches=rounded.data(); }
        constexpr size_t bytes=shared_bytes<S>(columns);
        check(cudaFuncSetAttribute(fit_kernel<S,A,kernel,columns>,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),
            "get 98 KB of shared memory for the fits");
        fit_kernel<S,A,kernel,columns><<<b.count,threads,bytes,stream>>>(f,b.frames,rounded.data(),b.offsets,sigma);
        check(cudaGetLastError(),"launch the fits");
    }
public:
    Evaluator(const rrq8_cuda_tables& t,const double *zk,int patches_,const double *xyz,const double *normals) : patches(patches_),state(1)
    {
        const auto host=std::make_unique<Tables<S>>(t);
        tables.upload(host.get(),1);
        f.tables=tables.data(); f.status=state.data(); f.xyz=xyz; f.normals=normals;
        if(helmholtz(kernel)) f.wave={S(zk[0]),S(zk[1])};
    }
    int most(bool rows) const override { return rows || M==nv ? 512:2048; }
    size_t bytes() const override { return tables.bytes()+rounded.bytes()+fields.bytes()+edge.bytes()+coef.bytes()+maps.bytes()+state.bytes(); }
    void begin() override { state.zero(); }
    long long finish() override
    {
        Status s;
        state.download(&s);
        if(s.code) throw std::runtime_error("a patch has a singular fit");
        if(s.waves) throw std::runtime_error("a patch spans too many waves for order 8, |k| times the distance is above "+std::to_string(lp8::helm3d_waves));
        if(s.nonfinite) throw std::runtime_error(std::to_string(s.nonfinite)+" near or self pairs are not finite");
        return s.roots;
    }
    void add(const Batch& b,const A *sigma,A *u,cudaStream_t stream) override
    {
        sigma+=size_t(b.first)*nv*inputs(kernel)*parts(kernel);
        fit<M>(b,M<nv ? sigma:nullptr,stream);
        value_kernel<S,A,kernel><<<b.count,threads,0,stream>>>(f,b.offsets,b.ids,sigma,u);
        check(cudaGetLastError(),"launch the near and self pairs");
    }
    void rows(const Batch& b,const long long *place,A *rows) override
    {
        fit<nv>(b,nullptr,nullptr);
        row_kernel<S,A,kernel><<<b.count,threads>>>(f,b.offsets,b.ids,place,rows);
        check(cudaGetLastError(),"launch the close rows");
    }
};
}

template<int family,class A> Close<A> *make_close(int kernel,const rrq8_cuda_tables& t,const double *zk,int patches,int bits,
    const double *xyz,const double *normals)
{
    const auto make=[&](auto k) -> Close<A>* {
        if constexpr(std::is_same_v<A,float>) if(bits==32) return new Evaluator<float,A,k>(t,zk,patches,xyz,normals);
        return new Evaluator<double,A,k>(t,zk,patches,xyz,normals);
    };
#define RRQ8_CASE(k) case k: return make(std::integral_constant<int,k>{})
    switch(kernel) {
#if RRQ8_FAMILY==1
    RRQ8_CASE(RRQ8_LAP_DLP); RRQ8_CASE(RRQ8_LAP_SLP); RRQ8_CASE(RRQ8_LAP_SLPN); RRQ8_CASE(RRQ8_LAP_DLPN);
#elif RRQ8_FAMILY==2
    RRQ8_CASE(RRQ8_HELM_DLP); RRQ8_CASE(RRQ8_HELM_SLP); RRQ8_CASE(RRQ8_HELM_SLPN); RRQ8_CASE(RRQ8_HELM_DLPN);
#else
    RRQ8_CASE(RRQ8_STO_DLP); RRQ8_CASE(RRQ8_STO_SLP); RRQ8_CASE(RRQ8_STO_SLPN); RRQ8_CASE(RRQ8_STO_DLPN);
#endif
    }
#undef RRQ8_CASE
    throw std::invalid_argument("unknown kernel");
}
template Close<float> *make_close<RRQ8_FAMILY,float>(int,const rrq8_cuda_tables&,const double*,int,int,const double*,const double*);
template Close<double> *make_close<RRQ8_FAMILY,double>(int,const rrq8_cuda_tables&,const double*,int,int,const double*,const double*);
}
