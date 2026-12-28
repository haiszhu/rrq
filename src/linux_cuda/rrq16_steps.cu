// Order 16, for the step-by-step flow of rrq.f90: the copies in and out, the struct with the arrays between the steps, and rrq's own
// step 8. The other steps are in steps_vr16.cu and its like in the libraries.
#include "patchgeom16/linux_cuda/launch16.h"
#include "quatapprox16/linux_cuda/launch.h"
#include "rrq16_close.hpp"
#include "rrq16_cuda.h"
#include "rrq16_helmholtz.hpp"
#include "rrq16_stokes.hpp"
#include <algorithm>
#include <climits>
#include <exception>
#include <new>
#include <vector>

using rrq16::reserve;
using rrq16::vr;
using rrq16::ng;

namespace {
rrq16::Batch batch;
rrq16::detail::Helmholtz waves;                       // the values of its pairs

template<class T,class U> bool upload(T *&p,const U *host,size_t count)
{
    static_assert(sizeof(T)==sizeof(U));
    return reserve(p,count) && cudaMemcpy((void*)p,host,count*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess;
}

// Adds the values of the listed pairs to their targets.
__global__ void gather_kernel(int count,const int *list,const int *ids,int nout,const double *u,double *pot)
{
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<count)
        for(int c=0;c<nout;++c) atomicAdd(pot+size_t(ids[list[k]]-1)*nout+c,u[size_t(k)*nout+c]);
}

// Stokes: the fits, the edge integrals and the weights, at most 131,072 pairs at a time.
bool stokes(rrq16::Batch& g)
{
    using namespace rrq16::detail;
    const size_t P=g.patches;
    const int mask=g.kernel==RRQ8_STO_SLP ? 1:g.kernel==RRQ8_STO_DLP ? 2:g.kernel==RRQ8_STO_SLPN ? 4:8;
    Stokes<double> layer;
    const int window=std::min(g.close,layer.limit);
    layer.window.resize(P+1);
    if(!reserve(g.values,3*size_t(g.close)) || !reserve(g.g1,12*ng*size_t(window)) || !reserve(g.gas,4*size_t(window)) ||
       (mask==1 && qa16_cuda_slp_fused_create_device(&g.fused,g.patches,ng,window,layer.window.data()))) return false;
    const StokesClose<double> close{g.patches,ng,0,g.close,mask,g.close_start,nullptr,nullptr,g.self,g.close_ids,g.pivots,g.fit_info,
        g.sx,g.snx,g.close_tx,g.tnx,g.frame,g.grad,g.lu,g.fm,g.local_edge,g.local_deriv,g.harmonics,g.local_tx,g.w1,g.w3,g.w5,g.omega,
        g.slots,g.cubic,g.swap_root,nullptr,g.fused,g.g1,g.gas,g.values};
    if(mask!=1) layer.edges(g.patches,ng,g.sxbd,g.dsxbd,g.gl);
    layer.setup(close);
    layer.apply(close,g.sigma,nullptr,nullptr,nullptr);
    return true;
}

// Helmholtz: the Laplace weights of the 136 nodes for each close pair, then the sums over the nodes, and the sums of step 3.
void helmholtz(rrq16::Batch& g)
{
    using namespace rrq16::detail;
    using rrq16::Operator;
    waves.op=g.kernel==RRQ8_HELM_DLP ? Operator::dlp:g.kernel==RRQ8_HELM_SLP ? Operator::slp:
        g.kernel==RRQ8_HELM_SLPN ? Operator::slpn:Operator::dlpn;
    std::copy_n(g.zk,2,waves.k);
    const HelmholtzClose close{g.patches,ng,g.close,g.close_start,g.sx,g.snx,g.sw,g.close_tx,g.self,g.pivots,g.fit_info,g.slots,
        g.frame,g.lu,g.fm,g.local_edge,g.local_deriv,g.harmonics,g.local_tx,g.w1,g.w3,g.w5,g.omega,g.cubic,g.jacobian};
    if(g.close) waves.close(close,g.polynomials,g.coefficients,g.sigma);
    if(g.mid) waves.setup(size_t(g.patches)*g.R,g.mid);
    waves.apply(close,{g.patches,{g.nodes[0],g.nodes[1],g.nodes[2],g.nodes[3]},g.regions,g.x,g.nx,g.w,g.interp,g.mid_tx},{},
        g.sigma,nullptr,nullptr);
    g.mid_values=waves.mid_values.data();
    g.values=waves.close_values.data();
}

// pg_gpu_free keeps the memory in a pool for the next apply. The plan of step 7 and step 8 take theirs with cudaMalloc, which cannot
// use the pool, so an apply that is not like the last one empties it first. That costs 50 ms on 768 patches.
int last[3];                                          // operator, patches and pairs
unsigned long long kept=0;                            // what the last apply left in the pool
unsigned long long pool_size(bool empty=false)
{
    int device;
    cudaMemPool_t pool;
    unsigned long long size=0;
    if(cudaGetDevice(&device)!=cudaSuccess || cudaDeviceGetDefaultMemPool(&pool,device)!=cudaSuccess) return 0;
    if(empty && cudaStreamSynchronize(0)==cudaSuccess) cudaMemPoolTrimTo(pool,0);
    cudaMemPoolGetAttribute(pool,cudaMemPoolAttrReservedMemCurrent,&size);
    return size;
}

// Frees the arrays of an apply. The plan of step 7 has some of its own.
void release()
{
    if(batch.fused) qa16_cuda_fused_destroy(batch.fused);
    batch=rrq16::Batch{};
    waves=rrq16::detail::Helmholtz{};
    pg_gpu_free();
}
}

// Error codes as in rrq8_steps.cu, but -102 for any patch, edge or solid angle that failed: step 7 and copy-out read one status for all.
extern "C" {
// Every array between the steps is the struct itself. The steps reserve their arrays, when they know how many targets are close.
int rrq16_cuda_reserve_r64(const int *ikernel,const int *npatches,const int64_t *m,int64_t *address)
{
    if(*ikernel<RRQ8_LAP_DLP || *ikernel>RRQ8_STO_DLPN || *ikernel==RRQ8_LAP_DLPN+1) return -3;       // 5 is the Laplace DLPnn
    if(*m>=INT_MAX/3) return -7;                       // the pairs have int32 numbers
    release();
    const int now[3]={*ikernel,*npatches,int(*m)};
    if(!std::equal(now,now+3,last) || pool_size()!=kept) pool_size(true);
    std::copy_n(now,3,last);
    kept=0;                                            // until this apply is complete
    batch.kernel=*ikernel; batch.patches=*npatches; batch.pairs=int(*m);
    const bool stokes=*ikernel>=RRQ8_STO_DLP,waves=!stokes && *ikernel>=RRQ8_HELM_DLP;
    const bool vector=stokes || *ikernel==RRQ8_LAP_SLPN || *ikernel==RRQ8_LAP_DLPN || *ikernel==RRQ8_HELM_SLPN || *ikernel==RRQ8_HELM_DLPN;
    batch.outputs=(vector ? 3:1)*(waves ? 2:1);        // complex numbers are two
    std::fill_n(address,13,reinterpret_cast<int64_t>(&batch));
    return 0;
}

// The patches with their tables as the plans of rrq16_cuda.h take them, and the targets of all patches, one patch after another.
int rrq16_cuda_copy_in_r64(const rrq16_cuda_vr_sources *a,const int64_t *start,const double *tx,const double *tnx,const int *self,
    const int *hself,const int *nin,const double *sigma,const double *polynomials,const double *coefficients,int64_t *address)
{
    const rrq16_cuda_sources& s=a->base;
    auto& g=batch;
    const size_t P=s.patches,m=g.pairs,nr=s.edge_nodes,q=29*ng;
    std::fill_n(address,7,reinterpret_cast<int64_t>(&g));
    if(s.order!=ng || (nr!=ng && nr!=q)) return -2;
    if(!m) return 0;
    g.levels=g.kernel==RRQ8_STO_DLPN ? 2:4;            // its sums lose digits at the two finer rules: those targets are close
    g.samples_nr=int(nr); g.polynomials=polynomials; g.coefficients=coefficients;
    int B=0;
    for(int l=0;l<4;++l) { g.nodes[l]=s.mid_nodes[l]; g.groups[l]=s.mid_groups[l]; g.R+=g.nodes[l]; B+=g.groups[l]; }
    if(P*g.R>INT_MAX) return -7;
    std::vector<int> first(start,start+P+1);
    for(int& i:first) --i;
    if(!upload(g.start,first.data(),P+1) || !upload(g.pself,self,m) || !upload(g.hself,hself,m) || !upload(g.tx,tx,3*m) ||
       (*nin==3 && !upload(g.tnx,tnx,3*m)) || !upload(g.sigma,sigma,P*vr*size_t(*nin)) ||
       !upload(g.sx,s.sx,3*vr*P) || !upload(g.snx,s.snx,3*vr*P) || !upload(g.sw,s.sw,vr*P) || !upload(g.vertices,s.vertices,9*P) ||
       !upload(g.du,a->du,3*vr*P) || !upload(g.dv,a->dv,3*vr*P) || !upload(g.samples,s.sxbd,9*nr*P) || !upload(g.tangents,s.dsxbd,9*nr*P) ||
       !upload(g.group_start,s.mid_offsets,B+1) || !upload(g.group_type,s.mid_types,B) || !upload(g.interp,s.mid_interp,size_t(vr)*g.R) ||
       !upload(g.weight,a->mid_weights,g.R) || !upload(g.gl,s.gl,ng) || !upload(g.wgl,s.wgl,ng) || !upload(g.leg,s.leg,ng*ng) ||
       !upload(g.hi,s.hi,ng*ng) || !upload(g.lo,s.lo,ng*ng) || !upload(g.wparam,s.wparam,q) || !upload(g.refine,s.interp,q*ng) ||
       !reserve(g.summary,2)) return -7;
    cudaMemsetAsync(g.summary,0,2*sizeof(int),0);
    return rrq16::started();
}

// Step 4 for Helmholtz: its fits are in step 8, which needs the wavenumber. The others take the density itself.
int rrq16_gpu_density_r64(const double *zk,void*)
{
    std::copy_n(zk,2,batch.zk);
    return 0;
}

// Step 8: the weights times the fields of step 7, with the solid angle, in the axes of the mesh. For Stokes and Helmholtz it makes
// the fields too, in windows.
int rrq16_gpu_close_r64(void*)
{
    using namespace rrq16::detail;
    auto& g=batch;
    if(!g.pairs) return 0;
    if(g.kernel>RRQ8_LAP_DLPN) try {
        if(g.kernel<RRQ8_STO_DLP) helmholtz(g);
        else if(g.close && !stokes(g)) throw std::bad_alloc();
        return rrq16::started();
    } catch(const std::exception&) {                   // their own arrays are not in the list of pg_gpu_free
        release();
        return -7;
    }
    if(!g.close) return 0;
    if(!reserve(g.values,size_t(g.outputs)*g.close)) return -7;
    cudaError_t error;
    switch(g.kernel) {
    case RRQ8_LAP_DLP: case RRQ8_LAP_SLP:
        error=add_close<double>(g.patches,ng,0,g.close_start,nullptr,nullptr,g.self,g.g1,g.g3,g.gas,g.w1,g.w3,g.omega,g.values,nullptr,0,
            g.kernel==RRQ8_LAP_SLP ? g.frame:nullptr); break;
    case RRQ8_LAP_SLPN:
        error=add_slpn<double>(g.patches,ng,0,g.close_start,nullptr,nullptr,g.self,g.g1,g.gas,g.w1,g.w3,g.omega,g.frame,g.local_edge,
            g.local_deriv,g.local_tx,g.slots,g.cubic,g.values,nullptr,0); break;
    case RRQ8_LAP_DLPN:
        error=add_dlpn<double>(g.patches,ng,g.close_start,g.self,g.g1,g.g3,g.gas,g.w1,g.w3,g.w5,g.omega,g.frame,g.local_edge,
            g.local_deriv,g.local_tx,g.slots,g.jacobian,g.values,0); break;
    default: return -3;
    }
    return error==cudaSuccess ? rrq16::started():-7;
}

// Waits. -3 if u is not the struct.
int rrq16_cuda_copy_out_r64(void *u,const int *ids,int nt,double *pot)
{
    auto& g=batch;
    if(u!=&g) return -3;
    const size_t n=size_t(nt)*g.outputs;
    int info=0,bad=0;
    if(g.pairs) {
        int *list;
        double *sum;
        info=-7;
        if(upload(list,ids,g.pairs) && reserve(sum,n)) {
            cudaMemsetAsync(sum,0,n*sizeof(double),0);
            if(g.mid) gather_kernel<<<(g.mid+255)/256,256>>>(g.mid,g.mid_ids,list,g.outputs,g.mid_values,sum);
            if(g.close) gather_kernel<<<(g.close+255)/256,256>>>(g.close,g.close_ids,list,g.outputs,g.values,sum);
            if(cudaMemcpy(pot,sum,n*sizeof(double),cudaMemcpyDeviceToHost)==cudaSuccess &&
               cudaMemcpy(&bad,g.summary,sizeof bad,cudaMemcpyDeviceToHost)==cudaSuccess && !rrq16::started())
                info=bad ? -100-PG_GPU_NONFINITE:0;
        }
    } else std::fill_n(pot,n,0.);
    release();
    if(!info) kept=pool_size();
    return info;
}
}
