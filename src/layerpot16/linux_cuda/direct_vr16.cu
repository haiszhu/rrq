// Step 3 at order 16, in FP64: the sums over the finer nodes for the targets that are far enough. The kernels are in
// lap3d_mid_vr16.cu, which first takes the density to the nodes. Helmholtz has its own in rrq's step 8, rrq16_helmholtz.cu.
#include "patchgeom16/linux_cuda/launch16.h"
#include "lp16_cuda.h"

// 0 or -7.
extern "C" int lp16_gpu_direct_r64(void *batch)
{
    auto& g=*static_cast<rrq16::Batch*>(batch);
    const bool stokes=g.kernel>=RRQ8_STO_DLP;
    if(!g.mid || (g.kernel>=RRQ8_HELM_DLP && !stokes)) return 0;
    double *q;
    if(!rrq16::reserve(g.mid_values,size_t(g.outputs)*g.mid) || !rrq16::reserve(q,size_t(g.patches)*g.R*(stokes ? 3:1))) return -7;
    lp16_cuda_mid_plan *plan=nullptr;
    cudaError_t error=lp16_cuda_mid_create_device(&plan,g.patches,g.nodes,g.regions,0,nullptr,nullptr);
    if(error!=cudaSuccess) return -7;
    // The Stokes layers are the bits of a mask: SLP, DLP, SLPn and DLPn.
    const auto velocity=[&](int mask) {
        return lp16_cuda_stokes_mid_r64(plan,mask,g.mid,g.x,g.nx,nullptr,g.w,g.interp,g.mid_tx,g.mid_ids,g.tnx,g.sigma,q,g.mid_values,0);
    };
    switch(g.kernel) {
    case RRQ8_LAP_DLP: error=lp16_cuda_lap3ddlp_mid_r64(plan,g.x,g.nx,g.w,g.interp,g.mid_tx,g.sigma,q,g.mid_values,0); break;
    case RRQ8_LAP_SLP: error=lp16_cuda_lap3dslp_mid_r64(plan,g.x,g.w,g.interp,g.mid_tx,g.sigma,q,g.mid_values,0); break;
    case RRQ8_LAP_SLPN: error=lp16_cuda_lap3dslpn_mid_r64(plan,g.x,nullptr,g.w,g.interp,g.mid_tx,g.sigma,q,g.mid_values,0); break;
    case RRQ8_LAP_DLPN: error=lp16_cuda_lap3ddlpn_mid_r64(plan,g.x,g.nx,nullptr,g.w,g.interp,g.mid_tx,g.sigma,q,g.mid_values,0); break;
    case RRQ8_STO_DLP: error=velocity(2); break;
    case RRQ8_STO_SLP: error=velocity(1); break;
    case RRQ8_STO_SLPN: error=velocity(4); break;
    case RRQ8_STO_DLPN: error=velocity(8); break;
    }
    lp16_cuda_mid_destroy(plan);                       // only on the host: a kernel has got its own copy
    return error==cudaSuccess ? rrq16::started():-7;
}
