#include "rrq16_cuda.hpp"
#include "../patchgeom16/linux_cuda/patchgeom16_mapped.cuh"

namespace rrq16 {
template<class T,class Sources>
std::unique_ptr<Plan<T>> local_plan(const Sources* sources,const rrq16_cuda_targets* targets,Operator op,int mask,const double *tnx,const Helmholtz *helmholtz) {
    if (!sources || !targets) throw std::invalid_argument("missing sources or targets");
    constexpr bool vr=std::is_same_v<Sources,rrq16_cuda_vr_sources>;
    const auto& a=[&]() -> const rrq16_cuda_sources& {
        if constexpr(vr) return sources->base;
        else return *sources;
    }();
    const auto& t=*targets;
    if (!a.mid_interp || !a.wparam || !a.interp || !a.gl || !a.wgl ||
        (std::is_same_v<T,double> && (!a.hi || !a.lo)))
        throw std::invalid_argument("missing quadrature tables");
    if (a.edge_nodes && a.edge_nodes!=a.order && a.edge_nodes!=29LL*a.order)
        throw std::invalid_argument("edge_nodes must be zero, the GL order or 29 times the GL order");
    // As on the CPU, the DLP traction uses L1 and L2 only. The sums of L3 and L4
    // over the interpolated density are less accurate than its close evaluation.
    const int levels=mask&RRQ16_STOKES_DLPN ? 2:4;
    pg16::MappedSources mapped{a.patches,a.order,a.mid_nodes,a.mid_groups,a.mid_offsets,a.mid_types,
        a.sx,a.snx,a.sw,a.vertices,a.sxbd,a.dsxbd,a.mid_sx,a.mid_snx,a.mid_sw,a.leg,
        a.ball,a.edge_nodes==a.order ? a.interp : nullptr,levels};
    pg16::TargetPoints points{t.targets,t.xyz,t.self0,t.nself};
    pg16::Geometry<T> batch;
    if constexpr(vr) {
        batch=pg16::build_upsampled<T>(mapped,points,{sources->du,sources->dv,a.mid_interp,sources->mid_weights});
    } else {
        batch=pg16::build_mapped<T>(mapped,points);
    }
    rrq16_geometry rules{};
    rules.patches=a.patches;
    rules.targets=t.targets;
    rules.order=a.order;
    std::copy_n(a.mid_nodes,4,rules.mid_nodes);
    rules.mid_interp=a.mid_interp;
    rules.wparam=a.wparam;
    rules.interp=a.interp;
    rules.gl=a.gl;
    rules.wgl=a.wgl;
    rules.leg=a.leg;
    rules.hi=a.hi;
    rules.lo=a.lo;
    return std::make_unique<Plan<T>>(std::move(batch),rules,Output::gathered,op,mask,tnx,helmholtz);
}
template std::unique_ptr<Plan<double>> local_plan(const rrq16_cuda_vr_sources*,const rrq16_cuda_targets*,Operator,int,const double*,const Helmholtz*);
template std::unique_ptr<Plan<float>> local_plan(const rrq16_cuda_vr_sources*,const rrq16_cuda_targets*,Operator,int,const double*,const Helmholtz*);
template std::unique_ptr<Plan<double>> local_plan(const rrq16_cuda_sources*,const rrq16_cuda_targets*,Operator,int,const double*,const Helmholtz*);
template std::unique_ptr<Plan<float>> local_plan(const rrq16_cuda_sources*,const rrq16_cuda_targets*,Operator,int,const double*,const Helmholtz*);
}
