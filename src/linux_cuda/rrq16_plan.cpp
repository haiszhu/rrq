#include "rrq16_cuda.hpp"
#include "rrq16_close.hpp"
#include "rrq16_stokes.hpp"
#include "rrq16_helmholtz.hpp"
#include <cmath>
#include "../layerpot16/linux_cuda/lp16_cuda.h"
#include "../../external/QuatApproximation/src/quatapprox16/linux_cuda/qa16_cuda.h"
#include "../../external/LineQuaaadrature/src/rootfinder16/linux_cuda/rf16_cuda.h"
#include "../../external/LineQuaaadrature/src/linepot16/linux_cuda/linepot16_cuda.h"
#include "../../external/LineQuaaadrature/src/ssqmoments16/linux_cuda/ssq16_cuda.h"
#include "../../external/LineQuaaadrature/src/solidangle16/linux_cuda/sa16_cuda.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace rrq16 {
namespace {
using std::size_t;
constexpr size_t vr = 136;
static_assert(sizeof(size_t) >= 8 && sizeof(int) == 4);

void check(int status, const char *operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(static_cast<cudaError_t>(status)));
}

int current_device()
{
    int device;
    check(cudaGetDevice(&device), "get CUDA device");
    return device;
}

struct FreeDevice {
    void operator()(void *p) const { cudaFree(p); }
};

template<class T> class Buffer {
    std::unique_ptr<T,FreeDevice> ptr;
public:
    Buffer() = default;
    explicit Buffer(size_t count) { allocate(count); }
    explicit Buffer(const std::vector<T>& host) { upload(host); }
    explicit Buffer(pg16::Array<T>& device) : ptr(device.release()) {}
    void upload(pg16::Array<T>& device) { ptr.reset(device.release()); }
    operator T*() const { return ptr.get(); }
    void allocate(size_t count)
    {
        if (count > std::numeric_limits<size_t>::max()/sizeof(T))
            throw std::invalid_argument("device allocation size overflow");
        void *p = nullptr;
        if (count) check(cudaMalloc(&p, count*sizeof(T)), "allocate device buffer");
        ptr.reset(static_cast<T*>(p));
    }
    template<class Array> void upload(const Array& host)
    {
        allocate(host.size());
        if (host.size())
            check(cudaMemcpy(ptr.get(), host.data(), host.size()*sizeof(T), cudaMemcpyHostToDevice),
                  "upload geometry");
    }
};

template<class T, class D, class F>
constexpr auto select_precision(D full, F single)
{
    if constexpr (std::is_same_v<T,double>) return full;
    else return single;
}

// Packing has already checked finite geometry. Verify all indexing bounds
// here as well, before any library sees raw pointers from a Packed object.
template<class T,class Batch> void validate(const Batch& b)
{
    if (b.patches <= 0 || b.patches > int(INT_MAX/vr) || b.targets <= 0 ||
        (b.order != 16 && b.order != 24))
        throw std::invalid_argument("invalid batch size or order");
    const size_t P = b.patches;
    size_t nodes = 0, rows = 0, M = 0;
    for (int n : b.mid_nodes) {
        if (n < 0) throw std::invalid_argument("negative mid rule size");
        nodes += n;
    }
    const size_t m = b.close_ids.size();
    if constexpr (std::is_same_v<Batch,DeviceBatch<T>>) {
        // prepare_routes validates the contents on the creation device.
        rows = b.mid_sw.size();
        M = b.mid_ids.size();
    } else {
        if (b.mid_counts.size() != 4*P || b.offsets.size() != P+1 || b.offsets.front() != 0 ||
            !std::is_sorted(b.offsets.begin(), b.offsets.end()) || size_t(b.offsets.back()) != m)
            throw std::invalid_argument("invalid packed counts or offsets");
        for (size_t i = 0; i < 4*P; ++i) {
            const int count = b.mid_counts[i], n = b.mid_nodes[i%4];
            if (count < 0 || (count && !n)) throw std::invalid_argument("invalid mid count");
            M += count;
            if (count) rows += n;
        }
    }
    if (nodes > INT_MAX/vr || rows > INT_MAX || M > INT_MAX ||
        b.mid_sx.size() != 3*rows || b.mid_snx.size() != 3*rows || b.mid_sw.size() != rows ||
        b.mid_interp.size() != (M ? nodes*vr : 0) || b.mid_tx.size() != 3*M || b.mid_ids.size() != M)
        throw std::invalid_argument("invalid packed mid extents");

    const size_t p = m ? P : 0, n = m ? b.order : 0, q = 29*n;
    const size_t transform = std::is_same_v<T,double> ? n*n : 0;
    if (m > INT_MAX/3 || b.self.size() != m || b.tx.size() != 3*m ||
        b.sx.size() != 3*vr*p || b.sw.size() != vr*p || b.vertices.size() != 9*p ||
        b.edge.size() != 9*n*p || b.deriv.size() != 9*n*p || b.root_sx.size() != 9*n*p ||
        b.coeff.size() != 9*16*p || b.gl.size() != n || b.sxbd.size() != 9*q*p ||
        b.dsxbd.size() != 9*q*p || b.wparam.size() != q || b.interp.size() != q*n ||
        b.ends.size() != 18*p || b.gauge.size() != 3*p || b.wgl.size() != n ||
        b.leg.size() != n*n || b.hi.size() != transform || b.lo.size() != transform)
        throw std::invalid_argument("invalid packed close extents");
    if constexpr (!std::is_same_v<Batch,DeviceBatch<T>>) {
        for (size_t j = 0; j < m; ++j)
            if (b.close_ids[j] < 0 || b.close_ids[j] >= b.targets || (b.self[j] != 0 && b.self[j] != 1))
                throw std::invalid_argument("invalid close ID or self flag");
    }
}
} // namespace

template<class T> struct Plan<T>::Impl {
    const int device, patches, targets, n;
    const size_t mid_count, close_count;
    const bool gather_enabled, slp, slpn, dlpn, helm;
    const int mask;
    const size_t components;
    const size_t density_size;
    int fallbacks = 0;
    // Declare owners first, so borrowed storage outlives both library plans.
    Buffer<int4> regions;
    pg16::Gather mid_index;
    static constexpr int gradient_capacity = 262144;
    Buffer<int> offsets, self, start, pair, window;
    std::unique_ptr<lp16_cuda_mid_plan, decltype(&lp16_cuda_mid_destroy)>
        mid{nullptr, lp16_cuda_mid_destroy};
    std::unique_ptr<qa16_cuda_fused_plan, decltype(&qa16_cuda_fused_destroy)>
        fused{nullptr, qa16_cuda_fused_destroy};

    Buffer<T> mid_sx, mid_snx, mid_sw, mid_interp, mid_tx, mid_q, mid_values;
    Buffer<int> pivots, info;
    Buffer<T> normal, frame, fm, mid_axes;
    Buffer<float> qr8;
    Buffer<T> cubic, jacobian, swap_root;
    Buffer<int> swap_slot;
    Buffer<T> grad, lu, edge, deriv, harmonics, local_tx, w1, w3, w5, omega;
    Buffer<T> a, g1, g3, gas, values, sigma, potential;

    Buffer<int> mid_ids, close_ids;
    Buffer<T> source, close_tx, tnx, target_density;
    detail::Stokes<T> stokes;
    Buffer<T> source_weight;
    std::array<int,4> mid_nodes{};
    detail::Helmholtz helmholtz;

    // FP64 only. The other precision never creates a Helmholtz plan.
    detail::HelmholtzClose helmholtz_view() {
        if constexpr(std::is_same_v<T,double>)
            return {patches,n,int(close_count),offsets,source,normal,source_weight,close_tx,self,pivots,info,swap_slot,
                    frame,grad,lu,fm,edge,deriv,harmonics,local_tx,w1,w3,w5,omega,cubic,jacobian};
        else return {};
    }

    detail::StokesClose<T> stokes_view() {
        return {patches,n,targets,int(close_count),mask,offsets,start,pair,self,close_ids,pivots,info,
                source,normal,close_tx,tnx,frame,grad,lu,fm,edge,deriv,harmonics,local_tx,w1,w3,w5,omega,
                swap_slot,cubic,swap_root,qr8,fused.get(),g1,gas,values};
    }

    template<class Batch> explicit Impl(Batch& b, Output output, Operator op,
                                        int bits=0,const double *normals=nullptr,const Helmholtz *layer=nullptr)
        : device(current_device()), patches(b.patches), targets(b.targets), n(b.order),
          mid_count(b.mid_ids.size()), close_count(b.close_ids.size()), gather_enabled(output==Output::gathered),
          slp(op==Operator::slp), slpn(op==Operator::slpn), dlpn(op==Operator::dlpn), helm(layer),
          mask(bits), components(mask ? 3*size_t(bool(mask&1)+bool(mask&2)+bool(mask&4)+bool(mask&8)) :
                                 (slpn || dlpn ? 3 : 1)*(helm ? 2 : 1)),density_size((mask ? 3 : helm ? 2 : 1)*vr*patches)
    {
        validate<T>(b);
        if (helm) {
            if (op==Operator::stokes || !gather_enabled || !std::is_same_v<Batch,DeviceBatch<double>>)
                throw std::invalid_argument("Helmholtz needs an FP64 plan with gathered output");
            if (!std::isfinite(layer->zk[0]) || !std::isfinite(layer->zk[1])) throw std::invalid_argument("invalid wavenumber");
            helmholtz.op=op; helmholtz.k[0]=layer->zk[0]; helmholtz.k[1]=layer->zk[1];
        }
        if ((op==Operator::stokes)!=(mask!=0) || mask<0 || mask>(std::is_same_v<T,double> ? 15 : 7) ||
            (mask && (!gather_enabled || !std::is_same_v<Batch,DeviceBatch<T>>)))
            throw std::invalid_argument("invalid Stokes plan");
        if(mask&12) {
            if(!normals) throw std::invalid_argument("missing traction normals");
            std::vector<T> host(3ull*targets);
            for(size_t j=0;j<host.size();j+=3) {
                const double x=normals[j],y=normals[j+1],z=normals[j+2];
                if(!(std::abs(x*x+y*y+z*z-1.)<1e-6))
                    throw std::invalid_argument("expected unit traction normals");
                host[j]=T(x); host[j+1]=T(y); host[j+2]=T(z);
            }
            tnx.upload(host);
            if(mask&8) target_density.allocate(3ull*targets);
        }
        if constexpr (std::is_same_v<Batch,DeviceBatch<T>>)
            detail::prepare_routes(b,gather_enabled);
        if (!b.close_ids.empty()) setup_close(b,layer);
        if (!b.mid_ids.empty()) setup_mid(b);
        sigma.allocate(density_size);
        if (gather_enabled) potential.allocate(components*targets);
        // Publish all setup writes before the first nonblocking stream can use them.
        check(cudaStreamSynchronize(nullptr), "complete CUDA setup");
    }

    template<class Batch> void setup_mid(Batch& b)
    {
        lp16_cuda_mid_plan *plan = nullptr;
        if constexpr (std::is_same_v<Batch,DeviceBatch<T>>) {
            regions.upload(b.regions);
            mid_index = std::move(b.mid_index);
            if (helm) {
                mid_nodes = b.mid_nodes;
                helmholtz.setup(b.mid_sw.size(),b.mid_ids.size());
                mid_sx.upload(b.mid_sx);
                mid_snx.upload(b.mid_snx);
                mid_sw.upload(b.mid_sw);
                mid_interp.upload(b.mid_interp);
                mid_tx.upload(b.mid_tx);
                return;
            }
            check(lp16_cuda_mid_create_device(&plan, patches, b.mid_nodes.data(), regions,
                      gather_enabled ? targets : 0, mid_index.offsets.data(), mid_index.pair.data()),
                  "bind mid device descriptors");
        } else {
            check(lp16_cuda_mid_create(&plan, patches, b.mid_nodes.data(), b.mid_counts.data(),
                                       gather_enabled ? targets : 0,
                                       gather_enabled ? b.mid_ids.data() : nullptr), "create mid plan");
        }
        mid.reset(plan);
        mid_q.allocate((mask?3:1)*b.mid_sw.size());
        mid_sx.upload(b.mid_sx);
        if (!slp && !slpn && (!mask || (mask&10))) mid_snx.upload(b.mid_snx);
        if constexpr (std::is_same_v<T,float>) {
            if (slpn || dlpn || mask) {
                if constexpr (std::is_same_v<Batch,DeviceBatch<T>>) mid_axes.upload(b.mid_axes);
                if (!mid_axes) throw std::invalid_argument("missing FP32 mid frame for gradient");
            }
        }
        mid_sw.upload(b.mid_sw);
        mid_interp.upload(b.mid_interp);
        mid_tx.upload(b.mid_tx);
        mid_values.allocate(components*b.mid_ids.size());
        if(mask&12) mid_ids.upload(b.mid_ids);
    }

    // Only the two summary integers cross to the host on a successful check.
    static int status(const char *stage, int count, const int *codes, int *summary,
                      const int *levels = nullptr,int *slots = nullptr)
    {
        int host[2];
        check(cudaMemset(summary, 0, sizeof(host)), "clear setup status");
        check(detail::summarize(count, codes, levels, summary, slots), "summarize setup status");
        check(cudaMemcpy(host, summary, sizeof(host), cudaMemcpyDeviceToHost), stage);
        if (host[0]) {
            int code;
            const int index = host[0]-1;
            check(cudaMemcpy(&code, codes+index, sizeof(code), cudaMemcpyDeviceToHost), stage);
            throw std::runtime_error(std::string(stage) + " failed at index " +
                                     std::to_string(index) + " with code " + std::to_string(code));
        }
        return host[1];
    }

    template<class Batch> void setup_fit(Batch& b, const T *tx, int *summary)
    {
        Buffer<T> sx(b.sx), sw(b.sw), vertices(b.vertices), base(b.edge), tangent(b.deriv);
        const bool needs_slp=slp || (mask&1);
        const bool fixed8=mask && std::is_same_v<T,float>;
        frame.allocate(13ull*patches);
        if (slp || slpn || mask || helm) {
            if (b.snx.size()!=3*vr*patches) throw std::invalid_argument("missing VR normals");
            normal.upload(b.snx);
            if (needs_slp) fm.allocate(vr*(fixed8 ? size_t(QA16_QR8_MODES) : vr)*patches);
        }
        info.allocate(patches);
        edge.allocate(9ull*n*patches);
        deriv.allocate(9ull*n*patches);
        harmonics.allocate((needs_slp ? 288ull : 256ull)*3*n*patches);
        local_tx.allocate(3ull*b.close_ids.size());
        constexpr auto map = select_precision<T>(qa16_cuda_local_targets_r64, qa16_cuda_local_targets_r32);
        if constexpr(std::is_same_v<T,float>) {
            if(fixed8) {
                Buffer<float> md(3*vr*QA16_QR8_MODES*patches);
                qr8.allocate(size_t(QA16_QR8_FLOATS)*patches);
                check(qa16_cuda_precompute_qr8_r32(patches,n,sx,sw,vertices,base,tangent,frame,
                     md,fm,edge,deriv,harmonics,info,nullptr),"precompute degree-eight geometry");
                status("patch precompute",patches,info,summary);
                check(qa16_cuda_factor_qr8_r32(patches,md,qr8,info,nullptr),"factor degree-eight MD");
                status("patch QR",patches,info,summary);
            }
        }
        if(!fixed8) {
            grad.allocate(3*vr*vr*patches);
            lu.allocate(4*vr*vr*patches);
            pivots.allocate(vr*patches);
            const auto precompute = needs_slp
                ? select_precision<T>(qa16_cuda_lap3dslp_precompute_r64,qa16_cuda_lap3dslp_precompute_r32)
                : select_precision<T>(qa16_cuda_lap3ddlp_precompute_r64,qa16_cuda_lap3ddlp_precompute_r32);
            constexpr auto factor = select_precision<T>(qa16_cuda_quaternion_factor,
                                                         qa16_cuda_quaternion_factor_f32_rows);
            check(precompute(patches, n, sx, sw, vertices, base, tangent, frame, grad, lu, fm,
                             edge, deriv, harmonics, info, nullptr), "precompute close geometry");
            status("patch precompute", patches, info, summary);
            check(factor(patches, lu, pivots, info, nullptr), "factor quaternion matrices");
            status("patch LU", patches, info, summary);
        }
        check(map(patches, offsets, frame, tx, local_tx, nullptr), "map close targets");
        if(mask || helm) source=std::move(sx);
        if(helm) source_weight=std::move(sw);
    }

    template<class Batch> void setup_weights(Batch& b, const T *tx, int *summary)
    {
        const int m = int(close_count);
        Buffer<T> roots(6ull*m), gl(b.gl), root_sx(b.root_sx), coeff(b.coeff);
        Buffer<int> codes(3*m), levels(3*m);
        constexpr auto solve = select_precision<T>(rf16_cuda_roots_ssq_r64, rf16_cuda_roots_ssq_r32);
        check(solve(patches, n, offsets, tx, gl, root_sx, coeff, roots, codes, levels, nullptr,
                    nullptr, nullptr, nullptr), "solve and polish roots");
        // Failed common solves already carry level 3. Their NaN roots are unused.
        fallbacks = status("root solve", 3*m, codes, summary, levels);

        Buffer<T> sxbd(b.sxbd), dsxbd(b.dsxbd), wparam(b.wparam), interp(b.interp);
        Buffer<T> ends(b.ends), gauge(b.gauge), wgl(b.wgl), leg(b.leg), hi(b.hi), lo(b.lo);
        w1.allocate(size_t(n)*3*m);
        w3.allocate(size_t(n)*3*m);
        if (dlpn || (mask&8)) {
            w5.allocate(size_t(n)*3*m);
            constexpr auto regular = select_precision<T>(linepot16_cuda_uniform5_r64,linepot16_cuda_uniform5_r32);
            check(regular(patches,n,offsets,tx,sxbd,wparam,interp,levels,w1,w3,w5,nullptr),
                  "DLPn regular weights");
        } else {
            constexpr auto regular = select_precision<T>(linepot16_cuda_uniform_r64, linepot16_cuda_uniform_r32);
            check(regular(patches, n, offsets, tx, sxbd, wparam, interp, levels, w1, w3, nullptr),
                  "regular line weights");
        }
        // SSQ projects only w1 for nonreal swaps. Keep direct w3/w5 for
        // real roots and uniform refinement, except that a Stokes plan takes
        // w1 at a real root beyond the ends. Use the existing status pass
        // to assign one compact geometry slot per level-4 edge.
        // The DLP and its traction also take the fifth power's remainder.
        const bool traction=mask&8, fifth=dlpn || traction;
        Buffer<T> correction((fifth ? 12ull:6ull)*m);
        if constexpr (std::is_same_v<T,double>)
            check(ssq16_cuda_remainder_r64(patches,n,offsets,levels,roots,gl,hi,lo,w1,w3,fifth ? static_cast<T*>(w5) : nullptr,
                                           correction,codes,nullptr),"SSQ remainder");
        else
            check(ssq16_cuda_remainder_r32(patches,n,offsets,levels,roots,gl,leg,w1,w3,w5,
                                           correction,codes,nullptr),"SSQ remainder");
        swap_slot.allocate(3ull*m);
        const size_t count=status("SSQ edge",3*m,codes,summary,levels,swap_slot);

        omega.allocate(m);
        check(cudaMemset(omega, 0, size_t(m)*sizeof(T)), "initialize solid angles");
        if constexpr (std::is_same_v<T,double>)
            check(sa16_cuda_angle_r64(patches, n, offsets, tx, sxbd, dsxbd, wparam, ends, gauge, gl,
                                      wgl, leg, hi, lo, levels, roots, omega, codes, nullptr), "solid angles");
        else
            check(sa16_cuda_angle_r32(patches, n, offsets, tx, sxbd, dsxbd, wparam, ends, gauge, gl,
                                      wgl, leg, levels, roots, omega, codes, nullptr), "solid angles");
        status("solid angle pair", m, codes, summary);
        if(mask&14) stokes.edges(patches,n,sxbd,dsxbd,gl);
        if (count) {
            cubic.allocate(count*3*n);
            if (mask) swap_root.allocate(count*(traction ? 32:16));
            if (dlpn) jacobian.allocate(count*(9*n+12));
            check(detail::prepare_swaps<T>(patches,n,offsets,swap_slot,roots,gl,wgl,correction,
                    sxbd,dsxbd,tx,frame,w1,w3,cubic,jacobian,codes,swap_root,traction),"prepare SSQ geometry");
            status("SSQ geometry",3*m,codes,summary);
        }
    }

    template<class Batch> void setup_close(Batch& b,const Helmholtz *layer)
    {
        const int m = int(close_count);
        offsets.upload(b.offsets);
        self.upload(b.self);
        if constexpr (std::is_same_v<Batch,DeviceBatch<T>>) {
            start.upload(b.close_index.offsets);
            pair.upload(b.close_index.pair);
        } else if (gather_enabled) {
            // Stable counting sort. Reverse insertion turns ends into starts and
            // preserves the original patch order within each destination.
            std::vector<int> starts(size_t(targets)+1), indices(m);
            for (int t : b.close_ids) ++starts[t];
            for (int t = 1; t < targets; ++t) starts[t] += starts[t-1];
            starts[targets] = m;
            for (int j = m-1; j >= 0; --j) indices[--starts[b.close_ids[j]]] = j;
            start.upload(starts);
            pair.upload(indices);
        }

        Buffer<T> tx(b.tx);
        Buffer<int> summary(2);
        setup_fit(b, tx, summary);
        setup_weights(b, tx, summary);

        if(mask) {
            close_tx=std::move(tx);
            if(mask&12) close_ids.upload(b.close_ids);
            const int capacity=std::min(m,stokes.limit);
            stokes.window.resize(size_t(patches)+1);
            if(mask&1) {
                qa16_cuda_fused_plan *primary=nullptr;
                check(qa16_cuda_slp_fused_create_device(&primary,patches,n,capacity,stokes.window.data()),"bind SLP projection");
                fused.reset(primary);
            }
            // Shared field scratch doubles as the two scalar output arrays.
            g1.allocate(size_t(n)*12*capacity);
            gas.allocate(4ull*capacity);
            values.allocate(components*m);
            stokes.setup(stokes_view());
            return;
        }

        if(helm) {
            // The rows replace the fit, the translation and the edge rules.
            close_tx=std::move(tx);
            helmholtz.setup(helmholtz_view(),layer->values,layer->coefficients);
            for(auto *p:{&frame,&grad,&lu,&fm,&edge,&deriv,&harmonics,&local_tx,&w1,&w3,&w5,&omega,&cubic,&jacobian})
                *p=Buffer<T>();
            for(auto *p:{&self,&pivots,&info,&swap_slot}) *p=Buffer<int>();
            return;
        }

        qa16_cuda_fused_plan *plan = nullptr;
        const auto create = slpn ? qa16_cuda_slpn_fused_create_device :
                            slp ? qa16_cuda_slp_fused_create_device : qa16_cuda_fused_create_device;
        // Bound the two 3-component DLPn fields independently of the
        // number of patches. The gather still uses all pairs in order.
        const int capacity = dlpn ? std::min(m,gradient_capacity) : m;
        if (capacity<m) window.allocate(size_t(patches)+1);
        check(create(&plan, patches, n, capacity, window ? window : offsets), "bind fused offsets");
        fused.reset(plan);
        if (!slpn && !dlpn && cubic)
            check(qa16_cuda_fused_bind_cubic(plan,swap_slot,cubic),"bind cubic projection");
        a.allocate((slp ? 8 : 4)*vr*patches);
        // DLPn stores F and b.F_c at each edge node and four linear
        // coefficients for each of the four translated sets.
        g1.allocate(size_t(n)*3*capacity*(slpn ? 4 : dlpn ? 3 : 1));
        if (!slpn) g3.allocate(size_t(n)*3*capacity*(dlpn ? 3 : 1));
        gas.allocate((dlpn ? 16ull : slpn ? 4ull : 1ull)*capacity);
        values.allocate(components*m);
    }

    void evaluate_stokes(const T *density,T *out,cudaStream_t stream,const T *sigma_x)
    {
        if(!out) throw std::invalid_argument("Stokes requires gathered output");
        if(mid) {
            constexpr auto direct=select_precision<T>(lp16_cuda_stokes_mid_r64,lp16_cuda_stokes_mid_r32);
            constexpr auto gather=select_precision<T>(lp16_cuda_slpn_gather_r64,lp16_cuda_slpn_gather_r32);
            if(sigma_x) {
                if constexpr(std::is_same_v<T,double>)
                    check(lp16_cuda_stokes_mid_shifted_r64(mid.get(),mask,int(mid_count),mid_sx,mid_snx,
                        mid_axes,mid_sw,mid_interp,mid_tx,mid_ids,tnx,density,sigma_x,mid_q,mid_values,stream),
                        "shifted Stokes mid");
            } else check(direct(mid.get(),mask,int(mid_count),mid_sx,mid_snx,mid_axes,mid_sw,mid_interp,
                                mid_tx,mid_ids,tnx,density,mid_q,mid_values,stream),"Stokes mid");
            for(size_t c=0;c<components;c+=3)
                check(gather(mid.get(),mid_values+c*mid_count,out+c*targets,stream),"gather Stokes mid");
        } else check(cudaMemsetAsync(out,0,components*targets*sizeof(T),stream),"clear Stokes values");
        if(close_count) stokes.apply(stokes_view(),density,out,stream,sigma_x);
    }

    void evaluate(const T *density, T *out, cudaStream_t stream, const T *sigma_x=nullptr)
    {
        if(mask) return evaluate_stokes(density,out,stream,sigma_x);
        if constexpr(std::is_same_v<T,double>) if(helm) {
            helmholtz.apply(helmholtz_view(),{patches,{mid_nodes[0],mid_nodes[1],mid_nodes[2],mid_nodes[3]},regions,mid_sx,mid_snx,mid_sw,mid_interp,mid_tx},
                {targets,mid_index.offsets.data(),mid_index.pair.data(),start,pair},density,out,stream);
            return;
        }
        if (mid) {
            constexpr auto single_layer = select_precision<T>(lp16_cuda_lap3dslp_mid_r64,lp16_cuda_lap3dslp_mid_r32);
            constexpr auto double_layer = select_precision<T>(lp16_cuda_lap3ddlp_mid_r64,lp16_cuda_lap3ddlp_mid_r32);
            const auto gather = (slpn || dlpn)
                ? select_precision<T>(lp16_cuda_slpn_gather_r64,lp16_cuda_slpn_gather_r32)
                : select_precision<T>(lp16_cuda_mid_gather_r64,lp16_cuda_mid_gather_r32);
            if (dlpn) {
                constexpr auto gradient = select_precision<T>(lp16_cuda_lap3ddlpn_mid_r64,lp16_cuda_lap3ddlpn_mid_r32);
                check(gradient(mid.get(),mid_sx,mid_snx,mid_axes,mid_sw,mid_interp,mid_tx,density,
                               mid_q,mid_values,stream),"evaluate DLPn mid");
            } else if (slpn) {
                constexpr auto gradient = select_precision<T>(lp16_cuda_lap3dslpn_mid_r64,lp16_cuda_lap3dslpn_mid_r32);
                check(gradient(mid.get(),mid_sx,mid_axes,mid_sw,mid_interp,mid_tx,density,mid_q,mid_values,stream),
                      "evaluate SLPn mid");
            } else if (slp)
                check(single_layer(mid.get(),mid_sx,mid_sw,mid_interp,mid_tx,density,mid_q,mid_values,stream),
                      "evaluate SLP mid");
            else
                check(double_layer(mid.get(),mid_sx,mid_snx,mid_sw,mid_interp,mid_tx,density,mid_q,mid_values,stream),
                      "evaluate DLP mid");
            if (out) check(gather(mid.get(), mid_values, out, stream), "gather mid");
        } else if (out) {
            check(cudaMemsetAsync(out, 0, components*targets*sizeof(T), stream), "clear potential");
        }
        if (!fused) return;
        if (slpn) {
            constexpr auto fit = select_precision<T>(qa16_cuda_lap3dslpn_fit_r64,qa16_cuda_lap3dslpn_fit_r32);
            constexpr auto project = select_precision<T>(qa16_cuda_lap3dslpn_fused_r64,qa16_cuda_lap3dslpn_fused_r32);
            check(fit(patches,grad,density,lu,pivots,info,normal,frame,a,stream),"fit SLPn density");
            check(project(fused.get(),local_tx,harmonics,a,g1,gas,stream),"translate SLPn fields");
            check(detail::add_slpn<T>(patches,n,targets,offsets,start,pair,self,g1,gas,w1,w3,omega,
                  frame,edge,deriv,local_tx,swap_slot,cubic,values,out,stream),
                  "contract and gather SLPn");
            return;
        }
        if (slp) {
            constexpr auto fit = select_precision<T>(qa16_cuda_lap3dslp_fit_r64,qa16_cuda_lap3dslp_fit_r32);
            check(fit(patches,grad,density,lu,pivots,info,normal,frame,fm,a,stream),"fit SLP density");
        } else {
            constexpr auto fit = select_precision<T>(qa16_cuda_lap3ddlp_fit_r64,qa16_cuda_lap3ddlp_fit_r32);
            check(fit(patches,grad,density,lu,pivots,info,a,stream),"fit DLP density");
        }
        if (dlpn) {
            constexpr auto project = select_precision<T>(qa16_cuda_lap3ddlpn_fused_r64,qa16_cuda_lap3ddlpn_fused_r32);
            for (size_t k=0;k<close_count;k+=gradient_capacity) {
                if (window) {
                    const int count=int(std::min<size_t>(gradient_capacity,close_count-k));
                    check(detail::bound_offsets(patches,offsets,window,int(k),count,stream),"bound DLPn offsets");
                }
                if (cubic)
                    check(qa16_cuda_fused_bind_cubic(fused.get(),swap_slot+3*k,cubic),"bind DLPn projection");
                check(project(fused.get(),local_tx+3*k,edge,deriv,harmonics,a,g1,g3,gas,stream),"translate DLPn fields");
                const size_t h=3*n*k;
                check(detail::add_dlpn<T>(patches,n,window ? window:offsets,self+k,
                      g1,g3,gas,w1+h,w3+h,w5+h,omega+k,frame,edge,deriv,local_tx+3*k,swap_slot+3*k,
                      jacobian,values+3*k,stream),"contract DLPn");
            }
            if (out) check(detail::gather_vector<T>(targets,start,pair,values,out,stream),"gather DLPn");
            return;
        }
        const auto translate = slp
            ? select_precision<T>(qa16_cuda_lap3dslp_fused_r64,qa16_cuda_lap3dslp_fused_r32)
            : select_precision<T>(qa16_cuda_lap3ddlp_fused_r64,qa16_cuda_lap3ddlp_fused_r32);
        check(translate(fused.get(), local_tx, edge, deriv, harmonics, a, g1, g3, gas, stream),
              "translate and evaluate edges");
        check(detail::add_close<T>(patches, n, targets, offsets, start, pair, self, g1, g3, gas,
                                   w1, w3, omega, values, out, stream, slp ? static_cast<T*>(frame) : nullptr),
              "contract and gather close");
    }

    void check_device() const
    {
        if (current_device() != device)
            throw std::invalid_argument("plan belongs to a different CUDA device");
    }
};

template<class T> Plan<T>::Plan(const Packed<T>& b, Operator op)
    : impl_(std::make_unique<Impl>(b,Output::gathered,op)) {}

template<class T> Plan<T>::Plan(pg16::Geometry<T>&& geometry, const rrq16_geometry& rules, Output output, Operator op,int mask,
                                   const double *tnx,const Helmholtz *layer)
{
    auto batch = attach(std::move(geometry),rules);
    impl_ = std::make_unique<Impl>(batch,output,op,mask,tnx,layer);
}

template<class T> Plan<T>::~Plan()
{
    // Release on the creation device even if the caller changed devices.
    int previous;
    if (cudaGetDevice(&previous) == cudaSuccess && previous != impl_->device &&
        cudaSetDevice(impl_->device) == cudaSuccess) {
        impl_.reset();
        cudaSetDevice(previous);
    }
}

template<class T> void Plan<T>::apply(const T *sigma, T *potential, const T *sigma_x)
{
    if (!sigma || !potential) throw std::invalid_argument("null host input or output");
    if (!impl_->gather_enabled) throw std::invalid_argument("pair-only plan has no gather indices");
    impl_->check_device();
    check(cudaMemcpy(impl_->sigma, sigma, impl_->density_size*sizeof(T), cudaMemcpyHostToDevice),
          "upload density");
    if (sigma_x) {
        if (!(impl_->mask&8) || sigma_x==potential)
            throw std::invalid_argument("target density requires separate input and Stokes DLP traction");
        check(cudaMemcpy(impl_->target_density,sigma_x,3ull*impl_->targets*sizeof(T),cudaMemcpyHostToDevice),
              "upload target density");
    }
    impl_->evaluate(impl_->sigma, impl_->potential, nullptr, sigma_x ? static_cast<T*>(impl_->target_density) : nullptr);
    check(cudaMemcpy(potential, impl_->potential, impl_->components*impl_->targets*sizeof(T), cudaMemcpyDeviceToHost),
          "download potential");
}

template<class T> void Plan<T>::apply_pairs(const T *sigma, T *mid, T *close)
{
    const size_t m = impl_->mid_count, c = impl_->close_count;
    if (!sigma || (m && (!mid || mid == sigma)) || (c && (!close || close == sigma)) ||
        (m && c && mid == close)) throw std::invalid_argument("invalid pair buffers");
    impl_->check_device();
    if (!m && !c) return;
    check(cudaMemcpy(impl_->sigma, sigma, impl_->density_size*sizeof(T), cudaMemcpyHostToDevice),
          "upload density");
    impl_->evaluate(impl_->sigma, nullptr, nullptr);
    if (m) check(cudaMemcpy(mid, impl_->mid_values, impl_->components*m*sizeof(T), cudaMemcpyDeviceToHost), "download mid pairs");
    if (c) check(cudaMemcpy(close, impl_->values, impl_->components*c*sizeof(T), cudaMemcpyDeviceToHost), "download close pairs");
}

template<class T> void Plan<T>::apply_device(const T *sigma, T *potential, cudaStream_t stream, const T *sigma_x)
{
    if (!sigma || !potential || sigma == potential)
        throw std::invalid_argument("supply distinct device input and output arrays");
    if (!impl_->gather_enabled) throw std::invalid_argument("pair-only plan has no gather indices");
    impl_->check_device();
    if (sigma_x && (!(impl_->mask&8) || sigma_x==potential))
        throw std::invalid_argument("target density requires separate input and Stokes DLP traction");
    impl_->evaluate(sigma, potential, stream, sigma_x);
}

template<class T> int Plan<T>::fallback_edges() const { return impl_->fallbacks; }

template class Plan<double>;
template class Plan<float>;
} // namespace rrq16
