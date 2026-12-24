#include "rrq16_cuda.hpp"

#include <cstdio>
#include <stdexcept>
#include <type_traits>

struct rrq16_cuda_plan {
    bool private_routes = false;
    std::unique_ptr<rrq16::Plan<double>> fp64;
    std::unique_ptr<rrq16::Plan<float>> fp32;

    template<class T> auto& get() {
        if constexpr (std::is_same_v<T,double>) return fp64;
        else return fp32;
    }
};

namespace {
thread_local char diagnostic[512];

template<class F> int protect(F f) noexcept {
    diagnostic[0] = 0;
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(diagnostic, sizeof diagnostic, "%s", e.what());
    } catch (...) {
        std::snprintf(diagnostic, sizeof diagnostic, "unknown RRQ16 failure");
    }
    return 1;
}

template<class T,class Build> int create(rrq16_cuda_plan **out, bool private_routes, Build build) {
    return protect([&] {
        if (!out) throw std::invalid_argument("missing plan output");
        *out = nullptr;
        auto owner = std::make_unique<rrq16_cuda_plan>();
        owner->private_routes = private_routes;
        owner->get<T>() = build();
        *out = owner.release();
    });
}

template<class T> int create_packed(rrq16_cuda_plan **out, const rrq16_geometry *g) {
    return create<T>(out, false, [&] {
        if (!g) throw std::invalid_argument("missing geometry");
        return std::make_unique<rrq16::Plan<T>>(rrq16::pack<T>(*g));
    });
}

template<class T,class Sources>
int local(const Sources *a, const rrq16_cuda_targets *b, const T *sigma, T *u,
          rrq16::Operator op=rrq16::Operator::dlp) {
    return protect([&] {
        if (!sigma || !u || sigma == u) throw std::invalid_argument("invalid input or output buffer");
        rrq16::local_plan<T>(a,b,op)->apply(sigma,u);
    });
}

template<class T>
int apply(rrq16_cuda_plan *p, const T *sigma, T *u, bool device, void *stream, const T *sigma_x=nullptr) {
    return protect([&] {
        if (!p || !p->get<T>()) throw std::invalid_argument("missing plan or precision mismatch");
        if (!sigma || !u || sigma == u) throw std::invalid_argument("invalid input or output buffer");
        if (device) p->get<T>()->apply_device(sigma, u, static_cast<cudaStream_t>(stream),sigma_x);
        else p->get<T>()->apply(sigma, u, sigma_x);
    });
}

template<class T>
int pairs(rrq16_cuda_plan *p, const T *sigma, T *mid, T *close) {
    return protect([&] {
        if (!p || !p->get<T>()) throw std::invalid_argument("missing plan or precision mismatch");
        if (p->private_routes) throw std::invalid_argument("pair output requires explicit routing");
        p->get<T>()->apply_pairs(sigma, mid, close);
    });
}
} // namespace

extern "C" {
int rrq16_cuda_create_r64(rrq16_cuda_plan **out, const rrq16_geometry *g) {
    return create_packed<double>(out, g);
}
int rrq16_cuda_create_r32(rrq16_cuda_plan **out, const rrq16_geometry *g) {
    return create_packed<float>(out, g);
}
int rrq16_cuda_create_local_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b); });
}
int rrq16_cuda_local_dlp_r64(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u);
}
int rrq16_cuda_create_local_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b); });
}
int rrq16_cuda_local_dlp_r32(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u);
}
int rrq16_cuda_create_vr_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b); });
}
int rrq16_cuda_vr_dlp_r64(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u);
}
int rrq16_cuda_create_vr_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b); });
}
int rrq16_cuda_vr_dlp_r32(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u);
}
int rrq16_cuda_create_local_slp_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b,rrq16::Operator::slp); });
}
int rrq16_cuda_local_slp_r64(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u,rrq16::Operator::slp);
}
int rrq16_cuda_create_local_slp_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b,rrq16::Operator::slp); });
}
int rrq16_cuda_local_slp_r32(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u,rrq16::Operator::slp);
}
int rrq16_cuda_create_vr_slp_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b,rrq16::Operator::slp); });
}
int rrq16_cuda_vr_slp_r64(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u,rrq16::Operator::slp);
}
int rrq16_cuda_create_vr_slp_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b,rrq16::Operator::slp); });
}
int rrq16_cuda_vr_slp_r32(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u,rrq16::Operator::slp);
}
int rrq16_cuda_create_local_slpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b,rrq16::Operator::slpn); });
}
int rrq16_cuda_local_slpn_r64(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u,rrq16::Operator::slpn);
}
int rrq16_cuda_create_local_slpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b,rrq16::Operator::slpn); });
}
int rrq16_cuda_local_slpn_r32(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u,rrq16::Operator::slpn);
}
int rrq16_cuda_create_vr_slpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b,rrq16::Operator::slpn); });
}
int rrq16_cuda_vr_slpn_r64(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u,rrq16::Operator::slpn);
}
int rrq16_cuda_create_vr_slpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b,rrq16::Operator::slpn); });
}
int rrq16_cuda_vr_slpn_r32(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u,rrq16::Operator::slpn);
}
int rrq16_cuda_create_local_dlpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b,rrq16::Operator::dlpn); });
}
int rrq16_cuda_local_dlpn_r64(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u,rrq16::Operator::dlpn);
}
int rrq16_cuda_create_local_dlpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b,rrq16::Operator::dlpn); });
}
int rrq16_cuda_local_dlpn_r32(const rrq16_cuda_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u,rrq16::Operator::dlpn);
}
int rrq16_cuda_create_vr_dlpn_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<double>(out, true, [&] { return rrq16::local_plan<double>(a,b,rrq16::Operator::dlpn); });
}
int rrq16_cuda_vr_dlpn_r64(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const double *s, double *u) {
    return local(a,b,s,u,rrq16::Operator::dlpn);
}
int rrq16_cuda_create_vr_dlpn_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b) {
    return create<float>(out, true, [&] { return rrq16::local_plan<float>(a,b,rrq16::Operator::dlpn); });
}
int rrq16_cuda_vr_dlpn_r32(const rrq16_cuda_vr_sources *a, const rrq16_cuda_targets *b, const float *s, float *u) {
    return local(a,b,s,u,rrq16::Operator::dlpn);
}
int rrq16_cuda_create_vr_stokes_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask) {
    return create<double>(out,true,[&] {
        if (mask<1 || mask>15) throw std::invalid_argument("invalid Stokes operator mask");
        if ((mask & (RRQ16_STOKES_SLPN|RRQ16_STOKES_DLPN)) && !tnx) throw std::invalid_argument("missing traction normals");
        return rrq16::local_plan<double>(a,b,rrq16::Operator::stokes,mask,tnx);
    });
}
int rrq16_cuda_create_vr_stokes_r32(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask) {
    return create<float>(out,true,[&] {
        if (mask<1 || mask>7) throw std::invalid_argument("invalid Stokes operator mask");
        if ((mask & RRQ16_STOKES_SLPN) && !tnx) throw std::invalid_argument("missing traction normals");
        return rrq16::local_plan<float>(a,b,rrq16::Operator::stokes,mask,tnx);
    });
}
int rrq16_cuda_create_local_stokes_r64(rrq16_cuda_plan **out, const rrq16_cuda_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask) {
    return create<double>(out,true,[&] {
        if (mask<1 || mask>15) throw std::invalid_argument("invalid Stokes operator mask");
        if ((mask & (RRQ16_STOKES_SLPN|RRQ16_STOKES_DLPN)) && !tnx) throw std::invalid_argument("missing traction normals");
        return rrq16::local_plan<double>(a,b,rrq16::Operator::stokes,mask,tnx);
    });
}
int rrq16_cuda_create_local_stokes_r32(rrq16_cuda_plan **out, const rrq16_cuda_sources *a,
    const rrq16_cuda_targets *b, const double *tnx, int mask) {
    return create<float>(out,true,[&] {
        if (mask<1 || mask>7) throw std::invalid_argument("invalid Stokes operator mask");
        if ((mask & RRQ16_STOKES_SLPN) && !tnx) throw std::invalid_argument("missing traction normals");
        return rrq16::local_plan<float>(a,b,rrq16::Operator::stokes,mask,tnx);
    });
}
int rrq16_cuda_create_vr_helmholtz_r64(rrq16_cuda_plan **out, const rrq16_cuda_vr_sources *a,
    const rrq16_cuda_targets *b, int layer, const double *zk, const double *values, const double *coefficients) {
    return create<double>(out,true,[&] {
        using rrq16::Operator;
        constexpr Operator op[]={Operator::dlp,Operator::slp,Operator::slpn,Operator::dlpn};
        if (layer<RRQ16_HELMHOLTZ_DLP || layer>RRQ16_HELMHOLTZ_DLPN) throw std::invalid_argument("invalid Helmholtz layer");
        if (!zk || !values || !coefficients) throw std::invalid_argument("missing wavenumber or polynomial tables");
        const rrq16::Helmholtz h{zk,values,coefficients};
        return rrq16::local_plan<double>(a,b,op[layer-RRQ16_HELMHOLTZ_DLP],0,nullptr,&h);
    });
}
void rrq16_cuda_destroy(rrq16_cuda_plan *p) { delete p; }
const char *rrq16_cuda_last_error() { return diagnostic; }
int rrq16_cuda_fallback_edges(const rrq16_cuda_plan *p) {
    if (!p) return -1;
    return p->fp64 ? p->fp64->fallback_edges() : p->fp32->fallback_edges();
}
int rrq16_cuda_apply_r64(rrq16_cuda_plan *p, const double *s, double *u) {
    return apply(p, s, u, false, nullptr);
}
int rrq16_cuda_apply_shifted_r64(rrq16_cuda_plan *p,const double *s,const double *x,double *u) {
    if (!x) return protect([] { throw std::invalid_argument("missing target density"); });
    return apply(p,s,u,false,nullptr,x);
}
int rrq16_cuda_apply_shifted_device_r64(rrq16_cuda_plan *p,const double *s,const double *x,double *u,void *stream) {
    if (!x) return protect([] { throw std::invalid_argument("missing target density"); });
    return apply(p,s,u,true,stream,x);
}
int rrq16_cuda_apply_r32(rrq16_cuda_plan *p, const float *s, float *u) {
    return apply(p, s, u, false, nullptr);
}
int rrq16_cuda_apply_pairs_r64(rrq16_cuda_plan *p, const double *s, double *m, double *c) {
    return pairs(p, s, m, c);
}
int rrq16_cuda_apply_pairs_r32(rrq16_cuda_plan *p, const float *s, float *m, float *c) {
    return pairs(p, s, m, c);
}
int rrq16_cuda_apply_device_r64(rrq16_cuda_plan *p, const double *s, double *u, void *stream) {
    return apply(p, s, u, true, stream);
}
int rrq16_cuda_apply_device_r32(rrq16_cuda_plan *p, const float *s, float *u, void *stream) {
    return apply(p, s, u, true, stream);
}
}
