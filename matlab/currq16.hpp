#pragma once

// Included by the CUDA MWrap gateway. Only the plan owns device storage.
// Argument pointers from MATLAB are borrowed for the duration of a call.
#include "../src/linux_cuda/rrq16_cuda.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void currq16_gl(const double*, double*, double*);

namespace {
using Size = mwSize;

const mxArray* field(const mxArray* s, const char* name) {
    if (!mxIsStruct(s) || mxGetNumberOfElements(s) != 1)
        throw std::invalid_argument("Expected a scalar structure");
    const auto* x = mxGetField(s, 0, name);
    if (!x || !mxIsDouble(x) || mxIsSparse(x) || mxIsComplex(x))
        throw std::invalid_argument(std::string("Expected a full real double host field ") + name);
    return x;
}

Size dim(const mxArray* x, Size k) {
    return k < mxGetNumberOfDimensions(x) ? mxGetDimensions(x)[k] : 1;
}

const double* array(const mxArray* s, const char* name, std::initializer_list<Size> shape) {
    const auto* x = field(s, name);
    Size k = 0;
    for (Size d : shape)
        if (dim(x,k++) != d)
            throw std::invalid_argument(std::string("Wrong shape for ") + name);
    if (mxGetNumberOfDimensions(x) > shape.size())
        throw std::invalid_argument(std::string("Extra dimensions in ") + name);
    return mxGetPr(x);
}

// MATLAB passes zero-based indices as doubles. Never round them.
std::vector<int> indices(const mxArray* s, const char* name, Size n) {
    const auto* x = field(s, name);
    if (mxGetNumberOfElements(x) != n || (mxGetM(x) != 1 && mxGetN(x) != 1))
        throw std::invalid_argument(std::string("Wrong vector length for ") + name);
    std::vector<int> v(n);
    for (Size i = 0; i < n; ++i) {
        double a = mxGetPr(x)[i];
        if (!(a >= 0 && a <= INT_MAX && a == std::floor(a)))
            throw std::invalid_argument(std::string("Expected nonnegative int32 values in ") + name);
        v[i] = static_cast<int>(a);
    }
    return v;
}

struct Entry { rrq16_cuda_plan* plan; int device; Size rows, cols; };
std::map<double, Entry> plans;
double serial = 0;

void release(Entry e) {
    int previous = -1;
    cudaGetDevice(&previous);
    if (previous != e.device) cudaSetDevice(e.device);
    rrq16_cuda_destroy(e.plan);
    if (previous >= 0 && previous != e.device) cudaSetDevice(previous);
}

void release_all() {
    for (const auto& pair : plans) release(pair.second);
    plans.clear();
}

double make_plan(const mxArray* src, const mxArray* targ, const mxArray* rules, int op, int mask) {
    const Size p = dim(field(src,"sx"),2), n = dim(field(targ,"tx"),1);
    if (!p || p > INT_MAX/512 || !n || n > INT_MAX-256)
        throw std::invalid_argument("Invalid patch or target count");
    const auto mid = indices(rules,"mid",5), levels = indices(rules,"levels",5);
    if (mid[0] || levels[0] || mid[4] > INT_MAX/136 || levels[4] > mid[4])
        throw std::invalid_argument("Invalid L1-L4 sizes");
    for (int l = 0; l < 4; ++l)
        if (mid[l+1] <= mid[l] || levels[l+1] <= levels[l])
            throw std::invalid_argument("L1-L4 offsets must increase");
    const Size rows = mid[4];
    const auto offsets = indices(rules,"offsets",Size(levels[4])+1);
    const auto types = indices(rules,"types",levels[4]);
    const auto first = indices(targ,"self0",p), count = indices(targ,"nself",p);
    const rrq16_cuda_targets targets{int(n),array(targ,"tx",{3,n}),first.data(),count.data()};

    rrq16_cuda_vr_sources vr{};
    auto& a = vr.base;
    a.patches = int(p);
    a.order = 16;
    a.mid_offsets = offsets.data();
    a.mid_types = types.data();
    // The CUDA ABI packs four complete column-major matrices. MATLAB
    // stacks levels within each column of one R-by-136 matrix.
    const double* table = array(rules,"mid_interp",{rows,136});
    std::vector<double> packed(rows*136);
    for (int l = 0; l < 4; ++l) {
        int length = mid[l+1]-mid[l];
        a.mid_nodes[l] = length;
        a.mid_groups[l] = levels[l+1]-levels[l];
        for (int j = 0; j < 136; ++j)
            std::copy_n(table+j*rows+mid[l], length, packed.data()+136*mid[l]+j*length);
    }
    a.mid_interp = packed.data();
    a.sx = array(src,"sx",{3,136,p});
    a.snx = array(src,"snx",{3,136,p});
    a.sw = array(src,"sw",{136,p});
    a.vertices = array(src,"r_vert",{3,3,p});
    a.sxbd = array(src,"sxbd",{3,464,3,p});
    a.dsxbd = array(src,"sxbd_deriv",{3,464,3,p});
    const bool upsample = mxGetField(src,0,"du") || mxGetField(src,0,"dv");
    if (upsample) {
        if (mxGetField(src,0,"mid_sx") || mxGetField(src,0,"mid_snx") || mxGetField(src,0,"mid_sw"))
            throw std::invalid_argument("Choose either VR tangents or mapped mid geometry");
        vr.du = array(src,"du",{3,136,p});
        vr.dv = array(src,"dv",{3,136,p});
        vr.mid_weights = array(rules,"mid_weight",{rows,1});
    } else {
        a.mid_sx = array(src,"mid_sx",{3,rows,p});
        a.mid_snx = array(src,"mid_snx",{3,rows,p});
        a.mid_sw = array(src,"mid_sw",{rows,p});
    }
    a.wparam = array(rules,"wparam",{464,1});
    a.interp = array(rules,"p",{464,16});
    a.gl = array(rules,"tgl",{16,1});
    a.wgl = array(rules,"wgl",{16,1});
    a.leg = array(rules,"legmat",{16,16});
    for (int i = 0; i < 16; ++i)
        if (!(a.gl[i] > -1 && a.gl[i] < 1 && (!i || a.gl[i] > a.gl[i-1])))
            throw std::invalid_argument("Expected ascending GL16 nodes inside (-1,1)");
    double hi[256], lo[256];
    currq16_gl(a.gl,hi,lo);
    a.hi = hi;
    a.lo = lo;

    Entry e{};
    auto err = cudaGetDevice(&e.device);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    int status;
    if (mask) {
        const double* tnx = (mask & (RRQ16_STOKES_SLPN|RRQ16_STOKES_DLPN)) ? array(targ,"tnx",{3,n}) : nullptr;
        e.rows = 3;
        e.cols = n * __builtin_popcount(mask);
        status = upsample ? rrq16_cuda_create_vr_stokes_r64(&e.plan,&vr,&targets,tnx,mask)
                          : rrq16_cuda_create_local_stokes_r64(&e.plan,&a,&targets,tnx,mask);
    } else {
        e.rows = op>=2 ? 3 : n;
        e.cols = op>=2 ? n : 1;
        auto create_vr = op==3 ? rrq16_cuda_create_vr_dlpn_r64 :
                         op==2 ? rrq16_cuda_create_vr_slpn_r64 :
                         op==1 ? rrq16_cuda_create_vr_slp_r64 : rrq16_cuda_create_vr_r64;
        auto create_mapped = op==3 ? rrq16_cuda_create_local_dlpn_r64 :
                             op==2 ? rrq16_cuda_create_local_slpn_r64 :
                             op==1 ? rrq16_cuda_create_local_slp_r64 : rrq16_cuda_create_local_r64;
        status = upsample ? create_vr(&e.plan,&vr,&targets) : create_mapped(&e.plan,&a,&targets);
    }
    if (status) throw std::runtime_error(rrq16_cuda_last_error());
    const double key = ++serial;
    try {
        plans.emplace(key,e);
    } catch (...) {
        release(e);
        throw;
    }
    if (plans.size() == 1) mexAtExit(release_all);
    mexLock();
    return key;
}

double rrq_create(const mxArray* src, const mxArray* targ, const mxArray* rules, double op, double mask) {
    char message[768];
    try {
        if (op!=0 && op!=1 && op!=2 && op!=3) throw std::invalid_argument("Invalid operator");
        if (!(mask >= 0 && mask <= 15 && mask == std::floor(mask)) || (mask && op))
            throw std::invalid_argument("Invalid Stokes operator mask");
        return make_plan(src,targ,rules,int(op),int(mask));
    } catch (const std::exception& e) {
        std::snprintf(message,sizeof message,"%s",e.what());
    }
    mexErrMsgIdAndTxt("rrq16:create","%s",message);
    return 0;
}

void rrq_apply(double key, double rows, double cols, const double* sigma, double* result,
               const double* sigma_x=nullptr) {
    auto it = plans.find(key);
    int device;
    if (it == plans.end() || cudaGetDevice(&device) != cudaSuccess || device != it->second.device)
        mexErrMsgIdAndTxt("rrq16:plan","Invalid plan or current GPU changed");
    if (rows != it->second.rows || cols != it->second.cols)
        mexErrMsgIdAndTxt("rrq16:plan","Output dimensions do not match plan");
    // MATLAB may produce sigma on a different stream. Finish both producers
    // before handing their buffers across the MEX boundary.
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) {
        int status = sigma_x ? rrq16_cuda_apply_shifted_device_r64(it->second.plan,sigma,sigma_x,result,nullptr)
                             : rrq16_cuda_apply_device_r64(it->second.plan,sigma,result,nullptr);
        err = cudaStreamSynchronize(nullptr);
        if (status) mexErrMsgIdAndTxt("rrq16:apply","%s",rrq16_cuda_last_error());
    }
    if (err != cudaSuccess) mexErrMsgIdAndTxt("rrq16:cuda","%s",cudaGetErrorString(err));
}

void rrq_apply_shifted(double key,double rows,double cols,const double* sigma,
                       const double* sigma_x,double* result) {
    rrq_apply(key,rows,cols,sigma,result,sigma_x);
}

void rrq_release(double key) {
    auto it = plans.find(key);
    if (it != plans.end()) {
        release(it->second);
        plans.erase(it);
        mexUnlock();
    }
}
} // namespace
