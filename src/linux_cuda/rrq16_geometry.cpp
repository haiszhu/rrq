#include "rrq16_cuda.hpp"
#include "../layerpot16/linux_cuda/lp16_cuda.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace rrq16 {
namespace {
using std::size_t;
void require(bool ok, const char *why) {
    if (!ok) throw std::invalid_argument(why);
}

template<class T> void check(const std::vector<T>& v) {
    for (T x : v) require(std::isfinite(x), "nonfinite or unrepresentable geometry");
}

void prepare(DoubleView& view, const double *src, size_t count) {
    require(src, "missing mid geometry");
    for (size_t i = 0; i < count; ++i)
        require(std::isfinite(src[i]), "nonfinite mid geometry");
    view = {src,count};
}

template<class T> void prepare(std::vector<T>& v, const double *src, size_t count) {
    require(src, "missing geometry or quadrature array");
    v.assign(src, src + count);
    check(v);
}

template<class T>
void pack_mid(const rrq16_geometry& g, Packed<T>& b) {
    require(g.mid_counts, "missing mid_counts");
    std::copy_n(g.mid_nodes, 4, b.mid_nodes.begin());
    size_t nodes = 0, rows = 0, pairs = 0;
    for (int n : b.mid_nodes) {
        require(n >= 0, "negative mid_nodes");
        nodes += n;
    }
    for (int i = 0; i < 4*g.patches; ++i) {
        int count = g.mid_counts[i];
        require(count >= 0, "negative mid_counts");
        if (count) {
            require(g.mid_nodes[i%4] > 0, "empty active mid rule");
            pairs += count;
            rows += g.mid_nodes[i%4];
        }
    }
    require(nodes <= INT_MAX/136 && rows <= INT_MAX && pairs <= INT_MAX, "mid extent overflow");
    b.mid_counts.assign(g.mid_counts, g.mid_counts + 4*g.patches);
    if (!pairs) return;
    require(g.mid_ids && g.targets_xyz, "missing mid_ids or targets_xyz");
    for (size_t j = 0; j < pairs; ++j)
        require(g.mid_ids[j] >= 0 && g.mid_ids[j] < g.targets, "invalid mid_ids");
    b.mid_ids.assign(g.mid_ids, g.mid_ids + pairs);
    require(g.mid_sx && g.mid_snx, "missing mid sources");
    prepare(b.mid_sw, g.mid_sw, rows);
    prepare(b.mid_interp, g.mid_interp, 136*nodes);
    b.mid_tx.resize(3*pairs);
    if constexpr (std::is_same_v<T,double>) {
        prepare(b.mid_sx, g.mid_sx, 3*rows);
        prepare(b.mid_snx, g.mid_snx, 3*rows);
        for (size_t j = 0; j < pairs; ++j)
            std::copy_n(g.targets_xyz + 3*size_t(g.mid_ids[j]), 3, b.mid_tx.data() + 3*j);
    } else {
        b.mid_sx.resize(3*rows);
        b.mid_snx.resize(3*rows);
        std::vector<double> tx;
        size_t row = 0, pair = 0;
        for (int p = 0; p < g.patches; ++p) {
            int nr = 0, nt = 0;
            for (int l = 0; l < 4; ++l) {
                int count = g.mid_counts[4*p+l];
                nr += count ? g.mid_nodes[l] : 0;
                nt += count;
            }
            if (!nt) continue;
            tx.resize(3*size_t(nt));
            for (size_t j = 0; j < size_t(nt); ++j)
                std::copy_n(g.targets_xyz + 3*size_t(g.mid_ids[pair+j]), 3, tx.data() + 3*j);
            require(lp16_cuda_mid_pack_patch_r32(nr, nt, g.mid_sx + 3*row, g.mid_snx + 3*row,
                tx.data(), b.mid_sx.data() + 3*row, b.mid_snx.data() + 3*row,
                b.mid_tx.data() + 3*pair) == cudaSuccess, "mid FP32 packing failed");
            row += nr;
            pair += nt;
        }
        check(b.mid_sx);
        check(b.mid_snx);
    }
    check(b.mid_tx);
}

template<class T,class Batch> void edge_tables(const rrq16_geometry& g,Batch& b) {
    const size_t n = b.order, q = 29*n;
    require(g.interp, "missing edge interpolation");
    prepare(b.wparam, g.wparam, q);
    prepare(b.gl, g.gl, n);
    prepare(b.wgl, g.wgl, n);
    prepare(b.leg, g.leg, n*n);
    if constexpr (std::is_same_v<T,double>) {
        prepare(b.hi, g.hi, n*n);
        prepare(b.lo, g.lo, n*n);
        prepare(b.interp, g.interp, q*n);
    } else {
        b.interp.resize(q*n);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < q; ++j) b.interp[j*n+i] = g.interp[i*q+j];
        check(b.interp);
    }
}

template<class T>
void pack_close(const rrq16_geometry& g, Packed<T>& b) {
    const size_t P = g.patches, n = g.order, q = 29*n;
    require(g.offsets && g.offsets[0] == 0, "invalid offsets");
    for (size_t p = 0; p < P; ++p)
        require(g.offsets[p] <= g.offsets[p+1], "decreasing offsets");
    b.offsets.assign(g.offsets, g.offsets + P+1);
    const size_t m = b.offsets.back();
    if (!m) return;
    require(m <= INT_MAX/3, "too many close edges");
    require(g.close_ids && g.self, "missing close_ids or self");
    for (size_t j = 0; j < m; ++j) {
        require(g.close_ids[j] >= 0 && g.close_ids[j] < g.targets, "invalid close_ids");
        require(g.self[j] == 0 || g.self[j] == 1, "invalid self flag");
    }
    b.close_ids.assign(g.close_ids, g.close_ids + m);
    b.self.assign(g.self, g.self + m);
    require(g.targets_xyz, "missing targets_xyz");
    require(g.sx && g.snx && g.vertices && g.sxbd && g.interp, "missing close geometry");
    prepare(b.sw, g.sw, 136*P);
    prepare(b.snx, g.snx, 3*136*P);
    prepare(b.dsxbd, g.dsxbd, 9*q*P);
    edge_tables<T>(g,b);

    b.sx.resize(3*136*P);
    b.vertices.resize(9*P);
    b.sxbd.resize(9*q*P);
    b.tx.resize(3*m);
    b.edge.resize(9*n*P);
    b.deriv.resize(9*n*P);
    b.ends.resize(18*P);
    b.gauge.resize(3*P);
    b.root_sx.resize(9*n*P);
    b.coeff.resize(9*16*P);
    for (size_t p = 0; p < P; ++p) {
        double normal[3]{}, origin[3]{};
        for (size_t j = 0; j < 136; ++j)
            for (size_t a = 0; a < 3; ++a) {
                const size_t i = 3*(136*p+j)+a;
                normal[a] += g.snx[i];
                if constexpr (std::is_same_v<T,float>) origin[a] += g.sx[i]/136;
            }
        const double norm = std::hypot(normal[0], normal[1], normal[2]);
        require(norm > 0 && std::isfinite(norm), "invalid normal sum");
        for (size_t a = 0; a < 3; ++a) b.gauge[3*p+a] = normal[a]/norm;
        auto shift = [&](T *dst, const double *src, size_t points) {
            for (size_t j = 0; j < points; ++j)
                for (size_t a = 0; a < 3; ++a) dst[3*j+a] = src[3*j+a] - origin[a];
        };
        shift(b.sx.data()+408*p, g.sx+408*p, 136);
        shift(b.vertices.data()+9*p, g.vertices+9*p, 3);
        shift(b.sxbd.data()+9*q*p, g.sxbd+9*q*p, 3*q);
        for (int j = g.offsets[p]; j < g.offsets[p+1]; ++j)
            shift(b.tx.data()+3*size_t(j), g.targets_xyz+3*size_t(g.close_ids[j]), 1);
        for (size_t e = 0; e < 3; ++e) {
            const size_t r = 3*p+e;
            std::copy_n(b.vertices.data()+9*p+3*((e+2)%3), 3, b.ends.data()+6*r);
            std::copy_n(b.vertices.data()+3*r, 3, b.ends.data()+6*r+3);
            std::copy_n(b.sxbd.data()+3*q*r, 3*n, b.edge.data()+3*n*r);
            std::copy_n(b.dsxbd.data()+3*q*r, 3*n, b.deriv.data()+3*n*r);
            for (size_t a = 0; a < 3; ++a) {
                double coeff[16]{};
                for (size_t j = 0; j < n; ++j) {
                    const double x = g.sxbd[3*(q*r+j)+a] - origin[a];
                    b.root_sx[n*(3*r+a)+j] = x;
                    for (size_t k = 0; k < 16; ++k) coeff[k] += g.leg[n*j+k]*x;
                }
                std::copy_n(coeff, 16, b.coeff.data()+16*(3*r+a));
            }
        }
    }
    check(b.sx);
    check(b.vertices);
    check(b.sxbd);
    check(b.tx);
    check(b.coeff);
}
} // namespace

template<class T> Packed<T> pack(const rrq16_geometry& g) {
    require(g.order == 16 || g.order == 24, "invalid GL order");
    require(g.patches > 0 && g.patches <= INT_MAX/136 && g.targets > 0, "invalid batch size");
    Packed<T> b;
    b.patches = g.patches;
    b.targets = g.targets;
    b.order = g.order;
    pack_close(g, b);
    pack_mid(g, b);
    return b;
}
template<class T> DeviceBatch<T> attach(pg16::Geometry<T>&& batch,const rrq16_geometry& g) {
    int device;
    pg16::check(cudaGetDevice(&device));
    require(batch.device == device,"geometry belongs to a different CUDA device");
    require((batch.order == 16 || batch.order == 24) && batch.order == g.order,
            "inconsistent edge rule");
    require(batch.patches == g.patches && batch.targets == g.targets,"inconsistent patch counts");
    size_t nodes = 0;
    for (int l = 0; l < 4; ++l) {
        require(batch.mid_nodes[l] == g.mid_nodes[l] && g.mid_nodes[l] > 0,"inconsistent mid rule");
        nodes += g.mid_nodes[l];
    }
    require(nodes <= INT_MAX/136, "mid table size overflow");
    DeviceBatch<T> b;
    static_cast<pg16::Geometry<T>&>(b) = std::move(batch);
    // VR upsampling already placed the density matrices on the device.
    if (!b.mid_ids.empty() && b.mid_interp.empty()) {
        std::vector<T> host;
        prepare(host,g.mid_interp,136*nodes);
        b.mid_interp=pg16::Array<T>(host);
    }
    if (!b.close_ids.empty()) edge_tables<T>(g,b);
    return b;
}
template DeviceBatch<float> attach(pg16::Geometry<float>&&,const rrq16_geometry&);
template DeviceBatch<double> attach(pg16::Geometry<double>&&,const rrq16_geometry&);

template Packed<float> pack(const rrq16_geometry&);
template Packed<double> pack(const rrq16_geometry&);
} // namespace rrq16
