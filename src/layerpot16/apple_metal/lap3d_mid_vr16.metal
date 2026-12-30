// Laplace and Helmholtz DLP, SLP, SLPn and DLPn and Stokes SLP, DLP and their
// tractions: mid evaluation on Apple GPUs, one threadgroup per source patch.
// They share the interpolation and the target tiles; SLPn and DLPn, the
// target gradients of the SLP and the DLP, keep three sums a target, and
// Stokes three for each of the fields its mask asks for.
// The layout follows src/linux_cuda/lap3d_mid_vr16.cu on the linux-cuda branch;
// a threadgroup is CUDA's block and a SIMD-group its warp.
//
// Metal has no double. The r32 kernels are native FP32. The r64 kernels carry
// every FP64 value as a float pair (high, low), about 48 bits.
//
// lap3d_mid_vr16.m compiles this source in the safe math mode (fast math
// reassociates the pair arithmetic and the compensated sums) and defines the
// layout of each precision, 32 or 64:
//   THREADS  threads in a direct threadgroup, a multiple of 32
//   LANES    threads in a team, a power of two up to 32; a team shares its
//            targets and splits the staged sources between its lanes
//   TARGETS  targets each thread holds
//   GROUP32  sources a thread takes before it compensates its FP32 sums
//   PATCHES  patches an interpolation threadgroup takes, sharing each matrix
//            entry between them
//   ROWS     rows of the rule each interpolation thread takes at a time
// The Stokes direct kernels have their own STHREADS, SLANES, STARGETS and SGROUP32,
// and the Helmholtz ones, in pairs only, HTHREADS64, HLANES64 and HTARGETS64.
#include <metal_stdlib>
using namespace metal;

constant uint levels = 4;
constant uint vr = 136;

// Both offsets count points, not scalar coordinates.
struct Region {
    int source, nodes, target, count;
};

// q = (sw / (4 pi)) * (P_l * sigma) for PATCHES32 patches and one level. The
// threadgroup stages their densities, transposed, so each matrix entry is read
// once for all of them. The regions are padded with empty patches to a whole
// tile. Groups of eight products are compensated. A density of several
// components a node, interleaved in sigma and in q, takes one slice of the
// dispatch a component, group.z.
template <int stride>
static inline void interpolate_pass32(const device Region *regions, const device uint *base, const device float *p,
                                      const device float *sw, const device float *sigma, device float *q,
                                      threadgroup float *density, uint3 group, uint self, uint3 size)
{
    const uint patch = group.x * PATCHES32, level = group.y, part = group.z;
    for (uint e = self; e < vr * PATCHES32; e += size.x) {
        const uint k = e % PATCHES32;
        density[e] = regions[levels * (patch + k) + level].count
                         ? sigma[uint(stride) * ((patch + k) * vr + e / PATCHES32) + part] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = uint(regions[levels * patch + level].nodes);
    const device float *matrix = p + base[level];
    for (uint first = ROWS32 * self; first < n; first += ROWS32 * size.x) {
        float total[ROWS32][PATCHES32], correction[ROWS32][PATCHES32], partial[ROWS32][PATCHES32];
        for (uint r = 0; r < ROWS32; ++r)
            for (uint k = 0; k < PATCHES32; ++k)
                total[r][k] = correction[r][k] = 0;
        for (uint c = 0; c < vr; c += 8) {
            for (uint r = 0; r < ROWS32; ++r)
                for (uint k = 0; k < PATCHES32; ++k)
                    partial[r][k] = -correction[r][k];
            for (uint i = c; i < c + 8; ++i) {
                float a[ROWS32];
                for (uint r = 0; r < ROWS32; ++r)
                    a[r] = matrix[i * n + min(n - 1, first + r)];
                for (uint k = 0; k < PATCHES32; ++k) {
                    const float mu = density[i * PATCHES32 + k];
                    for (uint r = 0; r < ROWS32; ++r)
                        partial[r][k] = fma(a[r], mu, partial[r][k]);
                }
            }
            for (uint r = 0; r < ROWS32; ++r)
                for (uint k = 0; k < PATCHES32; ++k) {
                    const float next = total[r][k] + partial[r][k];
                    correction[r][k] = (next - total[r][k]) - partial[r][k];
                    total[r][k] = next;
                }
        }
        for (uint k = 0; k < PATCHES32; ++k) {
            const Region s = regions[levels * (patch + k) + level];
            for (uint r = 0; s.count && r < ROWS32 && first + r < n; ++r) {
                const uint j = uint(s.source) + first + r;
                q[uint(stride) * j + part] = (0.07957747154594767f * sw[j]) * total[r][k];
            }
        }
    }
}

kernel void interpolate32(const device Region *regions [[buffer(0)]],
                          const device uint *base [[buffer(1)]],
                          const device float *p [[buffer(2)]],
                          const device float *sw [[buffer(3)]],
                          const device float *sigma [[buffer(4)]],
                          device float *q [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint self [[thread_index_in_threadgroup]],
                          uint3 size [[threads_per_threadgroup]])
{
    threadgroup float density[vr * PATCHES32];
    interpolate_pass32<1>(regions, base, p, sw, sigma, q, density, group, self, size);
}

// Stokes: sigma(3,136,patches) and q(3,rows), dispatched three deep.
kernel void interpolate32_stokes(const device Region *regions [[buffer(0)]],
                                 const device uint *base [[buffer(1)]],
                                 const device float *p [[buffer(2)]],
                                 const device float *sw [[buffer(3)]],
                                 const device float *sigma [[buffer(4)]],
                                 device float *q [[buffer(5)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint self [[thread_index_in_threadgroup]],
                                 uint3 size [[threads_per_threadgroup]])
{
    threadgroup float density[vr * PATCHES32];
    interpolate_pass32<3>(regions, base, p, sw, sigma, q, density, group, self, size);
}

// DLP stages a source as its position and weighted normal, SLP as its
// position and weight, in s.w.
template <bool slp>
static inline float accumulate32(float3 t, float4 s, float2 nyz, float partial)
{
    const float x = t.x - s.x, y = t.y - s.y, z = t.z - s.z;
    const float r2 = fma(z, z, fma(y, y, x * x));
    // fast::rsqrt was within 0.75 ulp on 2^24 inputs on an M5 Pro, where the
    // correctly rounded one made this kernel 1.7 times slower.
    const float inv = fast::rsqrt(r2);
    if (slp) return fma(s.w, inv, partial);
    const float projection = fma(z, nyz.y, fma(y, nyz.x, x * s.w));
    // Keep the scaled projection separate to avoid forming inv cubed.
    return fma(inv * inv, projection * inv, partial);
}

// SLPn: the target gradient of 1/r from a source staged as the SLP's. The
// displacement is normalised to avoid forming 1/r^3. DLPn: the target gradient
// of the DLP's kernel from a source staged as the DLP's, with d the target
// less the source and n the weighted normal,
//   (n - 3 (d.n) d/r^2)/r^3.
template <bool slp>
static inline float3 accumulate32(float3 t, float4 s, float2 nyz, float3 partial)
{
    if (!slp) {
        const float x = t.x - s.x, y = t.y - s.y, z = t.z - s.z;
        const float inv = fast::rsqrt(fma(z, z, fma(y, y, x * x))), inv3 = inv * inv * inv;
        const float h = -3.0f * fma(z, nyz.y, fma(y, nyz.x, x * s.w)) * inv * inv;
        return float3(fma(inv3, fma(h, x, s.w), partial.x), fma(inv3, fma(h, y, nyz.x), partial.y),
                      fma(inv3, fma(h, z, nyz.y), partial.z));
    }
    const float x = s.x - t.x, y = s.y - t.y, z = s.z - t.z;
    const float inv = fast::rsqrt(fma(z, z, fma(y, y, x * x)));
    const float w = s.w * inv * inv;
    return float3(fma(w, x * inv, partial.x), fma(w, y * inv, partial.y), fma(w, z * inv, partial.z));
}

// A fixed tree over the team's lanes; its first lane stores.
static inline float team32(float all)
{
    for (uint d = LANES32 / 2; d; d /= 2)
        all += simd_shuffle_and_fill_down(all, 0.0f, ushort(d), ushort(LANES32));
    return all;
}

static inline void store32(device float *values, const device float *, uint pair, float total, bool keep)
{
    const float all = team32(total);
    if (keep) values[pair] = all;
}

// A gradient returns to global axes: the columns of axes(3,3) are the axes of
// the frame the patch was packed in.
static inline void store32(device float *values, const device float *axes, uint pair, float3 total, bool keep)
{
    const float3 all = float3(team32(total.x), team32(total.y), team32(total.z));
    for (uint c = 0; keep && c < 3; ++c)
        values[3 * pair + c] = fma(axes[c + 6], all.z, fma(axes[c + 3], all.y, axes[c] * all.x));
}

// One threadgroup owns a source patch through L1-L4. It stages THREADS32
// sources at a time in threadgroup memory. Every thread takes the same path
// through the barriers: a team without targets, and the padded tail of a
// rule, compute nothing that is stored. The two tiles alternate, so the one
// barrier a tile also keeps writers off the tile still being read.
// SLP takes no normals: snx and tile_normal are unused. A sum V is a float, or
// for SLPn and DLPn a float3 that axes returns to global axes.
template <typename V, bool slp>
static inline void direct_pass32(const device Region *regions, const device packed_float3 *sx,
                                 const device packed_float3 *snx, const device packed_float3 *tx,
                                 const device float *q, device float *values, threadgroup float4 *tile_source,
                                 threadgroup float2 *tile_normal, const device float *axes, uint patch, uint self)
{
    const uint lane = self % LANES32, team = self / LANES32;
    uint tile = 0;
    for (uint level = 0; level < levels; ++level) {
        const Region r = regions[levels * patch + level];
        const uint n = uint(r.nodes), m = uint(r.count);
        for (uint first = 0; first < m; first += (THREADS32 / LANES32) * TARGETS32) {
            const uint k = first + team * TARGETS32;
            float3 t[TARGETS32];
            V total[TARGETS32], correction[TARGETS32];
            for (uint j = 0; j < TARGETS32; ++j) {
                t[j] = tx[uint(r.target) + min(m - 1, k + j)];
                total[j] = V(0);
                correction[j] = V(0);
            }
            for (uint offset = 0; offset < n; offset += THREADS32) {
                tile ^= THREADS32;
                // The padded tail loads a real, separated point with zero weight.
                const uint node = offset + self;
                const uint id = uint(r.source) + min(n - 1, node);
                const float3 s = sx[id];
                const float w = node < n ? q[id] : 0.0f;
                if (slp) {
                    tile_source[tile + self] = float4(s, w);
                } else {
                    const float3 normal = snx[id];
                    tile_source[tile + self] = float4(s, w * normal.x);
                    tile_normal[tile + self] = float2(w * normal.y, w * normal.z);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k >= m) continue;
                for (uint i = lane; i < THREADS32; i += LANES32 * GROUP32) {
                    V partial[TARGETS32];
                    for (uint j = 0; j < TARGETS32; ++j)
                        partial[j] = -correction[j];
                    for (uint a = tile + i; a < tile + i + LANES32 * GROUP32; a += LANES32) {
                        const float4 v = tile_source[a];
                        const float2 nyz = slp ? float2(0) : tile_normal[a];
                        for (uint j = 0; j < TARGETS32; ++j)
                            partial[j] = accumulate32<slp>(t[j], v, nyz, partial[j]);
                    }
                    for (uint j = 0; j < TARGETS32; ++j) {
                        const V next = total[j] + partial[j];
                        correction[j] = (next - total[j]) - partial[j];
                        total[j] = next;
                    }
                }
            }
            if (k >= m) continue;
            for (uint j = 0; j < TARGETS32; ++j)
                store32(values, axes, uint(r.target) + k + j, total[j], !lane && k + j < m);
        }
    }
}

kernel void direct32(const device Region *regions [[buffer(0)]],
                     const device packed_float3 *sx [[buffer(1)]],
                     const device packed_float3 *snx [[buffer(2)]],
                     const device packed_float3 *tx [[buffer(3)]],
                     const device float *q [[buffer(4)]],
                     device float *values [[buffer(5)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     uint self [[thread_index_in_threadgroup]])
{
    threadgroup float4 tile_source[2 * THREADS32]; // xyz and weighted normal x
    threadgroup float2 tile_normal[2 * THREADS32]; // weighted normal y,z
    direct_pass32<float, false>(regions, sx, snx, tx, q, values, tile_source, tile_normal, nullptr, group.x, self);
}

kernel void direct32_slp(const device Region *regions [[buffer(0)]],
                         const device packed_float3 *sx [[buffer(1)]],
                         const device packed_float3 *tx [[buffer(3)]],
                         const device float *q [[buffer(4)]],
                         device float *values [[buffer(5)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint self [[thread_index_in_threadgroup]])
{
    threadgroup float4 tile_source[2 * THREADS32]; // xyz and weight
    direct_pass32<float, true>(regions, sx, nullptr, tx, q, values, tile_source, nullptr, nullptr, group.x, self);
}

// values(3,pairs) in global axes, with axes(3,3,patches) the frames of sx and tx.
kernel void direct32_slpn(const device Region *regions [[buffer(0)]],
                          const device packed_float3 *sx [[buffer(1)]],
                          const device float *axes [[buffer(2)]],
                          const device packed_float3 *tx [[buffer(3)]],
                          const device float *q [[buffer(4)]],
                          device float *values [[buffer(5)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint self [[thread_index_in_threadgroup]])
{
    threadgroup float4 tile_source[2 * THREADS32]; // xyz and weight
    direct_pass32<float3, true>(regions, sx, nullptr, tx, q, values, tile_source, nullptr, axes + 9 * group.x, group.x,
                                self);
}

// The DLP's target gradient: direct32's sources and normals, direct32_slpn's
// values and axes.
kernel void direct32_dlpn(const device Region *regions [[buffer(0)]],
                          const device packed_float3 *sx [[buffer(1)]],
                          const device packed_float3 *snx [[buffer(2)]],
                          const device packed_float3 *tx [[buffer(3)]],
                          const device float *q [[buffer(4)]],
                          device float *values [[buffer(5)]],
                          const device float *axes [[buffer(6)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint self [[thread_index_in_threadgroup]])
{
    threadgroup float4 tile_source[2 * THREADS32]; // xyz and weighted normal x
    threadgroup float2 tile_normal[2 * THREADS32]; // weighted normal y,z
    direct_pass32<float3, false>(regions, sx, snx, tx, q, values, tile_source, tile_normal, axes + 9 * group.x,
                                 group.x, self);
}

// One thread per destination, in fixed pair order, compensating each addition
// of each component.
template <int components>
static inline void gather_values32(const device int *offset, const device int *pair, const device float *values,
                                   device float *result, uint i)
{
    for (int c = 0; c < components; ++c) {
        float total = 0, correction = 0;
        for (int j = offset[i]; j < offset[i + 1]; ++j) {
            const float v = values[components * pair[j] + c] - correction;
            const float next = total + v;
            correction = (next - total) - v;
            total = next;
        }
        result[uint(components) * i + uint(c)] = total;
    }
}

kernel void gather32(const device int *offset [[buffer(0)]],
                     const device int *pair [[buffer(1)]],
                     const device float *values [[buffer(2)]],
                     device float *result [[buffer(3)]],
                     uint i [[thread_position_in_grid]])
{
    gather_values32<1>(offset, pair, values, result, i);
}

kernel void gather32_slpn(const device int *offset [[buffer(0)]],
                          const device int *pair [[buffer(1)]],
                          const device float *values [[buffer(2)]],
                          device float *result [[buffer(3)]],
                          uint i [[thread_position_in_grid]])
{
    gather_values32<3>(offset, pair, values, result, i);
}

// Stokes. With x the target less the source, f the weighted density
// sw sigma/(4 pi), n the source's unit normal and a the target's, a source
// adds to the fields the mask op selects
//   bit 1, the single layer's velocity:   (f + (x.f) x/r^2)/(2r)
//   bit 2, the double layer's velocity:   3 (x.f)(x.n) x/r^5
//   bit 4, the single layer's traction:  -3 (x.f)(x.a) x/r^5
// as stokes_direct of src/linux_cuda/lap3d_mid_vr16.cu has them. v holds a target's
// three sums of each field, in that order.
struct Stokes32 {
    float3 v[3];
};

template <int op>
static inline Stokes32 stokes_term32(float3 t, float3 a, float3 s, float3 f, float3 n, Stokes32 partial)
{
    const float3 x = t - s;
    const float inv = fast::rsqrt(fma(x.z, x.z, fma(x.y, x.y, x.x * x.x))), inv2 = inv * inv;
    const float h3 = fma(x.z, f.z, fma(x.y, f.y, x.x * f.x)) * inv2, h5 = 3.0f * h3 * inv2 * inv;
    if (op & 1) partial.v[0] = fma(float3(0.5f * inv), fma(float3(h3), x, f), partial.v[0]);
    if (op & 2) partial.v[1] = fma(float3(h5 * fma(x.z, n.z, fma(x.y, n.y, x.x * n.x))), x, partial.v[1]);
    if (op & 4) partial.v[2] = fma(float3(-h5 * fma(x.z, a.z, fma(x.y, a.y, x.x * a.x))), x, partial.v[2]);
    return partial;
}

static inline float stokes_team32(float all)
{
    for (uint d = SLANES32 / 2; d; d /= 2)
        all += simd_shuffle_and_fill_down(all, 0.0f, ushort(d), ushort(SLANES32));
    return all;
}

// direct_pass32's layout with a vector density: q(3,rows) in global axes,
// turned into the patch's packing frame as it is staged, like the target's
// normal tnx(3,ids(pair)) as it is loaded. The sums return to global axes
// when they are stored, out(3,pairs,fields) with the mask's fields in bit
// order. A staged source is its position, density and, for the double layer,
// normal.
template <int op>
static inline void stokes_pass32(const device Region *regions, const device packed_float3 *sx,
                                 const device packed_float3 *snx, const device packed_float3 *tx,
                                 const device packed_float3 *q, device float *out, const device float *axes,
                                 const device int *ids, const device packed_float3 *tnx, uint pairs,
                                 threadgroup float4 *tile_a, threadgroup float4 *tile_b, threadgroup float *tile_c,
                                 uint patch, uint self)
{
    const uint lane = self % SLANES32, team = self / SLANES32;
    const device float *frame = axes + 9 * patch;
    const float3 e0 = float3(frame[0], frame[1], frame[2]), e1 = float3(frame[3], frame[4], frame[5]),
                 e2 = float3(frame[6], frame[7], frame[8]);
    uint tile = 0;
    for (uint level = 0; level < levels; ++level) {
        const Region r = regions[levels * patch + level];
        const uint n = uint(r.nodes), m = uint(r.count);
        for (uint first = 0; first < m; first += (STHREADS32 / SLANES32) * STARGETS32) {
            const uint k = first + team * STARGETS32;
            float3 t[STARGETS32], a[STARGETS32];
            Stokes32 total[STARGETS32], correction[STARGETS32];
            for (uint j = 0; j < STARGETS32; ++j) {
                const uint id = uint(r.target) + min(m - 1, k + j);
                t[j] = tx[id];
                a[j] = float3(0);
                if (op & 4) {
                    const float3 g = tnx[uint(ids[id])];
                    a[j] = float3(dot(e0, g), dot(e1, g), dot(e2, g));
                }
                for (uint c = 0; c < 3; ++c)
                    total[j].v[c] = correction[j].v[c] = float3(0);
            }
            for (uint offset = 0; offset < n; offset += STHREADS32) {
                tile ^= STHREADS32;
                // The padded tail loads a real, separated point with zero density.
                const uint node = offset + self;
                const uint id = uint(r.source) + min(n - 1, node);
                const float3 s = sx[id];
                const float3 g = node < n ? float3(q[id]) : float3(0);
                const float3 f = float3(dot(e0, g), dot(e1, g), dot(e2, g));
                const float3 normal = (op & 2) ? float3(snx[id]) : float3(0);
                tile_a[tile + self] = float4(s, f.x);
                tile_b[tile + self] = float4(f.y, f.z, normal.x, normal.y);
                tile_c[tile + self] = normal.z;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k >= m) continue;
                for (uint i = lane; i < STHREADS32; i += SLANES32 * SGROUP32) {
                    Stokes32 partial[STARGETS32];
                    for (uint j = 0; j < STARGETS32; ++j)
                        for (uint c = 0; c < 3; ++c)
                            partial[j].v[c] = -correction[j].v[c];
                    for (uint b = tile + i; b < tile + i + SLANES32 * SGROUP32; b += SLANES32) {
                        const float4 v = tile_a[b], w = tile_b[b];
                        const float3 density = float3(v.w, w.x, w.y), normal = float3(w.z, w.w, tile_c[b]);
                        for (uint j = 0; j < STARGETS32; ++j)
                            partial[j] = stokes_term32<op>(t[j], a[j], v.xyz, density, normal, partial[j]);
                    }
                    for (uint j = 0; j < STARGETS32; ++j)
                        for (uint c = 0; c < 3; ++c) {
                            if (!(op >> c & 1)) continue;
                            const float3 next = total[j].v[c] + partial[j].v[c];
                            correction[j].v[c] = (next - total[j].v[c]) - partial[j].v[c];
                            total[j].v[c] = next;
                        }
                }
            }
            if (k >= m) continue;
            for (uint j = 0; j < STARGETS32; ++j) {
                uint place = 3 * (uint(r.target) + k + j);
                for (uint c = 0; c < 3; ++c) {
                    if (!(op >> c & 1)) continue;
                    const float3 all = float3(stokes_team32(total[j].v[c].x), stokes_team32(total[j].v[c].y),
                                              stokes_team32(total[j].v[c].z));
                    if (!lane && k + j < m) {
                        const float3 global = e0 * all.x + e1 * all.y + e2 * all.z;
                        out[place] = global.x;
                        out[place + 1] = global.y;
                        out[place + 2] = global.z;
                    }
                    place += 3 * pairs;
                }
            }
        }
    }
}

#define STOKES32(op)                                                                                                \
    kernel void stokes32_##op(const device Region *regions [[buffer(0)]],                                           \
                              const device packed_float3 *sx [[buffer(1)]],                                         \
                              const device packed_float3 *snx [[buffer(2)]],                                        \
                              const device packed_float3 *tx [[buffer(3)]],                                         \
                              const device packed_float3 *q [[buffer(4)]],                                          \
                              device float *out [[buffer(5)]],                                                      \
                              const device float *axes [[buffer(6)]],                                               \
                              const device int *ids [[buffer(7)]],                                                  \
                              const device packed_float3 *tnx [[buffer(8)]],                                        \
                              constant uint &pairs [[buffer(9)]],                                                   \
                              uint3 group [[threadgroup_position_in_grid]],                                         \
                              uint self [[thread_index_in_threadgroup]])                                            \
    {                                                                                                               \
        threadgroup float4 tile_a[2 * STHREADS32]; /* xyz and density x */                                          \
        threadgroup float4 tile_b[2 * STHREADS32]; /* density y,z and normal x,y */                                 \
        threadgroup float tile_c[2 * STHREADS32];  /* normal z */                                                   \
        stokes_pass32<op>(regions, sx, snx, tx, q, out, axes, ids, tnx, pairs, tile_a, tile_b, tile_c, group.x,     \
                          self);                                                                                    \
    }
STOKES32(1)
STOKES32(2)
STOKES32(3)
STOKES32(4)
STOKES32(5)
STOKES32(6)
STOKES32(7)

// A float pair h + l with |l| <= ulp(h)/2, as in ssqmoments16's
// src/linux_cuda/float_pair.cuh.
struct Pair {
    float h, l;
};

static inline Pair norm(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, d = s - a;
    return Pair{s, (a - (s - d)) + (b - d)};
}

static inline Pair prod(float x, float y)
{
    const float p = x * y;
    return Pair{p, fma(x, y, -p)};
}

static inline Pair operator+(Pair x, Pair y)
{
    const Pair s = sum(x.h, y.h);
    return norm(s.h, s.l + (x.l + y.l));
}

static inline Pair operator-(Pair x, Pair y)
{
    const Pair s = sum(x.h, -y.h);
    return norm(s.h, s.l + (x.l - y.l));
}

static inline Pair operator*(Pair x, Pair y)
{
    const Pair p = prod(x.h, y.h);
    return norm(p.h, p.l + fma(x.h, y.l, x.l * y.h));
}

// As interpolate_pass32. The leading products and the sum of their high parts
// are exact; everything else is of the low order.
template <int stride>
static inline void interpolate_pass(const device Region *regions, const device uint *base, const device Pair *p,
                                    const device Pair *sw, const device Pair *sigma, device Pair *q,
                                    threadgroup Pair *density, uint3 group, uint self, uint3 size)
{
    const uint patch = group.x * PATCHES64, level = group.y, part = group.z;
    bool occupied = false;
    for (uint k = 0; k < PATCHES64; ++k) occupied |= regions[levels * (patch + k) + level].count != 0;
    if (!occupied) return;
    for (uint e = self; e < vr * PATCHES64; e += size.x) {
        const uint k = e % PATCHES64;
        density[e] = regions[levels * (patch + k) + level].count
                         ? sigma[uint(stride) * ((patch + k) * vr + e / PATCHES64) + part] : Pair{0, 0};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = uint(regions[levels * patch + level].nodes);
    const device Pair *matrix = p + base[level];
    for (uint first = ROWS64 * self; first < n; first += ROWS64 * size.x) {
        float high[ROWS64][PATCHES64], low[ROWS64][PATCHES64];
        for (uint r = 0; r < ROWS64; ++r)
            for (uint k = 0; k < PATCHES64; ++k)
                high[r][k] = low[r][k] = 0;
        for (uint i = 0; i < vr; ++i) {
            Pair a[ROWS64];
            for (uint r = 0; r < ROWS64; ++r)
                a[r] = matrix[i * n + min(n - 1, first + r)];
            for (uint k = 0; k < PATCHES64; ++k) {
                const Pair b = density[i * PATCHES64 + k];
                for (uint r = 0; r < ROWS64; ++r) {
                    const Pair t = prod(a[r].h, b.h);
                    const Pair s = sum(high[r][k], t.h);
                    high[r][k] = s.h;
                    low[r][k] += (s.l + t.l) + fma(a[r].h, b.l, a[r].l * b.h);
                }
            }
        }
        for (uint k = 0; k < PATCHES64; ++k) {
            const Region s = regions[levels * (patch + k) + level];
            for (uint r = 0; s.count && r < ROWS64 && first + r < n; ++r) {
                const uint j = uint(s.source) + first + r;
                // 1 / (4 pi) as a pair.
                q[uint(stride) * j + part] = norm(high[r][k], low[r][k]) * (sw[j] * Pair{0.0795774683f, 3.21031912e-09f});
            }
        }
    }
}

kernel void interpolate(const device Region *regions [[buffer(0)]],
                        const device uint *base [[buffer(1)]],
                        const device Pair *p [[buffer(2)]],
                        const device Pair *sw [[buffer(3)]],
                        const device Pair *sigma [[buffer(4)]],
                        device Pair *q [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint self [[thread_index_in_threadgroup]],
                        uint3 size [[threads_per_threadgroup]])
{
    threadgroup Pair density[vr * PATCHES64];
    interpolate_pass<1>(regions, base, p, sw, sigma, q, density, group, self, size);
}

kernel void interpolate_stokes(const device Region *regions [[buffer(0)]],
                               const device uint *base [[buffer(1)]],
                               const device Pair *p [[buffer(2)]],
                               const device Pair *sw [[buffer(3)]],
                               const device Pair *sigma [[buffer(4)]],
                               device Pair *q [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint self [[thread_index_in_threadgroup]],
                               uint3 size [[threads_per_threadgroup]])
{
    threadgroup Pair density[vr * PATCHES64];
    interpolate_pass<3>(regions, base, p, sw, sigma, q, density, group, self, size);
}

// A staged source: position and weighted normal. SLP keeps its weight in nx.
struct Source {
    Pair x, y, z, nx, ny, nz;
};

// a d + b e + c f for floats: the sum of the high parts of the three exact
// products is exact, and the rounding errors are collected in the low part.
static inline Pair dot(float a, float b, float c, float d, float e, float f)
{
    const Pair p = prod(a, d), q = prod(b, e), r = prod(c, f);
    const Pair s = sum(p.h, q.h), t = sum(s.h, r.h);
    return Pair{t.h, ((p.l + q.l) + r.l) + (s.l + t.l)};
}

// For a difference in pairs with r2 its squared length: the FP32 reciprocal
// root u of r2, u^2 and h = 1 - r2 u^2. Then
// r2^(-1/2) = u (1 + h/2 + 3h^2/8) and
// r2^(-3/2) = u^3 (1 + 3h/2 + 15h^2/8), both up to h^3.
struct Inverse {
    float u, h;
    Pair u2;
};

static inline Inverse inverse(Pair x, Pair y, Pair z)
{
    Pair r2 = dot(x.h, y.h, z.h, x.h, y.h, z.h);
    r2.l = fma(2.0f, fma(x.h, x.l, fma(y.h, y.l, z.h * z.l)), r2.l);
    const float u = fast::rsqrt(r2.h);
    const Pair u2 = prod(u, u), w = prod(r2.h, u2.h);
    return Inverse{u, (1.0f - w.h) - (w.l + fma(r2.h, u2.l, r2.l * u2.h)), u2};
}

// One source's term added to a target's running sum. Only the differences are
// renormalised. After them a low part can be a few ulps of its high part; it
// only meets a high part in a product that is rounded to float.
template <bool slp>
static inline Pair accumulate(Pair tx, Pair ty, Pair tz, Source s, Pair partial)
{
    const Pair x = tx - s.x, y = ty - s.y, z = tz - s.z;
    const Inverse r = inverse(x, y, z);
    const float u = r.u, h = r.h;
    const Pair u2 = r.u2;
    if (slp) {
        const float low = u * (h * (0.5f + 0.375f * h)); // r2^(-1/2) = u + low
        const Pair term = prod(s.nx.h, u), t = sum(partial.h, term.h);
        return Pair{t.h, partial.l + (t.l + (term.l + fma(s.nx.h, low, s.nx.l * u)))};
    }
    const Pair u3 = prod(u2.h, u);
    const float low = fma(u3.h, h * (1.5f + 1.875f * h), fma(u2.l, u, u3.l)); // r2^(-3/2) = u3.h + low
    Pair projection = dot(x.h, y.h, z.h, s.nx.h, s.ny.h, s.nz.h);
    projection.l += fma(x.h, s.nx.l, x.l * s.nx.h) + fma(y.h, s.ny.l, y.l * s.ny.h) + fma(z.h, s.nz.l, z.l * s.nz.h);
    const Pair term = prod(projection.h, u3.h), t = sum(partial.h, term.h);
    return Pair{t.h, partial.l + (t.l + (term.l + fma(projection.h, low, projection.l * (u3.h + low))))};
}

// SLPn's and DLPn's three sums of a target.
struct Gradient {
    Pair x, y, z;
};

// partial + (w + low) x, with the rounding errors gathered in the low part.
static inline Pair add(Pair partial, float w, float low, Pair x)
{
    const Pair term = prod(w, x.h), t = sum(partial.h, term.h);
    return Pair{t.h, partial.l + (t.l + (term.l + fma(w, x.l, low * x.h)))};
}

// The target gradient of 1/r from a source staged as the SLP's: its weight
// over r^3, then the product with each component of the displacement. DLPn,
// from a source staged as the DLP's, with d the target less the source and n
// the weighted normal: (n - 3 (d.n) d/r^2)/r^3, the bracket in pairs with
// 1/r^2 = u^2 (1 + h + h^2) up to h^3.
template <bool slp>
static inline Gradient accumulate(Pair tx, Pair ty, Pair tz, Source s, Gradient partial)
{
    if (!slp) {
        const Pair x = tx - s.x, y = ty - s.y, z = tz - s.z;
        const Inverse r = inverse(x, y, z);
        const Pair u3 = prod(r.u2.h, r.u);
        const float cube = fma(u3.h, r.h * (1.5f + 1.875f * r.h), fma(r.u2.l, r.u, u3.l)); // r2^(-3/2) = u3.h + cube
        Pair projection = dot(x.h, y.h, z.h, s.nx.h, s.ny.h, s.nz.h);
        projection.l += fma(x.h, s.nx.l, x.l * s.nx.h) + fma(y.h, s.ny.l, y.l * s.ny.h) + fma(z.h, s.nz.l, z.l * s.nz.h);
        const Pair square = norm(r.u2.h, fma(r.u2.h, r.h * (1.0f + r.h), r.u2.l));
        const Pair g = Pair{-3.0f, 0.0f} * (norm(projection.h, projection.l) * square);
        return Gradient{add(partial.x, u3.h, cube, s.nx + g * x), add(partial.y, u3.h, cube, s.ny + g * y),
                        add(partial.z, u3.h, cube, s.nz + g * z)};
    }
    const Pair x = s.x - tx, y = s.y - ty, z = s.z - tz;
    const Inverse r = inverse(x, y, z);
    const Pair u3 = prod(r.u2.h, r.u);
    const float cube = fma(u3.h, r.h * (1.5f + 1.875f * r.h), fma(r.u2.l, r.u, u3.l)); // r2^(-3/2) = u3.h + cube
    const Pair w = prod(s.nx.h, u3.h);
    const float low = w.l + fma(s.nx.h, cube, s.nx.l * (u3.h + cube));
    return Gradient{add(partial.x, w.h, low, x), add(partial.y, w.h, low, y), add(partial.z, w.h, low, z)};
}

static inline Pair tidy(Pair a)
{
    return norm(a.h, a.l);
}

static inline Gradient tidy(Gradient a)
{
    return Gradient{tidy(a.x), tidy(a.y), tidy(a.z)};
}

// A fixed tree over the team's lanes; its first lane stores.
static inline Pair team(Pair all)
{
    for (uint d = LANES64 / 2; d; d /= 2) {
        Pair other;
        other.h = simd_shuffle_and_fill_down(all.h, 0.0f, ushort(d), ushort(LANES64));
        other.l = simd_shuffle_and_fill_down(all.l, 0.0f, ushort(d), ushort(LANES64));
        all = all + other;
    }
    return all;
}

static inline void store(device Pair *values, uint pair, Pair total, bool keep)
{
    const Pair all = team(total);
    if (keep) values[pair] = all;
}

static inline void store(device Pair *values, uint pair, Gradient total, bool keep)
{
    const Gradient all = Gradient{team(total.x), team(total.y), team(total.z)};
    if (!keep) return;
    values[3 * pair] = all.x;
    values[3 * pair + 1] = all.y;
    values[3 * pair + 2] = all.z;
}

// direct32's layout in pairs. Three pairs a point in sx, snx and tx. A sum V
// is a pair, or for SLPn and DLPn a Gradient; the pair frames keep the global
// axes.
template <typename V, bool slp>
static inline void direct_pass(const device Region *regions, const device Pair *sx, const device Pair *snx,
                               const device Pair *tx, const device Pair *q, device Pair *values,
                               threadgroup Source *tile_source, uint patch, uint self)
{
    const uint lane = self % LANES64, team = self / LANES64;
    uint tile = 0;
    for (uint level = 0; level < levels; ++level) {
        const Region r = regions[levels * patch + level];
        const uint n = uint(r.nodes), m = uint(r.count);
        for (uint first = 0; first < m; first += (THREADS64 / LANES64) * TARGETS64) {
            const uint k = first + team * TARGETS64;
            Pair t[TARGETS64][3];
            V total[TARGETS64];
            for (uint j = 0; j < TARGETS64; ++j) {
                const uint id = 3 * (uint(r.target) + min(m - 1, k + j));
                t[j][0] = tx[id];
                t[j][1] = tx[id + 1];
                t[j][2] = tx[id + 2];
                total[j] = V{};
            }
            for (uint offset = 0; offset < n; offset += THREADS64) {
                tile ^= THREADS64;
                const uint node = offset + self;
                const uint id = uint(r.source) + min(n - 1, node);
                const Pair w = node < n ? q[id] : Pair{0, 0};
                Source s;
                s.x = sx[3 * id];
                s.y = sx[3 * id + 1];
                s.z = sx[3 * id + 2];
                if (slp) {
                    s.nx = w;
                    s.ny = s.nz = Pair{0, 0};
                } else {
                    s.nx = snx[3 * id] * w;
                    s.ny = snx[3 * id + 1] * w;
                    s.nz = snx[3 * id + 2] * w;
                }
                tile_source[tile + self] = s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k >= m) continue;
                for (uint i = lane; i < THREADS64; i += LANES64) {
                    const Source v = tile_source[tile + i];
                    for (uint j = 0; j < TARGETS64; ++j)
                        total[j] = accumulate<slp>(t[j][0], t[j][1], t[j][2], v, total[j]);
                }
                // accumulate leaves the low parts of the sums to grow.
                for (uint j = 0; j < TARGETS64; ++j)
                    total[j] = tidy(total[j]);
            }
            if (k >= m) continue;
            for (uint j = 0; j < TARGETS64; ++j)
                store(values, uint(r.target) + k + j, total[j], !lane && k + j < m);
        }
    }
}

kernel void direct(const device Region *regions [[buffer(0)]],
                   const device Pair *sx [[buffer(1)]],
                   const device Pair *snx [[buffer(2)]],
                   const device Pair *tx [[buffer(3)]],
                   const device Pair *q [[buffer(4)]],
                   device Pair *values [[buffer(5)]],
                   uint3 group [[threadgroup_position_in_grid]],
                   uint self [[thread_index_in_threadgroup]])
{
    threadgroup Source tile_source[2 * THREADS64];
    direct_pass<Pair, false>(regions, sx, snx, tx, q, values, tile_source, group.x, self);
}

kernel void direct_slp(const device Region *regions [[buffer(0)]],
                       const device Pair *sx [[buffer(1)]],
                       const device Pair *tx [[buffer(3)]],
                       const device Pair *q [[buffer(4)]],
                       device Pair *values [[buffer(5)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint self [[thread_index_in_threadgroup]])
{
    threadgroup Source tile_source[2 * THREADS64];
    direct_pass<Pair, true>(regions, sx, nullptr, tx, q, values, tile_source, group.x, self);
}

// values(3,pairs), in the axes of sx and tx.
kernel void direct_slpn(const device Region *regions [[buffer(0)]],
                        const device Pair *sx [[buffer(1)]],
                        const device Pair *tx [[buffer(3)]],
                        const device Pair *q [[buffer(4)]],
                        device Pair *values [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint self [[thread_index_in_threadgroup]])
{
    threadgroup Source tile_source[2 * THREADS64];
    direct_pass<Gradient, true>(regions, sx, nullptr, tx, q, values, tile_source, group.x, self);
}

// The DLP's target gradient: direct's sources and normals, direct_slpn's values.
kernel void direct_dlpn(const device Region *regions [[buffer(0)]],
                        const device Pair *sx [[buffer(1)]],
                        const device Pair *snx [[buffer(2)]],
                        const device Pair *tx [[buffer(3)]],
                        const device Pair *q [[buffer(4)]],
                        device Pair *values [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint self [[thread_index_in_threadgroup]])
{
    threadgroup Source tile_source[2 * THREADS64];
    direct_pass<Gradient, false>(regions, sx, snx, tx, q, values, tile_source, group.x, self);
}

template <int components>
static inline void gather_values(const device int *offset, const device int *pair, const device Pair *values,
                                 device Pair *result, uint i)
{
    for (int c = 0; c < components; ++c) {
        Pair total = Pair{0, 0};
        for (int j = offset[i]; j < offset[i + 1]; ++j)
            total = total + values[components * pair[j] + c];
        result[uint(components) * i + uint(c)] = total;
    }
}

kernel void gather(const device int *offset [[buffer(0)]],
                   const device int *pair [[buffer(1)]],
                   const device Pair *values [[buffer(2)]],
                   device Pair *result [[buffer(3)]],
                   uint i [[thread_position_in_grid]])
{
    gather_values<1>(offset, pair, values, result, i);
}

kernel void gather_slpn(const device int *offset [[buffer(0)]],
                        const device int *pair [[buffer(1)]],
                        const device Pair *values [[buffer(2)]],
                        device Pair *result [[buffer(3)]],
                        uint i [[thread_position_in_grid]])
{
    gather_values<3>(offset, pair, values, result, i);
}

// Stokes in pairs: stokes_term32's sums, in the global axes the pair frames
// keep.
struct Stokes {
    Gradient v[4];
};

// A staged source: position, weighted density and unit normal.
struct StokesSource {
    Pair x, y, z, fx, fy, fz, nx, ny, nz;
};

// x.a for pairs.
static inline Pair dot(Pair x, Pair y, Pair z, Pair a, Pair b, Pair c)
{
    Pair p = dot(x.h, y.h, z.h, a.h, b.h, c.h);
    p.l += fma(x.h, a.l, x.l * a.h) + fma(y.h, b.l, y.l * b.h) + fma(z.h, c.l, z.l * c.h);
    return norm(p.h, p.l);
}

// partial + (w + low) g (x, y, z).
static inline Gradient add(Gradient partial, float w, float low, Pair g, Pair x, Pair y, Pair z)
{
    return Gradient{add(partial.x, w, low, g * x), add(partial.y, w, low, g * y), add(partial.z, w, low, g * z)};
}

// The single layer's bracket f + k x and the factors 3 k (x.n) and -3 k (x.a),
// k = (x.f)/r^2, are pairs; 1/(2r) and 1/r^3 multiply them as a float and its
// correction, with 1/r^2 = u^2 (1 + h + h^2) up to h^3. The double layer's
// traction (8) is, over r^3 and with P = k (x.a), M = (x.a)(x.n)/r^2,
//   2 (n.f) a + 3 (((x.n)(a.f - 10 P) + (a.n)(x.f))/r^2 x + P n + M f).
template <int op>
static inline Stokes stokes_term(Pair tx, Pair ty, Pair tz, Gradient a, StokesSource s, Stokes partial)
{
    const Pair x = tx - s.x, y = ty - s.y, z = tz - s.z;
    const Inverse r = inverse(x, y, z);
    const Pair square = norm(r.u2.h, fma(r.u2.h, r.h * (1.0f + r.h), r.u2.l));
    const Pair k = dot(x, y, z, s.fx, s.fy, s.fz) * square;
    if (op & 1) {
        const float w = 0.5f * r.u, low = w * (r.h * (0.5f + 0.375f * r.h)); // 1/(2r) = w + low
        partial.v[0] = Gradient{add(partial.v[0].x, w, low, s.fx + k * x), add(partial.v[0].y, w, low, s.fy + k * y),
                                add(partial.v[0].z, w, low, s.fz + k * z)};
    }
    if (op & 14) {
        const Pair u3 = prod(r.u2.h, r.u);
        const float cube = fma(u3.h, r.h * (1.5f + 1.875f * r.h), fma(r.u2.l, r.u, u3.l)); // r2^(-3/2) = u3.h + cube
        if (op & 2)
            partial.v[1] = add(partial.v[1], u3.h, cube, Pair{3.0f, 0.0f} * (k * dot(x, y, z, s.nx, s.ny, s.nz)), x, y, z);
        if (op & 4)
            partial.v[2] = add(partial.v[2], u3.h, cube, Pair{-3.0f, 0.0f} * (k * dot(x, y, z, a.x, a.y, a.z)), x, y, z);
        if (op & 8) {
            const Pair three = Pair{3.0f, 0.0f}, xa = dot(x, y, z, a.x, a.y, a.z), xn = dot(x, y, z, s.nx, s.ny, s.nz),
                       p = k * xa, m = (three * square) * (xa * xn),
                       af = dot(a.x, a.y, a.z, s.fx, s.fy, s.fz), an = dot(a.x, a.y, a.z, s.nx, s.ny, s.nz),
                       radial = three * ((xn * (af - Pair{10.0f, 0.0f} * p)) * square + an * k),
                       normal = Pair{2.0f, 0.0f} * dot(s.nx, s.ny, s.nz, s.fx, s.fy, s.fz), p3 = three * p;
            partial.v[3] =
                Gradient{add(partial.v[3].x, u3.h, cube, normal * a.x + radial * x + p3 * s.nx + m * s.fx),
                         add(partial.v[3].y, u3.h, cube, normal * a.y + radial * y + p3 * s.ny + m * s.fy),
                         add(partial.v[3].z, u3.h, cube, normal * a.z + radial * z + p3 * s.nz + m * s.fz)};
        }
    }
    return partial;
}

static inline Pair stokes_team(Pair all)
{
    for (uint d = SLANES64 / 2; d; d /= 2) {
        Pair other;
        other.h = simd_shuffle_and_fill_down(all.h, 0.0f, ushort(d), ushort(SLANES64));
        other.l = simd_shuffle_and_fill_down(all.l, 0.0f, ushort(d), ushort(SLANES64));
        all = all + other;
    }
    return all;
}

// stokes_pass32's layout in pairs: three pairs a point in sx, snx, tx, q and
// tnx, and out(3,pairs,fields) in pairs.
template <int op>
static inline void stokes_pass(const device Region *regions, const device Pair *sx, const device Pair *snx,
                               const device Pair *tx, const device Pair *q, device Pair *out, const device int *ids,
                               const device Pair *tnx, uint pairs, threadgroup StokesSource *tile_source, uint patch,
                               uint self)
{
    const uint lane = self % SLANES64, team = self / SLANES64;
    uint tile = 0;
    for (uint level = 0; level < levels; ++level) {
        const Region r = regions[levels * patch + level];
        const uint n = uint(r.nodes), m = uint(r.count);
        for (uint first = 0; first < m; first += (STHREADS64 / SLANES64) * STARGETS64) {
            const uint k = first + team * STARGETS64;
            Pair t[STARGETS64][3];
            Gradient a[STARGETS64];
            Stokes total[STARGETS64];
            for (uint j = 0; j < STARGETS64; ++j) {
                const uint id = uint(r.target) + min(m - 1, k + j);
                t[j][0] = tx[3 * id];
                t[j][1] = tx[3 * id + 1];
                t[j][2] = tx[3 * id + 2];
                a[j] = Gradient{};
                if (op & 12) {
                    const uint normal = 3 * uint(ids[id]);
                    a[j] = Gradient{tnx[normal], tnx[normal + 1], tnx[normal + 2]};
                }
                total[j] = Stokes{};
            }
            for (uint offset = 0; offset < n; offset += STHREADS64) {
                tile ^= STHREADS64;
                const uint node = offset + self;
                const uint id = 3 * (uint(r.source) + min(n - 1, node));
                StokesSource s;
                s.x = sx[id];
                s.y = sx[id + 1];
                s.z = sx[id + 2];
                s.fx = node < n ? q[id] : Pair{0, 0};
                s.fy = node < n ? q[id + 1] : Pair{0, 0};
                s.fz = node < n ? q[id + 2] : Pair{0, 0};
                s.nx = s.ny = s.nz = Pair{0, 0};
                if (op & 10) {
                    s.nx = snx[id];
                    s.ny = snx[id + 1];
                    s.nz = snx[id + 2];
                }
                tile_source[tile + self] = s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k >= m) continue;
                for (uint i = lane; i < STHREADS64; i += SLANES64) {
                    const StokesSource v = tile_source[tile + i];
                    for (uint j = 0; j < STARGETS64; ++j)
                        total[j] = stokes_term<op>(t[j][0], t[j][1], t[j][2], a[j], v, total[j]);
                }
                // add leaves the low parts of the sums to grow.
                for (uint j = 0; j < STARGETS64; ++j)
                    for (uint c = 0; c < 4; ++c)
                        if (op >> c & 1) total[j].v[c] = tidy(total[j].v[c]);
            }
            if (k >= m) continue;
            for (uint j = 0; j < STARGETS64; ++j) {
                uint place = 3 * (uint(r.target) + k + j);
                for (uint c = 0; c < 4; ++c) {
                    if (!(op >> c & 1)) continue;
                    const Gradient all = Gradient{stokes_team(total[j].v[c].x), stokes_team(total[j].v[c].y),
                                                  stokes_team(total[j].v[c].z)};
                    if (!lane && k + j < m) {
                        out[place] = all.x;
                        out[place + 1] = all.y;
                        out[place + 2] = all.z;
                    }
                    place += 3 * pairs;
                }
            }
        }
    }
}

#define STOKES(op)                                                                                                  \
    kernel void stokes_##op(const device Region *regions [[buffer(0)]],                                             \
                            const device Pair *sx [[buffer(1)]],                                                    \
                            const device Pair *snx [[buffer(2)]],                                                   \
                            const device Pair *tx [[buffer(3)]],                                                    \
                            const device Pair *q [[buffer(4)]],                                                     \
                            device Pair *out [[buffer(5)]],                                                         \
                            const device int *ids [[buffer(7)]],                                                    \
                            const device Pair *tnx [[buffer(8)]],                                                   \
                            constant uint &pairs [[buffer(9)]],                                                     \
                            uint3 group [[threadgroup_position_in_grid]],                                           \
                            uint self [[thread_index_in_threadgroup]])                                              \
    {                                                                                                               \
        threadgroup StokesSource tile_source[2 * STHREADS64];                                                       \
        stokes_pass<op>(regions, sx, snx, tx, q, out, ids, tnx, pairs, tile_source, group.x, self);                 \
    }
STOKES(1)
STOKES(2)
STOKES(3)
STOKES(4)
STOKES(5)
STOKES(6)
STOKES(7)
STOKES(8)
STOKES(9)
STOKES(10)
STOKES(11)
STOKES(12)
STOKES(13)
STOKES(14)
STOKES(15)

// Helmholtz in pairs: the direct sums of e^(ikr)/(4 pi r), complex k, for the
// four layers. The density's real and imaginary parts are interpolated as two
// components, q(2,rows), and every sum is complex.
kernel void interpolate_helmholtz(const device Region *regions [[buffer(0)]],
                                  const device uint *base [[buffer(1)]],
                                  const device Pair *p [[buffer(2)]],
                                  const device Pair *sw [[buffer(3)]],
                                  const device Pair *sigma [[buffer(4)]],
                                  device Pair *q [[buffer(5)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint self [[thread_index_in_threadgroup]],
                                  uint3 size [[threads_per_threadgroup]])
{
    threadgroup Pair density[vr * PATCHES64];
    interpolate_pass<2>(regions, base, p, sw, sigma, q, density, group, self, size);
}

// c + x y for a coefficient c no smaller than the product: a step of a
// Taylor series in Horner's form, its low part left unnormalised.
static inline Pair horner(float h, float l, Pair x, Pair y)
{
    const Pair p = prod(x.h, y.h);
    const float s = h + p.h;
    return Pair{s, (p.h - (s - h)) + (l + (p.l + fma(x.h, y.l, x.l * y.h)))};
}

// The sine and cosine of x: x less the nearest multiple of pi/2, in three
// floats, and Taylor series on [-pi/4, pi/4], in floats from the terms that
// are under 2^-24 of the sum. |x| stays under 2^20 or so.
static inline void sine_cosine(Pair x, thread Pair &s, thread Pair &c)
{
    const float n = rint(x.h * 0x1.45f306p-1f);
    const Pair a = prod(n, 0x1.921fb6p+0f), b = prod(n, -0x1.777a5cp-25f);
    const Pair d = sum(x.h, -a.h), e = sum(x.l, -a.l), f = sum(e.h, -b.h), g = sum(d.h, f.h);
    const Pair t = norm(g.h, g.l + (((d.l + e.l) + f.l) - (b.l + n * -0x1.ee59dap-50f)));
    const Pair y = t * t;
    const float u = y.h;
    Pair p = horner(0x1.71de3ap-19f, 0x1.55b1ccp-45f, y,
                  Pair{fma(u, fma(u, -0x1.ae7f3ep-41f, 0x1.612462p-33f), -0x1.ae6456p-26f), 0});
    p = horner(-0x1.a01a02p-13f, 0x1.7f97fap-39f, y, p);
    p = horner(0x1.111112p-7f, -0x1.dddddep-32f, y, p);
    p = horner(-0x1.555556p-3f, 0x1.555556p-28f, y, p);
    const Pair sine = t + t * (y * p);
    p = horner(0x1.a01a02p-16f, -0x1.7f97fap-42f, y,
             Pair{fma(u, fma(u, fma(u, 0x1.ae7f3ep-45f, -0x1.93974ap-37f), 0x1.1eed8ep-29f), -0x1.27e4fcp-22f), 0});
    p = horner(-0x1.6c16c2p-10f, 0x1.27d27ep-35f, y, p);
    p = horner(0x1.555556p-5f, -0x1.555556p-30f, y, p);
    p = horner(-0x1.000000p-1f, 0, y, p);
    p = horner(1, 0, y, p);
    const Pair cosine = norm(p.h, p.l);
    const int quarter = int(n) & 3;
    s = quarter & 1 ? cosine : sine;
    c = quarter & 1 ? sine : cosine;
    if (quarter & 2) s = Pair{-s.h, -s.l};
    if ((quarter + 1) & 2) c = Pair{-c.h, -c.l};
}

// e^x: x less the nearest multiple of ln 2 in three floats, and Taylor.
static inline Pair exponential(Pair x)
{
    const float n = rint(x.h * 0x1.715476p+0f);
    const Pair a = prod(n, 0x1.62e430p-1f), b = prod(n, -0x1.05c610p-29f);
    const Pair d = sum(x.h, -a.h), e = sum(x.l, -a.l), f = sum(e.h, -b.h), g = sum(d.h, f.h);
    const Pair t = norm(g.h, g.l + (((d.l + e.l) + f.l) - (b.l + n * -0x1.950d88p-54f)));
    const float u = t.h;
    Pair p = Pair{fma(u, fma(u, fma(u, fma(u, fma(u, 0x1.1eed8ep-29f, 0x1.ae6456p-26f), 0x1.27e4fcp-22f),
                                    0x1.71de3ap-19f), 0x1.a01a02p-16f), 0x1.a01a02p-13f), 0};
    p = horner(0x1.6c16c2p-10f, -0x1.27d27ep-35f, t, p);
    p = horner(0x1.111112p-7f, -0x1.dddddep-32f, t, p);
    p = horner(0x1.555556p-5f, -0x1.555556p-30f, t, p);
    p = horner(0x1.555556p-3f, -0x1.555556p-28f, t, p);
    p = horner(0.5f, 0, t, p);
    p = horner(1, 0, t, p);
    p = horner(1, 0, t, p);
    return Pair{ldexp(p.h, int(n)), ldexp(p.l, int(n))};
}

// k = re + i im.
struct Wave {
    Pair re, im;
};

// A staged source: position, unit normal and complex weighted density.
struct WaveSource {
    Pair x, y, z, nx, ny, nz, re, im;
};

// A value's real and imaginary parts, one component or a gradient's three.
template <int parts>
struct WaveSum {
    Pair re[parts], im[parts];
};

// partial + a x, the error gathered in the low part.
static inline Pair gathered(Pair partial, Pair a, Pair x)
{
    const Pair p = prod(a.h, x.h), t = sum(partial.h, p.h);
    return Pair{t.h, partial.l + (t.l + (p.l + fma(a.h, x.l, a.l * x.h)))};
}

enum { wave_dlp, wave_slp, wave_slpn, wave_dlpn };

// One source's term, with d the target less the source, n the source's unit
// normal, z = kr and Q = e^(iz) q:
//   SLP   Q/r                    DLP   (d.n) (1 - iz) Q/r^3
//   SLPn  -d (1 - iz) Q/r^3      DLPn  (n + d (d.n) (z^2 + 3iz - 3)/(r^2 (1 - iz))) (1 - iz) Q/r^3,
// the last formed without the division by 1 - iz.
template <int layer, int parts>
static inline WaveSum<parts> wave_term(Wave k, Pair tx, Pair ty, Pair tz, WaveSource s, WaveSum<parts> partial)
{
    const Pair d[3] = {tx - s.x, ty - s.y, tz - s.z}, one = Pair{1, 0};
    const Pair r2 = dot(d[0], d[1], d[2], d[0], d[1], d[2]);
    const float u = fast::rsqrt(r2.h);
    const Pair u2 = prod(u, u), w = prod(r2.h, u2.h);
    const float h = (1.0f - w.h) - (w.l + fma(r2.h, u2.l, r2.l * u2.h));
    const Pair inv = norm(u, u * (h * (0.5f + 0.375f * h))), r = r2 * inv;
    // z = a + ib and Q = e^(-b) (cos a + i sin a) q.
    const Pair a = k.re * r;
    Pair sine, cosine, b = Pair{0, 0};
    sine_cosine(a, sine, cosine);
    Pair re = cosine * s.re - sine * s.im, im = cosine * s.im + sine * s.re;
    if (k.im.h != 0) {
        b = k.im * r;
        const Pair decay = exponential(Pair{-b.h, -b.l});
        re = decay * re;
        im = decay * im;
    }
    if (layer == wave_slp) {
        partial.re[0] = gathered(partial.re[0], inv, re);
        partial.im[0] = gathered(partial.im[0], inv, im);
        return partial;
    }
    const Pair inv2 = inv * inv, inv3 = inv2 * inv, grown = one + b;
    const Pair x = inv3 * (grown * re + a * im), y = inv3 * (grown * im - a * re); // (1 - iz) Q/r^3
    if (layer == wave_slpn) {
        for (int c = 0; c < parts; ++c) {
            const Pair e = Pair{-d[c].h, -d[c].l};
            partial.re[c] = gathered(partial.re[c], e, x);
            partial.im[c] = gathered(partial.im[c], e, y);
        }
        return partial;
    }
    const Pair dn = dot(d[0], d[1], d[2], s.nx, s.ny, s.nz);
    if (layer == wave_dlp) {
        partial.re[0] = gathered(partial.re[0], dn, x);
        partial.im[0] = gathered(partial.im[0], dn, y);
        return partial;
    }
    const Pair three = Pair{3, 0}, zr = a * a - b * b - three * grown, zi = a * (Pair{2, 0} * b + three),
               m = dn * (inv3 * inv2), p = m * (zr * re - zi * im), q = m * (zr * im + zi * re), n[3] = {s.nx, s.ny, s.nz};
    for (int c = 0; c < parts; ++c) {
        partial.re[c] = gathered(gathered(partial.re[c], n[c], x), d[c], p);
        partial.im[c] = gathered(gathered(partial.im[c], n[c], y), d[c], q);
    }
    return partial;
}

// stokes_pass's layout with a complex density q(2,rows) and complex values,
// values(2,parts,pairs): one or three components of real and imaginary parts.
template <int layer, int parts>
static inline void wave_pass(const device Region *regions, const device Pair *sx, const device Pair *snx,
                             const device Pair *tx, const device Pair *q, device Pair *values, Wave k,
                             threadgroup WaveSource *tile_source, uint patch, uint self)
{
    const bool normals = layer == wave_dlp || layer == wave_dlpn;
    const uint lane = self % HLANES64, team = self / HLANES64;
    uint tile = 0;
    for (uint level = 0; level < levels; ++level) {
        const Region r = regions[levels * patch + level];
        const uint n = uint(r.nodes), m = uint(r.count);
        for (uint first = 0; first < m; first += (HTHREADS64 / HLANES64) * HTARGETS64) {
            const uint at = first + team * HTARGETS64;
            Pair t[HTARGETS64][3];
            WaveSum<parts> total[HTARGETS64];
            for (uint j = 0; j < HTARGETS64; ++j) {
                const uint id = 3 * (uint(r.target) + min(m - 1, at + j));
                for (uint c = 0; c < 3; ++c) t[j][c] = tx[id + c];
                for (uint c = 0; c < parts; ++c) total[j].re[c] = total[j].im[c] = Pair{0, 0};
            }
            for (uint offset = 0; offset < n; offset += HTHREADS64) {
                tile ^= HTHREADS64;
                const uint node = offset + self, id = uint(r.source) + min(n - 1, node);
                WaveSource s;
                s.x = sx[3 * id];
                s.y = sx[3 * id + 1];
                s.z = sx[3 * id + 2];
                s.nx = s.ny = s.nz = Pair{0, 0};
                if (normals) {
                    s.nx = snx[3 * id];
                    s.ny = snx[3 * id + 1];
                    s.nz = snx[3 * id + 2];
                }
                s.re = node < n ? q[2 * id] : Pair{0, 0};
                s.im = node < n ? q[2 * id + 1] : Pair{0, 0};
                tile_source[tile + self] = s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (at >= m) continue;
                for (uint i = lane; i < HTHREADS64; i += HLANES64) {
                    const WaveSource v = tile_source[tile + i];
                    for (uint j = 0; j < HTARGETS64; ++j)
                        total[j] = wave_term<layer, parts>(k, t[j][0], t[j][1], t[j][2], v, total[j]);
                }
                // The terms leave the low parts of the sums to grow.
                for (uint j = 0; j < HTARGETS64; ++j)
                    for (uint c = 0; c < parts; ++c) {
                        total[j].re[c] = tidy(total[j].re[c]);
                        total[j].im[c] = tidy(total[j].im[c]);
                    }
            }
            if (at >= m) continue;
            for (uint j = 0; j < HTARGETS64; ++j)
                for (uint c = 0; c < parts; ++c) {
                    Pair re = total[j].re[c], im = total[j].im[c];
                    for (uint d = HLANES64 / 2; d; d /= 2) {
                        Pair other;
                        other.h = simd_shuffle_and_fill_down(re.h, 0.0f, ushort(d), ushort(HLANES64));
                        other.l = simd_shuffle_and_fill_down(re.l, 0.0f, ushort(d), ushort(HLANES64));
                        re = re + other;
                        other.h = simd_shuffle_and_fill_down(im.h, 0.0f, ushort(d), ushort(HLANES64));
                        other.l = simd_shuffle_and_fill_down(im.l, 0.0f, ushort(d), ushort(HLANES64));
                        im = im + other;
                    }
                    if (lane || at + j >= m) continue;
                    device Pair *out = values + 2 * (parts * (uint(r.target) + at + j) + c);
                    out[0] = re;
                    out[1] = im;
                }
        }
    }
}

#define HELMHOLTZ(layer, parts)                                                                                     \
    kernel void helmholtz_##layer(const device Region *regions [[buffer(0)]],                                       \
                                  const device Pair *sx [[buffer(1)]],                                              \
                                  const device Pair *snx [[buffer(2)]],                                             \
                                  const device Pair *tx [[buffer(3)]],                                              \
                                  const device Pair *q [[buffer(4)]],                                               \
                                  device Pair *values [[buffer(5)]],                                                \
                                  constant Wave &k [[buffer(6)]],                                                   \
                                  uint3 group [[threadgroup_position_in_grid]],                                     \
                                  uint self [[thread_index_in_threadgroup]])                                        \
    {                                                                                                               \
        threadgroup WaveSource tile_source[2 * HTHREADS64];                                                         \
        wave_pass<wave_##layer, parts>(regions, sx, snx, tx, q, values, k, tile_source, group.x, self);             \
    }
HELMHOLTZ(dlp, 1)
HELMHOLTZ(slp, 1)
HELMHOLTZ(slpn, 3)
HELMHOLTZ(dlpn, 3)

kernel void gather_helmholtz(const device int *offset [[buffer(0)]],
                             const device int *pair [[buffer(1)]],
                             const device Pair *values [[buffer(2)]],
                             device Pair *result [[buffer(3)]],
                             uint i [[thread_position_in_grid]])
{
    gather_values<2>(offset, pair, values, result, i);
}

kernel void gather_helmholtz_gradient(const device int *offset [[buffer(0)]],
                                      const device int *pair [[buffer(1)]],
                                      const device Pair *values [[buffer(2)]],
                                      device Pair *result [[buffer(3)]],
                                      uint i [[thread_position_in_grid]])
{
    gather_values<6>(offset, pair, values, result, i);
}
