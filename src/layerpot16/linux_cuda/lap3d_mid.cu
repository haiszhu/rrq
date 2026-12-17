#include "lp16_cuda.h"

#include <climits>
#include <cmath>
#include <cstddef>
#include <memory>
#include <new>
#include <vector>
#include <type_traits>

namespace {
constexpr int levels = 4;
constexpr int vr = 136;
constexpr int threads = 128;
constexpr double inv4pi = 0.079577471545947667884441881686257181;

// Both offsets count points, not scalar coordinates.
struct Region {
    int source, nodes, target, count;
    __device__ Region(int4 v) : source(v.x), nodes(v.y), target(v.z), count(v.w) {}
};

struct Rules {
    size_t base[levels];
};

// Accumulate short FMA chains, carrying the rounding correction
// into the next chain. The gather still compensates every single value.
constexpr unsigned terms_per_group = 8;
static_assert(vr % terms_per_group == 0);
template<class T>
struct CompensatedSum {
    T sum = 0, correction = 0;

    __device__ void finish(T corrected)
    {
        const T next = sum + corrected;
        correction = (next - sum) - corrected;
        sum = next;
    }
};

__global__ void interpolate(const int4 *regions, Rules rules, const double *p,
                            const double *sw, const double *sigma, double *q)
{
    const int patch = blockIdx.x;
    const int level = blockIdx.y;
    const Region r = regions[levels * patch + level];
    if (!r.count) return;
    const double *matrix = p + rules.base[level];
    const double *mu = sigma + size_t(patch) * vr;
    for (unsigned row = threadIdx.x; row < unsigned(r.nodes); row += blockDim.x) {
        CompensatedSum<double> rho;
        #pragma unroll 1
        for (unsigned k = 0; k < vr; k += terms_per_group) {
            double partial = -rho.correction;
            #pragma unroll
            for (unsigned i = k; i < k + terms_per_group; ++i)
                partial = __fma_rn(matrix[size_t(i) * r.nodes + row], mu[i], partial);
            rho.finish(partial);
        }
        const int j = r.source + row;
        q[j] = (inv4pi * sw[j]) * rho.sum;
    }
}

__device__ __forceinline__ double3 point(const double *x, int i)
{
    x += size_t(i) * 3;
    return make_double3(x[0], x[1], x[2]);
}

template<bool slp>
__device__ __forceinline__ double accumulate(double3 t, double3 s, double3 n,
                                             double q, double partial)
{
    const double x = t.x - s.x, y = t.y - s.y, z = t.z - s.z;
    const double r2 = __fma_rn(z, z, __fma_rn(y, y, x * x));
    // The CUDA double overload already refines the reciprocal square root.
    const double inv = rsqrt(r2);
    if constexpr(slp) return __fma_rn(q,inv,partial);
    const double dot = __fma_rn(z, n.z, __fma_rn(y, n.y, x * n.x));
    // Keep the scaled projection separate to avoid forming inv cubed.
    return __fma_rn((q * inv) * inv, dot * inv, partial);
}

// One block owns the patch. Each half warp owns one target at a time.
// The lanes visit consecutive nodes, including the final incomplete group.
template<bool slp>
__global__ void direct(const int4 *regions, const double *sx, const double *snx,
                       const double *tx, const double *q, double *values)
{
    constexpr unsigned lanes = 16;
    const unsigned lane = threadIdx.x % lanes;
    // The other half warp may already be on a different level or finished.
    const unsigned mask = ((1u << lanes) - 1) << (threadIdx.x % warpSize - lane);
    const int4 *patch = regions + blockIdx.x * levels;
    for (int level = 0; level < levels; ++level) {
        const Region r = patch[level];
        for (unsigned k = threadIdx.x / lanes; k < unsigned(r.count); k += blockDim.x / lanes) {
            const int target = r.target + k;
            const double3 t = point(tx, target);
            CompensatedSum<double> total;
            for (unsigned i = lane; i < unsigned(r.nodes); i += lanes * terms_per_group) {
                double partial = -total.correction;
                #pragma unroll
                for (unsigned b = 0; b < terms_per_group; ++b) {
                    const unsigned node = i + b * lanes;
                    if (node < unsigned(r.nodes)) {
                        const int j = r.source + node;
                        partial = accumulate<slp>(t, point(sx, j), slp ? double3{} : point(snx, j), q[j], partial);
                    }
                }
                total.finish(partial);
            }
            double sum = total.sum;
            #pragma unroll
            for (int d = lanes / 2; d; d /= 2)
                sum += __shfl_down_sync(mask, sum, d, lanes);
            if (!lane) values[target] = sum;
        }
    }
}

// A block interpolates a stripe of rule rows for twelve patches. Transpose
// the density tile during staging so the twelve values for each VR node
// are contiguous. Each thread keeps a 2 x 12 output tile in registers.
constexpr unsigned columns = 12, stripe_count = 16;
__global__ void interpolate32(const int4 *__restrict__ regions, Rules rules,
                              const float *__restrict__ p, const float *__restrict__ sw,
                              const float *__restrict__ sigma, float *__restrict__ q,
                              unsigned patches)
{
    constexpr unsigned rows = 2;
    const unsigned first = blockIdx.x * columns;
    const unsigned level = blockIdx.y % levels;
    const unsigned n = regions[levels * first + level].y;
    const unsigned start = blockIdx.y / levels * threads * rows;
    if (start >= n) return;
    const float *matrix = p + rules.base[level];
    __shared__ __align__(16) float mu[vr][columns];
    for (unsigned i = threadIdx.x; i < columns * vr; i += threads)
        mu[i % vr][i / vr] = first + i / vr < patches ? sigma[size_t(first) * vr + i] : 0.f;
    const unsigned patch = first + threadIdx.x;
    const bool active = threadIdx.x < columns && patch < patches &&
                        regions[levels * patch + level].w;
    if (!__syncthreads_or(active)) return;

    for (unsigned row = start + threadIdx.x; row < n; row += threads * rows * stripe_count) {
        CompensatedSum<float> acc[columns][rows];
        #pragma unroll 1
        for (unsigned k = 0; k < vr; k += terms_per_group) {
            float partial[columns][rows];
            #pragma unroll
            for (unsigned a = 0; a < columns; ++a)
                #pragma unroll
                for (unsigned j = 0; j < rows; ++j)
                    partial[a][j] = -acc[a][j].correction;
            #pragma unroll
            for (unsigned i = k; i < k + terms_per_group; ++i) {
                float x[rows];
                #pragma unroll
                for (unsigned j = 0; j < rows; ++j)
                    x[j] = matrix[size_t(i) * n + min(n - 1, row + j * threads)];
                #pragma unroll
                for (unsigned a = 0; a < columns; ++a)
                    #pragma unroll
                    for (unsigned j = 0; j < rows; ++j)
                        partial[a][j] = __fmaf_rn(x[j], mu[i][a], partial[a][j]);
            }
            #pragma unroll
            for (unsigned a = 0; a < columns; ++a)
                #pragma unroll
                for (unsigned j = 0; j < rows; ++j)
                    acc[a][j].finish(partial[a][j]);
        }
        #pragma unroll
        for (unsigned a = 0; a < columns; ++a) {
            if (first + a >= patches) break;
            const Region r = regions[levels * (first + a) + level];
            if (!r.count) continue;
            #pragma unroll
            for (unsigned j = 0; j < rows; ++j) {
                if (row + j * threads >= n) continue;
                const unsigned idx = r.source + row + j * threads;
                q[idx] = (float(inv4pi) * sw[idx]) * acc[a][j].sum;
            }
        }
    }
}

__device__ __forceinline__ float3 point(const float *x, int i)
{
    x += size_t(i) * 3;
    return make_float3(x[0], x[1], x[2]);
}

__device__ __forceinline__ float inverse_distance32(float x, float y, float z)
{
    const float r2 = __fmaf_rn(z, z, __fmaf_rn(y, y, x * x));
    // The FP32 mid-field contract requires normal, positive squared distances.
    // Restrict flush-to-zero to the reciprocal root, preserving sum corrections.
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(r2));
    return inv;
}

template<bool slp>
__device__ __forceinline__ float accumulate32(float3 t, float4 s, float2 nyz, float partial)
{
    const float x = t.x - s.x, y = t.y - s.y, z = t.z - s.z;
    const float inv = inverse_distance32(x, y, z);
    if constexpr(slp) return __fmaf_rn(s.w,inv,partial);
    const float dot = __fmaf_rn(z, nyz.y, __fmaf_rn(y, nyz.x, x * s.w));
    return __fmaf_rn(inv * inv, dot * inv, partial);
}

__device__ __forceinline__ void accumulate_gradient32(float3 t, float4 s, float *partial)
{
    const float x = s.x - t.x, y = s.y - t.y, z = s.z - t.z;
    const float inv = inverse_distance32(x, y, z);
    // Normalize the displacement to avoid forming 1/r^3 in FP32.
    const float w = s.w * inv * inv;
    partial[0] = __fmaf_rn(w, x * inv, partial[0]);
    partial[1] = __fmaf_rn(w, y * inv, partial[1]);
    partial[2] = __fmaf_rn(w, z * inv, partial[2]);
}

// Source normal includes the interpolated density and surface weight.
__device__ __forceinline__ void accumulate_dlpn32(float3 t, float4 s, float2 nyz, float *partial)
{
    const float x=t.x-s.x,y=t.y-s.y,z=t.z-s.z;
    const float inv=inverse_distance32(x,y,z), inv3=inv*inv*inv;
    const float h=-3.f*__fmaf_rn(z,nyz.y,__fmaf_rn(y,nyz.x,x*s.w))*inv*inv;
    partial[0]=__fmaf_rn(inv3,__fmaf_rn(h,x,s.w),partial[0]);
    partial[1]=__fmaf_rn(inv3,__fmaf_rn(h,y,nyz.x),partial[1]);
    partial[2]=__fmaf_rn(inv3,__fmaf_rn(h,z,nyz.y),partial[2]);
}

struct SourceTile32 {
    float4 source[2 * threads]; // xyz and weighted density or weighted normal x
};

struct NormalTile32 : SourceTile32 {
    float2 normal[2 * threads]; // weighted normal y,z
};

template<bool slp>
using Tile32 = std::conditional_t<slp, SourceTile32, NormalTile32>;

constexpr unsigned lanes = 8;
constexpr unsigned teams = threads / lanes;

// A pass covers 128 sources by up to 96 scalar or 48 gradient targets.
// Shrink the last target pass to limit padding.
template<unsigned targets, bool slp, bool gradient>
__device__ __forceinline__ void direct_pass32(
    const Region &r, unsigned base, Tile32<slp> &tile, unsigned &tile_base,
    const float *__restrict__ sx, const float *__restrict__ normals, const float *__restrict__ axes,
    const float *__restrict__ tx, const float *__restrict__ q, float *__restrict__ values)
{
    constexpr unsigned group = gradient ? terms_per_group : 4;
    const unsigned n = r.nodes, m = r.count;
    constexpr unsigned per_warp = 32 / lanes;
    static_assert(threads % (lanes * group) == 0);
    const unsigned lane = (threadIdx.x % 32) / per_warp;
    const unsigned warp = threadIdx.x / 32;
    const unsigned team = threadIdx.x % per_warp;
    const unsigned start = base + warp * per_warp * targets;
    const unsigned k = start + team;
    float3 t[targets];
    constexpr unsigned components = gradient ? 3 : 1;
    CompensatedSum<float> acc[targets][components];
    #pragma unroll
    for (unsigned j = 0; j < targets; ++j)
        t[j] = point(tx, r.target + min(m - 1, k + j * per_warp));

    for (unsigned offset = 0; offset < n; offset += threads) {
        tile_base ^= threads;
        // Inactive lanes load a real, separated point with zero weight.
        const unsigned node = offset + threadIdx.x;
        const int idx = r.source + min(n - 1, node);
        const float3 s = point(sx, idx), nr = slp ? float3{} : point(normals, idx);
        const float w = node < n ? q[idx] : 0.f;
        tile.source[tile_base + threadIdx.x] = make_float4(s.x, s.y, s.z, slp ? w : w * nr.x);
        if constexpr(!slp) tile.normal[tile_base + threadIdx.x] = make_float2(w * nr.y, w * nr.z);
        __syncthreads();
        if (start >= m) continue;
        #pragma unroll 2
        for (unsigned i = lane; i < threads; i += lanes * group) {
            float partial[targets][components];
            #pragma unroll
            for (unsigned j = 0; j < targets; ++j) {
                #pragma unroll
                for (unsigned c = 0; c < components; ++c)
                    partial[j][c] = -acc[j][c].correction;
            }
            // Reuse two source records across all targets in registers.
            // Keep each lane's contributions in source order.
            #pragma unroll
            for (unsigned b = 0; b < group; b += 2) {
                const unsigned a = tile_base + i + b * lanes;
                const float4 v0 = tile.source[a], v1 = tile.source[a + lanes];
                float2 n0{}, n1{};
                if constexpr (!slp) {
                    n0 = tile.normal[a];
                    n1 = tile.normal[a + lanes];
                }
                #pragma unroll
                for (unsigned j = 0; j < targets; ++j) {
                    if constexpr (gradient && !slp) {
                        accumulate_dlpn32(t[j],v0,n0,partial[j]);
                        accumulate_dlpn32(t[j],v1,n1,partial[j]);
                    } else if constexpr (gradient) {
                        accumulate_gradient32(t[j], v0, partial[j]);
                        accumulate_gradient32(t[j], v1, partial[j]);
                    } else {
                        partial[j][0] = accumulate32<slp>(t[j], v0, n0, partial[j][0]);
                        partial[j][0] = accumulate32<slp>(t[j], v1, n1, partial[j][0]);
                    }
                }
            }
            #pragma unroll
            for (unsigned j = 0; j < targets; ++j) {
                #pragma unroll
                for (unsigned c = 0; c < components; ++c)
                    acc[j][c].finish(partial[j][c]);
            }
        }
    }
    if (start >= m) return;
    // Each lane group contains every fourth thread in this warp.
    #pragma unroll
    for (unsigned j = 0; j < targets; ++j) {
        float sum[components];
        #pragma unroll
        for (unsigned c = 0; c < components; ++c) {
            sum[c] = acc[j][c].sum;
            #pragma unroll
            for (int d = lanes / 2; d; d /= 2)
                sum[c] += __shfl_down_sync(0xffffffffu, sum[c], d * per_warp, 32);
        }
        if (!lane && k + j * per_warp < m) {
            const size_t pair = r.target + k + j * per_warp;
            if constexpr (gradient) {
                // Return each pair in global coordinates before the ordered gather.
                const float *rotation = axes + 9ull * blockIdx.x;
                #pragma unroll
                for (unsigned c = 0; c < 3; ++c)
                    values[3 * pair + c] = __fmaf_rn(rotation[c + 6], sum[2],
                        __fmaf_rn(rotation[c + 3], sum[1], rotation[c] * sum[0]));
            } else {
                values[pair] = sum[0];
            }
        }
    }
}

// One block owns a source patch through L1–L4. Alternate buffers across
// target passes and levels so a single barrier per tile also protects
// the previous tile's readers before its storage is reused.
template<bool slp, bool gradient>
__global__ void direct32(const int4 *__restrict__ regions, const float *__restrict__ sx,
                         const float *__restrict__ normals, const float *__restrict__ axes,
                         const float *__restrict__ tx, const float *__restrict__ q,
                         float *__restrict__ values)
{
    // Each gradient target needs three compensated sums in registers.
    constexpr unsigned max_targets = gradient ? 3 : 6;
    __shared__ Tile32<slp> tile;
    unsigned tile_base = 0;
    for (unsigned level = 0; level < levels; ++level) {
        const Region r = regions[levels * blockIdx.x + level];
        const unsigned m = r.count;
        for (unsigned base = 0; base < m; base += teams * max_targets) {
            // The whole block must take the same path through the barriers.
            const unsigned last = (m - base - 1) / teams;
            switch (min(last, max_targets - 1)) {
                case 0: direct_pass32<1, slp, gradient>(r, base, tile, tile_base, sx, normals, axes, tx, q, values); break;
                case 1: direct_pass32<2, slp, gradient>(r, base, tile, tile_base, sx, normals, axes, tx, q, values); break;
                case 2: direct_pass32<3, slp, gradient>(r, base, tile, tile_base, sx, normals, axes, tx, q, values); break;
                case 3: direct_pass32<4, slp, gradient>(r, base, tile, tile_base, sx, normals, axes, tx, q, values); break;
                case 4: direct_pass32<5, slp, gradient>(r, base, tile, tile_base, sx, normals, axes, tx, q, values); break;
                default: direct_pass32<6, slp, gradient>(r, base, tile, tile_base, sx, normals, axes, tx, q, values); break;
            }
        }
    }
}

// Target gradients of SLP and DLP. Reuse the scalar interpolation and the same
// four patch regions. Each half warp reduces all components together.
template<bool slp>
__global__ void direct_gradient64(const int4 *regions, const double *sx, const double *snx, const double *tx,
                              const double *q, double *values)
{
    constexpr unsigned lanes=16;
    const unsigned lane=threadIdx.x%lanes;
    const unsigned mask=0xffffu << (threadIdx.x%32-lane);
    for(int l=0;l<levels;++l) {
        const Region r=regions[levels*blockIdx.x+l];
        for(unsigned k=threadIdx.x/lanes;k<unsigned(r.count);k+=blockDim.x/lanes) {
            const size_t j=r.target+k;
            const double *t=tx+3*j;
            CompensatedSum<double> sum[3];
            for(unsigned i=lane;i<unsigned(r.nodes);i+=lanes*terms_per_group) {
                double part[3]={-sum[0].correction,-sum[1].correction,-sum[2].correction};
                #pragma unroll
                for(unsigned b=0;b<terms_per_group;++b) {
                    const unsigned node=i+b*lanes;
                    if(node>=unsigned(r.nodes)) break;
                    const size_t s=r.source+node;
                    const double x=sx[3*s]-t[0], y=sx[3*s+1]-t[1], z=sx[3*s+2]-t[2];
                    if constexpr (slp) {
                        const double inv=rsqrt(x*x+y*y+z*z);
                        const double w=q[s]*inv*inv;
                        part[0]+=w*(x*inv);
                        part[1]+=w*(y*inv);
                        part[2]+=w*(z*inv);
                    } else {
                        // Explicit FMA in the direct sum only. Keep the
                        // compensation steps separately rounded.
                        const double inv=rsqrt(__fma_rn(z,z,__fma_rn(y,y,x*x)));
                        const double inv2=inv*inv;
                        const double w=(q[s]*inv)*inv2;
                        const double *normal=snx+3*s;
                        const double dot=__fma_rn(z,normal[2],__fma_rn(y,normal[1],x*normal[0]));
                        const double h=(-3*dot)*inv2;
                        part[0]=__fma_rn(w,__fma_rn(h,x,normal[0]),part[0]);
                        part[1]=__fma_rn(w,__fma_rn(h,y,normal[1]),part[1]);
                        part[2]=__fma_rn(w,__fma_rn(h,z,normal[2]),part[2]);
                    }
                }
                #pragma unroll
                for(int c=0;c<3;++c) sum[c].finish(part[c]);
            }
            #pragma unroll
            for(int d=lanes/2;d;d/=2) {
                #pragma unroll
                for(int c=0;c<3;++c) sum[c].sum+=__shfl_down_sync(mask,sum[c].sum,d,lanes);
            }
            if(!lane) {
                #pragma unroll
                for(int c=0;c<3;++c) values[3*j+c]=sum[c].sum;
            }
        }
    }
}

template<int components,class T>
__global__ void gather(int targets, const int *offset, const int *pair,
                       const T *values, T *result)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= unsigned(targets)) return;
    #pragma unroll
    for(int c=0;c<components;++c) {
        CompensatedSum<T> total;
        for (int j = offset[i]; j < offset[i + 1]; ++j)
            total.finish(values[size_t(pair[j])*components+c] - total.correction);
        result[size_t(i)*components+c] = total.sum;
    }
}

template<class T>
cudaError_t upload(const T **device, const std::vector<T> &host)
{
    const size_t bytes = sizeof(T) * host.size();
    T *storage = nullptr;
    cudaError_t status = cudaMalloc(&storage, bytes);
    if (status != cudaSuccess) return status;
    *device = storage;
    return cudaMemcpy(storage, host.data(), bytes, cudaMemcpyHostToDevice);
}
} // namespace

struct lp16_cuda_mid_plan {
    int patches, targets;
    Rules rules;
    const int4 *regions = nullptr;
    const int *offset = nullptr;
    const int *pair = nullptr;
    bool borrowed = false;
};

extern "C" cudaError_t lp16_cuda_mid_destroy(lp16_cuda_mid_plan *plan)
{
    if (!plan) return cudaSuccess;
    cudaError_t first = cudaSuccess;
    for (const void *ptr : {static_cast<const void *>(plan->regions), static_cast<const void *>(plan->offset),
                            static_cast<const void *>(plan->pair)}) {
        if (plan->borrowed || !ptr) continue;
        cudaError_t status = cudaFree(const_cast<void *>(ptr));
        if (first == cudaSuccess) first = status;
    }
    delete plan;
    return first;
}

extern "C" cudaError_t lp16_cuda_mid_create_device(lp16_cuda_mid_plan **out, int patches,
    const int *nodes, const int4 *regions, int targets, const int *offsets, const int *pair)
{
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (patches <= 0 || patches > INT_MAX / levels || !nodes || !regions || targets < 0 ||
        (targets ? (!offsets || !pair) : (offsets || pair))) return cudaErrorInvalidValue;
    Rules rules{};
    size_t base = 0;
    for (int l = 0; l < levels; ++l) {
        if (nodes[l] < 0) return cudaErrorInvalidValue;
        rules.base[l] = base;
        base += size_t(nodes[l]) * vr;
    }
    *out = new (std::nothrow) lp16_cuda_mid_plan{patches, targets, rules, regions, offsets, pair, true};
    return *out ? cudaSuccess : cudaErrorMemoryAllocation;
}

extern "C" cudaError_t lp16_cuda_mid_create(lp16_cuda_mid_plan **out, int patches,
                                            const int *nodes, const int *counts,
                                            int targets, const int *ids)
try {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (patches < 0 || patches > INT_MAX / levels || targets < 0 ||
        (patches && (!nodes || !counts)) || (!targets && ids))
        return cudaErrorInvalidValue;

    std::unique_ptr<lp16_cuda_mid_plan, decltype(&lp16_cuda_mid_destroy)>
        plan(new lp16_cuda_mid_plan{}, lp16_cuda_mid_destroy);
    plan->patches = patches;
    plan->targets = targets;
    size_t base = 0;
    for (int l = 0; patches && l < levels; ++l) {
        if (nodes[l] < 0) return cudaErrorInvalidValue;
        plan->rules.base[l] = base;
        base += size_t(nodes[l]) * vr;
    }

    std::vector<int4> regions(patches * levels);
    int rows = 0, pairs = 0;
    for (int i = 0; i < patches * levels; ++i) {
        const int m = counts[i], n = nodes[i % levels];
        if (m < 0 || m > INT_MAX - pairs || (m && (!n || n > INT_MAX - rows)))
            return cudaErrorInvalidValue;
        regions[i] = {rows, n, pairs, m};
        if (m) rows += n;
        pairs += m;
    }

    if (pairs && targets) {
        if (!ids) return cudaErrorInvalidValue;
        // Stable counting sort preserves patch order for each output.
        std::vector<int> offset(size_t(targets) + 1), pair(pairs);
        for (int i = 0; i < pairs; ++i) {
            if (ids[i] < 0 || ids[i] >= targets) return cudaErrorInvalidValue;
            ++offset[ids[i]];
        }
        // Convert counts to ends, then consume them backwards to get starts.
        for (int i = 1; i < targets; ++i) offset[i] += offset[i - 1];
        offset[targets] = pairs;
        for (int i = pairs - 1; i >= 0; --i) pair[--offset[ids[i]]] = i;
        cudaError_t status = upload(&plan->offset, offset);
        if (status != cudaSuccess) return status;
        status = upload(&plan->pair, pair);
        if (status != cudaSuccess) return status;
    }
    if (pairs) {
        cudaError_t status = upload(&plan->regions, regions);
        if (status != cudaSuccess) return status;
        // Publish the plan to callers using nonblocking streams.
        status = cudaStreamSynchronize(nullptr);
        if (status != cudaSuccess) return status;
    }
    *out = plan.release();
    return cudaSuccess;
} catch (const std::bad_alloc &) {
    return cudaErrorMemoryAllocation;
}

template<bool slp,bool gradient=false>
static cudaError_t mid_r64(const lp16_cuda_mid_plan *plan,
                                                   const double *sx, const double *snx,
                                                   const double *sw, const double *p,
                                                   const double *tx, const double *sigma,
                                                   double *q, double *values, cudaStream_t stream)
{
    if (!plan) return cudaErrorInvalidValue;
    if (!plan->regions) return cudaSuccess;
    if (!sx || (!slp && !snx) || !sw || !p || !tx || !sigma || !q || !values)
        return cudaErrorInvalidValue;
    interpolate<<<dim3(plan->patches, levels), threads, 0, stream>>>(
        plan->regions, plan->rules, p, sw, sigma, q);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if constexpr(gradient)
        direct_gradient64<slp><<<plan->patches,threads,0,stream>>>(plan->regions,sx,snx,tx,q,values);
    else
        direct<slp><<<plan->patches, threads, 0, stream>>>(plan->regions, sx, snx, tx, q, values);
    return cudaGetLastError();
}

extern "C" cudaError_t lp16_cuda_lap3ddlp_mid_r64(const lp16_cuda_mid_plan *plan,
                                                   const double *sx, const double *snx,
                                                   const double *sw, const double *p,
                                                   const double *tx, const double *sigma,
                                                   double *q, double *values, cudaStream_t stream)
{
    return mid_r64<false>(plan,sx,snx,sw,p,tx,sigma,q,values,stream);
}

extern "C" cudaError_t lp16_cuda_lap3dslp_mid_r64(const lp16_cuda_mid_plan *plan,
                                                   const double *sx,
                                                   const double *sw, const double *p,
                                                   const double *tx, const double *sigma,
                                                   double *q, double *values, cudaStream_t stream)
{
    return mid_r64<true>(plan,sx,nullptr,sw,p,tx,sigma,q,values,stream);
}

template<bool slp,bool gradient=false>
static cudaError_t mid_r32(const lp16_cuda_mid_plan *plan,
                           const float *sx, const float *normal_or_axes,
                           const float *sw, const float *p,
                           const float *tx, const float *sigma,
                           float *q, float *values, cudaStream_t stream, const float *axes=nullptr)
{
    if (!plan) return cudaErrorInvalidValue;
    if (!plan->regions) return cudaSuccess;
    if (!sx || (!slp && gradient && !axes) || ((!slp || gradient) && !normal_or_axes) || !sw || !p || !tx || !sigma || !q || !values)
        return cudaErrorInvalidValue;
    const unsigned blocks = (unsigned(plan->patches) + columns - 1) / columns;
    interpolate32<<<dim3(blocks, levels * stripe_count), threads, 0, stream>>>(
        plan->regions, plan->rules, p, sw, sigma, q, plan->patches);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    direct32<slp, gradient><<<plan->patches, threads, 0, stream>>>(
        plan->regions, sx, normal_or_axes, slp ? normal_or_axes : axes, tx, q, values);
    return cudaGetLastError();
}

extern "C" cudaError_t lp16_cuda_lap3ddlp_mid_r32(const lp16_cuda_mid_plan *plan,
                                                   const float *sx, const float *snx,
                                                   const float *sw, const float *p,
                                                   const float *tx, const float *sigma,
                                                   float *q, float *values, cudaStream_t stream)
{
    return mid_r32<false>(plan,sx,snx,sw,p,tx,sigma,q,values,stream);
}

extern "C" cudaError_t lp16_cuda_lap3dslp_mid_r32(const lp16_cuda_mid_plan *plan,
                                                   const float *sx,
                                                   const float *sw, const float *p,
                                                   const float *tx, const float *sigma,
                                                   float *q, float *values, cudaStream_t stream)
{
    return mid_r32<true>(plan,sx,nullptr,sw,p,tx,sigma,q,values,stream);
}

template<int components=1,class T>
cudaError_t gather_mid(const lp16_cuda_mid_plan *plan, const T *values, T *result, cudaStream_t stream)
{
    if (!plan || !plan->targets || !result) return cudaErrorInvalidValue;
    if (!plan->regions) return cudaMemsetAsync(result, 0, size_t(plan->targets) * components * sizeof(T), stream);
    if (!values || values == result) return cudaErrorInvalidValue;
    const unsigned blocks = (unsigned(plan->targets) + threads - 1) / threads;
    gather<components><<<blocks, threads, 0, stream>>>(plan->targets, plan->offset, plan->pair, values, result);
    return cudaGetLastError();
}

extern "C" cudaError_t lp16_cuda_mid_gather_r64(const lp16_cuda_mid_plan *plan,
                                                 const double *values, double *result,
                                                 cudaStream_t stream)
{
    return gather_mid(plan, values, result, stream);
}

extern "C" cudaError_t lp16_cuda_mid_gather_r32(const lp16_cuda_mid_plan *plan,
                                                 const float *values, float *result,
                                                 cudaStream_t stream)
{
    return gather_mid(plan, values, result, stream);
}

// Convert one source patch and all its mid targets together. Translation
// protects short separations. Aligning the mean normal with axis 3 also
// protects the much smaller normal component of near-tangent displacements.
extern "C" cudaError_t lp16_cuda_mid_pack_patch_r32(int rows, int pairs, const double *sx,
                                                    const double *snx, const double *tx,
                                                    float *s, float *normal, float *t)
{
    if (!rows && !pairs) return cudaSuccess;
    if (rows <= 0 || pairs <= 0 || !sx || !snx || !tx || !s || !normal || !t)
        return cudaErrorInvalidValue;
    double center[3] = {}, n[3] = {}, u[3] = {}, v[3];
    for (size_t j = 0; j < size_t(rows) * 3; j += 3)
        for (int a = 0; a < 3; ++a) {
            center[a] += sx[j + a];
            n[a] += snx[j + a];
        }
    for (double &x : center) x /= rows;
    const double length = std::hypot(n[0], n[1], n[2]);
    if (length == 0) {
        n[2] = 1;
    } else {
        for (double &x : n) x /= length;
    }
    const int axis = std::abs(n[0]) < 0.7 ? 0 : 1;
    u[(axis + 1) % 3] = n[(axis + 2) % 3];
    u[(axis + 2) % 3] = -n[(axis + 1) % 3];
    const double scale = std::hypot(u[0], u[1], u[2]);
    for (double &x : u) x /= scale;
    for (int a = 0; a < 3; ++a)
        v[a] = n[(a + 1) % 3] * u[(a + 2) % 3] - n[(a + 2) % 3] * u[(a + 1) % 3];

    auto convert = [&](const double *src, float *dst, int count, bool position) {
        for (size_t i = 0; i < size_t(count) * 3; i += 3) {
            const double x = src[i] - (position ? center[0] : 0);
            const double y = src[i + 1] - (position ? center[1] : 0);
            const double z = src[i + 2] - (position ? center[2] : 0);
            dst[i]     = float(x * u[0] + y * u[1] + z * u[2]);
            dst[i + 1] = float(x * v[0] + y * v[1] + z * v[2]);
            dst[i + 2] = float(x * n[0] + y * n[1] + z * n[2]);
        }
    };
    convert(sx, s, rows, true);
    convert(snx, normal, rows, false);
    convert(tx, t, pairs, true);
    return cudaSuccess;
}

extern "C" cudaError_t lp16_cuda_lap3dslpn_mid_r64(const lp16_cuda_mid_plan *plan,
    const double *sx, const double *axes, const double *sw, const double *p, const double *tx,
    const double *sigma, double *q, double *values, cudaStream_t stream)
{
    return mid_r64<true,true>(plan,sx,axes,sw,p,tx,sigma,q,values,stream);
}

extern "C" cudaError_t lp16_cuda_slpn_gather_r64(const lp16_cuda_mid_plan *plan,
    const double *values, double *result, cudaStream_t stream)
{
    return gather_mid<3>(plan,values,result,stream);
}

extern "C" cudaError_t lp16_cuda_lap3dslpn_mid_r32(const lp16_cuda_mid_plan *plan,
    const float *sx, const float *axes, const float *sw, const float *p, const float *tx,
    const float *sigma, float *q, float *values, cudaStream_t stream)
{
    return mid_r32<true,true>(plan,sx,axes,sw,p,tx,sigma,q,values,stream);
}

extern "C" cudaError_t lp16_cuda_slpn_gather_r32(const lp16_cuda_mid_plan *plan,
    const float *values, float *result, cudaStream_t stream)
{
    return gather_mid<3>(plan,values,result,stream);
}

extern "C" cudaError_t lp16_cuda_lap3ddlpn_mid_r64(const lp16_cuda_mid_plan *plan,
    const double *sx, const double *normal, const double *axes, const double *sw, const double *p, const double *tx,
    const double *sigma, double *q, double *values, cudaStream_t stream)
{
    return mid_r64<false,true>(plan,sx,normal,sw,p,tx,sigma,q,values,stream);
}

extern "C" cudaError_t lp16_cuda_lap3ddlpn_mid_r32(const lp16_cuda_mid_plan *plan,
    const float *sx, const float *normal, const float *axes, const float *sw, const float *p, const float *tx,
    const float *sigma, float *q, float *values, cudaStream_t stream)
{
    return mid_r32<false,true>(plan,sx,normal,sw,p,tx,sigma,q,values,stream,axes);
}

// The same source block handles all requested Stokes velocities/traction.
// q stores global vector components, weighted by sw/(4*pi).
namespace {
template<class T>
__global__ void stokes_interpolate(const int4 *regions, Rules rules,const T *p,
                                  const T *sw,const T *sigma,T *q)
{
    const size_t patch=blockIdx.x;
    __shared__ T f[3*vr];
    for(int k=threadIdx.x;k<3*vr;k+=blockDim.x) f[k]=sigma[3*vr*patch+k];
    __syncthreads();
    for(int l=0;l<levels;l++) {
        const Region r=regions[levels*patch+l];
        if(!r.count) continue;
        for(int i=threadIdx.x;i<r.nodes;i+=blockDim.x) {
            CompensatedSum<T> s[3];
            for(int j=0;j<vr;j+=terms_per_group) {
                T part[3]={-s[0].correction,-s[1].correction,-s[2].correction};
                #pragma unroll
                for(int k=j;k<j+terms_per_group;k++) {
                    const T a=p[rules.base[l]+size_t(k)*r.nodes+i];
                    #pragma unroll
                    for(int c=0;c<3;c++) part[c]=fma(a,f[3*k+c],part[c]);
                }
                #pragma unroll
                for(int c=0;c<3;c++) s[c].finish(part[c]);
            }
            const size_t a=r.source+i;
            for(int c=0;c<3;c++) q[3*a+c]=(T(inv4pi)*sw[a])*s[c].sum;
        }
    }
}

template<int op,class T>
__global__ void stokes_direct(const int4 *regions,size_t m,const T *sx,const T *snx,
        const T *axes,const T *tx,const T *q,const int *ids,const T *tnx,const T *sw,const T *sigma_x,T *out)
{
    constexpr int lanes=16, width=std::is_same_v<T,float> ? 2:1;
    constexpr int count=(op&1)+((op&2)>>1)+((op&4)>>2)+((op&8)>>3);
    const int lane=threadIdx.x%lanes;
    const unsigned half=0xffffu<<(threadIdx.x%32-lane);
    for(int l=0;l<levels;l++) {
        const Region r=regions[levels*blockIdx.x+l];
        for(unsigned base=(threadIdx.x/lanes)*width;base<unsigned(r.count);base+=blockDim.x/lanes*width) {
            T t[width][3],a[width][3],fx[width][3]{};
            #pragma unroll
            for(int k=0;k<width;k++) {
                const size_t j=r.target+(base+k<unsigned(r.count)?base+k:base);
                for(int c=0;c<3;c++) {
                    t[k][c]=tx[3*j+c];
                    if constexpr(op&12) a[k][c]=tnx[3ull*ids[j]+c];
                    if constexpr(op&8) if(sigma_x) fx[k][c]=sigma_x[3ull*ids[j]+c];
                }
            }
            CompensatedSum<T> s[width][3*count];
            for(unsigned i=lane;i<unsigned(r.nodes);i+=lanes*terms_per_group) {
                T sum[width][3*count];
                #pragma unroll
                for(int k=0;k<width;k++)
                    for(int c=0;c<3*count;c++) sum[k][c]=-s[k][c].correction;
                #pragma unroll 2
                for(unsigned b=0;b<terms_per_group;b++) {
                    const unsigned node=i+b*lanes;
                    if(node>=unsigned(r.nodes)) break;
                    const size_t h=3ull*(r.source+node);
                    #pragma unroll
                    for(int k=0;k<width;k++) {
                        T x=t[k][0]-sx[h],y=t[k][1]-sx[h+1],z=t[k][2]-sx[h+2];
                        const T inv=rsqrt(fma(x,x,fma(y,y,z*z)));
                        const T inv2=inv*inv;
                        T dn=0;
                        if constexpr(op&10) dn=fma(x,snx[h],fma(y,snx[h+1],z*snx[h+2]));
                        // FP32 positions and source normals are patch local.
                        T u[3]={x,y,z};
                        if constexpr(std::is_same_v<T,float>) {
                            const T *R=axes+9ull*blockIdx.x;
                            for(int c=0;c<3;c++) u[c]=fma(z,R[c+6],fma(y,R[c+3],x*R[c]));
                        }
                        const T rf=fma(u[0],q[h],fma(u[1],q[h+1],u[2]*q[h+2]));
                        const T h3=rf*inv2, h5=T(3)*h3*inv2*inv;
                        T tn=0;
                        if constexpr(op&12) tn=fma(u[0],a[k][0],fma(u[1],a[k][1],u[2]*a[k][2]));
                        if constexpr(op&8) {
                            // lp16_sto3dn_backend_r64 with the quadrature weight in f.
                            // Other operator pages continue to use unshifted q.
                            const T w=T(inv4pi)*sw[r.source+node];
                            const T *ny=snx+h;
                            T f[3],an=0,af=0,nf=0,ef=0;
                            #pragma unroll
                            for(int c=0;c<3;c++) {
                                f[c]=fma(-w,fx[k][c],q[h+c]);
                                an=fma(a[k][c],ny[c],an);
                                af=fma(a[k][c],f[c],af);
                                nf=fma(ny[c],f[c],nf);
                                ef=fma(u[c],f[c],ef);
                            }
                            // Factor the two unit-direction products before the
                            // component loop. The displacement u is unnormalized.
                            const T ea=tn*inv2, product=ea*ef, mixed=ea*dn;
                            const T radial=inv2*fma(dn,fma(T(-10),product,af),an*ef);
                            const T normal=T(2)*nf;
                            #pragma unroll
                            for(int c=0;c<3;c++) {
                                const T v=fma(T(3),fma(u[c],radial,fma(ny[c],product,f[c]*mixed)),
                                              a[k][c]*normal);
                                const int j=3*(count-1)+c;
                                sum[k][j]=fma(inv2*inv,v,sum[k][j]);
                            }
                        }
                        #pragma unroll
                        for(int c=0;c<3;c++) {
                            int lout=c;
                            if constexpr(op&1) {
                                sum[k][lout]=fma(T(.5)*inv,fma(h3,u[c],q[h+c]),sum[k][lout]);
                                lout+=3;
                            }
                            if constexpr(op&2) {
                                sum[k][lout]=fma(h5*dn,u[c],sum[k][lout]);
                                lout+=3;
                            }
                            if constexpr(op&4) sum[k][lout]=fma(-h5*tn,u[c],sum[k][lout]);
                        }
                    }
                }
                #pragma unroll
                for(int k=0;k<width;k++)
                    for(int c=0;c<3*count;c++) s[k][c].finish(sum[k][c]);
            }
            #pragma unroll
            for(int k=0;k<width;k++) {
                #pragma unroll
                for(int c=0;c<3*count;c++) {
                    T v=s[k][c].sum;
                    for(int d=lanes/2;d;d/=2) v+=__shfl_down_sync(half,v,d,lanes);
                    if(!lane && base+k<unsigned(r.count))
                        out[3*(size_t(r.target)+base+k+(c/3)*m)+c%3]=v;
                }
            }
        }
    }
}

template<class T> cudaError_t stokes_mid(const lp16_cuda_mid_plan* plan,int mask,int pairs,
        const T *sx,const T *snx,const T *axes,const T *sw,const T *interp,const T *tx,
        const int *ids,const T *tnx,const T *density,T *q,T *out,cudaStream_t stream,const T *sigma_x=nullptr)
{
    constexpr int max_mask=std::is_same_v<T,double> ? 15 : 7;
    if(!plan || mask<1 || mask>max_mask || pairs<0 || (sigma_x && !(mask&8))) return cudaErrorInvalidValue;
    if(!pairs) return cudaSuccess;
    if(!plan->patches || !sx || !sw || !interp || !tx || !density || !q || !out ||
       ((mask&10) && !snx) || ((mask&12) && (!ids || !tnx)) ||
       (std::is_same_v<T,float> && !axes)) return cudaErrorInvalidValue;
    stokes_interpolate<<<plan->patches,threads,0,stream>>>(plan->regions,plan->rules,interp,sw,density,q);
    auto err=cudaGetLastError();
    if(err!=cudaSuccess) return err;
#define LP16_STOKES_CASE(bits) case bits: \
    stokes_direct<bits><<<plan->patches,threads,0,stream>>>(plan->regions,pairs,sx,snx,axes,tx,q,ids,tnx,sw,sigma_x,out); break
    switch(mask) {
        LP16_STOKES_CASE(1); LP16_STOKES_CASE(2); LP16_STOKES_CASE(3);
        LP16_STOKES_CASE(4); LP16_STOKES_CASE(5); LP16_STOKES_CASE(6); LP16_STOKES_CASE(7);
    }
    if constexpr(std::is_same_v<T,double>) {
        switch(mask) {
            LP16_STOKES_CASE(8); LP16_STOKES_CASE(9); LP16_STOKES_CASE(10); LP16_STOKES_CASE(11);
            LP16_STOKES_CASE(12); LP16_STOKES_CASE(13); LP16_STOKES_CASE(14); LP16_STOKES_CASE(15);
        }
    }
#undef LP16_STOKES_CASE
    return cudaGetLastError();
}
}
extern "C" cudaError_t lp16_cuda_stokes_mid_r64(const lp16_cuda_mid_plan *plan,int mask,int pairs,
    const double *sx,const double *snx,const double *axes,const double *sw,const double *interp,const double *tx,
    const int *ids,const double *tnx,const double *density,double *q,double *out,cudaStream_t stream) {
    return stokes_mid(plan,mask,pairs,sx,snx,axes,sw,interp,tx,ids,tnx,density,q,out,stream);
}
extern "C" cudaError_t lp16_cuda_stokes_mid_shifted_r64(const lp16_cuda_mid_plan *plan,int mask,int pairs,
    const double *sx,const double *snx,const double *axes,const double *sw,const double *interp,const double *tx,
    const int *ids,const double *tnx,const double *density,const double *sigma_x,
    double *q,double *out,cudaStream_t stream) {
    if(!sigma_x) return cudaErrorInvalidValue;
    return stokes_mid(plan,mask,pairs,sx,snx,axes,sw,interp,tx,ids,tnx,density,q,out,stream,sigma_x);
}
extern "C" cudaError_t lp16_cuda_stokes_mid_r32(const lp16_cuda_mid_plan *plan,int mask,int pairs,
    const float *sx,const float *snx,const float *axes,const float *sw,const float *interp,const float *tx,
    const int *ids,const float *tnx,const float *density,float *q,float *out,cudaStream_t stream) {
    return stokes_mid(plan,mask,pairs,sx,snx,axes,sw,interp,tx,ids,tnx,density,q,out,stream);
}
