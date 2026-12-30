// Steps 1 and 2 at order 16, as linux_cuda/vr16.cuh and vr16_mapped.cuh: the finer nodes of a patch, and the first of its
// levels that is far enough from each target. Then the lists by patch that the kernels of the next steps take.
// Metal has no double. A value is two floats, high then low, about 48 bits, and a target's position three.
#include <metal_stdlib>
using namespace metal;

constant int vr = 136, levels = 4;

struct Pair {
    float h, l;
};

static inline Pair quick(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair operator+(Pair a, Pair b)
{
    const float s = a.h + b.h, v = s - a.h;
    return quick(s, (a.h - (s - v)) + (b.h - v) + (a.l + b.l));
}

static inline Pair operator*(Pair a, Pair b)
{
    const float p = a.h * b.h;
    return quick(p, fma(a.h, b.h, -p) + fma(a.h, b.l, a.l * b.h));
}

static inline Pair operator-(Pair a, Pair b)
{
    return a + Pair{-b.h, -b.l};
}

static inline Pair root(Pair a)
{
    const float x = rsqrt(a.h), y = a.h * x;
    return quick(y, (a - Pair{y, 0} * Pair{y, 0}).h * (0.5f * x));
}

static inline Pair reciprocal(Pair a)
{
    const float x = 1 / a.h;
    return quick(x, (Pair{1, 0} - Pair{x, 0} * a).h * x);
}

static inline Pair load(float2 v)
{
    return Pair{v.x, v.y};
}

static inline float2 store(Pair v)
{
    return float2(v.h, v.l);
}

// The levels: nodes, the balls of each, and the kernel's first level, as group has it, and its last.
struct Rule {
    int nodes[levels], groups[levels];
    int first, last, ikernel;
};

// Step 1: x(3,R), nx(3,R) and w(R) of a patch, from the positions sx and the tangents du and dv at its 136 nodes, by
// p(nodes(l),136), one level after another. The normals are unit ones, and w has the Jacobian.
kernel void upsample16(const device float2 *sx [[buffer(0)]], const device float2 *du [[buffer(1)]],
                       const device float2 *dv [[buffer(2)]], const device float2 *p [[buffer(3)]],
                       const device float2 *weight [[buffer(4)]], device float2 *x [[buffer(5)]],
                       device float2 *nx [[buffer(6)]], device float2 *w [[buffer(7)]], constant int *nodes [[buffer(8)]],
                       const device int *offsets [[buffer(9)]], threadgroup float2 *source [[threadgroup(0)]], uint patch [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]])
{
    for (int i = int(lane); i < 3 * vr; i += int(threads)) {
        const int from = 3 * vr * int(patch) + i, c = i % 3, k = i / 3;
        source[9 * k + c] = sx[from];
        source[9 * k + 3 + c] = du[from];
        source[9 * k + 6 + c] = dv[from];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int before = 0;
    for (int level = 0; level < levels; before += nodes[level++]) {
        const int start = offsets[levels * patch + level];
        if (start < 0) continue;
        for (int row = int(lane); row < nodes[level]; row += int(threads)) {
            const device float2 *a = p + vr * before + row;
            Pair geo[9];
            for (int c = 0; c < 9; ++c) geo[c] = Pair{0, 0};
            for (int k = 0; k < vr; ++k) {
                const Pair value = load(a[nodes[level] * k]);
                for (int c = 0; c < 9; ++c) geo[c] = geo[c] + value * load(source[9 * k + c]);
            }
            const thread Pair *u = geo + 3, *v = geo + 6;
            Pair n[3], square = Pair{0, 0};
            for (int c = 0; c < 3; ++c) {
                n[c] = u[(c + 1) % 3] * v[(c + 2) % 3] - u[(c + 2) % 3] * v[(c + 1) % 3];
                square = square + n[c] * n[c];
            }
            const Pair jacobian = root(square), inverse = reciprocal(jacobian);
            const int at = start + row;
            for (int c = 0; c < 3; ++c) {
                x[3 * at + c] = store(geo[c]);
                nx[3 * at + c] = store(n[c] * inverse);
            }
            w[at] = store(jacobian * load(weight[before + row]));
        }
    }
}

static inline float3 point(const device float2 *x, int i)
{
    return float3(x[3 * i].x, x[3 * i + 1].x, x[3 * i + 2].x);
}

// Step 2, by the high floats. Each level has a few subregions, with one ball each. A target takes the first level whose
// balls all exclude it: group is 3 near the patch, 4 on it, and level l is l + first - 1. counts has the targets of
// the four levels, then those near and on the patch.
kernel void route16(const device float2 *x [[buffer(0)]], const device int *start [[buffer(1)]],
                    const device float2 *tx [[buffer(2)]], const device int *self [[buffer(3)]],
                    device int *group [[buffer(4)]], device atomic_int *counts [[buffer(5)]],
                    constant Rule &rule [[buffer(6)]], constant char4 *cells [[buffer(7)]],
                    uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]])
{
    threadgroup float4 ball[44];
    const float3 a = point(x, 3 * patch), b = point(x, 3 * patch + 1), d = point(x, 3 * patch + 2);
    const float area = 0.5f * length(cross(b - a, d - a));
    const bool stokes3 = rule.ikernel >= 10 && rule.ikernel <= 12;
    if (lane == 0) {
        const float3 c = (a + b + d) / 3.0f, z[3] = {a - c, b - c, d - c};
        const float factor = rule.ikernel == 1 ? 1.4f : stokes3 ? 1.5f : 1.35f;
        float r2 = area;
        for (int k = 0; k < 3; ++k) {
            r2 = max(r2, length_squared(z[k]));
            const float3 h = (5.0f / 12.0f) * z[k];
            const float inner = max(max(area / 6.0f, length_squared(z[k] - h)),
                max(length_squared(h + 0.5f * z[(k + 1) % 3]), length_squared(h + 0.5f * z[(k + 2) % 3])));
            ball[k + 1] = float4(c + h, factor * factor * inner);
        }
        ball[0] = float4(c, 1.4f * 1.4f * r2);
    }
    if (rule.last > 2 && lane < 40) {
        const char4 t = cells[lane];
        const float3 u = (b - a) / 16.0f, v = (d - a) / 16.0f;
        const float3 h = (u + v) / (t.w ? 2.0f : 3.0f);
        const float r2 = max(max(area / 256.0f, length_squared(h)),
                             max(length_squared(u - h), length_squared(v - h)));
        const float scale = (stokes3 && lane < 10 ? 1.35f : 1.4f) * t.z;
        ball[lane + 4] = float4(a + float(t.x)*u + float(t.y)*v + float(t.z)*h, scale*scale*r2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = start[patch] + int(lane); j < start[patch + 1]; j += int(threads)) {
        int level = self[j] ? levels : 0;
        for (int k = 0; level < rule.last; ++level) {
            const int end = k + rule.groups[level];
            bool outside = true;
            for (; k < end; ++k) outside = outside && length_squared(point(tx, j) - ball[k].xyz) >= ball[k].w;
            if (outside) break;
        }
        if (level == rule.last) level = levels;
        group[j] = level < levels ? level + rule.first : self[j] ? 4 : 3;
        atomic_fetch_add_explicit(counts + 5 * patch + level, 1, memory_order_relaxed);
    }
}

// The targets of each patch and level, then those near and on the patch, in their order, from at(5,patches) on: their
// numbers and positions, which go to the first of the two lists for the levels and to the second for the rest.
kernel void lists16(const device int *start [[buffer(0)]], const device int *group [[buffer(1)]],
                    const device int *at [[buffer(2)]], const device float2 *tx [[buffer(3)]],
                    const device float *low [[buffer(4)]], const device int *self [[buffer(5)]],
                    device int *mid [[buffer(6)]], device float2 *mid_tx [[buffer(7)]],
                    device int *near [[buffer(8)]], device float2 *near_tx [[buffer(9)]],
                    device float *near_low [[buffer(10)]], device int *near_self [[buffer(11)]],
                    constant Rule &rule [[buffer(12)]], uint patch [[thread_position_in_grid]])
{
    int next[5];
    for (int l = 0; l < 5; ++l) next[l] = at[5 * patch + l];
    for (int j = start[patch]; j < start[patch + 1]; ++j) {
        const bool close = group[j] >= 3;
        const int i = next[close ? 4 : group[j] - rule.first]++;
        (close ? near : mid)[i] = j;
        for (int c = 0; c < 3; ++c) (close ? near_tx : mid_tx)[3 * i + c] = tx[3 * j + c];
        if (!close) continue;
        for (int c = 0; c < 3; ++c) near_low[3 * i + c] = low[3 * j + c];
        near_self[i] = self[j];
    }
}

// For step 6: whether a target takes 2 pi. One on a patch is on one of its pieces, where omega is near -2 pi, and near 0 on
// the others.
kernel void self16(const device int *ids [[buffer(0)]], const device int *self [[buffer(1)]],
                   const device float2 *omega [[buffer(2)]], device int *near_self [[buffer(3)]],
                   uint i [[thread_position_in_grid]])
{
    near_self[i] = self[ids[i]] && (near_self[i] || omega[i].x < -M_PI_F);
}

// pot(nout,ids(i)) += values(nout,i). A target is at most once in a list.
kernel void add16(const device int *ids [[buffer(0)]], const device float2 *values [[buffer(1)]],
                  device float2 *pot [[buffer(2)]], constant int &nout [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    for (int c = 0; c < nout; ++c) {
        device float2 &sum = pot[nout * ids[i] + c];
        sum = store(load(sum) + load(values[nout * int(i) + c]));
    }
}
