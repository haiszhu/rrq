// ---- Frames and classes. ----

struct Point {
    float3 hi, lo;
};

// t - c in two floats.
inline Point difference(float3 t, float3 t_lo, float3 c, float3 c_lo)
{
#pragma METAL fp contract(off)
    const float3 s = t - c, b = s - t, e = ((t - (s - b)) - (c + b)) + (t_lo - c_lo);
    Point d;
    d.hi = s + e;
    d.lo = e - (d.hi - s);
    return d;
}

// Whether a target is in the patch's ball, as FP64 has it: the caller's sum is
// over the others.
inline bool in_ball(device const Patch &p, float3 t, float3 t_lo)
{
#pragma METAL fp contract(off)
    const Point d = difference(t, t_lo, load(p.ball), load(p.ball_lo));
    const float3 q = d.hi * d.hi;
    const float s = q.x + q.y + q.z - p.ball_r2;
    if (abs(s) > 1e-5f * p.ball_r2) return s < 0;
    const float3 r = fma(d.hi, d.hi, -q) + 2 * (d.hi * d.lo);
    const float s1 = q.x + q.y, b1 = s1 - q.x, s2 = s1 + q.z, b2 = s2 - s1;
    return (s2 - p.ball_r2) + (((q.x - (s1 - b1)) + (q.y - b1)) + ((s1 - (s2 - b2)) + (q.z - b2)) +
                               (r.x + r.y + r.z) - p.ball_r2_lo) < 0;
}

// m (x - c) in two floats.
inline Point to_local(device const Patch &p, float3 t, float3 t_lo)
{
#pragma METAL fp contract(off)
    const Point y = difference(t, t_lo, load(p.c), load(p.c_lo));
    const float3 d = y.hi, e = y.lo;
    Point x;
    for (int a = 0; a < 3; ++a) {
        const float3 m = load(p.m[a]), q = m * d, r = fma(m, d, -q) + (m * e + load(p.m_lo[a]) * d);
        const float s1 = q.x + q.y, b1 = s1 - q.x, s2 = s1 + q.z, b2 = s2 - s1;
        const float w = ((q.x - (s1 - b1)) + (q.y - b1)) + ((s1 - (s2 - b2)) + (q.z - b2)) + (r.x + r.y + r.z);
        x.hi[a] = s2 + w;
        x.lo[a] = w - (x.hi[a] - s2);
    }
    return x;
}

// The nodes of edge e less the target, r = y - x, and r2 = R^2.
inline void edge_nodes(device const Patch &p, int e, Point x, thread float3 *r, thread float *r2)
{
    for (int i = 0; i < 8; ++i) {
        r[i] = (load(p.y[8 * e + i]) - x.hi) + (load(p.y_lo[8 * e + i]) - x.lo);
        r2[i] = dot(r[i], r[i]);
    }
}

// A local vector in global axes, with the layer's power of alpha: the DLP and
// SLPn have none, the SLP 1/alpha and DLPn alpha, which m holds.
inline float3 to_global(device const Patch &p, float3 v)
{
    v = load(p.m[0]) * v.x + load(p.m[1]) * v.y + load(p.m[2]) * v.z;
    return LAYER == DLPN ? v : LAYER == SLP ? v / (p.alpha * p.alpha) : v / p.alpha;
}
// A global vector in local axes.
inline float3 to_axes(device const Patch &p, float3 v)
{
    return float3(dot(load(p.m[0]), v), dot(load(p.m[1]), v), dot(load(p.m[2]), v)) / p.alpha;
}

// The rule for a target, 0 to 5, or 6 for a close one, from the sum of its
// distances to the ends of an edge by the edge, the least of the three. The
// cuts are the ratios at the limits. A target over the triangle sees all of a
// rule's nodes at its height and takes the cuts over. For the DLP one beside
// it on the surface, continued by a quadratic, takes the cuts surface: there
// r.n = O(r^2) weakens the kernel.
inline int classify(device const Patch &p, constant Tables &t, float3 x)
{
    const float3 r(distance(x, load(p.corner[0])), distance(x, load(p.corner[1])), distance(x, load(p.corner[2])));
    const float ratio = min3((r.x + r.y) * p.chord[0], (r.y + r.z) * p.chord[1], (r.z + r.x) * p.chord[2]);
    float3 l;
    for (int e = 0; e < 3; ++e)
        l[e] = p.inward[e][0] * (x.x - p.corner[e][0]) + p.inward[e][1] * (x.y - p.corner[e][1]);
    constant float *cut = t.cut;
    if (LAYER == DLP) {
        const float height = x.z - p.corner[0][2] - (p.bend[0] * l.y * l.z + p.bend[1] * l.z * l.x + p.bend[2] * l.x * l.y);
        if (abs(height) <= p.bend[3] * (ratio - 1) * (ratio - 1)) cut = t.surface;
    }
    if (all(l >= 0)) cut = t.over;
    int rule = 0;
    for (int q = 0; q < 6; ++q) rule += ratio < cut[q];
    return rule;
}

// The targets of each patch by class: 0 to 5 the mid rules, 6 near and 7 self.
// The first pass counts them, the second one lists them from start on.
template <bool fill>
inline void route(uint q, device const Patch *patches, device const packed_float3 *x, device const packed_float3 *x_lo,
                  device const float4 *balls, constant Tables &t, constant Call &call, device const int2 *self,
                  device int *counts, device int2 *pairs)
{
    device const Patch &p = patches[q];
    const int first = self[q].x, last = first + self[q].y;
    const float3 center = load(p.ball);
    const float radius = sqrt(p.ball_r2);
    int n[8];
    for (int c = 0; c < 8; ++c) n[c] = fill ? counts[8 * q + c] : 0;
    for (int b = 0; b < call.blocks; ++b) {
        const float4 ball = balls[b];
        if (distance(ball.xyz, center) > radius + ball.w) continue;
        const int end = min((b + 1) * BLOCK, call.targets);
        for (int j = b * BLOCK; j < end; ++j) {
            if (j >= first && j < last) continue;
            if (!in_ball(p, x[j], x_lo[j])) continue;
            const int c = classify(p, t, to_local(p, x[j], x_lo[j]).hi);
            if (fill) pairs[n[c]] = int2(q, j);
            ++n[c];
        }
    }
    for (int j = first; j < last; ++j) {
        if (fill) pairs[n[7]] = int2(q, j);
        ++n[7];
    }
    if (!fill) for (int c = 0; c < 8; ++c) counts[8 * q + c] = n[c];
}
#define ROUTE(name, fill)                                                                                              \
    kernel void name(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],           \
                     device const packed_float3 *x_lo [[buffer(2)]], device const float4 *balls [[buffer(3)]],         \
                     constant Tables &t [[buffer(4)]], constant Call &call [[buffer(5)]],                              \
                     device const int2 *self [[buffer(6)]], device int *counts [[buffer(7)]],                          \
                     device int2 *pairs [[buffer(8)]], uint q [[thread_position_in_grid]])                             \
    {                                                                                                                  \
        route<fill>(q, patches, x, x_lo, balls, t, call, self, counts, pairs);                                         \
    }
ROUTE(route_count, false)
ROUTE(route_fill, true)

// ---- The finer nodes. ----

// What the interpolation takes from a node: the position with a scalar density,
// then the normal times the Jacobian and the imaginary part for a double
// layer, then a vector density. A single layer's density has the Jacobian.
inline void nodal(device const Patch &p, int j, device const float *s, thread float4 *v)
{
    const float jacobian = p.jacobian[j], scale = DOUBLE ? 1 : jacobian;
    const float3 n = jacobian * load(p.n[j]);
    v[0] = float4(load(p.x[j]), EQUATION == STOKES ? 0 : scale * s[IN * j]);
    if (EQUATION == STOKES) {
        const float3 f = to_axes(p, load(s + IN * j));
        v[1 % PARTS] = float4(DOUBLE ? n : jacobian * f, 0);
        if (DOUBLE) v[2 % PARTS] = float4(f, 0);
    } else if (PARTS > 1) v[1 % PARTS] = float4(DOUBLE ? n : 0, EQUATION == HELMHOLTZ ? scale * s[IN * j + IN - 1] : 0);
}
// The rule's weight w on what the interpolation gives at one of its nodes.
inline void weigh(thread float4 *v, float w)
{
    if (!DOUBLE && EQUATION != STOKES) v[0].w *= w;
    if (PARTS > 1) v[1 % PARTS] *= DOUBLE ? float4(w, w, w, 1) : w;
}

#if SEPARATE
// Step 1, for all patches: the nodes of the six rules with the density on them, at(PARTS,654,P).
kernel void interpolate8(device const Patch *patches [[buffer(0)]], device const float *interp [[buffer(1)]],
                         device const float *weight [[buffer(2)]], device const float *sigma [[buffer(3)]],
                         device float4 *at [[buffer(4)]], threadgroup float4 *source [[threadgroup(0)]],
                         uint patch [[threadgroup_position_in_grid]], uint id [[thread_position_in_threadgroup]],
                         uint threads [[threads_per_threadgroup]])
{
    for (int j = id; j < NV; j += threads) {
        float4 v[PARTS];
        nodal(patches[patch], j, sigma + IN * NV * patch, v);
        for (int c = 0; c < PARTS; ++c) source[PARTS * j + c] = v[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < NMID; i += threads) {
        float4 v[PARTS];
        for (int c = 0; c < PARTS; ++c) v[c] = i < NV ? source[PARTS * (i % NV) + c] : 0; // the patch's own nodes
        if (i >= NV)
            for (int j = 0; j < NV; ++j)
                for (int c = 0; c < PARTS; ++c) v[c] += interp[NV * i + j] * source[PARTS * j + c];
        weigh(v, weight[i]);
        for (int c = 0; c < PARTS; ++c) at[PARTS * (NMID * patch + i) + c] = v[c];
    }
}

// Step 2, for all patches, a thread a target: its group. -3 to 2 are the six rules, the finest last, 3 is near and 4 on the patch.
kernel void route8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                   device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                   device const int *self [[buffer(4)]], constant Tables &t [[buffer(5)]], device int *group [[buffer(6)]],
                   uint id [[thread_position_in_grid]])
{
    device const Patch &p = patches[pairs[id].x];
    group[id] = self[id] ? 4 : classify(p, t, to_local(p, x[id], x_lo[id]).hi) - 3;
}
#endif
