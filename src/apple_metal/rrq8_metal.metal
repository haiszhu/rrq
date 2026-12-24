// Order 8 of the local Laplace, Helmholtz and Stokes DLP, SLP, SLPn and DLPn in
// FP32, for rrq8_metal.m. EQUATION is 0, 1 or 2 and LAYER 0 to 3 in these orders.
//
// Everything of a patch is in its local frame: axes e1, e3 x e1 and e3, the
// normal of the vertex plane, origin off the patch and lengths times alpha, so
// that numbers are of order one. A position that a small distance is taken
// from has two floats, the FP64 value to about 48 bits.
//
// Harmonics B(n,m) are packed as real m = 0, then real and imaginary parts for
// m = 1..n, at n n, n n + 2 m - 1 and n n + 2 m, polar axis = coordinate 1.
// They obey, with B(n,-m) = (-1)^m conj B(n,m),
//   B(n,m)(s+t) = sum B(h,k)(s) B(n-h,m-k)(t),
//   d1 B(n,m) = B(n-1,m),  (d2 +- i d3) B(n,m) = +-B(n-1,m+-1).
//
// The fit F = sum n! grad(Im B(n,m)) a(n,m), n <= 8, has as many quaternions a
// as a patch has nodes. With r = y - x, R = |r| and the solid angle Omega,
//   -4 pi D      = Omega F0 + int (N[F0] + y'.f)/R
//    4 pi grad S = Omega f + int (N[f] - y' F0 - y' x f)/R
//    4 pi S      = Omega P0 + int (N[P0] + y'.p)/R
//   -4 pi grad D = Omega grad F0 + int (N[grad F0] - y' x grad F0)/R
//                  + int (r x (y' F0) + r (y'.f))/R^3.
// The Laplace layers and, times a phase, the Helmholtz ones are rows of these
// for each close pair. The Stokes ones are sums of them for the densities that
// a density gives, see close.
#include <metal_stdlib>
using namespace metal;

enum { LAPLACE = 0, HELMHOLTZ = 1, STOKES = 2 };
enum { DLP = 0, SLP = 1, SLPN = 2, DLPN = 3 };
enum {
    NV = 36,                                        // nodes, columns of the fit and modes
    NMID = 654,                                     // nodes of the six mid rules, the patch's own first
    NE = 24,                                        // edge nodes
    BLOCK = 36,                                     // consecutive targets in one ball
    TOP = LAYER == SLP ? 8 : 7,                     // degree of the fields at the edges
    NS = (TOP + 1) * (TOP + 1),
    DEG = LAYER == DLPN && EQUATION == LAPLACE ? 6 : TOP, // degree of the fields at the targets
    NB = (DEG + 1) * (DEG + 1),
    NM = 2 * DEG * (DEG + 1),                       // moments of 1/R
    DOUBLE = LAYER == DLP || LAYER == DLPN,         // a double layer
    VECTOR = EQUATION == STOKES || LAYER == SLPN || LAYER == DLPN,
    TRACTION = EQUATION == STOKES && (LAYER == SLPN || LAYER == DLPN),
    IN = EQUATION + 1,                              // floats of a density at a node
    OUT = (VECTOR ? 3 : 1) * (EQUATION == HELMHOLTZ ? 2 : 1), // and of a result at a target
    // The rows of a close pair: the Laplace layer's, and D for the Helmholtz DLPn.
    K = (LAYER == SLPN || LAYER == DLPN ? 3 : 1) + (LAYER == DLPN && EQUATION == HELMHOLTZ ? 1 : 0),
    NC = K * (NB + NE) + (LAYER == DLPN ? 4 * NE : 0), // coefficients of a mode
    // What the mid sums take to a rule's nodes, in float4: see nodal.
    PARTS = EQUATION == STOKES ? 2 + DOUBLE : EQUATION == HELMHOLTZ || DOUBLE ? 2 : 1,
    TERMS = 10
};

// As rrq8_metal.m has them.
struct Patch {
    float m[3][3], m_lo[3][3], c[3], c_lo[3];       // local x = m (x - c), the rows of m
    float alpha, orientation;                       // sign of the edges' winding against the normals
    float ball[3], ball_lo[3], ball_r2, ball_r2_lo; // global: its targets
    float corner[3][3], corner_lo[3][3], chord[3], inward[3][2];
    float bend[4];                                  // the surface over the vertex plane, and its tolerance
    float x[NV][3], n[NV][3], jacobian[NV];
    float y[NE][3], y_lo[NE][3], dy[NE][3];         // edges 3->1, 1->2, 2->3
    float edge[3][8][3], edge_lo[3][8][3];          // their powers of t
};
struct Tables {
    float t[8], t_lo[8], w[8], lambda[8], leg[8][8]; // Gauss-Legendre, barycentric weights, (k+1/2) P_k(t_i) w_i
    float cut[6], over[6], surface[6];              // see classify
    float ellipse[2];                               // inverse squares of the axes of the swap's ellipse
    float mode[NV][NV], to_mode[NV][NV];            // [mode][node] values, [node][mode] coefficients of a node
    float du[NV][NV], dv[NV][NV], edge[NE][NV];     // [to][from] of a patch's nodes: derivatives, values at the edges
    float power[8][8];                              // [k][node] the coefficient of t^k on an edge
    float wave[2], wave2, series[5][TERMS][2];      // wavenumber, its |k|^2 and the series of phase
    int terms;
};
struct Call {
    int targets, blocks;                            // of route
    int patches, rule, node, nodes;                 // of mid: the rule, its first node and size
    int first, base, close;                         // the first pair or patch, or the end of a rule's pairs, the
                                                    // first patch of a window, the first close pair
};

constant float FACT[9] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320};
constant float PI4 = 0.079577471545947667884f;

inline float3 load(device const float *a) { return float3(a[0], a[1], a[2]); }
inline float4 load4(constant float *a) { return float4(a[0], a[1], a[2], a[3]); }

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

// ---- Waves. ----

inline float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
inline float2 conj(float2 a) { return float2(a.x, -a.y); }
inline float2 cdiv(float2 a, float2 b) { return cmul(a, conj(b)) / dot(b, b); }

// Series in y = |k r|^2 of functions of z = k r that are even in z:
//   0 cos z,  1 sin z/z,  2 cos z + z sin z,  3 g = (sin z - z cos z)/z^3,  4 h = (3 g - sin z/z)/z^2.
// Below y = 4 their terms and the sum have the same size.
inline float2 series(constant Tables &t, int function, float y)
{
    float2 v = 0;
    for (int i = t.terms - 1; i >= 0; --i) v = v * y + float2(t.series[function][i][0], t.series[function][i][1]);
    return v;
}
// exp(ikr). The rest f of kr after n quarter turns has |f| < pi/4, where the
// polynomials have the errors of a float.
inline float2 wave(float2 k, float r)
{
    const float x = k.x * r, n = rint(x * M_2_PI_F), f = fma(n, 4.37113883e-8f, fma(n, -1.57079637f, x)), y = f * f;
    const float s = f + f * y * (-1.6666654611e-1f + y * (8.3321608736e-3f - y * 1.9515295891e-4f));
    const float c = 1 - 0.5f * y + y * y * (4.166664568e-2f + y * (-1.388731625e-3f + y * 2.443315712e-5f));
    const int turn = int(n);
    const float2 e = (turn & 2 ? -1 : 1) * (turn & 1 ? float2(-s, c) : float2(c, s));
    return k.y == 0 ? e : exp(-k.y * r) * e;
}
struct Phase {
    float2 c, s, f, g, h;                           // functions 0 to 4
};
inline Phase phase(constant Tables &t, float2 k, float y)
{
    Phase p;
    if (y < 4) {
        p.c = LAYER == SLP || LAYER == DLPN ? series(t, 0, y) : 0;
        p.s = LAYER == SLP ? series(t, 1, y) : 0;
        p.f = LAYER != SLP ? series(t, 2, y) : 0;
        p.g = LAYER != SLP ? series(t, 3, y) : 0;
        p.h = LAYER == DLPN ? series(t, 4, y) : 0;
        return p;
    }
    const float2 z = k * sqrt(y / dot(k, k)), z2 = cmul(z, z);
    float c;
    const float s = sincos(z.x, c), e = exp(z.y), up = 0.5f * (e + 1 / e), down = 0.5f * (e - 1 / e);
    const float2 sine(s * up, c * down);
    p.c = float2(c * up, -s * down);
    p.s = cdiv(sine, z);
    p.f = p.c + cmul(z, sine);
    p.g = cdiv(p.s - p.c, z2);
    p.h = cdiv(3 * p.g - p.s, z2);
    return p;
}

// ---- The mid rules. ----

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

// The sum so far of a target at x with the normal a, real and imaginary.
struct Sum {
    float3 re, im;
};
inline void add_laplace(thread Sum &u, float3 d, float s, threadgroup const float4 *v)
{
    const float w = v[0].w * sqrt(s);
    if (LAYER == SLP) u.re.x += w;
    else if (LAYER == SLPN) u.re -= (w * s) * d;
    else {
        const float3 n = v[1 % PARTS].xyz;
        const float dn = dot(d, n);
        if (LAYER == DLP) u.re.x += w * s * dn;
        else u.re += (w * s) * (n - (3 * s * dn) * d);
    }
}
inline void add_helmholtz(thread Sum &u, float3 d, float s, threadgroup const float4 *v, float2 k)
{
    const float i1 = sqrt(s), r = dot(d, d) * i1, i3 = i1 * s;
    const float2 e = cmul(wave(k, r), float2(v[0].w, v[1 % PARTS].w)), z = k * r;
    if (LAYER == SLP) { u.re.x += i1 * e.x; u.im.x += i1 * e.y; return; }
    const float2 f = i3 * cmul(e, float2(1 + z.y, -z.x)); // e (1-iz)/r^3
    if (LAYER == SLPN) { u.re -= f.x * d; u.im -= f.y * d; return; }
    const float3 n = v[1 % PARTS].xyz;
    const float dn = dot(d, n);
    if (LAYER == DLP) { u.re.x += dn * f.x; u.im.x += dn * f.y; return; }
    const float2 g = 3 * f - i3 * cmul(e, cmul(z, z));
    u.re += f.x * n - (s * dn * g.x) * d;
    u.im += f.y * n - (s * dn * g.y) * d;
}
inline void add_stokes(thread Sum &u, float3 d, float s, threadgroup const float4 *v, float3 a)
{
    const float3 p = v[1 % PARTS].xyz, f = v[2 % PARTS].xyz;
    const float i1 = sqrt(s), i3 = i1 * s, i5 = i3 * s, dp = dot(d, p);
    if (LAYER == SLP) u.re += i1 * p + (i3 * dp) * d;
    else if (LAYER == SLPN) u.re -= (3 * i5 * dp * dot(d, a)) * d;
    else {
        const float df = dot(d, f);
        if (LAYER == DLP) { u.re += (3 * i5 * dp * df) * d; return; }
        const float da = dot(d, a);
        u.re += (2 * i3 * dot(p, f)) * a + (3 * i5 * da) * (df * p + dp * f) +
                (i5 * (3 * df * dot(a, p) + 3 * dp * dot(a, f) - 30 * s * da * dp * df)) * d;
    }
}

// The sums at the targets of a rule or their part of the close pairs.
inline void put(device const Patch &p, Sum u, device float *out)
{
    if (!VECTOR) {
        const float scale = LAYER == SLP ? 1 / p.alpha : 1;
        out[0] = scale * u.re.x;
        if (EQUATION == HELMHOLTZ) out[1 % OUT] = scale * u.im.x;
        return;
    }
    const float3 re = to_global(p, u.re), im = EQUATION == HELMHOLTZ ? to_global(p, u.im) : 0;
    for (int k = 0; k < 3; ++k) {
        out[OUT / 3 * k % OUT] = re[k];
        if (EQUATION == HELMHOLTZ) out[(2 * k + 1) % OUT] = im[k];
    }
}

// A rule's sums at its targets, a threadgroup a patch. Only the interpolation in
// the parameter plane is stored, interp(36,654), the same for all patches. The
// group takes the patch's nodes, density and for a double layer normals to the
// rule with it, then its threads share the targets. start(8,P) has the pairs.
kernel void mid(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                device const int *start [[buffer(4)]], device const float *interp [[buffer(5)]],
                device const float *weight [[buffer(6)]], device const float *sigma [[buffer(7)]],
                device float *out [[buffer(8)]], constant Call &call [[buffer(9)]],
                device const packed_float3 *normal [[buffer(10)]], constant Tables &tables [[buffer(11)]],
                threadgroup float4 *source [[threadgroup(0)]], threadgroup float4 *at [[threadgroup(1)]],
                uint patch [[threadgroup_position_in_grid]], uint id [[thread_position_in_threadgroup]],
                uint threads [[threads_per_threadgroup]])
{
    const int first = start[8 * patch + call.rule],
              end = int(patch) + 1 < call.patches ? start[8 * patch + 8 + call.rule] : call.first;
    if (first == end) return;
    device const Patch &p = patches[patch];
    for (int j = id; j < NV; j += threads) {
        float4 v[PARTS];
        nodal(p, j, sigma + IN * NV * patch, v);
        for (int c = 0; c < PARTS; ++c) source[PARTS * j + c] = v[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < call.nodes; i += threads) {
        const float w = weight[call.node + i];
        float4 v[PARTS];
        for (int c = 0; c < PARTS; ++c) v[c] = call.rule == 0 ? source[PARTS * i + c] : 0; // the patch's own nodes
        if (call.rule > 0) {
            device const float *row = interp + NV * (call.node + i);
            for (int j = 0; j < NV; ++j)
                for (int c = 0; c < PARTS; ++c) v[c] += row[j] * source[PARTS * j + c];
        }
        if (!DOUBLE && EQUATION != STOKES) v[0].w *= w;
        if (PARTS > 1) v[1 % PARTS] *= DOUBLE ? float4(w, w, w, 1) : w;
        for (int c = 0; c < PARTS; ++c) at[PARTS * i + c] = v[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 k = float2(tables.wave[0], tables.wave[1]) / p.alpha;
    for (int q = first + int(id); q < end; q += threads) {
        const int target = pairs[q].y;
        const float3 t = to_local(p, x[target], x_lo[target]).hi;
        const float3 a = TRACTION ? to_axes(p, normal[target]) : 0;
        Sum sum = {0, 0};
        for (int i = 0; i < call.nodes; ++i) {
            threadgroup const float4 *v = at + PARTS * i;
            const float3 d = t - v[0].xyz;
            const float s = 1 / dot(d, d);
            if (EQUATION == LAPLACE) add_laplace(sum, d, s, v);
            else if (EQUATION == HELMHOLTZ) add_helmholtz(sum, d, s, v, k);
            else add_stokes(sum, d, s, v, a);
        }
        const float scale = EQUATION == STOKES && LAYER == SLP ? 0.5f * PI4 : PI4;
        sum.re *= scale;
        sum.im *= scale;
        put(p, sum, out + OUT * q);
    }
}

// ---- The fit. ----

template <int L>
inline void harmonics(float3 x, thread float *b)
{
    const float r2 = dot(x, x);
    b[0] = 1;
    b[1] = x.x;
    b[2] = -0.5f * x.y;
    b[3] = -0.5f * x.z;
    for (int l = 2; l <= L; ++l) {
        thread float *c = b + l * l, *p = b + (l - 1) * (l - 1), *q = b + (l - 2) * (l - 2);
        for (int k = 0; k < 2 * l - 3; ++k) {
            const int m = (k + 1) / 2;
            const float s = 1.f / (l * l - m * m), t = (2 * l - 1) * s;
            c[k] = t * x.x * p[k] - s * r2 * q[k];
        }
        const float re = p[2 * l - 3], im = p[2 * l - 2], s = -0.5f / l;
        c[2 * l - 3] = x.x * re;
        c[2 * l - 2] = x.x * im;
        c[2 * l - 1] = s * (x.y * re - x.z * im);
        c[2 * l] = s * (x.y * im + x.z * re);
    }
}

inline float4 mul(float4 a, float4 b)
{
    return a.x * b + a.y * float4(-b.y, b.x, -b.w, b.z) + a.z * float4(-b.z, b.w, b.x, -b.y) +
           a.w * float4(-b.w, -b.z, b.y, b.x);
}

// Column k of the factors: U above, the inverse of the pivot, L below.
inline void eliminate(int k, thread float4 *c, threadgroup float4 *a, threadgroup int *pivot)
{
    int r = k;
    float most = 0;
    for (int i = k; i < NV; ++i) {
        const float s = dot(c[i], c[i]);
        if (s > most) { most = s; r = i; }
    }
    const float4 d = c[r], inverse = float4(d.x, -d.yzw) / most;
    c[r] = c[k];
    c[k] = d;
    pivot[k] = r;
    threadgroup float4 *l = a + NV * k;
    for (int i = 0; i < k; ++i) l[i] = c[i];
    l[k] = inverse;
    for (int i = k + 1; i < NV; ++i) l[i] = mul(c[i], inverse);
}
inline void forward_step(int k, thread float4 *c, threadgroup const float4 *a, threadgroup const int *pivot)
{
    const int r = pivot[k];
    const float4 u = c[r];
    c[r] = c[k];
    c[k] = u;
    for (int i = k + 1; i < NV; ++i) c[i] -= mul(a[NV * k + i], u);
}
inline void backward(thread float4 *c, threadgroup const float4 *a)
{
    for (int k = NV - 1; k >= 0; --k) {
        const float4 u = mul(a[NV * k + k], c[k]);
        c[k] = u;
        for (int i = 0; i < k; ++i) c[i] -= mul(a[NV * k + i], u);
    }
}

// The packed fields of F = sum n! grad(Im B(n,m)) a(n,m), of degree 7.
inline void monogenic(thread const float4 *a, thread float4 *q)
{
    for (int k = 0; k < 64; ++k) q[k] = 0;
    for (int n = 1, k = 0; n <= 8; ++n) {
        const float f = FACT[n], h = 0.5f * f;
        thread float4 *p = q + (n - 1) * (n - 1);
        for (int m = 1; m <= n; ++m, ++k) {
            const float4 v = a[k], d1 = f * float4(-v.y, v.x, -v.w, v.z), d2 = h * float4(-v.z, v.w, v.x, -v.y),
                         d3 = h * float4(-v.w, -v.z, v.y, v.x);
            if (m < n) p[2 * m] += d1;
            if (m + 1 < n) { p[2 * m + 2] += d2; p[2 * m + 1] -= d3; }
            if (m > 1) { p[2 * m - 2] -= d2; p[2 * m - 3] -= d3; }
            else p[0] -= d3;
        }
    }
}

// The packed gradient, of degree 6, of the field F0 of degree 7.
inline void gradient(thread const float4 *f, thread float3 *g)
{
    for (int k = 0; k < 49; ++k) g[k] = 0;
    for (int n = 1; n <= 7; ++n) {
        thread const float4 *p = f + n * n;
        thread float3 *o = g + (n - 1) * (n - 1);
        o[0].x += p[0].x;
        if (n > 1) { o[1].y += p[0].x; o[2].z += p[0].x; }
        for (int m = 1; m <= n; ++m) {
            const float re = p[2 * m - 1].x, im = p[2 * m].x;
            const int to = m > 1 ? 2 * m - 3 : 0;
            if (m < n) { o[2 * m - 1].x += re; o[2 * m].x += im; }
            if (m + 1 < n) {
                o[2 * m + 1] += float3(0, 0.5f * re, -0.5f * im);
                o[2 * m + 2] += float3(0, 0.5f * im, 0.5f * re);
            }
            o[to] -= float3(0, 0.5f * re, 0.5f * im);
            if (m > 1) o[2 * m - 2] += float3(0, -0.5f * im, 0.5f * re);
        }
    }
}

// What a patch's edge nodes give for every density and target: the harmonics
// s, w = -y'.(y x grad) s over their degree, and the moments' integrands. The
// integral of one harmonic, I[B_k](x) for k = (l,s), is by the addition theorem
//   Omega B_k(x) + 1/l! sum_(h+d=l) int sum_(j+b=s) ((h-1)! d! W(j) T(b)/d!
//                       + h! (d-1)! S(j) (y'.(x x grad) T)(b)/d!)/R dt
// with S = B(h,.)(y), T = d! B(d,.)(x) and W = -y'.(y x grad) S. x x grad steps
// b by one at most. With the steps moved to j, d > 0 has
//   h! (alpha(j) + b/d beta(j)) T(b),  alpha = W/h + i G0,  beta = i G1,
//   G0(j) = (e- S(j+1) + e+ S(j-1))/2,  e+- = y'_2 +- i y'_3,
//   G1(j) = y'_1 S(j) + (e- S(j+1) - e+ S(j-1))/2,
// and beta = -alpha at j = h+1. T of degree d is the sum of T(b-c) T(c) over the
// three c of degree one, so I follows degree by degree, see close_rows. d = 0
// leaves W/l, which fit takes to the weights of 1/R. For each h < DEG the moments
// are alpha(0), Im beta(0), alpha(j) and beta(j) for 0 < j <= h, and alpha(h+1).
inline void edge_harmonics(float3 y, float3 d, thread float *s, thread float *w)
{
    harmonics<TOP>(y, s);
    w[0] = 0;
    for (int n = 1; n <= TOP; ++n) {
        // From L1 B(n,m) = i m B(n,m) and (L2 +- i L3) B(n,m) = i (n+-m+1) B(n,m+-1), L = x x grad.
        thread const float *b = s + n * n;
        thread float *o = w + n * n;
        const float over = -1.f / n;
        o[0] = over * (n + 1) * (d.z * b[1] - d.y * b[2]);
        for (int m = 1; m <= n; ++m) {
            const float re = b[2 * m - 1], im = b[2 * m], pr = m < n ? b[2 * m + 1] : 0, pi = m < n ? b[2 * m + 2] : 0;
            const float qr = m > 1 ? b[2 * m - 3] : b[0], qi = m > 1 ? b[2 * m - 2] : 0;
            const float up = 0.5f * over * (n + m + 1), down = 0.5f * over * (n - m + 1), c = over * m;
            o[2 * m - 1] = up * (d.z * pr - d.y * pi) - down * (d.z * qr + d.y * qi) - c * d.x * im;
            o[2 * m] = up * (d.z * pi + d.y * pr) - down * (d.z * qi - d.y * qr) + c * d.x * re;
        }
    }
}
inline void edge_moments(float3 d, thread const float *s, thread const float *w, thread float *z)
{
    const float y1 = d.x, y2 = 0.5f * d.y, y3 = 0.5f * d.z;
    for (int h = 0; h < DEG; ++h) {
        thread const float *b = s + h * h, *o = w + h * h;
        float sr[DEG + 3], si[DEG + 3];
        sr[0] = b[0];
        si[0] = sr[h + 1] = si[h + 1] = sr[h + 2] = si[h + 2] = 0;
        for (int j = 1; j <= h; ++j) { sr[j] = b[2 * j - 1]; si[j] = b[2 * j]; }
        *z++ = o[0] - 2 * (y2 * si[1] - y3 * sr[1]);
        *z++ = y1 * sr[0] + 2 * (y2 * sr[1] + y3 * si[1]);
        for (int j = 1; j <= h + 1; ++j) {
            const float ur = y2 * sr[j + 1] + y3 * si[j + 1], ui = y2 * si[j + 1] - y3 * sr[j + 1];
            const float lr = y2 * sr[j - 1] - y3 * si[j - 1], li = y2 * si[j - 1] + y3 * sr[j - 1];
            *z++ = (j > h ? 0 : o[2 * j - 1]) - (ui + li);
            *z++ = (j > h ? 0 : o[2 * j]) + (ur + lr);
            if (j > h) break;
            *z++ = li - ui - y1 * si[j];
            *z++ = y1 * sr[j] + ur - lr;
        }
    }
}
kernel void edge_tables(device const Patch *patches [[buffer(0)]], device float *values [[buffer(1)]],
                        device float *moments [[buffer(2)]], constant Call &call [[buffer(3)]],
                        uint2 q [[thread_position_in_grid]])
{
    device const Patch &p = patches[call.first + int(q.y)];
    const float3 d = load(p.dy[q.x]);
    float s[NS], w[NS], z[NM];
    edge_harmonics(load(p.y[q.x]), d, s, w);
    edge_moments(d, s, w, z);
    device float *v = values + 2 * NS * (NE * q.y + q.x), *o = moments + NM * (NE * q.y + q.x);
    for (int k = 0; k < NS; ++k) { v[2 * k] = s[k]; v[2 * k + 1] = w[k]; }
    for (int k = 0; k < NM; ++k) o[k] = z[k];
}

// Fit the 36 Koornwinder modes on one patch: a threadgroup of 72 threads, one
// for each column of the matrix and one for each mode. A mode, unlike the unit
// density of a node, is smooth, and its fit loses no digits against that of the
// density. Out go the coefficients that a target's integrals of the harmonics
// and weights of 1/R are contracted with, by coefficient, component and mode,
// and for DLPn y' F0 and y'.f by edge node. Stokes keeps the quaternions a of
// the modes as scalars, (4,36,36,P): a F0 of the density p Q, Q a quaternion, is
// that of p times Q from the right.
kernel void fit(device const Patch *patches [[buffer(0)]], device const float *values [[buffer(1)]],
                constant Tables &tables [[buffer(2)]], constant Call &call [[buffer(3)]],
                device float *coefficients [[buffer(4)]], threadgroup float4 *a [[threadgroup(0)]],
                threadgroup float *phi [[threadgroup(1)]], threadgroup int *pivot [[threadgroup(2)]],
                uint group [[threadgroup_position_in_grid]], uint thread_id [[thread_position_in_threadgroup]])
{
    device const Patch &p = patches[call.first + int(group)];
    const int id = thread_id, mode = id - NV;
    float4 c[NV];
    if (id < NV) {
        // Row id: the columns n! grad(Im B(n,m)), pure vectors, and for the SLP n! Im B(n,m).
        float b[NS];
        harmonics<TOP>(load(p.x[id]), b);
        for (int n = 1, k = 0; n <= 8; ++n)
            for (int m = 1; m <= n; ++m, ++k) {
                thread const float *o = b + (n - 1) * (n - 1);
                const float f = FACT[n], h = 0.5f * f, im0 = m < n ? o[2 * m] : 0;
                const float imp = m + 1 < n ? o[2 * m + 2] : 0, rep = m + 1 < n ? o[2 * m + 1] : 0;
                const float imm = m > 1 ? o[2 * m - 2] : 0, rem = m > 1 ? o[2 * m - 3] : o[0];
                a[NV * k + id] = float4(0, f * im0, h * (imp - imm), -h * (rep + rem));
                if (LAYER == SLP && EQUATION != STOKES) phi[NV * k + id] = f * b[(n * n + 2 * m) % NS];
            }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < NV; ++i) {
        if (id < NV) c[i] = a[NV * id + i];
        else if (DOUBLE || EQUATION == STOKES) c[i] = float4(tables.mode[mode][i], 0, 0, 0);
        else c[i] = float4(0, (p.orientation * tables.mode[mode][i]) * load(p.n[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (id == 0) eliminate(0, c, a, pivot);
    for (int k = 0; k < NV; ++k) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (id <= k) continue;
        forward_step(k, c, a, pivot);
        if (id == k + 1 && id < NV) eliminate(id, c, a, pivot);
    }
    if (id < NV) return;
    backward(c, a);
    if (EQUATION == STOKES) {
        device float *out = coefficients + 4 * NV * (ulong(NV) * (call.first + group) + mode);
        for (int k = 0; k < NV; ++k)
            for (int j = 0; j < 4; ++j) out[4 * k + j] = c[k][j];
        return;
    }

    float4 f[NS];
    if (LAYER == SLP) {
        // The potential Phi - Psi: Psi is the fit of Phi's values at the nodes.
        float4 d[NV], psi[64];
        for (int i = 0; i < NV; ++i) {
            d[i] = 0;
            for (int k = 0; k < NV; ++k) d[i] += phi[NV * k + i] * c[k];
        }
        for (int k = 0; k < NV; ++k) forward_step(k, d, a, pivot);
        backward(d, a);
        monogenic(d, psi);
        for (int k = 0; k < NS; ++k) f[k] = k < 64 ? -psi[k % 64] : 0;
        for (int n = 1, k = 0; n <= 8; ++n)
            for (int m = 1; m <= n; ++m, ++k) f[(n * n + 2 * m) % NS] += FACT[n] * c[k];
    } else monogenic(c, f);

    // The fields u at the target: F0, P0, f, or grad F0 and F0.
    float4 u[NB];
    if (LAYER == DLPN) {
        float3 g[49];
        gradient(f, g);
        for (int k = 0; k < NB; ++k) u[k] = float4(k < 49 ? g[k % 49] : 0, f[k].x);
    } else for (int k = 0; k < NB; ++k) u[k] = LAYER == SLPN ? float4(f[k].yzw, 0) : float4(f[k].x, 0, 0, 0);
    const float scale = PI4 * (LAYER == DLP || LAYER == DLPN ? -p.orientation : LAYER == SLP ? 1 / p.alpha : 1);
    device float *out = coefficients + NC * NV * group + mode;
    for (int k = 0; k < NB; ++k)
        for (int j = 0; j < K; ++j) out[NV * (K * k + j)] = scale * u[k][j];
    for (int i = 0; i < NE; ++i) {
        device const float *v = values + 2 * NS * (NE * group + i);
        const float3 d = load(p.dy[i]);
        float4 at = 0, e = 0;
        float3 du = 0;
        for (int k = 0; k < NS; ++k) at += v[2 * k] * f[k];
        for (int k = 0; k < NB; ++k) {
            e += v[2 * k + 1] * u[k];
            if (LAYER == DLPN) du += v[2 * k] * u[k].xyz;
        }
        const float dot_f = dot(d, at.yzw);
        if (LAYER == DLP || LAYER == SLP) e.x += dot_f;
        else if (LAYER == SLPN) e.xyz -= d * at.x + cross(d, at.yzw);
        else e += float4(cross(du, d), dot_f);
        for (int j = 0; j < K; ++j) out[NV * (K * (NB + i) + j)] = scale * e[j];
        if (LAYER == DLPN) {
            const float4 h = scale * float4(d * at.x, dot_f);
            for (int j = 0; j < 4; ++j) out[NV * (K * (NB + NE) + 4 * i + j)] = h[j];
        }
    }
}

// ---- The edges seen from a target. ----

// The principal root.
inline float2 csqrt(float2 a)
{
    const float r = length(a), t = sqrt(0.5f * (r + abs(a.x)));
    if (t == 0) return 0;
    const float q = 0.5f * a.y / t;
    return a.x >= 0 ? float2(t, q) : float2(abs(q), a.y < 0 ? -t : t);
}
// The argument of a, as quarter turns and the rest: a sum of these has the
// error of its small parts only.
inline float whole_angle(float2 a, float sign, thread int &quarters)
{
    int n = 0;
    if (abs(a.y) > abs(a.x)) { n = a.y > 0 ? 1 : -1; a = a.y > 0 ? float2(a.y, -a.x) : float2(-a.y, a.x); }
    else if (a.x < 0) { n = a.y < 0 ? -2 : 2; a = -a; }
    quarters += sign < 0 ? -n : n;
    return sign * atan(a.y / a.x);
}
inline float2 upper(float2 z) { return float2(z.x, max(abs(z.y), 1e-12f)); }

// The parameter t0 of an edge next to the target.
inline float nearest(device const Patch &p, int e, Point x)
{
    device const float (*a)[3] = p.edge[e];
    const float3 c0 = load(a[0]) - x.hi;
    float t0 = 0;
    for (int it = 0; it < 3; ++it) {
        float3 v = load(a[7]), d = 0;
        for (int i = 6; i >= 0; --i) { d = d * t0 + v; v = v * t0 + (i ? load(a[i]) : c0); }
        t0 = clamp(t0 - dot(v, d) / dot(d, d), -1.5f, 1.5f);
    }
    return t0;
}
// An edge minus the target in powers of t - t0. The constant is as small as the
// distance and its rounding errors are too, so that a root t0 + z, |z| about the
// distance, has all its digits.
inline void recenter(device const Patch &p, int e, Point x, float t0, thread float3 *c)
{
#pragma METAL fp contract(off)
    device const float (*a)[3] = p.edge[e], (*a_lo)[3] = p.edge_lo[e];
    for (int i = 0; i < 8; ++i) c[i] = load(a[i]);
    float3 v = c[7], error = load(a_lo[7]);
    for (int i = 6; i >= 0; --i) {
        const float3 q = v * t0, w = q + c[i], b = w - q;
        error = error * t0 + ((fma(v, float3(t0), -q) + ((q - (w - b)) + (c[i] - b))) + load(a_lo[i]));
        v = w;
    }
    for (int k = 0; k < 7; ++k)
        for (int i = 6; i >= k; --i) c[i] = fma(float3(t0), c[i + 1], c[i]);
    c[0] = difference(v, error, x.hi, x.lo).hi;
}

// Value and derivative at z of the polynomial of degree 7.
inline void horner(thread const float3 *c, float2 z, thread float3 &pr, thread float3 &pi, thread float3 &dr,
                   thread float3 &di)
{
    pr = c[7];
    pi = dr = di = 0;
    for (int i = 6; i >= 0; --i) {
        const float3 s = dr * z.x - di * z.y + pr, v = pr * z.x - pi * z.y + c[i];
        di = dr * z.y + di * z.x + pi;
        dr = s;
        pi = pr * z.y + pi * z.x;
        pr = v;
    }
}

// The root z of R^2 with Im z > 0. A step solves the linear part of the edge
// exactly,
//   dz = -F/(G+S),  S^2 = G^2 - A F,  F = r.r,  G = r.r',  A = r'.r',
// so its error is the curvature times dz^2 however close the two conjugate
// roots are. False if the last step is not small. Then z is the first step's,
// the root of the edge's tangent, which tells whether the edge is close.
inline bool distance_root(thread const float3 *c, thread float2 &z)
{
    float2 step = 0, first = 0;
    z = 0;
    for (int it = 0; it < 5; ++it) {
        float3 pr, pi, dr, di;
        horner(c, z, pr, pi, dr, di);
        const float2 f(dot(pr, pr) - dot(pi, pi), 2 * dot(pr, pi)), g(dot(pr, dr) - dot(pi, di), dot(pr, di) + dot(pi, dr)),
            a(dot(dr, dr) - dot(di, di), 2 * dot(dr, di));
        float2 s = csqrt(cmul(g, g) - cmul(a, f));
        if (s.y < 0) s = -s;
        step = -cdiv(f, g + s);
        z = upper(z + step);
        if (it == 0) first = z;
    }
    const bool found = length(step) <= 1e-3f * z.y + 1e-6f;
    if (!found) z = first;
    return found;
}

// Weights at the nodes of one edge for a target, r = y - x and r2 = R^2: w1 of
// 1/R, with LINE line of r/R^3, and the edge's part of the solid angle. A root
// outside the ellipse leaves the plain Gauss rule. One inside takes the
// singularity swap 1/R = g/|t-z|, for whose factor 1/|t-z| the rule lambda is
// exact with degree 7.
constant bool LINE = LAYER == DLPN && EQUATION != STOKES;
struct Edge {
    float w1[8];
    float3 line[8];
    float3 root;                                    // t0 and z of the swap, or 0
    float omega;
    int quarters;                                   // to subtract from omega, times pi/2
    bool failed;                                    // the edge needs a root that was not found
};

// The angle: with the target's gauge along e3 the edge is gamma = X+iY at
// height Z, and adds
//   -int Im(gamma'/gamma) (1+Z/R) dt.
// The first part is the change of arg gamma, exact from the ends. The second
// has the poles w and conj(w) of the projected root gamma(w) = 0. With H =
// R^2/|t-z|^2, G = Z/sqrt(H) and c = G(w) it gives
//   -sum lambda (G Im(gamma'/gamma) - Im(c/(t-w))) - Im(c J),
//   J = int dt/((t-w)|t-z|),
// where c J is the change of log((P+c|t-z|)/(t-w)), P = (w-a)(t-a)+b^2 and
// z = a+ib. t and the roots here are less t0.
//
// Next to w both terms of a node are large. With gamma = (t-w) Q they are
//   G Im(Q'/Q) + Im((G-G(w))/(t-w)),
// and the divided differences of the polynomials Z and H have no difference of
// close numbers. Nor has H itself, the quotient of R^2 by (t-z)(t-conj(z)).
inline bool swapped_angle(thread const float3 *c, float2 z, float t0, thread const float *t, float2 first, float2 last,
                          thread const float *lambda, thread const float *h, thread const float *slope,
                          thread const float3 *r, thread float &omega, thread int &quarters)
{
    const float a = z.x, b = z.y;
    const float2 along = last - first;
    float2 w(a, first.y * along.x - first.x * along.y > 0 ? -b : b), step = 0;
    float3 pr, pi, dr, di;
    // On the side of the chord on which the target lies, w starts at z or conj(z).
    for (int it = 0; it < 5; ++it) {
        horner(c, w, pr, pi, dr, di);
        step = -cdiv(float2(pr.x - pi.y, pi.x + pr.y), float2(dr.x - di.y, di.x + dr.y));
        w += step;
    }
    // Right above a straight edge both sides give the same angle.
    if (abs(w.y) < 1e-12f) w.y = w.y < 0 ? -1e-12f : 1e-12f;

    float quotient[15];
    float2 hw = 0, zw = c[7].z;
    quotient[13] = quotient[14] = 0;
    for (int k = 12; k >= 0; --k) {
        float f = 0;
        for (int i = max(k - 5, 0); i <= min(k + 2, 7); ++i) f += dot(c[i], c[k + 2 - i]);
        quotient[k] = f + 2 * a * quotient[k + 1] - (a * a + b * b) * quotient[k + 2];
        hw = cmul(hw, w) + float2(quotient[k], 0);
    }
    for (int k = 6; k >= 0; --k) zw = cmul(zw, w) + float2(c[k].z, 0);
    const float2 root = csqrt(hw), cz = cdiv(zw, root);

    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        const float2 delta(t[i] - w.x, -w.y);
        const float s = sqrt(h[i]), g = r[i].z / s, d2 = dot(delta, delta);
        if (d2 > 0.1f) {
            sum -= lambda[i] * (slope[i] * g - cmul(cz, conj(delta)).y / d2);
            continue;
        }
        float2 q = 0, value = 0, dq = 0, dz = 0, p = c[7].z, dh = 0, v = quotient[12];
        for (int k = 6; k >= 0; --k) {
            q = cmul(q, w) + c[k + 1].xy;
            dq = dq * t[i] + value;
            value = value * t[i] + q;
            dz = dz * t[i] + p;
            p = cmul(p, w) + float2(c[k].z, 0);
        }
        for (int k = 11; k >= 0; --k) {
            dh = dh * t[i] + v;
            v = cmul(v, w) + float2(quotient[k], 0);
        }
        dz = (dz - cdiv(cmul(zw, dh), cmul(root, root + float2(s, 0)))) / s;
        sum -= lambda[i] * (g * cdiv(dq, value).y + dz.y);
    }

    const float s = cz.x < 0 ? -1 : 1;
    const float2 d(w.x - a, w.y);
    const float u1 = (1 + t0) + a, u2 = (1 - t0) - a, r1 = length(float2(u1, b)), r2 = length(float2(u2, b));
    const float2 p1 = -u1 * d + float2(b * b, 0) + (s * r1) * cz, p2 = u2 * d + float2(b * b, 0) + (s * r2) * cz;
    float2 turn = cmul(cmul(p1, conj(p2)), cmul(float2((t0 - 1) + w.x, w.y), float2((t0 + 1) + w.x, -w.y)));
    float theta = whole_angle(turn, s, quarters);
    turn = cmul(last, conj(first));
    theta += whole_angle(turn, 1, quarters);
    if (turn.x < 0 && (turn.y < 0) != (w.y < 0)) quarters += w.y < 0 ? -4 : 4;
    // The angle jumps by 4 pi right under an edge, where the face beyond a right
    // angle has its targets. They take the outer side whatever the rounding.
    if (turn.x < 0 && s > 0 && w.y > 0 && w.y < 1e-5f * b) quarters -= 8;
    omega += sum - theta;
    return length(step) <= 1e-3f * abs(w.y) + 1e-6f;
}

inline Edge edge_weights(device const Patch &p, constant Tables &t, int e, Point x)
{
    float3 c[8];
    const float t0 = nearest(p, e, x);
    recenter(p, e, x, t0, c);
    Edge out;
    float3 r[8];
    float r2[8], slope[8];
    for (int i = 0; i < 8; ++i) {
        r[i] = (load(p.y[8 * e + i]) - x.hi) + (load(p.y_lo[8 * e + i]) - x.lo);
        r2[i] = dot(r[i], r[i]);
        device const float *d = p.dy[8 * e + i];
        slope[i] = d[1] * r[i].x - d[0] * r[i].y;
    }
    out.omega = 0;
    out.quarters = 0;
    float2 z;
    const bool found = distance_root(c, z);
    const float a = z.x, b = z.y, whole = t0 + a;
    const bool outside = whole * whole * t.ellipse[0] + b * b * t.ellipse[1] >= 1, swap = found && !outside;
    out.failed = !found && !outside;
    out.root = swap ? float3(t0, z) : 0;
    if (!swap) {
        for (int i = 0; i < 8; ++i) {
            // (1+Z/R)/|gamma|^2, for Z < 0 without the difference.
            const float height = r[i].z, distance = sqrt(r2[i]), w = t.w[i] / distance;
            out.w1[i] = w;
            out.omega -= slope[i] * w * (height < 0 ? 1 / (distance - height)
                                                    : (distance + height) / dot(r[i].xy, r[i].xy));
            if (LINE) out.line[i] = (w / r2[i]) * r[i];
        }
        return out;
    }

    // The moments of P_k(t)/|t-z|. That d/dt (P_(k+1)-P_(k-1)) |t-z| integrates to
    // zero gives them upward in k.
    const float u1 = (1 + t0) + a, u2 = (1 - t0) - a, b2 = b * b, r1 = sqrt(u1 * u1 + b2), rr = sqrt(u2 * u2 + b2);
    const float s1 = r1 + abs(u1), s2 = rr + abs(u2), size = whole * whole + b2;
    float m[8], lambda[8], h[8], q[8], tau[8];
    m[0] = log(u1 < 0 ? s2 / s1 : u2 < 0 ? s1 / s2 : s1 * s2 / b2);
    m[1] = -4 * whole / (r1 + rr) + whole * m[0];
    m[2] = 0.75f * (rr + r1 + 3 * whole * m[1] - (size + 2.f / 3) * m[0]);
    for (int k = 1; k < 6; ++k) {
        const float middle = (k + 1) * (k + 2) / (2 * k + 3.f) + k * (k - 1) / (2 * k - 1.f) + (2 * k + 1) * size;
        const float old = k > 1 ? (k - 1) * (k - 1) / (2 * k - 1.f) * m[k - 2] : 0;
        m[k + 2] = (2 * k + 3.f) / ((k + 2) * (k + 2)) *
                   (whole * ((2 * k + 3) * m[k + 1] + (2 * k - 1) * m[k - 1]) - middle * m[k] - old);
    }
    for (int i = 0; i < 8; ++i) {
        lambda[i] = 0;
        for (int k = 0; k < 8; ++k) lambda[i] += t.leg[i][k] * m[k];
        tau[i] = (t.t[i] - t0) + t.t_lo[i];
        q[i] = (tau[i] - a) * (tau[i] - a) + b2;
        h[i] = r2[i] / q[i];
        out.w1[i] = lambda[i] / sqrt(h[i]);
        slope[i] /= dot(r[i].xy, r[i].xy);
    }
    const int from = (e + 2) % 3;
    const float3 first = (load(p.corner[from]) - x.hi) + (load(p.corner_lo[from]) - x.lo),
                 last = (load(p.corner[e]) - x.hi) + (load(p.corner_lo[e]) - x.lo);
    out.failed = !swapped_angle(c, z, t0, tau, first.xy, last.xy, lambda, h, slope, r, out.omega, out.quarters);
    if (!LINE) return out;

    // r/R^3: the nodal term and the remainder Im(k3 l_i(z) r(z)/H(z)^(3/2))/Im z,
    //   k3 = int (t-conj(z))/|t-z|^3 dt - sum lambda (t-conj(z))/|t-z|^2,
    // H = R^2/|t-z|^2 and l_i the Lagrange functions. The powers give r(z), as
    // small as the distance, to all digits.
    float2 k3(-4 * whole / ((r1 + rr) * r1 * rr),
              u1 < 0 || u2 < 0 ? -4 * whole / (r1 * rr * (u2 * r1 - u1 * rr)) : (u2 * r1 + u1 * rr) / (r1 * rr * b2));
    float2 l[8], one = 0, hz = 0;
    float3 rz, iz, dr, di;
    horner(c, z, rz, iz, dr, di);
    for (int i = 0; i < 8; ++i) {
        k3 -= (lambda[i] / q[i]) * float2(tau[i] - a, 1);
        l[i] = (t.lambda[i] / q[i]) * float2(a - tau[i], -b);
        one += l[i];
        hz += h[i] * l[i];
    }
    k3.y *= b;
    hz = cdiv(hz, one);
    const float2 f = cdiv(k3, cmul(one, cmul(hz, csqrt(hz)))) / b;
    const float3 fr = f.x * rz - f.y * iz, fi = f.x * iz + f.y * rz;
    for (int i = 0; i < 8; ++i) out.line[i] = (out.w1[i] / r2[i]) * r[i] + l[i].x * fi + l[i].y * fr;
    return out;
}

// The weights at the nodes of the three edges for a target at x, with their
// roots, and the solid angle: a node of the patch has the mean of its sides'.
// failures counts the edges inside the ellipse without a root.
inline float weights(device const Patch &p, constant Tables &tables, Point x, bool self, thread float *w1,
                     thread float3 *line, thread float3 *root, thread int &failures)
{
    float omega = 0;
    int quarters = self ? -4 : 0;
    failures = 0;
    for (int e = 0; e < 3; ++e) {
        const Edge edge = edge_weights(p, tables, e, x);
        omega += edge.omega;
        quarters += edge.quarters;
        failures += edge.failed;
        root[e] = edge.root;
        for (int i = 0; i < 8; ++i) {
            w1[8 * e + i] = edge.w1[i];
            if (LINE) line[8 * e + i] = edge.line[i];
        }
    }
    return omega - quarters * M_PI_2_F;
}

// The integrals of the harmonics of degree 1 to L, see edge_tables, from the sums
// u of the moments and the solid angle integral[0]. x has the harmonics of degree
// one: t0, tr + i ti and -(tr - i ti). a = I + alpha of degree L-1, p = a + beta
// and s = a - beta. L is a template argument because the compiler of macOS 27 can
// drop the last loop for L = 6 where the bound is a variable.
template <int L>
struct Degree {
    static inline void integrals(thread const float *u, float3 x, thread float *integral)
    {
        Degree<L - 1>::integrals(u, x, integral);
        const float3 v = x / L;
        thread const float *old = integral + (L - 1) * (L - 1);
        thread float *o = integral + L * L;
        u += 2 * L * (L - 1);
        float2 aj[L + 1], pj[L], sj[L + 1];
        aj[0] = float2(old[0] + u[0], 0);
        pj[0] = float2(aj[0].x, u[1]);
        for (int j = 1; j < L; ++j) {
            const float2 beta(u[4 * j], u[4 * j + 1]);
            aj[j] = float2(old[2 * j - 1] + u[4 * j - 2], old[2 * j] + u[4 * j - 1]);
            pj[j] = aj[j] + beta;
            sj[j] = aj[j] - beta;
        }
        aj[L] = float2(u[4 * L - 2], u[4 * L - 1]);
        sj[L] = 2 * aj[L];
        o[0] = v.x * aj[0].x - 2 * dot(sj[1], v.yz);
        for (int j = 1; j < L; ++j) {
            const float2 c = v.x * aj[j] + cmul(pj[j - 1], v.yz) +
                             float2(-dot(sj[j + 1], v.yz), sj[j + 1].x * v.z - sj[j + 1].y * v.y);
            o[2 * j - 1] = c.x;
            o[2 * j] = c.y;
        }
        const float2 c = v.x * aj[L] + cmul(pj[L - 1], v.yz);
        o[2 * L - 1] = c.x;
        o[2 * L] = c.y;
    }
};
template <>
struct Degree<0> {
    static inline void integrals(thread const float *, float3, thread float *) {}
};

#if EQUATION != 2
// ---- The matrix of the close pairs. ----

// A row of 36 floats a component for each close pair: the roots, weights and
// solid angle of the target, its integrals of the harmonics, their contraction
// with the modes' coefficients, and from the modes to the nodes. The Laplace
// rows are in global axes, the Helmholtz ones in the patch's.
kernel void close_rows(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                       device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                       device const int2 *self [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                       constant Call &call [[buffer(6)]], device const float4 *moments [[buffer(7)]],
                       device const float4 *coefficients [[buffer(8)]], device float *rows [[buffer(9)]],
                       device atomic_int *failures [[buffer(10)]], uint q [[thread_position_in_grid]])
{
    const int id = call.first + int(q), patch = pairs[id].x, target = pairs[id].y, at = patch - call.base;
    device const Patch &p = patches[patch];
    const Point t = to_local(p, x[target], x_lo[target]);
    float w1[NE];
    float3 line[LINE ? NE : 1], root[3];
    int failed;
    const float omega = weights(p, tables, t, target >= self[patch].x && target < self[patch].x + self[patch].y, w1,
                                line, root, failed);
    if (failed) atomic_fetch_add_explicit(failures, failed, memory_order_relaxed);

    // A sum is kept in a register, then stored: the arrays of a thread are in memory.
    float moment[NM], integral[NB];
    device const float4 *z = moments + NM / 4 * NE * at;
    for (int k = 0; k < NM / 4; ++k) {
        float4 v = 0;
        for (int i = 0; i < NE; ++i) v += w1[i] * z[NM / 4 * i + k];
        for (int j = 0; j < 4; ++j) moment[4 * k + j] = v[j];
    }
    integral[0] = omega;
    Degree<DEG>::integrals(moment, t.hi * float3(1, -0.5f, -0.5f), integral);

    float4 mode[K][NV / 4], node[K][NV / 4];
    device const float4 *c = coefficients + NC * NV / 4 * at, *edge = c + K * NV / 4 * NB, *l = edge + K * NV / 4 * NE;
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < NV / 4; ++j) {
            const int at = NV / 4 * k + j;
            float4 v = 0;
            for (int i = 0; i < NB; ++i) v += integral[i] * c[K * NV / 4 * i + at];
            for (int i = 0; i < NE; ++i) v += w1[i] * edge[K * NV / 4 * i + at];
            mode[k][j] = v;
        }
    if (LAYER == DLPN)
        for (int j = 0; j < NV / 4; ++j) {
            float4 v0 = 0, v1 = 0, v2 = 0;
            for (int i = 0; i < NE; ++i) {
                const float3 v = line[i % (LINE ? NE : 1)];
                device const float4 *h = l + NV * i + j;
                const float4 h0 = h[0], h1 = h[NV / 4], h2 = h[NV / 2], h3 = h[3 * NV / 4];
                v0 += v.y * h2 - v.z * h1 + v.x * h3;
                v1 += v.z * h0 - v.x * h2 + v.y * h3;
                v2 += v.x * h1 - v.y * h0 + v.z * h3;
            }
            mode[0][j] += v0;
            mode[1 % K][j] += v1;
            mode[2 % K][j] += v2;
        }
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < NV / 4; ++j) {
            float4 v = 0;
            for (int i = 0; i < NV; ++i) v += mode[k][i / 4][i % 4] * load4(tables.to_mode[i] + 4 * j);
            node[k][j] = v;
        }
    device float *row = rows + ulong(K * NV) * (id - call.close);
    for (int j = 0; j < NV; ++j) {
        if (K == 1 || EQUATION == HELMHOLTZ) {
            for (int k = 0; k < K; ++k) row[NV * k + j] = node[k][j / 4][j % 4];
            continue;
        }
        const float3 v = to_global(p, float3(node[0][j / 4][j % 4], node[1 % K][j / 4][j % 4], node[2 % K][j / 4][j % 4]));
        for (int k = 0; k < K; ++k) row[NV * k + j] = v[k];
    }
}
#endif

#if EQUATION == 0
// The rows by the density.
kernel void close(device const int2 *pairs [[buffer(0)]], device const float4 *rows [[buffer(1)]],
                  device const float4 *sigma [[buffer(2)]], device float *out [[buffer(3)]],
                  constant Call &call [[buffer(4)]], uint q [[thread_position_in_grid]])
{
    const int id = call.first + int(q);
    device const float4 *s = sigma + NV / 4 * pairs[id].x, *row = rows + ulong(K * NV / 4) * (id - call.close);
    for (int k = 0; k < K; ++k, row += NV / 4) {
        float sum = 0;
        for (int j = 0; j < NV / 4; ++j) sum += dot(row[j], s[j]);
        out[K * id + k] = sum;
    }
}
#elif EQUATION == 1
// The Laplace rows times a phase and the smooth rest of the kernel at the
// patch's nodes, by the density. With d = x - y, z = k |d|, w the weight over
// 4 pi, D and S the rows' entries and phase's functions,
//   D[k] = D f + i k^3 w (d.n) g,           grad S[k] = f grad S - i k^3 w g d,
//   S[k] = S cos z + i k w sin z/z,
//   grad D[k] = f grad D + k^2 cos z D d + i k^3 w (g n - k^2 h (d.n) d).
// All of these are even in |d| and smooth at a node.
kernel void close(device const int2 *pairs [[buffer(0)]], device const float *rows [[buffer(1)]],
                  device const float2 *sigma [[buffer(2)]], device float *out [[buffer(3)]],
                  constant Call &call [[buffer(4)]], device const Patch *patches [[buffer(5)]],
                  device const packed_float3 *x [[buffer(6)]], device const packed_float3 *x_lo [[buffer(7)]],
                  constant Tables &tables [[buffer(8)]], device const float *weight [[buffer(9)]],
                  uint q [[thread_position_in_grid]])
{
    const int id = call.first + int(q), target = pairs[id].y;
    device const Patch &p = patches[pairs[id].x];
    device const float2 *s = sigma + NV * pairs[id].x;
    device const float *row = rows + ulong(K * NV) * (id - call.close);
    const float3 t = to_local(p, x[target], x_lo[target]).hi;
    const float2 k = float2(tables.wave[0], tables.wave[1]) / p.alpha, k2 = cmul(k, k);
    const float scale = tables.wave2 / (p.alpha * p.alpha);
    Sum sum = {0, 0}, smooth = {0, 0}, last = {0, 0};
    for (int j = 0; j < NV; ++j) {
        const float3 d = t - load(p.x[j]);
        const Phase f = phase(tables, k, scale * dot(d, d));
        const float w = PI4 * weight[j] * p.jacobian[j];
        const float2 a = cmul(LAYER == SLP ? f.c : f.f, s[j]), b = w * cmul(LAYER == SLP ? f.s : f.g, s[j]);
        if (LAYER == DLP || LAYER == SLP) {
            const float2 v = (LAYER == SLP ? p.alpha : 1) * row[j] * a, r = (LAYER == DLP ? dot(d, load(p.n[j])) : 1) * b;
            sum.re.x += v.x;
            sum.im.x += v.y;
            smooth.re.x += r.x;
            smooth.im.x += r.y;
            continue;
        }
        const float3 v(row[j], row[(NV + j) % (K * NV)], row[(2 * NV + j) % (K * NV)]);
        sum.re += a.x * v;
        sum.im += a.y * v;
        const float3 n = LAYER == SLPN ? -d : load(p.n[j]);
        smooth.re += b.x * n;
        smooth.im += b.y * n;
        if (LAYER == SLPN) continue;
        const float2 c = row[(3 * NV + j) % (K * NV)] * cmul(f.c, s[j]), h = (w * dot(d, n)) * cmul(f.h, s[j]);
        last.re += c.x * d;
        last.im += c.y * d;
        smooth.re -= cmul(k2, h).x * d;
        smooth.im -= cmul(k2, h).y * d;
    }
    const float2 factor = LAYER == SLP ? float2(-k.y, k.x) : cmul(float2(-k.y, k.x), k2);
    sum.re += factor.x * smooth.re - factor.y * smooth.im + k2.x * last.re - k2.y * last.im;
    sum.im += factor.x * smooth.im + factor.y * smooth.re + k2.x * last.im + k2.y * last.re;
    put(p, sum, out + OUT * id);
}
#else
// What a density needs of a close pair: the weights of 1/R at the edge nodes,
// the solid angle and, but for the SLP, each edge's root.
enum { STORE = LAYER == SLP ? 25 : 34 };
kernel void close_rows(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                       device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                       device const int2 *self [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                       constant Call &call [[buffer(6)]], device float *rows [[buffer(9)]],
                       device atomic_int *failures [[buffer(10)]], uint q [[thread_position_in_grid]])
{
    const int id = call.first + int(q), patch = pairs[id].x, target = pairs[id].y;
    device const Patch &p = patches[patch];
    float w1[NE];
    float3 line[1], root[3];
    int failed;
    const float omega = weights(p, tables, to_local(p, x[target], x_lo[target]),
                                target >= self[patch].x && target < self[patch].x + self[patch].y, w1, line, root, failed);
    if (failed) atomic_fetch_add_explicit(failures, failed, memory_order_relaxed);
    device float *o = rows + ulong(STORE) * (id - call.close);
    for (int i = 0; i < NE; ++i) o[i] = w1[i];
    o[NE] = omega;
    if (LAYER != SLP)
        for (int e = 0; e < 3; ++e)
            for (int k = 0; k < 3; ++k) o[NE + 1 + 3 * e + k] = root[e][k];
}

// ---- The Stokes close pairs. ----
//
// With N the normal of the edges' winding, a the target's normal, grad the
// surface gradient, F_j = grad f_j, k = div N, V = r/R^3, Q = r r/R^3,
// T = r r r/R^5, C[m] the Cauchy integral of the quaternion density m, F its fit,
//   4 pi C[m] = Omega F + int [N[F0] + y'.f, N[f] - y' F0 - y' x f]/R dt,
// and for v = f and g = sum N_j F_j - (div f) N
//   W[v] = grad(N.v) + (div v - k N.v) N,
// the velocities and tractions of the density f are
//   8 pi S    = Phi4 - x_m Phi_m:  Phi_m = 4 pi grad S[f_m],  Phi4_i = 4 pi (S[f_i] + d_i S[y.f]),
//   4 pi D    = -Phi4 + x_m Phi_m + int y' x Q f dt:
//               Phi_m = 4 pi vec C[F_m],  Phi4_i = 4 pi (C_0[f_i] + C_i[sum y_j F_j]),
//   4 pi t[S] = a_m Phi_m - (a.x) Phi4 - int (y'.(N x f) Q a + (N.f) y' x Q a) dt:
//               Phi4 = 4 pi vec C[W[f]],  Phi_mi = 4 pi (C_i[y_m W[f] + s e_m + (f_m - 2 N_m s) N] + C_m[f_i N]),
//   4 pi t[D] = a_m Phi_m - 2 (a.x) Phi4 + int ((a.V) q + (a.q) V - (a.p) f - (a.f) p
//               - 2 (y'.(N x g) Q a + s y' x Q a) - 6 (T a) q) dt,  p = V x y',  q = y' x f:
//               Phi4 = 4 pi vec C[W[g]],
//               Phi_mi = 4 pi (C_i[2 y_m W[g] + 2 s e_m + (g_m - 4 N_m s) N - F_m] + C_m[g_i N - F_i]),
// with s = N.v. grad S[s] is the vector part of C[[0,s N]]. So a layer is
// sums of twelve functions Phi of the target, in the integrals of the harmonics
// and the weights of 1/R, and an integral over the edges.

enum {
    FITS = LAYER == SLP ? 4 : 7,                    // densities to fit
    // The group's float4: the twelve functions' coefficients, by harmonic and
    // edge node, the edges' densities at the nodes and as powers of t, and room
    // for the steps on the way. A step has its input and its output there.
    COEFFICIENT = 0,
    LINES = 3 * (NB + NE),
    ROOM = LINES + (LAYER == SLP ? 0 : 4 * NE),
    MOMENT = ROOM,                                  // [edge node][NM/4], when the rest is done
    INPUT = ROOM,                                   // [fit][node], then the fits' quaternions
    MODES = INPUT + NV * FITS,                      // [fit][mode]
    DENSITY = MODES + NV * FITS,                    // f, f less that of the first node, g
    POTENTIAL = INPUT + NV * FITS,                  // for the SLP, [3][node], then fits
    FIELD = LAYER == SLP ? POTENTIAL + 3 * NV : MODES // [fit][64], then for the SLP [3][81]
};

// A complex vector.
struct Complex3 {
    float3 re, im;
};
inline float2 cdot(Complex3 a, Complex3 b)
{
    return float2(dot(a.re, b.re) - dot(a.im, b.im), dot(a.re, b.im) + dot(a.im, b.re));
}
inline float2 cdot(float3 a, Complex3 b) { return float2(dot(a, b.re), dot(a, b.im)); }
inline Complex3 ccross(Complex3 a, Complex3 b)
{
    return {cross(a.re, b.re) - cross(a.im, b.im), cross(a.re, b.im) + cross(a.im, b.re)};
}
inline Complex3 cmul(float2 a, Complex3 b) { return {a.x * b.re - a.y * b.im, a.x * b.im + a.y * b.re}; }
inline Complex3 cadd(Complex3 a, Complex3 b) { return {a.re + b.re, a.im + b.im}; }
// Im(a b).
inline float3 imag_of(float2 a, Complex3 b) { return a.x * b.im + a.y * b.re; }

// N at a node, less e3: a difference of the normals has no large part.
inline float3 tilt(device const Patch &p, int j)
{
    const float3 n = p.orientation * load(p.n[j]);
    return float3(n.xy, n.z > 0 ? -dot(n.xy, n.xy) / (1 + n.z) : n.z - 1);
}
// The dual vectors of the parameters at a node: grad = A d/du + B d/dv.
inline void dual(device const Patch &p, constant Tables &t, int j, float3 n, thread float3 &a, thread float3 &b)
{
    float3 xu = 0, xv = 0;
    for (int i = 0; i < NV; ++i) { xu += t.du[j][i] * load(p.x[i]); xv += t.dv[j][i] * load(p.x[i]); }
    a = cross(xv, n);
    b = cross(n, xu);
    const float jacobian = dot(xu, a);
    a /= jacobian;
    b /= jacobian;
}
// The columns grad v_l of a density.
inline float3x3 surface_gradient(constant Tables &t, int j, threadgroup const float4 *v, float3 a, float3 b)
{
    float3 u = 0, w = 0;
    for (int i = 0; i < NV; ++i) { u += t.du[j][i] * (v[i] - v[0]).xyz; w += t.dv[j][i] * (v[i] - v[0]).xyz; }
    return float3x3(u.x * a + w.x * b, u.y * a + w.y * b, u.z * a + w.z * b);
}

// The densities to fit at the nodes and those of the edges' integrals. false
// is the first step, for the DLPn's g.
inline void surface_density(device const Patch &p, constant Tables &t, int j, bool last, threadgroup float4 *g)
{
    threadgroup const float4 *f = g + DENSITY, *df = f + NV;
    threadgroup float4 *q = g + INPUT + j, *second = g + DENSITY + 2 * NV;
    const float3 n = p.orientation * load(p.n[j]), y = load(p.x[j]), fj = f[j].xyz;
    if (LAYER == SLP) {
        for (int m = 0; m < 3; ++m) q[NV * m] = float4(0, fj[m] * n);
        q[3 * NV] = float4(0, dot(y, fj) * n);
        return;
    }
    float3 a, b;
    dual(p, t, j, n, a, b);
    const float3x3 df_j = surface_gradient(t, j, df, a, b);
    if (LAYER == DLP) {
        for (int m = 0; m < 3; ++m) {
            q[NV * m] = float4(fj[m], 0, 0, 0);
            q[NV * (3 + m)] = float4(0, df_j[m]);
        }
        q[(6 % FITS) * NV] = float4(0, df_j * y);
        return;
    }
    if (!last) {
        second[j] = float4(df_j * n - (df_j[0].x + df_j[1].y + df_j[2].z) * n, 0);
        return;
    }
    const float3 v = LAYER == DLPN ? second[j].xyz : fj;
    const float3x3 dv = LAYER == DLPN ? surface_gradient(t, j, second, a, b) : df_j;
    float3 u = 0, w = 0;
    for (int i = 0; i < NV; ++i) { const float3 c = tilt(p, i); u += t.du[j][i] * c; w += t.dv[j][i] * c; }
    const float3x3 dn(u.x * a + w.x * b, u.y * a + w.y * b, u.z * a + w.z * b);
    const float s = dot(n, v), times = LAYER == DLPN ? 2 : 1;
    const float3 W = dn * v + dv * n + (dv[0].x + dv[1].y + dv[2].z - (dn[0].x + dn[1].y + dn[2].z) * s) * n;
    q[(6 % FITS) * NV] = float4(0, W);
    for (int m = 0; m < 3; ++m) {
        float3 e = 0;
        e[m] = times * s;
        const float3 less = LAYER == DLPN ? df_j[m] : 0;
        q[NV * m] = float4(0, times * y[m] * W + e + (v[m] - 2 * times * n[m] * s) * n - less);
        q[NV * (3 + m)] = float4(0, v[m] * n - less);
    }
}
// At edge node i: f for the DLP, y'.(N x f) and N.f for t[S], f, y'.(N x g) and N.g for t[D].
inline void edge_density(device const Patch &p, constant Tables &t, int i, threadgroup float4 *g)
{
    threadgroup const float4 *f = g + DENSITY, *df = f + NV, *second = df + NV;
    float3 v = 0, u = 0, n = 0;
    for (int j = 0; j < NV; ++j) {
        const float c = t.edge[i][j];
        v += c * df[j].xyz;
        if (LAYER == DLPN) u += c * second[j].xyz;
        if (LAYER != DLP) n += c * tilt(p, j);
    }
    v += f[0].xyz;
    n = normalize(n + float3(0, 0, 1));
    if (LAYER == SLPN) u = v;
    g[LINES + 2 * i] = float4(v, dot(load(p.dy[i]), cross(n, u)));
    g[LINES + 2 * i + 1] = dot(n, u);
}

// The coefficients of the Phi from the fits' fields, at the harmonics or at an
// edge node: value has the field's, or its y' forms and N there.
inline void combine(threadgroup float4 *c, int fit, float4 value)
{
    const float3 v = value.yzw;
    if (LAYER == SLP || LAYER == DLP) {
        const int m = LAYER == SLP ? fit : fit - 3;
        if (m >= 0 && m < 3) c[m].xyz += v;
        else if (m == 3) for (int i = 0; i < 3; ++i) c[i].w += v[i];
        else c[fit].w += value.x;
        return;
    }
    if (fit < 3) c[fit].xyz += v;
    else if (fit < 6) for (int m = 0; m < 3; ++m) c[m][fit - 3] += v[m];
    else for (int i = 0; i < 3; ++i) c[i].w += v[i];
}

// The integral over an edge. r, d = y', f and the scalars tau = y'.(N x v) and
// s = N.v: the part over R^3 with one r, with two and, over R^5, with three.
inline float3 edge_integral(device const Patch &p, constant Tables &tables, int e, Point x, float3 a,
                            device const float *w1, float3 root, threadgroup const float4 *lines)
{
    float3 sum = 0;
    float3 r[8];
    float r2[8];
    threadgroup const float4 *value = lines + 16 * e, *power = lines + 2 * NE + 16 * e;
    for (int i = 0; i < 8; ++i) {
        r[i] = (load(p.y[8 * e + i]) - x.hi) + (load(p.y_lo[8 * e + i]) - x.lo);
        r2[i] = dot(r[i], r[i]);
        const float3 d = load(p.dy[8 * e + i]), f = value[2 * i].xyz;
        const float w = w1[i] / r2[i], tau = value[2 * i].w, s = value[2 * i + 1].x;
        if (LAYER == DLP) { sum += (w * dot(r[i], f)) * cross(d, r[i]); continue; }
        const float ra = dot(r[i], a);
        const float3 g = -ra * (tau * r[i] + s * cross(d, r[i]));
        if (LAYER == SLPN) { sum += w * g; continue; }
        const float3 q = cross(d, f), u = cross(r[i], d);
        sum += w * (ra * q + dot(a, q) * r[i] - dot(a, u) * f - dot(a, f) * u + 2 * g -
                    (6 * ra * dot(r[i], q) / r2[i]) * r[i]);
    }
    if (root.z == 0) return sum;
    // A target on an edge's extension has b = 0, and rho below no digit. There b
    // is at least 3e-4 of the distance to the end, which leaves the integrals'
    // first seven digits.
    const float t0 = root.x, a0 = root.y, b = max(root.z, 3e-4f * (abs(t0 + a0) - 1));

    // The remainders of the swap at z = a0 + i b: of g/|t-z|^3
    //   Im(K3 g(z))/b,  K3 = int (t-conj(z))/|t-z|^3 dt - sum lambda (t-conj(z))/|t-z|^2,
    // and of g/|t-z|^5, with K5 from the next even power,
    //   Im((K5 + Re K3/(2 b^2)) g(z) - i K3 g'(z)/(2 b))/b.
    // r(z) is as small as b. rho = r/b, H = R^2/|t-z|^2 with H(z) = -i rho.r'
    // and b H'(z) = -i (r'.r' + b rho.r'' - H)/2 keep all numbers in range.
    const float whole = t0 + a0, b2 = b * b, u1 = (1 + t0) + a0, u2 = (1 - t0) - a0, r1 = sqrt(u1 * u1 + b2),
                rr = sqrt(u2 * u2 + b2);
    const float i3 = u1 < 0 || u2 < 0 ? -4 * whole / (r1 * rr * (u2 * r1 - u1 * rr)) : (u2 * r1 + u1 * rr) / (r1 * rr * b2);
    float2 k3(-4 * whole / ((r1 + rr) * r1 * rr), i3), k5 = 0;
    if (LAYER == DLPN)
        k5 = float2(k3.x * b2 * (rr * rr + rr * r1 + r1 * r1) / (3 * r1 * r1 * rr * rr),
                    i3 * (0.5f * (b2 / (r1 * r1) + b2 / (rr * rr)) + (i3 * b2) * (i3 * b2) / 6));
    for (int i = 0; i < 8; ++i) {
        const float tau = (tables.t[i] - t0) + tables.t_lo[i] - a0, q = tau * tau + b2, w = w1[i] * sqrt(r2[i] / q) / q;
        k3 -= w * float2(tau, 1);
        k5 -= (w * (b2 / q)) * float2(tau, 1);
    }
    k3.y *= b;
    k5.y *= b;

    float3 c[8];
    recenter(p, e, x, t0, c);
    const float2 z(a0, b), at(whole, b);
    Complex3 rho, d;
    horner(c, z, rho.re, rho.im, d.re, d.im);
    rho.re /= b;
    rho.im /= b;
    float4 vr = power[14], vi = 0, gr = 0, gi = 0;
    float2 s(power[15].x, 0);
    for (int i = 6; i >= 0; --i) {
        if (LAYER == DLPN) {
            const float4 g = gr * at.x - gi * at.y + vr;
            gi = gr * at.y + gi * at.x + vi;
            gr = g;
        }
        const float4 v = vr * at.x - vi * at.y + power[2 * i];
        vi = vr * at.y + vi * at.x;
        vr = v;
        s = cmul(s, at) + float2(power[2 * i + 1].x, 0);
    }
    const Complex3 f = {vr.xyz, vi.xyz};
    const float2 tau(vr.w, vi.w), hd = cdot(rho, d), h(hd.y, -hd.x), over = cdiv(float2(1, 0), h),
        h3 = cmul(over, csqrt(over)), k = cmul(k3, h3);
    if (LAYER == DLP) return sum + b * imag_of(cmul(k, cdot(rho, f)), ccross(d, rho));
    const float2 ra = cdot(a, rho);
    const Complex3 g = cadd(cmul(tau, rho), cmul(s, ccross(d, rho)));
    sum -= (LAYER == DLPN ? 2 : 1) * b * imag_of(cmul(k, ra), g);
    if (LAYER == SLPN) return sum;

    const Complex3 q = ccross(d, f), u = ccross(rho, d);
    sum += imag_of(cmul(k, ra), q) + imag_of(cmul(k, cdot(a, q)), rho) - imag_of(cmul(k, cdot(a, u)), f) -
           imag_of(cmul(k, cdot(a, f)), u);
    // M = -6 (r.a) (r.q) r over b^3 and M' over b^2.
    Complex3 bend = {42 * c[7], 0};
    for (int i = 6; i >= 2; --i) {
        const float3 v = bend.re * z.x - bend.im * z.y + float(i * (i - 1)) * c[i];
        bend.im = bend.re * z.y + bend.im * z.x;
        bend.re = v;
    }
    const Complex3 df = {gr.xyz, gi.xyz}, dq = cadd(ccross(bend, f), ccross(d, df));
    const float2 rq = cdot(rho, q), raq = cmul(ra, rq), h5 = cmul(h3, over);
    const float2 dh = 0.5f * cmul(float2(0, -1), cdot(d, d) + b * cdot(rho, bend) - h);
    const Complex3 m = cmul(-6 * h5, cmul(raq, rho));
    Complex3 dm = cadd(cmul(cmul(cdot(a, d), rq) + b * cmul(ra, cdot(rho, dq)), rho), cmul(raq, d));
    dm = cadd(cmul(-6 * h5, dm), cmul(-2.5f * cmul(over, dh), m));
    return sum + imag_of(k5 + float2(0.5f * k3.x, 0), m) + imag_of(0.5f * float2(k3.y, -k3.x), dm);
}

// The close pairs of a density, a threadgroup a patch: its threads take the
// density through the fits to the coefficients of the Phi, then share the
// patch's targets. inverse(4,36,36,P) is the fits' and start(8,P) has the pairs.
kernel void close(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                  device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                  device const int *start [[buffer(4)]], device const float *rows [[buffer(5)]],
                  device const float4 *inverse [[buffer(6)]], device const float *sigma [[buffer(7)]],
                  device float *out [[buffer(8)]], constant Call &call [[buffer(9)]],
                  device const packed_float3 *normal [[buffer(10)]], constant Tables &tables [[buffer(11)]],
                  threadgroup float4 *g [[threadgroup(0)]], uint patch [[threadgroup_position_in_grid]],
                  uint id [[thread_position_in_threadgroup]], uint threads [[threads_per_threadgroup]])
{
    const int first = start[8 * patch + 6], end = int(patch) + 1 < call.patches ? start[8 * patch + 14] : call.first;
    if (first == end) return;
    device const Patch &p = patches[patch];
    device const float *density = sigma + 3 * NV * patch;
    device const float4 *fit = inverse + ulong(NV * NV) * patch;
#define STEP threadgroup_barrier(mem_flags::mem_threadgroup)
#define SHARE(i, count) for (int i = id; i < count; i += threads)
    SHARE(j, NV) {
        const float3 f = load(density + 3 * j);
        g[DENSITY + j] = float4(to_axes(p, f), 0);
        g[DENSITY + NV + j] = float4(to_axes(p, f - load(density)), 0);
    }
    STEP;
    if (LAYER == DLPN) {
        SHARE(j, NV) surface_density(p, tables, j, false, g);
        STEP;
    }
    SHARE(j, NV) surface_density(p, tables, j, true, g);
    if (LAYER != SLP) SHARE(i, NE) edge_density(p, tables, i, g);
    STEP;
    if (LAYER != SLP)
        SHARE(i, 2 * NE) {
            const int e = i / 16, k = i / 2 % 8;
            float4 v = 0;
            for (int j = 0; j < 8; ++j) v += tables.power[k][j] * g[LINES + 16 * e + 2 * j + i % 2];
            g[LINES + 2 * NE + i] = v;
        }
    // To the modes and to the fits' quaternions.
    SHARE(i, FITS * NV) {
        float4 v = 0;
        for (int j = 0; j < NV; ++j) v += tables.to_mode[i % NV][j] * g[INPUT + i - i % NV + j];
        g[MODES + i] = v;
    }
    STEP;
    SHARE(i, FITS * NV) {
        float4 v = 0;
        for (int m = 0; m < NV; ++m) v += mul(fit[NV * m + i % NV], g[MODES + i - i % NV + m]);
        g[INPUT + i] = v;
    }
    STEP;
    if (LAYER == SLP) {
        // The potentials are Phi - Psi: Psi is the fit of Phi's values at the nodes.
        SHARE(j, NV) {
            float b[NS];
            harmonics<TOP>(load(p.x[j]), b);
            for (int r = 0; r < 3; ++r) {
                float4 v = 0;
                for (int n = 1, k = 0; n <= 8; ++n)
                    for (int m = 1; m <= n; ++m, ++k) v += FACT[n] * b[(n * n + 2 * m) % NS] * g[INPUT + NV * r + k];
                g[FIELD + NV * r + j] = v;
            }
        }
        STEP;
        SHARE(i, 3 * NV) {
            float4 v = 0;
            for (int j = 0; j < NV; ++j) v += tables.to_mode[i % NV][j] * g[FIELD + i - i % NV + j];
            g[FIELD + 3 * NV + i] = v;
        }
        STEP;
        SHARE(i, 3 * NV) {
            float4 v = 0;
            for (int m = 0; m < NV; ++m) v += mul(fit[NV * m + i % NV], g[FIELD + 3 * NV + i - i % NV + m]);
            g[(LAYER == SLP ? POTENTIAL : 0) + i] = v;
        }
        STEP;
    }
    // The fields of the fits.
    SHARE(r, FITS) {
        float4 a[NV], f[64];
        for (int k = 0; k < NV; ++k) a[k] = g[INPUT + NV * r + k];
        monogenic(a, f);
        for (int k = 0; k < 64; ++k) g[FIELD + 64 * r + k] = f[k];
        if (LAYER != SLP || r == 3) continue;
        threadgroup float4 *o = g + FIELD + 64 * FITS + NS * r;
        for (int k = 0; k < NV; ++k) a[k] = g[POTENTIAL + NV * r + k];
        monogenic(a, f);
        for (int k = 0; k < NS; ++k) o[k] = k < 64 ? -f[k % 64] : 0;
        for (int n = 1, k = 0; n <= 8; ++n)
            for (int m = 1; m <= n; ++m, ++k) o[(n * n + 2 * m) % NS] += FACT[n] * g[INPUT + NV * r + k];
    }
    STEP;
    SHARE(k, NB) {
        threadgroup float4 *c = g + COEFFICIENT + 3 * k;
        for (int i = 0; i < 3; ++i) c[i] = 0;
        if (k < 64) for (int r = 0; r < FITS; ++r) combine(c, r, g[FIELD + 64 * r + k]);
        if (LAYER == SLP) for (int i = 0; i < 3; ++i) c[i].w += g[FIELD + 64 * FITS + NS * i + k].x;
    }
    SHARE(i, NE) {
        const float3 d = load(p.dy[i]);
        float s[NS], w[NS];
        edge_harmonics(load(p.y[i]), d, s, w);
        threadgroup float4 *c = g + COEFFICIENT + 3 * (NB + i);
        for (int j = 0; j < 3; ++j) c[j] = 0;
        for (int r = 0; r < FITS; ++r) {
            float4 at = 0, e = 0;
            for (int k = 0; k < 64; ++k) { at += s[k] * g[FIELD + 64 * r + k]; e += w[k] * g[FIELD + 64 * r + k]; }
            combine(c, r, float4(e.x + dot(d, at.yzw), e.yzw - d * at.x - cross(d, at.yzw)));
        }
        if (LAYER != SLP) continue;
        for (int j = 0; j < 3; ++j) {
            float4 at = 0;
            float e = 0;
            for (int k = 0; k < NS; ++k) {
                const float4 f = g[FIELD + 64 * FITS + NS * j + k];
                at += s[k] * f;
                e += w[k] * f.x;
            }
            c[j].w += e + dot(d, at.yzw);
        }
    }
    STEP;
    SHARE(i, NE) {
        const float3 d = load(p.dy[i]);
        float s[NS], w[NS], z[NM];
        edge_harmonics(load(p.y[i]), d, s, w);
        edge_moments(d, s, w, z);
        for (int k = 0; k < NM / 4; ++k) g[MOMENT + NM / 4 * i + k] = float4(z[4 * k], z[4 * k + 1], z[4 * k + 2], z[4 * k + 3]);
    }
    STEP;

    for (int q = first + int(id); q < end; q += threads) {
        const int target = pairs[q].y;
        const Point t = to_local(p, x[target], x_lo[target]);
        const float3 a = TRACTION ? to_axes(p, normal[target]) : t.hi;
        device const float *row = rows + ulong(STORE) * (q - call.close);
        float moment[NM], integral[NB];
        for (int k = 0; k < NM / 4; ++k) {
            float4 v = 0;
            for (int i = 0; i < NE; ++i) v += row[i] * g[MOMENT + NM / 4 * i + k];
            for (int j = 0; j < 4; ++j) moment[4 * k + j] = v[j];
        }
        integral[0] = row[NE];
        Degree<DEG>::integrals(moment, t.hi * float3(1, -0.5f, -0.5f), integral);
        float4 sum[3] = {0, 0, 0};
        for (int k = 0; k < NB + NE; ++k) {
            const float v = k < NB ? integral[k % NB] : row[k - NB];
            for (int i = 0; i < 3; ++i) sum[i] += v * g[COEFFICIENT + 3 * k + i];
        }
        const float times = LAYER == DLPN ? 2 * dot(a, t.hi) : LAYER == SLPN ? dot(a, t.hi) : 1;
        Sum u = {a.x * sum[0].xyz + a.y * sum[1].xyz + a.z * sum[2].xyz - times * float3(sum[0].w, sum[1].w, sum[2].w), 0};
        if (LAYER != SLP)
            for (int e = 0; e < 3; ++e)
                u.re += edge_integral(p, tables, e, t, a, row + 8 * e,
                                      float3(row[NE + 1 + 3 * e], row[NE + 2 + 3 * e], row[NE + 3 + 3 * e]), g + LINES);
        u.re *= PI4 * (LAYER == SLP ? -0.5f : DOUBLE ? p.orientation : 1);
        put(p, u, out + OUT * q);
    }
#undef STEP
#undef SHARE
}
#endif

// The sum of a target's pairs.
kernel void gather(device const int *start [[buffer(0)]], device const int *list [[buffer(1)]],
                   device const float *values [[buffer(2)]], device float *u [[buffer(3)]],
                   uint q [[thread_position_in_grid]])
{
    float sum[OUT];
    for (int k = 0; k < OUT; ++k) sum[k] = 0;
    for (int i = start[q]; i < start[q + 1]; ++i)
        for (int k = 0; k < OUT; ++k) sum[k] += values[OUT * list[i] + k];
    for (int k = 0; k < OUT; ++k) u[OUT * q + k] = sum[k];
}
