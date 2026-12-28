// Order 8 on Metal: the sums over the finer nodes, step 3. patchgeom16's vr8.metal has the nodes, and rrq8_mid.metal does
// both in one kernel.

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

// The sum so far of a target at x with the normal a, real and imaginary.
struct Sum {
    float3 re, im;
};
template <class V>
inline void add_laplace(thread Sum &u, float3 d, float s, V v)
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
template <class V>
inline void add_helmholtz(thread Sum &u, float3 d, float s, V v, float2 k)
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
template <class V>
inline void add_stokes(thread Sum &u, float3 d, float s, V v, float3 a)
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
template <class O>
inline void put(device const Patch &p, Sum u, O out)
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

// The sum over a rule's nodes at the target t with the normal a, both in the patch's frame.
template <class V>
inline void direct_sum(device const Patch &p, V at, int nodes, float3 t, float3 a, float2 k, device float *out)
{
    Sum sum = {0, 0};
    for (int i = 0; i < nodes; ++i) {
        const V v = at + PARTS * i;
        const float3 d = t - v[0].xyz;
        const float s = 1 / dot(d, d);
        if (EQUATION == LAPLACE) add_laplace(sum, d, s, v);
        else if (EQUATION == HELMHOLTZ) add_helmholtz(sum, d, s, v, k);
        else add_stokes(sum, d, s, v, a);
    }
    const float scale = EQUATION == STOKES && LAYER == SLP ? 0.5f * PI4 : PI4;
    sum.re *= scale;
    sum.im *= scale;
    put(p, sum, out);
}

#if EQUATION == 1
// ---- The Helmholtz layers next to a patch. ----

// The Laplace layer's rows times a phase and the smooth rest of the kernel at the patch's nodes, by the density. With
// d = x - y, z = k |d|, w the weight over 4 pi, D and S the rows' entries and phase's functions,
//   D[k] = D f + i k^3 w (d.n) g,           grad S[k] = f grad S - i k^3 w g d,
//   S[k] = S cos z + i k w sin z/z,
//   grad D[k] = f grad D + k^2 cos z D d + i k^3 w (g n - k^2 h (d.n) d).
// All of these are even in |d| and smooth at a node. This is node j: what the row takes, its phase times the density s, for the
// DLPn also c, the cos z of D d, and its part of the smooth rest, less the factor of smooth_factor. k and k2 are in the frame.
struct Wave {
    float2 k, k2;
    float scale;
};
inline Wave local_wave(device const Patch &p, constant Tables &t)
{
    const float2 k = float2(t.wave[0], t.wave[1]) / p.alpha;
    return {k, cmul(k, k), t.wave2 / (p.alpha * p.alpha)};
}
inline float2 smooth_factor(Wave v) { return LAYER == SLP ? float2(-v.k.y, v.k.x) : cmul(float2(-v.k.y, v.k.x), v.k2); }
inline float2 split_node(device const Patch &p, constant Tables &t, Wave v, int j, float weight, float3 d, float2 s,
                         thread float2 &c, thread Sum &smooth)
{
    const Phase f = phase(t, v.k, v.scale * dot(d, d));
    const float w = PI4 * weight * p.jacobian[j];
    const float2 a = cmul(LAYER == SLP ? f.c : f.f, s), b = w * cmul(LAYER == SLP ? f.s : f.g, s);
    if (LAYER == DLP || LAYER == SLP) {
        const float2 r = (LAYER == DLP ? dot(d, load(p.n[j])) : 1) * b;
        smooth.re.x += r.x;
        smooth.im.x += r.y;
        return a;
    }
    const float3 n = LAYER == SLPN ? -d : load(p.n[j]);
    smooth.re += b.x * n;
    smooth.im += b.y * n;
    if (LAYER == SLPN) return a;
    c = cmul(f.c, s);
    const float2 h = cmul(v.k2, (w * dot(d, n)) * cmul(f.h, s));
    smooth.re -= h.x * d;
    smooth.im -= h.y * d;
    return a;
}

#if SEPARATE
// Step 4, for all patches, a thread a target near a patch: back(OUT + 2*36, m), or 8*36 for the DLPn. First the smooth rest,
// in global axes. Then for each node what the row takes and, for the DLPn, the gradient that D takes, in global axes too.
kernel void density8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                     device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                     device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                     device const float2 *sigma [[buffer(6)]], device const float *weight [[buffer(7)]],
                     device float *back [[buffer(8)]], uint id [[thread_position_in_grid]])
{
    if (group[id] < 3) return;
    const int patch = pairs[id].x, step = LAYER == DLPN ? 8 : 2;
    device const Patch &p = patches[patch];
    device float *out = back + ulong(OUT + step * NV) * id, *b = out + OUT;
    const float3 t = to_local(p, x[id], x_lo[id]).hi;
    const Wave v = local_wave(p, tables);
    Sum smooth = {0, 0};
    for (int j = 0; j < NV; ++j, b += step) {
        const float3 d = t - load(p.x[j]);
        float2 c = 0;
        const float2 a = split_node(p, tables, v, j, weight[j], d, sigma[NV * patch + j], c, smooth);
        b[0] = a.x;
        b[1] = a.y;
        if (LAYER != DLPN) continue;
        const float3 g = to_global(p, d);
        c = cmul(v.k2, c);
        for (int l = 0; l < 3; ++l) {
            b[(2 + 2 * l) % step] = c.x * g[l];
            b[(3 + 2 * l) % step] = c.y * g[l];
        }
    }
    const float2 f = smooth_factor(v);
    put(p, {f.x * smooth.re - f.y * smooth.im, f.x * smooth.im + f.y * smooth.re}, out);
}
#endif
#endif

#if SEPARATE
constant int FIRST[7] = {0, 36, 81, 147, 252, 423, 654}; // the first node of each rule

// Step 3, a thread a target: the sum over the nodes of its group's rule, or 0 where it is near or on the patch.
kernel void direct8(device const Patch *patches [[buffer(0)]], device const packed_float3 *x [[buffer(1)]],
                    device const packed_float3 *x_lo [[buffer(2)]], device const int2 *pairs [[buffer(3)]],
                    device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                    device const float4 *at [[buffer(6)]], device const packed_float3 *normal [[buffer(7)]],
                    device float *out [[buffer(8)]], uint id [[thread_position_in_grid]])
{
    const int patch = pairs[id].x, rule = group[id] + 3;
    if (rule > 5) {
        for (int k = 0; k < OUT; ++k) out[OUT * id + k] = 0;
        return;
    }
    device const Patch &p = patches[patch];
    direct_sum(p, at + PARTS * (NMID * patch + FIRST[rule]), FIRST[rule + 1] - FIRST[rule], to_local(p, x[id], x_lo[id]).hi,
               TRACTION ? to_axes(p, normal[id]) : 0, float2(tables.wave[0], tables.wave[1]) / p.alpha, out + OUT * id);
}
#endif
