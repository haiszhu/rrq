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
