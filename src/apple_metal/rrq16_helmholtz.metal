// The Helmholtz close stage in float pairs, compiled after rrq16_close.metal.
// Its kernel is the Laplace one times a phase of the target and the source
// node, after lp16_helm3dsdlp_closepanel_r64 and its SLPn and DLPn siblings,
// so a pair needs its 136 Laplace matrix entries and not their sum with a
// density. Setup forms them once: edge_weights turns the close sums of
// rrq16_close.metal round into weights of the translated field at each edge
// node, quatapprox16's backward kernels take these to weights of the density,
// and phase_rows makes the complex rows a plan keeps. A density then runs
// apply_rows alone.
struct Rows {
    int first, base;  // the first patch of a dispatch and its first pair
};

enum { helmholtz_dlp, helmholtz_slp, helmholtz_slpn, helmholtz_dlpn };

// One thread a pair, a threadgroup a patch. With r a node less the target and
// d its tangent in the patch frame and b = r x (r x d), the sums of contract
// and contract_slpn are b.F w3/R^3 + d.l w1/R at the nodes and gas times the
// solid angle, SLPn's on the vector parts of the same products. The SLP's
// second field has (r x d).(F + l) w1/R, and an edge whose root is real beyond
// its ends takes w1 for w3. DLPn has contract_dlpn's sums, set 0 the DLP's for
// the field's derivatives and set c = 1..3 the rest of component c, a swap
// edge's from cubic and jacobian. weights(2,3,rows,sets,m) and
// linear(2,4,sets,m) from pair call.base on; the other arguments are those of
// contract_dlpn and project_swaps.
template <int layer>
static inline void edge_weights(int order, const device int *offsets, const device int *self, const device float2 *w1,
                                const device float2 *w3, const device float2 *w5, const device float2 *omega,
                                const device float4 *roots, const device int *levels, const device float2 *local_deriv,
                                const device float2 *frames, const device float2 *line, const device float2 *sx,
                                const device float *sx_low, const device float2 *coeff, const device float *coeff_low,
                                const device float2 *tx, const device float *tx_low, const device float2 *deriv,
                                const device float *deriv_low, const device int *slot, const device float2 *cubic,
                                const device float2 *jacobian, device float2 *weights, device float2 *linear,
                                constant Arguments &arguments, constant Rows &call, uint group, uint lane)
{
    const bool slp = layer == helmholtz_slp, dlpn = layer == helmholtz_dlpn;
    const uint sets = dlpn ? 4 : slp ? 2 : 1, n = uint(order), rows = 3 * n, patch = uint(call.first) + group,
               end = uint(offsets[patch + 1]);
    const Pair zero = Pair{0, 0};
    const device float2 *frame = frames + 13 * patch;
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS) {
        device float2 *W = weights + 3 * rows * sets * (j - uint(call.base)), *out = linear + 4 * sets * (j - uint(call.base));
        Triple t[3];
        for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
        Pair l[4][4];
        for (uint s = 0; s < 4; ++s)
            for (uint c = 0; c < 4; ++c) l[s][c] = zero;
        for (uint e = 0; e < 3; ++e) {
            const uint h = rows * j + e * n, row = (3 * patch + e) * 3;
            const float4 q = roots[3 * j + e];
            const Complex z = Complex{Pair{q.x, q.y}, Pair{q.z, q.w}};
            const bool swap = levels[3 * j + e] == 4 && z.y.h != 0,
                       first = swap || (slp && levels[3 * j + e] == 4 && fabs(z.x.h) > 1);
            const device float2 *T = cubic, *D = jacobian;
            if (dlpn && swap) {
                const uint id = uint(slot[3 * j + e]);
                T += 3 * n * id;
                D += (9 * n + 12) * id;
                for (uint c = 0; c < 3; ++c) {
                    for (uint i = 0; i < 3; ++i) l[c + 1][i] = l[c + 1][i] + load(D + 9 * n + 3 * c + i);
                    l[c + 1][3] = l[c + 1][3] + load(D + 9 * n + 9 + c);
                }
            }
            Projection p;
            if (!dlpn && swap)
                p = swap_projection(order, patch, j, e, z, w1, w3, local_deriv, frame, line, sx, sx_low, coeff,
                                    coeff_low, tx, tx_low, arguments);
            for (uint k = 0; k < n; ++k) {
                const uint node = 3 * (rows * patch + e * n + k);
                Triple b[3], g[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = n * (row + c) + k;
                    b[c] = wide(load(sx + i), sx_low[i]) - t[c];
                    g[c] = wide(load(deriv + node + c), deriv_low[node + c]);
                }
                const Three<Triple> wide_r = turned(frame, b[0], b[1], b[2]), wide_d = turned(frame, g[0], g[1], g[2]);
                const Three<Pair> product = cross(wide_r, wide_d);
                const Pair r[3] = {narrow(wide_r.x), narrow(wide_r.y), narrow(wide_r.z)},
                           d[3] = {narrow(wide_d.x), narrow(wide_d.y), narrow(wide_d.z)},
                           xd[3] = {product.x, product.y, product.z};
                const Pair inv = reciprocal(root(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])), a = load(w1 + h + k),
                           a1 = a * inv, a3 = (((first ? a : load(w3 + h + k)) * inv) * inv) * inv;
                const Pair bv[3] = {r[1] * xd[2] - r[2] * xd[1], r[2] * xd[0] - r[0] * xd[2], r[0] * xd[1] - r[1] * xd[0]};
                for (uint c = 0; c < 3; ++c) {
                    Pair value = dlpn && swap ? load(T + 3 * k + c) : a3 * bv[c];
                    if (!dlpn && swap) value = value + (p.proj[c] * (p.scale * p.cardinal[k])).y;
                    W[3 * (e * n + k) + c] = float2(value.h, value.l);
                    l[0][c] = l[0][c] + a1 * d[c];
                    if (slp) {
                        const Pair second = a1 * xd[c];
                        W[3 * (rows + e * n + k) + c] = float2(second.h, second.l);
                        l[1][c] = l[1][c] + second;
                    }
                }
                if (!dlpn) continue;
                const Pair rt = r[0] * d[0] + r[1] * d[1] + r[2] * d[2],
                           a5 = 3.0f * ((((load(w5 + h + k) * inv) * inv) * inv) * inv * inv);
                for (uint c = 0; c < 3; ++c) {
                    if (!swap) l[c + 1][3] = l[c + 1][3] + a3 * xd[c];
                    for (uint i = 0; i < 3; ++i) {
                        Pair value;
                        if (swap) {
                            value = load(D + 9 * k + 3 * c + i);
                        } else {
                            const Pair rd = r[c] * d[i];
                            Pair third = 2.0f * rd - d[c] * r[i];
                            if (c == i) third = third - rt;
                            value = a3 * third + a5 * (r[c] * bv[i]);
                            l[c + 1][i] = l[c + 1][i] + a3 * rd;
                        }
                        W[3 * ((c + 1) * rows + e * n + k) + i] = float2(value.h, value.l);
                    }
                }
            }
        }
        const Pair two_pi = Pair{arguments.two_pi.x, arguments.two_pi.y};
        l[0][3] = self[j] ? load(omega + j) + two_pi : load(omega + j);
        for (uint s = 0; s < sets; ++s)
            for (uint c = 0; c < 4; ++c) out[4 * s + c] = float2(l[s][c].h, l[s][c].l);
    }
}

#define EDGE_WEIGHTS_KERNEL(name, order, layer)                                                             \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],         \
                     const device float2 *w1 [[buffer(2)]], const device float2 *w3 [[buffer(3)]],          \
                     const device float2 *w5 [[buffer(4)]], const device float2 *omega [[buffer(5)]],       \
                     const device float4 *roots [[buffer(6)]], const device int *levels [[buffer(7)]],      \
                     const device float2 *local_deriv [[buffer(8)]], const device float2 *frames [[buffer(9)]], \
                     const device float2 *line [[buffer(10)]], const device float2 *sx [[buffer(11)]],      \
                     const device float *sx_low [[buffer(12)]], const device float2 *coeff [[buffer(13)]],  \
                     const device float *coeff_low [[buffer(14)]], const device float2 *tx [[buffer(15)]],  \
                     const device float *tx_low [[buffer(16)]], const device float2 *deriv [[buffer(17)]],  \
                     const device float *deriv_low [[buffer(18)]], const device int *slot [[buffer(19)]],   \
                     const device float2 *cubic [[buffer(20)]], const device float2 *jacobian [[buffer(21)]], \
                     device float2 *weights [[buffer(22)]], device float2 *linear [[buffer(23)]],           \
                     constant Arguments &arguments [[buffer(24)]], constant Rows &call [[buffer(25)]],      \
                     uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        edge_weights<layer>(order, offsets, self, w1, w3, w5, omega, roots, levels, local_deriv, frames,    \
                            line, sx, sx_low, coeff, coeff_low, tx, tx_low, deriv, deriv_low, slot, cubic,  \
                            jacobian, weights, linear, arguments, call, group, lane);                       \
    }

// SLPn takes the DLP's weights.
EDGE_WEIGHTS_KERNEL(edge_weights16_dlp, 16, helmholtz_dlp)
EDGE_WEIGHTS_KERNEL(edge_weights24_dlp, 24, helmholtz_dlp)
EDGE_WEIGHTS_KERNEL(edge_weights16_slp, 16, helmholtz_slp)
EDGE_WEIGHTS_KERNEL(edge_weights24_slp, 24, helmholtz_slp)
EDGE_WEIGHTS_KERNEL(edge_weights16_dlpn, 16, helmholtz_dlpn)
EDGE_WEIGHTS_KERNEL(edge_weights24_dlpn, 24, helmholtz_dlpn)

static inline Pair horner(float h, float l, Pair x, Pair y)
{
    return Pair{h, l} + x * y;
}

// The sine and cosine of x: x less the nearest multiple of pi/2, in three
// floats, and Taylor series on [-pi/4, pi/4].
static inline void sine_cosine(Pair x, thread Pair &s, thread Pair &c)
{
    const float n = rint(x.h * 0x1.45f306p-1f);
    const Triple r = wide(x, 0) - (wide(prod(n, 0x1.921fb6p+0f), 0) + wide(prod(n, -0x1.777a5cp-25f), n * -0x1.ee59dap-50f));
    const Pair t = narrow(r), y = t * t;
    const float u = y.h;
    Pair p = Pair{fma(u, fma(u, -0x1.ae7f3ep-41f, 0x1.612462p-33f), -0x1.ae6456p-26f), 0};
    p = horner(0x1.71de3ap-19f, 0x1.55b1ccp-45f, y, p);
    p = horner(-0x1.a01a02p-13f, 0x1.7f97fap-39f, y, p);
    p = horner(0x1.111112p-7f, -0x1.dddddep-32f, y, p);
    p = horner(-0x1.555556p-3f, 0x1.555556p-28f, y, p);
    const Pair sine = t + t * (y * p);
    p = Pair{fma(u, fma(u, fma(u, 0x1.ae7f3ep-45f, -0x1.93974ap-37f), 0x1.1eed8ep-29f), -0x1.27e4fcp-22f), 0};
    p = horner(0x1.a01a02p-16f, -0x1.7f97fap-42f, y, p);
    p = horner(-0x1.6c16c2p-10f, 0x1.27d27ep-35f, y, p);
    p = horner(0x1.555556p-5f, -0x1.555556p-30f, y, p);
    p = horner(-0x1.000000p-1f, 0, y, p);
    const Pair cosine = horner(1, 0, y, p);
    const int quarter = int(n) & 3;
    s = quarter & 1 ? cosine : sine;
    c = quarter & 1 ? sine : cosine;
    if (quarter & 2) s = -s;
    if ((quarter + 1) & 2) c = -c;
}

// e^x: x less the nearest multiple of ln 2 in three floats, and Taylor.
static inline Pair exponential(Pair x)
{
    const float n = rint(x.h * 0x1.715476p+0f);
    const Triple r = wide(x, 0) - (wide(prod(n, 0x1.62e430p-1f), 0) + wide(prod(n, -0x1.05c610p-29f), n * -0x1.950d88p-54f));
    const Pair t = narrow(r);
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

// The wave number k, k^2 and |k|^2, and the smooth functions of r as series in
// x = |k|^2 r^2, for x under 4: cos z, cos z + z sin z, k sin z/z,
// g/r^3 with g = sin z - z cos z, and (k^2 sin z/r - 3 g/r^3)/r^2, z = kr.
constant int terms = 14;
struct Wave {
    float2 k[2], square[2], size, quarter; // 1/(4 pi) last
    float2 series[5][terms][2];
};

static inline Complex load(constant float2 *p)
{
    return Complex{Pair{p[0].x, p[0].y}, Pair{p[1].x, p[1].y}};
}

static inline Complex series(constant Wave &wave, int which, Pair x)
{
    Complex s = load(wave.series[which][terms - 1]);
    for (int q = terms - 2; q >= 0; --q) s = load(wave.series[which][q]) + x * s;
    return s;
}

// lap(2,136,parts,m), the Laplace weights in the patch frame, to the plan's
// complex rows(4,136,components,pairs), each entry's real pair then its
// imaginary one, components one or a gradient's three in the caller's axes. A
// threadgroup a patch, a thread a pair. With d the target less the node:
//   DLP   D F + i w (d.n) G                  F = cos z + z sin z, G = g/r^3
//   SLP   S cos z + i w k sin z/z
//   SLPn  grad S F - i w d G
//   DLPn  grad D F + D k^2 cos z d + i w (n G + d (d.n) H)
// where w is the node's weight over 4 pi and D, S the Laplace entries.
template <int layer>
static inline void phase_rows(const device int *offsets, const device float2 *lap, const device float2 *frames,
                              const device float2 *tx, const device float2 *sx, const device float2 *normal,
                              const device float2 *sw, device float4 *rows, constant Wave &wave, constant Rows &call,
                              uint group, uint lane)
{
    const bool slp = layer == helmholtz_slp, dlpn = layer == helmholtz_dlpn, gradient = dlpn || layer == helmholtz_slpn;
    const uint patch = uint(call.first) + group, end = uint(offsets[patch + 1]), parts = dlpn ? 4 : gradient ? 3 : 1,
               components = gradient ? 3 : 1;
    const device float2 *frame = frames + 13 * patch;
    const Pair quarter = Pair{wave.quarter.x, wave.quarter.y}, alpha = load(frame + 12);
    const Pair factor = layer == helmholtz_dlp ? -quarter : slp ? quarter * reciprocal(alpha) : dlpn ? -(quarter * alpha) : quarter;
    const Complex k = load(wave.k), square = load(wave.square), none = Complex{Pair{0, 0}, Pair{0, 0}};
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS) {
        const Pair t[3] = {load(tx + 3 * j), load(tx + 3 * j + 1), load(tx + 3 * j + 2)};
        const device float2 *L = lap + 136 * parts * (j - uint(call.base));
        device float4 *out = rows + ulong(136 * components) * ulong(j);
        for (uint i = 0; i < 136; ++i) {
            const uint at = 136 * patch + i;
            const Pair d[3] = {t[0] - load(sx + 3 * at), t[1] - load(sx + 3 * at + 1), t[2] - load(sx + 3 * at + 2)},
                       r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], x = Pair{wave.size.x, wave.size.y} * r2,
                       w = quarter * load(sw + at);
            // cosine is cos z, f the others' leading factor, s is k sin z/z.
            Complex cosine = none, f = none, s = none, g = none, h = none;
            if (x.h < 4) {
                if (slp || dlpn) cosine = series(wave, 0, x);
                if (slp) s = series(wave, 2, x);
                else {
                    f = series(wave, 1, x);
                    g = series(wave, 3, x);
                    if (dlpn) h = series(wave, 4, x);
                }
            } else {
                const Pair r = root(r2), inv = reciprocal(r), inv2 = inv * inv;
                const Complex z = r * k;
                Pair a, b, up = Pair{1, 0}, down = up;
                sine_cosine(z.x, a, b);
                if (z.y.h != 0) {
                    up = exponential(z.y);
                    down = reciprocal(up);
                }
                const Pair cosh = 0.5f * (up + down), sinh = 0.5f * (up - down);
                const Complex sine = Complex{a * cosh, b * sinh};
                cosine = Complex{b * cosh, -(a * sinh)};
                f = cosine + z * sine;
                s = inv * sine;
                g = (inv2 * inv) * (sine - z * cosine);
                h = inv2 * (square * s - 3.0f * g);
            }
            if (slp) {
                const Pair S = factor * load(L + i);
                const Complex value = S * cosine + w * Complex{-s.y, s.x};
                out[i] = float4(value.x.h, value.x.l, value.y.h, value.y.l);
                continue;
            }
            const Complex ig = w * Complex{-g.y, g.x};
            const Pair m[3] = {load(normal + 3 * at), load(normal + 3 * at + 1), load(normal + 3 * at + 2)},
                       dn = d[0] * m[0] + d[1] * m[1] + d[2] * m[2];
            if (layer == helmholtz_dlp) {
                const Complex value = (factor * load(L + i)) * f + dn * ig;
                out[i] = float4(value.x.h, value.x.l, value.y.h, value.y.l);
                continue;
            }
            const device float2 *G = L + (dlpn ? 136 : 0) + i;
            const Pair v[3] = {load(G), load(G + 136), load(G + 272)};
            Complex radial = -1.0f * ig;
            if (dlpn) radial = -(quarter * load(L + i)) * (square * cosine) + (w * dn) * Complex{-h.y, h.x};
            for (uint c = 0; c < 3; ++c) {
                const Pair own = factor * (load(frame + 3 * c) * v[0] + load(frame + 3 * c + 1) * v[1] +
                                           load(frame + 3 * c + 2) * v[2]);
                Complex value = own * f + d[c] * radial;
                if (dlpn) value = value + m[c] * ig;
                out[136 * c + i] = float4(value.x.h, value.x.l, value.y.h, value.y.l);
            }
        }
    }
}

#define PHASE_ROWS_KERNEL(name, layer)                                                                      \
    kernel void name(const device int *offsets [[buffer(0)]], const device float2 *lap [[buffer(1)]],       \
                     const device float2 *frames [[buffer(2)]], const device float2 *tx [[buffer(3)]],      \
                     const device float2 *sx [[buffer(4)]], const device float2 *normal [[buffer(5)]],      \
                     const device float2 *sw [[buffer(6)]], device float4 *rows [[buffer(7)]],              \
                     constant Wave &wave [[buffer(8)]], constant Rows &call [[buffer(9)]],                  \
                     uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        phase_rows<layer>(offsets, lap, frames, tx, sx, normal, sw, rows, wave, call, group, lane);         \
    }

PHASE_ROWS_KERNEL(phase_rows_dlp, helmholtz_dlp)
PHASE_ROWS_KERNEL(phase_rows_slp, helmholtz_slp)
PHASE_ROWS_KERNEL(phase_rows_slpn, helmholtz_slpn)
PHASE_ROWS_KERNEL(phase_rows_dlpn, helmholtz_dlpn)

// values(4,components,pairs), each pair's complex rows times its patch's
// density sigma(4,136,patches). A threadgroup a patch, a thread a row. The
// leading products and the sums of their high parts are exact.
template <uint components>
static inline void apply_rows(const device int *offsets, const device float4 *rows, const device float4 *sigma,
                              device float4 *values, uint patch, uint lane)
{
    const device float4 *q = sigma + 136 * patch;
    const uint start = uint(offsets[patch]), count = (uint(offsets[patch + 1]) - start) * components;
    for (uint e = lane; e < count; e += THREADS) {
        const ulong at = ulong(start) * components + e;
        const device float4 *a = rows + 136 * at;
        float2 high = 0, low = 0;
        for (uint i = 0; i < 136; ++i) {
            const float4 x = a[i], y = q[i];
            // (x.xy + i x.zw)(y.xy + i y.zw) in two products of real pairs a part.
            for (uint part = 0; part < 2; ++part) {
                const float2 f = part ? float2(-x.z, x.z) : float2(x.x), fl = part ? float2(-x.w, x.w) : float2(x.y),
                             g = part ? y.zx : y.xz, gl = part ? y.wy : y.yw;
                const float2 p = f * g, s = high + p, v = s - high;
                low += (((high - (s - v)) + (p - v)) + fma(f, g, -p)) + fma(f, gl, fl * g);
                high = s;
            }
        }
        const float2 value = high + low, rest = low - (value - high);
        values[at] = float4(value.x, rest.x, value.y, rest.y);
    }
}

kernel void apply_rows_scalar(const device int *offsets [[buffer(0)]], const device float4 *rows [[buffer(1)]],
                              const device float4 *sigma [[buffer(2)]], device float4 *values [[buffer(3)]],
                              uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    apply_rows<1>(offsets, rows, sigma, values, patch, lane);
}

kernel void apply_rows_gradient(const device int *offsets [[buffer(0)]], const device float4 *rows [[buffer(1)]],
                                const device float4 *sigma [[buffer(2)]], device float4 *values [[buffer(3)]],
                                uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    apply_rows<3>(offsets, rows, sigma, values, patch, lane);
}

// gather's sums for one and for three complex values a target.
kernel void gather_complex(const device int *start [[buffer(0)]], const device int *pair [[buffer(1)]],
                           const device float2 *values [[buffer(2)]], device float2 *result [[buffer(3)]],
                           constant Gather &arguments [[buffer(4)]], uint target [[thread_position_in_grid]])
{
    gather_values<2>(start, pair, values, result, arguments, target);
}

kernel void gather_complex_gradient(const device int *start [[buffer(0)]], const device int *pair [[buffer(1)]],
                                    const device float2 *values [[buffer(2)]], device float2 *result [[buffer(3)]],
                                    constant Gather &arguments [[buffer(4)]], uint target [[thread_position_in_grid]])
{
    gather_values<6>(start, pair, values, result, arguments, target);
}
