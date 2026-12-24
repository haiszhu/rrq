// The last step of the local Laplace DLP, SLP, SLPn and DLPn in float pairs, after
// src/linux_cuda/rrq16_close.cu: each close pair's sum, one source patch per
// threadgroup, then the ordered gather onto the targets. The DLP's sum is
// that of lp16_lap3ddlp_closepanel_r64: the edge integrands against the line
// weights, the cubic remainder of each swap edge and the solid angle. The
// SLP's, that of lp16_lap3dslp_closepanel_r64, is the same sum of its own
// terms.
// SLPn's, the SLP's target gradient, is that of lp16_lap3dslpn_closepanel_r64:
// it contracts the four fields of each edge node with the edge geometry
// first, and takes the DLP's remainder for each of its three components.
// DLPn's, the DLP's target gradient, is that of lp16_lap3ddlpn_closepanel_r64:
// it forms the 1/R, 1/R^3 and 1/R^5 integrands from the fused kernel's field,
// dot and linear terms, and takes the swap edges' coefficients from
// project_swaps, which computes them once.
//
// Metal has no double. A value is two floats, high then low, about 48 bits,
// or three, about 72. The remainder needs the edge at the root, r(z), which
// is as small as the target's distance from the edge while its samples are
// the size of the patch. As in rootfinder16's polish, the interpolant
// reproduces lines, so r(z) = I[u](z) + a - t + b z, where a + b t is the
// edge's linear Legendre part and u its samples less that line: I[u] in
// pairs, a - t + b Re z in three floats. A node less the target is likewise
// taken in three floats. Compile in the safe math mode: the error terms
// vanish if the compiler reassociates them. The host supplies THREADS
// (threads in a threadgroup, a multiple of 32).
#include <metal_stdlib>
using namespace metal;

constant int largest_order = 24;

// One value in two floats, high then low.
struct Pair {
    float h, l;
};

static inline Pair quick(float a, float b)
{
    const float s = a + b;
    return Pair{s, b - (s - a)};
}

static inline Pair sum(float a, float b)
{
    const float s = a + b, v = s - a;
    return Pair{s, (a - (s - v)) + (b - v)};
}

static inline Pair prod(float a, float b)
{
    const float p = a * b;
    return Pair{p, fma(a, b, -p)};
}

static inline Pair operator+(Pair a, Pair b)
{
    Pair s = sum(a.h, b.h);
    const Pair t = sum(a.l, b.l);
    s = quick(s.h, s.l + t.h);
    return quick(s.h, s.l + t.l);
}

static inline Pair operator-(Pair a)
{
    return Pair{-a.h, -a.l};
}

static inline Pair operator-(Pair a, Pair b)
{
    return a + (-b);
}

static inline Pair operator*(Pair a, Pair b)
{
    const Pair p = prod(a.h, b.h);
    return quick(p.h, p.l + fma(a.h, b.l, a.l * b.h));
}

static inline Pair operator*(float a, Pair b)
{
    const Pair p = prod(a, b.h);
    return quick(p.h, fma(a, b.l, p.l));
}

static inline Pair root(Pair a)
{
    const float x = rsqrt(a.h), y = a.h * x;
    return quick(y, (a - prod(y, y)).h * (0.5f * x));
}

// 1/a from one float division and the residual of its product with a.
static inline Pair reciprocal(Pair a)
{
    const float first = 1.0f / a.h;
    return quick(first, (Pair{1.0f, 0.0f} - first * a).h * first);
}

static inline Pair load(const device float2 *p)
{
    return Pair{p->x, p->y};
}

// One value in three floats: a position is its FP64 value exactly.
struct Triple {
    float h, m, l;
};

static inline Triple tidy(float a, float b, float c)
{
    const Pair s = sum(b, c), t = sum(a, s.h), u = sum(t.l, s.l);
    return Triple{t.h, u.h, u.l};
}

static inline Triple operator-(Triple a)
{
    return Triple{-a.h, -a.m, -a.l};
}

static inline Triple operator+(Triple x, Triple y)
{
    const Pair a = sum(x.h, y.h), b = sum(x.m, y.m), c = sum(a.l, b.h);
    return tidy(a.h, c.h, c.l + b.l + (x.l + y.l));
}

static inline Triple operator-(Triple x, Triple y)
{
    return x + (-y);
}

static inline Triple operator*(Triple x, Triple y)
{
    const Pair a = prod(x.h, y.h), b = prod(x.h, y.m), c = prod(x.m, y.h);
    const Pair d = sum(b.h, c.h), e = sum(a.l, d.h);
    return tidy(a.h, e.h, fma(x.h, y.l, fma(x.m, y.m, x.l * y.h)) + (b.l + c.l) + (d.l + e.l));
}

static inline Triple wide(Pair a, float low)
{
    return Triple{a.h, a.l, low};
}

static inline Pair narrow(Triple a)
{
    return Pair{a.h, a.m + a.l};
}

struct Complex {
    Pair x, y;
};

static inline Complex operator+(Complex a, Complex b)
{
    return Complex{a.x + b.x, a.y + b.y};
}

static inline Complex operator-(Complex a, Complex b)
{
    return Complex{a.x - b.x, a.y - b.y};
}

static inline Complex operator*(Pair a, Complex b)
{
    return Complex{a * b.x, a * b.y};
}

static inline Complex operator*(float a, Complex b)
{
    return Complex{a * b.x, a * b.y};
}

static inline Complex operator*(Complex a, Complex b)
{
    return Complex{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

// A power of two that takes a float of the size of largest to [1,2), as in
// rootfinder16's roots.metal. Clamping the exponent keeps the scale normal
// at the finite extremes.
static inline float scale_of(float largest)
{
    return as_type<float>(max(1, 254 - ((as_type<int>(largest) & 0x7fffffff) >> 23)) << 23);
}

// 1/b = s conj(s b)/|s b|^2 with the exact power-of-two scale s, so that the
// squared modulus neither overflows nor loses its low part.
static inline Complex reciprocal(Complex b)
{
    const float s = scale_of(max(fabs(b.x.h), fabs(b.y.h)));
    const Complex c = Complex{s * b.x, -(s * b.y)};
    return (s * reciprocal(c.x * c.x + c.y * c.y)) * c;
}

struct Arguments {
    float2 gl[largest_order];      // Gauss nodes
    float2 lambda[largest_order];  // sqrt((1 - t^2) w) (-1)^k: their barycentric weights up to a factor
    float2 two_pi, scale;          // 2 pi and -1/(4 pi)
    float gl_low[largest_order];   // the nodes' third floats
};

// swap_projection of layerpot16's lap3d_close.f90 for edge e of pair j, whose
// root is z: the nodes' cardinal values at z before their common scale, and
// the projection whose product with the fields at z is the remainder. r, dy
// and moment are its factors, for other numerators with two factors of r. r(z)
// and each node less the target come from the three-float positions, then
// turn into the patch frame. The arguments are contract's.
struct Projection {
    Complex cardinal[largest_order], scale, proj[3], r[3], dy[3], moment;
};

static Projection swap_projection(int order, uint patch, uint j, uint e, Complex z, const device float2 *w1,
                                  const device float2 *w3, const device float2 *deriv, const device float2 *frame,
                                  const device float2 *line, const device float2 *sx, const device float *sx_low,
                                  const device float2 *coeff, const device float *coeff_low, const device float2 *tx,
                                  const device float *tx_low, constant Arguments &arguments)
{
    const uint rows = uint(3 * order), h = rows * j + e * uint(order);
    const uint row = (3 * patch + e) * 3, node = (rows * patch + e * uint(order)) * 3;
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    Projection p;
    Triple t[3];
    for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
    const Pair alpha = load(frame + 12), cube = reciprocal(alpha * alpha * alpha);
    Complex total = none, moment = none, u[3] = {none, none, none}, tz[3] = {none, none, none};
    for (int l = 0; l < order; ++l) {
        const Pair lambda = Pair{arguments.lambda[l].x, arguments.lambda[l].y};
        // Re z less the node, which is close to it at the nodes nearest the target.
        const Pair v = narrow(wide(z.x, 0) - Triple{arguments.gl[l].x, arguments.gl[l].y, arguments.gl_low[l]});
        const Complex cardinal = lambda * reciprocal(Complex{v, z.y});
        p.cardinal[l] = cardinal;
        total = total + cardinal;
        Pair d[3];
        float largest = 0;
        for (uint c = 0; c < 3; ++c) {
            const uint i = uint(order) * (row + c) + uint(l);
            u[c] = u[c] + load(line + i) * cardinal;
            tz[c] = tz[c] + load(deriv + node + 3 * uint(l) + c) * cardinal;
            d[c] = narrow(wide(load(sx + i), sx_low[i]) - t[c]);
            largest = max(largest, fabs(d[c].h));
        }
        // (w3 - w1)/|alpha d|^3, with d scaled to size one first so that its
        // cube stays a normal float.
        const float s = scale_of(largest);
        const Pair x = s * d[0], y = s * d[1], w = s * d[2], r2 = x * x + y * y + w * w;
        const Pair m = (s * (s * (s * (load(w3 + h + l) - load(w1 + h + l))))) * (cube * reciprocal(r2 * root(r2)));
        moment = moment - Complex{v * m, -(z.y * m)};
    }
    p.scale = reciprocal(total);
    Complex dot = none;
    for (uint c = 0; c < 3; ++c) {
        const Triple a = wide(load(coeff + 16 * (row + c)), coeff_low[2 * (row + c)]),
                     b = wide(load(coeff + 16 * (row + c) + 1), coeff_low[2 * (row + c) + 1]);
        const Complex part = u[c] * p.scale;
        u[c] = Complex{part.x + narrow(a - t[c] + b * wide(z.x, 0)), part.y + narrow(b) * z.y};
    }
    for (uint c = 0; c < 3; ++c) {
        p.r[c] = alpha * (load(frame + c) * u[0] + load(frame + 3 + c) * u[1] + load(frame + 6 + c) * u[2]);
        p.dy[c] = tz[c] * p.scale;
        dot = dot + p.r[c] * p.dy[c];
    }
    const Pair inv = reciprocal(z.y);
    const Complex factor = inv * (dot * moment);
    for (uint c = 0; c < 3; ++c) p.proj[c] = p.r[c] * factor;
    p.moment = inv * moment;
    return p;
}

// offsets(patches+1), self(pairs), levels(3,pairs) int. Float pairs:
// g1, g3, w1, w3(2,rows,pairs), gas, omega(2,pairs), f0(2,rows,3,pairs),
// deriv(2,3,rows,patches) and frames(2,13,patches) from the patch setup,
// line and sx(2,order,3,3,patches), coeff(2,16,3,3,patches), tx(2,3,pairs)
// in the frame the setup's inputs used; roots(4,3,pairs). Third floats:
// sx_low(order,3,3,patches), coeff_low(2,3,3,patches), tx_low(3,pairs).
// values(2,pairs) out.
static void contract(int order, const device int *offsets, const device int *self, const device float2 *g1,
                     const device float2 *g3, const device float2 *gas, const device float2 *f0,
                     const device float2 *w1, const device float2 *w3, const device float2 *omega,
                     const device float4 *roots, const device int *levels, const device float2 *deriv,
                     const device float2 *frames, const device float2 *line, const device float2 *sx,
                     const device float *sx_low, const device float2 *coeff, const device float *coeff_low,
                     const device float2 *tx, const device float *tx_low, device float2 *values,
                     constant Arguments &arguments, uint patch, uint lane, bool slp)
{
    const uint rows = uint(3 * order), end = uint(offsets[patch + 1]);
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    const device float2 *frame = frames + 13 * patch;
    // scale is -1/(4 pi).
    const Pair scale = Pair{arguments.scale.x, arguments.scale.y},
               factor = slp ? -(scale * reciprocal(load(frame + 12))) : scale;
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS) {
        Pair s1 = Pair{0, 0}, s3 = s1;
        for (uint e = 0; e < 3; ++e) {
            const uint h = rows * j + e * uint(order);
            const float4 r = roots[3 * j + e];
            const Complex z = Complex{Pair{r.x, r.y}, Pair{r.z, r.w}};
            // Only level-4 edges with a nonreal root take the remainder. At a
            // real root beyond the edge's ends r vanishes, and the SLP takes
            // the 1/R weights alone.
            const bool swap = levels[3 * j + e] == 4 && z.y.h != 0,
                       first = swap || (slp && levels[3 * j + e] == 4 && fabs(z.x.h) > 1);
            for (int k = 0; k < order; ++k) {
                const Pair a = load(w1 + h + k);
                s1 = s1 + load(g1 + h + k) * a;
                s3 = s3 + load(g3 + h + k) * (first ? a : load(w3 + h + k));
            }
            if (!swap) continue;
            const Projection p = swap_projection(order, patch, j, e, z, w1, w3, deriv, frame, line, sx, sx_low, coeff,
                                                 coeff_low, tx, tx_low, arguments);
            Complex sum3 = none;
            for (uint c = 0; c < 3; ++c) {
                Complex fz = none;
                for (int l = 0; l < order; ++l)
                    fz = fz + load(f0 + rows * (3 * j + c) + e * uint(order) + uint(l)) * p.cardinal[l];
                sum3 = sum3 + p.proj[c] * (fz * p.scale);
            }
            s3 = s3 + sum3.y;
        }
        const Pair two_pi = Pair{arguments.two_pi.x, arguments.two_pi.y},
                   angle = self[j] ? load(omega + j) + two_pi : load(omega + j);
        const Pair value = factor * (s1 + s3 + load(gas + j) * angle);
        values[j] = float2(value.h, value.l);
    }
}

#define CONTRACT_KERNEL(name, order, slp)                                                                   \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],         \
                     const device float2 *g1 [[buffer(2)]], const device float2 *g3 [[buffer(3)]],          \
                     const device float2 *gas [[buffer(4)]], const device float2 *f0 [[buffer(5)]],         \
                     const device float2 *w1 [[buffer(6)]], const device float2 *w3 [[buffer(7)]],          \
                     const device float2 *omega [[buffer(8)]], const device float4 *roots [[buffer(9)]],    \
                     const device int *levels [[buffer(10)]], const device float2 *deriv [[buffer(11)]],    \
                     const device float2 *frames [[buffer(12)]], const device float2 *line [[buffer(13)]],  \
                     const device float2 *sx [[buffer(14)]], const device float *sx_low [[buffer(15)]],     \
                     const device float2 *coeff [[buffer(16)]], const device float *coeff_low [[buffer(17)]], \
                     const device float2 *tx [[buffer(18)]], const device float *tx_low [[buffer(19)]],     \
                     device float2 *values [[buffer(20)]], constant Arguments &arguments [[buffer(21)]],    \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        contract(order, offsets, self, g1, g3, gas, f0, w1, w3, omega, roots, levels, deriv, frames, line,  \
                 sx, sx_low, coeff, coeff_low, tx, tx_low, values, arguments, patch, lane, slp);            \
    }

CONTRACT_KERNEL(contract16, 16, false)
CONTRACT_KERNEL(contract24, 24, false)

// The SLP: (sum g1 w1 + sum g3 w3 + gas (omega + 2 pi self))/(4 pi alpha),
// alpha the scale of the patch's frame. g1, g3, gas and f0 hold both terms of
// Green's identity.
CONTRACT_KERNEL(contract16_slp, 16, true)
CONTRACT_KERNEL(contract24_slp, 24, true)

// Three left quaternion products: with f = (a,b,c,d) the vector parts of v's
// are (d,-c,b), (c,d,-a) and (-b,a,d), for the real contractions and for the
// complex fields at a nonreal edge root.
template <typename T>
struct Three {
    T x, y, z;
};

template <typename T>
static inline Three<T> products(T v0, T v1, T v2, T f0, T f1, T f2, T f3)
{
    return Three<T>{v0 * f3 - v1 * f2 + v2 * f1, v0 * f2 + v1 * f3 - v2 * f0, v1 * f0 - v0 * f1 + v2 * f3};
}

// SLPn: with r a node less the target, d its tangent and R = |r|, component
// c of the pair's gradient in the patch frame is
//   sum (d x l)_c w1/R + sum ((r r^T - R^2) d x F)_c w3/R^3 + l_c (omega + 2 pi self),
// the products being the left quaternion products above, l = (lx,ly,lz,-gas)
// from linear(2,4,pairs) and F the node's four fields in fields(2,4,rows,pairs).
// A swap edge takes w1 for w3 and the remainder Im(projection x F(z)). The
// frame's rotation turns the sum back, over 4 pi with no alpha: the kernel is
// scale free. Each node less the target comes from the three-float positions
// and then turns into the patch frame: a patch's tangential gradient goes like
// the logarithm of the target's distance from an edge, so a target rounded to
// a pair in each patch's frame costs that rounding over the distance, and the
// two patches at an edge would not round alike. deriv(2,3,rows,patches) is the
// patch setup's, in the patch frame; values(2,3,pairs) out. The other
// arguments are contract's.
static void contract_slpn(int order, const device int *offsets, const device int *self, const device float2 *fields,
                          const device float2 *linear, const device float2 *w1, const device float2 *w3,
                          const device float2 *omega, const device float4 *roots, const device int *levels,
                          const device float2 *deriv, const device float2 *frames, const device float2 *line,
                          const device float2 *sx, const device float *sx_low, const device float2 *coeff,
                          const device float *coeff_low, const device float2 *tx, const device float *tx_low,
                          device float2 *values, constant Arguments &arguments, uint patch, uint lane)
{
    const uint rows = uint(3 * order), end = uint(offsets[patch + 1]);
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    const device float2 *frame = frames + 13 * patch;
    const Pair alpha = load(frame + 12);
    // scale is -1/(4 pi).
    const Pair factor = -Pair{arguments.scale.x, arguments.scale.y};
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS) {
        const device float2 *l = linear + 4 * j;
        const Pair l0 = load(l), l1 = load(l + 1), l2 = load(l + 2), l3 = -load(l + 3);
        Triple t[3];
        for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
        Pair s1[3] = {Pair{0, 0}, Pair{0, 0}, Pair{0, 0}}, s3[3] = {Pair{0, 0}, Pair{0, 0}, Pair{0, 0}};
        for (uint e = 0; e < 3; ++e) {
            const uint h = rows * j + e * uint(order), row = (3 * patch + e) * 3;
            const float4 r = roots[3 * j + e];
            const Complex z = Complex{Pair{r.x, r.y}, Pair{r.z, r.w}};
            // Only level-4 edges with a nonreal root take the remainder.
            const bool swap = levels[3 * j + e] == 4 && z.y.h != 0;
            for (int k = 0; k < order; ++k) {
                const uint node = 3 * (rows * patch + e * uint(order) + uint(k));
                Pair d[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = uint(order) * (row + c) + uint(k);
                    d[c] = narrow(wide(load(sx + i), sx_low[i]) - t[c]);
                }
                const Pair x = alpha * (load(frame) * d[0] + load(frame + 3) * d[1] + load(frame + 6) * d[2]),
                           y = alpha * (load(frame + 1) * d[0] + load(frame + 4) * d[1] + load(frame + 7) * d[2]),
                           w = alpha * (load(frame + 2) * d[0] + load(frame + 5) * d[1] + load(frame + 8) * d[2]);
                const Pair d0 = load(deriv + node), d1 = load(deriv + node + 1), d2 = load(deriv + node + 2);
                const Pair xx = x * x, yy = y * y, ww = w * w, xy = x * y, xw = x * w, yw = y * w;
                const Pair inv = reciprocal(root(xx + yy + ww));
                const device float2 *field = fields + 4 * (h + uint(k));
                const Three<Pair> v1 = products(d0, d1, d2, l0, l1, l2, l3);
                const Three<Pair> v3 = products(xy * d1 + xw * d2 - (yy + ww) * d0, xy * d0 + yw * d2 - (xx + ww) * d1,
                                                xw * d0 + yw * d1 - (xx + yy) * d2, load(field), load(field + 1),
                                                load(field + 2), load(field + 3));
                const Pair a = load(w1 + h + k), first = inv * a,
                           third = (inv * inv * inv) * (swap ? a : load(w3 + h + k));
                s1[0] = s1[0] + v1.x * first;
                s1[1] = s1[1] + v1.y * first;
                s1[2] = s1[2] + v1.z * first;
                s3[0] = s3[0] + v3.x * third;
                s3[1] = s3[1] + v3.y * third;
                s3[2] = s3[2] + v3.z * third;
            }
            if (!swap) continue;
            const Projection p = swap_projection(order, patch, j, e, z, w1, w3, deriv, frame, line, sx, sx_low, coeff,
                                                 coeff_low, tx, tx_low, arguments);
            Complex fz[4] = {none, none, none, none};
            for (uint c = 0; c < 4; ++c) {
                for (int k = 0; k < order; ++k) fz[c] = fz[c] + load(fields + 4 * (h + uint(k)) + c) * p.cardinal[k];
                fz[c] = fz[c] * p.scale;
            }
            const Three<Complex> more = products(p.proj[0], p.proj[1], p.proj[2], fz[0], fz[1], fz[2], fz[3]);
            s3[0] = s3[0] + more.x.y;
            s3[1] = s3[1] + more.y.y;
            s3[2] = s3[2] + more.z.y;
        }
        const Pair two_pi = Pair{arguments.two_pi.x, arguments.two_pi.y},
                   angle = self[j] ? load(omega + j) + two_pi : load(omega + j);
        Pair local[3];
        for (uint c = 0; c < 3; ++c) local[c] = s1[c] + s3[c] + load(l + c) * angle;
        for (uint c = 0; c < 3; ++c) {
            const Pair value = factor * (load(frame + 3 * c) * local[0] + load(frame + 3 * c + 1) * local[1] +
                                         load(frame + 3 * c + 2) * local[2]);
            values[3 * j + c] = float2(value.h, value.l);
        }
    }
}

// The shared arguments are at the DLP's indices.
#define CONTRACT_SLPN_KERNEL(name, order)                                                                   \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],         \
                     const device float2 *fields [[buffer(2)]], const device float2 *linear [[buffer(4)]],  \
                     const device float2 *w1 [[buffer(6)]], const device float2 *w3 [[buffer(7)]],          \
                     const device float2 *omega [[buffer(8)]], const device float4 *roots [[buffer(9)]],    \
                     const device int *levels [[buffer(10)]], const device float2 *deriv [[buffer(11)]],    \
                     const device float2 *frames [[buffer(12)]], const device float2 *line [[buffer(13)]],  \
                     const device float2 *sx [[buffer(14)]], const device float *sx_low [[buffer(15)]],     \
                     const device float2 *coeff [[buffer(16)]], const device float *coeff_low [[buffer(17)]], \
                     const device float2 *tx [[buffer(18)]], const device float *tx_low [[buffer(19)]],     \
                     device float2 *values [[buffer(20)]], constant Arguments &arguments [[buffer(21)]],    \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        contract_slpn(order, offsets, self, fields, linear, w1, w3, omega, roots, levels, deriv, frames,    \
                      line, sx, sx_low, coeff, coeff_low, tx, tx_low, values, arguments, patch, lane);      \
    }

CONTRACT_SLPN_KERNEL(contract16_slpn, 16)
CONTRACT_SLPN_KERNEL(contract24_slpn, 24)

// alpha R v, a vector turned into the patch frame, in three floats: v is an
// FP64 difference or tangent exactly and the frame's pairs are taken as they
// are. DLPn's sum takes its nodes less the target and its tangents this way.
static inline Three<Triple> turned(const device float2 *frame, Triple v0, Triple v1, Triple v2)
{
    const Triple alpha = wide(load(frame + 12), 0);
    return Three<Triple>{
        alpha * (wide(load(frame), 0) * v0 + wide(load(frame + 3), 0) * v1 + wide(load(frame + 6), 0) * v2),
        alpha * (wide(load(frame + 1), 0) * v0 + wide(load(frame + 4), 0) * v1 + wide(load(frame + 7), 0) * v2),
        alpha * (wide(load(frame + 2), 0) * v0 + wide(load(frame + 5), 0) * v1 + wide(load(frame + 8), 0) * v2)};
}

// r x d from the three floats. An edge node less a target near the edge is
// nearly along the tangent: the product is far smaller than |r||d|, and a
// pair's rounding of either factor shows in it.
static inline Three<Pair> cross(Three<Triple> r, Three<Triple> d)
{
    return Three<Pair>{narrow(r.y * d.z - r.z * d.y), narrow(r.z * d.x - r.x * d.z), narrow(r.x * d.y - r.y * d.x)};
}

// The swap edges of DLPn, after project_swaps of rrq16_close.cu, once for all
// densities. An edge whose slot(3,pairs) is not negative has a nonreal root z
// and takes the 1/R weights at its nodes for every power, and the remainders
// at z, with w for t - conj z and v for t - z:
//   Im(N3(z) sum (w3 - w1) w/R^3)/Im z,
//   Im(N5(z) sum (w5 - w1) w/R^5 + B(z) sum (w3 - w1) |v|^2 w/R^5)/Im z,
//   B = (N5' - Im N5/Im z)/(2i Im z),
// for a third-power numerator N3 and the fifth power's N5 = 3 r_c b.F, with
// b = r x (r x d) and the prime along the edge. r, d and F are interpolated to
// z on their own, r as in swap_projection, and r.r = 0 there. To stay in a
// float's range r(z) is taken over Im z, near one in size, and the fifth
// power's sums in lengths times the power of two sc, near one over the
// distance to the nearest node. Beyond an edge's end z may be real up to
// rounding, and r vanishes there. If |Im z| is under near_real, the imaginary
// parts at z are Im z times the derivatives, which rounding does not reach.
// |Im z| is also kept above lowest times the distance to the end. That changes
// the sums by the square of lowest, and b keeps its term -(r.r) d, no longer
// zero. Out, in the patch frame, with every weight included:
//   cubic(2,3,order,slots), the node's vector T with sum T.F_c for the dot;
//   jacobian(2,9*order+12,slots), D(3,3) with sum_l D(l,c) F_l at each node,
//   then U(3,3) with sum_l U(l,c) l_l and the solid angle's J(3).
// local_deriv holds the setup's tangents in the frame and deriv with
// deriv_low those in the caller's axes; the other arguments are contract's.
constant float near_real = 0x1p-22f, lowest = 0x1p-20f;

// What project_swaps and the Stokes DLPn's edge term take at the root z of a
// swapped edge, in the patch frame. p has the cardinals at z with their common
// scale included, and dy. r and rp are r(z) over Im z and the derivative of r
// at z, dp that of the tangent and slopes those of the cardinals, whose sum is
// zero: anchor is the largest cardinal's node. For numerators N3 = y^2 A and
// N5 = y^3 B with N5' = y^2 C, y = Im z, the remainders are Im(y moment A) and
// three times the fifth power's Im(value5 B + slope5 C), the 3 included.
//
// The moments take the powers of 1/R at the nodes, as project_swaps states
// them. With ratio they take those of 1/|t - z| instead, and the numerators the
// powers of H = R^2/|t - z|^2 at z, interpolated on its own with its
// derivative, as lp16_sto3ddlpn_closepanel_r64 does: H is far smoother along a
// curved edge than H^(-5/2).
struct Fifth {
    Projection p;
    Complex slopes[largest_order], r[3], rp[3], dp[3], moment, value5, slope5;
    Pair y;
    uint anchor;
    bool flat;
};

// 1/sqrt(a) for a with a positive real part of ordinary size: a float's root
// and one Newton step.
static inline Complex inverse_root(Complex a)
{
    const float size = sqrt(a.x.h * a.x.h + a.y.h * a.y.h), x = sqrt(0.5f * (size + a.x.h)), y = 0.5f * a.y.h / x;
    const Complex first = Complex{Pair{x / size, 0}, Pair{-y / size, 0}}, square = a * (first * first);
    return 0.5f * (first * Complex{Pair{3, 0} - square.x, -square.y});
}

static Fifth fifth_projection(bool ratio, int order, uint patch, uint j, uint e, float4 q, const device float2 *w1,
                              const device float2 *w3, const device float2 *w5, const device float2 *local_deriv,
                              const device float2 *frame, const device float2 *line, const device float2 *sx,
                              const device float *sx_low, const device float2 *coeff, const device float *coeff_low,
                              const device float2 *tx, const device float *tx_low, constant Arguments &arguments)
{
    const uint rows = uint(3 * order), n = uint(order), h = rows * j + e * n, row = (3 * patch + e) * 3,
               node = 3 * (rows * patch + e * n);
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    const Pair alpha = load(frame + 12);
    const float beyond = (fabs(q.x) - 1) + (q.x > 0 ? q.y : -q.y);
    const Complex z = Complex{Pair{q.x, q.y}, fabs(q.z) < lowest * beyond ? Pair{copysign(lowest * beyond, q.z), 0}
                                                                         : Pair{q.z, q.w}};
    Fifth f;
    f.flat = beyond > 0 && fabs(q.z) < near_real;
    f.y = z.y;
    f.p = swap_projection(order, patch, j, e, z, w1, w3, local_deriv, frame, line, sx, sx_low, coeff, coeff_low, tx,
                          tx_low, arguments);
    thread Projection &p = f.p;
    Triple t[3];
    for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
    // The fifth power's two moments, the cardinals at z and the sum of
    // cardinal/(z - t).
    Complex m5 = none, m35 = none, slope = none;
    Pair H[largest_order];
    f.anchor = 0;
    float largest = 0, nearest = INFINITY;
    for (uint k = 0; k < n; ++k) {
        float size = 0;
        for (uint c = 0; c < 3; ++c)
            size = max(size, fabs(narrow(wide(load(sx + n * (row + c) + k), sx_low[n * (row + c) + k]) - t[c]).h));
        nearest = min(nearest, ratio ? max(fabs(z.x.h - arguments.gl[k].x), fabs(z.y.h)) : size);
    }
    const float sc = scale_of(nearest);
    for (uint k = 0; k < n; ++k) {
        Triple b[3];
        for (uint c = 0; c < 3; ++c) {
            const uint i = n * (row + c) + k;
            b[c] = wide(load(sx + i), sx_low[i]) - t[c];
        }
        const Three<Triple> wide_r = turned(frame, b[0], b[1], b[2]);
        const Pair r[3] = {narrow(wide_r.x), narrow(wide_r.y), narrow(wide_r.z)},
                   inv = reciprocal(root(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])), first = load(w1 + h + k);
        const Pair v = narrow(wide(z.x, 0) - Triple{arguments.gl[k].x, arguments.gl[k].y, arguments.gl_low[k]});
        const Pair sv = sc * v, sy = sc * z.y,
                   near = ratio ? reciprocal(root(sv * sv + sy * sy)) : (1 / sc) * inv;
        if (ratio) {
            const Pair part = near * reciprocal((1 / sc) * inv);
            H[k] = part * part;
        }
        const Pair five = ((((load(w5 + h + k) - first) * near) * near) * near) * near * near,
                   third = ((((load(w3 + h + k) - first) * near) * near) * near) * ((sv * near) * (sv * near) +
                                                                                    (sy * near) * (sy * near));
        m5 = m5 + Complex{-(sv * five), sy * five};
        m35 = m35 + Complex{-(sv * third), sy * third};
        p.cardinal[k] = p.cardinal[k] * p.scale;
        slope = slope + p.cardinal[k] * reciprocal(Complex{v, z.y});
        const float size = max(fabs(p.cardinal[k].x.h), fabs(p.cardinal[k].y.h));
        if (size > largest) {
            largest = size;
            f.anchor = k;
        }
    }
    // The derivatives of the cardinals, of r and of d at z. They sum
    // to zero: the anchor's, the largest, is less the others', and
    // the samples are taken less the anchor's.
    Complex u[3] = {none, none, none}, last = none;
    for (uint c = 0; c < 3; ++c) f.dp[c] = none;
    for (uint k = 0; k < n; ++k) {
        if (k == f.anchor) continue;
        const Pair v = narrow(wide(z.x, 0) - Triple{arguments.gl[k].x, arguments.gl[k].y, arguments.gl_low[k]});
        const Complex s = p.cardinal[k] * (slope - reciprocal(Complex{v, z.y}));
        f.slopes[k] = s;
        last = last - s;
        for (uint c = 0; c < 3; ++c) {
            const uint i = n * (row + c);
            u[c] = u[c] + (load(line + i + k) - load(line + i + f.anchor)) * s;
            f.dp[c] = f.dp[c] + (load(local_deriv + node + 3 * k + c) - load(local_deriv + node + 3 * f.anchor + c)) * s;
        }
    }
    f.slopes[f.anchor] = last;
    for (uint c = 0; c < 3; ++c) u[c].x = u[c].x + load(coeff + 16 * (row + c) + 1);
    for (uint c = 0; c < 3; ++c)
        f.rp[c] = alpha * (load(frame + c) * u[0] + load(frame + 3 + c) * u[1] + load(frame + 6 + c) * u[2]);
    if (f.flat) {
        for (uint c = 0; c < 3; ++c) {
            p.r[c].y = z.y * f.rp[c].x;
            p.dy[c].y = z.y * f.dp[c].x;
        }
        for (uint k = 0; k < n; ++k) p.cardinal[k].y = z.y * f.slopes[k].x;
    }
    const Pair inv = reciprocal(z.y);
    for (uint c = 0; c < 3; ++c) f.r[c] = inv * p.r[c];
    // The moments with the powers of Im z that r and b leave, and sc^2,
    // which the scaled lengths leave.
    const Pair sy = sc * z.y, back = Pair{3 * sc * sc, 0};
    f.moment = z.y * p.moment;
    f.value5 = back * Complex{sy * (sy * m5.x) + 0.5f * m35.x, sy * (sy * m5.y)};
    f.slope5 = back * Complex{0.5f * m35.y, -(0.5f * m35.x)};
    if (ratio) {
        Complex hz = none, hp = none;
        for (uint k = 0; k < n; ++k) {
            hz = hz + H[k] * p.cardinal[k];
            hp = hp + (H[k] - H[f.anchor]) * f.slopes[k];
        }
        const Complex one = inverse_root(hz), square = one * one, third = one * square, fifth = third * square;
        f.moment = Pair{sc * sc, 0} * (m35 * third);
        f.value5 = fifth * (f.value5 - 2.5f * (z.y * (hp * square * f.slope5)));
        f.slope5 = fifth * f.slope5;
    }
    return f;
}

static void project_swaps(int order, const device int *offsets, const device int *slot, const device float4 *roots,
                          const device float2 *w1, const device float2 *w3, const device float2 *w5,
                          const device float2 *local_deriv, const device float2 *deriv, const device float *deriv_low,
                          const device float2 *frames, const device float2 *line, const device float2 *sx,
                          const device float *sx_low, const device float2 *coeff, const device float *coeff_low,
                          const device float2 *tx, const device float *tx_low, device float2 *cubic,
                          device float2 *jacobian, constant Arguments &arguments, uint patch, uint lane)
{
    const uint rows = uint(3 * order), n = uint(order), end = uint(offsets[patch + 1]);
    const Pair zero = Pair{0, 0};
    const Complex none = Complex{zero, zero};
    const device float2 *frame = frames + 13 * patch;
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS)
        for (uint e = 0; e < 3; ++e) {
            const int id = slot[3 * j + e];
            if (id < 0) continue;
            device float2 *T = cubic + 3 * n * uint(id), *D = jacobian + (9 * n + 12) * uint(id);
            const uint h = rows * j + e * n, row = (3 * patch + e) * 3, node = 3 * (rows * patch + e * n);
            Fifth f = fifth_projection(false, order, patch, j, e, roots[3 * j + e], w1, w3, w5, local_deriv, frame, line, sx,
                                       sx_low, coeff, coeff_low, tx, tx_low, arguments);
            thread Projection &p = f.p;
            const Pair y = f.y;
            Triple t[3];
            for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
            // The nodes' own terms.
            Pair U[9] = {zero, zero, zero, zero, zero, zero, zero, zero, zero}, J[3] = {zero, zero, zero};
            for (uint k = 0; k < n; ++k) {
                Triple b[3], g[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = n * (row + c) + k;
                    b[c] = wide(load(sx + i), sx_low[i]) - t[c];
                    g[c] = wide(load(deriv + node + 3 * k + c), deriv_low[node + 3 * k + c]);
                }
                const Three<Triple> wide_r = turned(frame, b[0], b[1], b[2]), wide_d = turned(frame, g[0], g[1], g[2]);
                const Three<Pair> product = cross(wide_r, wide_d);
                const Pair r[3] = {narrow(wide_r.x), narrow(wide_r.y), narrow(wide_r.z)},
                           d[3] = {narrow(wide_d.x), narrow(wide_d.y), narrow(wide_d.z)},
                           xd[3] = {product.x, product.y, product.z};
                const Pair rt = r[0] * d[0] + r[1] * d[1] + r[2] * d[2],
                           inv = reciprocal(root(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])),
                           first = load(w1 + h + k), base = ((first * inv) * inv) * inv, base5 = (3.0f * base * inv) * inv;
                // b = r x (r x d), without the cancellation of r (r.d) - R^2 d.
                const Pair bv[3] = {r[1] * xd[2] - r[2] * xd[1], r[2] * xd[0] - r[0] * xd[2], r[0] * xd[1] - r[1] * xd[0]};
                for (uint c = 0; c < 3; ++c) {
                    const Pair own = base * bv[c];
                    T[3 * k + c] = float2(own.h, own.l);
                    J[c] = J[c] + base * xd[c];
                    for (uint l = 0; l < 3; ++l) {
                        Pair third = 2.0f * (r[c] * d[l]) - d[c] * r[l];
                        if (c == l) third = third - rt;
                        const Pair value = base * third + base5 * (r[c] * bv[l]);
                        D[9 * k + 3 * c + l] = float2(value.h, value.l);
                        U[3 * c + l] = U[3 * c + l] + base * (r[c] * d[l]);
                    }
                }
            }
            // r, b and b' over Im z, its square and itself.
            thread const Complex *r = f.r, *rp = f.rp, *dp = f.dp;
            Complex x[3], b[3], db[3], rd = none, rdp = none, rrp = none, rr = none;
            for (uint c = 0; c < 3; ++c) {
                const uint a = (c + 1) % 3, o = (c + 2) % 3;
                x[c] = r[a] * p.dy[o] - r[o] * p.dy[a];
                rd = rd + r[c] * p.dy[c];
                rdp = rdp + rp[c] * p.dy[c] + y * (r[c] * dp[c]);
                rrp = rrp + r[c] * rp[c];
                if (f.flat) rr = rr + r[c] * r[c];
            }
            for (uint c = 0; c < 3; ++c) {
                b[c] = r[c] * rd - rr * p.dy[c];
                db[c] = rp[c] * rd + r[c] * rdp - 2.0f * (rrp * p.dy[c]) - y * (rr * dp[c]);
            }
            Complex P[9], Q[9];
            for (uint c = 0; c < 3; ++c) {
                p.proj[c] = y * (f.moment * b[c]);
                J[c] = J[c] + (f.moment * x[c]).y;
                for (uint l = 0; l < 3; ++l) {
                    Complex third = 2.0f * (r[c] * p.dy[l]) - p.dy[c] * r[l];
                    if (c == l) third = third - rd;
                    P[3 * c + l] = f.moment * third + f.value5 * (r[c] * b[l]) + f.slope5 * (rp[c] * b[l] + r[c] * db[l]);
                    Q[3 * c + l] = y * (f.slope5 * (r[c] * b[l]));
                    U[3 * c + l] = U[3 * c + l] + (f.moment * (r[c] * p.dy[l])).y;
                }
            }
            for (uint k = 0; k < n; ++k) {
                for (uint c = 0; c < 3; ++c) {
                    const Pair value = load(T + 3 * k + c) + (p.cardinal[k] * p.proj[c]).y;
                    T[3 * k + c] = float2(value.h, value.l);
                }
                for (uint c = 0; c < 9; ++c) {
                    const Pair value = load(D + 9 * k + c) + (p.cardinal[k] * P[c] + f.slopes[k] * Q[c]).y;
                    D[9 * k + c] = float2(value.h, value.l);
                }
            }
            for (uint c = 0; c < 9; ++c) D[9 * n + c] = float2(U[c].h, U[c].l);
            for (uint c = 0; c < 3; ++c) D[9 * n + 9 + c] = float2(J[c].h, J[c].l);
        }
}

#define PROJECT_SWAPS_KERNEL(name, order)                                                                   \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *slot [[buffer(1)]],         \
                     const device float4 *roots [[buffer(2)]], const device float2 *w1 [[buffer(3)]],       \
                     const device float2 *w3 [[buffer(4)]], const device float2 *w5 [[buffer(5)]],          \
                     const device float2 *local_deriv [[buffer(6)]], const device float2 *deriv [[buffer(7)]], \
                     const device float *deriv_low [[buffer(8)]], const device float2 *frames [[buffer(9)]], \
                     const device float2 *line [[buffer(10)]], const device float2 *sx [[buffer(11)]],      \
                     const device float *sx_low [[buffer(12)]], const device float2 *coeff [[buffer(13)]],  \
                     const device float *coeff_low [[buffer(14)]], const device float2 *tx [[buffer(15)]],  \
                     const device float *tx_low [[buffer(16)]], device float2 *cubic [[buffer(17)]],        \
                     device float2 *jacobian [[buffer(18)]], constant Arguments &arguments [[buffer(19)]],  \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        project_swaps(order, offsets, slot, roots, w1, w3, w5, local_deriv, deriv, deriv_low, frames, line, \
                      sx, sx_low, coeff, coeff_low, tx, tx_low, cubic, jacobian, arguments, patch, lane);   \
    }

PROJECT_SWAPS_KERNEL(project_swaps16, 16)
PROJECT_SWAPS_KERNEL(project_swaps24, 24)

// DLPn, the DLP's target gradient, after lp16_lap3ddlpn_closepanel_r64, with
// the edge integrands formed here as contract_dlpn of rrq16_close.cu forms
// them. With r a node less the target, d its tangent, R = |r|, F the node's
// field, l the fit's three linear terms and l_c those of its target
// derivative c (linear(2,4,0:3,pairs), the fourth of each set its gas),
// component c of the pair's sum in the patch frame is
//   sum (d.l_c) w1/R + sum (dot_c + r_c d.l - F_c r.d - d_c r.F + 2 r_c d.F) w3/R^3
//     + sum 3 r_c ((r.d)(r.F) - R^2 d.F) w5/R^5
//     + gas_c (omega + 2 pi self) + gas sum (r x d)_c w3/R^3,
// the last sum the solid angle's gradient in the frame. On a swap edge, one
// with a slot, the dot is already weighted and the other terms but the first
// are project_swaps' D F, U l and J. The frame's rotation turns the sum back,
// times -alpha/(4 pi). field and dot(2,3,rows,pairs) are the fused kernel's;
// w5(2,rows,pairs) has w1's layout; values(2,3,pairs) out. deriv and
// deriv_low are the tangents in the caller's axes in three floats, where the
// other sums take the setup's tangents in the frame: r and d are turned into
// the frame in three floats, r x d is formed from those, and
// (r.d)(r.F) - R^2 d.F is taken as -(r x d).(r x F). The other arguments are
// contract_slpn's.
static void contract_dlpn(int order, const device int *offsets, const device int *self, const device float2 *field,
                          const device float2 *dot, const device float2 *linear, const device float2 *w1,
                          const device float2 *w3, const device float2 *w5, const device float2 *omega,
                          const device int *slot, const device float2 *jacobian, const device float2 *deriv,
                          const device float *deriv_low, const device float2 *frames, const device float2 *sx,
                          const device float *sx_low, const device float2 *tx, const device float *tx_low,
                          device float2 *values, constant Arguments &arguments, uint patch, uint lane)
{
    const uint rows = uint(3 * order), end = uint(offsets[patch + 1]);
    const device float2 *frame = frames + 13 * patch;
    const Pair alpha = load(frame + 12);
    // scale is -1/(4 pi).
    const Pair factor = Pair{arguments.scale.x, arguments.scale.y} * alpha;
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS) {
        Pair l[16];
        for (uint i = 0; i < 16; ++i) l[i] = load(linear + 16 * j + i);
        Triple t[3];
        for (uint c = 0; c < 3; ++c) t[c] = wide(load(tx + 3 * j + c), tx_low[3 * j + c]);
        Pair total[3] = {Pair{0, 0}, Pair{0, 0}, Pair{0, 0}}, gradomega[3] = {Pair{0, 0}, Pair{0, 0}, Pair{0, 0}};
        for (uint e = 0; e < 3; ++e) {
            const uint h = rows * j + e * uint(order), row = (3 * patch + e) * 3;
            // An edge with a slot is a level-4 one with a nonreal root.
            const int id = slot[3 * j + e];
            const device float2 *D = jacobian + (9 * order + 12) * uint(max(id, 0));
            if (id >= 0)
                for (uint c = 0; c < 3; ++c) {
                    const device float2 *u = D + 9 * order + 3 * c;
                    total[c] = total[c] + load(u) * l[0] + load(u + 1) * l[1] + load(u + 2) * l[2];
                    gradomega[c] = gradomega[c] + load(D + 9 * order + 9 + c);
                }
            for (int k = 0; k < order; ++k) {
                const uint node = 3 * (rows * patch + e * uint(order) + uint(k));
                Triple b[3], g[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = uint(order) * (row + c) + uint(k);
                    b[c] = wide(load(sx + i), sx_low[i]) - t[c];
                    g[c] = wide(load(deriv + node + c), deriv_low[node + c]);
                }
                const Three<Triple> wide_r = turned(frame, b[0], b[1], b[2]), wide_d = turned(frame, g[0], g[1], g[2]);
                const Pair r[3] = {narrow(wide_r.x), narrow(wide_r.y), narrow(wide_r.z)},
                           d[3] = {narrow(wide_d.x), narrow(wide_d.y), narrow(wide_d.z)};
                const device float2 *at = field + 3 * (h + uint(k)), *with = dot + 3 * (h + uint(k));
                const Pair f[3] = {load(at), load(at + 1), load(at + 2)};
                const Pair rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2], inv = reciprocal(root(rr)),
                           a = load(w1 + h + k), a1 = a * inv;
                if (id >= 0) {
                    const device float2 *m = D + 9 * k;
                    for (uint c = 0; c < 3; ++c)
                        total[c] = total[c] + (d[0] * l[4 * c + 4] + d[1] * l[4 * c + 5] + d[2] * l[4 * c + 6]) * a1 +
                                   load(with + c) + load(m + 3 * c) * f[0] + load(m + 3 * c + 1) * f[1] +
                                   load(m + 3 * c + 2) * f[2];
                    continue;
                }
                const Three<Pair> product = cross(wide_r, wide_d);
                const Pair xd[3] = {product.x, product.y, product.z};
                const Pair rt = r[0] * d[0] + r[1] * d[1] + r[2] * d[2],
                           rf = r[0] * f[0] + r[1] * f[1] + r[2] * f[2], tf = d[0] * f[0] + d[1] * f[1] + d[2] * f[2],
                           tl = d[0] * l[0] + d[1] * l[1] + d[2] * l[2];
                // -(r x d).(r x F), which is (r.d)(r.F) - R^2 d.F without its cancellation.
                const Pair bf = -(xd[0] * (r[1] * f[2] - r[2] * f[1]) + xd[1] * (r[2] * f[0] - r[0] * f[2]) +
                                  xd[2] * (r[0] * f[1] - r[1] * f[0]));
                // The weights over the powers of R one factor at a time: a
                // fifth weight goes like R^5 over the fourth power of the
                // target's distance from the edge, and 1/R^5 alone may leave
                // the float range.
                const Pair a3 = ((load(w3 + h + k) * inv) * inv) * inv;
                const Pair a5 = (3.0f * bf) * ((((load(w5 + h + k) * inv) * inv) * inv) * inv * inv);
                for (uint c = 0; c < 3; ++c) {
                    gradomega[c] = gradomega[c] + xd[c] * a3;
                    const Pair g1 = d[0] * l[4 * c + 4] + d[1] * l[4 * c + 5] + d[2] * l[4 * c + 6];
                    const Pair g3 = load(with + c) + r[c] * tl - f[c] * rt - d[c] * rf + 2.0f * (r[c] * tf);
                    total[c] = total[c] + g1 * a1 + g3 * a3 + r[c] * a5;
                }
            }
        }
        const Pair two_pi = Pair{arguments.two_pi.x, arguments.two_pi.y},
                   angle = self[j] ? load(omega + j) + two_pi : load(omega + j);
        Pair local[3];
        for (uint c = 0; c < 3; ++c) local[c] = total[c] + l[4 * c + 7] * angle + l[3] * gradomega[c];
        for (uint c = 0; c < 3; ++c) {
            const Pair value = factor * (load(frame + 3 * c) * local[0] + load(frame + 3 * c + 1) * local[1] +
                                         load(frame + 3 * c + 2) * local[2]);
            values[3 * j + c] = float2(value.h, value.l);
        }
    }
}

// The shared arguments are at the DLP's indices; w5 is at f0's, slot and
// jacobian are project_swaps', and deriv and deriv_low(3,rows,patches) are the
// tangents in the caller's axes.
#define CONTRACT_DLPN_KERNEL(name, order)                                                                   \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],         \
                     const device float2 *field [[buffer(2)]], const device float2 *dot [[buffer(3)]],      \
                     const device float2 *linear [[buffer(4)]], const device float2 *w5 [[buffer(5)]],      \
                     const device float2 *w1 [[buffer(6)]], const device float2 *w3 [[buffer(7)]],          \
                     const device float2 *omega [[buffer(8)]], const device float2 *deriv [[buffer(11)]],   \
                     const device float2 *frames [[buffer(12)]], const device float2 *sx [[buffer(14)]],    \
                     const device float *sx_low [[buffer(15)]], const device float2 *tx [[buffer(18)]],     \
                     const device float *tx_low [[buffer(19)]], device float2 *values [[buffer(20)]],       \
                     constant Arguments &arguments [[buffer(21)]], const device float *deriv_low [[buffer(22)]], \
                     const device int *slot [[buffer(23)]], const device float2 *jacobian [[buffer(24)]],   \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                       \
        contract_dlpn(order, offsets, self, field, dot, linear, w1, w3, w5, omega, slot, jacobian, deriv,   \
                      deriv_low, frames, sx, sx_low, tx, tx_low, values, arguments, patch, lane);           \
    }

CONTRACT_DLPN_KERNEL(contract16_dlpn, 16)
CONTRACT_DLPN_KERNEL(contract24_dlpn, 24)

// result(2,components,targets) += each target's pair values(2,components,pairs)
// in the order of pair, its zero-based pair indices from start(targets+1).
// With add zero the sum replaces result.
struct Gather {
    uint targets;
    int add;
};

template <int components>
static inline void gather_values(const device int *start, const device int *pair, const device float2 *values,
                                 device float2 *result, constant Gather &arguments, uint target)
{
    if (target >= arguments.targets) return;
    for (uint c = 0; c < uint(components); ++c) {
        Pair total = arguments.add ? load(result + uint(components) * target + c) : Pair{0, 0};
        for (int i = start[target]; i < start[target + 1]; ++i)
            total = total + load(values + uint(components) * uint(pair[i]) + c);
        result[uint(components) * target + c] = float2(total.h, total.l);
    }
}

kernel void gather(const device int *start [[buffer(0)]], const device int *pair [[buffer(1)]],
                   const device float2 *values [[buffer(2)]], device float2 *result [[buffer(3)]],
                   constant Gather &arguments [[buffer(4)]], uint target [[thread_position_in_grid]])
{
    gather_values<1>(start, pair, values, result, arguments, target);
}

// The three components of SLPn and of DLPn.
kernel void gather_slpn(const device int *start [[buffer(0)]], const device int *pair [[buffer(1)]],
                        const device float2 *values [[buffer(2)]], device float2 *result [[buffer(3)]],
                        constant Gather &arguments [[buffer(4)]], uint target [[thread_position_in_grid]])
{
    gather_values<3>(start, pair, values, result, arguments, target);
}
