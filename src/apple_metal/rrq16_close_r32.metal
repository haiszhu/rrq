// The last step of the local Laplace DLP, SLP, SLPn and DLPn in FP32, after the
// float instantiation of src/linux_cuda/rrq16_close.cu: each close pair's sum
//   -(sum g1 w1 + sum g3 w3 + gas (omega + 2 pi self))/(4 pi),
// or for the SLP, with alpha the scale of the patch's frame,
//   (sum g1 w1 + sum g3 w3 + gas (omega + 2 pi self))/(4 pi alpha),
// with the cubic remainder of each swap edge, one source patch per
// threadgroup, then the ordered gather onto the targets.
// Eight lanes of a SIMD group share a pair, each taking every eighth of its
// 48 or 72 edge nodes. SLPn, the SLP's target gradient, contracts its fields
// with the edge geometry first, one thread a pair (contract_slpn below).
// DLPn, the DLP's target gradient, does the same with its field, dot and
// linear terms and the fifth power's weights (contract_dlpn below).
// The products and the sum over a target's pairs are
// compensated: the pragma keeps the residual arithmetic as written, as
// --fmad=false does for the CUDA kernel. The host supplies THREADS (threads
// in a threadgroup, a multiple of 32).
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

constant uint width = 8;  // lanes that share one pair
constant uint lanes = 32; // threads in a SIMD group

struct Sum {
    float value, correction;
    void add(float x)
    {
        const float y = x - correction, next = value + y;
        correction = (next - value) - y;
        value = next;
    }
};

// Three left quaternion products: with f = (a,b,c,d) the vector parts of v's
// are (d,-c,b), (c,d,-a) and (-b,a,d), for the real contractions and for the
// complex fields at a nonreal edge root.
struct Complex {
    float x, y;
};

static inline Complex operator+(Complex a, Complex b)
{
    return Complex{a.x + b.x, a.y + b.y};
}

static inline Complex operator-(Complex a, Complex b)
{
    return Complex{a.x - b.x, a.y - b.y};
}

static inline Complex operator*(Complex a, Complex b)
{
    return Complex{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

static inline Complex operator*(Complex a, float b)
{
    return Complex{a.x * b, a.y * b};
}

template <typename T>
struct Three {
    T x, y, z;
};

template <typename T>
static inline Three<T> products(T v0, T v1, T v2, T f0, T f1, T f2, T f3)
{
    return Three<T>{v0 * f3 - v1 * f2 + v2 * f1, v0 * f2 + v1 * f3 - v2 * f0, v1 * f0 - v0 * f1 + v2 * f3};
}

// Node k's cardinal value at the root, before the common scale: lambda are
// the Gauss nodes' barycentric weights up to a factor.
static inline Complex cardinal(const device float *gl, const device float *wgl, Complex root, int k)
{
    const Complex delta = Complex{root.x - gl[k], -root.y};
    const float lambda = (k % 2 ? 1.0f : -1.0f) * sqrt((1.0f - gl[k] * gl[k]) * wgl[k]);
    return delta * (lambda / (delta.x * delta.x + delta.y * delta.y));
}

// 1/(z - gl(k)).
static inline Complex reciprocal_node(const device float *gl, Complex root, int k)
{
    const Complex delta = Complex{root.x - gl[k], -root.y};
    return delta * (1.0f / (delta.x * delta.x + delta.y * delta.y));
}

// lap3d_close.f90: swap_projection, after cubic_remainder of rrq16_close.cu.
// Interpolate the factors of the numerator separately, retaining the two
// small factors of r at z: the projection whose product with the fields at z
// is the remainder, and its factors r, dy and moment. edge, deriv, w1 and w3
// are the edge's and tx the target's.
struct Projection {
    Complex scale, proj[3], r[3], dy[3], moment;
};

static inline Projection swap_projection(int n, const device float *edge, const device float *deriv,
                                         const device float *tx, const device float *w1, const device float *w3,
                                         Complex root, const device float *gl, const device float *wgl)
{
    const Complex none = Complex{0, 0};
    Projection p;
    Complex rz[3] = {none, none, none}, tz[3] = {none, none, none}, moment = none, sum = none;
    for (int k = 0; k < n; ++k) {
        const Complex delta = Complex{root.x - gl[k], -root.y}, card = cardinal(gl, wgl, root, k);
        sum = sum + card;
        float rr = 0;
        for (int c = 0; c < 3; ++c) {
            const float r = edge[3 * k + c] - tx[c];
            rr += r * r;
            rz[c] = rz[c] + card * r;
            tz[c] = tz[c] + card * deriv[3 * k + c];
        }
        moment = moment - delta * ((w3[k] - w1[k]) / (rr * sqrt(rr)));
    }
    const float size = sum.x * sum.x + sum.y * sum.y;
    p.scale = Complex{sum.x / size, -sum.y / size};
    Complex dot = none;
    for (int c = 0; c < 3; ++c) {
        p.r[c] = rz[c] * p.scale;
        p.dy[c] = tz[c] * p.scale;
        dot = dot + p.r[c] * p.dy[c];
    }
    const Complex factor = dot * moment * (1.0f / root.y);
    for (int c = 0; c < 3; ++c) p.proj[c] = p.r[c] * factor;
    p.moment = moment * (1.0f / root.y);
    return p;
}

// The DLP and the SLP. offsets(patches+1) and self(pairs) int; g1, g3, w1 and
// w3(3n,pairs); gas and omega(pairs); values(pairs) out; frame(13,patches) for
// the SLP's scale. f0(3n,3,pairs) is the field on 1/R^3 for the remainder of
// the edges at level 4: a nonreal root takes it, and at a real root beyond the
// edge's ends r vanishes and the 1/R weights alone remain. edge and
// deriv(3,3n,patches) are the patch setup's, tx(3,pairs) the target map's;
// levels(3,pairs) int and roots(2,3,pairs); gl and wgl the Gauss rule.
template <int n, bool slp>
static void contract(const device int *offsets, const device int *self, const device float *g1,
                     const device float *g3, const device float *gas, const device float *w1,
                     const device float *w3, const device float *omega, device float *values,
                     const device float *frame, const device float *edge, const device float *deriv,
                     const device float *tx, const device int *levels, const device float *roots,
                     const device float *gl, const device float *wgl, const device float *f0, uint patch,
                     uint simd, uint lane)
{
    const uint rows = uint(3 * n);
    const uint first = uint(offsets[patch]), count = uint(offsets[patch + 1]) - first, member = lane % width;
    for (uint head = 0; head < count; head += THREADS / width) {
        // A SIMD group runs one loop: its lanes past the last pair repeat it
        // and store nothing.
        if (head + simd * (lanes / width) >= count) continue;
        const uint id = head + simd * (lanes / width) + lane / width, j = first + min(id, count - 1);
        Sum a = Sum{0, 0}, b = a;
        for (uint e = 0; e < 3; ++e) {
            const uint q = 3 * j + e;
            const device float *third =
                levels[q] == 4 && (roots[2 * q + 1] != 0 || fabs(roots[2 * q]) > 1.0f) ? w1 : w3;
            for (uint k = 0; k < uint(n); k += width) {
                const uint i = q * uint(n) + k + member;
                a.add(g1[i] * w1[i]);
                b.add(g3[i] * third[i]);
            }
        }
        // Each of the first three lanes takes one edge's remainder.
        const uint q = 3 * j + min(member, 2u), node = 3 * uint(n) * (3 * patch + min(member, 2u));
        if (member < 3 && levels[q] == 4 && roots[2 * q + 1] != 0) {
            const Complex root = Complex{roots[2 * q], roots[2 * q + 1]};
            const device float *f = f0 + rows * 3 * j + member * uint(n);
            const Projection p = swap_projection(n, edge + node, deriv + node, tx + 3 * j, w1 + q * uint(n),
                                                 w3 + q * uint(n), root, gl, wgl);
            Complex fz[3] = {Complex{0, 0}, Complex{0, 0}, Complex{0, 0}};
            for (int k = 0; k < n; ++k) {
                const Complex ell = cardinal(gl, wgl, root, k) * p.scale;
                for (uint c = 0; c < 3; ++c) fz[c] = fz[c] + ell * f[rows * c + uint(k)];
            }
            b.add((p.proj[0] * fz[0] + p.proj[1] * fz[1] + p.proj[2] * fz[2]).y);
        }
        float s1 = a.value, s3 = b.value;
        for (uint d = width / 2; d; d /= 2) {
            s1 += simd_shuffle_xor(s1, ushort(d));
            s3 += simd_shuffle_xor(s3, ushort(d));
        }
        if (member == 0 && id < count) {
            const float pi = 3.141592653589793238462643383279502884f;
            const float angle = omega[j] + (self[j] ? 2.0f * pi : 0.0f);
            const float moment = s1 + s3 + gas[j] * angle;
            values[j] = slp ? moment / (4.0f * pi * frame[13 * patch + 12]) : -moment / (4.0f * pi);
        }
    }
}

// The arguments past values are at the indices of the gradients' kernels.
#define CONTRACT_KERNEL(name, order, slp)                                                                    \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],          \
                     const device float *g1 [[buffer(2)]], const device float *g3 [[buffer(3)]],             \
                     const device float *gas [[buffer(4)]], const device float *w1 [[buffer(5)]],            \
                     const device float *w3 [[buffer(6)]], const device float *omega [[buffer(7)]],          \
                     device float *values [[buffer(8)]], const device float *frame [[buffer(9)]],            \
                     const device float *edge [[buffer(10)]], const device float *deriv [[buffer(11)]],      \
                     const device float *tx [[buffer(12)]], const device int *levels [[buffer(13)]],         \
                     const device float *roots [[buffer(14)]], const device float *gl [[buffer(15)]],        \
                     const device float *wgl [[buffer(16)]], const device float *f0 [[buffer(17)]],          \
                     uint patch [[threadgroup_position_in_grid]],                                            \
                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])  \
    {                                                                                                        \
        contract<order, slp>(offsets, self, g1, g3, gas, w1, w3, omega, values, frame, edge, deriv, tx,      \
                             levels, roots, gl, wgl, f0, patch, simd, lane);                                 \
    }

CONTRACT_KERNEL(contract16, 16, false)
CONTRACT_KERNEL(contract24, 24, false)
CONTRACT_KERNEL(contract16_slp, 16, true)
CONTRACT_KERNEL(contract24_slp, 24, true)

// Its product with the edge's four fields a node at z.
template <int n>
static inline float3 cubic_remainder(const device float *edge, const device float *deriv, const device float *tx,
                                     const device float *fields, const device float *w1, const device float *w3,
                                     Complex root, const device float *gl, const device float *wgl)
{
    const Complex none = Complex{0, 0};
    const Projection p = swap_projection(n, edge, deriv, tx, w1, w3, root, gl, wgl);
    Complex fz[4] = {none, none, none, none};
    for (int k = 0; k < n; ++k) {
        const Complex ell = cardinal(gl, wgl, root, k) * p.scale;
        for (int c = 0; c < 4; ++c) fz[c] = fz[c] + ell * fields[4 * k + c];
    }
    const Three<Complex> correction = products(p.proj[0], p.proj[1], p.proj[2], fz[0], fz[1], fz[2], fz[3]);
    return float3(correction.x.y, correction.y.y, correction.z.y);
}

// SLPn after contract_slpn of rrq16_close.cu, one thread a pair: only SLPn
// needs the vector of independent fields through the final edge contraction,
// and the frame's rotation turns the sum back. fields(4,rows,pairs) and
// linear(4,pairs) are the fused kernel's; edge and deriv(3,rows,patches),
// frame(13,patches) and tx(3,pairs) the patch setup's and the target map's;
// levels(3,pairs) int and roots(2,3,pairs); gl and wgl the Gauss rule;
// values(3,pairs) out.
template <int n>
static void contract_slpn(const device int *offsets, const device int *self, const device float *fields,
                          const device float *linear, const device float *w1, const device float *w3,
                          const device float *omega, const device float *frame, const device float *edge,
                          const device float *deriv, const device float *tx, const device int *levels,
                          const device float *roots, const device float *gl, const device float *wgl,
                          device float *values, uint patch, uint i)
{
    const float pi = 3.141592653589793238462643383279502884f;
    edge += patch * uint(9 * n);
    deriv += patch * uint(9 * n);
    frame += patch * 13;
    for (uint j = uint(offsets[patch]) + i; j < uint(offsets[patch + 1]); j += THREADS) {
        const device float *l = linear + 4 * j, *t = tx + 3 * j;
        const float f0 = l[0], f1 = l[1], f2 = l[2], f3 = -l[3];
        Sum a[3] = {Sum{0, 0}, Sum{0, 0}, Sum{0, 0}}, b[3] = {Sum{0, 0}, Sum{0, 0}, Sum{0, 0}};
        float3 local = float3(0);
        for (uint e = 0; e < 3; ++e) {
            const uint q = 3 * j + e, start = q * uint(n);
            const bool swap = levels[q] == 4 && roots[2 * q + 1] != 0;
            for (uint k = 0; k < uint(n); ++k) {
                const device float *r = edge + 3 * (e * uint(n) + k), *d = deriv + 3 * (e * uint(n) + k);
                const float x = r[0] - t[0], y = r[1] - t[1], z = r[2] - t[2];
                const float xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z;
                const float inv = 1.0f / sqrt(xx + yy + zz);
                const uint h = start + k;
                const Three<float> v1 = products(d[0], d[1], d[2], f0, f1, f2, f3);
                const Three<float> v3 = products(-(yy + zz) * d[0] + xy * d[1] + xz * d[2],
                                                 xy * d[0] - (xx + zz) * d[1] + yz * d[2],
                                                 xz * d[0] + yz * d[1] - (xx + yy) * d[2], fields[4 * h],
                                                 fields[4 * h + 1], fields[4 * h + 2], fields[4 * h + 3]);
                const float third = swap ? w1[h] : w3[h];
                a[0].add(inv * v1.x * w1[h]);
                a[1].add(inv * v1.y * w1[h]);
                a[2].add(inv * v1.z * w1[h]);
                b[0].add(inv * inv * inv * v3.x * third);
                b[1].add(inv * inv * inv * v3.y * third);
                b[2].add(inv * inv * inv * v3.z * third);
            }
            if (swap)
                local += cubic_remainder<n>(edge + 3 * e * uint(n), deriv + 3 * e * uint(n), t, fields + 4 * start,
                                            w1 + start, w3 + start, Complex{roots[2 * q], roots[2 * q + 1]}, gl, wgl);
        }
        const float angle = omega[j] + (self[j] ? 2.0f * pi : 0.0f);
        for (int c = 0; c < 3; ++c) local[c] += a[c].value + b[c].value + l[c] * angle;
        for (int c = 0; c < 3; ++c) {
            const device float *v = frame + 3 * c;
            values[3 * j + uint(c)] = (v[0] * local[0] + v[1] * local[1] + v[2] * local[2]) / (4.0f * pi);
        }
    }
}

// The shared arguments are at the DLP's indices.
#define CONTRACT_SLPN_KERNEL(name, order)                                                                    \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],          \
                     const device float *fields [[buffer(2)]], const device float *linear [[buffer(4)]],     \
                     const device float *w1 [[buffer(5)]], const device float *w3 [[buffer(6)]],             \
                     const device float *omega [[buffer(7)]], device float *values [[buffer(8)]],            \
                     const device float *frame [[buffer(9)]], const device float *edge [[buffer(10)]],       \
                     const device float *deriv [[buffer(11)]], const device float *tx [[buffer(12)]],        \
                     const device int *levels [[buffer(13)]], const device float *roots [[buffer(14)]],      \
                     const device float *gl [[buffer(15)]], const device float *wgl [[buffer(16)]],          \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                        \
        contract_slpn<order>(offsets, self, fields, linear, w1, w3, omega, frame, edge, deriv, tx, levels,  \
                             roots, gl, wgl, values, patch, lane);                                           \
    }

CONTRACT_SLPN_KERNEL(contract16_slpn, 16)
CONTRACT_SLPN_KERNEL(contract24_slpn, 24)

// The swap edges of DLPn, after project_swaps of rrq16_close.cu, once for all
// densities; the pair plan's project_swaps states the remainders. An edge
// whose slot(3,pairs) is not negative has a nonreal root z and takes the 1/R
// weights at its nodes for every power. The scales, and the treatment of a root
// that is real up to rounding, are the pair kernel's. Out, in the patch frame,
// with every weight included: cubic(3,n,slots), the node's vector T with
// sum T.F_c for the dot; jacobian(9n+12,slots), D(3,3) with sum_l D(l,c) F_l at
// each node, then U(3,3) with sum_l U(l,c) l_l and the solid angle's J(3).
constant float near_real = 0x1p-14f, lowest = 0x1p-10f;

template <int n>
static void project_swaps(const device int *offsets, const device int *slot, const device float *roots,
                          const device float *gl, const device float *wgl, const device float *edges,
                          const device float *derivs, const device float *targets, const device float *w1,
                          const device float *w3, const device float *w5, device float *cubic,
                          device float *jacobian, uint patch, uint i)
{
    const Complex none = Complex{0, 0};
    for (uint q = 3 * uint(offsets[patch]) + i; q < 3 * uint(offsets[patch + 1]); q += THREADS) {
        const int id = slot[q];
        if (id < 0) continue;
        device float *T = cubic + 3 * uint(n) * uint(id), *D = jacobian + uint(9 * n + 12) * uint(id);
        const uint h = q * uint(n), first = 3 * uint(n) * (3 * patch + q % 3);
        const device float *edge = edges + first, *deriv = derivs + first, *tx = targets + 3 * (q / 3);
        Complex root = Complex{roots[2 * q], roots[2 * q + 1]};
        const float beyond = fabs(root.x) - 1;
        const bool flat = beyond > 0 && fabs(root.y) < near_real;
        if (fabs(root.y) < lowest * beyond) root.y = copysign(lowest * beyond, root.y);
        Projection p = swap_projection(n, edge, deriv, tx, w1 + h, w3 + h, root, gl, wgl);
        float nearest = INFINITY;
        for (int k = 0; k < n; ++k) {
            const float3 r = float3(edge[3 * k] - tx[0], edge[3 * k + 1] - tx[1], edge[3 * k + 2] - tx[2]);
            nearest = min(nearest, max(fabs(r.x), max(fabs(r.y), fabs(r.z))));
        }
        const float sc = exp2(-floor(log2(nearest))), down = 1.0f / sc, beta = sc * root.y;
        float U[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, J[3] = {0, 0, 0}, largest = 0;
        Complex ell[n], m5 = none, m35 = none, slope = none;
        int anchor = 0;
        for (int k = 0; k < n; ++k) {
            const device float *y = edge + 3 * k, *d = deriv + 3 * k;
            const float r[3] = {y[0] - tx[0], y[1] - tx[1], y[2] - tx[2]};
            const float xd[3] = {r[1] * d[2] - r[2] * d[1], r[2] * d[0] - r[0] * d[2], r[0] * d[1] - r[1] * d[0]};
            // b = r x (r x d), without the cancellation of r (r.d) - R^2 d.
            const float bv[3] = {r[1] * xd[2] - r[2] * xd[1], r[2] * xd[0] - r[0] * xd[2], r[0] * xd[1] - r[1] * xd[0]};
            const float rt = r[0] * d[0] + r[1] * d[1] + r[2] * d[2];
            const float inv = 1.0f / sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            const float base = w1[h + uint(k)] * inv * inv * inv, base5 = 3.0f * base * inv * inv;
            for (int c = 0; c < 3; ++c) {
                T[3 * k + c] = base * bv[c];
                J[c] += base * xd[c];
                for (int l = 0; l < 3; ++l) {
                    const float third = 2.0f * r[c] * d[l] - d[c] * r[l] - (c == l ? rt : 0.0f);
                    D[9 * k + 3 * c + l] = base * third + base5 * r[c] * bv[l];
                    U[3 * c + l] += base * r[c] * d[l];
                }
            }
            // t - conj z is -delta, here in lengths times sc.
            const float near = down * inv;
            const Complex delta = Complex{sc * (root.x - gl[k]), -beta}, step = delta * near;
            const float five = (w5[h + uint(k)] - w1[h + uint(k)]) * near * near * near * near * near,
                        third = (w3[h + uint(k)] - w1[h + uint(k)]) * near * near * near * (step.x * step.x + step.y * step.y);
            m5 = m5 - delta * five;
            m35 = m35 - delta * third;
            ell[k] = cardinal(gl, wgl, root, k) * p.scale;
            slope = slope + ell[k] * reciprocal_node(gl, root, k);
            const float size = max(fabs(ell[k].x), fabs(ell[k].y));
            if (size > largest) {
                largest = size;
                anchor = k;
            }
        }
        // The derivatives of the cardinals, of r and of d at z: they sum to
        // zero, so the anchor's, the largest, is less the others'.
        Complex slopes[n], rp[3] = {none, none, none}, dp[3] = {none, none, none}, last = none;
        for (int k = 0; k < n; ++k) {
            if (k == anchor) continue;
            const Complex s = ell[k] * (slope - reciprocal_node(gl, root, k));
            slopes[k] = s;
            last = last - s;
            for (int c = 0; c < 3; ++c) {
                rp[c] = rp[c] + s * (edge[3 * k + c] - edge[3 * anchor + c]);
                dp[c] = dp[c] + s * (deriv[3 * k + c] - deriv[3 * anchor + c]);
            }
        }
        slopes[anchor] = last;
        if (flat) {
            for (int c = 0; c < 3; ++c) {
                p.r[c].y = root.y * rp[c].x;
                p.dy[c].y = root.y * dp[c].x;
            }
            for (int k = 0; k < n; ++k) ell[k].y = root.y * slopes[k].x;
        }
        // r, b and b' over Im z, its square and itself.
        Complex r[3], x[3], b[3], db[3], rd = none, rdp = none, rrp = none, rr = none;
        for (int c = 0; c < 3; ++c) r[c] = p.r[c] * (1.0f / root.y);
        for (int c = 0; c < 3; ++c) {
            const int a = (c + 1) % 3, o = (c + 2) % 3;
            x[c] = r[a] * p.dy[o] - r[o] * p.dy[a];
            rd = rd + r[c] * p.dy[c];
            rdp = rdp + rp[c] * p.dy[c] + r[c] * dp[c] * root.y;
            rrp = rrp + r[c] * rp[c];
            if (flat) rr = rr + r[c] * r[c];
        }
        for (int c = 0; c < 3; ++c) {
            b[c] = r[c] * rd - rr * p.dy[c];
            db[c] = rp[c] * rd + r[c] * rdp - rrp * p.dy[c] * 2.0f - rr * dp[c] * root.y;
        }
        // The moments with the powers of Im z that r and b leave, and sc^2,
        // which the scaled lengths leave.
        const float back = 3.0f * sc * sc;
        const Complex moment3 = p.moment * root.y;
        const Complex value5 = Complex{beta * (beta * m5.x) + 0.5f * m35.x, beta * (beta * m5.y)} * back,
                      slope5 = Complex{0.5f * m35.y, -0.5f * m35.x} * back;
        Complex P[9], Q[9];
        for (int c = 0; c < 3; ++c) {
            p.proj[c] = moment3 * b[c] * root.y;
            J[c] += (moment3 * x[c]).y;
            for (int l = 0; l < 3; ++l) {
                Complex third = r[c] * p.dy[l] * 2.0f - p.dy[c] * r[l];
                if (c == l) third = third - rd;
                P[3 * c + l] = moment3 * third + value5 * (r[c] * b[l]) + slope5 * (rp[c] * b[l] + r[c] * db[l]);
                Q[3 * c + l] = slope5 * (r[c] * b[l]) * root.y;
                U[3 * c + l] += (moment3 * (r[c] * p.dy[l])).y;
            }
        }
        for (int k = 0; k < n; ++k) {
            for (int c = 0; c < 3; ++c) T[3 * k + c] += (ell[k] * p.proj[c]).y;
            for (int c = 0; c < 9; ++c) D[9 * k + c] += (ell[k] * P[c] + slopes[k] * Q[c]).y;
        }
        for (int c = 0; c < 9; ++c) D[9 * n + c] = U[c];
        for (int c = 0; c < 3; ++c) D[9 * n + 9 + c] = J[c];
    }
}

#define PROJECT_SWAPS_KERNEL(name, order)                                                                    \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *slot [[buffer(1)]],          \
                     const device float *roots [[buffer(2)]], const device float *w1 [[buffer(3)]],          \
                     const device float *w3 [[buffer(4)]], const device float *w5 [[buffer(5)]],             \
                     const device float *deriv [[buffer(6)]], const device float *edge [[buffer(7)]],        \
                     const device float *tx [[buffer(8)]], const device float *gl [[buffer(9)]],             \
                     const device float *wgl [[buffer(10)]], device float *cubic [[buffer(17)]],             \
                     device float *jacobian [[buffer(18)]],                                                  \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                        \
        project_swaps<order>(offsets, slot, roots, gl, wgl, edge, deriv, tx, w1, w3, w5, cubic, jacobian,    \
                             patch, lane);                                                                   \
    }

PROJECT_SWAPS_KERNEL(project_swaps16, 16)
PROJECT_SWAPS_KERNEL(project_swaps24, 24)

// DLPn after contract_dlpn of rrq16_close.cu, one thread a pair. All
// distances are in the local frame. Its solid-angle gradient is
// R grad(Omega)/alpha, so the final -alpha R^T applies to all terms.
// fields and dot(3,rows,pairs) and linear(4,0:3,pairs) are the fused
// kernel's and w5(rows,pairs) the fifth power's weights. An edge with a slot
// has its dot already weighted and takes project_swaps' coefficients. The
// other arguments are contract_slpn's; values(3,pairs) out.
template <int n>
static void contract_dlpn(const device int *offsets, const device int *self, const device float *fields,
                          const device float *dot, const device float *linear, const device float *w1,
                          const device float *w3, const device float *w5, const device float *omega,
                          const device float *frame, const device float *edge, const device float *deriv,
                          const device float *tx, const device int *slot, const device float *jacobian,
                          device float *values, uint patch, uint i)
{
    const float pi = 3.141592653589793238462643383279502884f;
    edge += patch * uint(9 * n);
    deriv += patch * uint(9 * n);
    frame += patch * 13;
    for (uint j = uint(offsets[patch]) + i; j < uint(offsets[patch + 1]); j += THREADS) {
        const device float *l = linear + 16 * j, *t = tx + 3 * j;
        Sum integrals[3] = {Sum{0, 0}, Sum{0, 0}, Sum{0, 0}}, gradomega[3] = {Sum{0, 0}, Sum{0, 0}, Sum{0, 0}};
        float3 local = float3(0);
        for (uint e = 0; e < 3; ++e) {
            const uint q = 3 * j + e, start = q * uint(n);
            if (slot[q] >= 0) {
                const device float *D = jacobian + uint(9 * n + 12) * uint(slot[q]);
                for (int c = 0; c < 3; ++c) {
                    const device float *u = D + 9 * n + 3 * c;
                    integrals[c].add(u[0] * l[0] + u[1] * l[1] + u[2] * l[2]);
                    gradomega[c].add(D[9 * n + 9 + c]);
                }
                for (uint k = 0; k < uint(n); ++k) {
                    const uint h = start + k;
                    const device float *y = edge + 3 * (e * uint(n) + k), *d = deriv + 3 * (e * uint(n) + k),
                                       *f = fields + 3 * h;
                    const float r0 = y[0] - t[0], r1 = y[1] - t[1], r2 = y[2] - t[2];
                    const float base = w1[h] / sqrt(r0 * r0 + r1 * r1 + r2 * r2);
                    for (int c = 0; c < 3; ++c) {
                        const device float *lc = l + 4 * (c + 1), *a = D + 9 * k + 3 * c;
                        integrals[c].add(base * (d[0] * lc[0] + d[1] * lc[1] + d[2] * lc[2]) + dot[3 * h + uint(c)] +
                                         a[0] * f[0] + a[1] * f[1] + a[2] * f[2]);
                    }
                }
                continue;
            }
            for (uint k = 0; k < uint(n); ++k) {
                const uint h = start + k;
                const device float *y = edge + 3 * (e * uint(n) + k), *d = deriv + 3 * (e * uint(n) + k),
                                   *f = fields + 3 * h;
                float r[3], rr = 0, rt = 0, rf = 0, tf = 0, tl = 0;
                for (int c = 0; c < 3; ++c) {
                    r[c] = y[c] - t[c];
                    rr += r[c] * r[c];
                    rt += r[c] * d[c];
                    rf += r[c] * f[c];
                    tf += d[c] * f[c];
                    tl += d[c] * l[c];
                }
                const float inv = 1.0f / sqrt(rr), inv3 = inv * inv * inv;
                const float bf = rt * rf - rr * tf;
                for (int c = 0; c < 3; ++c) {
                    const device float *lc = l + 4 * (c + 1);
                    const int a = (c + 1) % 3, b = (c + 2) % 3;
                    gradomega[c].add((r[a] * d[b] - r[b] * d[a]) * inv3 * w3[h]);
                    const float g1 = (d[0] * lc[0] + d[1] * lc[1] + d[2] * lc[2]) * inv;
                    const float g3 = (dot[3 * h + uint(c)] + r[c] * tl - f[c] * rt - d[c] * rf + 2.0f * r[c] * tf) * inv3;
                    const float g5 = 3.0f * r[c] * bf * inv3 * inv * inv;
                    integrals[c].add(g1 * w1[h] + g3 * w3[h] + g5 * w5[h]);
                }
            }
        }
        const float angle = omega[j] + (self[j] ? 2.0f * pi : 0.0f);
        for (int c = 0; c < 3; ++c) local[c] += integrals[c].value + l[4 * c + 7] * angle + l[3] * gradomega[c].value;
        for (int c = 0; c < 3; ++c) {
            const device float *v = frame + 3 * c;
            values[3 * j + uint(c)] = -frame[12] * (v[0] * local[0] + v[1] * local[1] + v[2] * local[2]) / (4.0f * pi);
        }
    }
}

// The shared arguments are at SLPn's indices.
#define CONTRACT_DLPN_KERNEL(name, order)                                                                    \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],          \
                     const device float *fields [[buffer(2)]], const device float *dot [[buffer(3)]],        \
                     const device float *linear [[buffer(4)]], const device float *w1 [[buffer(5)]],         \
                     const device float *w3 [[buffer(6)]], const device float *omega [[buffer(7)]],          \
                     device float *values [[buffer(8)]], const device float *frame [[buffer(9)]],            \
                     const device float *edge [[buffer(10)]], const device float *deriv [[buffer(11)]],      \
                     const device float *tx [[buffer(12)]], const device float *w5 [[buffer(17)]],           \
                     const device int *slot [[buffer(18)]], const device float *jacobian [[buffer(19)]],     \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                        \
        contract_dlpn<order>(offsets, self, fields, dot, linear, w1, w3, w5, omega, frame, edge, deriv, tx, \
                             slot, jacobian, values, patch, lane);                                           \
    }

CONTRACT_DLPN_KERNEL(contract16_dlpn, 16)
CONTRACT_DLPN_KERNEL(contract24_dlpn, 24)

// result(components,targets) += each target's pair values(components,pairs)
// in the order of pair, its zero-based pair indices from start(targets+1).
// With add zero the sum replaces result.
struct Gather {
    uint targets;
    int add;
};

template <int components>
static inline void gather_values(const device int *start, const device int *pair, const device float *values,
                                 device float *result, constant Gather &arguments, uint target)
{
    if (target >= arguments.targets) return;
    for (uint c = 0; c < uint(components); ++c) {
        Sum total = Sum{0, 0};
        for (int i = start[target]; i < start[target + 1]; ++i) total.add(values[uint(components) * uint(pair[i]) + c]);
        const uint at = uint(components) * target + c;
        result[at] = arguments.add ? result[at] + total.value : total.value;
    }
}

kernel void gather(const device int *start [[buffer(0)]], const device int *pair [[buffer(1)]],
                   const device float *values [[buffer(2)]], device float *result [[buffer(3)]],
                   constant Gather &arguments [[buffer(4)]], uint target [[thread_position_in_grid]])
{
    gather_values<1>(start, pair, values, result, arguments, target);
}

// The three components of SLPn and of DLPn.
kernel void gather_slpn(const device int *start [[buffer(0)]], const device int *pair [[buffer(1)]],
                        const device float *values [[buffer(2)]], device float *result [[buffer(3)]],
                        constant Gather &arguments [[buffer(4)]], uint target [[thread_position_in_grid]])
{
    gather_values<3>(start, pair, values, result, arguments, target);
}
