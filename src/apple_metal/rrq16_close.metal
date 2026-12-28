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
// project_swaps of linepot16's swap_vr16.metal, which computes them once and is compiled before this file, with the pairs.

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
