// The close stage of the Stokes single layer, double layer and their
// tractions, the double layer's in pairs only, after src/linux_cuda/rrq16_stokes.cu and the two contractions of
// rrq16_close.cu that its apply calls. As the CUDA templates serve both
// precisions, this one source does: the host compiles it after
// rrq16_close.metal with PAIRS defined, where a value is a float pair, or
// after rrq16_close_r32.metal, where it is a float, and it uses their
// arithmetic, their THREADS and their gather.
//
// A patch's arrays are in its packing frame, whose origin is the mean VR
// node, CUDA's center: a packed node is x - center and a packed target
// tx - center. The densities, the target normals and the results are in the
// caller's axes, which are the packing frame's. frame(13,patches) is the
// patch setup's: R by column, then c, then alpha.

#ifdef PAIRS
typedef Pair Real;
typedef float2 Stored;
// Floats in a fit's quaternion: its four high parts, then its four low parts.
constant int quaternion = 8;

static inline Pair real(float a)
{
    return Pair{a, 0};
}

static inline Pair value(float2 a)
{
    return Pair{a.x, a.y};
}

static inline void store(device float2 *p, Pair a)
{
    *p = float2(a.h, a.l);
}

static inline Pair inverse(Pair a)
{
    return reciprocal(a);
}

static inline Pair inverse_root(Pair a)
{
    return reciprocal(root(a));
}

static inline Pair part(const device float *a, int k)
{
    return Pair{a[k], a[k + 4]};
}

static inline void set_part(device float *a, int k, Pair v)
{
    a[k] = v.h;
    a[k + 4] = v.l;
}

// A pair's sum needs no compensation.
struct Sum {
    Pair value;
    void add(Pair x)
    {
        value = value + x;
    }
};

static inline Sum empty()
{
    return Sum{Pair{0, 0}};
}
#else
typedef float Real;
typedef float Stored;
constant int quaternion = 4;

static inline float real(float a)
{
    return a;
}

static inline float value(float a)
{
    return a;
}

static inline float load(const device float *p)
{
    return *p;
}

static inline void store(device float *p, float a)
{
    *p = a;
}

static inline float inverse(float a)
{
    return 1.0f / a;
}

static inline float inverse_root(float a)
{
    return 1.0f / sqrt(a);
}

static inline float part(const device float *a, int k)
{
    return a[k];
}

static inline void set_part(device float *a, int k, float v)
{
    a[k] = v;
}

static inline Sum empty()
{
    return Sum{0, 0};
}

static inline Complex operator*(float a, Complex b)
{
    return b * a;
}
#endif

struct Vec {
    Real x, y, z;
};

static inline Vec load3(const device Stored *v)
{
    return Vec{load(v), load(v + 1), load(v + 2)};
}

static inline void put(device Stored *v, Vec a)
{
    store(v, a.x);
    store(v + 1, a.y);
    store(v + 2, a.z);
}

static inline Vec operator+(Vec a, Vec b)
{
    return Vec{a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Vec operator-(Vec a, Vec b)
{
    return Vec{a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Vec operator*(Real k, Vec a)
{
    return Vec{k * a.x, k * a.y, k * a.z};
}

static inline Real dot(Vec a, Vec b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline Vec cross(Vec a, Vec b)
{
    return Vec{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// R v.
static inline Vec rotate(const device Stored *R, Vec v)
{
    return v.x * load3(R) + v.y * load3(R + 3) + v.z * load3(R + 6);
}

// s along axis c.
static inline Vec along(int c, Real s)
{
    const Real none = real(0);
    return Vec{c == 0 ? s : none, c == 1 ? s : none, c == 2 ? s : none};
}

// What a kernel is called with, the host's struct call.
struct Call {
    int count;             // its nodes, pairs or samples
    int mode;              // a component, or the bit of S (1), D (2), Sn (4) or Dn (8)
    int order;             // the GL order
    int flag;              // contract_scalar: the SLP's scale. insert_component: project
    Stored two_pi, scale;  // 2 pi and 1/(4 pi)
};

// cudaMemcpy2D: rows of width floats, row i from src[first + i pitch] to
// dst[first + i pitch]. count is width times the rows.
struct Copy {
    uint count, width, src_first, src_pitch, dst_first, dst_pitch;
};

kernel void memcpy2d(const device float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                     constant Copy &copy [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i >= copy.count) return;
    const uint row = i / copy.width, k = i % copy.width;
    dst[copy.dst_first + row * copy.dst_pitch + k] = src[copy.src_first + row * copy.src_pitch + k];
}

// mu(136,patches), component mode of sigma(3,136,patches).
kernel void component(const device Stored *sigma [[buffer(0)]], device Stored *mu [[buffer(1)]],
                      constant Call &call [[buffer(2)]], uint i [[thread_position_in_grid]])
{
    if (i < uint(call.count)) mu[i] = sigma[3 * i + uint(call.mode)];
}

// mu = (x - center) . sigma, with sx(3,136,patches) packed.
kernel void centered_density(const device Stored *sx [[buffer(0)]], const device Stored *sigma [[buffer(1)]],
                             device Stored *mu [[buffer(2)]], constant Call &call [[buffer(3)]],
                             uint i [[thread_position_in_grid]])
{
    if (i < uint(call.count)) store(mu + i, dot(load3(sx + 3 * i), load3(sigma + 3 * i)));
}

// One set of translation coefficients a pair, weights(4,pairs): the first
// three multiply the Cartesian components' fits and the last the centred
// fit. xc is the packed target tx(3,pairs). Sn (mode 4) takes the target's
// normal a from tnx(3,targets) and ids(pairs): (a, -a.xc), and Dn (mode 8)
// (a, -2 a.xc). S and D take (-xc, 1).
kernel void combination(const device Stored *tx [[buffer(0)]], const device Stored *tnx [[buffer(1)]],
                        const device int *ids [[buffer(2)]], device Stored *weights [[buffer(3)]],
                        constant Call &call [[buffer(4)]], uint j [[thread_position_in_grid]])
{
    if (j >= uint(call.count)) return;
    const Vec xc = load3(tx + 3 * j);
    device Stored *w = weights + 4 * j;
    if (call.mode >= 4) {
        const Vec a = load3(tnx + 3 * uint(ids[j]));
        put(w, a);
        store(w + 3, real(call.mode == 8 ? -2.0f : -1.0f) * dot(a, xc));
    } else {
        put(w, Vec{-xc.x, -xc.y, -xc.z});
        store(w + 3, real(1));
    }
}

// rhs(3,136,patches) = R sigma, the vector fit's right-hand side.
kernel void rotate_density(const device Stored *frame [[buffer(0)]], const device Stored *sigma [[buffer(1)]],
                           device Stored *rhs [[buffer(2)]], constant Call &call [[buffer(3)]],
                           uint i [[thread_position_in_grid]])
{
    if (i < uint(call.count)) put(rhs + 3 * i, rotate(frame + 13 * (i / 136), load3(sigma + 3 * i)));
}

// The scalar traces of a vector fit use the right quaternion product
// a [0, -R(:,c)]: separate scalar solves lose the cross terms. fit and each
// b(quaternion,136,patches).
kernel void traction_coefficients(const device Stored *frame [[buffer(0)]], const device float *fit [[buffer(1)]],
                                  device float *b0 [[buffer(2)]], device float *b1 [[buffer(3)]],
                                  device float *b2 [[buffer(4)]], constant Call &call [[buffer(5)]],
                                  uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const device float *a = fit + uint(quaternion) * i;
    const Real a0 = part(a, 0), a1 = part(a, 1), a2 = part(a, 2), a3 = part(a, 3);
    for (uint c = 0; c < 3; ++c) {
        const Vec r = load3(frame + 13 * (i / 136) + 3 * c);
        device float *b = (c == 0 ? b0 : c == 1 ? b1 : b2) + uint(quaternion) * i;
        set_part(b, 0, r.x * a1 + r.y * a2 + r.z * a3);
        set_part(b, 1, r.y * a3 - r.x * a0 - r.z * a2);
        set_part(b, 2, r.z * a1 - r.x * a3 - r.y * a0);
        set_part(b, 3, r.x * a2 - r.y * a1 - r.z * a0);
    }
}

// The four right-hand sides of the Maue fits, rhs0..rhs3(3,136,patches),
// turned into the patch frame. D (mode 2) takes the columns grad_s f_i and
// their first moment, from df0..df2(3,136,patches), the surface gradients of
// the density's components. Sn (mode 4) takes G_i and W[f] of
// lp16_sto3dslpn_closepanel_r64, the curvature included: df is then the
// traction traces' and dn0..dn2 the surface gradients of the normal's
// components. Dn (mode 8) takes the same with W[g] for the density g of
// dlpn_density: sigma and df are then g's, and F0..F2 those of the density
// itself, which its columns subtract.
kernel void surface_rhs(const device Stored *frame [[buffer(0)]], const device Stored *sx [[buffer(1)]],
                        const device Stored *snx [[buffer(2)]], const device Stored *sigma [[buffer(3)]],
                        const device Stored *df0 [[buffer(4)]], const device Stored *df1 [[buffer(5)]],
                        const device Stored *df2 [[buffer(6)]], const device Stored *dn0 [[buffer(7)]],
                        const device Stored *dn1 [[buffer(8)]], const device Stored *dn2 [[buffer(9)]],
                        device Stored *rhs0 [[buffer(10)]], device Stored *rhs1 [[buffer(11)]],
                        device Stored *rhs2 [[buffer(12)]], device Stored *rhs3 [[buffer(13)]],
                        constant Call &call [[buffer(14)]], const device Stored *F0 [[buffer(15)]],
                        const device Stored *F1 [[buffer(16)]], const device Stored *F2 [[buffer(17)]],
                        uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const device Stored *R = frame + 13 * (i / 136);
    const bool traction = call.mode >= 4, twice = call.mode == 8;
    const Vec g[3] = {load3(df0 + 3 * i), load3(df1 + 3 * i), load3(df2 + 3 * i)};
    const Vec n = load3(snx + 3 * i), f = load3(sigma + 3 * i), x = load3(sx + 3 * i);
    const Real nc[3] = {n.x, n.y, n.z}, fc[3] = {f.x, f.y, f.z}, xc[3] = {x.x, x.y, x.z};
    Vec v = Vec{real(0), real(0), real(0)};
    Real sk = real(0);
    if (traction) {
        const Vec r[3] = {load3(dn0 + 3 * i), load3(dn1 + 3 * i), load3(dn2 + 3 * i)};
        sk = dot(n, f);
        const Real kappa = r[0].x + r[1].y + r[2].z;
        for (int c = 0; c < 3; ++c) v = v + nc[c] * g[c] + fc[c] * r[c];
        v = v + (g[0].x + g[1].y + g[2].z - kappa * sk) * n;
    }
    for (int c = 0; c < 3; ++c) {
        Vec col = g[c];
        if (twice)
            col = (2.0f * xc[c]) * v + (fc[c] - real(4) * nc[c] * sk) * n + along(c, 2.0f * sk) -
                  load3((c == 0 ? F0 : c == 1 ? F1 : F2) + 3 * i);
        else if (traction)
            col = xc[c] * v + (fc[c] - real(2) * nc[c] * sk) * n + along(c, sk);
        else
            v = v + xc[c] * g[c];
        put((c == 0 ? rhs0 : c == 1 ? rhs1 : rhs2) + 3 * i, rotate(R, col));
    }
    put(rhs3 + 3 * i, rotate(R, v));
}

// The first densities of the double layer's traction, as dlpn_density of
// rrq16_stokes.cu: from the surface gradients F_c of the density's components,
// g = sum_c n_c F_c - (div F) n in the caller's axes, and the three
// right-hand sides g_c n - F_c in the patch frame.
kernel void dlpn_density(const device Stored *frame [[buffer(0)]], const device Stored *snx [[buffer(1)]],
                         const device Stored *df0 [[buffer(2)]], const device Stored *df1 [[buffer(3)]],
                         const device Stored *df2 [[buffer(4)]], device Stored *g [[buffer(5)]],
                         device Stored *rhs0 [[buffer(6)]], device Stored *rhs1 [[buffer(7)]],
                         device Stored *rhs2 [[buffer(8)]], constant Call &call [[buffer(9)]],
                         uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const device Stored *R = frame + 13 * (i / 136);
    const Vec n = load3(snx + 3 * i), F[3] = {load3(df0 + 3 * i), load3(df1 + 3 * i), load3(df2 + 3 * i)};
    const Vec v = n.x * F[0] + n.y * F[1] + n.z * F[2] - (F[0].x + F[1].y + F[2].z) * n;
    put(g + 3 * i, v);
    put(rhs0 + 3 * i, rotate(R, v.x * n - F[0]));
    put(rhs1 + 3 * i, rotate(R, v.y * n - F[1]));
    put(rhs2 + 3 * i, rotate(R, v.z * n - F[2]));
}

// Component mode of out(3,pairs): a scalar Laplace result v(pairs), or with
// the flag the vector v(3,pairs) on the target's normal.
kernel void insert_component(const device Stored *v [[buffer(0)]], const device Stored *tnx [[buffer(1)]],
                             const device int *ids [[buffer(2)]], device Stored *out [[buffer(3)]],
                             constant Call &call [[buffer(4)]], uint j [[thread_position_in_grid]])
{
    if (j >= uint(call.count)) return;
    if (call.flag)
        store(out + 3 * j + uint(call.mode), dot(load3(tnx + 3 * uint(ids[j])), load3(v + 3 * j)));
    else
        out[3 * j + uint(call.mode)] = v[j];
}

// Unit vectors from the three component slabs v0..v2(5 order,3,patches).
kernel void normalize_trace(device Stored *v0 [[buffer(0)]], device Stored *v1 [[buffer(1)]],
                            device Stored *v2 [[buffer(2)]], constant Call &call [[buffer(3)]],
                            uint i [[thread_position_in_grid]])
{
    if (i >= uint(call.count)) return;
    const Vec q = Vec{load(v0 + i), load(v1 + i), load(v2 + i)};
    const Real inv = inverse_root(dot(q, q));
    store(v0 + i, inv * q.x);
    store(v1 + i, inv * q.y);
    store(v2 + i, inv * q.z);
}

// What the remainder of a pair's swapped edges reads, bound once for the
// three contractions. On an edge at level 4 the 1/R^3 sum takes the weights
// w1, since w3 on the whole numerator multiplies its interpolation error by
// the square of the edge's length over the target's distance. The two small
// factors of r and the field are interpolated on their own at the edge's root
// instead, and Im(projection F(z)) completes the sum: swap_projection of the
// file before this one. w1 and w3(order,3,pairs), roots(2,3,pairs) and
// levels(3,pairs); frames and deriv(3,rows,patches) are the patch setup's. In
// pairs edge(order,3,3,patches) and tx(3,pairs) are the packed positions with
// their third floats and line and coeff the samples less their line and the
// line; in FP32 edge(3,rows,patches) and tx are the patch setup's and the
// target map's, and gl and wgl the Gauss rule.
struct Swaps {
    const device Stored *w1, *w3, *roots;
    const device int *levels;
    const device Stored *deriv, *frames, *edge, *tx;
#ifdef PAIRS
    const device float *edge_low, *tx_low;
    const device float2 *line, *coeff;
    const device float *coeff_low;
    constant Arguments *arguments;
#else
    const device float *gl, *wgl;
#endif
};

#define SWAP_BUFFERS_BOTH                                                                                    \
    const device Stored *w1 [[buffer(16)]], const device Stored *w3 [[buffer(17)]],                          \
        const device Stored *roots [[buffer(18)]], const device int *levels [[buffer(19)]],                  \
        const device Stored *deriv [[buffer(20)]], const device Stored *frames [[buffer(21)]],               \
        const device Stored *edge [[buffer(22)]], const device Stored *tx [[buffer(23)]]
#ifdef PAIRS
#define SWAP_BUFFERS                                                                                         \
    SWAP_BUFFERS_BOTH, const device float *edge_low [[buffer(24)]], const device float *tx_low [[buffer(25)]], \
        const device float2 *line [[buffer(26)]], const device float2 *coeff [[buffer(27)]],                 \
        const device float *coeff_low [[buffer(28)]], constant Arguments &arguments [[buffer(29)]]
#define SWAPS                                                                                                \
    Swaps{w1, w3, roots, levels, deriv, frames, edge, tx, edge_low, tx_low, line, coeff, coeff_low, &arguments}
#else
#define SWAP_BUFFERS                                                                                         \
    SWAP_BUFFERS_BOTH, const device float *gl [[buffer(24)]], const device float *wgl [[buffer(25)]]
#define SWAPS                                                                                                \
    Swaps{w1, w3, roots, levels, deriv, frames, edge, tx, gl, wgl}
#endif

// Whether edge e of pair j takes the remainder: only a nonreal root does.
static inline bool swapped(Swaps s, uint j, uint e)
{
    const Real y = load(s.roots + 2 * (3 * j + e) + 1);
#ifdef PAIRS
    return s.levels[3 * j + e] == 4 && y.h != 0;
#else
    return s.levels[3 * j + e] == 4 && y != 0;
#endif
}

// The weights of the edge's 1/R^3 sum. r vanishes at a real root beyond the
// edge's ends, so w1 alone suffices there too.
static inline const device Stored *third_weights(Swaps s, uint n, uint j, uint e)
{
    const Real x = load(s.roots + 2 * (3 * j + e));
#ifdef PAIRS
    const bool beyond = fabs(x.h) > 1;
#else
    const bool beyond = fabs(x) > 1;
#endif
    return (s.levels[3 * j + e] == 4 && (beyond || swapped(s, j, e)) ? s.w1 : s.w3) + n * (3 * j + e);
}

#ifndef PAIRS
static inline Complex root_of(Swaps s, uint j, uint e)
{
    const device float *r = s.roots + 2 * (3 * j + e);
    return Complex{r[0], r[1]};
}
#endif

static Projection swap_projection(Swaps s, uint n, uint patch, uint j, uint e)
{
#ifdef PAIRS
    const device float2 *r = s.roots + 2 * (3 * j + e);
    return swap_projection(int(n), patch, j, e, Complex{load(r), load(r + 1)}, s.w1, s.w3, s.deriv,
                           s.frames + 13 * patch, s.line, s.edge, s.edge_low, s.coeff, s.coeff_low, s.tx, s.tx_low,
                           *s.arguments);
#else
    const uint h = n * (3 * j + e), node = 3 * n * (3 * patch + e);
    return swap_projection(int(n), s.edge + node, s.deriv + node, s.tx + 3 * j, s.w1 + h, s.w3 + h, root_of(s, j, e), s.gl, s.wgl);
#endif
}

// The value at the root of the edge's n samples f, stride apart.
static inline Complex at_root(thread const Projection &p, Swaps s, uint n, uint j, uint e, const device Stored *f,
                              uint stride)
{
    Complex sum = Complex{real(0), real(0)};
    for (uint k = 0; k < n; ++k) {
#ifdef PAIRS
        sum = sum + load(f + stride * k) * p.cardinal[k];
#else
        sum = sum + cardinal(s.gl, s.wgl, root_of(s, j, e), int(k)) * f[stride * k];
#endif
    }
    return sum * p.scale;
}

static inline Complex dot(thread const Complex *a, thread const Complex *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// contract of rrq16_close.cu, one thread a pair:
//   -(sum g1 w1 + sum g3 w3 + gas (omega + 2 pi self))/(4 pi),
// or with the flag the SLP's, the same over -alpha, alpha the scale of the
// patch's frame, with the remainder of the swapped edges. g1 and
// g3(3 order,pairs); f0(3 order,3,pairs) the field on 1/R^3; gas, omega and
// values(pairs).
kernel void contract_scalar(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],
                            const device Stored *g1 [[buffer(2)]], const device Stored *g3 [[buffer(3)]],
                            const device Stored *gas [[buffer(4)]], const device Stored *omega [[buffer(5)]],
                            const device Stored *f0 [[buffer(6)]], device Stored *values [[buffer(7)]],
                            constant Call &call [[buffer(8)]], SWAP_BUFFERS,
                            uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    const Swaps s = SWAPS;
    const uint n = uint(call.order), rows = 3 * n, end = uint(offsets[patch + 1]);
    const Real scale = value(call.scale);
    const Real factor = call.flag ? scale * inverse(load(frames + 13 * patch + 12)) : -scale;
    for (uint j = uint(offsets[patch]) + lane; j < end; j += THREADS) {
        Sum a = empty(), b = a;
        for (uint e = 0; e < 3; ++e) {
            const uint h = rows * j + e * n;
            const device Stored *third = third_weights(s, n, j, e);
            for (uint k = 0; k < n; ++k) {
                a.add(load(g1 + h + k) * load(w1 + h + k));
                b.add(load(g3 + h + k) * load(third + k));
            }
            if (!swapped(s, j, e)) continue;
            const Projection p = swap_projection(s, n, patch, j, e);
            Complex fz[3];
            for (uint c = 0; c < 3; ++c) fz[c] = at_root(p, s, n, j, e, f0 + rows * (3 * j + c) + e * n, 1);
            b.add(dot(p.proj, fz).y);
        }
        const Real angle = self[j] ? load(omega + j) + value(call.two_pi) : load(omega + j);
        store(values + j, factor * (a.value + b.value + load(gas + j) * angle));
    }
}

// contract_slpn of rrq16_close.cu. With r a node less the target, d its
// tangent and R = |r|, a pair's vector in the patch frame is
//   sum (d x l) w1/R + sum ((r r^T - R^2) d x F) w3/R^3 + l (omega + 2 pi self),
// the products being the left quaternion products, l = (lx,ly,lz,-gas) from
// linear and F the node's four fields, with the remainder of the swapped
// edges; the frame turns it back, over 4 pi.
// SETS is one, or four on the joint path: set s reads fields(4,rows,pairs,SETS)
// and linear(4,pairs,SETS). Of four, the first three are the traction fits,
// whose vectors go to traction(3,pairs) on the pair's target normal, and the
// last is the centred sum, for values(3,pairs).
//
// In pairs a node less the target comes from the three-float positions and
// then turns into the patch frame, as in the Laplace SLPn's sum. In FP32 the
// positions are in the patch frame.
template <int SETS>
static void contract_sets(const device int *offsets, const device int *self, const device Stored *fields,
                          const device Stored *linear, const device Stored *omega, device Stored *values,
                          const device Stored *tnx, const device int *ids, device Stored *traction, Swaps swaps,
                          constant Call &call, uint patch, uint lane)
{
    const uint n = uint(call.order), rows = 3 * n, pitch = uint(call.count);
    const device Stored *frame = swaps.frames + 13 * patch;
    const Real scale = value(call.scale);
#ifdef PAIRS
    const Pair alpha = load(frame + 12);
#endif
    for (uint j = uint(offsets[patch]) + lane; j < uint(offsets[patch + 1]); j += THREADS) {
        Real f[SETS][4];
        Sum a[SETS][3], b[SETS][3];
        for (int s = 0; s < SETS; ++s) {
            const device Stored *l = linear + 4 * (uint(s) * pitch + j);
            f[s][0] = load(l);
            f[s][1] = load(l + 1);
            f[s][2] = load(l + 2);
            f[s][3] = -load(l + 3);
            for (int c = 0; c < 3; ++c) a[s][c] = b[s][c] = empty();
        }
#ifdef PAIRS
        Triple t[3];
        for (uint c = 0; c < 3; ++c) t[c] = wide(load(swaps.tx + 3 * j + c), swaps.tx_low[3 * j + c]);
#else
        const Vec t = load3(swaps.tx + 3 * j);
#endif
        for (uint e = 0; e < 3; ++e) {
            const device Stored *weights = third_weights(swaps, n, j, e);
            for (uint k = 0; k < n; ++k) {
                const uint node = 3 * (rows * patch + e * n + k), h = rows * j + e * n + k;
#ifdef PAIRS
                Pair d[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = n * (3 * (3 * patch + e) + c) + k;
                    d[c] = narrow(wide(load(swaps.edge + i), swaps.edge_low[i]) - t[c]);
                }
                const Vec r = alpha * rotate(frame, Vec{d[0], d[1], d[2]});
#else
                const Vec r = load3(swaps.edge + node) - t;
#endif
                const Vec u = load3(swaps.deriv + node);
                const Real xx = r.x * r.x, yy = r.y * r.y, zz = r.z * r.z, xy = r.x * r.y, xz = r.x * r.z,
                           yz = r.y * r.z;
                const Real inv = inverse_root(xx + yy + zz);
                const Vec g = Vec{xy * u.y + xz * u.z - (yy + zz) * u.x, xy * u.x + yz * u.z - (xx + zz) * u.y,
                                  xz * u.x + yz * u.y - (xx + yy) * u.z};
                const Real first = inv * load(swaps.w1 + h), third = (inv * inv * inv) * load(weights + k);
                for (int s = 0; s < SETS; ++s) {
                    const device Stored *field = fields + 4 * (uint(s) * pitch * rows + h);
                    const Three<Real> v1 = products(u.x, u.y, u.z, f[s][0], f[s][1], f[s][2], f[s][3]);
                    const Three<Real> v3 =
                        products(g.x, g.y, g.z, load(field), load(field + 1), load(field + 2), load(field + 3));
                    a[s][0].add(v1.x * first);
                    a[s][1].add(v1.y * first);
                    a[s][2].add(v1.z * first);
                    b[s][0].add(v3.x * third);
                    b[s][1].add(v3.y * third);
                    b[s][2].add(v3.z * third);
                }
            }
            if (!swapped(swaps, j, e)) continue;
            const Projection p = swap_projection(swaps, n, patch, j, e);
            for (int s = 0; s < SETS; ++s) {
                const device Stored *field = fields + 4 * (uint(s) * pitch * rows + rows * j + e * n);
                Complex fz[4];
                for (uint c = 0; c < 4; ++c) fz[c] = at_root(p, swaps, n, j, e, field + c, 4);
                const Three<Complex> more =
                    products(p.proj[0], p.proj[1], p.proj[2], fz[0], fz[1], fz[2], fz[3]);
                b[s][0].add(more.x.y);
                b[s][1].add(more.y.y);
                b[s][2].add(more.z.y);
            }
        }
        const Real angle = self[j] ? load(omega + j) + value(call.two_pi) : load(omega + j);
        for (int s = 0; s < SETS; ++s) {
            const Vec local = Vec{a[s][0].value + b[s][0].value + f[s][0] * angle,
                                  a[s][1].value + b[s][1].value + f[s][1] * angle,
                                  a[s][2].value + b[s][2].value + f[s][2] * angle};
            const Vec global = Vec{scale * dot(load3(frame), local), scale * dot(load3(frame + 3), local),
                                   scale * dot(load3(frame + 6), local)};
            if (s + 1 < SETS)
                store(traction + 3 * j + uint(s), dot(load3(tnx + 3 * uint(ids[j])), global));
            else
                put(values + 3 * j, global);
        }
    }
}

#define CONTRACT_SETS_KERNEL(name, sets)                                                                     \
    kernel void name(const device int *offsets [[buffer(0)]], const device int *self [[buffer(1)]],          \
                     const device Stored *fields [[buffer(2)]], const device Stored *linear [[buffer(3)]],   \
                     const device Stored *omega [[buffer(4)]], device Stored *values [[buffer(5)]],          \
                     const device Stored *tnx [[buffer(6)]], const device int *ids [[buffer(7)]],            \
                     device Stored *traction [[buffer(8)]], constant Call &call [[buffer(9)]], SWAP_BUFFERS, \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                        \
        contract_sets<sets>(offsets, self, fields, linear, omega, values, tnx, ids, traction, SWAPS, call,   \
                            patch, lane);                                                                    \
    }

// The vector contraction, and the joint one of the three traction fits and
// the centred SLP sum.
CONTRACT_SETS_KERNEL(contract_vector, 1)
CONTRACT_SETS_KERNEL(contract_joint, 4)

// The last step of a field, out(3,pairs), from its three scalar Laplace
// results s already in out and its vector sum v, volume(3,pairs): S (mode 1)
// is (s + v)/2, D (mode 2) is s - v - line/(4 pi) and Sn (mode 4)
// s + v - line/(4 pi). line is the extra Maue edge term, summed over the
// three edges: with r a sample less the target, dy its tangent, f the fit's
// trace there (ef0..ef2, component slabs (5 order,3,patches)) and w its
// weight over |r|^3,
//   D:  w (r.f) (r x dy),
//   Sn: w (r.a) (((n x f).dy) r - (n.f) (r x dy)),
// a the target's normal and n the fitted edge normal (en0..en2). A swapped
// edge adds the same numerator at the root, its factors of r, dy, f and n
// interpolated on their own. boundary and tangent(3,5 order,3,patches) are
// the traces' five panels of each edge, of which the sum reads the first, the
// base panel, and tx(3,pairs) are the packed targets. In pairs a sample less
// the target comes from the three-float positions.
kernel void finish_close(const device int *offsets [[buffer(0)]], const device Stored *volume [[buffer(1)]],
                         device Stored *out [[buffer(2)]], const device Stored *boundary [[buffer(3)]],
                         const device Stored *tangent [[buffer(4)]], const device Stored *ef0 [[buffer(5)]],
                         const device Stored *ef1 [[buffer(6)]], const device Stored *ef2 [[buffer(7)]],
                         const device Stored *en0 [[buffer(8)]], const device Stored *en1 [[buffer(9)]],
                         const device Stored *en2 [[buffer(10)]], const device Stored *tnx [[buffer(11)]],
                         const device int *ids [[buffer(12)]], constant Call &call [[buffer(13)]],
                         const device float *boundary_low [[buffer(14)]], const device Stored *packed [[buffer(15)]],
                         SWAP_BUFFERS, uint patch [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]])
{
    const Swaps swaps = SWAPS;
    const int op = call.mode;
    const uint n = uint(call.order);
    const device Stored *frame = frames + 13 * patch, *ef[3] = {ef0, ef1, ef2}, *en[3] = {en0, en1, en2};
    for (uint j = uint(offsets[patch]) + lane; j < uint(offsets[patch + 1]); j += THREADS) {
        const Vec v = load3(volume + 3 * j), s = load3(out + 3 * j);
        if (op == 1) {
            put(out + 3 * j, real(0.5f) * (s + v));
            continue;
        }
        Sum line[3] = {empty(), empty(), empty()};
        Vec a = Vec{real(0), real(0), real(0)};
        if (op == 4) a = load3(tnx + 3 * uint(ids[j]));
#ifdef PAIRS
        Triple t[3];
        for (uint c = 0; c < 3; ++c) t[c] = wide(load(packed + 3 * j + c), tx_low[3 * j + c]);
#else
        const Vec t = load3(packed + 3 * j);
#endif
        for (uint e = 0; e < 3; ++e) {
            const uint first = (3 * patch + e) * 5 * n;
            const device Stored *weights = third_weights(swaps, n, j, e);
            for (uint k = 0; k < n; ++k) {
                const uint i = first + k;
#ifdef PAIRS
                Pair d[3];
                for (uint c = 0; c < 3; ++c)
                    d[c] = narrow(wide(load(boundary + 3 * i + c), boundary_low[3 * i + c]) - t[c]);
                const Vec r = Vec{d[0], d[1], d[2]};
#else
                const Vec r = load3(boundary + 3 * i) - t;
#endif
                const Vec dy = load3(tangent + 3 * i), f = Vec{load(ef0 + i), load(ef1 + i), load(ef2 + i)};
                const Real inv = inverse_root(dot(r, r));
                const Real weight = load(weights + k) * (inv * inv * inv);
                Vec term = cross(r, dy);
                if (op == 4) {
                    const Vec normal = Vec{load(en0 + i), load(en1 + i), load(en2 + i)};
                    term = (weight * dot(r, a)) * (dot(cross(normal, f), dy) * r - dot(normal, f) * term);
                } else {
                    term = (weight * dot(r, f)) * term;
                }
                line[0].add(term.x);
                line[1].add(term.y);
                line[2].add(term.z);
            }
            if (!swapped(swaps, j, e)) continue;
            // r and dy are in the patch frame, alpha times the caller's, and
            // the moment is over alpha^3: turned back, alpha cancels.
            const Projection p = swap_projection(swaps, n, patch, j, e);
            const Real ac[3] = {a.x, a.y, a.z};
            Complex r[3], dy[3], f[3], normal[3], normal_r = Complex{real(0), real(0)};
            for (uint c = 0; c < 3; ++c) {
                const Vec axis = load3(frame + 3 * c);
                r[c] = axis.x * p.r[0] + axis.y * p.r[1] + axis.z * p.r[2];
                dy[c] = axis.x * p.dy[0] + axis.y * p.dy[1] + axis.z * p.dy[2];
                f[c] = at_root(p, swaps, n, j, e, ef[c] + first, 1);
                if (op == 4) {
                    normal[c] = at_root(p, swaps, n, j, e, en[c] + first, 1);
                    normal_r = normal_r + ac[c] * r[c];
                }
            }
            Complex term[3] = {r[1] * dy[2] - r[2] * dy[1], r[2] * dy[0] - r[0] * dy[2], r[0] * dy[1] - r[1] * dy[0]};
            const Complex factor = (op == 4 ? normal_r : dot(r, f)) * p.moment;
            if (op == 4) {
                const Complex b[3] = {normal[1] * f[2] - normal[2] * f[1], normal[2] * f[0] - normal[0] * f[2],
                                      normal[0] * f[1] - normal[1] * f[0]};
                const Complex along_r = dot(b, dy), along_cross = dot(normal, f);
                for (uint c = 0; c < 3; ++c) term[c] = along_r * r[c] - along_cross * term[c];
            }
            for (uint c = 0; c < 3; ++c) line[c].add((factor * term[c]).y);
        }
        const Real scale = value(call.scale);
        const Vec total = op == 2 ? s - v : s + v;
        put(out + 3 * j, total - scale * Vec{line[0].value, line[1].value, line[2].value});
    }
}

#ifdef PAIRS
static inline Three<Complex> cross(thread const Complex *a, thread const Complex *b)
{
    return Three<Complex>{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

// The last step of Dn, the double layer's traction: out += volume + line/(4 pi),
// volume(3,pairs) the combined sum and line the edge term of
// lp16_sto3ddlpn_closepanel_r64 over the three edges. With r a sample less
// the target, dy its tangent, f, n and g the traces of the density, of the
// unit normal and of dlpn_density's g there, a the target's normal,
// q = dy x f and c = r x dy,
//   ((r.a) q + (a.q) r - (a.c) f - (a.f) c - 2 (r.a)(((n x g).dy) r - (n.g) c)) w3/|r|^3
//     - 6 (r.a)(f.c) r w5/|r|^5.
// A swapped edge takes w1 for both weights and adds the remainders of both
// powers at the root, each factor interpolated on its own.
// The fifth power's sum cancels, so r and dy are three floats there: edge and
// tx of the swaps, and deriv with deriv_low(3,rows,patches), the tangents in
// the caller's axes.
static void finish_dlpn(uint n, const device int *offsets, const device Stored *volume, device Stored *out,
                        const device Stored *tangent, const device float *tangent_low, const device Stored *ef0,
                        const device Stored *ef1, const device Stored *ef2, const device Stored *en0,
                        const device Stored *en1, const device Stored *en2, const device Stored *eg0,
                        const device Stored *eg1, const device Stored *eg2, const device Stored *tnx,
                        const device int *ids, const device Stored *w5, Swaps s, uint patch, uint lane)
{
    const device Stored *frame = s.frames + 13 * patch;
    const device Stored *ef[3] = {ef0, ef1, ef2}, *en[3] = {en0, en1, en2}, *eg[3] = {eg0, eg1, eg2};
    // The arguments' scale is -1/(4 pi).
    const Pair alpha = load(frame + 12), scale = -Pair{s.arguments->scale.x, s.arguments->scale.y};
    const Complex none = Complex{Pair{0, 0}, Pair{0, 0}};
    for (uint j = uint(offsets[patch]) + lane; j < uint(offsets[patch + 1]); j += THREADS) {
        const Vec a = load3(tnx + 3 * uint(ids[j]));
        const Pair ac[3] = {a.x, a.y, a.z};
        Vec line = Vec{Pair{0, 0}, Pair{0, 0}, Pair{0, 0}};
        Triple t[3];
        for (uint c = 0; c < 3; ++c) t[c] = wide(load(s.tx + 3 * j + c), s.tx_low[3 * j + c]);
        for (uint e = 0; e < 3; ++e) {
            const uint first = (3 * patch + e) * 5 * n, h = n * (3 * j + e), row = 3 * (3 * patch + e),
                       node = 3 * n * (3 * patch + e);
            const bool swap = swapped(s, j, e);
            for (uint k = 0; k < n; ++k) {
                Triple b[3], d[3];
                for (uint c = 0; c < 3; ++c) {
                    const uint i = n * (row + c) + k;
                    b[c] = wide(load(s.edge + i), s.edge_low[i]) - t[c];
                    d[c] = wide(load(tangent + node + 3 * k + c), tangent_low[node + 3 * k + c]);
                }
                const Three<Pair> product =
                    cross(Three<Triple>{b[0], b[1], b[2]}, Three<Triple>{d[0], d[1], d[2]});
                const uint i = first + k;
                const Vec r = Vec{narrow(b[0]), narrow(b[1]), narrow(b[2])},
                          dy = Vec{narrow(d[0]), narrow(d[1]), narrow(d[2])}, c = Vec{product.x, product.y, product.z},
                          f = Vec{load(ef0 + i), load(ef1 + i), load(ef2 + i)},
                          normal = Vec{load(en0 + i), load(en1 + i), load(en2 + i)},
                          g = Vec{load(eg0 + i), load(eg1 + i), load(eg2 + i)}, q = cross(dy, f);
                const Pair inv = reciprocal(root(dot(r, r))), ra = dot(r, a), w = load(s.w1 + h + k);
                const Pair third = (((swap ? w : load(s.w3 + h + k)) * inv) * inv) * inv,
                           fifth = ((((swap ? w : load(w5 + h + k)) * inv) * inv) * inv) * inv * inv;
                const Vec numerator = ra * q + dot(a, q) * r - dot(a, c) * f - dot(a, f) * c -
                                      (2.0f * ra) * (dot(cross(normal, g), dy) * r - dot(normal, g) * c);
                line = line + third * numerator - ((6.0f * ra) * dot(f, c) * fifth) * r;
            }
            if (!swap) continue;
            // In the caller's axes times alpha, r over y = Im z. Of the third
            // power's terms those with f have one factor r and the g ones
            // two, over alpha^3, and the fifth's three over alpha^5: f takes
            // an alpha.
            const device float2 *z = s.roots + 2 * (3 * j + e);
            const Fifth at = fifth_projection(true, int(n), patch, j, e, float4(z[0], z[1]), s.w1, s.w3, w5, s.deriv,
                                              frame, s.line, s.edge, s.edge_low, s.coeff, s.coeff_low, s.tx, s.tx_low,
                                              *s.arguments);
            Complex r[3], rp[3], dy[3], dp[3], f[3], fp[3], normal[3], g[3];
            for (uint c = 0; c < 3; ++c) {
                const Vec axis = load3(frame + 3 * c);
                r[c] = axis.x * at.r[0] + axis.y * at.r[1] + axis.z * at.r[2];
                rp[c] = axis.x * at.rp[0] + axis.y * at.rp[1] + axis.z * at.rp[2];
                dy[c] = axis.x * at.p.dy[0] + axis.y * at.p.dy[1] + axis.z * at.p.dy[2];
                dp[c] = axis.x * at.dp[0] + axis.y * at.dp[1] + axis.z * at.dp[2];
                f[c] = fp[c] = normal[c] = g[c] = none;
                const Pair base = load(ef[c] + first + at.anchor);
                for (uint k = 0; k < n; ++k) {
                    const Complex cardinal = at.p.cardinal[k];
                    const Pair sample = load(ef[c] + first + k);
                    f[c] = f[c] + sample * cardinal;
                    fp[c] = fp[c] + (sample - base) * at.slopes[k];
                    normal[c] = normal[c] + load(en[c] + first + k) * cardinal;
                    g[c] = g[c] + load(eg[c] + first + k) * cardinal;
                }
                f[c] = alpha * f[c];
                fp[c] = alpha * fp[c];
            }
            const Three<Complex> cz = cross(r, dy), qz = cross(dy, f), first_cp = cross(rp, dy), second_cp = cross(r, dp),
                                 ng = cross(normal, g);
            const Complex c[3] = {cz.x, cz.y, cz.z}, q[3] = {qz.x, qz.y, qz.z},
                          cp[3] = {first_cp.x + at.y * second_cp.x, first_cp.y + at.y * second_cp.y,
                                   first_cp.z + at.y * second_cp.z},
                          b[3] = {ng.x, ng.y, ng.z};
            Complex ra = none, rpa = none, aq = none, ac_z = none, af = none;
            for (uint k = 0; k < 3; ++k) {
                ra = ra + ac[k] * r[k];
                rpa = rpa + ac[k] * rp[k];
                aq = aq + ac[k] * q[k];
                ac_z = ac_z + ac[k] * c[k];
                af = af + ac[k] * f[k];
            }
            const Complex fc = dot(f, c), fcp = at.y * dot(fp, c) + dot(f, cp), along_r = dot(b, dy),
                          along_c = dot(normal, g);
            Pair more[3];
            for (uint k = 0; k < 3; ++k) {
                const Complex one = ra * q[k] + aq * r[k] - ac_z * f[k] - af * c[k],
                              two = at.y * (ra * (along_r * r[k] - along_c * c[k])),
                              value = ra * fc * r[k], slope = (rpa * fc + ra * fcp) * r[k] + ra * fc * rp[k];
                // value5 and slope5 have the fifth power's 3.
                more[k] = (at.moment * (one - 2.0f * two) - 2.0f * (at.value5 * value + at.slope5 * slope)).y;
            }
            line = line + Vec{more[0], more[1], more[2]};
        }
        put(out + 3 * j, load3(out + 3 * j) + load3(volume + 3 * j) + scale * line);
    }
}

#define FINISH_DLPN_KERNEL(name, order)                                                                      \
    kernel void name(const device int *offsets [[buffer(0)]], const device Stored *volume [[buffer(1)]],     \
                     device Stored *out [[buffer(2)]], const device Stored *tangent [[buffer(3)]],           \
                     const device float *tangent_low [[buffer(4)]], const device Stored *ef0 [[buffer(5)]],  \
                     const device Stored *ef1 [[buffer(6)]], const device Stored *ef2 [[buffer(7)]],         \
                     const device Stored *en0 [[buffer(8)]], const device Stored *en1 [[buffer(9)]],         \
                     const device Stored *en2 [[buffer(10)]], const device Stored *eg0 [[buffer(11)]],       \
                     const device Stored *eg1 [[buffer(12)]], const device Stored *eg2 [[buffer(13)]],       \
                     const device Stored *tnx [[buffer(14)]], const device int *ids [[buffer(15)]],          \
                     SWAP_BUFFERS, const device Stored *w5 [[buffer(30)]],                                   \
                     uint patch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) \
    {                                                                                                        \
        finish_dlpn(order, offsets, volume, out, tangent, tangent_low, ef0, ef1, ef2, en0, en1, en2, eg0,    \
                    eg1, eg2, tnx, ids, w5, SWAPS, patch, lane);                                             \
    }

FINISH_DLPN_KERNEL(finish16_dlpn, 16)
FINISH_DLPN_KERNEL(finish24_dlpn, 24)
#endif
