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
