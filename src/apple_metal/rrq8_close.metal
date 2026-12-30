#if EQUATION != 2
// ---- The matrix of the close pairs. ----

// Step 8 of the matrix: the row of a close pair, from the modes to the nodes. The Laplace rows are in global axes, the
// Helmholtz ones in the patch's.
template <class O>
inline void close_matrix(device const Patch &p, constant Tables &tables, thread const float4 (*mode)[NV / 4], O row)
{
    float4 node[K][NV / 4];
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < NV / 4; ++j) {
            float4 v = 0;
            for (int i = 0; i < NV; ++i) v += mode[k][i / 4][i % 4] * load4(tables.to_mode[i] + 4 * j);
            node[k][j] = v;
        }
    for (int j = 0; j < NV; ++j) {
        if (K == 1 || EQUATION == HELMHOLTZ) {
            for (int k = 0; k < K; ++k) row[NV * k + j] = node[k][j / 4][j % 4];
            continue;
        }
        const float3 v = to_global(p, float3(node[0][j / 4][j % 4], node[1 % K][j / 4][j % 4], node[2 % K][j / 4][j % 4]));
        for (int k = 0; k < K; ++k) row[NV * k + j] = v[k];
    }
}

#if !SEPARATE
// Steps 5 to 8 at once. A row of 36 floats a component for each close pair: the roots, weights and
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

    float4 mode[K][NV / 4];
    edge_translate(moments + NM / 4 * NE * at, coefficients + NC * NV / 4 * at, t.hi, omega, w1, line, mode);
    close_matrix(p, tables, mode, rows + ulong(K * NV) * (id - call.close));
}
#endif
#endif

#if SEPARATE
// Step 8, a thread a target near a patch: from the patch's frame to the original axes, added to out. values(K,m) are the results
// of a Laplace or Stokes density. For Helmholtz values(36,K,m) are those of the modes, at order 4 values(10,K,m) of the nodes, and
// back what step 4 left.
kernel void NAME(close, ORDER)(device const Patch *patches [[buffer(0)]], device const int2 *pairs [[buffer(3)]],
                   device const int *group [[buffer(4)]], constant Tables &tables [[buffer(5)]],
                   device const float *values [[buffer(6)]], device const float *back [[buffer(7)]],
                   device float *out [[buffer(8)]], uint id [[thread_position_in_grid]])
{
    if (group[id] < 3) return;
    device const Patch &p = patches[pairs[id].x];
    const float scale = LAYER == SLP && EQUATION != STOKES ? p.alpha : 1; // fit has divided by it, and put does
    float u[OUT];
#if EQUATION == 1
    enum { STEP = LAYER == DLPN ? 8 : 2 };
    float row[K * NV];
#if ORDER == 8
    float4 mode[K][NV / 4];
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < NV / 4; ++j) mode[k][j] = load4(values + ulong(K * NV) * id + NV * k + 4 * j);
    close_matrix(p, tables, mode, (thread float *)row);
#else
    for (int j = 0; j < K * NV; ++j) row[j] = values[ulong(K * NV) * id + j];
#endif
    device const float *smooth = back + ulong(OUT + STEP * NV) * id, *b = smooth + OUT;
    Sum sum = {0, 0};
    float last[OUT];
    for (int k = 0; k < OUT; ++k) last[k] = smooth[k];
    for (int j = 0; j < NV; ++j, b += STEP) {
        const float3 r = K == 1 ? float3(scale * row[j], 0, 0)
                                : float3(row[j], row[(NV + j) % (K * NV)], row[(2 * NV + j) % (K * NV)]);
        sum.re += b[0] * r;
        sum.im += b[1] * r;
        if (LAYER == DLPN) for (int k = 0; k < OUT; ++k) last[k] += row[(3 * NV + j) % (K * NV)] * b[(2 + k) % STEP];
    }
    put(p, sum, (thread float *)u);
    for (int k = 0; k < OUT; ++k) u[k] += last[k];
#else
    device const float *v = values + (VECTOR ? 3 : 1) * id;
    put(p, {VECTOR ? load(v) : float3(scale * v[0], 0, 0), 0}, (thread float *)u);
#endif
    for (int k = 0; k < OUT; ++k) out[OUT * id + k] += u[k];
}
#elif EQUATION == 0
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
// The Laplace rows times a phase, and the smooth rest of the kernel, by the density: see layerpot_vr8.metal.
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
    const Wave v = local_wave(p, tables);
    Sum sum = {0, 0}, smooth = {0, 0}, last = {0, 0};
    for (int j = 0; j < NV; ++j) {
        const float3 d = t - load(p.x[j]);
        float2 c = 0;
        const float2 a = split_node(p, tables, v, j, weight[j], d, s[j], c, smooth);
        if (LAYER == DLP || LAYER == SLP) {
            const float2 r = (LAYER == SLP ? p.alpha : 1) * row[j] * a;
            sum.re.x += r.x;
            sum.im.x += r.y;
            continue;
        }
        const float3 r(row[j], row[(NV + j) % (K * NV)], row[(2 * NV + j) % (K * NV)]);
        sum.re += a.x * r;
        sum.im += a.y * r;
        if (LAYER != DLPN) continue;
        c *= row[(3 * NV + j) % (K * NV)];
        last.re += c.x * d;
        last.im += c.y * d;
    }
    const float2 f = smooth_factor(v);
    sum.re += f.x * smooth.re - f.y * smooth.im + v.k2.x * last.re - v.k2.y * last.im;
    sum.im += f.x * smooth.im + f.y * smooth.re + v.k2.x * last.im + v.k2.y * last.re;
    put(p, sum, out + OUT * id);
}
#else
// ---- Stokes, steps 5 and 6 at once, then steps 4, 7 and 8. ----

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
    fit_density(p, tables, density, fit, g, id, threads);
    for (int q = first + int(id); q < end; q += threads) {
        const int target = pairs[q].y;
        const Point t = to_local(p, x[target], x_lo[target]);
        const float3 a = TRACTION ? to_axes(p, normal[target]) : t.hi;
        device const float *row = rows + ulong(STORE) * (q - call.close);
        const Sum u = pair_sum(p, tables, (threadgroup const float4 *)g, t, a, row, row[NE], row + NE + 1);
        put(p, u, out + OUT * q);
    }
}
#endif

#if !SEPARATE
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
#endif
