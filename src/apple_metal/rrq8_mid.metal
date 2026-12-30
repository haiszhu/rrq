#if !SEPARATE
// ---- Steps 1 and 3 at once. ----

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
        nodal(p, tables, j, sigma + IN * NV * patch, v);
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
        weigh(v, w);
        for (int c = 0; c < PARTS; ++c) at[PARTS * i + c] = v[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 k = float2(tables.wave[0], tables.wave[1]) / p.alpha;
    for (int q = first + int(id); q < end; q += threads) {
        const int target = pairs[q].y;
        const float3 t = to_local(p, x[target], x_lo[target]).hi;
        const float3 a = TRACTION ? to_axes(p, normal[target]) : 0;
        direct_sum(p, (threadgroup const float4 *)at, call.nodes, t, a, k, out + OUT * q);
    }
}
#endif
