// Order 4: its patch, what the finer nodes come from and the level of a target. Everything else of steps 1 and 2 is in vr8.metal.

// As patch4 of launch.h: the caller's arrays in the patch's frame.
struct Patch {
    float m[3][3], m_lo[3][3], c[3], c_lo[3];       // local x = m (x - c), the rows of m
    float alpha, orientation;
    float x[NV][3], rts[NV][3], rps[NV][3], n[NV][3];
    float four[NE][3], slope[NE][3];                // edges 3->1, 1->2, 2->3 at the four nodes of the fit
    float y[3 * NG][3], y_lo[3 * NG][3], dy[3 * NG][3]; // and at the NG nodes of the weights, with the slopes of edge
    float edge[3][NG][3], edge_lo[3][NG][3];        // the powers of t through those
    float corner[3][3], corner_lo[3][3];            // the vertices
};

inline float3 to_axes(device const Patch &p, float3 v); // in vr8.metal
inline float area(device const Patch &p, int j) { return length(cross(load(p.rts[j]), load(p.rps[j]))); }

// What the finer nodes come from, as pg4_interpolate has it: the positions of degree 4, by nodes and slopes, at the nodes and as
// five bubbles, with the density and the normal times the Jacobian, rts x rps on the side of n. Its real part goes with the
// position, an imaginary one with the normal, and a vector density is third.
inline void nodal(device const Patch &p, constant Tables &t, int k, device const float *s, thread float4 *v)
{
    const float3 first = load(p.x[0]);
    float3 x = k < NV ? first : 0, n = 0;
    for (int j = 0; j < NV; ++j)
        x += t.hermite[k][j] * (load(p.x[j]) - first) + t.hermite[k][NV + j] * load(p.rts[j]) +
             t.hermite[k][2 * NV + j] * load(p.rps[j]);
    if (k < NV) n = cross(load(p.rts[k]), load(p.rps[k]));
    if (k < NV && dot(n, load(p.n[k])) < 0) n = -n;
    v[0] = float4(x, k < NV && EQUATION != STOKES ? s[IN * k] : 0);
    v[1] = float4(n, k < NV && EQUATION == HELMHOLTZ ? s[IN * k + IN - 1] : 0);
    if (EQUATION == STOKES) v[2 % FIELDS] = k < NV ? float4(to_axes(p, load(s + IN * k)), 0) : 0;
}
// The rule's weight w on what the interpolation gives at one of its nodes. A single layer's density takes the area too, |rts x rps|.
inline void weigh(thread float4 *v, float w)
{
    if (DOUBLE) { v[1].xyz *= w; return; }
    const float area = w * length(v[1].xyz);
    if (EQUATION == STOKES) v[1] = area * v[2 % FIELDS];
    else { v[0].w *= area; v[1].w *= area; }
}

// The height of s, a point less node 1, over the quadric there.
inline float height(float3 s, float3 along, float3 across, float3 up, float3 bend)
{
    const float a = dot(s, along), b = dot(s, across);
    return dot(s, up) - a * (bend.x * a + bend.y * b) - bend.z * b * b;
}

// The level for a target, 0 to 5, or 6 for a close one, as pg4_route_r64 has it: the first whose ellipses around the edges and
// medians all exclude it. The quadric is the surface near node 1, its height in units of 0.0003 sqrt(area). A target nearer to it
// than max(1, (d^2/(0.75 J))^2) takes the cuts surface, where the nodes fit the quadric. For the Stokes SLPn its normal a has to be
// the quadric's too, to a sine of 0.01 times that. The layers with the same cuts on the surface as off it have them twice.
inline int classify(device const Patch &p, constant Tables &t, float3 x, float3 a)
{
    const int from[6] = {0, 1, 2, 0, 1, 2}, to[6] = {1, 2, 0, 5, 3, 4}; // edges 12, 23, 31, then the medians
    const float3 d = x - load(p.x[0]), u = load(p.rts[0]), v = load(p.rps[0]), n = cross(u, v);
    const float jacobian = length(n), size2 = jacobian * jacobian;
    const float3 along = cross(v, n) / size2, across = cross(n, u) / size2, up = n / (0.0003f * jacobian * sqrt(0.5f * jacobian));
    float3 r[NV], f[6] = {0, 0, 0, 0, 0, 0}, bend = 0;  // the vertices, then the middles of edges 31, 12 and 23, all less node 1
    for (int j = 0; j < NV; ++j) {
        r[j] = load(p.x[j]) - load(p.x[0]);
        for (int k = 0; k < 6; ++k) f[k] += t.foci[k][j] * r[j];
        bend += dot(r[j], up) * float3(t.curvature[0][j], t.curvature[1][j], t.curvature[2][j]);
    }
    float ratio = INFINITY, misfit = 0;
    for (int k = 0; k < 6; ++k) {
        const float q = (distance(d, f[from[k]]) + distance(d, f[to[k]])) / distance(f[from[k]], f[to[k]]);
        ratio = min(ratio, k < 3 ? q : 0.5f + 0.5f * q);
    }
    for (int j = 0; j < NV; ++j) {
        const float h = height(r[j], along, across, up, bend);
        misfit += h * h;
    }
    const float far = dot(d, d) / (0.75f * jacobian), near = max(1.0f, far * far);
    bool thin = t.misfit * misfit <= 2.25f && abs(height(d, along, across, up, bend)) <= near;
    if (EQUATION == STOKES && LAYER == SLPN && 0.01f * near < 1) {
        const float q = dot(d, along), s = dot(d, across);
        const float3 slope = up - (2 * bend.x * q + bend.y * s) * along - (bend.y * q + 2 * bend.z * s) * across, tilt = cross(slope, a);
        thin &= dot(tilt, tilt) <= 0.0001f * near * near * dot(slope, slope);
    }
    constant float *cut = thin ? t.surface : t.cut;
    int rule = 0;
    for (int q = 0; q < 6; ++q) rule += ratio <= cut[q];
    return rule;
}
