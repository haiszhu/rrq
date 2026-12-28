// Order 8 of the local Laplace, Helmholtz and Stokes DLP, SLP, SLPn and DLPn in
// FP32: what the kernels of every library start with. EQUATION is 0, 1 or 2 and LAYER 0 to 3 in these orders.
//
// Everything of a patch is in its local frame: axes e1, e3 x e1 and e3, the
// normal of the vertex plane, origin off the patch and lengths times alpha, so
// that numbers are of order one. A position that a small distance is taken
// from has two floats, the FP64 value to about 48 bits.
//
// Harmonics B(n,m) are packed as real m = 0, then real and imaginary parts for
// m = 1..n, at n n, n n + 2 m - 1 and n n + 2 m, polar axis = coordinate 1.
// They obey, with B(n,-m) = (-1)^m conj B(n,m),
//   B(n,m)(s+t) = sum B(h,k)(s) B(n-h,m-k)(t),
//   d1 B(n,m) = B(n-1,m),  (d2 +- i d3) B(n,m) = +-B(n-1,m+-1).
//
// The fit F = sum n! grad(Im B(n,m)) a(n,m), n <= 8, has as many quaternions a
// as a patch has nodes. With r = y - x, R = |r| and the solid angle Omega,
//   -4 pi D      = Omega F0 + int (N[F0] + y'.f)/R
//    4 pi grad S = Omega f + int (N[f] - y' F0 - y' x f)/R
//    4 pi S      = Omega P0 + int (N[P0] + y'.p)/R
//   -4 pi grad D = Omega grad F0 + int (N[grad F0] - y' x grad F0)/R
//                  + int (r x (y' F0) + r (y'.f))/R^3.
// The Laplace layers and, times a phase, the Helmholtz ones are rows of these
// for each close pair. The Stokes ones are sums of them for the densities that
// a density gives, see close.
//
// SEPARATE = 1 has one kernel for each step, in its submodule and with order 16's names and an 8. SEPARATE = 0 has the
// kernels that take several steps at once: mid, close_rows and Stokes' close. Both call the same functions.
#include <metal_stdlib>
using namespace metal;

enum { LAPLACE = 0, HELMHOLTZ = 1, STOKES = 2 };
enum { DLP = 0, SLP = 1, SLPN = 2, DLPN = 3 };
enum {
    NV = 36,                                        // nodes, columns of the fit and modes
    NMID = 654,                                     // nodes of the six mid rules, the patch's own first
    NE = 24,                                        // edge nodes
    BLOCK = 36,                                     // consecutive targets in one ball
    TOP = LAYER == SLP ? 8 : 7,                     // degree of the fields at the edges
    NS = (TOP + 1) * (TOP + 1),
    DEG = LAYER == DLPN && EQUATION == LAPLACE ? 6 : TOP, // degree of the fields at the targets
    NB = (DEG + 1) * (DEG + 1),
    NM = 2 * DEG * (DEG + 1),                       // moments of 1/R
    DOUBLE = LAYER == DLP || LAYER == DLPN,         // a double layer
    VECTOR = EQUATION == STOKES || LAYER == SLPN || LAYER == DLPN,
    TRACTION = EQUATION == STOKES && (LAYER == SLPN || LAYER == DLPN),
    IN = EQUATION + 1,                              // floats of a density at a node
    OUT = (VECTOR ? 3 : 1) * (EQUATION == HELMHOLTZ ? 2 : 1), // and of a result at a target
    // The rows of a close pair: the Laplace layer's, and D for the Helmholtz DLPn.
    K = (LAYER == SLPN || LAYER == DLPN ? 3 : 1) + (LAYER == DLPN && EQUATION == HELMHOLTZ ? 1 : 0),
    NC = K * (NB + NE) + (LAYER == DLPN ? 4 * NE : 0), // coefficients of a mode
    // What the mid sums take to a rule's nodes, in float4: see nodal.
    PARTS = EQUATION == STOKES ? 2 + DOUBLE : EQUATION == HELMHOLTZ || DOUBLE ? 2 : 1,
    TERMS = 10
};

// As launch.h has them.
struct Patch {
    float m[3][3], m_lo[3][3], c[3], c_lo[3];       // local x = m (x - c), the rows of m
    float alpha, orientation;                       // sign of the edges' winding against the normals
    float ball[3], ball_lo[3], ball_r2, ball_r2_lo; // global: its targets
    float corner[3][3], corner_lo[3][3], chord[3], inward[3][2];
    float bend[4];                                  // the surface over the vertex plane, and its tolerance
    float x[NV][3], n[NV][3], jacobian[NV];
    float y[NE][3], y_lo[NE][3], dy[NE][3];         // edges 3->1, 1->2, 2->3
    float edge[3][8][3], edge_lo[3][8][3];          // their powers of t
};
struct Tables {
    float t[8], t_lo[8], w[8], lambda[8], leg[8][8]; // Gauss-Legendre, barycentric weights, (k+1/2) P_k(t_i) w_i
    float cut[6], over[6], surface[6];              // see classify
    float ellipse[2];                               // inverse squares of the axes of the swap's ellipse
    float mode[NV][NV], to_mode[NV][NV];            // [mode][node] values, [node][mode] coefficients of a node
    float du[NV][NV], dv[NV][NV], edge[NE][NV];     // [to][from] of a patch's nodes: derivatives, values at the edges
    float power[8][8];                              // [k][node] the coefficient of t^k on an edge
    float wave[2], wave2, series[5][TERMS][2];      // wavenumber, its |k|^2 and the series of phase
    int terms;
};
struct Call {                                       // of the merged kernels
    int targets, blocks;                            // of route
    int patches, rule, node, nodes;                 // of mid: the rule, its first node and size
    int first, base, close;                         // the first pair or patch, or the end of a rule's pairs, the
                                                    // first patch of a window, the first close pair
};

constant float FACT[9] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320};
constant float PI4 = 0.079577471545947667884f;

inline float3 load(device const float *a) { return float3(a[0], a[1], a[2]); }
inline float4 load4(constant float *a) { return float4(a[0], a[1], a[2], a[3]); }
inline float4 load4(device const float *a) { return float4(a[0], a[1], a[2], a[3]); }
