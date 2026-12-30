// What the libraries and rrq launch their Metal kernels with. launch.m has the bodies.
#ifndef PG_LAUNCH_H
#define PG_LAUNCH_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Order 8. ----

enum {
    RRQ8_DLP = 0, RRQ8_SLP = 1, RRQ8_SLPN = 2, RRQ8_DLPN = 3,
    RRQ8_HELM_DLP = 4, RRQ8_HELM_SLP = 5, RRQ8_HELM_SLPN = 6, RRQ8_HELM_DLPN = 7,
    RRQ8_STO_DLP = 8, RRQ8_STO_SLP = 9, RRQ8_STO_SLPN = 10, RRQ8_STO_DLPN = 11
};

/* The same for all patches, from rrq8_metal_reference_r64 in rrq8_tables.f90.
   R=654, the nodes of VR orders 8, 9, 11, 14, 18 and 21. */
typedef struct rrq8_metal_tables {
    const double *mid_interp, *mid_weights; /* (R,36) from the VR8 nodes, (R) before the Jacobian */
    const double *gl, *wgl, *leg;        /* (8), (8), (8,8) GL8 values to Legendre coefficients */
    const double *koorn_v, *koorn_u;     /* (36,36) Koornwinder polynomials at the VR8 nodes, one a column, and the inverse */
    const double *koorn_du, *koorn_dv;   /* (36,36) derivatives in the reference triangle, from and at the VR8 nodes */
    const double *edge_interp;           /* (24,36) from the VR8 nodes to the GL8 nodes of the edges, in sxbd's order */
    /* Order 4 has mid_interp(R,15), from the 10 nodes and 5 bubbles, mid_weights(R), koorn_du and koorn_dv (10,10), edge_interp
       (12,10) to its four nodes an edge, and these, from rrq4_gpu_reference_r64
       in rrq4_tables.f90. By layer, (6,12): a level's finer nodes, first to last-1, which are rows first+shift to last-1+shift
       of the R, and the rho of its ellipses, off the surface and on it. */
    const int *first, *last, *shift;
    const double *rho_off, *rho;
    const double *hermite, *foci;        /* (15,30) the nodes and bubbles from x-x_1, rts and rps at the nodes, (6,10) from x */
    const double *curvature, *cubic;     /* (10,3) and (1), of the quadric, as rrq4_mod.f90 has them */
    const double *gl4, *hermite8;        /* its edges have four nodes, (4), and the eight of gl from the four and their
                                            slopes, (8,8) */
    const double *panel, *wparam;        /* (80) and (80), nodes and weights of the levels 0 to 3 of an edge */
    const double *weights;               /* (10) of the patch's own nodes, before the Jacobian */
    const double *harmonic_value;        /* (4,64) twice, qa4_lap3d_mod's: a fit's fields from its coefficients */
    const int *harmonic_index;
    int rows;                            /* R */
} rrq8_metal_tables;

enum { NV = 36, NMID = 654, RULES = 6, NE = 24, BLOCK = 36, TERMS = 10 };
enum { LAPLACE, HELMHOLTZ, STOKES };
enum { NV4 = 10, NQ4 = 15, NE4 = 12, NPANEL4 = 80 }; // of order 4

// Both Metal patch layouts start with this frame.
struct patch_frame {
    float m[3][3], m_lo[3][3], c[3], c_lo[3];
    float alpha, orientation;
};
_Static_assert(sizeof(struct patch_frame) == 26*sizeof(float), "frame in vr8_head.metal and vr4.metal");

// The structures of vr8_head.metal.
struct patch {
    struct patch_frame frame;
    float ball[3], ball_lo[3], ball_r2, ball_r2_lo;
    float corner[3][3], corner_lo[3][3], chord[3], inward[3][2];
    float bend[4];
    float x[NV][3], n[NV][3], jacobian[NV];
    float y[NE][3], y_lo[NE][3], dy[NE][3];
    float edge[3][8][3], edge_lo[3][8][3];
};
struct tables {
    int first[RULES], last[RULES];
    float t[8], t_lo[8], w[8], lambda[8], leg[8][8];
    float cut[RULES], over[RULES], surface[RULES];
    float ellipse[2];
    float mode[NV][NV], to_mode[NV][NV];
    float du[NV][NV], dv[NV][NV], edge[NE][NV];
    float power[8][8];
    float wave[2], wave2, series[5][TERMS][2];
    int terms;
    float panel[NPANEL4][2], cubic[NPANEL4 + 8][4];
    float harmonic[64][4];
    int place[64][4];
    float hermite[NQ4][3*NV4], foci[6][NV4], curvature[3][NV4], misfit;
};
struct call {
    int targets, blocks;
    int patches, rule, node, nodes;
    int first, base, close;
};

_Static_assert(sizeof(struct patch) == 4*677, "rrq_mod.f90 and the .mw files have this size too");

// Order 4: the structure of vr4.metal. It begins as patch does.
struct patch4 {
    struct patch_frame frame;
    float x[NV4][3], rts[NV4][3], rps[NV4][3], n[NV4][3];
    float four[NE4][3], slope[NE4][3];
    float y[NE][3], y_lo[NE][3], dy[NE][3];
    float edge[3][8][3], edge_lo[3][8][3];
    float corner[3][3], corner_lo[3][3];
};
_Static_assert(sizeof(struct patch4) <= sizeof(struct patch), "the .mw files reserve that");

static inline void split(double v, float *hi, float *lo)
{
    *hi = (float)v;
    *lo = (float)(v - *hi);
}
// The coefficients of t^n, n < 8, from those of the Legendre polynomials.
void pg8_metal_powers(const double l[8], double s[8]);
// The tables of a layer. margin scales the distance of the rules' cuts, zk is the wavenumber and reach the largest distance.
void pg8_metal_tables(const rrq8_metal_tables *a, int layer, double margin, const double *zk, double reach, struct tables *t);
// The layer of ikernel, 1 to 13, or -1: no code yet for the Laplace DLPnn.
int pg8_metal_layer(int ikernel);

// ---- Order 16. ----

/* The same for all patches, from rrq_gpu_tables. The finer nodes are those of the four mid levels, R=sum(nodes). */
struct constants;                        // of pack.h
typedef struct rrq16_metal_tables {
    int nodes[4], groups[4];             /* finer nodes and balls of each level */
    const int *offsets, *types;          /* the first node of each ball, from 0, and 1 for the balls of a square */
    const double *interp, *weights;      /* (nodes(l),136) one level after another, (R) before the Jacobian */
    const double *gl, *wgl, *leg;        /* (16), (16), (16,16) values to Legendre coefficients */
    const double *wparam, *refine;       /* (464), (464,16) for 1, 4, 8 and 16 panels of an edge */
    const double *koorn_v, *koorn_u;     /* (136,136) Koornwinder polynomials at the VR16 nodes, and the inverse */
} rrq16_metal_tables;

enum { NV16 = 136, NG16 = 16, NQ16 = 464 };

// Steps 1 and 2 at order 16, from the calls of order 8.
int pg16_gpu_interpolate_r64(const rrq16_metal_tables *t, int patches, const void *patch, const void *sigma, void *x, void *nx);
int pg16_gpu_route_r64(int ikernel, const rrq16_metal_tables *t, const void *start, const void *tx, const void *hself,
                       const void *patch, void *group);

// ---- Device arrays. An array is a shared MTLBuffer, and its address is the buffer's. ----

void pg_gpu_reserve(double bytes, int64_t *address);         // 0 without a GPU. It stays until pg_gpu_free
int pg_gpu_copy(const void *from, void *to);                 // of what the host wrote, before a step takes it. 0
int pg_gpu_wait(void);                                       // for all that is queued. 1 if a step failed
void pg_gpu_free(void);                                      // all arrays

#ifdef __cplusplus
}
#endif

#ifdef __OBJC__
#import <Metal/Metal.h>
#define ARRAY(address) ((__bridge id<MTLBuffer>)(void *)(address))
#define BIND(pass, ...)                                                                                     \
    do {                                                                                                    \
        id<MTLBuffer> list_[] = {__VA_ARGS__};                                                              \
        for (int i_ = 0; i_ < (int)(sizeof list_/sizeof *list_); ++i_) [pass setBuffer:list_[i_] offset:0 atIndex:i_]; \
    } while (0)
// The arrays that go with one at order 16, by name: those of a patch with copy-in's sx, and what a step leaves for the next ones.
// Each is made by the step that writes it, with the size it needs by then.
NSMutableDictionary<NSString *, id<MTLBuffer>> *pg_gpu_parts(const void *array);
#define KEY(name, c) [@name stringByAppendingFormat:@"%d", c]  // the name of an array of component c
id<MTLBuffer> pg_gpu_new(double numbers);                    // of 4 bytes. nil without a GPU or the memory
id<MTLCommandBuffer> pg_gpu_commands(NSString *step);        // queued. The caller commits it
// Add values(nout,count) of the targets ids(count), from 0, to pot(nout,m), in two floats.
int pg16_gpu_add_r64(id<MTLBuffer> ids, id<MTLBuffer> values, int count, int nout, void *pot);
// A pass of one of the Stokes kernels at order 16, with its struct Call at index at: count threads, or one threadgroup a patch.
// arrays go to the indices from 0 on, the first one standing in for nil, and constants, when given, to 29.
int pg16_gpu_stokes(const char *source, NSString *kernel, int patches, int count, int mode, int flag, int at,
                    const struct constants *constants, int narrays, id<MTLBuffer> const __strong *arrays);
#define STOKES16(source, kernel, patches, count, mode, flag, at, constants, ...)                                          \
    pg16_gpu_stokes(source, kernel, patches, count, mode, flag, at, constants,                                            \
                    (int)(sizeof((id<MTLBuffer> __strong[]){__VA_ARGS__})/sizeof(id)), (id<MTLBuffer> __strong[]){__VA_ARGS__})
// For step 6: near self(count) of group's list, from self and the solid angles.
int pg16_gpu_self_r64(const void *group, const void *self, id<MTLBuffer> omega, int count);
// Start a kernel from the source text, compiled once for each layer. The caller sets its arrays and dispatches it,
// and pg_gpu_end queues it. Steps run in the order in which they are queued. nil if the GPU cannot run it.
id<MTLComputeCommandEncoder> pg_gpu_start(const char *source, NSString *kernel, int layer);
void pg_gpu_end(id<MTLComputeCommandEncoder> pass);
// All of a step with a thread for each of the m targets, or for each of its edges, threads = 3. 0, -3 where there is no code yet,
// or -4 without a GPU. The kernel has the patches at 0, the targets in two floats at 1 and 2, their patches at 3, group at 4,
// the layer's tables at 5, with the cuts moved by margin and the wavenumber zk, and its count own arrays from 6 on.
int pg8_gpu_targets(const char *source, NSString *kernel, int ikernel, const rrq8_metal_tables *tables, int nv, double margin,
                    const double *zk, int threads, int64_t m, const void *patch, const void *tx, const void *start,
                    const void *group, int count, const void *const *own);
#endif
#endif
