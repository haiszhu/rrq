// Order 16 on Metal, for the steps one by one: copy in and copy out, in two floats a value, and the launch of step 8. Its kernels
// are in rrq16_close.metal, rrq16_stokes.metal and rrq16_helmholtz.metal.
#import "patchgeom16/apple_metal/launch.h"
#include "rrq16_pack.h"
#include <limits.h>
#include <string.h>

extern const char rrq16_metal_source[], rrq16_stokes_close_source[], rrq16_helmholtz_close_source[];

// The arrays in the order of rrq_copy_in_r64: start(P+1) from 0, tx(3,m), tnx(3,m), self(m), hself(m), the patches and
// sigma(nin,136,P). The patches' array has sx(3,136,P), and what goes with it. Positions are less the mean node of their patch, and
// "low" ones are the third floats of others.
int rrq16_metal_copy_in_r64(const rrq16_metal_tables *t, int patches, int ne, const double *x, const double *nx, const double *w,
                            const double *du, const double *dv, const double *r_vert, const double *edge, const double *deriv,
                            const int64_t *local_start, int64_t m, const double *tx, const double *tnx, const int *self,
                            const int *hself, int nin, const double *sigma, int64_t address[7])
{
    enum { n = NG16, q = NQ16 };
    const size_t P = patches;
    if ((ne != n && ne != q) || m > INT_MAX/3) return -2;
    const double bytes[7] = {4.*(P + 1), 24.*m, 24.*m, 4.*m, 4.*m, 8.*408*P, 8.*nin*NV16*P};
    for (int i = 0; i < 7; ++i) {
        pg_gpu_reserve(bytes[i], &address[i]);
        if (!address[i]) return -4;
    }
#define FLOATS(array) ((float *)(array).contents)
    // Reading contents keeps an array until the pool ends, and Fortran and MEX callers have no pool.
    @autoreleasepool {
        int *start = ARRAY(address[0]).contents;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts((void *)address[5]);
        a[@"sx"] = ARRAY(address[5]);
        a[@"normal"] = pg_gpu_new(816.*P);
        a[@"sw"] = pg_gpu_new(272.*P);
        a[@"du"] = pg_gpu_new(816.*P);
        a[@"dv"] = pg_gpu_new(816.*P);
        a[@"vertices"] = pg_gpu_new(18.*P);
        a[@"edge"] = pg_gpu_new(18.*n*P);
        a[@"deriv"] = pg_gpu_new(18.*n*P);
        a[@"deriv low"] = pg_gpu_new(9.*n*P);
        a[@"sxbd"] = pg_gpu_new(18.*q*P);
        a[@"sxbd low"] = pg_gpu_new(9.*q*P);
        a[@"dsxbd"] = pg_gpu_new(18.*q*P);
        a[@"wparam"] = pg_gpu_new(2*q);
        a[@"ends"] = pg_gpu_new(36.*P);
        a[@"ends low"] = pg_gpu_new(18.*P);
        a[@"gauge"] = pg_gpu_new(6.*P);
        a[@"root sx"] = pg_gpu_new(18.*n*P);
        a[@"root sx low"] = pg_gpu_new(9.*n*P);
        a[@"root line"] = pg_gpu_new(18.*n*P);
        a[@"coeff"] = pg_gpu_new(288.*P);
        a[@"coeff low"] = pg_gpu_new(18.*P);
        id<MTLBuffer> low = pg_gpu_parts((void *)address[1])[@"low"] = pg_gpu_new(3.*m);
        if (a.count < 21 || !low) {
            pg_gpu_free();
            return -7;
        }
        pack(t->wparam, q, NULL, 2, FLOATS(a[@"wparam"]), NULL);
        pack(tnx, 3*m, NULL, 2, FLOATS(ARRAY(address[2])), NULL);
        memcpy(ARRAY(address[3]).contents, self, 4*m);
        memcpy(ARRAY(address[4]).contents, hself, 4*m);
        pack(sigma, nin*NV16*P, NULL, 2, FLOATS(ARRAY(address[6])), NULL);
        pack(nx, 408*P, NULL, 2, FLOATS(a[@"normal"]), NULL);
        pack(w, NV16*P, NULL, 2, FLOATS(a[@"sw"]), NULL);
        pack(dv, 408*P, NULL, 2, FLOATS(a[@"dv"]), NULL);
        const struct edges edges = {FLOATS(a[@"ends"]), FLOATS(a[@"ends low"]), FLOATS(a[@"edge"]), FLOATS(a[@"deriv"]),
                                    FLOATS(a[@"deriv low"]), FLOATS(a[@"root sx"]), FLOATS(a[@"root sx low"]),
                                    FLOATS(a[@"coeff"]), FLOATS(a[@"coeff low"]), FLOATS(a[@"root line"])};
        start[P] = (int)m;
        for (size_t b = 0; b < P; ++b) {
            // The origin is the mean node, the gauge the mean normal, and du x dv is on the side of the normals.
            double origin[3], normal[3] = {0, 0, 0}, turned[408], side = 0;
            const double *u = du + 408*b, *v = dv + 408*b, *vertices = r_vert + 9*b;
            const size_t first = local_start[b] - 1, count = local_start[b + 1] - local_start[b];
            centroid(x + 408*b, origin);
            for (size_t i = 0; i < 408; ++i) {
                const size_t k = i - i%3, c1 = k + (i + 1)%3, c2 = k + (i + 2)%3;
                normal[i%3] += nx[408*b + i];
                side += (u[c1]*v[c2] - u[c2]*v[c1])*nx[408*b + i];
            }
            const double norm = sqrt(normal[0]*normal[0] + normal[1]*normal[1] + normal[2]*normal[2]);
            if (!(norm > 0) || !isfinite(norm) || !(fabs(side) > 0) || !isfinite(side)) {
                pg_gpu_free();
                return -1;
            }
            for (int c = 0; c < 3; ++c) normal[c] /= norm;
            for (size_t i = 0; i < 408; ++i) turned[i] = side > 0 ? u[i] : -u[i];
            start[b] = (int)first;
            pack(tx + 3*first, 3*count, origin, 2, FLOATS(ARRAY(address[1])) + 6*first, FLOATS(low) + 3*first);
            pack(normal, 3, NULL, 2, FLOATS(a[@"gauge"]) + 6*b, NULL);
            pack(turned, 408, NULL, 2, FLOATS(a[@"du"]) + 816*b, NULL);
            pack(x + 408*b, 408, origin, 2, FLOATS(a[@"sx"]) + 816*b, NULL);
            pack(vertices, 9, origin, 2, FLOATS(a[@"vertices"]) + 18*b, NULL);
            for (size_t e = 0; e < 3; ++e) {
                const size_t r = 3*b + e;
                const double *s = edge + 3*ne*r, *ds = deriv + 3*ne*r;
                double y[3*q], dy[3*q];
                if (ne == n) refine_edge(s, ds, x + 408*b, t->refine, n, q, y, dy);
                pack(ne == n ? y : s, 3*q, origin, 2, FLOATS(a[@"sxbd"]) + 6*q*r, FLOATS(a[@"sxbd low"]) + 3*q*r);
                pack(ne == n ? dy : ds, 3*q, NULL, 2, FLOATS(a[@"dsxbd"]) + 6*q*r, NULL);
                pack_edge(&edges, b, e, 2, n, t->leg, t->gl, vertices, origin, s, ds);
            }
        }
        return 0;
    }
}

int rrq16_metal_copy_out_r64(const void *u, int64_t m, const int *ids, int nout, int nt, double *pot)
{
    @autoreleasepool {
        int info = pg_gpu_wait() ? -100 : 0;
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(u);
        for (NSString *step in a)                                    // what a step says of each patch, target or edge. 0 is good
            for (size_t i = 0; !info && i < a[step].length/4; ++i)
                if (((const int *)a[step].contents)[i]) info = -100;
        if (!info) {
            const float *v = ARRAY(u).contents;
            memset(pot, 0, sizeof(double)*nout*nt);
            for (int64_t i = 0; i < m; ++i)
                for (int k = 0; k < nout; ++k)
                    pot[nout*(size_t)(ids[i] - 1) + k] += (double)v[2*(nout*i + k)] + v[2*(nout*i + k) + 1];
        }
        pg_gpu_free();
        return info;
    }
}

// Step 4 for Helmholtz: back gets the density and the wave number's constants, for step 8. The phases themselves, one for each
// target and node, are phase_rows'.
int rrq16_metal_density_r64(const double *zk, const void *sigma, void *back)
{
    @autoreleasepool {
        id<MTLBuffer> density = ARRAY(sigma),
                      wave = [density.device newBufferWithLength:sizeof(struct wave) options:MTLResourceStorageModeShared];
        if (!wave) return -7;
        fill_wave(wave.contents, zk);
        pg_gpu_parts(back)[@"wave"] = wave;
        pg_gpu_parts(back)[@"density"] = density;
        return 0;
    }
}

// Step 8 for Helmholtz: the Laplace rows of step 7 with their phases, times the density, in values.
static int phase_and_sum(int ikernel, int P, NSMutableDictionary<NSString *, id<MTLBuffer>> *a,
                         NSMutableDictionary<NSString *, id<MTLBuffer>> *b, NSMutableDictionary<NSString *, id<MTLBuffer>> *c,
                         NSMutableDictionary<NSString *, id<MTLBuffer>> *phase, id<MTLBuffer> values)
{
    static NSString *const kernel[4] = {@"phase_rows_dlp", @"phase_rows_slp", @"phase_rows_slpn", @"phase_rows_dlpn"};
    const int *offsets = b[@"offsets"].contents, *start = c[@"windows"].contents;
    int most = 0;
    for (int w = 0; start[w] < P; ++w) most = MAX(most, offsets[start[w + 1]] - offsets[start[w]]);
    id<MTLBuffer> rows = pg_gpu_new(4.*NV16*(ikernel > 7 ? 3 : 1)*most);     // of a window, and then of the next
    if (!rows) return -7;
    for (int w = 0; start[w] < P; ++w) {
        const int first = start[w], call[] = {first, offsets[first], offsets[first]};
        const MTLSize patches = MTLSizeMake(start[w + 1] - first, 1, 1), threads = MTLSizeMake(256, 1, 1);
        if (offsets[start[w + 1]] == offsets[first]) continue;
        id<MTLComputeCommandEncoder> pass = pg_gpu_start(rrq16_helmholtz_close_source, kernel[ikernel - 6], 0);
        if (!pass) return -4;
        BIND(pass, b[@"offsets"], c[KEY("laplace", w)], a[@"frame"], b[@"near tx"], a[@"sx"], a[@"normal"], a[@"sw"], rows,
             phase[@"wave"]);
        [pass setBytes:call length:sizeof call atIndex:9];
        [pass dispatchThreadgroups:patches threadsPerThreadgroup:threads];
        pg_gpu_end(pass);
        pass = pg_gpu_start(rrq16_helmholtz_close_source, ikernel > 7 ? @"apply_rows_gradient" : @"apply_rows_scalar", 0);
        if (!pass) return -4;
        BIND(pass, b[@"offsets"], rows, phase[@"density"], values);
        [pass setBytes:call length:sizeof call atIndex:4];
        [pass dispatchThreadgroups:patches threadsPerThreadgroup:threads];
        pg_gpu_end(pass);
    }
    return 0;
}

// Step 8: the sums of step 7's integrands, in uc, with step 5's weights, in the caller's axes. Added to pot. back is for Helmholtz.
int rrq16_metal_close_r64(int ikernel, const rrq16_metal_tables *t, int patches, const void *group, const void *frame,
                          const void *uc, const void *back, void *pot)
{
    static NSString *const kernel[5] = {nil, @"contract16", @"contract16_slpn", @"contract16_slp", @"contract16_dlpn"};
    if (!t || ikernel == 5) return -3;                           // no launch yet: Laplace DLPnn
    @autoreleasepool {
        NSMutableDictionary<NSString *, id<MTLBuffer>> *a = pg_gpu_parts(frame), *b = pg_gpu_parts(group), *c = pg_gpu_parts(uc),
            *checks = pg_gpu_parts(pot);
        const int near = ((const int *)b[@"offsets"].contents)[patches], helmholtz = ikernel > 5 && ikernel < 10,
                  nout = helmholtz ? (ikernel > 7 ? 6 : 2) : ikernel > 9 || ikernel%2 == 0 ? 3 : 1;
        id<MTLBuffer> offsets = b[@"offsets"], self = b[@"near self"], ids = b[@"near"], values = pg_gpu_new(2.*nout*near);
        struct constants constants;
        memset(&constants, 0, sizeof constants);
        pack_constants(t->gl, t->wgl, NG16, &constants);
        checks[@"patch"] = a[@"info"];
        for (NSString *step in @[@"info fit", @"info swap", @"info angle"]) checks[step] = c[step];
        if (!values) return -7;
        if (!near) return 0;
        if (helmholtz) {
            const int info = phase_and_sum(ikernel, patches, a, b, c, pg_gpu_parts(back), values);
            return info ? info : pg16_gpu_add_r64(ids, values, near, nout, pot);
        }
        if (ikernel < 5) {
            id<MTLComputeCommandEncoder> pass = pg_gpu_start(rrq16_metal_source, kernel[ikernel], 0);
            if (!pass) return -4;
            BIND(pass, offsets, self, c[@"g10"], c[@"g30"], c[@"gas0"], ikernel == 4 ? c[@"w5"] : c[@"f00"], c[@"w1"], c[@"w3"],
                 c[@"omega"], c[@"roots"], c[@"levels"], ikernel == 4 ? a[@"deriv"] : a[@"local deriv"], a[@"frame"],
                 a[@"root line"], a[@"root sx"], a[@"root sx low"], a[@"coeff"], a[@"coeff low"], b[@"near tx"], b[@"near low"], values);
            [pass setBytes:&constants length:sizeof constants atIndex:21];
            if (ikernel == 4) {
                [pass setBuffer:a[@"deriv low"] offset:0 atIndex:22];
                [pass setBuffer:c[@"swap"] offset:0 atIndex:23];
                [pass setBuffer:c[@"jacobian"] offset:0 atIndex:24];
            }
            [pass dispatchThreadgroups:MTLSizeMake(patches, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            pg_gpu_end(pass);
            return pg16_gpu_add_r64(ids, values, near, nout, pot);
        }
        // The components' Laplace sums, those of the tractions on the target's normal, then the combined SLPn and the edge term.
        const bool S = ikernel == 11, traction = ikernel > 11;
        const int op = S ? 1 : ikernel == 10 ? 2 : ikernel == 12 ? 4 : 8;
        id<MTLBuffer> work = pg_gpu_new(6.*near), tnx = c[@"tnx"];
#define SWAPS c[@"w1"], c[@"w3"], c[@"roots"], c[@"levels"], a[@"local deriv"], a[@"frame"], a[@"root sx"], b[@"near tx"], \
              a[@"root sx low"], b[@"near low"], a[@"root line"], a[@"coeff"], a[@"coeff low"]
        int info = 0;
        for (int i = 0; i < 4 && !info; ++i) {
            id<MTLBuffer> g1 = c[KEY("g1", i)], gas = c[KEY("gas", i)];
            info = traction || i == 3
                       ? STOKES16(rrq16_stokes_close_source, @"contract_vector", patches, near, 0, 0, 9, &constants, offsets, self, g1,
                                  gas, c[@"omega"], work, tnx, ids, nil, nil, nil, nil, nil, nil, nil, nil, SWAPS)
                       : STOKES16(rrq16_stokes_close_source, @"contract_scalar", patches, near, 0, S, 8, &constants, offsets, self, g1,
                                  c[KEY("g3", i)], gas, c[@"omega"], c[KEY("f0", i)], work, nil, nil, nil, nil, nil, nil, nil, nil,
                                  SWAPS);
            if (i < 3)
                info = info || STOKES16(rrq16_stokes_close_source, @"insert_component", 0, near, i, traction, 4, NULL, work, tnx, ids,
                                        values);
        }
        info = info || (op == 8 ? STOKES16(rrq16_stokes_close_source, @"finish16_dlpn", patches, near, 0, 0, -1, &constants, offsets,
                                           work, values, a[@"deriv"], a[@"deriv low"], c[@"ef0"], c[@"ef1"], c[@"ef2"], a[@"en0"],
                                           a[@"en1"], a[@"en2"], c[@"eg0"], c[@"eg1"], c[@"eg2"], tnx, ids, SWAPS, nil, c[@"w5"])
                                : STOKES16(rrq16_stokes_close_source, @"finish_close", patches, near, op, 0, 13, &constants, offsets,
                                           work, values, a[@"boundary"], a[@"tangent"], c[@"ef0"], c[@"ef1"], c[@"ef2"], a[@"en0"],
                                           a[@"en1"], a[@"en2"], tnx, ids, nil, a[@"boundary low"], b[@"near tx"], SWAPS));
        return info ? -4 : pg16_gpu_add_r64(ids, values, near, nout, pot);
    }
}
