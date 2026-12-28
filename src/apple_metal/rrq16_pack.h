// How a patch, its edges and the wave number go to the GPU at order 16, for the merged plan and for the steps.
#pragma once
#include <complex.h>
#include <math.h>
#include <string.h>
#include "patchgeom16/apple_metal/pack.h"

// x - a - b t to the last bit: an edge sample less its line is about 50 times
// smaller than either, and the close sum interpolates the difference.
static inline double less_line(double x, double a, double b, double t)
{
    const double p = b * t, low = fma(b, t, -p);
    const double s = x - a, u = s - x, first = (x - (s - u)) - (a + u);
    const double v = s - p, w = v - s, second = (s - (v - w)) - (p + w);
    return v + (first + second - low);
}

// The mean VR node of a patch, sx(3,136): the origin of its packing frame
// and CUDA's centroid.
static inline void centroid(const double *sx, double *center)
{
    center[0] = center[1] = center[2] = 0;
    for (size_t i = 0; i < 408; ++i) center[i % 3] += sx[i] / 136;
}

// The n samples of an edge and the 4n, 8n and 16n made from them, q in all, as rrq16_apply_r64 does: positions less x0, the first
// node of the patch.
static inline void refine_edge(const double *s, const double *ds, const double *x0, const double *refine, size_t n, size_t q,
                               double *x, double *dx)
{
    memcpy(x, s, 3*n*sizeof(double));
    memcpy(dx, ds, 3*n*sizeof(double));
    for (size_t j = n; j < q; ++j)
        for (size_t c = 0; c < 3; ++c) {
            double y = 0, dy = 0;
            for (size_t i = 0; i < n; ++i) {
                y += refine[q*i + j]*(s[3*i + c] - x0[c]);
                dy += refine[q*i + j]*ds[3*i + c];
            }
            x[3*j + c] = y + x0[c];
            dx[3*j + c] = dy;
        }
}

// Edge e of patch b for the roots and the close sums, each array at its place. It runs from the vertex before its own to its own,
// x and dx(3,n) are its samples. Then by component the samples, their first 16 Legendre coefficients, and for float pairs the
// samples less the line of the first two. The low ones are the third floats that the level-4 polish and the close sums read.
struct edges {
    float *ends, *ends_low, *edge, *deriv, *deriv_low, *root_sx, *root_sx_low, *coeff, *coeff_low, *root_line;
};
static inline void pack_edge(const struct edges *to, size_t b, size_t e, int w, size_t n, const double *leg, const double *gl,
                             const double *vertices, const double *origin, const double *x, const double *dx)
{
#define AT(array, i) (to->array ? to->array + (i) : NULL)
    const size_t r = 3*b + e;
    pack(vertices + 3*((e + 2)%3), 3, origin, w, to->ends + w*6*r, AT(ends_low, 6*r));
    pack(vertices + 3*e, 3, origin, w, to->ends + w*(6*r + 3), AT(ends_low, 6*r + 3));
    pack(x, 3*n, origin, w, to->edge + w*3*n*r, NULL);
    pack(dx, 3*n, NULL, w, to->deriv + w*3*n*r, AT(deriv_low, 3*n*r));
    for (size_t c = 0; c < 3; ++c) {
        const size_t at = 3*r + c;
        double z[24], k16[16] = {0}, line[24];
        float low[16];
        for (size_t j = 0; j < n; ++j) {
            z[j] = x[3*j + c] - origin[c];
            for (size_t k = 0; k < 16; ++k) k16[k] += leg[n*j + k]*z[j];
        }
        pack(z, n, NULL, w, to->root_sx + w*n*at, AT(root_sx_low, n*at));
        pack(k16, 16, NULL, w, to->coeff + w*16*at, low);
        if (w == 1) continue;
        memcpy(to->coeff_low + 2*at, low, 2*sizeof(float));
        for (size_t j = 0; j < n; ++j) line[j] = less_line(z[j], k16[0], k16[1], gl[j]);
        pack(line, n, NULL, 2, to->root_line + 2*n*at, NULL);
    }
#undef AT
}

// The phase's constants, as rrq16_helmholtz.metal declares them: with u = k/|k|
// the coefficients of x^q, x = |k|^2 r^2, in cos z, cos z + z sin z,
// k sin z/z, g/r^3 with g = sin z - z cos z, and (k^2 sin z/r - 3 g/r^3)/r^2.
struct wave {
    float k[2][2], square[2][2], size[2], quarter[2], series[5][14][2][2];
};

static void fill_wave(struct wave *out, const double k[2])
{
    const double _Complex z = CMPLX(k[0], k[1]), square = z * z;
    const double length = cabs(z), size = k[0] * k[0] + k[1] * k[1], quarter = 1 / (4 * M_PI);
    const double _Complex u = length > 0 ? z / length : 1;
    pack((const double *)&z, 2, NULL, 2, out->k[0], NULL);
    pack((const double *)&square, 2, NULL, 2, out->square[0], NULL);
    pack(&size, 1, NULL, 2, out->size, NULL);
    pack(&quarter, 1, NULL, 2, out->quarter, NULL);
    double _Complex power = 1;  // u^(2q)
    double even = 1;            // (-1)^q/(2q)!
    for (int q = 0; q < 14; ++q, power *= u * u, even /= -(2.0 * q) * (2 * q - 1)) {
        const double odd = even / (2 * q + 1), a = (2 * q + 2) * (2 * q + 3), b = (2 * q + 4) * (2 * q + 5);
        const double _Complex value[] = {
            even * power,
            even * (1 - 2 * q) * power,
            odd * length * power * u,
            odd * (2 * q + 2) / a * length * length * length * power * u * u * u,
            -odd * (2 * q + 2) * (2 * q + 4) / (a * b) * pow(length, 5) * power * u * u * u * u * u};
        for (int f = 0; f < 5; ++f) pack((const double *)(value + f), 2, NULL, 2, out->series[f][q][0], NULL);
    }
}
