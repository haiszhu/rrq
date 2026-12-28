// How numbers and a patch go to the GPU at order 16: for the steps, and the plans of rrq's rrq16_metal.m.
#pragma once
#include <math.h>
#include <stddef.h>

// count doubles, less shift's three components in turn when given, in
// double: as float pairs (width 2), where low takes each value's third
// float, or rounded to float (width 1).
static inline void pack(const double *v, size_t count, const double *shift, int width, float *out, float *low)
{
    for (size_t i = 0; i < count; ++i) {
        const double x = shift ? v[i] - shift[i % 3] : v[i];
        const float high = (float)x;
        out[width * i] = high;
        if (width == 1) continue;
        const float next = (float)(x - high);
        out[2 * i + 1] = next;
        if (low) low[i] = (float)(x - high - next);
    }
}

// The constants of linepot16's swap_vr16.metal and of rrq16_close.metal: the edge's nodes with their
// barycentric weights up to a common factor, 2 pi and -1/(4 pi).
struct constants {
    float gl[24][2], lambda[24][2], two_pi[2], scale[2], gl_low[24];
};
static inline void pack_constants(const double *gl, const double *wgl, size_t n, struct constants *c)
{
    for (size_t k = 0; k < n; ++k) {
        const double lambda = sqrt((1 - gl[k] * gl[k]) * wgl[k]) * (k % 2 ? 1 : -1);
        pack(gl + k, 1, NULL, 2, c->gl[k], c->gl_low + k);
        pack(&lambda, 1, NULL, 2, c->lambda[k], NULL);
    }
    const double two_pi = 2 * M_PI, scale = -1 / (4 * M_PI);
    pack(&two_pi, 1, NULL, 2, c->two_pi, NULL);
    pack(&scale, 1, NULL, 2, c->scale, NULL);
}
