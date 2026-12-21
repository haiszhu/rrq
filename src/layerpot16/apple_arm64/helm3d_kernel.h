#ifndef LP16_HELM3D_KERNEL_H
#define LP16_HELM3D_KERNEL_H
#include "arm_math.h"
// Stable sin(t)-t*cos(t); series error below a rounding unit for |t|<1/4.
static inline float64x2_t lp16_helm_sinmtcos(float64x2_t t,float64x2_t s,float64x2_t c) {
    float64x2_t out=vfmsq_f64(s,t,c);uint64x2_t small=vcltq_f64(vabsq_f64(t),vdupq_n_f64(0.25));
    if(__builtin_expect((small[0]|small[1])!=0,0)) {
        float64x2_t a=vbslq_f64(small,t,vdupq_n_f64(0)),x=vmulq_f64(a,a);
        float64x2_t p=vfmaq_n_f64(vdupq_n_f64(1.0/3991680),x,-1.0/518918400);
        p=vfmaq_f64(vdupq_n_f64(-1.0/45360),x,p);
        p=vfmaq_f64(vdupq_n_f64(1.0/840),x,p);
        p=vfmaq_f64(vdupq_n_f64(-1.0/30),x,p);
        p=vfmaq_f64(vdupq_n_f64(1.0/3),x,p);
        out=vbslq_f64(small,vmulq_f64(vmulq_f64(a,x),p),out);
    }
    return out;
}
// Imaginary part of exp(i*t)*(3-3*i*t-t*t), stable at small t (starts t^5/15).
static inline float64x2_t lp16_helm_bimag(float64x2_t t,float64x2_t s,float64x2_t c) {
    float64x2_t f=lp16_helm_sinmtcos(t,s,c),out=vfmsq_f64(vmulq_n_f64(f,3),vmulq_f64(t,t),s);
    uint64x2_t small=vcltq_f64(vabsq_f64(t),vdupq_n_f64(0.25));
    if(__builtin_expect((small[0]|small[1])!=0,0)) {
        float64x2_t a=vbslq_f64(small,t,vdupq_n_f64(0)),x=vmulq_f64(a,a);
        float64x2_t p=vfmaq_n_f64(vdupq_n_f64(1.0/51891840),x,-1.0/7783776000);
        p=vfmaq_f64(vdupq_n_f64(-1.0/498960),x,p);
        p=vfmaq_f64(vdupq_n_f64(1.0/7560),x,p);
        p=vfmaq_f64(vdupq_n_f64(-1.0/210),x,p);
        p=vfmaq_f64(vdupq_n_f64(1.0/15),x,p);
        out=vbslq_f64(small,vmulq_f64(vmulq_f64(a,vmulq_f64(x,x)),p),out);
    }
    return out;
}
#endif
