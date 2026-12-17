/*
MIT OR Apache-2.0 WITH LLVM-exception
=====================================


MIT License
-----------

Copyright (c) 1999-2022, Arm Limited.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/* Arm FP64 AdvSIMD subset, modified for layerpot16 (see ARM_MATH_PROVENANCE.md).
 * Copyright (c) 2019-2024, Arm Limited.
 * SPDX-License-Identifier: MIT
 * Coefficients and reductions from v25.07; explicit NEON, private Apple ABI.
 */
#ifndef LP16_ARM_MATH_H
#define LP16_ARM_MATH_H
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
extern const uint64_t lp16_arm_exp_table[128];
float64x2x2_t lp16_arm_sincos_special(float64x2_t,float64x2x2_t,uint64x2_t);
float64x2_t lp16_arm_exp_special(float64x2_t,float64x2_t,uint64x2_t);

static inline float64x2x2_t lp16_arm_sincos(float64x2_t x) {
    uint64x2_t mask=veorq_u64(vcaleq_f64(x,vdupq_n_f64(0x1p23)),vdupq_n_u64(UINT64_MAX));
    float64x2_t a=vbslq_f64(mask,vdupq_n_f64(0),x);
    float64x2_t q=vsubq_f64(vfmaq_n_f64(vdupq_n_f64(0x1.8p52),a,0x1.45f306dc9c882p-1),vdupq_n_f64(0x1.8p52));
    int64x2_t n=vcvtq_s64_f64(q);
    float64x2_t r=vfmsq_n_f64(a,q,0x1.921fb50000000p+0);
    r=vfmsq_n_f64(r,q,0x1.110b460000000p-26);
    r=vfmsq_n_f64(r,q,0x1.1a62633145c07p-54);
    float64x2_t r2=vmulq_f64(r,r),r3=vmulq_f64(r2,r),r4=vmulq_f64(r2,r2);
    float64x2_t s0=vfmaq_n_f64(vdupq_n_f64(-0x1.555555555547bp-3),r2,0x1.1111111108a4dp-7);
    float64x2_t s1=vfmaq_n_f64(vdupq_n_f64(-0x1.a01a019936f27p-13),r2,0x1.71de37a97d93ep-19);
    float64x2_t s2=vfmaq_n_f64(vdupq_n_f64(-0x1.ae633919987c6p-26),r2,0x1.60e277ae07cecp-33);
    s2=vfmaq_n_f64(s2,r4,-0x1.9e9540300a1p-41);
    float64x2_t s=vfmaq_f64(r,r3,vfmaq_f64(s0,r4,vfmaq_f64(s1,r4,s2)));
    float64x2_t c0=vfmaq_n_f64(vdupq_n_f64(0x1.555555555554cp-5),r2,-0x1.6c16c16c1521fp-10);
    float64x2_t c1=vfmaq_n_f64(vdupq_n_f64(0x1.a01a019cbf62ap-16),r2,-0x1.27e4f812b681ep-22);
    float64x2_t c2=vfmaq_n_f64(vdupq_n_f64(0x1.1ee9f152a57cdp-29),r2,-0x1.8fb131098404bp-37);
    float64x2_t c=vfmaq_f64(c0,r4,vfmaq_f64(c1,r4,c2));
    c=vfmaq_f64(vdupq_n_f64(-0.5),r2,c);c=vfmaq_f64(vdupq_n_f64(1),r2,c);
    uint64x2_t swap=vtstq_s64(n,vdupq_n_s64(1));
    float64x2_t ss=vbslq_f64(swap,c,s),cc=vbslq_f64(swap,s,c);
    uint64x2_t sign_s=vshlq_n_u64(vandq_u64(vreinterpretq_u64_s64(n),vdupq_n_u64(2)),62);
    uint64x2_t sign_c=vshlq_n_u64(vandq_u64(vreinterpretq_u64_s64(vaddq_s64(n,vdupq_n_s64(1))),vdupq_n_u64(2)),62);
    float64x2x2_t out={{vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(ss),sign_s)),
                        vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cc),sign_c))}};
    if(__builtin_expect((mask[0]|mask[1])!=0,0))out=lp16_arm_sincos_special(x,out,mask);
    return out;
}
static inline float64x2_t lp16_arm_exp(float64x2_t x) {
    uint64x2_t mask=veorq_u64(vcaleq_f64(x,vdupq_n_f64(700)),vdupq_n_u64(UINT64_MAX));
    float64x2_t a=vbslq_f64(mask,vdupq_n_f64(0),x);
    float64x2_t z=vfmaq_n_f64(vdupq_n_f64(0x1.8p52),a,0x1.71547652b82fep7);
    uint64x2_t u=vreinterpretq_u64_f64(z),e=vshlq_n_u64(u,45);
    float64x2_t n=vsubq_f64(z,vdupq_n_f64(0x1.8p52));
    float64x2_t r=vfmsq_n_f64(a,n,0x1.62e42fefa39efp-8);
    r=vfmsq_n_f64(r,n,0x1.abc9e3b39803f3p-63);
    float64x2_t r2=vmulq_f64(r,r);
    float64x2_t y=vfmaq_n_f64(vdupq_n_f64(0x1.ffffffffffd43p-2),r,0x1.55555c75adbb2p-3);
    y=vfmaq_n_f64(y,r2,0x1.55555da646206p-5);y=vfmaq_f64(r,y,r2);
    u=(uint64x2_t){lp16_arm_exp_table[u[0]&127],lp16_arm_exp_table[u[1]&127]};
    float64x2_t scale=vreinterpretq_f64_u64(vaddq_u64(u,e)),out=vfmaq_f64(scale,y,scale);
    if(__builtin_expect((mask[0]|mask[1])!=0,0))out=lp16_arm_exp_special(x,out,mask);
    return out;
}
#endif
