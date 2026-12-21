// Normal C ABI outside; compiler owns streaming/ZA transitions and lazy save.
#include <arm_acle.h>
#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/sysctl.h>
extern void lp16_gemv136_sme_core(size_t,const double*,const double*,double*)
    __arm_streaming __arm_inout("za");
__attribute__((target("cpu=apple-m4")))
static size_t streaming_bytes(void) {
    size_t n;__asm__("rdsvl %0,#1":"=r"(n));return n;
}
// The Makefile's RRQ_ENABLE_SME: 0 (default) builds without SME dispatch.
#ifndef RRQ_ENABLE_SME
#define RRQ_ENABLE_SME 0
#endif
int lp16_gemv136_sme_available(void) {
    // Answered before the feature bits and the streaming vector length are read.
    if(!RRQ_ENABLE_SME)return 0;
    const char *names[]={"hw.optional.arm.FEAT_SME","hw.optional.arm.FEAT_SME2",
                         "hw.optional.arm.FEAT_SME_F64F64"};
    for(size_t i=0;i<3;i++) {
        int flag=0;size_t bytes=sizeof flag;
        if(sysctlbyname(names[i],&flag,&bytes,NULL,0)||!flag)return 0;
    }
    return streaming_bytes()==64;
}
__attribute__((target("cpu=apple-m4"),noinline)) __arm_new("za") __arm_locally_streaming
static void lp16_gemv136_sme_streaming(size_t n,const double *P,const double *sigma,double *rho) {
    lp16_gemv136_sme_core(n,P,sigma,rho);
}
// Caller checks availability once, before using this private unchecked entry.
// Entering and leaving streaming mode sets FPSR to 0x0800009f (every IEEE flag),
// and the ZA FMLAs raise none themselves, so the caller's FPSR is put back as is.
void lp16_gemv136_sme(size_t n,const double *P,const double *sigma,double *rho) {
    uint64_t fpsr=__arm_rsr64("fpsr");
    lp16_gemv136_sme_streaming(n,P,sigma,rho);
    __arm_wsr64("fpsr",fpsr);
}
// The same product on NEON for callers without SME: each row is one FMA chain
// over the 136 columns in order, as in lp16_gemv136_sme, so the two agree bit
// for bit. Eight columns a pass.
void lp16_gemv136_neon(size_t n,const double *restrict P,const double *restrict sigma,double *restrict rho) {
    for(size_t i=0;i<n;i++)rho[i]=0;
    for(size_t k=0;k<136;k+=8,P+=8*n) {
        float64x2_t s[8];
        for(int j=0;j<8;j++)s[j]=vdupq_n_f64(sigma[k+j]);
        size_t i=0;
        for(;i+2<=n;i+=2) {
            float64x2_t a=vld1q_f64(rho+i);
            for(int j=0;j<8;j++)a=vfmaq_f64(a,vld1q_f64(P+j*n+i),s[j]);
            vst1q_f64(rho+i,a);
        }
        for(;i<n;i++) {
            double a=rho[i];
            for(int j=0;j<8;j++)a=fma(P[j*n+i],sigma[k+j],a);
            rho[i]=a;
        }
    }
}
