#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
// rho = P sigma for lp_regions.f90: each row is one FMA chain over the 136
// columns in order. Eight columns a pass.
int lp16_interpolate136(size_t n,const double *restrict P,const double *restrict sigma,double *restrict rho) {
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
    return 0;
}
