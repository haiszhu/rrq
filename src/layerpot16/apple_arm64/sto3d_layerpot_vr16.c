// Private Stokes velocity boundary. Inputs/outputs are Fortran (3,point) arrays.
// One vector density; viscosity1; positive DLP for d=target-source. No BLAS/cache.
#if !defined(__APPLE__) || !defined(__aarch64__)
#error "This implementation requires Apple ARM64."
#endif
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
extern void lp16_sto3dsd_neon(size_t,size_t,const double*,const double*,double*);
extern void lp16_sto3ds_neon(size_t,size_t,const double*,const double*,double*);
extern void lp16_sto3dd_neon(size_t,size_t,const double*,const double*,double*);
static const double pi8=0.039788735772973833942220940843128591;

// Weighted stresslet in xx, xy, xz, yy, yz, zz order for two targets.
static inline void stresslet(int j,const double *sx,const double *sn,const double *sw,
                             float64x2x3_t t,float64x2_t h[6]) {
    float64x2_t x=t.val[0]-sx[3*j],y=t.val[1]-sx[3*j+1],z=t.val[2]-sx[3*j+2];
    const float64x2_t rr=x*x+y*y+z*z,one=vdupq_n_f64(1.0);
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.e-300));
    const float64x2_t inv=vdivq_f64(one,vsqrtq_f64(vbslq_f64(keep,rr,one)));
    x*=inv;
    y*=inv;
    z*=inv;
    const float64x2_t dot=x*sn[3*j]+y*sn[3*j+1]+z*sn[3*j+2];
    const float64x2_t w=vbslq_f64(keep,(6.0*pi8*sw[j])*(inv*inv)*dot,vdupq_n_f64(0.0));
    h[0]=w*x*x;
    h[1]=w*x*y;
    h[2]=w*x*z;
    h[3]=w*y*y;
    h[4]=w*y*z;
    h[5]=w*z*z;
}

static inline void stresslet_store(double *dst,const float64x2_t h[6],int both) {
    for(int q=0;q<6;q+=2) {
        vst1q_f64(dst+q,vzip1q_f64(h[q],h[q+1]));
        if(both)vst1q_f64(dst+6+q,vzip2q_f64(h[q],h[q+1]));
    }
}

int lp16_sto3ddlp_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sn,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1,paired=j<nodd,b=paired?pair_b[j]-1:a;
        double *even=k+6*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int both=i+1<m;
            const float64x2x3_t t=both?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
            float64x2_t f[6],g[6];
            stresslet(a,sx,sn,sw,t,f);
            if(paired) {
                stresslet(b,sx,sn,sw,t,g);
                for(int q=0;q<6;q++) {
                    const float64x2_t diff=f[q]-g[q];
                    f[q]+=g[q];
                    g[q]=diff;
                }
                stresslet_store(even+6*m*neven+6*i,g,both);
            }
            stresslet_store(even+6*i,f,both);
        }
    }
    return 0;
}

// SLP traction uses the negative stresslet and one normal per target lane.
static inline void traction_stresslet(int j,const double *sx,const double *sw,
                                      float64x2x3_t t,float64x2x3_t tn,float64x2_t h[6]) {
    float64x2_t x=t.val[0]-sx[3*j],y=t.val[1]-sx[3*j+1],z=t.val[2]-sx[3*j+2];
    const float64x2_t rr=x*x+y*y+z*z,one=vdupq_n_f64(1.0);
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.e-300));
    const float64x2_t inv=vdivq_f64(one,vsqrtq_f64(vbslq_f64(keep,rr,one)));
    x*=inv;
    y*=inv;
    z*=inv;
    const float64x2_t dot=x*tn.val[0]+y*tn.val[1]+z*tn.val[2];
    const float64x2_t w=vbslq_f64(keep,(-6.0*pi8*sw[j])*(inv*inv)*dot,vdupq_n_f64(0.0));
    h[0]=w*x*x;
    h[1]=w*x*y;
    h[2]=w*x*z;
    h[3]=w*y*y;
    h[4]=w*y*z;
    h[5]=w*z*z;
}

int lp16_sto3dslpn_paired_matrix_r64(int64_t m,const double *tx,const double *tnx,
        int64_t n,const double *sx,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1,paired=j<nodd,b=paired?pair_b[j]-1:a;
        double *even=k+6*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int both=i+1<m;
            const float64x2x3_t t=both?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
            const float64x2x3_t tn=both?vld3q_f64(tnx+3*i):vld3q_dup_f64(tnx+3*i);
            float64x2_t f[6],g[6];
            traction_stresslet(a,sx,sw,t,tn,f);
            if(paired) {
                traction_stresslet(b,sx,sw,t,tn,g);
                for(int q=0;q<6;q++) {
                    const float64x2_t diff=f[q]-g[q];
                    f[q]+=g[q];
                    g[q]=diff;
                }
                stresslet_store(even+6*m*neven+6*i,g,both);
            }
            stresslet_store(even+6*i,f,both);
        }
    }
    return 0;
}

// DLP traction has distinct source and target normals. Store all three columns.
static inline void dlp_traction(int j,const double *sx,const double *sn,const double *sw,
                                float64x2x3_t t,float64x2x3_t a,float64x2_t h[9]) {
    const double *n=sn+3*j;
    float64x2_t d[3]={t.val[0]-sx[3*j],t.val[1]-sx[3*j+1],t.val[2]-sx[3*j+2]};
    const float64x2_t rr=d[0]*d[0]+d[1]*d[1]+d[2]*d[2],one=vdupq_n_f64(1.0);
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.e-300));
    const float64x2_t inv=vdivq_f64(one,vsqrtq_f64(vbslq_f64(keep,rr,one)));
    for(int q=0;q<3;q++)d[q]*=inv;
    const float64x2_t da=d[0]*a.val[0]+d[1]*a.val[1]+d[2]*a.val[2];
    const float64x2_t dn=d[0]*n[0]+d[1]*n[1]+d[2]*n[2];
    const float64x2_t an=a.val[0]*n[0]+a.val[1]*n[1]+a.val[2]*n[2];
    const float64x2_t w=vbslq_f64(keep,(2.0*pi8*sw[j])*(inv*inv)*inv,vdupq_n_f64(0.0));
    const float64x2_t diag=da*dn;
    for(int col=0;col<3;col++) {
        const float64x2_t b=(an-10.0*diag)*d[col]+dn*a.val[col],p=da*d[col];
        for(int row=0;row<3;row++) {
            float64x2_t v=d[row]*b+n[row]*p;
            if(row==col)v+=diag;
            h[3*col+row]=w*(2.0*a.val[row]*n[col]+3.0*v);
        }
    }
}

static inline void dlp_traction_store(double *dst,const float64x2_t h[9],int both) {
    for(int q=0;q<8;q+=2) {
        vst1q_f64(dst+q,vzip1q_f64(h[q],h[q+1]));
        if(both)vst1q_f64(dst+9+q,vzip2q_f64(h[q],h[q+1]));
    }
    vst1q_lane_f64(dst+8,h[8],0);
    if(both)vst1q_lane_f64(dst+17,h[8],1);
}

int lp16_sto3ddlpn_paired_matrix_r64(int64_t m,const double *tx,const double *tnx,
        int64_t n,const double *sx,const double *sn,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1,paired=j<nodd,b=paired?pair_b[j]-1:a;
        double *even=k+9*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int both=i+1<m;
            const float64x2x3_t t=both?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
            const float64x2x3_t tn=both?vld3q_f64(tnx+3*i):vld3q_dup_f64(tnx+3*i);
            float64x2_t f[9],g[9];
            dlp_traction(a,sx,sn,sw,t,tn,f);
            if(paired) {
                dlp_traction(b,sx,sn,sw,t,tn,g);
                for(int q=0;q<9;q++) {
                    const float64x2_t diff=f[q]-g[q];
                    f[q]+=g[q];
                    g[q]=diff;
                }
                dlp_traction_store(even+9*m*neven+9*i,g,both);
            }
            dlp_traction_store(even+9*i,f,both);
        }
    }
    return 0;
}

// The unit-viscosity Stokeslet uses the same six-entry layout as the stresslet.
static inline void stokeslet(int j,const double *sx,const double *sw,
                             float64x2x3_t t,float64x2_t h[6]) {
    float64x2_t x=t.val[0]-sx[3*j],y=t.val[1]-sx[3*j+1],z=t.val[2]-sx[3*j+2];
    const float64x2_t rr=x*x+y*y+z*z,one=vdupq_n_f64(1.0);
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.e-300));
    const float64x2_t inv=vdivq_f64(one,vsqrtq_f64(vbslq_f64(keep,rr,one)));
    const float64x2_t w=vbslq_f64(keep,(pi8*sw[j])*inv,vdupq_n_f64(0.0));
    x*=inv;
    y*=inv;
    z*=inv;
    h[0]=w*(one+x*x);
    h[1]=w*x*y;
    h[2]=w*x*z;
    h[3]=w*(one+y*y);
    h[4]=w*y*z;
    h[5]=w*(one+z*z);
}

int lp16_sto3dslp_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1,paired=j<nodd,b=paired?pair_b[j]-1:a;
        double *even=k+6*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int both=i+1<m;
            const float64x2x3_t t=both?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
            float64x2_t f[6],g[6];
            stokeslet(a,sx,sw,t,f);
            if(paired) {
                stokeslet(b,sx,sw,t,g);
                for(int q=0;q<6;q++) {
                    const float64x2_t diff=f[q]-g[q];
                    f[q]+=g[q];
                    g[q]=diff;
                }
                stresslet_store(even+6*m*neven+6*i,g,both);
            }
            stresslet_store(even+6*i,f,both);
        }
    }
    return 0;
}

// True remainder sources/targets, using the same density-weighted coefficients.
static void tail(size_t n,const double *tx,const double *g,double *v,
                 size_t t0,size_t t1,size_t j0) {
    for(size_t t=t0;t<t1;t++)for(size_t j=j0;j<n;j++) {
        double d[3]={tx[3*t]-g[j],tx[3*t+1]-g[n+j],tx[3*t+2]-g[2*n+j]};
        double a=1/sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]),a2=a*a;
        double dq=d[0]*g[6*n+j]+d[1]*g[7*n+j]+d[2]*g[8*n+j];
        double dn=d[0]*g[3*n+j]+d[1]*g[4*n+j]+d[2]*g[5*n+j];
        double s=dq*a*a2,b=6*s*dn*a2;
        for(int c=0;c<3;c++) {v[6*t+c]+=g[(6+c)*n+j]*a+d[c]*s;v[6*t+3+c]+=d[c]*b;}
    }
}

int lp16_sto3d_backend_r64(int64_t im,const double *tx,int64_t in,
        const double *sx,const double *sn,const double *sw,const double *sigma,
        double *us,double *ud) {
    if(im<0||in<0||(uint64_t)in>SIZE_MAX/72||(uint64_t)im>SIZE_MAX/48)return 2;
    size_t n=(size_t)in,m=(size_t)im,main=n/2*2,mt=m/2*2;
    if(!m)return 0;
    if(!n){if(us)memset(us,0,24*m);if(ud)memset(ud,0,24*m);return 0;}
    if(48*m>SIZE_MAX-72*n)return 2;
    double *g=malloc(72*n+48*m);
    if(!g)return 1;
    double *out=g+9*n;
    for(size_t j=0;j<n;j++)for(int c=0;c<3;c++) {
        g[c*n+j]=sx[3*j+c];g[(c+3)*n+j]=sn?sn[3*j+c]:0;
        g[(c+6)*n+j]=(sw[j]*sigma[3*j+c])*pi8;
    }
    memset(out,0,48*m);
    if(main&&mt) {
        if(us&&ud)lp16_sto3dsd_neon(n,mt,g,tx,out);
        else if(us)lp16_sto3ds_neon(n,mt,g,tx,out);
        else lp16_sto3dd_neon(n,mt,g,tx,out);
    }
    tail(n,tx,g,out,0,mt,main);tail(n,tx,g,out,mt,m,0);
    for(size_t t=0;t<m;t++)for(int c=0;c<3;c++) {
        if(us)us[3*t+c]=out[6*t+c];
        if(ud)ud[3*t+c]=out[6*t+3+c];
    }
    free(g);return 0;
}

// Traction boundary: target normals required; source normals only for Dn.
// As with velocity, FP64 squared distances must remain positive and finite.
extern void lp16_sto3dsn_neon4(size_t,size_t,const double*,const double*,const double*,double*);
extern void lp16_sto3ddn_neon4(size_t,size_t,const double*,const double*,const double*,double*);
extern void lp16_sto3dsdn_neon4(size_t,size_t,const double*,const double*,const double*,double*);
extern void lp16_sto3ddn_sigma_x_neon4(size_t,size_t,const double*,const double*,const double*,double*,const double*);
// rx (Dn alone, or NULL): one sigma_x vector per target, which the density
// loses at that target, sigma-rx[t], in the same pass.
int lp16_sto3dn_backend_r64(int64_t im,const double *tx,const double *tn,int64_t in,
        const double *sx,const double *sn,const double *sw,const double *sigma,const double *rx,
        double *us,double *ud) {
    if(im<0||in<0||(uint64_t)in>SIZE_MAX/80||(uint64_t)im>SIZE_MAX/48)return 2;
    if(rx&&us)return 2;
    size_t n=(size_t)in,m=(size_t)im,main=n/4*4,na=rx?10:9;
    if(!m)return 0;
    if(48*m>SIZE_MAX-8*na*main)return 2;
    double *g=malloc(8*na*main+48*m);
    if(!g)return 1;
    double *out=g+na*main;
    for(size_t j=0;j<main;j++)for(int a=0;a<3;a++) {
        g[a*main+j]=sx[3*j+a];g[(a+3)*main+j]=sn?sn[3*j+a]:0;
        g[(a+6)*main+j]=(sw[j]*sigma[3*j+a])*(2*pi8);
    }
    if(rx)for(size_t j=0;j<main;j++)g[9*main+j]=sw[j]*(2*pi8);
    memset(out,0,48*m);
    if(main) {
        if(us&&ud)lp16_sto3dsdn_neon4(main,m,g,tx,tn,out);
        else if(us)lp16_sto3dsn_neon4(main,m,g,tx,tn,out);
        else if(rx)lp16_sto3ddn_sigma_x_neon4(main,m,g,tx,tn,out,rx);
        else lp16_sto3ddn_neon4(main,m,g,tx,tn,out);
    }
    for(size_t i=0;i<m;i++) {
        for(size_t j=main;j<n;j++) {
            double u[3]={tx[3*i]-sx[3*j],tx[3*i+1]-sx[3*j+1],tx[3*i+2]-sx[3*j+2]},q[3];
            double inv=1/sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]),a=0,b=0,c=0,e=0,f=0,h=0;
            for(int k=0;k<3;k++) {
                u[k]*=inv;q[k]=(sw[j]*sigma[3*j+k])*(2*pi8);
                if(rx)q[k]=fma(-rx[3*i+k],sw[j]*(2*pi8),q[k]);
                a+=u[k]*tn[3*i+k];c+=u[k]*q[k];
            }
            if(us)for(int k=0;k<3;k++)out[6*i+k]+=((-3*a*c*u[k])*inv)*inv;
            if(ud) {
                for(int k=0;k<3;k++) {b+=u[k]*sn[3*j+k];e+=tn[3*i+k]*sn[3*j+k];f+=tn[3*i+k]*q[k];h+=sn[3*j+k]*q[k];}
                for(int k=0;k<3;k++) {
                    double v=2*tn[3*i+k]*h+3*u[k]*(e*c+b*f-10*a*b*c)+3*sn[3*j+k]*a*c+3*q[k]*a*b;
                    out[6*i+3+k]+=((v*inv)*inv)*inv;
                }
            }
        }
        for(int k=0;k<3;k++) {if(us)us[3*i+k]=out[6*i+k];if(ud)ud[3*i+k]=out[6*i+3+k];}
    }
    free(g);return 0;
}

/* No NEON kernel yet: the plain code of sto3d_close.f90 runs. To be optimized for this platform. */
int lp16_sto3ddlpn_edge_r64(void) { return 1; }
