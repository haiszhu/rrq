// Private Stokes velocity boundary. Inputs/outputs are Fortran (3,point) arrays.
// One vector density; viscosity1; positive DLP for d=target-source. No BLAS/cache.
#if !defined(__APPLE__) || !defined(__aarch64__)
#error "This implementation requires Apple ARM64."
#endif
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
extern void lp16_sto3dsd_neon(size_t,size_t,const double*,const double*,double*);
extern void lp16_sto3ds_neon(size_t,size_t,const double*,const double*,double*);
extern void lp16_sto3dd_neon(size_t,size_t,const double*,const double*,double*);
static const double pi8=0.039788735772973833942220940843128591;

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
