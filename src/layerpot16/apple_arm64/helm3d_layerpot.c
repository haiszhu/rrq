// Private Helmholtz evaluator: supplied quadrature, complex density, direct differences.
// Portable NEON remainder/range fallback for the assembly core; Arm math and scalar libm special lanes.
#include "helm3d_kernel.h"
#include <stdlib.h>
#include <string.h>
#include <complex.h>
typedef float64x2_t v2;
static const double pi4=0.079577471545947667884441881686257181;

static inline void pair(v2 dx,v2 dy,v2 dz,v2 nx,v2 ny,v2 nz,v2 qr,v2 qi,
                        double kr,double ki,v2 *sr,v2 *si,v2 *dr,v2 *di,int S,int D) {
    v2 r2=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,dx),dy,dy),dz,dz),r=vsqrtq_f64(r2);
    v2 inv=vdivq_f64(vdupq_n_f64(1),r),theta=vmulq_n_f64(r,kr);
    float64x2x2_t sc=lp16_arm_sincos(theta);v2 s=sc.val[0],c=sc.val[1];
    v2 decay=ki==0?vdupq_n_f64(1):lp16_arm_exp(vmulq_n_f64(r,-ki));
    v2 a=vmulq_f64(decay,inv);
    if(S) {
        v2 er=vmulq_f64(a,c),ei=vmulq_f64(a,s);
        *sr=vfmsq_f64(vfmaq_f64(*sr,qr,er),qi,ei);
        *si=vfmaq_f64(vfmaq_f64(*si,qr,ei),qi,er);
    }
    if(D) {
        v2 beta=vmulq_n_f64(r,ki),dn=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,nx),dy,ny),dz,nz);
        v2 fr=vfmaq_f64(vfmaq_f64(c,beta,c),theta,s);
        v2 fi=vfmaq_f64(lp16_helm_sinmtcos(theta,s,c),beta,s);
        v2 b=vmulq_f64(vmulq_f64(a,vmulq_f64(inv,inv)),dn),er=vmulq_f64(b,fr),ei=vmulq_f64(b,fi);
        *dr=vfmsq_f64(vfmaq_f64(*dr,qr,er),qi,ei);
        *di=vfmaq_f64(vfmaq_f64(*di,qr,ei),qi,er);
    }
}
static int fallback(int64_t im,const double *tx,int64_t in,const double *sx,
        const double *sn,const double *sw,const double complex *zk,const double complex *sigma,
        double complex *us,double complex *ud) {
    if(im<0||in<0||(uint64_t)in>SIZE_MAX/64||(uint64_t)im>SIZE_MAX/24)return 2;
    size_t n=(size_t)in,m=(size_t)im;if(!m)return 0;
    if(!n){if(us)memset(us,0,16*m);if(ud)memset(ud,0,16*m);return 0;}
    double *g=malloc(64*n);if(!g)return 1;
    for(size_t j=0;j<n;j++) {
        for(int c=0;c<3;c++){g[c*n+j]=sx[3*j+c];g[(3+c)*n+j]=sn?sn[3*j+c]:0;}
        g[6*n+j]=(sw[j]*creal(sigma[j]))*pi4;g[7*n+j]=(sw[j]*cimag(sigma[j]))*pi4;
    }
    double kr=creal(*zk),ki=cimag(*zk);
    for(size_t t=0;t<m;t++) {
        v2 x=vdupq_n_f64(tx[3*t]),y=vdupq_n_f64(tx[3*t+1]),z=vdupq_n_f64(tx[3*t+2]);
        v2 sr=vdupq_n_f64(0),si=sr,dr=sr,di=sr;size_t j=0;
        for(;j+1<n;j+=2)
            pair(vsubq_f64(x,vld1q_f64(g+j)),vsubq_f64(y,vld1q_f64(g+n+j)),vsubq_f64(z,vld1q_f64(g+2*n+j)),
                 vld1q_f64(g+3*n+j),vld1q_f64(g+4*n+j),vld1q_f64(g+5*n+j),
                 vld1q_f64(g+6*n+j),vld1q_f64(g+7*n+j),kr,ki,&sr,&si,&dr,&di,us!=NULL,ud!=NULL);
        double rs=vaddvq_f64(sr),is=vaddvq_f64(si),rd=vaddvq_f64(dr),id=vaddvq_f64(di);
        if(j<n) { // A real remaining source, duplicated only for register arithmetic; use lane0 once.
            sr=si=dr=di=vdupq_n_f64(0);
            pair(vsubq_f64(x,vdupq_n_f64(g[j])),vsubq_f64(y,vdupq_n_f64(g[n+j])),vsubq_f64(z,vdupq_n_f64(g[2*n+j])),
                 vdupq_n_f64(g[3*n+j]),vdupq_n_f64(g[4*n+j]),vdupq_n_f64(g[5*n+j]),
                 vdupq_n_f64(g[6*n+j]),vdupq_n_f64(g[7*n+j]),kr,ki,&sr,&si,&dr,&di,us!=NULL,ud!=NULL);
            rs+=sr[0];is+=si[0];rd+=dr[0];id+=di[0];
        }
        if(us)us[t]=CMPLX(rs,is);if(ud)ud[t]=CMPLX(rd,id);
    }
    free(g);return 0;
}

// Real k with |k|*r <= 1 (mid and near calls): the radial factors of e^{ikr} are
// series in u=(kr)^2, so no sincos, range reduction or small-phase branch.
// Each table stops where its next term is below 2^-56 of its first at |kr|=1:
// cos, sin(t)/t, cos+t*sin, (sin-t*cos)/t^3, Re and Im/t^5 of e^{it}(3-3it-t*t).
static const double series_cos[10]={1,-0.5,0.041666666666666664,-0.0013888888888888889,2.4801587301587302e-05,
    -2.7557319223985888e-07,2.08767569878681e-09,-1.1470745597729725e-11,4.7794773323873853e-14,-1.5619206968586225e-16};
static const double series_sinc[9]={1,-0.16666666666666666,0.0083333333333333332,-0.00019841269841269841,
    2.7557319223985893e-06,-2.505210838544172e-08,1.6059043836821613e-10,-7.6471637318198164e-13,2.8114572543455206e-15};
static const double series_fr[10]={1,0.5,-0.125,0.0069444444444444441,-0.00017361111111111112,2.4801587301587302e-06,
    -2.296443268665491e-08,1.4911969277048643e-10,-7.1692159985810778e-13,2.6552651846596585e-15};
static const double series_fi[9]={0.33333333333333331,-0.033333333333333333,0.0011904761904761906,
    -2.2045855379188714e-05,2.5052108385441718e-07,-1.9270852604185937e-09,1.0706029224547743e-11,
    -4.498331606952833e-14,1.4797143443923793e-16};
static const double series_br[11]={3,0.5,0.125,-0.020833333333333332,0.00086805555555555551,-1.7361111111111111e-05,
    2.0667989417989419e-07,-1.6403166204753507e-09,9.3199807981554019e-12,-3.9828977769894878e-14,
    1.3276325923298292e-16};
static const double series_bi[9]={0.066666666666666666,-0.0047619047619047623,0.00013227513227513228,
    -2.0041686708353374e-06,1.9270852604185938e-08,-1.2847235069457291e-10,6.2976642497339664e-13,
    -2.3675429510278069e-15,7.0462587828208543e-18};
#define SERIES_HORNER(c,n,u) ({v2 p_=vdupq_n_f64((c)[(n)-1]);for(int i_=(n)-2;i_>=0;i_--)p_=vfmaq_f64(vdupq_n_f64((c)[i_]),p_,u);p_;})
// S and D sums by the series, in pair's order of operations; g as in
// lp16_helm3d_backend_r64, stride n, every source.
static void series(size_t n,size_t m,const double *g,const double *tx,double k,double complex *us,double complex *ud) {
    for(size_t t=0;t<m;t++) {
        v2 x=vdupq_n_f64(tx[3*t]),y=vdupq_n_f64(tx[3*t+1]),z=vdupq_n_f64(tx[3*t+2]);
        v2 sr[4],sim[4],dr[4],dim[4];
        for(int q=0;q<4;q++)sr[q]=sim[q]=dr[q]=dim[q]=vdupq_n_f64(0);
        for(size_t j=0;j<n;j+=8)for(int q=0;q<4;q++) {
            size_t i=j+2*q;if(i>=n)break;
            v2 dx,dy,dz,nx,ny,nz,qr,qi;
            if(i+1<n) {
                dx=vsubq_f64(x,vld1q_f64(g+i));dy=vsubq_f64(y,vld1q_f64(g+n+i));dz=vsubq_f64(z,vld1q_f64(g+2*n+i));
                nx=vld1q_f64(g+3*n+i);ny=vld1q_f64(g+4*n+i);nz=vld1q_f64(g+5*n+i);
                qr=vld1q_f64(g+6*n+i);qi=vld1q_f64(g+7*n+i);
            } else { // The last source twice, the second copy with zero density.
                dx=vsubq_f64(x,vdupq_n_f64(g[i]));dy=vsubq_f64(y,vdupq_n_f64(g[n+i]));dz=vsubq_f64(z,vdupq_n_f64(g[2*n+i]));
                nx=vdupq_n_f64(g[3*n+i]);ny=vdupq_n_f64(g[4*n+i]);nz=vdupq_n_f64(g[5*n+i]);
                qr=(v2){g[6*n+i],0};qi=(v2){g[7*n+i],0};
            }
            // u=(r^2*k)*k <= r*(kr) cannot overflow and needs no square root.
            v2 r2=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,dx),dy,dy),dz,dz),r=vsqrtq_f64(r2);
            v2 inv=vdivq_f64(vdupq_n_f64(1),r),u=vmulq_n_f64(vmulq_n_f64(r2,k),k);
            if(us) { // e^{ikr}/r
                v2 er=vmulq_f64(inv,SERIES_HORNER(series_cos,10,u));
                v2 ei=vmulq_n_f64(SERIES_HORNER(series_sinc,9,u),k); // sin(kr)/r = k*sin(kr)/(kr)
                sr[q]=vfmsq_f64(vfmaq_f64(sr[q],qr,er),qi,ei);sim[q]=vfmaq_f64(vfmaq_f64(sim[q],qr,ei),qi,er);
            }
            if(ud) { // (d.n/r^3) e^{ikr}(1-ikr)
                v2 dn=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,nx),dy,ny),dz,nz);
                v2 b=vmulq_f64(vmulq_f64(inv,vmulq_f64(inv,inv)),dn);
                v2 er=vmulq_f64(b,SERIES_HORNER(series_fr,10,u));
                // (d.n/r^3)(kr)^3 = ((d.n*k)*k)*k: |d.n*k| <= |kr| <= 1, no square root
                v2 ei=vmulq_f64(vmulq_n_f64(vmulq_n_f64(vmulq_n_f64(dn,k),k),k),SERIES_HORNER(series_fi,9,u));
                dr[q]=vfmsq_f64(vfmaq_f64(dr[q],qr,er),qi,ei);dim[q]=vfmaq_f64(vfmaq_f64(dim[q],qr,ei),qi,er);
            }
        }
        if(us)us[t]=CMPLX(vaddvq_f64(vaddq_f64(vaddq_f64(sr[0],sr[1]),vaddq_f64(sr[2],sr[3]))),
                          vaddvq_f64(vaddq_f64(vaddq_f64(sim[0],sim[1]),vaddq_f64(sim[2],sim[3]))));
        if(ud)ud[t]=CMPLX(vaddvq_f64(vaddq_f64(vaddq_f64(dr[0],dr[1]),vaddq_f64(dr[2],dr[3]))),
                          vaddvq_f64(vaddq_f64(vaddq_f64(dim[0],dim[1]),vaddq_f64(dim[2],dim[3]))));
    }
}

// Bound the phase/decay once; unsupported ranges use the complete fallback.
#include <math.h>
extern void lp16_helm3dsd_neon6(size_t,size_t,const double*,const double*,const double complex*,double*);
extern void lp16_helm3ds_neon6(size_t,size_t,const double*,const double*,const double complex*,double*);
extern void lp16_helm3dd_neon6(size_t,size_t,const double*,const double*,const double complex*,double*);
int lp16_helm3d_backend_r64(int64_t im,const double*tx,int64_t in,const double*sx,const double*sn,const double*sw,const double complex*zk,const double complex*sigma,double complex*us,double complex*ud) {
    if(im<0||in<0||(uint64_t)in>SIZE_MAX/64||(uint64_t)im>SIZE_MAX/64)return 2;
    size_t n=in,m=im,h=n/6*6;if(!m)return 0;
    if(!h)return fallback(im,tx,in,sx,sn,sw,zk,sigma,us,ud);
    double lo[3],hi[3];for(int c=0;c<3;c++)lo[c]=hi[c]=sx[c];
    for(size_t j=0;j<n;j++)for(int c=0;c<3;c++){lo[c]=fmin(lo[c],sx[3*j+c]);hi[c]=fmax(hi[c],sx[3*j+c]);}
    for(size_t t=0;t<m;t++)for(int c=0;c<3;c++){lo[c]=fmin(lo[c],tx[3*t+c]);hi[c]=fmax(hi[c],tx[3*t+c]);}
    double bound=0;for(int c=0;c<3;c++)bound+=(hi[c]-lo[c])*(hi[c]-lo[c]);bound=sqrt(bound)*(1+1e-14);
    if(!(fabs(creal(*zk))*bound<0x1p23 && fabs(cimag(*zk))*bound<700))return fallback(im,tx,in,sx,sn,sw,zk,sigma,us,ud);
    if(cimag(*zk)==0 && fabs(creal(*zk))*bound<=1) {
        double *g=malloc(64*n);if(!g)return 1;
        for(size_t j=0;j<n;j++){
            for(int c=0;c<3;c++){g[c*n+j]=sx[3*j+c];g[(c+3)*n+j]=sn?sn[3*j+c]:0;}
            g[6*n+j]=sw[j]*creal(sigma[j])*pi4;g[7*n+j]=sw[j]*cimag(sigma[j])*pi4;
        }
        series(n,m,g,tx,creal(*zk),us,ud);
        free(g);return 0;
    }
    double*g=malloc(64*h),*out=malloc(64*m);if(!g||!out){free(g);free(out);return 1;}
    for(size_t j=0;j<h;j++){
        for(int c=0;c<3;c++){g[c*h+j]=sx[3*j+c];g[(c+3)*h+j]=sn?sn[3*j+c]:0;}
        g[6*h+j]=sw[j]*creal(sigma[j])*0.079577471545947667884441881686257181;
        g[7*h+j]=sw[j]*cimag(sigma[j])*0.079577471545947667884441881686257181;
    }
    if(us&&ud)lp16_helm3dsd_neon6(h,m,g,tx,zk,out);
    else if(us)lp16_helm3ds_neon6(h,m,g,tx,zk,out);
    else lp16_helm3dd_neon6(h,m,g,tx,zk,out);
    int status=0;
    double complex *a=(double complex*)(out+4*m),*b=(double complex*)(out+6*m);
    if(h<n)status=fallback(im,tx,n-h,sx+3*h,sn?sn+3*h:NULL,sw+h,zk,sigma+h,us?a:NULL,ud?b:NULL);
    if(!status)for(size_t t=0;t<m;t++){
        if(us)us[t]=CMPLX(out[4*t],out[4*t+1])+(h<n?a[t]:0);
        if(ud)ud[t]=CMPLX(out[4*t+2],out[4*t+3])+(h<n?b[t]:0);
    }
    free(out);free(g);return status;
}

// Target gradients of S/D: weighted radial coefficients, then register-only contraction.
// One target's workspace is reused; no cached weights or full kernel matrix.
extern void lp16_helm3dsn_sum(size_t,const double*,const double*,double*);
extern void lp16_helm3ddn_sum(size_t,const double*,const double*,double*);
extern void lp16_helm3dsdn_sum(size_t,const double*,const double*,double*);
static void derivative_coefficients(size_t n,size_t nn,const double *g,const double *t,
                                    double kr,double ki,double *v,int G,int H,size_t begin,int by_series) {
    for(size_t j=begin;j<nn;j+=2) {
        v2 dx,dy,dz,qr,qi;
        if(j+1<n) {
            dx=vsubq_f64(vdupq_n_f64(t[0]),vld1q_f64(g+j));
            dy=vsubq_f64(vdupq_n_f64(t[1]),vld1q_f64(g+n+j));
            dz=vsubq_f64(vdupq_n_f64(t[2]),vld1q_f64(g+2*n+j));
            qr=vld1q_f64(g+3*n+j);qi=vld1q_f64(g+4*n+j);
        } else { // Duplicate the genuine last source geometry, with zero second density.
            dx=vdupq_n_f64(t[0]-g[j]);dy=vdupq_n_f64(t[1]-g[n+j]);dz=vdupq_n_f64(t[2]-g[2*n+j]);
            qr=(v2){g[3*n+j],0};qi=(v2){g[4*n+j],0};
        }
        v2 r2=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,dx),dy,dy),dz,dz),r=vsqrtq_f64(r2);
        v2 inv=vdivq_f64(vdupq_n_f64(1),r),theta=vmulq_n_f64(r,kr),beta=vmulq_n_f64(r,ki);
        vst1q_f64(v+j,vmulq_f64(dx,inv));vst1q_f64(v+nn+j,vmulq_f64(dy,inv));vst1q_f64(v+2*nn+j,vmulq_f64(dz,inv));
        if(by_series) { // series's real k, |kr|<=1, in the order of operations below
            v2 u=vmulq_n_f64(vmulq_n_f64(r2,kr),kr),fr=SERIES_HORNER(series_fr,10,u);
            v2 fi=vmulq_f64(vmulq_f64(theta,u),SERIES_HORNER(series_fi,9,u));
            qr=vmulq_f64(vmulq_f64(qr,inv),inv);qi=vmulq_f64(vmulq_f64(qi,inv),inv);
            v2 ar=vfmsq_f64(vmulq_f64(qr,fr),qi,fi),ai=vfmaq_f64(vmulq_f64(qr,fi),qi,fr);
            if(G){vst1q_f64(v+3*nn+j,vnegq_f64(ar));vst1q_f64(v+4*nn+j,vnegq_f64(ai));}
            if(H) {
                vst1q_f64(v+5*nn+j,vmulq_f64(ar,inv));vst1q_f64(v+6*nn+j,vmulq_f64(ai,inv));
                v2 br=SERIES_HORNER(series_br,11,u),bi=vmulq_f64(vmulq_f64(theta,vmulq_f64(u,u)),SERIES_HORNER(series_bi,9,u));
                vst1q_f64(v+7*nn+j,vmulq_f64(vfmsq_f64(vmulq_f64(qr,br),qi,bi),inv));
                vst1q_f64(v+8*nn+j,vmulq_f64(vfmaq_f64(vmulq_f64(qr,bi),qi,br),inv));
            }
            continue;
        }
        float64x2x2_t sc=lp16_arm_sincos(theta);v2 s=sc.val[0],c=sc.val[1];
        v2 decay=ki==0?vdupq_n_f64(1):lp16_arm_exp(vnegq_f64(beta));
        qr=vmulq_f64(vmulq_f64(vmulq_f64(qr,decay),inv),inv);
        qi=vmulq_f64(vmulq_f64(vmulq_f64(qi,decay),inv),inv);
        v2 f=lp16_helm_sinmtcos(theta,s,c),fr=vfmaq_f64(vfmaq_f64(c,beta,c),theta,s),fi=vfmaq_f64(f,beta,s);
        v2 ar=vfmsq_f64(vmulq_f64(qr,fr),qi,fi),ai=vfmaq_f64(vmulq_f64(qr,fi),qi,fr);
        if(G){vst1q_f64(v+3*nn+j,vnegq_f64(ar));vst1q_f64(v+4*nn+j,vnegq_f64(ai));}
        if(H) {
            vst1q_f64(v+5*nn+j,vmulq_f64(ar,inv));vst1q_f64(v+6*nn+j,vmulq_f64(ai,inv));
            v2 br=vfmsq_f64(vmulq_n_f64(fr,3),vmulq_f64(theta,theta),c);
            br=vfmaq_f64(br,vmulq_f64(beta,beta),c);br=vfmaq_f64(br,vmulq_f64(vmulq_n_f64(beta,2),theta),s);
            v2 bi=vfmaq_f64(lp16_helm_bimag(theta,s,c),beta,vfmaq_f64(s,beta,s));
            bi=vfmaq_f64(bi,vmulq_n_f64(beta,2),f);
            vst1q_f64(v+7*nn+j,vmulq_f64(vfmsq_f64(vmulq_f64(qr,br),qi,bi),inv));
            vst1q_f64(v+8*nn+j,vmulq_f64(vfmaq_f64(vmulq_f64(qr,bi),qi,br),inv));
        }
    }
}
// sigma_x: sum_j w_j/(4 pi) (n_j - 3 d (d.n_j)/r^2)/r^3, d=t-y_j, the Laplace
// DLP's target gradient of density 1 at t, for the target's sigma_x term.
static void laplace_gradient_one(size_t n,const double *g,const double *normals,size_t nn,const double *wq,
                                 const double *t,double *l) {
    v2 ax=vdupq_n_f64(0),ay=ax,az=ax;size_t j=0;
    for(;j+1<n;j+=2) {
        v2 dx=vsubq_f64(vdupq_n_f64(t[0]),vld1q_f64(g+j));
        v2 dy=vsubq_f64(vdupq_n_f64(t[1]),vld1q_f64(g+n+j));
        v2 dz=vsubq_f64(vdupq_n_f64(t[2]),vld1q_f64(g+2*n+j));
        v2 nx=vld1q_f64(normals+j),ny=vld1q_f64(normals+nn+j),nz=vld1q_f64(normals+2*nn+j);
        v2 r2=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,dx),dy,dy),dz,dz);
        v2 inv=vdivq_f64(vdupq_n_f64(1),vsqrtq_f64(r2)),inv2=vmulq_f64(inv,inv);
        v2 c=vmulq_f64(vmulq_f64(vld1q_f64(wq+j),inv2),inv);
        v2 q=vmulq_f64(vmulq_n_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx,nx),dy,ny),dz,nz),3),inv2);
        ax=vfmaq_f64(ax,c,vfmsq_f64(nx,q,dx));ay=vfmaq_f64(ay,c,vfmsq_f64(ny,q,dy));
        az=vfmaq_f64(az,c,vfmsq_f64(nz,q,dz));
    }
    l[0]=vaddvq_f64(ax);l[1]=vaddvq_f64(ay);l[2]=vaddvq_f64(az);
    for(;j<n;j++) {
        double dx=t[0]-g[j],dy=t[1]-g[n+j],dz=t[2]-g[2*n+j];
        double nx=normals[j],ny=normals[nn+j],nz=normals[2*nn+j];
        double inv=1/sqrt(dx*dx+dy*dy+dz*dz),inv2=inv*inv,c=wq[j]*inv2*inv,q=3*(dx*nx+dy*ny+dz*nz)*inv2;
        l[0]+=c*(nx-q*dx);l[1]+=c*(ny-q*dy);l[2]+=c*(nz-q*dz);
    }
}
extern void lp16_helmn_gcoeff6(size_t,size_t,const double*,const double*,const double complex*,double*,size_t);
extern void lp16_helmn_hcoeff6(size_t,size_t,const double*,const double*,const double complex*,double*,size_t);
extern void lp16_helmn_ghcoeff6(size_t,size_t,const double*,const double*,const double complex*,double*,size_t);
int lp16_helm3dn_backend_r64(int64_t im,const double *tx,int64_t in,const double *sx,
        const double *sn,const double *sw,const double complex *zk,const double complex *sigma,
        const double complex *sigma_x,double complex *gs,double complex *gd) {
    if(im<0||in<0||(uint64_t)in>SIZE_MAX/152||(uint64_t)im>SIZE_MAX/48)return 2;
    size_t n=in,m=im,nn=(n+1)&~(size_t)1;if(!m)return 0;
    if(!n){if(gs)memset(gs,0,48*m);if(gd)memset(gd,0,48*m);return 0;}
    if(!gd)sigma_x=NULL;
    if(5*n>SIZE_MAX/8-(gd?12:9)*nn-(sigma_x?n:0))return 2;
    double *g=malloc(8*(5*n+(gd?12:9)*nn+(sigma_x?n:0)));if(!g)return 1;
    double *v=g+5*n,*normals=v+9*nn,*wq=normals+3*nn;
    if(sigma_x)for(size_t j=0;j<n;j++)wq[j]=sw[j]*pi4;
    for(size_t j=0;j<n;j++) {
        for(int a=0;a<3;a++)g[a*n+j]=sx[3*j+a];
        g[3*n+j]=(sw[j]*creal(sigma[j]))*pi4;g[4*n+j]=(sw[j]*cimag(sigma[j]))*pi4;
    }
    if(gd)for(size_t j=0;j<nn;j++)for(int a=0;a<3;a++)normals[a*nn+j]=sn[3*(j<n?j:n-1)+a];
    double lo[3],hi[3];for(int a=0;a<3;a++)lo[a]=hi[a]=sx[a];
    for(size_t j=0;j<n;j++)for(int a=0;a<3;a++){lo[a]=fmin(lo[a],sx[3*j+a]);hi[a]=fmax(hi[a],sx[3*j+a]);}
    for(size_t t=0;t<m;t++)for(int a=0;a<3;a++){lo[a]=fmin(lo[a],tx[3*t+a]);hi[a]=fmax(hi[a],tx[3*t+a]);}
    double bound=hypot(hypot(hi[0]-lo[0],hi[1]-lo[1]),hi[2]-lo[2])*(1+1e-14);
    int by_series=cimag(*zk)==0 && fabs(creal(*zk))*bound<=1;
    size_t head=(!by_series && fabs(creal(*zk))*bound<0x1p23 && fabs(cimag(*zk))*bound<700)?n/6*6:0;
    for(size_t t=0;t<m;t++) {
        double out[12];
        if(head) {
            if(gs&&gd)lp16_helmn_ghcoeff6(n,head,g,tx+3*t,zk,v,nn);
            else if(gs)lp16_helmn_gcoeff6(n,head,g,tx+3*t,zk,v,nn);
            else lp16_helmn_hcoeff6(n,head,g,tx+3*t,zk,v,nn);
        }
        derivative_coefficients(n,nn,g,tx+3*t,creal(*zk),cimag(*zk),v,gs!=NULL,gd!=NULL,head,by_series);
        if(gs&&gd)lp16_helm3dsdn_sum(nn,v,normals,out);
        else if(gs)lp16_helm3dsn_sum(nn,v,normals,out);
        else lp16_helm3ddn_sum(nn,v,normals,out);
        if(gs)for(int a=0;a<3;a++)gs[3*t+a]=CMPLX(out[2*a],out[2*a+1]);
        if(gd)for(int a=0;a<3;a++)gd[3*t+a]=CMPLX(out[6+2*a],out[7+2*a]);
        if(sigma_x) {
            double l[3];laplace_gradient_one(n,g,normals,nn,wq,tx+3*t,l);
            for(int a=0;a<3;a++)gd[3*t+a]-=sigma_x[t]*l[a];
        }
    }
    free(g);return 0;
}
