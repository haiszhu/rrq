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

// Near/self DLP split. Evaluate the two series in |k|^2 r^2 for |kr| <= 1.
typedef struct { double fr[10],fi[10],gr[9],gi[9]; } dlp_split_coeffs;

// Outside the small-phase region, retain the original complex trigonometric split.
static inline double complex dlp_split_trig(double complex k,double rr,double a,double dotw) {
    double r=sqrt(rr);
    double complex z=k*r, c=ccos(z),s=csin(z);
    return a*(c+z*s)+(I*dotw)*((s-z*c)/(r*r*r));
}

static inline __attribute__((always_inline))
void dlp_split_batch(int64_t m,const double *tx,const double *sx,const double *sn,const double *sw,
        double complex k,const double *restrict lap,double *restrict out,
        const dlp_split_coeffs *c,double ksq,int real_k) {
    const double kr=creal(k), k3=kr*kr*kr;
    for(int j=0;j<136;j++){
        const double w=sw[j]*pi4;
        for(int64_t t=0;t<m;t+=2) {
            const int tail=t+1==m;
            const int64_t p=t+m*j;
            const float64x2x3_t xyz=tail?vld3q_dup_f64(tx+3*t):vld3q_f64(tx+3*t);
            const v2 dx=xyz.val[0]-sx[3*j],dy=xyz.val[1]-sx[3*j+1],dz=xyz.val[2]-sx[3*j+2];
            const v2 rr=vfmaq_f64(vfmaq_f64(dx*dx,dy,dy),dz,dz);
            const v2 dotw=w*vfmaq_n_f64(vfmaq_n_f64(dx*sn[3*j],dy,sn[3*j+1]),dz,sn[3*j+2]);
            const v2 a=tail?vld1q_dup_f64(lap+p):vld1q_f64(lap+p);
            const v2 phase2=rr*ksq;
            const v2 u=vminq_f64(phase2,vdupq_n_f64(1.0));
            float64x2x2_t ans;
            if(real_k){
                const v2 f=SERIES_HORNER(series_fr,10,u);
                const v2 g=SERIES_HORNER(series_fi,9,u);
                ans.val[0]=a*f;
                ans.val[1]=(dotw*k3)*g;
            }else{
                const v2 fr=SERIES_HORNER(c->fr,10,u);
                const v2 fi=SERIES_HORNER(c->fi,10,u);
                const v2 gr=SERIES_HORNER(c->gr,9,u);
                const v2 gi=SERIES_HORNER(c->gi,9,u);
                ans.val[0]=vfmaq_f64(a*fr,dotw,gr);
                ans.val[1]=vfmaq_f64(a*fi,dotw,gi);
            }
            if(__builtin_expect(vmaxvq_f64(phase2)>1.,0)){
                if(phase2[0]>1.){
                    double complex y=dlp_split_trig(k,rr[0],a[0],dotw[0]);
                    ans.val[0][0]=creal(y);ans.val[1][0]=cimag(y);
                }
                if(phase2[1]>1. && !tail){
                    double complex y=dlp_split_trig(k,rr[1],a[1],dotw[1]);
                    ans.val[0][1]=creal(y);ans.val[1][1]=cimag(y);
                }
            }
            if(tail)vst2q_lane_f64(out+2*p,ans,0);else vst2q_f64(out+2*p,ans);
        }
    }
}

int lp16_helm3ddlp_split_r64(int64_t m,const double *tx,const double *sx,const double *sn,const double *sw,
        const double complex *zk,const double *lap,double complex *rows) {
    if(m<=0)return 0;
    double *out=(double*)rows;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    if(ksq==0){
        const int64_t count=136*m;
        for(int64_t p=0;p<count;p+=2){
            float64x2x2_t z={{vld1q_f64(lap+p),vdupq_n_f64(0)}};
            vst2q_f64(out+2*p,z);
        }
    }else if(ki==0){
        dlp_split_batch(m,tx,sx,sn,sw,k,lap,out,NULL,ksq,1);
    }else{
        // Fold the complex phase of k^2 and the i*k^3 multiplier into coefficients once per batch.
        dlp_split_coeffs c;
        double complex power=1., step=k*k/ksq, ik3=I*k*k*k;
        for(int j=0;j<10;j++,power*=step){
            double complex f=series_fr[j]*power;
            c.fr[j]=creal(f);c.fi[j]=cimag(f);
            if(j<9){
                double complex g=series_fi[j]*power*ik3;
                c.gr[j]=creal(g);c.gi[j]=cimag(g);
            }
        }
        dlp_split_batch(m,tx,sx,sn,sw,k,lap,out,&c,ksq,0);
    }
    return 0;
}

// The apply path picks one basis for all near/self targets of a leaf.
double lp16_helm3ddlp_rmax_r64(int64_t m,const double *tx,const double *sx) {
    v2 maxrr=vdupq_n_f64(0.);
    for(int j=0;j<136;j++){
        for(int64_t t=0;t<m;t+=2){
            const float64x2x3_t xyz=t+1==m?vld3q_dup_f64(tx+3*t):vld3q_f64(tx+3*t);
            const v2 dx=xyz.val[0]-sx[3*j],dy=xyz.val[1]-sx[3*j+1],dz=xyz.val[2]-sx[3*j+2];
            maxrr=vmaxq_f64(maxrr,vfmaq_f64(vfmaq_f64(dx*dx,dy,dy),dz,dz));
        }
    }
    return sqrt(vmaxvq_f64(maxrr));
}

// Separate the constant density mode. Form H = cos(z) + z*sin(z) - 1
// without subtracting nearly equal numbers, and sum the smooth term once.
int lp16_helm3ddlp_split_apply_r64(int64_t m,const double *tx,const double *sx,
        const double *sn,const double *sw,const double complex *zk,const double complex *sigma,
        double *restrict h,double complex *restrict smooth) {
    if(m<=0)return 0;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    const int64_t ld=ki==0?m:2*m;
    memset(smooth,0,m*sizeof(*smooth));
    if(ksq==0){
        memset(h,0,136*ld*sizeof(*h));
        return 0;
    }
    const double complex step=k*k/ksq,ik3=I*k*k*k;
    double complex power=1.;
    double fr[9],fi[9],gr[9],gi[9];
    for(int q=0;q<9;q++){
        const double complex g=series_fi[q]*power*ik3;
        gr[q]=creal(g);gi[q]=cimag(g);
        power*=step;
        const double complex f=series_fr[q+1]*power;
        fr[q]=creal(f);fi[q]=cimag(f);
    }
    for(int j=0;j<136;j++){
        const double complex w=sw[j]*sigma[j]*pi4;
        for(int64_t t=0;t<m;t+=2){
            const int tail=t+1==m;
            const float64x2x3_t xyz=tail?vld3q_dup_f64(tx+3*t):vld3q_f64(tx+3*t);
            const v2 dx=xyz.val[0]-sx[3*j],dy=xyz.val[1]-sx[3*j+1],dz=xyz.val[2]-sx[3*j+2];
            const v2 rr=vfmaq_f64(vfmaq_f64(dx*dx,dy,dy),dz,dz);
            const v2 dn=vfmaq_n_f64(vfmaq_n_f64(dx*sn[3*j],dy,sn[3*j+1]),dz,sn[3*j+2]);
            const v2 phase2=rr*ksq,u=vminq_f64(phase2,vdupq_n_f64(1.));
            v2 ar=u*SERIES_HORNER(fr,9,u),ai=vdupq_n_f64(0.);
            v2 br=vdupq_n_f64(0.),bi=SERIES_HORNER(gi,9,u);
            if(ki!=0.){
                ai=u*SERIES_HORNER(fi,9,u);
                br=SERIES_HORNER(gr,9,u);
            }
            // The QR cutoff is independent of the series cutoff.
            if(__builtin_expect(vmaxvq_f64(phase2)>1.,0)){
                for(int l=0;l<2-tail;l++)if(phase2[l]>1.){
                    const double r=sqrt(rr[l]);
                    const double complex z=k*r,s=csin(z),c=ccos(z);
                    const double complex a=c+z*s-1.,b=I*((s-z*c)/(r*r*r));
                    ar[l]=creal(a);ai[l]=cimag(a);
                    br[l]=creal(b);bi[l]=cimag(b);
                }
            }
            double *col=h+j*ld+t;
            const v2 wr=dn*creal(w),wi=dn*cimag(w);
            const v2 re=wr*br-wi*bi,im=wr*bi+wi*br;
            if(tail){
                col[0]=ar[0];
                if(ki!=0.)col[m]=ai[0];
                smooth[t]+=CMPLX(re[0],im[0]);
            }else{
                vst1q_f64(col,ar);
                if(ki!=0.)vst1q_f64(col+m,ai);
                float64x2x2_t y=vld2q_f64((double*)(smooth+t));
                y.val[0]+=re;y.val[1]+=im;
                vst2q_f64((double*)(smooth+t),y);
            }
        }
    }
    return 0;
}

// L1/L2 DLP uses the same series as the close split, with direct Laplace weights.
enum dlp_mode { DLP_ZERO, DLP_REAL, DLP_COMPLEX };

static inline __attribute__((always_inline))
float64x2x2_t dlp_weight(float64x2x3_t t,int j,const double *sx,const double *sn,const double *sw,
        double kr,double ki,double ksq,const dlp_split_coeffs *coeff,enum dlp_mode mode) {
    const v2 dx=t.val[0]-sx[3*j],dy=t.val[1]-sx[3*j+1],dz=t.val[2]-sx[3*j+2];
    const v2 rr=dx*dx+dy*dy+dz*dz;
    const v2 dn=dx*sn[3*j]+dy*sn[3*j+1]+dz*sn[3*j+2];
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const v2 one=vdupq_n_f64(1),safe=vbslq_f64(keep,rr,one),r=vsqrtq_f64(safe);
    const v2 zero=vdupq_n_f64(0);
    const v2 lap=pi4*dn*vdivq_f64(one,r*safe)*sw[j];
    if(mode==DLP_ZERO)return (float64x2x2_t){{vbslq_f64(keep,lap,zero),zero}};

    // Keep both lanes on the trigonometric path if either |k*r| exceeds one.
    const v2 u=rr*ksq;
    if(__builtin_expect(vmaxvq_f64(u)<=1.0,1)) {
        const v2 dnwt=pi4*dn*sw[j];
        v2 re,im;
        if(mode==DLP_REAL) {
            const v2 f=SERIES_HORNER(series_fr,10,u);
            const v2 g=SERIES_HORNER(series_fi,9,u);
            re=lap*f;
            im=(dnwt*(kr*kr*kr))*g;
        }else{
            const v2 fr=SERIES_HORNER(coeff->fr,10,u);
            const v2 fi=SERIES_HORNER(coeff->fi,10,u);
            const v2 gr=SERIES_HORNER(coeff->gr,9,u);
            const v2 gi=SERIES_HORNER(coeff->gi,9,u);
            re=vfmaq_f64(lap*fr,dnwt,gr);
            im=vfmaq_f64(lap*fi,dnwt,gi);
        }
        return (float64x2x2_t){{vbslq_f64(keep,re,zero),vbslq_f64(keep,im,zero)}};
    }

    const v2 theta=r*kr,beta=r*ki;
    const float64x2x2_t sc=lp16_arm_sincos(theta);
    const v2 s=sc.val[0],c=sc.val[1];
    const v2 fr=vfmaq_f64(vfmaq_f64(c,beta,c),theta,s);
    const v2 fi=vfmaq_f64(lp16_helm_sinmtcos(theta,s,c),beta,s);
    v2 w=lap;
    if(ki!=0)w*=lp16_arm_exp(-beta);
    return (float64x2x2_t){{vbslq_f64(keep,w*fr,zero),vbslq_f64(keep,w*fi,zero)}};
}

// K(2*m,n) contains sums, unpaired columns, then differences. Only the
// reference interpolation is symmetric, so weight both physical sources first.
static inline __attribute__((always_inline))
void dlp_paired_batch(int64_t m,const double *tx,const double *sx,const double *sn,const double *sw,
        const int *pair_a,const int *pair_b,int neven,int nodd,double *k,
        double kr,double ki,double ksq,const dlp_split_coeffs *coeff,enum dlp_mode mode) {
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1;
        double *even=k+2*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            float64x2x2_t f=dlp_weight(t,a,sx,sn,sw,kr,ki,ksq,coeff,mode);
            if(j<nodd) {
                const float64x2x2_t g=dlp_weight(t,pair_b[j]-1,sx,sn,sw,kr,ki,ksq,coeff,mode);
                const float64x2x2_t diff={{f.val[0]-g.val[0],f.val[1]-g.val[1]}};
                double *odd=even+2*m*neven;
                if(tail)vst2q_lane_f64(odd+2*i,diff,0);
                else vst2q_f64(odd+2*i,diff);
                f.val[0]+=g.val[0];
                f.val[1]+=g.val[1];
            }
            if(tail)vst2q_lane_f64(even+2*i,f,0);
            else vst2q_f64(even+2*i,f);
        }
    }
}

int lp16_helm3ddlp_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sn,const double *sw,const double complex *zk,
        const int *pair_a,const int *pair_b,int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    const double kr=creal(*zk),ki=cimag(*zk);
    const double ksq=kr*kr+ki*ki;
    if(ksq==0) {
        dlp_paired_batch(m,tx,sx,sn,sw,pair_a,pair_b,neven,nodd,k,0,0,0,NULL,DLP_ZERO);
    }else if(ki==0) {
        dlp_paired_batch(m,tx,sx,sn,sw,pair_a,pair_b,neven,nodd,k,kr,0,ksq,NULL,DLP_REAL);
    }else{
        // Fold the phase of k^2 and the i*k^3 multiplier into the coefficients once per batch.
        dlp_split_coeffs c;
        const double complex z=*zk,step=z*z/ksq,ik3=I*z*z*z;
        double complex power=1.;
        for(int j=0;j<10;j++,power*=step) {
            const double complex f=series_fr[j]*power;
            c.fr[j]=creal(f);c.fi[j]=cimag(f);
            if(j<9) {
                const double complex g=series_fi[j]*power*ik3;
                c.gr[j]=creal(g);c.gi[j]=cimag(g);
            }
        }
        dlp_paired_batch(m,tx,sx,sn,sw,pair_a,pair_b,neven,nodd,k,kr,ki,ksq,&c,DLP_COMPLEX);
    }
    return 0;
}

// Both SLP paths evaluate A*cos(kr) + w*i*k*sinc(kr) for |kr| <= 1.
// A is w/r at resolved sources and the corrected Laplace row on close panels.
typedef struct { double cr[10],ci[10],gr[9],gi[9]; } slp_split_coeffs;

static inline void slp_coefficients(slp_split_coeffs *c,double complex k,double ksq) {
    // Fold the phase of k^2 into the coefficients so the polynomial argument is real.
    const double complex step=k*k/ksq,ik=I*k;
    double complex power=1.;
    for(int q=0;q<10;q++,power*=step) {
        const double complex f=series_cos[q]*power;
        c->cr[q]=creal(f);c->ci[q]=cimag(f);
        if(q<9) {
            const double complex g=series_sinc[q]*power*ik;
            c->gr[q]=creal(g);c->gi[q]=cimag(g);
        }
    }
}

static inline __attribute__((always_inline))
float64x2x2_t slp_polynomial(v2 a,double w,v2 u,double kr,const slp_split_coeffs *c) {
    if(!c) {
        const v2 re=a*SERIES_HORNER(series_cos,10,u);
        const v2 im=(w*kr)*SERIES_HORNER(series_sinc,9,u);
        return (float64x2x2_t){{re,im}};
    }
    const v2 re=vfmaq_n_f64(a*SERIES_HORNER(c->cr,10,u),SERIES_HORNER(c->gr,9,u),w);
    const v2 im=vfmaq_n_f64(a*SERIES_HORNER(c->ci,10,u),SERIES_HORNER(c->gi,9,u),w);
    return (float64x2x2_t){{re,im}};
}

static inline __attribute__((always_inline))
float64x2x2_t slp_weight(float64x2x3_t t,const double *s,double w,double kr,double ki,
                        double ksq,const slp_split_coeffs *c) {
    const v2 dx=s[0]-t.val[0],dy=s[1]-t.val[1],dz=s[2]-t.val[2];
    const v2 rr=dx*dx+dy*dy+dz*dz,zero=vdupq_n_f64(0.);
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const v2 r=vsqrtq_f64(vbslq_f64(keep,rr,vdupq_n_f64(1.)));
    const v2 lap=vdivq_f64(vdupq_n_f64(w),r);
    const v2 u=rr*ksq;
    float64x2x2_t y;
    if(ksq==0.) {
        y.val[0]=lap;
        y.val[1]=zero;
    }else if(__builtin_expect(vmaxvq_f64(u)<=1.,1)) {
        y=slp_polynomial(lap,w,u,kr,c);
    }else{
        const float64x2x2_t sc=lp16_arm_sincos(r*kr);
        const v2 scale=ki==0.?lap:lap*lp16_arm_exp(r*(-ki));
        y.val[0]=scale*sc.val[1];
        y.val[1]=scale*sc.val[0];
    }
    y.val[0]=vbslq_f64(keep,y.val[0],zero);
    y.val[1]=vbslq_f64(keep,y.val[1],zero);
    return y;
}

int lp16_helm3dslp_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sw,const double complex *zk,
        const int *pair_a,const int *pair_b,int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    const double kr=creal(*zk),ki=cimag(*zk),ksq=kr*kr+ki*ki;
    slp_split_coeffs coeff;
    const slp_split_coeffs *c=ki!=0. && ksq!=0.?&coeff:NULL;
    if(c)slp_coefficients(&coeff,*zk,ksq);
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1;
        double *even=k+2*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            float64x2x2_t f=slp_weight(t,sx+3*a,pi4*sw[a],kr,ki,ksq,c);
            if(j<nodd) {
                const int b=pair_b[j]-1;
                const float64x2x2_t g=slp_weight(t,sx+3*b,pi4*sw[b],kr,ki,ksq,c);
                const float64x2x2_t diff={{f.val[0]-g.val[0],f.val[1]-g.val[1]}};
                double *odd=even+2*m*neven;
                if(tail)vst2q_lane_f64(odd+2*i,diff,0);
                else vst2q_f64(odd+2*i,diff);
                f.val[0]+=g.val[0];
                f.val[1]+=g.val[1];
            }
            if(tail)vst2q_lane_f64(even+2*i,f,0);
            else vst2q_f64(even+2*i,f);
        }
    }
    return 0;
}

int lp16_helm3dslp_split_r64(int64_t m,const double *tx,const double *sx,const double *sw,
        const double complex *zk,const double *restrict lap,double complex *restrict rows) {
    if(m<=0)return 0;
    double *out=(double*)rows;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    if(ksq==0.) {
        for(int64_t p=0;p<136*m;p+=2) {
            const float64x2x2_t y={{vld1q_f64(lap+p),vdupq_n_f64(0.)}};
            vst2q_f64(out+2*p,y);
        }
        return 0;
    }
    slp_split_coeffs coeff;
    if(ki!=0.)slp_coefficients(&coeff,k,ksq);
    for(int j=0;j<136;j++) {
        const double w=sw[j]*pi4;
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const int64_t p=i+m*j;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            const v2 dx=t.val[0]-sx[3*j],dy=t.val[1]-sx[3*j+1],dz=t.val[2]-sx[3*j+2];
            const v2 rr=vfmaq_f64(vfmaq_f64(dx*dx,dy,dy),dz,dz);
            const v2 a=tail?vld1q_dup_f64(lap+p):vld1q_f64(lap+p);
            const v2 u=rr*ksq;
            float64x2x2_t y=slp_polynomial(a,w,vminq_f64(u,vdupq_n_f64(1.)),kr,ki==0.?NULL:&coeff);
            // Keep the finite i*k limit for a self node even when the other lane is large.
            if(__builtin_expect(vmaxvq_f64(u)>1.,0)) {
                for(int l=0;l<2-tail;l++)if(u[l]>1.) {
                    const double r=sqrt(rr[l]);
                    const double complex z=k*r,v=a[l]*ccos(z)+(I*w)*(csin(z)/r);
                    y.val[0][l]=creal(v);
                    y.val[1][l]=cimag(v);
                }
            }
            if(tail)vst2q_lane_f64(out+2*p,y,0);
            else vst2q_f64(out+2*p,y);
        }
    }
    return 0;
}

// QR32 keeps the constant mode separately. Form cos(kr)-1 from the
// nonconstant coefficients and contract i*k*sinc(kr) with the density once.
int lp16_helm3dslp_split_apply_r64(int64_t m,const double *tx,const double *sx,
        const double *sw,const double complex *zk,const double complex *sigma,
        double *restrict h,double complex *restrict smooth) {
    if(m<=0)return 0;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    const int64_t ld=ki==0.?m:2*m;
    memset(smooth,0,m*sizeof(*smooth));
    if(ksq==0.) {
        memset(h,0,136*ld*sizeof(*h));
        return 0;
    }
    slp_split_coeffs c;
    slp_coefficients(&c,k,ksq);
    for(int j=0;j<136;j++) {
        const double complex w=(sw[j]*pi4)*sigma[j];
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            const v2 dx=t.val[0]-sx[3*j],dy=t.val[1]-sx[3*j+1],dz=t.val[2]-sx[3*j+2];
            const v2 rr=vfmaq_f64(vfmaq_f64(dx*dx,dy,dy),dz,dz);
            const v2 phase2=rr*ksq,u=vminq_f64(phase2,vdupq_n_f64(1.));
            v2 ar=u*SERIES_HORNER(c.cr+1,9,u),ai=vdupq_n_f64(0.);
            v2 br=vdupq_n_f64(0.),bi=SERIES_HORNER(c.gi,9,u);
            if(ki!=0.) {
                ai=u*SERIES_HORNER(c.ci+1,9,u);
                br=SERIES_HORNER(c.gr,9,u);
            }
            // Only lanes above the series cutoff need a division by r.
            if(__builtin_expect(vmaxvq_f64(phase2)>1.,0)) {
                for(int l=0;l<2-tail;l++)if(phase2[l]>1.) {
                    const double r=sqrt(rr[l]);
                    const double complex z=k*r,a=ccos(z)-1.,b=I*(csin(z)/r);
                    ar[l]=creal(a);ai[l]=cimag(a);
                    br[l]=creal(b);bi[l]=cimag(b);
                }
            }
            double *col=h+j*ld+i;
            const v2 re=creal(w)*br-cimag(w)*bi,im=creal(w)*bi+cimag(w)*br;
            if(tail) {
                col[0]=ar[0];
                if(ki!=0.)col[m]=ai[0];
                smooth[i]+=CMPLX(re[0],im[0]);
            }else{
                vst1q_f64(col,ar);
                if(ki!=0.)vst1q_f64(col+m,ai);
                float64x2x2_t y=vld2q_f64((double*)(smooth+i));
                y.val[0]+=re;y.val[1]+=im;
                vst2q_f64((double*)(smooth+i),y);
            }
        }
    }
    return 0;
}

// SLPn uses the DLP radial factors F=cos(z)+z*sin(z) and G=i*(sin(z)-z*cos(z))/r^3.
// The target gradient multiplies G by (source-target)*w/(4*pi).
static inline void slpn_coefficients(dlp_split_coeffs *c,double complex k,double ksq) {
    const double complex step=k*k/ksq,ik3=I*k*k*k;
    double complex power=1.;
    for(int j=0;j<10;j++,power*=step) {
        const double complex f=series_fr[j]*power;
        c->fr[j]=creal(f);c->fi[j]=cimag(f);
        if(j<9) {
            const double complex g=series_fi[j]*power*ik3;
            c->gr[j]=creal(g);c->gi[j]=cimag(g);
        }
    }
}

static inline void slpn_polynomial(v2 u,double kr,const dlp_split_coeffs *c,
        float64x2x2_t *f,float64x2x2_t *g) {
    if(c) {
        f->val[0]=SERIES_HORNER(c->fr,10,u);
        f->val[1]=SERIES_HORNER(c->fi,10,u);
        g->val[0]=SERIES_HORNER(c->gr,9,u);
        g->val[1]=SERIES_HORNER(c->gi,9,u);
    }else{
        f->val[0]=SERIES_HORNER(series_fr,10,u);
        f->val[1]=vdupq_n_f64(0.);
        g->val[0]=vdupq_n_f64(0.);
        g->val[1]=(kr*kr*kr)*SERIES_HORNER(series_fi,9,u);
    }
}

typedef struct { v2 re[3],im[3]; } slpn_pair;

// Two targets per register, with adjacent real and imaginary parts for each axis.
static inline void slpn_store(double *out,slpn_pair a,int tail) {
    for(int c=0;c<3;c++) {
        vst1q_f64(out+2*c,vzip1q_f64(a.re[c],a.im[c]));
        if(!tail)vst1q_f64(out+6+2*c,vzip2q_f64(a.re[c],a.im[c]));
    }
}

static inline slpn_pair slpn_weight(float64x2x3_t t,const double *s,double w,
        double kr,double ki,double ksq,const dlp_split_coeffs *coeff) {
    const v2 d[3]={s[0]-t.val[0],s[1]-t.val[1],s[2]-t.val[2]};
    const v2 rr=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const v2 safe=vbslq_f64(keep,rr,vdupq_n_f64(1.)),r=vsqrtq_f64(safe);
    const v2 lap=vdivq_f64(vdupq_n_f64(w),r*safe),u=rr*ksq;
    v2 re=lap,im=vdupq_n_f64(0.);
    if(ksq!=0.) {
        if(__builtin_expect(vmaxvq_f64(u)<=1.,1)) {
            float64x2x2_t f,g;
            slpn_polynomial(u,kr,coeff,&f,&g);
            re=vfmaq_n_f64(lap*f.val[0],g.val[0],w);
            im=vfmaq_n_f64(lap*f.val[1],g.val[1],w);
        }else{
            const v2 theta=r*kr,beta=r*ki;
            const float64x2x2_t sc=lp16_arm_sincos(theta);
            const v2 sn=sc.val[0],cs=sc.val[1];
            const v2 scale=ki==0.?lap:lap*lp16_arm_exp(-beta);
            re=scale*vfmaq_f64(vfmaq_f64(cs,beta,cs),theta,sn);
            im=scale*vfmaq_f64(lp16_helm_sinmtcos(theta,sn,cs),beta,sn);
        }
    }
    re=vbslq_f64(keep,re,vdupq_n_f64(0.));
    im=vbslq_f64(keep,im,vdupq_n_f64(0.));
    slpn_pair a;
    for(int c=0;c<3;c++) {
        a.re[c]=d[c]*re;
        a.im[c]=d[c]*im;
    }
    return a;
}

int lp16_helm3dslpn_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sw,const double complex *zk,
        const int *pair_a,const int *pair_b,int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    const double kr=creal(*zk),ki=cimag(*zk),ksq=kr*kr+ki*ki;
    dlp_split_coeffs coeff;
    const dlp_split_coeffs *c=ki!=0. && ksq!=0.?&coeff:NULL;
    if(c)slpn_coefficients(&coeff,*zk,ksq);
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1;
        double *even=k+6*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            slpn_pair f=slpn_weight(t,sx+3*a,pi4*sw[a],kr,ki,ksq,c);
            if(j<nodd) {
                const int b=pair_b[j]-1;
                const slpn_pair g=slpn_weight(t,sx+3*b,pi4*sw[b],kr,ki,ksq,c);
                slpn_pair diff;
                for(int p=0;p<3;p++) {
                    diff.re[p]=f.re[p]-g.re[p];
                    diff.im[p]=f.im[p]-g.im[p];
                    f.re[p]+=g.re[p];
                    f.im[p]+=g.im[p];
                }
                slpn_store(even+6*(m*neven+i),diff,tail);
            }
            slpn_store(even+6*i,f,tail);
        }
    }
    return 0;
}

// Laplace columns contain three local blocks of m targets. Rotate each gradient
// into physical coordinates before adding the smooth term and storing xyz.
int lp16_helm3dslpn_split_r64(int64_t m,const double *tx,const double *sx,const double *sw,
        const double complex *zk,const double *rot,const double *restrict lap,double complex *restrict rows) {
    if(m<=0)return 0;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    dlp_split_coeffs coeff;
    const dlp_split_coeffs *c=ki!=0. && ksq!=0.?&coeff:NULL;
    if(c)slpn_coefficients(&coeff,k,ksq);
    for(int j=0;j<136;j++) {
        const double w=pi4*sw[j];
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            const v2 d[3]={sx[3*j]-t.val[0],sx[3*j+1]-t.val[1],sx[3*j+2]-t.val[2]};
            const v2 rr=vfmaq_f64(vfmaq_f64(d[0]*d[0],d[1],d[1]),d[2],d[2]);
            const v2 u=rr*ksq;
            float64x2x2_t f,g;
            slpn_polynomial(vminq_f64(u,vdupq_n_f64(1.)),kr,c,&f,&g);
            // Keep the finite series limit on a self lane even if its neighbor is outside.
            if(__builtin_expect(vmaxvq_f64(u)>1.,0)) {
                for(int l=0;l<2-tail;l++)if(u[l]>1.) {
                    const double r=sqrt(rr[l]);
                    const double complex z=k*r,sn=csin(z),cs=ccos(z);
                    const double complex a=cs+z*sn,b=I*((sn-z*cs)/(r*r*r));
                    f.val[0][l]=creal(a);f.val[1][l]=cimag(a);
                    g.val[0][l]=creal(b);g.val[1][l]=cimag(b);
                }
            }
            v2 local[3];
            for(int p=0;p<3;p++) {
                const double *src=lap+(3*j+p)*m+i;
                local[p]=tail?vld1q_dup_f64(src):vld1q_f64(src);
            }
            slpn_pair out;
            for(int p=0;p<3;p++) {
                const double *col=rot+3*p;
                const v2 a=local[0]*col[0]+local[1]*col[1]+local[2]*col[2];
                const v2 wd=w*d[p];
                out.re[p]=vfmaq_f64(a*f.val[0],wd,g.val[0]);
                out.im[p]=vfmaq_f64(a*f.val[1],wd,g.val[1]);
            }
            slpn_store((double*)rows+6*(m*j+i),out,tail);
        }
    }
    return 0;
}

// QR32 projects F-1 once for all three axes. Accumulate G directly in physical coordinates.
int lp16_helm3dslpn_split_apply_r64(int64_t m,const double *tx,const double *sx,
        const double *sw,const double complex *zk,const double complex *sigma,
        double *restrict h,double complex *restrict smooth) {
    if(m<=0)return 0;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    const int64_t ld=ki==0.?m:2*m;
    memset(smooth,0,3*m*sizeof(*smooth));
    if(ksq==0.) {
        memset(h,0,136*ld*sizeof(*h));
        return 0;
    }
    dlp_split_coeffs c;
    slpn_coefficients(&c,k,ksq);
    for(int j=0;j<136;j++) {
        const double complex w=(pi4*sw[j])*sigma[j];
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            const v2 d[3]={sx[3*j]-t.val[0],sx[3*j+1]-t.val[1],sx[3*j+2]-t.val[2]};
            const v2 rr=vfmaq_f64(vfmaq_f64(d[0]*d[0],d[1],d[1]),d[2],d[2]);
            const v2 phase2=rr*ksq,u=vminq_f64(phase2,vdupq_n_f64(1.));
            v2 ar=u*SERIES_HORNER(c.fr+1,9,u),ai=vdupq_n_f64(0.);
            v2 br=vdupq_n_f64(0.),bi=SERIES_HORNER(c.gi,9,u);
            if(ki!=0.) {
                ai=u*SERIES_HORNER(c.fi+1,9,u);
                br=SERIES_HORNER(c.gr,9,u);
            }
            // The QR range extends beyond the polynomial range. Keep the self limit on each lane.
            if(__builtin_expect(vmaxvq_f64(phase2)>1.,0)) {
                for(int l=0;l<2-tail;l++)if(phase2[l]>1.) {
                    const double r=sqrt(rr[l]);
                    const double complex z=k*r,sn=csin(z),cs=ccos(z);
                    const double complex a=cs+z*sn-1.,b=I*((sn-z*cs)/(r*r*r));
                    ar[l]=creal(a);ai[l]=cimag(a);
                    br[l]=creal(b);bi[l]=cimag(b);
                }
            }
            double *col=h+j*ld+i;
            if(tail) {
                col[0]=ar[0];
                if(ki!=0.)col[m]=ai[0];
            }else{
                vst1q_f64(col,ar);
                if(ki!=0.)vst1q_f64(col+m,ai);
            }
            const v2 re=creal(w)*br-cimag(w)*bi,im=creal(w)*bi+cimag(w)*br;
            for(int p=0;p<3;p++) {
                double complex *dst=smooth+p*m+i;
                if(tail) {
                    dst[0]+=CMPLX(d[p][0]*re[0],d[p][0]*im[0]);
                }else{
                    float64x2x2_t y=vld2q_f64((double*)dst);
                    y.val[0]=vfmaq_f64(y.val[0],d[p],re);
                    y.val[1]=vfmaq_f64(y.val[1],d[p],im);
                    vst2q_f64((double*)dst,y);
                }
            }
        }
    }
    return 0;
}

// With z=k*r, use F=cos(z)+z*sin(z), B=k^2*cos(z), G=i*(sin(z)-z*cos(z))/r^3
// and H=(i*k^2*sin(z)/r-3*G)/r^2. The same four factors serve both regions.
typedef struct {
    dlp_split_coeffs phase;
    double br[10],bi[10],hr[9],hi[9];
} dlpn_coeffs;

typedef struct { float64x2x2_t f,b,g,h; } dlpn_factors;

static inline void dlpn_coefficients(dlpn_coeffs *c,double complex k,double ksq) {
    slpn_coefficients(&c->phase,k,ksq);
    const double complex k2=k*k,step=k2/ksq,minus_ik5=-I*k2*k2*k;
    double complex power=1.;
    for(int j=0;j<10;j++,power*=step) {
        const double complex b=series_cos[j]*power*k2;
        c->br[j]=creal(b);c->bi[j]=cimag(b);
        if(j<9) {
            const double complex h=series_bi[j]*power*minus_ik5;
            c->hr[j]=creal(h);c->hi[j]=cimag(h);
        }
    }
}

static inline dlpn_factors dlpn_polynomial(v2 u,double kr,const dlpn_coeffs *c) {
    dlpn_factors a;
    slpn_polynomial(u,kr,c?&c->phase:NULL,&a.f,&a.g);
    if(c) {
        a.b.val[0]=SERIES_HORNER(c->br,10,u);
        a.b.val[1]=SERIES_HORNER(c->bi,10,u);
        a.h.val[0]=SERIES_HORNER(c->hr,9,u);
        a.h.val[1]=SERIES_HORNER(c->hi,9,u);
    }else{
        const double k2=kr*kr;
        a.b.val[0]=k2*SERIES_HORNER(series_cos,10,u);
        a.b.val[1]=vdupq_n_f64(0.);
        a.h.val[0]=vdupq_n_f64(0.);
        a.h.val[1]=(-k2*k2*kr)*SERIES_HORNER(series_bi,9,u);
    }
    return a;
}

// Resolved gradient: w/r^3 times (A*n - B*(u.n)*u), u=(target-source)/r.
// A=exp(i*z)*(1-i*z), B=exp(i*z)*(3-3*i*z-z^2).
static inline slpn_pair dlpn_weight(float64x2x3_t t,const double *s,const double *normal,double w,
        double kr,double ki,double ksq,const dlpn_coeffs *coeff) {
    const v2 dx=t.val[0]-s[0],dy=t.val[1]-s[1],dz=t.val[2]-s[2];
    const v2 rr=dx*dx+dy*dy+dz*dz;
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const v2 one=vdupq_n_f64(1.),zero=vdupq_n_f64(0.);
    const v2 r=vsqrtq_f64(vbslq_f64(keep,rr,one)),inv=vdivq_f64(one,r);
    const v2 u[3]={dx*inv,dy*inv,dz*inv};
    const v2 dot=u[0]*normal[0]+u[1]*normal[1]+u[2]*normal[2];
    v2 scale=vbslq_f64(keep,w*inv*inv*inv,zero);
    v2 ar=one,ai=zero,br=vdupq_n_f64(3.),bi=zero;
    if(ksq!=0.) {
        const v2 phase2=rr*ksq;
        if(__builtin_expect(vmaxvq_f64(phase2)<=1.,1)) {
            const dlpn_factors a=dlpn_polynomial(phase2,kr,coeff);
            const v2 r3=rr*r;
            ar=vfmaq_f64(a.f.val[0],r3,a.g.val[0]);
            ai=vfmaq_f64(a.f.val[1],r3,a.g.val[1]);
            br=vfmsq_f64(3.*a.f.val[0],rr,vfmaq_f64(a.b.val[0],r3,a.h.val[0]));
            bi=vfmsq_f64(3.*a.f.val[1],rr,vfmaq_f64(a.b.val[1],r3,a.h.val[1]));
        }else{
            const v2 theta=r*kr,beta=r*ki;
            const float64x2x2_t sc=lp16_arm_sincos(theta);
            const v2 sn=sc.val[0],cs=sc.val[1],f=lp16_helm_sinmtcos(theta,sn,cs);
            ar=vfmaq_f64(vfmaq_f64(cs,beta,cs),theta,sn);
            ai=vfmaq_f64(f,beta,sn);
            br=vfmsq_f64(3.*ar,theta*theta,cs);
            br=vfmaq_f64(vfmaq_f64(br,beta*beta,cs),2.*beta*theta,sn);
            bi=vfmaq_f64(lp16_helm_bimag(theta,sn,cs),beta,vfmaq_f64(sn,beta,sn));
            bi=vfmaq_f64(bi,2.*beta,f);
            if(ki!=0.)scale*=lp16_arm_exp(-beta);
        }
    }
    slpn_pair out;
    for(int p=0;p<3;p++) {
        out.re[p]=scale*vfmsq_f64(ar*normal[p],dot*br,u[p]);
        out.im[p]=scale*vfmsq_f64(ai*normal[p],dot*bi,u[p]);
    }
    return out;
}

int lp16_helm3ddlpn_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sn,const double *sw,const double complex *zk,
        const int *pair_a,const int *pair_b,int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return 0;
    const double kr=creal(*zk),ki=cimag(*zk),ksq=kr*kr+ki*ki;
    dlpn_coeffs coeff;
    const dlpn_coeffs *c=ki!=0. && ksq!=0.?&coeff:NULL;
    if(c)dlpn_coefficients(&coeff,*zk,ksq);
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1;
        double *even=k+6*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            slpn_pair f=dlpn_weight(t,sx+3*a,sn+3*a,pi4*sw[a],kr,ki,ksq,c);
            if(j<nodd) {
                const int b=pair_b[j]-1;
                const slpn_pair g=dlpn_weight(t,sx+3*b,sn+3*b,pi4*sw[b],kr,ki,ksq,c);
                slpn_pair diff;
                for(int p=0;p<3;p++) {
                    diff.re[p]=f.re[p]-g.re[p];
                    diff.im[p]=f.im[p]-g.im[p];
                    f.re[p]+=g.re[p];
                    f.im[p]+=g.im[p];
                }
                slpn_store(even+6*(m*neven+i),diff,tail);
            }
            slpn_store(even+6*i,f,tail);
        }
    }
    return 0;
}

// Apply the product rule to oriented Laplace rows before the HAR transfer.
// The last m entries of each column hold D, following its three local derivatives.
int lp16_helm3ddlpn_split_r64(int64_t m,const double *tx,const double *sx,const double *sn,
        const double *sw,const double complex *zk,const double *rot,const double *restrict lap,
        double complex *restrict rows) {
    if(m<=0)return 0;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    dlpn_coeffs coeff;
    const dlpn_coeffs *c=ki!=0. && ksq!=0.?&coeff:NULL;
    if(c)dlpn_coefficients(&coeff,k,ksq);
    for(int j=0;j<136;j++) {
        const double w=pi4*sw[j];
        const double *normal=sn+3*j;
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const double *src=lap+4*m*j+i;
            v2 local[3];
            for(int p=0;p<3;p++)
                local[p]=tail?vld1q_dup_f64(src+p*m):vld1q_f64(src+p*m);
            slpn_pair out;
            for(int p=0;p<3;p++) {
                const double *col=rot+3*p;
                out.re[p]=local[0]*col[0]+local[1]*col[1]+local[2]*col[2];
                out.im[p]=vdupq_n_f64(0.);
            }
            if(ksq!=0.) {
                const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
                const v2 d[3]={t.val[0]-sx[3*j],t.val[1]-sx[3*j+1],t.val[2]-sx[3*j+2]};
                const v2 rr=vfmaq_f64(vfmaq_f64(d[0]*d[0],d[1],d[1]),d[2],d[2]);
                const v2 u=rr*ksq;
                dlpn_factors a=dlpn_polynomial(vminq_f64(u,vdupq_n_f64(1.)),kr,c);
                // At r=0 the normal term is i*k^3/3, even in a mixed pair.
                if(__builtin_expect(vmaxvq_f64(u)>1.,0)) {
                    for(int l=0;l<2-tail;l++)if(u[l]>1.) {
                        const double r=sqrt(rr[l]);
                        const double complex z=k*r,s=csin(z),cs=ccos(z);
                        const double complex f=cs+z*s,b=k*k*cs;
                        const double complex g=I*((s-z*cs)/(r*r*r)),h=(I*k*k*s/r-3.*g)/rr[l];
                        a.f.val[0][l]=creal(f);a.f.val[1][l]=cimag(f);
                        a.b.val[0][l]=creal(b);a.b.val[1][l]=cimag(b);
                        a.g.val[0][l]=creal(g);a.g.val[1][l]=cimag(g);
                        a.h.val[0][l]=creal(h);a.h.val[1][l]=cimag(h);
                    }
                }
                const v2 value=tail?vld1q_dup_f64(src+3*m):vld1q_f64(src+3*m);
                const v2 dotw=w*(d[0]*normal[0]+d[1]*normal[1]+d[2]*normal[2]);
                const v2 dr=vfmaq_f64(value*a.b.val[0],dotw,a.h.val[0]);
                const v2 di=vfmaq_f64(value*a.b.val[1],dotw,a.h.val[1]);
                for(int p=0;p<3;p++) {
                    const v2 grad=out.re[p];
                    const double wn=w*normal[p];
                    out.re[p]=vfmaq_f64(vfmaq_n_f64(grad*a.f.val[0],a.g.val[0],wn),d[p],dr);
                    out.im[p]=vfmaq_f64(vfmaq_n_f64(grad*a.f.val[1],a.g.val[1],wn),d[p],di);
                }
            }
            slpn_store((double*)rows+6*(m*j+i),out,tail);
        }
    }
    return 0;
}

// Project F-1 and grad F on one source basis. Sum the smooth gradient in physical axes.
int lp16_helm3ddlpn_split_apply_r64(int64_t m,const double *tx,const double *sx,const double *sn,
        const double *sw,const double complex *zk,const double complex *sigma,
        double *restrict phase,double complex *restrict smooth) {
    if(m<=0)return 0;
    const double complex k=*zk;
    const double kr=creal(k),ki=cimag(k),ksq=kr*kr+ki*ki;
    const int64_t ld=ki==0.?4*m:8*m;
    memset(smooth,0,3*m*sizeof(*smooth));
    if(ksq==0.) {
        memset(phase,0,136*ld*sizeof(*phase));
        return 0;
    }
    dlpn_coeffs coeff;
    const dlpn_coeffs *c=ki!=0.?&coeff:NULL;
    if(c)dlpn_coefficients(&coeff,k,ksq);
    const double *fr=c?c->phase.fr+1:series_fr+1;
    for(int j=0;j<136;j++) {
        const double complex weight=(pi4*sw[j])*sigma[j];
        const double *normal=sn+3*j;
        for(int64_t i=0;i<m;i+=2) {
            const int tail=i+1==m;
            const float64x2x3_t t=tail?vld3q_dup_f64(tx+3*i):vld3q_f64(tx+3*i);
            const v2 d[3]={t.val[0]-sx[3*j],t.val[1]-sx[3*j+1],t.val[2]-sx[3*j+2]};
            const v2 rr=vfmaq_f64(vfmaq_f64(d[0]*d[0],d[1],d[1]),d[2],d[2]);
            const v2 phase2=rr*ksq,u=vminq_f64(phase2,vdupq_n_f64(1.));
            dlpn_factors a=dlpn_polynomial(u,kr,c);
            // Omit the real constant directly to preserve F-1 near coincidence.
            a.f.val[0]=u*SERIES_HORNER(fr,9,u);
            if(__builtin_expect(vmaxvq_f64(phase2)>1.,0)) {
                for(int l=0;l<2-tail;l++)if(phase2[l]>1.) {
                    const double r=sqrt(rr[l]);
                    const double complex z=k*r,s=csin(z),cs=ccos(z);
                    const double complex f=cs+z*s-1.,b=k*k*cs;
                    const double complex g=I*((s-z*cs)/(r*r*r)),h=(I*k*k*s/r-3.*g)/rr[l];
                    a.f.val[0][l]=creal(f);a.f.val[1][l]=cimag(f);
                    a.b.val[0][l]=creal(b);a.b.val[1][l]=cimag(b);
                    a.g.val[0][l]=creal(g);a.g.val[1][l]=cimag(g);
                    a.h.val[0][l]=creal(h);a.h.val[1][l]=cimag(h);
                }
            }
            double *col=phase+j*ld+i;
            if(tail) {
                col[0]=a.f.val[0][0];
                if(ki!=0.)col[4*m]=a.f.val[1][0];
            }else{
                vst1q_f64(col,a.f.val[0]);
                if(ki!=0.)vst1q_f64(col+4*m,a.f.val[1]);
            }
            const v2 dot=d[0]*normal[0]+d[1]*normal[1]+d[2]*normal[2];
            for(int p=0;p<3;p++) {
                const v2 sr=normal[p]*a.g.val[0]+(d[p]*dot)*a.h.val[0];
                const v2 si=normal[p]*a.g.val[1]+(d[p]*dot)*a.h.val[1];
                const v2 re=creal(weight)*sr-cimag(weight)*si;
                const v2 im=creal(weight)*si+cimag(weight)*sr;
                double complex *out=smooth+p*m+i;
                if(tail) {
                    col[(p+1)*m]=d[p][0]*a.b.val[0][0];
                    if(ki!=0.)col[(p+5)*m]=d[p][0]*a.b.val[1][0];
                    out[0]+=CMPLX(re[0],im[0]);
                }else{
                    vst1q_f64(col+(p+1)*m,d[p]*a.b.val[0]);
                    if(ki!=0.)vst1q_f64(col+(p+5)*m,d[p]*a.b.val[1]);
                    float64x2x2_t y=vld2q_f64((double*)out);
                    y.val[0]+=re;y.val[1]+=im;
                    vst2q_f64((double*)out,y);
                }
            }
        }
    }
    return 0;
}
