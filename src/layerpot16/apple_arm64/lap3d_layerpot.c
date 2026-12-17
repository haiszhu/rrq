// Private AoS boundary for the measured AMX geometry / NEON reduction kernel
// and, in a build with RRQ_ENABLE_SME=0, its NEON-only counterpart: Apple's AMX
// runs on the matrix unit that SME uses.
// All scratch is call-local. No interpolation, BLAS, threads or cached operator.
#if !defined(__APPLE__) || !defined(__aarch64__)
#error "This implementation requires Apple ARM64."
#endif
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// The Makefile's RRQ_ENABLE_SME: 0 (default) builds without the AMX geometry.
#ifndef RRQ_ENABLE_SME
#define RRQ_ENABLE_SME 0
#endif

extern void lp16_lap3dsd_amx32(size_t,size_t,const double*,const double*,
                             const double*,double*,void*);
static const double pi4 = 0.079577471545947667884441881686257181;

// Two adjacent sources per NEON load, eight targets sharing each load.
// Source order, FMA order and the even/odd reductions match the AMX path.
// The NEON source layout is eight pairs per block. Each target field
// occupies one contiguous array. Only full blocks enter this loop.
void lp16_lap3dsd_neon8(size_t n,size_t m,const double *g,const double *q,const double *tp,double *out) {
    const float64x2_t one=vdupq_n_f64(1);
    for(size_t t=0;t<m;t+=8) {
        const double *y=tp+t;
        float64x2_t x[4],yy[4],z[4],tt[8],s[8]={0},d[8]={0};
        for(int i=0;i<4;i++) {
            x[i]=vld1q_f64(y+2*i);
            yy[i]=vld1q_f64(y+m+2*i);
            z[i]=vld1q_f64(y+2*m+2*i);
        }
        for(int i=0;i<8;i++)tt[i]=vdupq_n_f64(y[3*m+i]);
        for(size_t j=0;j<n/8*8;j+=2) {
            const double *f=g+j*8;
            float64x2_t sx=vld1q_f64(f),sy=vld1q_f64(f+2),sz=vld1q_f64(f+4);
            float64x2_t nx=vld1q_f64(f+6),ny=vld1q_f64(f+8),nz=vld1q_f64(f+10);
            float64x2_t sn=vld1q_f64(f+12),ss=vld1q_f64(f+14),w=vld1q_f64(q+j);
            #pragma clang loop unroll(full)
            for(int a=0;a<8;a++) {
                double tx=x[a/2][a%2],ty=yy[a/2][a%2],tz=z[a/2][a%2];
                float64x2_t r2=vfmaq_n_f64(vfmaq_n_f64(vfmaq_n_f64(ss+tt[a],sx,tx),sy,ty),sz,tz);
                float64x2_t dot=vfmaq_n_f64(vfmaq_n_f64(vfmaq_n_f64(sn,nx,tx),ny,ty),nz,tz);
                float64x2_t inv=vdivq_f64(one,vsqrtq_f64(r2));
                s[a]=vfmaq_f64(s[a],w,inv);
                d[a]=vfmaq_f64(d[a],dot,inv*inv*inv);
            }
        }
        for(int a=0;a<8;a++) {
            out[2*(t+a)]=vaddvq_f64(s[a]);
            out[2*(t+a)+1]=vaddvq_f64(d[a]);
        }
    }
}

static void *allocate(size_t bytes,size_t page) {
    void *p=NULL;
    return posix_memalign(&p,page,bytes) ? NULL : p;
}

// True remainder sources/targets: direct differences, no synthetic padding.
static void tail(size_t n,const double *tx,const double *sx,const double *sn,
                 const double *sw,const double *rho,double *out,
                 size_t t0,size_t t1,size_t j0) {
#if !RRQ_ENABLE_SME
    // Vectorize across two remaining targets. Preserve the scalar order
    // along the source dimension and the direct coordinate differences.
    if(sn && j0<n) {
        for(;t0+1<t1;t0+=2) {
            float64x2x3_t y=vld3q_f64(tx+3*t0);
            float64x2x2_t a=vld2q_f64(out+2*t0);
            for(size_t j=j0;j<n;j++) {
                double q=(sw[j]*rho[j])*pi4;
                float64x2_t dx=y.val[0]-sx[3*j],dy=y.val[1]-sx[3*j+1],dz=y.val[2]-sx[3*j+2];
                float64x2_t inv=vdivq_f64(vdupq_n_f64(1),vsqrtq_f64(dx*dx+dy*dy+dz*dz));
                float64x2_t dot=dx*sn[3*j]+dy*sn[3*j+1]+dz*sn[3*j+2];
                a.val[0]+=q*inv;
                a.val[1]+=q*dot*inv*inv*inv;
            }
            vst2q_f64(out+2*t0,a);
        }
    }
#endif
    for(size_t t=t0;t<t1;t++)for(size_t j=j0;j<n;j++) {
        double dx=tx[3*t]-sx[3*j],dy=tx[3*t+1]-sx[3*j+1],dz=tx[3*t+2]-sx[3*j+2];
        double r2=dx*dx+dy*dy+dz*dz,a=1/sqrt(r2),q=(sw[j]*rho[j])*pi4;
        double dot=sn ? dx*sn[3*j]+dy*sn[3*j+1]+dz*sn[3*j+2] : 0;
        out[2*t]+=q*a;out[2*t+1]+=q*dot*a*a*a;
    }
}

// NULL sn/ud selects S-only; NULL us selects D-only. Public API is Fortran.
// 0 = success, 1 = allocation failure, 2 = invalid count/platform page size.
int lp16_lap3d_backend_r64(int64_t im,const double *tx,int64_t in,
        const double *sx,const double *sn,const double *sw,const double *rho,
        double *us,double *ud) {
    if(im<0||in<0||(uint64_t)in>SIZE_MAX/64||(uint64_t)im>SIZE_MAX/32)return 2;
    size_t n=(size_t)in,m=(size_t)im,main=n/8*8,mt=m/8*8;
    if(!m)return 0;
    if(!n) {
        if(us)memset(us,0,8*m);
        if(ud)memset(ud,0,8*m);
        return 0;
    }
    long page_value=sysconf(_SC_PAGESIZE);
    if(page_value<4096)return 2;
    size_t page=(size_t)page_value;
    double *g=allocate(64*n,page),*q=allocate(8*n,page);
    double *tp=allocate(32*m,page),*out=allocate(16*m,page);
    char *buf=allocate(2*page,page);
    if(!g||!q||!tp||!out||!buf) {
        free(buf);free(out);free(tp);free(q);free(g);return 1;
    }
    void *scratch[2]={buf,buf+page};
    double origin[3]={0};
    for(size_t j=0;j<n;j++)for(int d=0;d<3;d++)origin[d]+=sx[3*j+d]/n;
#if RRQ_ENABLE_SME
    for(size_t j=0;j<n;j++) {
        q[j]=(sw[j]*rho[j])*pi4;
        if(j>=main)continue;
        double x=sx[3*j]-origin[0],y=sx[3*j+1]-origin[1],z=sx[3*j+2]-origin[2];
        // Fold q into normal geometry; the D reduction then needs no q multiply.
        double nx=sn?q[j]*sn[3*j]:0,ny=sn?q[j]*sn[3*j+1]:0,nz=sn?q[j]*sn[3*j+2]:0;
        double v[8]={-2*x,-2*y,-2*z,nx,ny,nz,-(x*nx+y*ny+z*nz),x*x+y*y+z*z};
        for(int d=0;d<8;d++)g[j/8*64+d*8+j%8]=v[d];
    }
#else
    // Pack the eight fields of one source pair contiguously. Remainder
    // sources use their original arrays in tail().
    for(size_t j=0;j<main;j+=2) {
        float64x2x3_t s=vld3q_f64(sx+3*j);
        float64x2_t x=s.val[0]-origin[0],y=s.val[1]-origin[1],z=s.val[2]-origin[2];
        float64x2_t w=vld1q_f64(sw+j)*vld1q_f64(rho+j)*pi4;
        float64x2_t nx={0},ny={0},nz={0};
        if(sn) {
            float64x2x3_t v=vld3q_f64(sn+3*j);
            nx=w*v.val[0];ny=w*v.val[1];nz=w*v.val[2];
        }
        double *dst=g+8*j;
        vst1q_f64(dst,-2*x);vst1q_f64(dst+2,-2*y);vst1q_f64(dst+4,-2*z);
        vst1q_f64(dst+6,nx);vst1q_f64(dst+8,ny);vst1q_f64(dst+10,nz);
        vst1q_f64(dst+12,-(x*nx+y*ny+z*nz));vst1q_f64(dst+14,x*x+y*y+z*z);
        vst1q_f64(q+j,w);
    }
#endif
    for(size_t t=0;t<mt;t++) {
        double x=tx[3*t]-origin[0],y=tx[3*t+1]-origin[1],z=tx[3*t+2]-origin[2];
        double v[4]={x,y,z,x*x+y*y+z*z};
#if RRQ_ENABLE_SME
        for(int d=0;d<4;d++)tp[t/8*32+d*8+t%8]=v[d];
#else
        for(int d=0;d<4;d++)tp[t+d*mt]=v[d];
#endif
    }
    memset(out,0,16*m);
#if RRQ_ENABLE_SME
    if(main&&mt)lp16_lap3dsd_amx32(n,mt,g,q,tp,out,scratch);
#else
    (void)scratch;
    if(main&&mt)lp16_lap3dsd_neon8(n,mt,g,q,tp,out);
#endif
    tail(n,tx,sx,sn,sw,rho,out,0,mt,main);
    tail(n,tx,sx,sn,sw,rho,out,mt,m,0);
    for(size_t t=0;t<m;t++) {
        if(us)us[t]=out[2*t];
        if(ud)ud[t]=out[2*t+1];
    }
    free(buf);free(out);free(tp);free(q);free(g);
    return 0;
}

// Target gradients of S/D; source normals enter before summation.
extern void lp16_lap3dsn_neon4(size_t,size_t,const double*,const double*,double*);
extern void lp16_lap3ddn_neon4(size_t,size_t,const double*,const double*,double*,const double*);
extern void lp16_lap3dsdn_neon4(size_t,size_t,const double*,const double*,double*);
// rx (the D gradient alone, or NULL): one sigma_x per target, which the
// density loses at that target, rho-rx[t], in the same pass.
int lp16_lap3dn_backend_r64(int64_t im,const double *tx,int64_t in,
        const double *sx,const double *sn,const double *sw,const double *rho,const double *rx,
        double *gs,double *gd) {
    if(im<0||in<0||(uint64_t)in>SIZE_MAX/64||(uint64_t)im>SIZE_MAX/48)return 2;
    if(rx&&gs)return 2;
    size_t n=(size_t)in,m=(size_t)im,main=n/4*4,nf=gd?(rx?8:7):4;
    if(!m)return 0;
    double *src=main?malloc(8*nf*main):NULL,*out=calloc(m,48);
    if((main&&!src)||!out){free(src);free(out);return 1;}
    for(size_t j=0;j<main;j++) {
        for(int a=0;a<3;a++)src[a*main+j]=sx[3*j+a];
        src[3*main+j]=(sw[j]*rho[j])*pi4;
        if(gd)for(int a=0;a<3;a++)src[(4+a)*main+j]=sn[3*j+a];
        if(rx)src[7*main+j]=sw[j]*pi4;
    }
    if(main) {
        if(gs&&gd)lp16_lap3dsdn_neon4(main,m,src,tx,out);
        else if(gs)lp16_lap3dsn_neon4(main,m,src,tx,out);
        else lp16_lap3ddn_neon4(main,m,src,tx,out,rx);
    }
    for(size_t t=0;t<m;t++) {
        double *v=out+6*t;
        for(size_t j=main;j<n;j++) {
            double d[3]={tx[3*t]-sx[3*j],tx[3*t+1]-sx[3*j+1],tx[3*t+2]-sx[3*j+2]};
            double inv=1/sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
            double q=(sw[j]*rho[j])*pi4;
            if(rx)q=fma(-rx[t],sw[j]*pi4,q);
            double base=(q*inv)*inv;
            for(int a=0;a<3;a++)d[a]*=inv;
            if(gs)for(int a=0;a<3;a++)v[a]-=base*d[a];
            if(gd) {
                double un=d[0]*sn[3*j]+d[1]*sn[3*j+1]+d[2]*sn[3*j+2];
                for(int a=0;a<3;a++)v[3+a]+=(base*inv)*fma(-3*un,d[a],sn[3*j+a]);
            }
        }
        if(gs)for(int a=0;a<3;a++)gs[3*t+a]=v[a];
        if(gd)for(int a=0;a<3;a++)gd[3*t+a]=v[3+a];
    }
    free(out);free(src);return 0;
}
