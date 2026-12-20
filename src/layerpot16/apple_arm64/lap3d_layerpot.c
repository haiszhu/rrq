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

// The reflection pairs reference nodes. Each physical node still has its own
// position, normal and quadrature weight, including on a curved patch.
typedef struct {
    double x,y,z,nx,ny,nz,w;
} dlp_source;

static inline dlp_source dlp_load(int j,const double *s,const double *sn,const double *sw) {
    return (dlp_source){s[3*j],s[3*j+1],s[3*j+2],sn[3*j],sn[3*j+1],sn[3*j+2],sw[j]};
}

static inline float64x2_t dlp_weight(dlp_source s,float64x2_t x,float64x2_t y,float64x2_t z) {
    const float64x2_t dx=x-s.x,dy=y-s.y,dz=z-s.z;
    const float64x2_t rr=dx*dx+dy*dy+dz*dz;
    const float64x2_t dot=dx*s.nx+dy*s.ny+dz*s.nz;
    // Match lap3ddlpmat_r64's cutoff and multiply in the same order.
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const float64x2_t one=vdupq_n_f64(1.0),safe=vbslq_f64(keep,rr,one);
    const float64x2_t inv3=vdivq_f64(one,vsqrtq_f64(safe)*safe);
    return vbslq_f64(keep,pi4*dot*inv3*s.w,vdupq_n_f64(0.0));
}

// Column-major K(m,n) holds the even block followed by the odd block.
// Fortran supplies one-based indices local to this level, with pairs first.
void lp16_lap3ddlp_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sn,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    enum { tile=256 };
    double x[tile],y[tile],z[tile];
    if(m<=0 || n<=0)return;
    for(int64_t first=0;first<m;first+=tile) {
        const int nt=m-first<tile?(int)(m-first):tile;
        for(int i=0;i<nt;i++) {
            x[i]=tx[3*(first+i)];
            y[i]=tx[3*(first+i)+1];
            z[i]=tx[3*(first+i)+2];
        }
        // Duplicate the last target in the spare lane, storing only lane zero.
        if(nt%2) {
            x[nt]=x[nt-1];y[nt]=y[nt-1];z[nt]=z[nt-1];
        }
        for(int j=0;j<neven;j++) {
            const dlp_source a=dlp_load(pair_a[j]-1,sx,sn,sw);
            double *even=k+first+m*j;
            if(j>=nodd) {
                for(int i=0;i<nt-1;i+=2)
                    vst1q_f64(even+i,dlp_weight(a,vld1q_f64(x+i),vld1q_f64(y+i),vld1q_f64(z+i)));
                if(nt%2)
                    even[nt-1]=dlp_weight(a,vld1q_f64(x+nt-1),vld1q_f64(y+nt-1),vld1q_f64(z+nt-1))[0];
                continue;
            }
            const dlp_source b=dlp_load(pair_b[j]-1,sx,sn,sw);
            double *odd=even+m*neven;
            #pragma clang loop unroll_count(2)
            for(int i=0;i<nt-1;i+=2) {
                const float64x2_t u=vld1q_f64(x+i),v=vld1q_f64(y+i),w=vld1q_f64(z+i);
                const float64x2_t f=dlp_weight(a,u,v,w),g=dlp_weight(b,u,v,w);
                vst1q_f64(even+i,f+g);
                vst1q_f64(odd+i,f-g);
            }
            if(nt%2) {
                const int i=nt-1;
                const float64x2_t u=vld1q_f64(x+i),v=vld1q_f64(y+i),w=vld1q_f64(z+i);
                const float64x2_t f=dlp_weight(a,u,v,w),g=dlp_weight(b,u,v,w);
                even[i]=f[0]+g[0];
                odd[i]=f[0]-g[0];
            }
        }
    }
}

// Scalar SLP uses the quadrature weight of each physical source before pairing.
static inline float64x2_t slp_weight(const double *s,double weight,float64x2x3_t t) {
    const float64x2_t dx=s[0]-t.val[0],dy=s[1]-t.val[1],dz=s[2]-t.val[2];
    const float64x2_t rr=dx*dx+dy*dy+dz*dz;
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const float64x2_t safe=vbslq_f64(keep,rr,vdupq_n_f64(1.0));
    const float64x2_t q=vdivq_f64(vdupq_n_f64(pi4*weight),vsqrtq_f64(safe));
    return vbslq_f64(keep,q,vdupq_n_f64(0.0));
}

void lp16_lap3dslp_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return;
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1;
        double *even=k+m*j;
        if(j>=nodd) {
            for(int64_t i=0;i<m-1;i+=2)
                vst1q_f64(even+i,slp_weight(sx+3*a,sw[a],vld3q_f64(tx+3*i)));
            if(m%2)
                even[m-1]=slp_weight(sx+3*a,sw[a],vld3q_dup_f64(tx+3*(m-1)))[0];
            continue;
        }
        const int b=pair_b[j]-1;
        double *odd=even+m*neven;
        for(int64_t i=0;i<m-1;i+=2) {
            const float64x2x3_t t=vld3q_f64(tx+3*i);
            const float64x2_t f=slp_weight(sx+3*a,sw[a],t),g=slp_weight(sx+3*b,sw[b],t);
            vst1q_f64(even+i,f+g);
            vst1q_f64(odd+i,f-g);
        }
        if(m%2) {
            const float64x2x3_t t=vld3q_dup_f64(tx+3*(m-1));
            const float64x2_t f=slp_weight(sx+3*a,sw[a],t),g=slp_weight(sx+3*b,sw[b],t);
            even[m-1]=f[0]+g[0];
            odd[m-1]=f[0]-g[0];
        }
    }
}

// Gradient with respect to the target. Share the inverse cube between axes.
static inline float64x2x3_t slpn_weight(const double *s,double weight,float64x2x3_t t) {
    const float64x2_t dx=s[0]-t.val[0],dy=s[1]-t.val[1],dz=s[2]-t.val[2];
    const float64x2_t rr=dx*dx+dy*dy+dz*dz;
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const float64x2_t safe=vbslq_f64(keep,rr,vdupq_n_f64(1.0));
    const float64x2_t q=vdivq_f64(vdupq_n_f64(pi4*weight),vsqrtq_f64(safe)*safe);
    const float64x2_t scale=vbslq_f64(keep,q,vdupq_n_f64(0.0));
    return (float64x2x3_t){{dx*scale,dy*scale,dz*scale}};
}

// As for DLP, the two interpolation blocks occupy adjacent columns of K.
void lp16_lap3dslpn_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return;
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1;
        double *even=k+3*m*j;
        if(j>=nodd) {
            for(int64_t i=0;i<m-1;i+=2)
                vst3q_f64(even+3*i,slpn_weight(sx+3*a,sw[a],vld3q_f64(tx+3*i)));
            if(m%2)
                vst3q_lane_f64(even+3*(m-1),slpn_weight(sx+3*a,sw[a],vld3q_dup_f64(tx+3*(m-1))),0);
            continue;
        }
        const int b=pair_b[j]-1;
        double *odd=even+3*m*neven;
        for(int64_t i=0;i<m;i+=2) {
            const float64x2x3_t t=i+1<m?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
            const float64x2x3_t f=slpn_weight(sx+3*a,sw[a],t),g=slpn_weight(sx+3*b,sw[b],t);
            float64x2x3_t sum,diff;
            for(int c=0;c<3;c++) {
                sum.val[c]=f.val[c]+g.val[c];
                diff.val[c]=f.val[c]-g.val[c];
            }
            if(i+1<m) {
                vst3q_f64(even+3*i,sum);
                vst3q_f64(odd+3*i,diff);
            } else {
                vst3q_lane_f64(even+3*i,sum,0);
                vst3q_lane_f64(odd+3*i,diff,0);
            }
        }
    }
}

// Target gradient of the DLP. Form (n - 3 (u.n) u) / R^3 with u=(x-y)/R.
static inline float64x2x3_t dlpn_weight(dlp_source s,float64x2x3_t t) {
    const float64x2_t dx=t.val[0]-s.x,dy=t.val[1]-s.y,dz=t.val[2]-s.z;
    const float64x2_t rr=dx*dx+dy*dy+dz*dz;
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const float64x2_t one=vdupq_n_f64(1.0),safe=vbslq_f64(keep,rr,one);
    const float64x2_t inv=vdivq_f64(one,vsqrtq_f64(safe));
    const float64x2_t ux=dx*inv,uy=dy*inv,uz=dz*inv;
    const float64x2_t q=-3.0*(ux*s.nx+uy*s.ny+uz*s.nz);
    const float64x2_t scale=vbslq_f64(keep,pi4*s.w*inv*inv*inv,vdupq_n_f64(0.0));
    return (float64x2x3_t){{scale*vfmaq_f64(vdupq_n_f64(s.nx),q,ux),
                            scale*vfmaq_f64(vdupq_n_f64(s.ny),q,uy),
                            scale*vfmaq_f64(vdupq_n_f64(s.nz),q,uz)}};
}

void lp16_lap3ddlpn_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sn,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return;
    for(int j=0;j<neven;j++) {
        const dlp_source a=dlp_load(pair_a[j]-1,sx,sn,sw);
        double *even=k+3*m*j;
        if(j>=nodd) {
            for(int64_t i=0;i<m-1;i+=2)
                vst3q_f64(even+3*i,dlpn_weight(a,vld3q_f64(tx+3*i)));
            if(m%2)
                vst3q_lane_f64(even+3*(m-1),dlpn_weight(a,vld3q_dup_f64(tx+3*(m-1))),0);
            continue;
        }
        const dlp_source b=dlp_load(pair_b[j]-1,sx,sn,sw);
        double *odd=even+3*m*neven;
        for(int64_t i=0;i<m;i+=2) {
            const float64x2x3_t t=i+1<m?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
            const float64x2x3_t f=dlpn_weight(a,t),g=dlpn_weight(b,t);
            float64x2x3_t sum,diff;
            for(int c=0;c<3;c++) {
                sum.val[c]=f.val[c]+g.val[c];
                diff.val[c]=f.val[c]-g.val[c];
            }
            if(i+1<m) {
                vst3q_f64(even+3*i,sum);
                vst3q_f64(odd+3*i,diff);
            } else {
                vst3q_lane_f64(even+3*i,sum,0);
                vst3q_lane_f64(odd+3*i,diff,0);
            }
        }
    }
}

// Hessian of the weighted DLP column, one target per lane.
static inline void dlpnn_weight(dlp_source s,float64x2x3_t t,float64x2_t h[6]) {
    float64x2_t x=t.val[0]-s.x,y=t.val[1]-s.y,z=t.val[2]-s.z;
    const float64x2_t rr=(x*x+y*y)+z*z;
    const uint64x2_t keep=vcgtq_f64(rr,vdupq_n_f64(1.0e-300));
    const float64x2_t one=vdupq_n_f64(1.0),safe=vbslq_f64(keep,rr,one);
    const float64x2_t inv=vdivq_f64(one,vsqrtq_f64(safe)),inv2=inv*inv;
    const float64x2_t w=vbslq_f64(keep,(3.0*pi4*s.w)*(inv2*inv2),vdupq_n_f64(0.0));
    x*=inv;
    y*=inv;
    z*=inv;
    const float64x2_t dot=(x*s.nx+y*s.ny)+z*s.nz;
    h[0]=w*(dot*(5.0*x*x-1.0)-x*s.nx-s.nx*x);
    h[1]=w*(dot*(5.0*x*y)-x*s.ny-s.nx*y);
    h[2]=w*(dot*(5.0*x*z)-x*s.nz-s.nx*z);
    h[3]=w*(dot*(5.0*y*y-1.0)-y*s.ny-s.ny*y);
    h[4]=w*(dot*(5.0*y*z)-y*s.nz-s.ny*z);
    h[5]=w*(dot*(5.0*z*z-1.0)-z*s.nz-s.nz*z);
}

static inline void dlpnn_store(double *dst,const float64x2_t h[6],int both) {
    for(int q=0;q<6;q+=2) {
        vst1q_f64(dst+q,vzip1q_f64(h[q],h[q+1]));
        if(both)vst1q_f64(dst+6+q,vzip2q_f64(h[q],h[q+1]));
    }
}

void lp16_lap3ddlpnn_paired_matrix_r64(int64_t m,const double *tx,int64_t n,
        const double *sx,const double *sn,const double *sw,const int *pair_a,const int *pair_b,
        int neven,int nodd,double *k) {
    if(m<=0 || n<=0)return;
    for(int j=0;j<neven;j++) {
        const dlp_source a=dlp_load(pair_a[j]-1,sx,sn,sw);
        const int paired=j<nodd;
        const dlp_source b=paired?dlp_load(pair_b[j]-1,sx,sn,sw):a;
        double *even=k+6*m*j;
        for(int64_t i=0;i<m;i+=2) {
            const int both=i+1<m;
            const float64x2x3_t t=both?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
            float64x2_t f[6],g[6];
            dlpnn_weight(a,t,f);
            if(paired) {
                dlpnn_weight(b,t,g);
                for(int q=0;q<6;q++) {
                    const float64x2_t diff=f[q]-g[q];
                    f[q]+=g[q];
                    g[q]=diff;
                }
                dlpnn_store(even+6*m*neven+6*i,g,both);
            }
            dlpnn_store(even+6*i,f,both);
        }
    }
}

// DLPnn apply. Keep the existing Fortran evaluation in SME builds.
int lp16_dlpnn_neon_enabled(void) {
    return !RRQ_ENABLE_SME;
}

static inline void dlpnn_accumulate(float64x2_t u,float64x2_t v,double nu,double nv,
        double diag,float64x2_t dot,float64x2_t weight,float64x2_t *sum,float64x2_t *corr) {
    const float64x2_t value=dot*(5.0*u*v-diag)-u*nv-nu*v;
    const float64x2_t term=weight*value-*corr,next=*sum+term;
    *corr=(next-*sum)-term;
    *sum=next;
}

// Each lane owns one target. Accumulate xx, xy, xz, yy, yz, zz independently
// in source order, with the same compensation as the scalar evaluation.
int lp16_lap3ddlpnn_neon_r64(int64_t m,const double *tx,int64_t n,const double *sx,
        const double *sn,const double *sw,const double *sigma,double *restrict hd) {
    if(m<=0)return 0;
    if(n<=0 || (uint64_t)n>SIZE_MAX/sizeof(dlp_source))return 1;
    dlp_source *src=malloc((size_t)n*sizeof *src);
    if(!src)return 1;
    const double factor=3.0/(4.0*M_PI);
    for(int64_t j=0;j<n;j++)
        src[j]=(dlp_source){sx[3*j],sx[3*j+1],sx[3*j+2],sn[3*j],sn[3*j+1],sn[3*j+2],
                            factor*sw[j]*sigma[j]};

    for(int64_t i=0;i<m;i+=2) {
        const float64x2x3_t t=i+1<m?vld3q_f64(tx+3*i):vld3q_dup_f64(tx+3*i);
        float64x2_t sum[6]={0},corr[6]={0};
        #pragma clang loop unroll_count(2)
        for(int64_t j=0;j<n;j++) {
            const dlp_source s=src[j];
            float64x2_t x=t.val[0]-s.x,y=t.val[1]-s.y,z=t.val[2]-s.z;
            const float64x2_t r2=(x*x+y*y)+z*z;
            const float64x2_t inv=vdivq_f64(vdupq_n_f64(1.0),vsqrtq_f64(r2));
            const float64x2_t inv2=inv*inv,w=s.w*(inv2*inv2);
            x*=inv;
            y*=inv;
            z*=inv;
            const float64x2_t dot=(x*s.nx+y*s.ny)+z*s.nz;
            dlpnn_accumulate(x,x,s.nx,s.nx,1.0,dot,w,sum+0,corr+0);
            dlpnn_accumulate(x,y,s.nx,s.ny,0.0,dot,w,sum+1,corr+1);
            dlpnn_accumulate(x,z,s.nx,s.nz,0.0,dot,w,sum+2,corr+2);
            dlpnn_accumulate(y,y,s.ny,s.ny,1.0,dot,w,sum+3,corr+3);
            dlpnn_accumulate(y,z,s.ny,s.nz,0.0,dot,w,sum+4,corr+4);
            dlpnn_accumulate(z,z,s.nz,s.nz,1.0,dot,w,sum+5,corr+5);
        }
        for(int q=0;q<6;q++) {
            hd[6*i+q]=sum[q][0];
            if(i+1<m)hd[6*(i+1)+q]=sum[q][1];
        }
    }
    free(src);
    return 0;
}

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

#if !RRQ_ENABLE_SME
// Scalar SLP needs four geometry fields per source. Reuse each pair
// across eight targets with the same reduction order as the joint kernel.
static int lap3ds_neon8(size_t m,const double *tx,size_t n,const double *sx,
                        const double *sw,const double *rho,double *out) {
    const size_t main=n/8*8,mt=m/8*8;
    if(m>(SIZE_MAX/sizeof(double)-5*n)/4)return 2;
    double *g=malloc((5*n+4*m)*sizeof(double));
    if(!g)return 1;
    double *q=g+4*n,*tp=q+n;
    double origin[3]={0};
    for(size_t j=0;j<n;j++)for(int d=0;d<3;d++)origin[d]+=sx[3*j+d]/n;
    for(size_t j=0;j<main;j+=2) {
        float64x2x3_t s=vld3q_f64(sx+3*j);
        float64x2_t x=s.val[0]-origin[0],y=s.val[1]-origin[1],z=s.val[2]-origin[2];
        double *dst=g+4*j;
        vst1q_f64(dst,-2*x);vst1q_f64(dst+2,-2*y);vst1q_f64(dst+4,-2*z);
        vst1q_f64(dst+6,x*x+y*y+z*z);
        vst1q_f64(q+j,vld1q_f64(sw+j)*vld1q_f64(rho+j)*pi4);
    }
    for(size_t t=0;t<mt;t++) {
        double x=tx[3*t]-origin[0],y=tx[3*t+1]-origin[1],z=tx[3*t+2]-origin[2];
        tp[t]=x;tp[mt+t]=y;tp[2*mt+t]=z;tp[3*mt+t]=x*x+y*y+z*z;
    }

    const float64x2_t one=vdupq_n_f64(1);
    for(size_t t=0;t<mt;t+=8) {
        const double *y=tp+t;
        float64x2_t x[4],yy[4],z[4],tt[8],s[8]={0};
        for(int i=0;i<4;i++) {
            x[i]=vld1q_f64(y+2*i);
            yy[i]=vld1q_f64(y+mt+2*i);
            z[i]=vld1q_f64(y+2*mt+2*i);
        }
        for(int i=0;i<8;i++)tt[i]=vdupq_n_f64(y[3*mt+i]);
        for(size_t j=0;j<main;j+=2) {
            const double *f=g+j*4;
            float64x2_t sx=vld1q_f64(f),sy=vld1q_f64(f+2),sz=vld1q_f64(f+4);
            float64x2_t ss=vld1q_f64(f+6),w=vld1q_f64(q+j);
            #pragma clang loop unroll(full)
            for(int a=0;a<8;a++) {
                double tx=x[a/2][a%2],ty=yy[a/2][a%2],tz=z[a/2][a%2];
                float64x2_t r2=vfmaq_n_f64(vfmaq_n_f64(vfmaq_n_f64(ss+tt[a],sx,tx),sy,ty),sz,tz);
                s[a]=vfmaq_f64(s[a],w,vdivq_f64(one,vsqrtq_f64(r2)));
            }
        }
        for(int a=0;a<8;a++)out[t+a]=vaddvq_f64(s[a]);
    }
    // Complete partial source and target blocks with direct differences.
    for(size_t t=0;t<m;t++) {
        if(t>=mt)out[t]=0;
        for(size_t j=t<mt?main:0;j<n;j++) {
            double dx=tx[3*t]-sx[3*j],dy=tx[3*t+1]-sx[3*j+1],dz=tx[3*t+2]-sx[3*j+2];
            double inv=1/sqrt(dx*dx+dy*dy+dz*dz);
            out[t]+=((sw[j]*rho[j])*pi4)*inv;
        }
    }
    free(g);
    return 0;
}
#endif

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
#if !RRQ_ENABLE_SME
    if(us&&!ud&&!sn)return lap3ds_neon8(m,tx,n,sx,sw,rho,us);
#endif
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
