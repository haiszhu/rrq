#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

// Direct Stokes sums for one patch's mid levels, unit viscosity, as
// lap3d_layerpot_vr4.c: the weights and constants are folded into the forces or
// normals, eight targets, four for the DLP's traction, share each source load
// and the last ones go in one block of whole vectors, which repeats the last
// target.
enum { MID_S, MID_D, MID_SN, MID_DN };

static inline __attribute__((always_inline)) float64x2_t dot3(const float64x2_t *a,const float64x2_t *b) {
    return vfmaq_f64(vfmaq_f64(vmulq_f64(a[0],b[0]),a[1],b[1]),a[2],b[2]);
}

static inline __attribute__((always_inline)) void sto3d_block(int kind,int vectors,size_t t0,size_t m,
        const int64_t *ids,const double *tx,const double *tnx,const double *origin,size_t n,
        const float64x2_t (*src)[10],double *out) {
    float64x2_t x[4][3],a[4][3],sum[4][7];
    for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        // Targets ids(t) and ids(t+1), the last one twice.
        const int64_t i0=3*(ids[t]-1),i1=t+1<m ? 3*(ids[t+1]-1) : i0;
        const float64x2_t p=vld1q_f64(tx+i0),q=vld1q_f64(tx+i1);
        x[v][0]=vsubq_f64(vzip1q_f64(p,q),vdupq_n_f64(origin[0]));
        x[v][1]=vsubq_f64(vzip2q_f64(p,q),vdupq_n_f64(origin[1]));
        x[v][2]=vsubq_f64(vld1q_lane_f64(tx+i1+2,vld1q_dup_f64(tx+i0+2),1),vdupq_n_f64(origin[2]));
        if(kind==MID_SN || kind==MID_DN) {
            const float64x2_t b=vld1q_f64(tnx+i0),c=vld1q_f64(tnx+i1);
            a[v][0]=vzip1q_f64(b,c); a[v][1]=vzip2q_f64(b,c);
            a[v][2]=vld1q_lane_f64(tnx+i1+2,vld1q_dup_f64(tnx+i0+2),1);
        }
        for(int k=0;k<7;k++)sum[v][k]=vdupq_n_f64(0);
    }
    for(size_t j=0;j<n;j++) {
        const float64x2_t *s=src[j],*g=s+3,*nw=s+6,nf=s[9];
        #pragma clang loop unroll(full)
        for(int v=0;v<vectors;v++) {
            float64x2_t *u=sum[v],d[3];
            #pragma clang loop unroll(full)
            for(int c=0;c<3;c++)d[c]=vsubq_f64(x[v][c],s[c]);
            const float64x2_t r2=dot3(d,d),r=vsqrtq_f64(r2),df=dot3(d,g);
            if(kind==MID_S) {
                // (R^2 f + (d.f) d)/R^3
                const float64x2_t w=vdivq_f64(vdupq_n_f64(1),vmulq_f64(r2,r)),p=vmulq_f64(w,r2),q=vmulq_f64(w,df);
                #pragma clang loop unroll(full)
                for(int c=0;c<3;c++)u[c]=vfmaq_f64(vfmaq_f64(u[c],p,g[c]),q,d[c]);
                continue;
            }
            if(kind!=MID_DN) {
                // (d.n) (d.f) d/R^5, n the target's normal for SN
                const float64x2_t w=vdivq_f64(vmulq_f64(dot3(d,kind==MID_D ? nw : a[v]),df),vmulq_f64(vmulq_f64(r2,r2),r));
                #pragma clang loop unroll(full)
                for(int c=0;c<3;c++)u[c]=vfmaq_f64(u[c],w,d[c]);
                continue;
            }
            // The stress d g + g d + 2/3 (n.f) R^2 I over R^5 with
            // g = (d.f) n + (d.n) f - 5 (d.n) (d.f) d/R^2, half its diagonal.
            // Powers of -5/R^2: the sums lack -125 and the last one 25.
            const float64x2_t w=vdivq_f64(vdupq_n_f64(-5),r2),w3=vmulq_f64(vmulq_f64(w,w),r),w5=vmulq_f64(w3,w);
            const float64x2_t dn=vmulq_f64(w5,dot3(d,nw)),e=vmulq_f64(w,vmulq_f64(dn,df)),wf=vmulq_f64(w5,df);
            float64x2_t h[3];
            #pragma clang loop unroll(full)
            for(int c=0;c<3;c++)h[c]=vfmaq_f64(vfmaq_f64(vmulq_f64(dn,g[c]),wf,nw[c]),e,d[c]);
            u[0]=vfmaq_f64(u[0],d[0],h[0]);
            u[1]=vfmaq_f64(vfmaq_f64(u[1],d[0],h[1]),d[1],h[0]);
            u[2]=vfmaq_f64(vfmaq_f64(u[2],d[0],h[2]),d[2],h[0]);
            u[3]=vfmaq_f64(u[3],d[1],h[1]);
            u[4]=vfmaq_f64(vfmaq_f64(u[4],d[1],h[2]),d[2],h[1]);
            u[5]=vfmaq_f64(u[5],d[2],h[2]);
            u[6]=vfmaq_f64(u[6],w3,nf);
        }
    }
    for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        float64x2_t *u=sum[v];
        if(kind==MID_DN) {
            const float64x2_t p=vmulq_n_f64(u[6],2.0/75);
            for(int k=0;k<6;k++)u[k]=vmulq_n_f64(u[k],-1.0/125);
            const float64x2_t row[3][3]={{vfmaq_n_f64(p,u[0],2),u[1],u[2]},{u[1],vfmaq_n_f64(p,u[3],2),u[4]},{u[2],u[4],vfmaq_n_f64(p,u[5],2)}};
            for(int c=0;c<3;c++)u[c]=dot3(row[c],a[v]);
        }
        // Both lanes hold the last target when it is repeated.
        double *p=out+3*(ids[t]-1),*q=t+1<m ? out+3*(ids[t+1]-1) : p;
        vst1q_f64(p,vzip1q_f64(u[0],u[1])); vst1q_lane_f64(p+2,u[2],0);
        vst1q_f64(q,vzip2q_f64(u[0],u[1])); vst1q_lane_f64(q+2,u[2],1);
    }
}

static inline __attribute__((always_inline)) void sto3d_mid(int kind,int64_t im,const int64_t *ids,const double *tx,
        const double *tnx,const double *origin,int64_t in,const double *sx,const double *sn,const double *f,double *out) {
    if(im<=0)return;
    const size_t m=(size_t)im,n=in>0 ? (size_t)in : 0;
    size_t t0=0;
    float64x2_t src[n+1][10];           // position, force, normal and n.f, duplicated once
    for(size_t j=0;j<n;j++) {
        for(int c=0;c<3;c++) {
            src[j][c]=vdupq_n_f64(sx[3*j+c]);
            src[j][3+c]=vdupq_n_f64(f[3*j+c]);
            if(kind==MID_D || kind==MID_DN)src[j][6+c]=vdupq_n_f64(sn[3*j+c]);
        }
        if(kind==MID_DN)src[j][9]=dot3(src[j]+3,src[j]+6);
    }
    if(kind==MID_DN) {
        for(;t0+4<=m;t0+=4)sto3d_block(kind,2,t0,m,ids,tx,tnx,origin,n,(const float64x2_t (*)[10])src,out);
        for(;t0<m;t0+=2)sto3d_block(kind,1,t0,m,ids,tx,tnx,origin,n,(const float64x2_t (*)[10])src,out);
        return;
    }
    for(;t0+8<=m;t0+=8)sto3d_block(kind,4,t0,m,ids,tx,tnx,origin,n,(const float64x2_t (*)[10])src,out);
    switch((m-t0+1)/2) {
    case 4: sto3d_block(kind,4,t0,m,ids,tx,tnx,origin,n,(const float64x2_t (*)[10])src,out); break;
    case 3: sto3d_block(kind,3,t0,m,ids,tx,tnx,origin,n,(const float64x2_t (*)[10])src,out); break;
    case 2: sto3d_block(kind,2,t0,m,ids,tx,tnx,origin,n,(const float64x2_t (*)[10])src,out); break;
    case 1: sto3d_block(kind,1,t0,m,ids,tx,tnx,origin,n,(const float64x2_t (*)[10])src,out); break;
    default: break;
    }
}

/* sx(3,n) are the source positions minus origin. The targets are the columns
 * ids(m), from 1, of tx, tnx and u; none may sit on a source. The velocity u
 * of the forces f(3,n), weight times density over 8 pi; of the double layer,
 * sn(3,n) the normals scaled by weight and 3/(4 pi); and the tractions along
 * tnx of the forces scaled by -3/(4 pi) and of the double layer, its normals
 * by 3/(4 pi). */
int lp4_sto3dslp_direct(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,
        const double *sx,const double *f,double *u) { sto3d_mid(MID_S,m,ids,tx,0,origin,n,sx,0,f,u); return 0; }
int lp4_sto3ddlp_direct(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,
        const double *sx,const double *sn,const double *f,double *u) { sto3d_mid(MID_D,m,ids,tx,0,origin,n,sx,sn,f,u); return 0; }
int lp4_sto3dslpn_direct(int64_t m,const int64_t *ids,const double *tx,const double *tnx,const double *origin,int64_t n,
        const double *sx,const double *f,double *u) { sto3d_mid(MID_SN,m,ids,tx,tnx,origin,n,sx,0,f,u); return 0; }
int lp4_sto3ddlpn_direct(int64_t m,const int64_t *ids,const double *tx,const double *tnx,const double *origin,int64_t n,
        const double *sx,const double *sn,const double *f,double *u) { sto3d_mid(MID_DN,m,ids,tx,tnx,origin,n,sx,sn,f,u); return 0; }
