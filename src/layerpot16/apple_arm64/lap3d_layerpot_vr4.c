#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>

// Direct sums for one patch's mid levels: few sources, their weights folded
// into the charges or normals. Eight targets, four for the Hessian, share each
// source load; the last ones go in one block of whole vectors, which repeats
// the last target.
enum { MID_S, MID_D, MID_SN, MID_DN, MID_DNN };

// The potentials, from the packed sources b(8,n). With x' = -2 x, R^2 = |x|^2 + |s|^2 + x'.s and n.(x-s) =
// -s.n - (n/2).x': no differences to form. The rounding error of R^2 is
// relative to |x|^2, for targets that the levels keep away from the sources.
static inline __attribute__((always_inline)) void lap3d_potential_block(int kind,int vectors,size_t t0,size_t m,
        const int64_t *ids,const double *tx,const double *origin,size_t n,const double *b,double *out) {
    float64x2_t x[4],y[4],z[4],c[4],sum[4];
    for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        // Targets ids(t) and ids(t+1), the last one twice.
        const double *a=tx+3*(ids[t]-1),*d=t+1<m ? tx+3*(ids[t+1]-1) : a;
        const float64x2_t p=vld1q_f64(a),q=vld1q_f64(d);
        x[v]=vsubq_f64(vzip1q_f64(p,q),vdupq_n_f64(origin[0]));
        y[v]=vsubq_f64(vzip2q_f64(p,q),vdupq_n_f64(origin[1]));
        z[v]=vsubq_f64(vld1q_lane_f64(d+2,vld1q_dup_f64(a+2),1),vdupq_n_f64(origin[2]));
        c[v]=vfmaq_f64(vfmaq_f64(vmulq_f64(x[v],x[v]),y[v],y[v]),z[v],z[v]);
        x[v]=vmulq_n_f64(x[v],-2); y[v]=vmulq_n_f64(y[v],-2); z[v]=vmulq_n_f64(z[v],-2);
        sum[v]=vdupq_n_f64(0);
    }
    for(size_t j=0;j<n;j++,b+=8) {
        const float64x2_t s0=vld1q_f64(b),s1=vld1q_f64(b+2),ss=vld1q_dup_f64(b+3);
        const float64x2_t n0=vld1q_f64(b+4),n1=vld1q_f64(b+6),q=vld1q_dup_f64(b+4),sn=vld1q_dup_f64(b+7);
        float64x2_t r[4];
        #pragma clang loop unroll(full)
        for(int v=0;v<vectors;v++) {
            const float64x2_t r2=vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(vaddq_f64(c[v],ss),x[v],s0,0),y[v],s0,1),z[v],s1,0);
            r[v]=vsqrtq_f64(r2);
            if(kind==MID_D) {
                const float64x2_t dot=vfmaq_laneq_f64(vfmaq_laneq_f64(vfmaq_laneq_f64(sn,x[v],n0,0),y[v],n0,1),z[v],n1,0);
                sum[v]=vaddq_f64(sum[v],vdivq_f64(dot,vmulq_f64(r2,r[v])));
            }
        }
        if(kind==MID_D)continue;
        // Two vectors share a division: q/a = q/(a b) b.
        #pragma clang loop unroll(full)
        for(int v=0;v+1<vectors;v+=2) {
            const float64x2_t w=vdivq_f64(q,vmulq_f64(r[v],r[v+1]));
            sum[v]=vfmaq_f64(sum[v],w,r[v+1]);
            sum[v+1]=vfmaq_f64(sum[v+1],w,r[v]);
        }
        if(vectors&1)sum[vectors-1]=vaddq_f64(sum[vectors-1],vdivq_f64(q,r[vectors-1]));
    }
    for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        out[ids[t]-1]=vgetq_lane_f64(sum[v],0);
        if(t+1<m)vst1q_lane_f64(out+ids[t+1]-1,sum[v],1);
    }
}

static inline __attribute__((always_inline)) void lap3d_potential(int kind,int64_t im,const int64_t *ids,const double *tx,
        const double *origin,int64_t in,const double *b,double *out) {
    if(im<=0)return;
    const size_t m=(size_t)im,n=in>0 ? (size_t)in : 0;
    size_t t0=0;
    for(;t0+8<=m;t0+=8)lap3d_potential_block(kind,4,t0,m,ids,tx,origin,n,b,out);
    switch((m-t0+1)/2) {
    case 4: lap3d_potential_block(kind,4,t0,m,ids,tx,origin,n,b,out); break;
    case 3: lap3d_potential_block(kind,3,t0,m,ids,tx,origin,n,b,out); break;
    case 2: lap3d_potential_block(kind,2,t0,m,ids,tx,origin,n,b,out); break;
    case 1: lap3d_potential_block(kind,1,t0,m,ids,tx,origin,n,b,out); break;
    default: break;
    }
}

static inline __attribute__((always_inline)) void lap3d_block(int kind,int vectors,size_t t0,size_t m,
        const int64_t *ids,const double *tx,const double *origin,size_t n,const float64x2_t (*src)[6],double *out) {
    const int nout=kind<MID_DNN ? 3 : 6;
    float64x2_t x[4],y[4],z[4],sum[4][6];
    for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        // Targets ids(t) and ids(t+1), the last one twice.
        const double *a=tx+3*(ids[t]-1),*b=t+1<m ? tx+3*(ids[t+1]-1) : a;
        const float64x2_t p=vld1q_f64(a),q=vld1q_f64(b);
        x[v]=vsubq_f64(vzip1q_f64(p,q),vdupq_n_f64(origin[0]));
        y[v]=vsubq_f64(vzip2q_f64(p,q),vdupq_n_f64(origin[1]));
        z[v]=vsubq_f64(vld1q_lane_f64(b+2,vld1q_dup_f64(a+2),1),vdupq_n_f64(origin[2]));
        for(int k=0;k<6;k++)sum[v][k]=vdupq_n_f64(0);
    }
    for(size_t j=0;j<n;j++) {
        const float64x2_t *s=src[j],*nw=s+3;
        #pragma clang loop unroll(full)
        for(int v=0;v<vectors;v++) {
            float64x2_t *u=sum[v];
            const float64x2_t dx=vsubq_f64(x[v],s[0]),dy=vsubq_f64(y[v],s[1]),dz=vsubq_f64(z[v],s[2]);
            const float64x2_t r2=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,dx),dy,dy),dz,dz),r=vsqrtq_f64(r2);
            if(kind==MID_SN) {
                const float64x2_t w=vdivq_f64(nw[0],vmulq_f64(r2,r));
                u[0]=vfmaq_f64(u[0],w,dx); u[1]=vfmaq_f64(u[1],w,dy); u[2]=vfmaq_f64(u[2],w,dz);
                continue;
            }
            const float64x2_t dot=vfmaq_f64(vfmaq_f64(vmulq_f64(dx,nw[0]),dy,nw[1]),dz,nw[2]);
            // Powers of k/R^2, k=-3 for DN and -5/2 for DNN: the sums lack a power of k.
            const float64x2_t w2=vdivq_f64(vdupq_n_f64(kind==MID_DN ? -3 : -2.5),r2),w3=vmulq_f64(vmulq_f64(w2,w2),r);
            if(kind==MID_DN) {
                // 9 (n - 3 (n.d) d/R^2)/R^3
                const float64x2_t e=vmulq_f64(w2,dot);
                u[0]=vfmaq_f64(u[0],w3,vfmaq_f64(nw[0],e,dx));
                u[1]=vfmaq_f64(u[1],w3,vfmaq_f64(nw[1],e,dy));
                u[2]=vfmaq_f64(u[2],w3,vfmaq_f64(nw[2],e,dz));
                continue;
            }
            // 3/R^5 (5 (n.d) d d/R^2 - n d - d n - (n.d) I), of trace zero:
            // with a = n - 5/2 (n.d) d/R^2, -3 (a d + d a + (n.d) I)/R^5
            const float64x2_t w5=vmulq_f64(w3,w2),e=vmulq_f64(w2,dot);
            const float64x2_t X=vmulq_f64(w5,dx),Y=vmulq_f64(w5,dy),Z=vmulq_f64(w5,dz);
            const float64x2_t ax=vfmaq_f64(nw[0],e,dx),ay=vfmaq_f64(nw[1],e,dy),az=vfmaq_f64(nw[2],e,dz);
            u[0]=vfmaq_f64(u[0],ax,X);
            u[1]=vfmaq_f64(vfmaq_f64(u[1],ax,Y),ay,X);
            u[2]=vfmaq_f64(vfmaq_f64(u[2],ax,Z),az,X);
            u[3]=vfmaq_f64(u[3],ay,Y);
            u[4]=vfmaq_f64(vfmaq_f64(u[4],ay,Z),az,Y);
            u[5]=vfmaq_f64(u[5],w5,dot);
        }
    }
    for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        if(kind==MID_DN)for(int k=0;k<3;k++)sum[v][k]=vmulq_n_f64(sum[v][k],1.0/9);
        if(kind==MID_DNN) {
            const double c=3/(2.5*2.5*2.5);
            float64x2_t *u=sum[v];
            const float64x2_t d=vmulq_n_f64(u[5],c);
            u[0]=vfmaq_n_f64(d,u[0],2*c); u[3]=vfmaq_n_f64(d,u[3],2*c); u[5]=vnegq_f64(vaddq_f64(u[0],u[3]));
            u[1]=vmulq_n_f64(u[1],c); u[2]=vmulq_n_f64(u[2],c); u[4]=vmulq_n_f64(u[4],c);
        }
        // Both lanes hold the last target when it is repeated.
        double *a=out+nout*(ids[t]-1),*b=t+1<m ? out+nout*(ids[t+1]-1) : a;
        const float64x2_t *u=sum[v];
        #pragma clang loop unroll(full)
        for(int k=0;k+1<nout;k+=2) {
            vst1q_f64(a+k,vzip1q_f64(u[k],u[k+1]));
            vst1q_f64(b+k,vzip2q_f64(u[k],u[k+1]));
        }
        if(nout&1) {
            vst1q_lane_f64(a+nout-1,u[nout-1],0);
            vst1q_lane_f64(b+nout-1,u[nout-1],1);
        }
    }
}

static inline __attribute__((always_inline)) void lap3d_mid(int kind,int64_t im,const int64_t *ids,const double *tx,
        const double *origin,int64_t in,const double *sx,const double *sn,double *out) {
    if(im<=0)return;
    const size_t m=(size_t)im,n=in>0 ? (size_t)in : 0,most=kind==MID_DNN ? 2 : 4;
    size_t t0=0;
    float64x2_t src[n+1][6];            // position and normal or charge, in both lanes
    for(size_t j=0;j<n;j++) {
        for(int c=0;c<3;c++)src[j][c]=vdupq_n_f64(sx[3*j+c]);
        if(kind==MID_SN)src[j][3]=vdupq_n_f64(-sn[j]);
        else for(int c=0;c<3;c++)src[j][3+c]=vdupq_n_f64(sn[3*j+c]);
    }
    const float64x2_t (*b)[6]=(const float64x2_t (*)[6])src;
    for(;t0+2*most<=m;t0+=2*most)lap3d_block(kind,(int)most,t0,m,ids,tx,origin,n,b,out);
    switch((m-t0+1)/2) {
    case 4: lap3d_block(kind,4,t0,m,ids,tx,origin,n,b,out); break;
    case 3: lap3d_block(kind,3,t0,m,ids,tx,origin,n,b,out); break;
    case 2: lap3d_block(kind,2,t0,m,ids,tx,origin,n,b,out); break;
    case 1: lap3d_block(kind,1,t0,m,ids,tx,origin,n,b,out); break;
    default: break;
    }
}

/* sx(3,n) are the source positions minus origin, sn(3,n) the normals scaled
 * by weight, density and 1/(4 pi), q(n) the charges, weight times density
 * over 4 pi. The targets are the columns ids(m), from 1, of tx and of the
 * results. No target may sit on a source. The potentials take them packed,
 * dipole(:,j) = [s, |s|^2, -n/2, -s.n] and monopole(:,j) = [s, |s|^2, q, unused]. */
int lp4_lap3ddlp_direct(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,
        const double *dipole,double *ud) { lap3d_potential(MID_D,m,ids,tx,origin,n,dipole,ud); return 0; }
int lp4_lap3dslp_direct(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,
        const double *monopole,double *us) { lap3d_potential(MID_S,m,ids,tx,origin,n,monopole,us); return 0; }
/* Gradients at the targets, gs(3,:) and gd(3,:), and the Hessian hd(6,:) in
 * the order xx,xy,xz,yy,yz,zz. */
int lp4_lap3dslpn_direct(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,
        const double *sx,const double *q,double *gs) { lap3d_mid(MID_SN,m,ids,tx,origin,n,sx,q,gs); return 0; }
int lp4_lap3ddlpn_direct(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,
        const double *sx,const double *sn,double *gd) { lap3d_mid(MID_DN,m,ids,tx,origin,n,sx,sn,gd); return 0; }
int lp4_lap3ddlpnn_direct(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,
        const double *sx,const double *sn,double *hd) { lap3d_mid(MID_DNN,m,ids,tx,origin,n,sx,sn,hd); return 0; }
