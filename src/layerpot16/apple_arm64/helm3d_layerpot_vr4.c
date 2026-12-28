#include <arm_neon.h>
#include <complex.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Helmholtz kernels of one patch of a short VR rule for e^(ikr)/(4 pi r) and
// complex k. With d=x-y, r=|d|, n the source normal and z=kr, as in
// helm3d_close.f90, each kernel is its Laplace kernel times a smooth factor
// plus a smooth remainder:
//   S_k      = S C      + i P/(4 pi)
//   D_k      = D F      + i (d.n) Q/(4 pi)
//   grad S_k = grad S F - i d Q/(4 pi)
//   grad D_k = grad D F + D K d + i (n Q + d (d.n) H)/(4 pi)
//   C=cos z, P=sin(z)/r, F=cos z+z sin z, Q=(sin z-z cos z)/r^3, K=k^2 cos z,
//   H=(k^2 sin(z)/r-3 Q)/r^2.
// All are entire in r^2, so a few low-degree polynomials in r^2 serve a patch.
// The direct sums take the Laplace kernels pointwise; the splits take rows of
// Laplace weights for the VR nodes, at any distance.
enum { HELM_S, HELM_D, HELM_SN, HELM_DN };
enum { NCHEB=32, NFACTOR=4, HEAD=8, TERMS=40 };
#define WAVES 12.0      // |k|r up to which the polynomials serve

// Factor i is a polynomial of degree D-LOWER[i]: the remainder's factors
// weigh less than the singular part's, by powers of |k|r, and converge faster.
static const int LOWER[NFACTOR]={0,1,1,2};
// The factors' tolerance against the singular part, by kind. The gradients'
// rules leave 6e-7 (SLPn) and 1e-5 (DLPn) of one pair, the potentials' 3e-8.
static const double TOL[4]={1e-9,1e-9,1e-7,1e-7};

#define INLINE static inline __attribute__((always_inline))
#define UNROLL _Pragma("clang loop unroll(full)")

// The factors in units of |k|: C or F, then P or Q, K and H over |k|, |k|^3,
// |k|^2 and |k|^5, at x=(|k|r)^2 for k=|k|e.
static void series(int kind,double _Complex e,double x,double _Complex *f) {
    const double _Complex z2=e*e*x;
    f[0]=f[1]=f[2]=f[3]=0;
    for(int p=TERMS;p>=0;--p) {
        // Horner's rule divides by the factorials as it goes.
        const double even=p ? -1/((2.*p-1)*(2.*p)) : 1,odd=p ? -1/((2.*p)*(2.*p+1)) : 1;
        const double a=2.*p+3,b=a+2;
        if(kind==HELM_S) { f[0]=(f[0]*z2+1)*even; f[1]=(f[1]*z2+1)*odd; continue; }
        f[0]=(f[0]*z2+(1-2.*p))*even;
        f[1]=(f[1]*z2+1/a)*odd;
        f[2]=(f[2]*z2+1)*even;
        f[3]=(f[3]*z2-1/(a*b))*odd;
    }
    f[1]*=kind==HELM_S ? e : e*e*e;
    f[2]*=e*e;
    f[3]*=e*e*e*e*e;
}

// The same without a bound on |k|r.
static void factors_at(int kind,double _Complex e,double x,double _Complex *f) {
    if(x<1) { series(kind,e,x,f); return; }
    const double r=sqrt(x);
    const double _Complex z=e*r,c=ccos(z),s=csin(z);
    if(kind==HELM_S) { f[0]=c; f[1]=s/r; return; }
    f[0]=c+z*s; f[1]=(s-z*c)/(r*x); f[2]=e*e*c; f[3]=(e*e*s/r-3*f[1])/x;
}

// c(0:7) = kind+1, k/|k|, the longest |k|r, the degree D or -1 without
// polynomials, 1/longest^2; then c(8:) the coefficients of (r/longest)^2p,
// (2,NFACTOR) for each p from 0. Kept while the longest |k|r of a call lies
// between half and all of theirs, so that most patches find theirs.
static void factors_r64(int kind,const double *zk,double longest,double *c) {
    const double size=hypot(zk[0],zk[1]),e0=size>0 ? zk[0]/size : 1,e1=size>0 ? zk[1]/size : 0;
    const double kr=size*longest,step=kr>WAVES ? kr : fmin(1.2*fmax(kr,1e-3),WAVES);
    if(c[0]==kind+1 && c[1]==e0 && c[2]==e1 && c[3]>=kr && c[3]<=2*step)return;
    const double _Complex e=e0+I*e1;
    c[0]=kind+1; c[1]=e0; c[2]=e1; c[3]=step; c[4]=-1; c[5]=1/(step*step);
    if(!(step<=WAVES))return;
    const double pi=acos(-1.);
    const int nf=kind==HELM_DN ? 4 : 2;
    // The two parts of a kernel grow as e^|Im z| and their sum may fall as e^-|Im z|.
    const double tol=fmax(TOL[kind]*exp(-2*fabs(e1)*step),1e-15);
    double _Complex f[NCHEB][4],a[NCHEB][4];
    for(int j=0;j<NCHEB;j++)series(kind,e,0.5*step*step*(1+cos(pi*(j+0.5)/NCHEB)),f[j]);
    // The remainder's factors against the singular part's F/r, F/r^3 or F/r^5.
    const double weight[4]={1,kind==HELM_S ? step : step*step*step,step*step,step*step*step*step*step};
    int degree=2;
    double most=0;
    for(int n=0;n<NCHEB;n++)for(int i=0;i<nf;i++) {
        a[n][i]=0;
        for(int j=0;j<NCHEB;j++)a[n][i]+=f[j][i]*cos(pi*n*(j+0.5)/NCHEB);
        a[n][i]*=(n ? 2. : 1.)/NCHEB;
        if(i==0)most=fmax(most,cabs(a[n][i]));
        if(cabs(a[n][i])*fmin(1,weight[i])>tol*most && n+LOWER[i]>degree)degree=n+LOWER[i];
    }
    if(degree>NCHEB-1)degree=NCHEB-1;
    // T_n(2u-1) in powers of u=(r/longest)^2.
    double t0[NCHEB+1]={0},t1[NCHEB+1]={0},t2[NCHEB+1];
    double *out=c+HEAD;
    memset(out,0,2*NFACTOR*NCHEB*sizeof *out);
    for(int n=0;n<=degree;n++) {
        for(int p=0;p<=n;p++)t2[p]=n==0 ? 1 : n==1 ? 3*p-1 : 4*(p ? t1[p-1] : 0)-2*t1[p]-t0[p];
        for(int p=0;p<=n;p++)for(int i=0;i<nf;i++)if(n<=degree-LOWER[i]) {
            out[2*(NFACTOR*p+i)]+=creal(a[n][i])*t2[p];
            out[2*(NFACTOR*p+i)+1]+=cimag(a[n][i])*t2[p];
        }
        memcpy(t0,t1,sizeof t0); memset(t1,0,sizeof t1); memcpy(t1,t2,(size_t)(n+1)*sizeof *t2);
    }
    c[4]=degree;
}

// The factors of one call: the coefficients times their powers of |k|.
typedef struct {
    int kind,real,degree;
    double size;
    double _Complex e;
    float64x2_t c[NCHEB][NFACTOR][2];   // real and imaginary parts, in both lanes
} phase;

// The longest |x-o| of the points x(3,n), or of the n points ids of x.
INLINE double farthest(size_t n,const int64_t *ids,const double *x,const double *o) {
    float64x2_t most=vdupq_n_f64(0),other=most;
    size_t i=0;
#define SQUARE(v) vfmaq_f64(vfmaq_f64(vmulq_f64(v[0],v[0]),v[1],v[1]),v[2],v[2])
    if(ids) {
        const float64x2_t oxy=vld1q_f64(o),oz=vdupq_n_f64(o[2]);
        for(;i+4<=n;i+=4) {
            const double *p[4];
            float64x2_t s[4];
            UNROLL for(int k=0;k<4;k++) {
                p[k]=x+3*(ids[i+k]-1);
                s[k]=vsubq_f64(vld1q_f64(p[k]),oxy);
                s[k]=vmulq_f64(s[k],s[k]);
            }
            const float64x2_t z=vsubq_f64(vld1q_lane_f64(p[1]+2,vld1q_dup_f64(p[0]+2),1),oz);
            const float64x2_t w=vsubq_f64(vld1q_lane_f64(p[3]+2,vld1q_dup_f64(p[2]+2),1),oz);
            most=vmaxq_f64(most,vfmaq_f64(vpaddq_f64(s[0],s[1]),z,z));
            other=vmaxq_f64(other,vfmaq_f64(vpaddq_f64(s[2],s[3]),w,w));
        }
    } else for(;i+4<=n;i+=4) {
        const float64x2x3_t a=vld3q_f64(x+3*i),b=vld3q_f64(x+3*i+6);
        float64x2_t d[3],e[3];
        UNROLL for(int k=0;k<3;k++) { d[k]=vsubq_f64(a.val[k],vdupq_n_f64(o[k])); e[k]=vsubq_f64(b.val[k],vdupq_n_f64(o[k])); }
        most=vmaxq_f64(most,SQUARE(d)); other=vmaxq_f64(other,SQUARE(e));
    }
    for(;i<n;i++) {
        const float64x2x3_t a=vld3q_dup_f64(x+3*(ids ? ids[i]-1 : (int64_t)i));
        float64x2_t d[3];
        UNROLL for(int k=0;k<3;k++)d[k]=vsubq_f64(a.val[k],vdupq_n_f64(o[k]));
        most=vmaxq_f64(most,SQUARE(d));
    }
#undef SQUARE
    return sqrt(vmaxvq_f64(vmaxq_f64(most,other)));
}

// The factors c, renewed for distances up to longest.
static void phase_setup(int kind,const double *zk,double longest,double *c,phase *q) {
    factors_r64(kind,zk,longest,c);
    const double k=hypot(zk[0],zk[1]),power[4]={1,kind==HELM_S ? k : k*k*k,k*k,k*k*k*k*k};
    q->kind=kind; q->size=k; q->e=c[1]+I*c[2]; q->real=c[2]==0; q->degree=(int)c[4];
    double scale=1;
    for(int p=0;p<=q->degree;p++,scale*=c[5]*k*k)for(int i=0;i<(kind==HELM_DN ? 4 : 2);i++) {
        q->c[p][i][0]=vdupq_n_f64(c[HEAD+2*(NFACTOR*p+i)]*power[i]*scale);
        q->c[p][i][1]=vdupq_n_f64(c[HEAD+2*(NFACTOR*p+i)+1]*power[i]*scale);
    }
}

typedef struct { float64x2_t re,im; } pair;

// The factors at nv vectors r2 of squared distances, by polynomials of the
// degree D known at compile time or, for D=-1, of q.
INLINE void phases(int kind,int real,int D,int nv,const phase *q,const float64x2_t *r2,pair f[][NFACTOR]) {
    const int nf=kind==HELM_DN ? 4 : 2;
    if(D<0 && q->degree<0) {
        const double k=q->size,power[4]={1,kind==HELM_S ? k : k*k*k,k*k,k*k*k*k*k};
        for(int v=0;v<nv;v++) {
            double _Complex a[4],b[4];
            factors_at(kind,q->e,k*k*vgetq_lane_f64(r2[v],0),a);
            factors_at(kind,q->e,k*k*vgetq_lane_f64(r2[v],1),b);
            for(int i=0;i<nf;i++) {
                f[v][i].re=(float64x2_t){power[i]*creal(a[i]),power[i]*creal(b[i])};
                f[v][i].im=(float64x2_t){power[i]*cimag(a[i]),power[i]*cimag(b[i])};
            }
        }
        return;
    }
#define HORNER(p) { \
        const float64x2_t re=q->c[p][i][0],im=q->c[p][i][1]; \
        UNROLL for(int v=0;v<nv;v++) { \
            f[v][i].re=vfmaq_f64(re,f[v][i].re,r2[v]); \
            if(!real)f[v][i].im=vfmaq_f64(im,f[v][i].im,r2[v]); \
        } \
    }
    UNROLL for(int i=0;i<nf;i++) {
        const int top=(D<0 ? q->degree : D)-LOWER[i];
        UNROLL for(int v=0;v<nv;v++) {
            f[v][i].re=q->c[top][i][0];
            f[v][i].im=real ? vdupq_n_f64(0) : q->c[top][i][1];
        }
        if(D<0)for(int p=top-1;p>=0;--p)HORNER(p)
        else UNROLL for(int p=top-1;p>=0;--p)HORNER(p)
    }
#undef HORNER
}

// f(kind,real,D,...) compiled for real k and the usual degrees; the others share D=-1.
#define BY_DEGREE(f,kind,...) \
    if(!q.real)f(kind,0,-1,__VA_ARGS__); \
    else switch(q.degree) { \
        case 2: f(kind,1,2,__VA_ARGS__); break; \
        case 3: f(kind,1,3,__VA_ARGS__); break; \
        case 4: f(kind,1,4,__VA_ARGS__); break; \
        case 5: f(kind,1,5,__VA_ARGS__); break; \
        default: f(kind,1,-1,__VA_ARGS__); \
    }

// a real times the factor f plus i b g, g the remainder's.
INLINE pair combine(int real,float64x2_t a,pair f,float64x2_t b,pair g) {
    if(real)return (pair){vmulq_f64(a,f.re),vmulq_f64(b,g.re)};
    return (pair){vfmsq_f64(vmulq_f64(a,f.re),b,g.im),vfmaq_f64(vmulq_f64(a,f.im),b,g.re)};
}
INLINE pair times(pair a,float64x2_t re,float64x2_t im) {
    return (pair){vfmsq_f64(vmulq_f64(a.re,re),a.im,im),vfmaq_f64(vmulq_f64(a.re,im),a.im,re)};
}
INLINE void add(pair *u,pair a,float64x2_t x) { u->re=vfmaq_f64(u->re,a.re,x); u->im=vfmaq_f64(u->im,a.im,x); }

// u plus the complex a+ib times the density c, for a real pair of values.
INLINE void accumulate(pair *u,float64x2_t a,float64x2_t b,float64x2x2_t c) {
    u->re=vfmsq_f64(vfmaq_f64(u->re,a,c.val[0]),b,c.val[1]);
    u->im=vfmaq_f64(vfmaq_f64(u->im,a,c.val[1]),b,c.val[0]);
}

// Eight targets, four for the gradients, share each source load; the last ones
// go in one block of whole vectors, which repeats the last target.
INLINE void helm3d_block(int kind,int real,int D,int vectors,const phase *q,size_t t0,size_t m,const int64_t *ids,
        const double *tx,const double *origin,size_t n,const float64x2_t (*src)[8],double *out) {
    const int nout=kind<=HELM_D ? 1 : 3;
    float64x2_t x[4],y[4],z[4];
    pair sum[4][3];
    UNROLL for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        // Targets ids(t) and ids(t+1), the last one twice.
        const double *a=tx+3*(ids[t]-1),*b=t+1<m ? tx+3*(ids[t+1]-1) : a;
        const float64x2_t p=vld1q_f64(a),w=vld1q_f64(b);
        x[v]=vsubq_f64(vzip1q_f64(p,w),vdupq_n_f64(origin[0]));
        y[v]=vsubq_f64(vzip2q_f64(p,w),vdupq_n_f64(origin[1]));
        z[v]=vsubq_f64(vld1q_lane_f64(b+2,vld1q_dup_f64(a+2),1),vdupq_n_f64(origin[2]));
        UNROLL for(int k=0;k<nout;k++)sum[v][k].re=sum[v][k].im=vdupq_n_f64(0);
    }
    for(size_t j=0;j<n;j++) {
        const float64x2_t *s=src[j],*nw=s+5;
        const float64x2x2_t c={{s[3],s[4]}};
        float64x2_t d[4][3],r2[4];
        pair f[4][NFACTOR];
        UNROLL for(int v=0;v<vectors;v++) {
            d[v][0]=vsubq_f64(x[v],s[0]); d[v][1]=vsubq_f64(y[v],s[1]); d[v][2]=vsubq_f64(z[v],s[2]);
            r2[v]=vfmaq_f64(vfmaq_f64(vmulq_f64(d[v][0],d[v][0]),d[v][1],d[v][1]),d[v][2],d[v][2]);
        }
        phases(kind,real,D,vectors,q,r2,f);
        UNROLL for(int v=0;v<vectors;v++) {
            const float64x2_t one=vdupq_n_f64(1),r=vsqrtq_f64(r2[v]);
            pair *u=sum[v];
            if(kind==HELM_S && real) {
                accumulate(u,vdivq_f64(f[v][0].re,r),f[v][1].re,c);
                continue;
            }
            if(kind==HELM_S) {
                const pair a=times(combine(real,vdivq_f64(one,r),f[v][0],one,f[v][1]),c.val[0],c.val[1]);
                u[0].re=vaddq_f64(u[0].re,a.re); u[0].im=vaddq_f64(u[0].im,a.im);
                continue;
            }
            const float64x2_t r3=vmulq_f64(r2[v],r);
            if(kind==HELM_SN) {
                const pair a=times(real ? (pair){vdivq_f64(f[v][0].re,r3),f[v][1].re} :
                    combine(real,vdivq_f64(one,r3),f[v][0],one,f[v][1]),c.val[0],c.val[1]);
                UNROLL for(int k=0;k<3;k++) {
                    u[k].re=vfmaq_f64(u[k].re,a.re,d[v][k]); u[k].im=vfmaq_f64(u[k].im,a.im,d[v][k]);
                }
                continue;
            }
            const float64x2_t dot=vfmaq_f64(vfmaq_f64(vmulq_f64(d[v][0],nw[0]),d[v][1],nw[1]),d[v][2],nw[2]);
            if(kind==HELM_D && real) {
                accumulate(u,vdivq_f64(vmulq_f64(dot,f[v][0].re),r3),vmulq_f64(dot,f[v][1].re),c);
                continue;
            }
            if(kind==HELM_D) {
                const pair a=times(combine(real,vdivq_f64(dot,r3),f[v][0],dot,f[v][1]),c.val[0],c.val[1]);
                u[0].re=vaddq_f64(u[0].re,a.re); u[0].im=vaddq_f64(u[0].im,a.im);
                continue;
            }
            // n (F/r^3 + iQ) + d (d.n) (-3 F/r^5 + K/r^3 + iH)
            const float64x2_t g2=vdivq_f64(one,r2[v]),g=vmulq_f64(vmulq_f64(r,g2),g2),g5=vmulq_n_f64(g2,3);
            pair k2=f[v][2];
            k2.re=vfmsq_f64(k2.re,g5,f[v][0].re);
            if(!real)k2.im=vfmsq_f64(k2.im,g5,f[v][0].im);
            const pair a=times(combine(real,g,f[v][0],one,f[v][1]),c.val[0],c.val[1]);
            const pair b=times(combine(real,vmulq_f64(g,dot),k2,dot,f[v][3]),c.val[0],c.val[1]);
            UNROLL for(int k=0;k<3;k++) { add(u+k,a,nw[k]); add(u+k,b,d[v][k]); }
        }
    }
    UNROLL for(int v=0;v<vectors;v++) {
        const size_t t=t0+2*v;
        // Both lanes hold the last target when it is repeated.
        double *a=out+2*nout*(ids[t]-1),*b=t+1<m ? out+2*nout*(ids[t+1]-1) : a;
        UNROLL for(int k=0;k<nout;k++) {
            vst1q_f64(a+2*k,vtrn1q_f64(sum[v][k].re,sum[v][k].im));
            vst1q_f64(b+2*k,vtrn2q_f64(sum[v][k].re,sum[v][k].im));
        }
    }
}

INLINE void helm3d_mid(int kind,int real,int D,const phase *q,size_t m,const int64_t *ids,const double *tx,const double *origin,
        size_t n,const double *sx,const double *sn,const double *rho,double *out) {
    const size_t most=kind<=HELM_D ? 4 : 2;
    size_t t0=0;
    float64x2_t src[n+1][8];            // position, density and normal, in both lanes
    for(size_t j=0;j<n;j++) {
        for(int k=0;k<3;k++)src[j][k]=vdupq_n_f64(sx[3*j+k]);
        for(int k=0;k<2;k++)src[j][3+k]=vdupq_n_f64(kind==HELM_SN ? -rho[2*j+k] : rho[2*j+k]);
        if(kind==HELM_D || kind==HELM_DN)for(int k=0;k<3;k++)src[j][5+k]=vdupq_n_f64(sn[3*j+k]);
    }
    const float64x2_t (*b)[8]=(const float64x2_t (*)[8])src;
    for(;t0+2*most<=m;t0+=2*most)helm3d_block(kind,real,D,(int)most,q,t0,m,ids,tx,origin,n,b,out);
    for(;t0<m;t0+=2)helm3d_block(kind,real,D,1,q,t0,m,ids,tx,origin,n,b,out);
}

#define DIRECT(name,kind) \
int name(int64_t m,const int64_t *ids,const double *tx,const double *origin,int64_t n,const double *sx, \
        const double *sn,const double *rho,const double *zk,double *factors,double *out) { \
    phase q; \
    const double zero[3]={0}; \
    if(m<=0)return 0; \
    phase_setup(kind,zk,farthest((size_t)m,ids,tx,origin)+farthest((size_t)n,0,sx,zero),factors,&q); \
    BY_DEGREE(helm3d_mid,kind,&q,(size_t)m,ids,tx,origin,(size_t)n,sx,sn,rho,out) \
    return 0; \
}
/* sx(3,n) are the source positions minus origin and sn(3,n) the normals scaled
 * by weight and 1/(4 pi); rho(n) the density, complex, for the SLP and SLPn
 * times weight and 1/(4 pi). The targets are the columns ids(m), from 1, of
 * tx and of the complex results out(:) or, for the gradients, out(3,:). No
 * target may sit on a source. */
DIRECT(lp4_helm3dslp_direct,HELM_S)
DIRECT(lp4_helm3ddlp_direct,HELM_D)
DIRECT(lp4_helm3dslpn_direct,HELM_SN)
DIRECT(lp4_helm3ddlpn_direct,HELM_DN)

// One target and the n sources, two per vector: its Laplace rows lap(nout,n)
// and for the DLPn lapd(n), without the factor 1/(4 pi).
INLINE void split_target(int kind,int real,int D,const phase *q,size_t n,const double *x,const double *sx,const double *sn,
        const double *sw,const double *lap,const double *lapd,const double *sigma,double *out) {
    const int nout=kind<=HELM_D ? 1 : 3,normal=kind==HELM_D || kind==HELM_DN;
    pair u[3];
    UNROLL for(int k=0;k<nout;k++)u[k].re=u[k].im=vdupq_n_f64(0);
    for(size_t j=0;j<n;j+=2) {
        const float64x2x3_t s=vld3q_f64(sx+3*j);
        const float64x2x2_t c=vld2q_f64(sigma+2*j);
        const float64x2_t w=vld1q_f64(sw+j);
        float64x2_t d[3],r2,dot=w,l[3];
        float64x2x3_t nv={{w,w,w}};
        pair f[1][NFACTOR];
        UNROLL for(int k=0;k<3;k++)d[k]=vsubq_f64(vdupq_n_f64(x[k]),s.val[k]);
        r2=vfmaq_f64(vfmaq_f64(vmulq_f64(d[0],d[0]),d[1],d[1]),d[2],d[2]);
        phases(kind,real,D,1,q,&r2,f);
        if(normal) {
            nv=vld3q_f64(sn+3*j);
            dot=vmulq_f64(w,vfmaq_f64(vfmaq_f64(vmulq_f64(d[0],nv.val[0]),d[1],nv.val[1]),d[2],nv.val[2]));
        }
        if(nout==1)l[0]=vld1q_f64(lap+j);
        else { const float64x2x3_t a=vld3q_f64(lap+3*j); l[0]=a.val[0]; l[1]=a.val[1]; l[2]=a.val[2]; }
        const pair fs=times(f[0][0],c.val[0],c.val[1]);
        // i times the remainder's factors times the density
        const pair g={vnegq_f64(f[0][1].im),f[0][1].re};
        const pair gs=times(real ? (pair){vdupq_n_f64(0),f[0][1].re} : g,c.val[0],c.val[1]);
        if(nout==1) { add(u,fs,l[0]); add(u,gs,dot); continue; }
        if(kind==HELM_SN) {
            UNROLL for(int k=0;k<3;k++) { add(u+k,fs,l[k]); add(u+k,gs,vnegq_f64(vmulq_f64(w,d[k]))); }
            continue;
        }
        const pair h=times(combine(real,vld1q_f64(lapd+j),f[0][2],dot,f[0][3]),c.val[0],c.val[1]);
        UNROLL for(int k=0;k<3;k++) { add(u+k,fs,l[k]); add(u+k,gs,vmulq_f64(w,nv.val[k])); add(u+k,h,d[k]); }
    }
    UNROLL for(int k=0;k<nout;k++) { out[2*k]=vaddvq_f64(u[k].re); out[2*k+1]=vaddvq_f64(u[k].im); }
}

INLINE void split_apply(int kind,int real,int D,const phase *q,size_t m,const double *tx,size_t n,const double *sx,
        const double *sn,const double *sw,const double *lap,const double *lapd,const double *sigma,double *out) {
    const size_t nout=kind<=HELM_D ? 1 : 3;
    for(size_t t=0;t<m;t++)split_target(kind,real,D,q,n,tx+3*t,sx,sn,sw,lap+nout*n*t,lapd+n*t,sigma,out+2*nout*t);
}

#define SPLIT_APPLY(name,kind) \
int name(int64_t m,const double *tx,int64_t n,const double *sx,const double *sn,const double *sw,const double *zk, \
        double *factors,const double *lap,const double *lapd,const double *sigma,double *out) { \
    phase q; \
    if(m<=0)return 0; \
    phase_setup(kind,zk,farthest((size_t)m,0,tx,sx)+farthest((size_t)n,0,sx,sx),factors,&q); \
    BY_DEGREE(split_apply,kind,&q,(size_t)m,tx,(size_t)n,sx,sn,sw,lap,lapd,sigma,out) \
    return 0; \
}
/* The layer potentials times 4 pi at tx(3,m) of the density sigma(n), n even,
 * from Laplace rows lap(nout,n,m) times 4 pi and for the DLPn those of the
 * DLP, lapd(n,m): nodes sx, unit normals sn and weights sw. */
SPLIT_APPLY(lp4_helm3dslp_split_apply,HELM_S)
SPLIT_APPLY(lp4_helm3ddlp_split_apply,HELM_D)
SPLIT_APPLY(lp4_helm3dslpn_split_apply,HELM_SN)
SPLIT_APPLY(lp4_helm3ddlpn_split_apply,HELM_DN)

// One source and 2*vectors targets, the entries of one column.
INLINE void split_block(int kind,int real,int D,int vectors,const phase *q,const double *tx,const double *s,const double *n,
        double w,const double *lap,double *out) {
    const int nout=kind<=HELM_D ? 1 : 3,normal=kind==HELM_D || kind==HELM_DN;
    float64x2_t d[4][3],r2[4];
    pair f[4][NFACTOR];
    UNROLL for(int v=0;v<vectors;v++) {
        const float64x2x3_t t=vld3q_f64(tx+6*v);
        UNROLL for(int k=0;k<3;k++)d[v][k]=vsubq_f64(t.val[k],vdupq_n_f64(s[k]));
        r2[v]=vfmaq_f64(vfmaq_f64(vmulq_f64(d[v][0],d[v][0]),d[v][1],d[v][1]),d[v][2],d[v][2]);
    }
    phases(kind,real,D,vectors,q,r2,f);
    UNROLL for(int v=0;v<vectors;v++) {
        const float64x2_t wv=vdupq_n_f64(w);
        float64x2_t dot=wv,l[3];
        if(normal)dot=vmulq_n_f64(vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(d[v][0],n[0]),d[v][1],n[1]),d[v][2],n[2]),w);
        if(nout==1) {
            const pair a=combine(real,vld1q_f64(lap+2*v),f[v][0],dot,f[v][1]);
            vst2q_f64(out+4*v,((float64x2x2_t){{a.re,a.im}}));
            continue;
        }
        pair h={vdupq_n_f64(0),vdupq_n_f64(0)};
        if(kind==HELM_DN) {
            const float64x2x4_t a=vld4q_f64(lap+8*v);
            UNROLL for(int k=0;k<3;k++)l[k]=a.val[k];
            h=combine(real,a.val[3],f[v][2],dot,f[v][3]);
        } else {
            const float64x2x3_t a=vld3q_f64(lap+6*v);
            UNROLL for(int k=0;k<3;k++)l[k]=a.val[k];
        }
        UNROLL for(int k=0;k<3;k++) {
            pair b=combine(real,l[k],f[v][0],kind==HELM_DN ? vdupq_n_f64(w*n[k]) : vnegq_f64(vmulq_f64(wv,d[v][k])),f[v][1]);
            if(kind==HELM_DN)add(&b,h,d[v][k]);
            vst1q_f64(out+12*v+2*k,vtrn1q_f64(b.re,b.im));
            vst1q_f64(out+12*v+6+2*k,vtrn2q_f64(b.re,b.im));
        }
    }
}

INLINE void split_matrix(int kind,int real,int D,const phase *q,size_t m,const double *tx,size_t n,const double *sx,
        const double *sn,const double *sw,const double *lap,double *out) {
    const size_t nout=kind<=HELM_D ? 1 : 3,nlap=kind==HELM_DN ? 4 : nout,most=kind<=HELM_D ? 4 : 2;
    for(size_t j=0;j<n;j++) {
        const double w=sw[j]*0.079577471545947667884,*l=lap+nlap*m*j;
        double *o=out+2*nout*m*j;
        size_t t=0;
        for(;t+2*most<=m;t+=2*most)split_block(kind,real,D,(int)most,q,tx+3*t,sx+3*j,sn+3*j,w,l+nlap*t,o+2*nout*t);
        for(;t+2<=m;t+=2)split_block(kind,real,D,1,q,tx+3*t,sx+3*j,sn+3*j,w,l+nlap*t,o+2*nout*t);
        if(t<m) {
            double x[6],a[8],c[12];
            for(size_t i=0;i<2;i++) { memcpy(x+3*i,tx+3*t,3*sizeof *x); memcpy(a+nlap*i,l+nlap*t,nlap*sizeof *a); }
            split_block(kind,real,D,1,q,x,sx+3*j,sn+3*j,w,a,c);
            memcpy(o+2*nout*t,c,2*nout*sizeof *c);
        }
    }
}

#define SPLIT(name,kind) \
int name(int64_t m,const double *tx,int64_t n,const double *sx,const double *sn,const double *sw,const double *zk, \
        double *factors,const double *lap,double *out) { \
    phase q; \
    if(m<=0)return 0; \
    phase_setup(kind,zk,farthest((size_t)m,0,tx,sx)+farthest((size_t)n,0,sx,sx),factors,&q); \
    BY_DEGREE(split_matrix,kind,&q,(size_t)m,tx,(size_t)n,sx,sn,sw,lap,out) \
    return 0; \
}
/* The Helmholtz matrix out(nout*m,n), complex, from the Laplace one,
 * lap(nout*m,n), for the DLPn lap(4*m,n) with the DLP after x, y and z. */
SPLIT(lp4_helm3dslp_split,HELM_S)
SPLIT(lp4_helm3ddlp_split,HELM_D)
SPLIT(lp4_helm3dslpn_split,HELM_SN)
SPLIT(lp4_helm3ddlpn_split,HELM_DN)

// The kernel between 2*vectors targets and one source: the weight w, for the
// SLPn negative, or the weighted normal n, 1/(4 pi) included.
INLINE void matrix_block(int kind,int real,int D,int vectors,const phase *q,const double *tx,const double *s,const double *n,
        double w,pair u[4][3]) {
    float64x2_t d[4][3],r2[4];
    pair f[4][NFACTOR];
    UNROLL for(int v=0;v<vectors;v++) {
        const float64x2x3_t t=vld3q_f64(tx+6*v);
        UNROLL for(int k=0;k<3;k++)d[v][k]=vsubq_f64(t.val[k],vdupq_n_f64(s[k]));
        r2[v]=vfmaq_f64(vfmaq_f64(vmulq_f64(d[v][0],d[v][0]),d[v][1],d[v][1]),d[v][2],d[v][2]);
    }
    phases(kind,real,D,vectors,q,r2,f);
    UNROLL for(int v=0;v<vectors;v++) {
        const float64x2_t wv=vdupq_n_f64(w),r=vsqrtq_f64(r2[v]);
        if(kind==HELM_S) { u[v][0]=combine(real,vdivq_f64(wv,r),f[v][0],wv,f[v][1]); continue; }
        if(kind==HELM_SN) {
            const pair a=combine(real,vdivq_f64(wv,vmulq_f64(r2[v],r)),f[v][0],wv,f[v][1]);
            UNROLL for(int k=0;k<3;k++)u[v][k]=(pair){vmulq_f64(a.re,d[v][k]),vmulq_f64(a.im,d[v][k])};
            continue;
        }
        const float64x2_t dot=vfmaq_n_f64(vfmaq_n_f64(vmulq_n_f64(d[v][0],n[0]),d[v][1],n[1]),d[v][2],n[2]);
        if(kind==HELM_D) { u[v][0]=combine(real,vdivq_f64(dot,vmulq_f64(r2[v],r)),f[v][0],dot,f[v][1]); continue; }
        // n (F/r^3 + iQ) + d (d.n) (-3 F/r^5 + K/r^3 + iH), as in helm3d_block
        const float64x2_t one=vdupq_n_f64(1),g2=vdivq_f64(one,r2[v]),g=vmulq_f64(vmulq_f64(r,g2),g2),g5=vmulq_n_f64(g2,3);
        pair k2=f[v][2];
        k2.re=vfmsq_f64(k2.re,g5,f[v][0].re);
        if(!real)k2.im=vfmsq_f64(k2.im,g5,f[v][0].im);
        const pair a=combine(real,g,f[v][0],one,f[v][1]),b=combine(real,vmulq_f64(g,dot),k2,dot,f[v][3]);
        UNROLL for(int k=0;k<3;k++) {
            u[v][k].re=vfmaq_f64(vmulq_n_f64(a.re,n[k]),b.re,d[v][k]);
            u[v][k].im=vfmaq_f64(vmulq_n_f64(a.im,n[k]),b.im,d[v][k]);
        }
    }
}

INLINE void matrix_pair(int kind,int real,int D,int vectors,const phase *q,const double *tx,const double *sx,const double *sn,
        const double *sw,int a,int b,double *even,double *odd) {
    const int nout=kind<=HELM_D ? 1 : 3,normal=kind==HELM_D || kind==HELM_DN;
    const double c=0.079577471545947667884,pi4=kind==HELM_SN ? -c : c;
    pair u[4][3],p[4][3];
    double n[3]={0},w=0;
    if(normal)for(int k=0;k<3;k++)n[k]=pi4*sn[3*a+k]; else w=pi4*sw[a];
    matrix_block(kind,real,D,vectors,q,tx,sx+3*a,n,w,u);
    if(odd) {
        if(normal)for(int k=0;k<3;k++)n[k]=pi4*sn[3*b+k]; else w=pi4*sw[b];
        matrix_block(kind,real,D,vectors,q,tx,sx+3*b,n,w,p);
    }
    UNROLL for(int v=0;v<vectors;v++) UNROLL for(int k=0;k<nout;k++) {
        pair e=u[v][k];
        if(odd) {
            const pair o={vsubq_f64(e.re,p[v][k].re),vsubq_f64(e.im,p[v][k].im)};
            e.re=vaddq_f64(e.re,p[v][k].re); e.im=vaddq_f64(e.im,p[v][k].im);
            vst1q_f64(odd+4*nout*v+2*k,vtrn1q_f64(o.re,o.im));
            vst1q_f64(odd+4*nout*v+2*nout+2*k,vtrn2q_f64(o.re,o.im));
        }
        vst1q_f64(even+4*nout*v+2*k,vtrn1q_f64(e.re,e.im));
        vst1q_f64(even+4*nout*v+2*nout+2*k,vtrn2q_f64(e.re,e.im));
    }
}

INLINE void paired_matrix(int kind,int real,int D,const phase *q,size_t m,const double *tx,const double *sx,const double *sn,
        const double *sw,const int *pair_a,const int *pair_b,int neven,int nodd,double *K) {
    const size_t nout=kind<=HELM_D ? 1 : 3,rows=2*nout,most=kind==HELM_DN ? 2 : 4;
    double x[6];
    if(m&1)for(int i=0;i<2;i++)memcpy(x+3*i,tx+3*(m-1),3*sizeof *x);
    for(int j=0;j<neven;j++) {
        const int a=pair_a[j]-1,b=pair_b[j]-1;
        double *even=K+rows*m*j,*odd=j<nodd ? K+rows*m*(neven+j) : NULL,e[12],o[12];
        size_t t=0;
        for(;t+2*most<=m;t+=2*most)matrix_pair(kind,real,D,(int)most,q,tx+3*t,sx,sn,sw,a,b,even+rows*t,odd ? odd+rows*t : NULL);
        for(;t+2<=m;t+=2)matrix_pair(kind,real,D,1,q,tx+3*t,sx,sn,sw,a,b,even+rows*t,odd ? odd+rows*t : NULL);
        if(t<m) {
            matrix_pair(kind,real,D,1,q,x,sx,sn,sw,a,b,e,odd ? o : NULL);
            memcpy(even+rows*t,e,rows*sizeof *e);
            if(odd)memcpy(odd+rows*t,o,rows*sizeof *o);
        }
    }
}

#define PAIRED(name,kind) \
int name(int64_t m,const double *tx,int64_t n,const double *sx,const double *sn,const double *sw,const double *zk, \
        double *factors,const int *pair_a,const int *pair_b,int neven,int nodd,double *K) { \
    phase q; \
    const double zero[3]={0}; \
    if(m<=0)return 0; \
    phase_setup(kind,zk,farthest((size_t)m,0,tx,zero)+farthest((size_t)n,0,sx,zero),factors,&q); \
    BY_DEGREE(paired_matrix,kind,&q,(size_t)m,tx,sx,sn,sw,pair_a,pair_b,neven,nodd,K) \
    return 0; \
}
/* The columns of lp16_helm3d*_paired_matrix_r64, sums and differences of the
 * sources pair_a and pair_b, with the direct sums' factors: sn(3,n) the
 * weighted normals of the DLP and DLPn, sw(n) the weights of the others. */
PAIRED(lp4_helm3dslp_paired_matrix,HELM_S)
PAIRED(lp4_helm3ddlp_paired_matrix,HELM_D)
PAIRED(lp4_helm3dslpn_paired_matrix,HELM_SN)
PAIRED(lp4_helm3ddlpn_paired_matrix,HELM_DN)
