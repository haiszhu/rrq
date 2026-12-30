/* Order 16 on x86-64 with AVX2 and FMA. orders/vr16.f90 describes the arguments. The build selects this file, and there
 * is no check at run time. */
#pragma GCC target("avx2,fma")
#include <immintrin.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef __m256d vec;

/* Four rows at a time. Independent column sums hide FMA latency. Match
 * the four-way bulk reduction of GNU Fortran's blocked MATMUL on this host.
 * The last column and short rows use eight partial sums. Rounding can
 * differ in a partial row at the intersection of these two tails.
 * Coordinate displacements and the two tangents share the same VR rows. */
static inline void interpolate_rows(int64_t m,int64_t i,int c,int cols,int width,int nv,
                                    const double *p,int64_t ldp,const double *src,double *geo,int64_t ldg)
{
    __m256i mask=_mm256_setr_epi64x(-1,-(i+1<m),-(i+2<m),-(i+3<m));
    vec sum[2][8]={0};
    for(int k=0;k<nv;k+=width){
        for(int j=0;j<width;j++){
            vec w=_mm256_maskload_pd(p+(k+j)*ldp+i,mask);
            for(int q=0;q<cols;q++)
                sum[q][j]=_mm256_fmadd_pd(w,_mm256_set1_pd(src[nv*(c+q)+k+j]),sum[q][j]);
        }
    }
    for(int q=0;q<cols;q++){
        for(int s=width/2;s;s/=2)for(int j=0;j<s;j++)sum[q][j]+=sum[q][j+s];
        _mm256_maskstore_pd(geo+(c+q)*ldg+i,mask,sum[q][0]);
    }
}

/* geo(ldg,9) = p(ldp,nv) src(nv,9), the first m rows. */
void pg16_upsample_r64(int m,int nv,const double *p,int ldp,const double *src,double *geo,int ldg)
{
    int64_t i=0;
    for(;i+3<m;i+=4){
        for(int c=0;c<8;c+=2)interpolate_rows(m,i,c,2,4,nv,p,ldp,src,geo,ldg);
        interpolate_rows(m,i,8,1,8,nv,p,ldp,src,geo,ldg);
    }
    if(i<m)for(int c=0;c<9;c++)interpolate_rows(m,i,c,1,8,nv,p,ldp,src,geo,ldg);
}

static inline int inside(vec x,vec y,vec z,const double *center,double radius2)
{
    vec a=x-center[0], b=y-center[1], c=z-center[2];
    return _mm256_movemask_pd(_mm256_cmp_pd(a*a+b*b+c*c,_mm256_set1_pd(radius2),_CMP_LT_OQ));
}

/* One bit per target. Self takes precedence over candidate and level balls.
 * Count first, then scatter in increasing global ID order within each level.
 * The caller has checked the bounds and offsets. */
static int classify(int n,const double *tx,int self0,int nself,const double *c,
                    double r2,const int *limits,const double *centers,const double *radii2,
                    int *counts,int *ids,int width,const double *balls)
{
    const int self_end=self0+nself;
    const double radius=sqrt(r2);
    memset(counts,0,6*sizeof(*counts));
    for(int pass=0;pass<2;pass++){
        int cursor[6]={0};
        for(int l=1;l<6;l++)cursor[l]=cursor[l-1]+counts[l-1];
        for(int64_t a=0,g=0;a<n;a+=width,g++){
            const int64_t end=a+width<n?a+width:n;
            if(balls && (!nself || end<=self0 || a>=self_end)){
                const double *ball=balls+4*g;
                double x=ball[0]-c[0],y=ball[1]-c[1],z=ball[2]-c[2],r=radius+ball[3];
                if(x*x+y*y+z*z>r*r*(1+1e-14))continue;
            }
            for(int64_t i=a;i<end;i+=4){
                int size=end-i<4?(int)(end-i):4, self=0;
                vec t[3];
                for(int l=0;l<size;l++)if(i+l>=self0 && i+l<self_end)self|=1<<l;
                for(int k=0;k<3;k++){
                    const double *v=tx+3*i+k;
                    t[k]=_mm256_setr_pd(v[0],v[size>1?3:0],v[size>2?6:0],v[size>3?9:0]);
                }
                if(!pass){
                    vec sign=_mm256_set1_pd(-0.0),max=_mm256_set1_pd(DBL_MAX);
                    for(int k=0;k<3;k++)
                        if(_mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd(sign,t[k]),max,_CMP_LE_OQ))!=15)return 1;
                }
                int active=inside(t[0],t[1],t[2],c,r2)&((1<<size)-1)&~self;
                if(!(active|self))continue;
                int masks[6]={0,0,0,0,0,self};
                for(int l=0;l<4 && active;l++){
                    int hits=0;
                    for(int64_t k=limits[l];k<limits[l+1] && (hits&active)!=active;k++)
                        hits|=inside(t[0],t[1],t[2],centers+3*k,radii2[k]);
                    masks[l]=active&~hits;
                    active&=hits;
                }
                masks[4]=active;
                for(int l=0;l<6;l++){
                    if(!pass) counts[l]+=__builtin_popcount(masks[l]);
                    else for(int bits=masks[l];bits;bits&=bits-1)
                        ids[cursor[l]++]=(int)i+__builtin_ctz(bits);
                }
            }
        }
    }
    return 0;
}
void pg16_route_grouped_r64(int n,const double *tx,int self0,int nself,const double *c,
                       double r2,const int *limits,const double *centers,const double *radii2,
                       int *counts,int *ids,int *info,int width,const double *balls)
{
    *info=classify(n,tx,self0,nself,c,r2,limits,centers,radii2,counts,ids,width,balls);
}

/* c(ldc,cols) = a(lda,k) b, 12 rows at a time and 3 or 4 columns. b(j,q) is b[j*down+q*across]. m is a multiple of 12. */
static inline __attribute__((always_inline))
void block(int cols,int k,const double *a,int lda,const double *b,int down,int across,double *c,int ldc)
{
    vec s[4][3]={0};
    for(int j=0;j<k;j++,a+=lda,b+=down){
        const vec a0=_mm256_loadu_pd(a),a1=_mm256_loadu_pd(a+4),a2=_mm256_loadu_pd(a+8);
        #pragma GCC unroll 4
        for(int q=0;q<cols;q++){
            const vec t=_mm256_broadcast_sd(b+q*across);
            s[q][0]=_mm256_fmadd_pd(a0,t,s[q][0]);
            s[q][1]=_mm256_fmadd_pd(a1,t,s[q][1]);
            s[q][2]=_mm256_fmadd_pd(a2,t,s[q][2]);
        }
    }
    #pragma GCC unroll 4
    for(int q=0;q<cols;q++)
        for(int i=0;i<3;i++)_mm256_storeu_pd(c+q*ldc+4*i,s[q][i]);
}

static void product(int m,int cols,int k,const double *a,int lda,const double *b,int down,int across,double *c,int ldc)
{
    for(int i=0;i<m;i+=12)
        for(int q=0,w;q<cols;q+=w){
            w=(cols-q)%3?4:3;
            if(w==4)block(4,k,a+i,lda,b+q*across,down,across,c+i+(int64_t)q*ldc,ldc);
            else block(3,k,a+i,lda,b+q*across,down,across,c+i+(int64_t)q*ldc,ldc);
        }
}

/* L1 has 210 nodes and computes 216: in p the rows of L2-2 follow. L2-2 comes from L2-1 by one 24 x 16 matrix in both directions of
 * a rectangle, which is exact for these polynomials. */
int pg16_interpolate_r64(const int *made,int nin,const double *p,int ldp,const int *row,const double *half,
                                const double *weight,const double *sx,const double *normal,const double *sigma,
                                const int *first,double *x,double *nx,double *rho)
{
    enum { NV=136,G=16,H=24 };
    static const int size[3]={210,3*G*G,3*H*H},room[3]={216,3*G*G,3*H*H};
    const int nf=6+nin;
    double src[NV*9],coarse[3*G*G*9],fine[3*H*H*9],rows[H*G*3*9];
    for(int i=0;i<NV;i++){
        for(int c=0;c<3;c++){
            src[i+NV*c]=sx[3*i+c]-sx[c];
            src[i+NV*(3+c)]=normal[3*i+c];
        }
        for(int k=0;k<nin;k++)src[i+NV*(6+k)]=sigma[nin*i+k];
    }
    for(int l=0;l<3;l++){
        const int n=size[l],ld=room[l];
        double *restrict f=l==1?coarse:fine;
        if(l<2 && (made[l] || (l==1 && made[2])))product(ld,nf,NV,p+row[l],ldp,src,1,NV,f,ld);
        if(!made[l])continue;
        if(l==2){
            product(H,G*3*nf,G,half,H,coarse,1,G,rows,H);
            for(int i=0;i<3*nf;i++)product(H,H,G,rows+H*G*i,H,half,H,1,f+H*H*i,H);
        }
        const double *restrict w=weight+row[l];
        double *restrict y=x+3*first[l],*restrict a=nx+3*first[l],*restrict r=rho+nin*first[l];
        for(int i=0;i<n;i++)for(int c=0;c<3;c++){
            y[3*i+c]=sx[c]+f[i+c*ld];
            a[3*i+c]=w[i]*f[i+(3+c)*ld];
        }
        for(int i=0;i<n;i++)for(int k=0;k<nin;k++)r[nin*i+k]=f[i+(6+k)*ld];
    }
    return 0;
}

#include "../orders/vr16_autogen.h"
#include "classify.h"

int pg16_classify_r64(const double *uv, int ikernel, int m, const double *edge_mid, const double *sx, const double *tx,
                             const double *v, int32_t *group)
{
    return classify_levels(16, LIMIT[ikernel - 1], BALLS[ikernel - 1], ON_SURFACE, UNEVEN, uv, m, edge_mid, sx, tx, v, group);
}
