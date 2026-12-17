#include <immintrin.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int pg16_use_avx2(void)
{
    const char *b=getenv("LP16_LAPLACE_BACKEND");
    return b && !strcmp(b,"avx2") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

#pragma GCC push_options
#pragma GCC target("avx2,fma")
typedef __m256d vec;

/* Four rows at a time. Independent column sums hide FMA latency. Match
 * the four-way bulk reduction of GNU Fortran's blocked MATMUL on this host.
 * The last column and short rows use eight partial sums. Rounding can
 * differ in a partial row at the intersection of these two tails.
 * Coordinate displacements and the two tangents share the same VR rows. */
static inline void interpolate_rows(int64_t m,int64_t i,int c,int cols,int width,
                                    const double *p,const double *src,double *geo)
{
    __m256i mask=_mm256_setr_epi64x(-1,-(i+1<m),-(i+2<m),-(i+3<m));
    vec sum[2][8]={0};
    for(int k=0;k<136;k+=width){
        for(int j=0;j<width;j++){
            vec w=_mm256_maskload_pd(p+(k+j)*m+i,mask);
            for(int q=0;q<cols;q++)
                sum[q][j]=_mm256_fmadd_pd(w,_mm256_set1_pd(src[136*(c+q)+k+j]),sum[q][j]);
        }
    }
    for(int q=0;q<cols;q++){
        for(int s=width/2;s;s/=2)for(int j=0;j<s;j++)sum[q][j]+=sum[q][j+s];
        _mm256_maskstore_pd(geo+(c+q)*m+i,mask,sum[q][0]);
    }
}

void pg16_interpolate_avx2(int rows,const double *p,const double *src,double *geo)
{
    int64_t i=0;
    for(;i+3<rows;i+=4){
        for(int c=0;c<8;c+=2)interpolate_rows(rows,i,c,2,4,p,src,geo);
        interpolate_rows(rows,i,8,1,8,p,src,geo);
    }
    if(i<rows)for(int c=0;c<9;c++)interpolate_rows(rows,i,c,1,8,p,src,geo);
}

static inline int inside(vec x,vec y,vec z,const double *center,double radius2)
{
    vec a=x-center[0], b=y-center[1], c=z-center[2];
    return _mm256_movemask_pd(_mm256_cmp_pd(a*a+b*b+c*c,_mm256_set1_pd(radius2),_CMP_LT_OQ));
}

/* One bit per target. Self takes precedence over candidate and level balls.
 * Count first, then scatter in increasing global ID order within each level.
 * The Fortran entry validates the bounds and offsets before dispatch. */
int pg16_classify_avx2(int n,const double *tx,int self0,int nself,const double *c,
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
#pragma GCC pop_options
