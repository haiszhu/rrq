// Step 3 at orders 8 and 4: the sums over the finer nodes. The formulas of the kernels are in layerpot_vr8.cuh.
#include "patchgeom16/linux_cuda/launch.cuh"

namespace lp8 {
namespace {
constexpr int levels=pg8::levels;                      // the rules, at order 4 as many

// A block takes one patch, rule by rule: the rule's nodes to shared memory, then the sum for each target of the rule.
// x is step 1's and group step 2's. pot gets zeros for the near targets.
template<int kernel,class Group> __global__ void direct_kernel(const long long *start,const double *tx,const double *tnx,const unsigned *group,
    const float *x,const Group *g,Complex<float> k,float *pot)
{
    constexpr int size=rrq8::node_size(kernel),geo=rrq8::geometry(kernel),out=outputs(kernel)*parts(kernel);
    __shared__ float nodes[Group::largest][size];
    __shared__ long long off[levels+1];
    const size_t p=blockIdx.x;
    const int me=threadIdx.x;
    const long long a=start[p],b=start[p+1];
    const double *center=g->frame(p).center;
    if(me<=levels) off[me]=rrq8::first_of(group,a,b,me);
    __syncthreads();
    for(int l=0;l<levels;++l) {
        int first;
        const int ns=g->template rule<kernel>(l,first);
        if(off[l]<off[l+1]) {
            for(int i=me;i<ns*size;i+=blockDim.x) nodes[0][i]=x[(p*Group::nmid+first)*size+i];
            __syncthreads();
            for(long long j=off[l]+me;j<off[l+1];j+=blockDim.x) {
                const long long t=a+rrq8::place_of(group[j]);
                float y[3],normal[3]={0,0,0},s[out];
                for(int c=0;c<3;++c) y[c]=float(tx[3*t+c]-center[c]);
                if constexpr(traction(kernel)) for(int c=0;c<3;++c) normal[c]=float(tnx[3*t+c]);
                for(int c=0;c<out;++c) s[c]=0;
                for(int i=0;i<ns;++i) {
                    const float *v=nodes[i],d[3]={y[0]-v[0],y[1]-v[1],y[2]-v[2]};
                    add_source<float,kernel>(d,v+geo-3,v+geo,normal,k,s);   // only a double layer looks at the normal
                }
                for(int c=0;c<out;++c) pot[out*t+c]=s[c];
            }
            __syncthreads();
        }
    }
    for(long long j=off[levels]+me;j<b;j+=blockDim.x) {
        const long long t=a+rrq8::place_of(group[j]);
        for(int c=0;c<out;++c) pot[out*t+c]=0;
    }
}
}
}

// 0, -3 where there is no code yet, or -7. nx has the patches, tx, start and tnx are copy-in's.
extern "C" int lp8_gpu_direct_r32(const int *ikernel,const double *zk,const void *tables,const int *nv,const int64_t *m,
    const long long *start,const double *tx,const unsigned *group,const float *x,const void *nx,float *pot,const double *tnx)
{
    if(*nv==RRQ16_NODES) return lp16_gpu_direct_r64(pot);
    const int patches=int(pg_gpu_size(start)/sizeof *start)-1;
    if(!tables || (*nv!=RRQ8_NODES && *nv!=RRQ4_NODES) || !rrq8::known(*ikernel) || patches<0) return -3;
    if(!*m) return 0;
    const auto run=[&](const auto *g) {
        rrq8::with_kernel(*ikernel,[&](auto k) { lp8::direct_kernel<k><<<patches,rrq8::threads>>>(start,tx,tnx,group,x,g,{float(zk[0]),float(zk[1])},pot); });
    };
    if(*nv==RRQ8_NODES) run(static_cast<const rrq8::Group*>(nx));
    else run(static_cast<const rrq4::Group*>(nx));
    return rrq8::started();
}
