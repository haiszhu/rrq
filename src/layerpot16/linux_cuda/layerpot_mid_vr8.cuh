// Order 8: direct sums over the mid rules of a patch, for device code. The rules are
// interpolated from VR8 in shared memory. The pairs of patch i have the targets ids[j], and
// those of rule l start at offsets[8i+l].
#pragma once
#include "layerpot_vr8.cuh"

namespace lp8 {
constexpr int levels=6,classes=8,nmid=654,largest=231; // rules, starts for each patch, and nodes in all and at most

// Nodes, Jacobian times normal and centers of all patches, and all targets with their normals,
// in FP64. interp(654,36) takes VR8 values to the six rules, of which rule l has the nodes
// first[l] to first[l+1]. The first rule is VR8.
template<class A> struct Mid {
    const double *nodes,*jn,*centers,*xyz,*normals;
    const A *interp,*weight;
    int first[levels+1];
    Complex<A> k;
};

// The VR8 nodes x of a patch relative to its center, with factor * Jacobian * normal
// for a double layer, or factor * Jacobian for a single layer.
template<class A,int kernel> __device__ __forceinline__ void load_nodes(const Mid<A>& v,size_t p,A (*x)[double_layer(kernel) ? 6:4])
{
    constexpr double factor=layer_factor(kernel);
    const double *sx=v.nodes+3*nv*p,*jn=v.jn+3*nv*p,*c=v.centers+3*p;
    for(int i=threadIdx.x;i<nv;i+=blockDim.x) {
        for(int k=0;k<3;++k) x[i][k]=A(sx[3*i+k]-c[k]);
        if constexpr(double_layer(kernel)) for(int k=0;k<3;++k) x[i][3+k]=A(factor*jn[3*i+k]);
        else x[i][3]=A(factor*sqrt(dot(jn+3*i,jn+3*i)));
    }
}
template<class A,int kernel> __device__ __forceinline__ void load_target(const Mid<A>& v,size_t p,size_t t,A *y,A *a)
{
    for(int c=0;c<3;++c) { y[c]=A(v.xyz[3*t+c]-v.centers[3*p+c]); a[c]=0; }
    if constexpr(traction(kernel)) for(int c=0;c<3;++c) a[c]=A(v.normals[3*t+c]);
}

// One block owns a patch. For each rule in use it interpolates the nodes and the
// density from VR8 to shared memory, sums the pairs and reuses the memory, as the
// CPU does. All patches share the interpolation matrix. offsets and ids start at
// patch first.
template<class A,int kernel> __global__ void mid_kernel(Mid<A> v,int first,const long long *offsets,const int *ids,const A *sigma,A *u)
{
    constexpr int in=inputs(kernel)*parts(kernel),out=outputs(kernel)*parts(kernel);
    constexpr bool normals=double_layer(kernel);
    constexpr int columns=normals ? 6:4,geometry=normals ? 6:3;
    __shared__ A rho[largest][in],nodes[largest][geometry],vr[nv][columns];
    const size_t p=size_t(first)+blockIdx.x;
    const long long *off=offsets+classes*size_t(blockIdx.x);
    const int t=threadIdx.x;
    if(off[0]==off[levels]) return;
    load_nodes<A,kernel>(v,p,vr);
    __syncthreads();
    sigma+=p*nv*in;
    for(int l=0;l<levels;++l) {
        if(off[l]==off[l+1]) continue;
        const int start=v.first[l],ns=v.first[l+1]-start;
        for(int k=t;k<ns;k+=blockDim.x) {
            A s[in],g[geometry];
            for(int c=0;c<in;++c) s[c]=0;
            for(int c=0;c<geometry;++c) g[c]=0;
            // The first rule is VR8 itself.
            for(int i=l ? 0:k;i<(l ? nv:k+1);++i) {
                const A w=l ? v.interp[size_t(i)*nmid+start+k]:A(1),*x=vr[i],h=normals ? w:w*x[3];
                for(int c=0;c<geometry;++c) g[c]+=w*x[c];
                for(int c=0;c<in;++c) s[c]+=h*sigma[i*in+c];
            }
            const A weight=v.weight[start+k];
            for(int c=0;c<geometry;++c) nodes[k][c]=g[c];
            for(int c=0;c<in;++c) rho[k][c]=weight*s[c];
        }
        __syncthreads();
        for(long long j=off[l]+t;j<off[l+1];j+=blockDim.x) {
            const size_t id=ids[j];
            A y[3],a[3],s[out];
            load_target<A,kernel>(v,p,id,y,a);
            for(int c=0;c<out;++c) s[c]=0;
            for(int k=0;k<ns;++k) {
                const A d[3]={y[0]-nodes[k][0],y[1]-nodes[k][1],y[2]-nodes[k][2]};
                A m[3]={0,0,0};
                if constexpr(normals) for(int c=0;c<3;++c) m[c]=nodes[k][3+c];
                add_source<A,kernel>(d,m,rho[k],a,v.k,s);
            }
            for(int c=0;c<out;++c) atomicAdd(u+out*id+c,s[c]);
        }
        __syncthreads();
    }
}

// The rows of the mid pairs of a batch, one for each entry of ids. Rows of pack pairs are
// interleaved.
template<class A,int kernel,int pack> __global__ void mid_row_kernel(Mid<A> v,int first,const long long *offsets,const int *ids,A *rows)
{
    constexpr int in=inputs(kernel),out=outputs(kernel),part=parts(kernel),size=row_size(kernel);
    constexpr bool normals=double_layer(kernel);
    constexpr int columns=normals ? 6:4;
    __shared__ A vr[nv][columns],nodes[largest][columns];
    const size_t p=size_t(first)+blockIdx.x;
    const long long *off=offsets+classes*size_t(blockIdx.x);
    const int t=threadIdx.x;
    load_nodes<A,kernel>(v,p,vr);
    __syncthreads();
    for(int l=0;l<levels;++l) {
        if(off[l]==off[l+1]) continue;
        const int start=v.first[l],ns=v.first[l+1]-start;
        const auto weight=[&](int i,int k) { return l ? v.interp[size_t(i)*nmid+start+k]:A(i==k); };
        for(int k=t;k<ns;k+=blockDim.x) for(int c=0;c<columns;++c) {
            A s=0;
            for(int i=0;i<nv;++i) s+=weight(i,k)*vr[i][c];
            nodes[k][c]=s;
        }
        __syncthreads();
        for(long long j=off[l]+t;j<off[l+1];j+=blockDim.x) {
            A y[3],a[3],row[size];
            load_target<A,kernel>(v,p,ids[j],y,a);
            for(int i=0;i<size;++i) row[i]=0;
            for(int k=0;k<ns;++k) {
                const A d[3]={y[0]-nodes[k][0],y[1]-nodes[k][1],y[2]-nodes[k][2]};
                A m[3]={0,0,0},f[in*part],s[out*part];
                if constexpr(normals) for(int c=0;c<3;++c) m[c]=nodes[k][3+c];
                for(int c=0;c<in;++c) {
                    for(int h=0;h<in*part;++h) f[h]=h==c ? v.weight[start+k]:A(0);
                    for(int o=0;o<out*part;++o) s[o]=0;
                    add_source<A,kernel>(d,m,f,a,v.k,s);
                    for(int i=0;i<nv;++i) {
                        const A h=normals ? weight(i,k):weight(i,k)*vr[i][3];
                        for(int o=0;o<out;++o) for(int q=0;q<part;++q) row[part*((o*in+c)*nv+i)+q]+=h*s[part*o+q];
                    }
                }
            }
            A *to=rows+j/pack*pack*size+j%pack;
            for(int i=0;i<size;++i) to[size_t(i)*pack]=row[i];
        }
        __syncthreads();
    }
}
}
