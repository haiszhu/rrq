// Orders 8 and 4, for the step-by-step flow of rrq.f90: the copies in and out, the arrays between the steps, and rrq's own steps, which
// are the density of step 4 and step 8. Sums and potentials are in FP32, frames, fits and edge integrals in FP64.
#include "rrq8_patch.cuh"
#include "fit_vr4.cuh"
#include <algorithm>
#include <cmath>
#include <vector>

namespace rrq8 {
namespace {
using lp8::Complex;
constexpr int patch_threads=32;                        // of a block that packs as many patches

__device__ inline int load(const Group& g,pg4::Nodes n,Source& s)
{
    return load_patch(g.tables,n.snx,n.du,n.dv,{n.sx,s.jn[0],n.vertices,n.edge,n.deriv},s.jn[0],s.patch);
}
__device__ inline int load(const rrq4::Group& g,pg4::Nodes n,rrq4::Source& s) { return pg4::frame(g.tables,n,s.frame); }
template<class G> __global__ void patch_kernel(int patches,pg4::Nodes n,G *g,int *code)
{
    const size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x,a=3*G::nv*p,e=3*G::ne*p;
    if(p>=size_t(patches)) return;
    auto& s=g->source[p];
    s.occupied=(1u<<pg8::levels)-1;                    // all rules until step 2 routes the targets
    const int c=load(*g,{n.sx+a,n.snx+a,n.du+a,n.dv+a,n.vertices+9*p,n.edge ? n.edge+e:nullptr,n.deriv ? n.deriv+e:nullptr},s);
    if(c) atomicMax(code,c);
}
// The host's tables of a group
void load(const rrq8_cuda_tables& t,Group& g)
{
    const Tables<double> fit(t);
    static_assert(sizeof fit.fit==sizeof g.fit);
    g.tables=t;
    std::copy_n(reinterpret_cast<const double*>(&fit.fit),sizeof g.fit/sizeof(double),g.fit);
    std::copy_n(t.mid_p[0],nv*RRQ8_MID_NODES,g.interp[0]);
    std::copy_n(t.mid_w,RRQ8_MID_NODES,g.weight);
}
void load(const rrq4_cuda_tables& t,rrq4::Group& g)
{
    rrq4::Tables& o=g.tables;
    const auto turn=[](const double *a,auto& b) {      // a Fortran array by rows
        const int rows=int(std::extent_v<std::remove_reference_t<decltype(b)>,0>),columns=int(std::extent_v<std::remove_reference_t<decltype(b)>,1>);
        for(int i=0;i<rows;++i) for(int j=0;j<columns;++j) b[i][j]=a[j*rows+i];
    };
    turn(t.mid_interp,o.interp);
    std::copy_n(t.mid_weights,RRQ4_RULES,o.weight);
    std::copy_n(t.first,72,o.first[0]); std::copy_n(t.last,72,o.last[0]); std::copy_n(t.shift,72,o.shift[0]);
    for(int k=0;k<72;++k) { o.cut[k/6][k%6]=float((t.rho_off[k]+1/t.rho_off[k])/2); o.surface[k/6][k%6]=float((t.rho[k]+1/t.rho[k])/2); }
    turn(t.hermite,o.hermite); turn(t.hermite8,o.hermite8); turn(t.leg,o.legendre); turn(t.edge_interp,o.edge_p); turn(t.edge_dp,o.edge_dp);
    turn(t.foci,o.foci); turn(t.corners,o.corners); turn(t.koorn_du,o.du); turn(t.koorn_dv,o.dv);
    std::copy_n(t.curvature,30,o.curvature[0]); std::copy_n(t.weights,10,o.vr_w); std::copy_n(t.harmonic_value,256,o.harmonic_value[0]);
    for(int k=0;k<256;++k) o.harmonic_index[k/4][k%4]=t.harmonic_index[k]-1;
    o.misfit=*t.cubic;
    auto& l=o.line;
    for(int i=0;i<8;++i) { l.gl[i]=t.gl[i]; for(int k=0;k<8;++k) l.leg[i][k]=rrq4::real(o.legendre[k][i]); }
    for(int j=0;j<line4::panels;++j) { l.panel[j][0]=rrq4::real(t.panel[j]); l.panel[j][1]=rrq4::real(t.wparam[j]); }
    for(int i=0;i<4;++i) {                             // the cubic that is 1 at node i of the edge's four, and 0 at the others
        double c[4]={1,0,0,0},over=1;
        for(int k=0,n=0;k<4;++k) if(k!=i) {
            for(int d=++n;d>=0;--d) c[d]=(d ? c[d-1]:0)-t.gl4[k]*(d<n ? c[d]:0);
            over/=t.gl4[i]-t.gl4[k];
        }
        for(int d=0;d<4;++d) l.mono[i][d]=rrq4::real(over*c[d]);
        for(int j=0;j<line4::panels+8;++j) {
            const double x=j<line4::panels ? t.panel[j]:t.gl[j-line4::panels];
            l.cubic[j][i]=rrq4::real(over*(((c[3]*x+c[2])*x+c[1])*x+c[0]));
        }
    }
}

// Step 8. A block takes the near targets of one patch. uc is step 7's. For Helmholtz back has the wavenumber and the density.
template<int kernel,class G> __global__ void close_kernel(const long long *start,const unsigned *group,const G *g,
    const typename G::real *uc,const double *back,float *u,int *status)
{
    using T=typename G::real;
    constexpr int nv=G::nv,out=outputs(kernel),size=out*parts(kernel);
    constexpr int K=out+(kernel==RRQ8_HELM_DLPN),length=helmholtz(kernel) ? K*nv+3:out;    // qa8::result_size: the gradient of the DLP needs the DLP
    const size_t p=blockIdx.x;
    const long long a=start[p],b=start[p+1];
    const auto& f=g->frame(p);
    int failed=0;
    for(long long j=first_of(group,a,b,near_class)+threadIdx.x;j<b;j+=blockDim.x) {
        const T *r=uc+j*length;
        float *to=u+size*(a+place_of(group[j]));
        T v[size],sum=0;
        if constexpr(helmholtz(kernel)) {
            T row[2*out*nv];
            const T *x=r+K*nv;
            const Complex<T> k{T(back[0]),T(back[1])};
            const float *s=reinterpret_cast<const float*>(back+2)+p*nv*2;
            lp8::helm3d_rows<T,kernel,nv>(x,f.y,f.normal,f.weight,k,reinterpret_cast<const T (*)[nv]>(r),Lane<T>{row,1});
            for(int c=0;c<size;++c) v[c]=0;
            for(int o=0;o<out;++o) for(int l=0;l<nv;++l) {
                const Complex<T> h=Complex<T>{row[2*(o*nv+l)],row[2*(o*nv+l)+1]}*Complex<T>{T(s[2*l]),T(s[2*l+1])};
                v[2*o]+=h.re; v[2*o+1]+=h.im;
            }
            if(lp8::helm3d_too_long(k,sqrt(pg8::dot(x,x))+f.size)) failed|=PG_GPU_WAVES;
        } else for(int c=0;c<size;++c) v[c]=r[c];
        for(int c=0;c<size;++c) { sum+=v[c]*0; to[c]+=float(v[c]); }
        if(!(sum==0)) failed|=PG_GPU_NONFINITE;
    }
    if(failed) atomicOr(status,failed);
}

// Adds up the patches' values at each target, in FP64.
__global__ void gather_kernel(long long m,const int *ids,int nout,const float *u,double *pot)
{
    for(long long j=(long long)blockIdx.x*blockDim.x+threadIdx.x;j<m;j+=(long long)gridDim.x*blockDim.x)
        for(int c=0;c<nout;++c) atomicAdd(pot+size_t(ids[j]-1)*nout+c,double(u[size_t(j)*nout+c]));
}

template<class T> T *reserve(size_t count)
{
    int64_t address;
    pg_gpu_reserve(double(count)*sizeof(T),&address);
    return reinterpret_cast<T*>(address);
}
template<class T> T *upload(const T *host,size_t count)
{
    T *p=reserve<T>(count);
    return p && cudaMemcpy(p,host,count*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess ? p:nullptr;
}
template<class T> int64_t address_of(const T *p) { return reinterpret_cast<int64_t>(p); }
}
}

// All return 0, or one of
//   -1  a degenerate patch     -2  a wrong size of an input     -3  no code yet     -7  not enough memory, or another error of CUDA
//   -100  a patch that the CPU would cut: refine the mesh there     -100 minus the bits of pg_gpu_status, from the copy out
extern "C" {
// The arrays between the steps: x, the patches (nx, frame, qhat, edge and deriv), group, u, f, back, fit, the weights, omega and uc.
// Arrays of an apply that failed go first.
int rrq8_cuda_reserve_r32(const int *ikernel,const int *order,const int *npatches,const int64_t *m,int64_t *address)
{
    using namespace rrq8;
    if(!known(*ikernel) || (*order!=RRQ8_NODES && *order!=RRQ4_NODES)) return -3;
    pg_gpu_free();
    const size_t P=*npatches,M=*m;
    const auto arrays=[&](auto k,const auto *g,const auto *weights,size_t fit,size_t result) {
        using G=std::remove_cv_t<std::remove_reference_t<decltype(*g)>>;
        using W=std::remove_cv_t<std::remove_reference_t<decltype(*weights)>>;
        const size_t density=P*G::nv*density_size(k);
        double *back=reserve<double>(helmholtz(k) ? 2+(density+1)/2:1);
        const int64_t a[]={address_of(reserve<float>(P*G::nmid*node_size(k))),address_of(reserve<char>(group_bytes<G>(*npatches))),
            address_of(reserve<unsigned>(M)),address_of(reserve<float>(M*outputs(k)*parts(k))),address_of(reserve<float>(density)),
            address_of(back),address_of(reserve<typename G::real>(P*fit)),address_of(reserve<W>(M)),
            address_of(reserve<typename G::real>(M)),address_of(reserve<typename G::real>(M*result))};
        std::copy(std::begin(a),std::end(a),address);
    };
    with_kernel(*ikernel,[&](auto k) {
        if(*order==RRQ8_NODES) arrays(k,static_cast<Group*>(nullptr),static_cast<line8::Weights<double>*>(nullptr),qa8::fit_size(k),qa8::result_size(k));
        else arrays(k,static_cast<rrq4::Group*>(nullptr),static_cast<line4::Weights<rrq4::real>*>(nullptr),qa4::fit_size(k),qa4::result_size(k));
    });
    return std::find(address,address+10,0)==address+10 ? 0:-7;
}

// The group of patches, the densities in FP32, and the targets of all patches, one patch after another. address: start, tx, tnx,
// self, hself, the patches and the densities. edge and deriv are null if the edges come from the nodes.
int rrq8_cuda_copy_in_r32(const void *tables,const int *order,const rrq8_cuda_sources *s,const long long *start,const int64_t *m,const double *tx,
    const double *tnx,const int *self,const int *hself,const int *nin,const double *sigma,int64_t *address)
{
    using namespace rrq8;
    const auto copy=[&](const auto& t,const auto *group) {
        using G=std::remove_cv_t<std::remove_reference_t<decltype(*group)>>;
        const size_t P=s->patches,M=*m,density=P*G::nv*size_t(*nin),nodes=3*G::nv*P,edges=3*G::ne*P;
        std::vector<char> head(offsetof(G,source));
        load(t,*reinterpret_cast<G*>(head.data()));
        std::vector<long long> first(start,start+P+1);
        for(long long& i:first) --i;
        const std::vector<float> values(sigma,sigma+density);

        G *g=reinterpret_cast<G*>(reserve<char>(group_bytes<G>(s->patches)));
        int *code=reserve<int>(1);
        const pg4::Nodes n={upload(s->sx,nodes),upload(s->snx,nodes),upload(s->du,nodes),upload(s->dv,nodes),upload(s->vertices,9*P),
            s->edge ? upload(s->edge,edges):nullptr,s->deriv ? upload(s->deriv,edges):nullptr};
        const double *points=upload(tx,3*M),*normals=*nin==3 ? upload(tnx,3*M):points;       // only Stokes traction reads normals
        const int64_t a[]={address_of(upload(first.data(),P+1)),address_of(points),address_of(normals),
            address_of(upload(self,M)),address_of(upload(hself,M)),address_of(g),address_of(upload(values.data(),density))};
        if(std::find(std::begin(a),std::end(a),0)!=std::end(a) || !code || !n.sx || !n.snx || !n.du || !n.dv || !n.vertices ||
           (s->edge && !n.edge) || (s->deriv && !n.deriv)) return -7;
        std::copy(std::begin(a),std::end(a),address);
        if(!P) return 0;
        int bad=0;
        cudaMemcpy(g,head.data(),head.size(),cudaMemcpyHostToDevice);
        cudaMemsetAsync(code,0,sizeof(int),0);
        patch_kernel<<<int((P+patch_threads-1)/patch_threads),patch_threads>>>(s->patches,n,g,code);
        if(cudaMemcpy(&bad,code,sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess || started()) return -7;
        return bad==2 ? -100:bad ? -1:0;
    };
    if(!tables) return -3;
    if(*order==RRQ8_NODES) return copy(*static_cast<const rrq8_cuda_tables*>(tables),static_cast<Group*>(nullptr));
    const auto& t=*static_cast<const rrq4_cuda_tables*>(tables);
    return *order!=RRQ4_NODES ? -3:t.rows!=RRQ4_RULES || *std::max_element(t.last,t.last+72)>RRQ4_MID_NODES ? -2:copy(t,static_cast<rrq4::Group*>(nullptr));
}

int rrq8_cuda_copy_out_r32(const float *u,const int64_t *m,const int *ids,const int *nout,const int *nt,double *pot)
{
    using namespace rrq8;
    int info=rrq16_cuda_copy_out_r64(const_cast<float*>(u),ids,*nt,pot);      // -3 if u is not of order 16
    if(info!=-3) return info;
    const size_t n=size_t(*nt)*size_t(*nout);
    info=0;
    if(*m) {
        const int *list=upload(ids,*m);
        double *sum=reserve<double>(n);
        if(list && sum) {
            cudaMemsetAsync(sum,0,n*sizeof(double),0);
            gather_kernel<<<int(std::min<int64_t>((*m+255)/256,65536)),256>>>(*m,list,*nout,u,sum);
            const int code=pg_gpu_wait();
            info=code<0 || cudaMemcpy(pot,sum,n*sizeof(double),cudaMemcpyDeviceToHost)!=cudaSuccess ? -7:code ? -100-code:0;
        } else info=-7;
    } else std::fill_n(pot,n,0.);
    pg_gpu_free();
    return info;
}

// Step 4, the densities to fit: the density itself. The GPU fits all modes for Helmholtz, and back keeps the wavenumber and
// the density for step 8.
int rrq8_gpu_density_r32(const int *ikernel,const double *zk,const int *nv,const int *npatches,const float *sigma,float *f,double *back)
{
    if(*nv==RRQ16_NODES) return rrq16_gpu_density_r64(zk,f);
    if((*nv!=RRQ8_NODES && *nv!=RRQ4_NODES) || !rrq8::known(*ikernel)) return -3;
    const size_t bytes=size_t(*npatches)*size_t(*nv)*(lp8::inputs(*ikernel)*lp8::parts(*ikernel))*sizeof(float);
    cudaMemcpyAsync(f,sigma,bytes,cudaMemcpyDeviceToDevice,0);
    if(lp8::helmholtz(*ikernel)) {
        cudaMemcpy(back,zk,2*sizeof(double),cudaMemcpyHostToDevice);
        cudaMemcpyAsync(back+2,sigma,bytes,cudaMemcpyDeviceToDevice,0);
    }
    return rrq8::started();
}

// Step 8. frame has the patches, and u(nout,m) the far sums, to which this adds.
int rrq8_gpu_close_r32(const int *ikernel,const int *nv,const int *npatches,const int64_t *m,const long long *start,const unsigned *group,
    const void *frame,const void *uc,const double *back,float *u)
{
    if(*nv==RRQ16_NODES) return rrq16_gpu_close_r64(u);
    if((*nv!=RRQ8_NODES && *nv!=RRQ4_NODES) || !rrq8::known(*ikernel)) return -3;
    int *status=pg_gpu_status();
    if(!status) return -7;
    if(!*m) return 0;
    const auto run=[&](const auto *g) {
        const auto *values=static_cast<const typename std::remove_reference_t<decltype(*g)>::real*>(uc);
        rrq8::with_kernel(*ikernel,[&](auto k) { rrq8::close_kernel<k><<<*npatches,rrq8::threads>>>(start,group,g,values,back,u,status); });
    };
    if(*nv==RRQ8_NODES) run(static_cast<const rrq8::Group*>(frame));
    else run(static_cast<const rrq4::Group*>(frame));
    return rrq8::started();
}
}
