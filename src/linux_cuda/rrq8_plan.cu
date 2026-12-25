// The order-8 plan of rrq8_cuda.h. An apply takes a batch of patches at a time: it
// finds their targets, sums on the six mid rules, fits the density, adds the near and
// self pairs and keeps nothing. A stored matrix replaces all but the mid sums.
#include "rrq8_plan.hpp"
#include "rrq8_patch.cuh"
#include "../layerpot16/linux_cuda/layerpot_mid_vr8.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

namespace rrq8 {
namespace {
using lp8::Complex; using pg8::dot;
constexpr int nmid=RRQ8_MID_NODES;
static_assert(lp8::nmid==nmid && lp8::levels==levels && lp8::classes==classes);

__device__ __forceinline__ size_t index() { return size_t(blockIdx.x)*blockDim.x+threadIdx.x; }
int blocks(size_t n,int threads) { return int((n+threads-1)/threads); }

// ---- Setup ----
struct Report { int code; double radius; };            // code: 1 degenerate, 2 too bent

// The nodes, the Jacobian times the normal, the center and the ball of a patch.
__global__ void input_kernel(const rrq8_cuda_tables *tables,int first,int patches,const double *snx,const double *du,const double *dv,
    pg8::Nodes g,double *jn,const double *ball,double *centers,double *balls,Patch<double> *scratch,Report *report)
{
    const size_t i=index(),p=first+i;
    if(i>=size_t(patches)) return;
    const auto at=[&](const double *a,size_t n) { return a ? a+n*p:nullptr; };
    const double *sx=g.sx+3*nv*p;
    du+=3*nv*i; dv+=3*nv*i; snx+=3*nv*i;
    double c[nv][3],orient=0,area=0,mean[3]={0,0,0};
    for(int l=0;l<nv;++l) { pg8::cross(du+3*l,dv+3*l,c[l]); orient+=dot(c[l],snx+3*l); }
    for(int l=0;l<nv;++l) {
        area+=tables->mid_w[l]*sqrt(dot(c[l],c[l]));
        for(int k=0;k<3;++k) { jn[3*(nv*p+l)+k]=orient<0 ? -c[l][k]:c[l][k]; mean[k]+=sx[3*l+k]; }
    }
    Patch<double>& q=scratch[i];
    int code=0;
    if(!(fabs(orient)>0) || !make_patch(*tables,{sx,jn+3*nv*p,at(g.vertices,9),at(g.edge,3*ng),at(g.deriv,3*ng)},q)) code=1;
    else if(pg8::bent(tables->corners,sx,du,dv)) code=2;
    for(int k=0;k<3;++k) { centers[3*p+k]=q.frame.center[k]; balls[4*p+k]=ball ? ball[4*i+k]:mean[k]/nv; }
    balls[4*p+3]=ball ? ball[4*i+3]:6.25*area;
    if(!(balls[4*p+3]>0 && balls[4*p+3]<1e300)) code=1;
    report[i]={code,sqrt(balls[4*p+3])};
}

// ---- Pairs of a batch ----
__global__ void frame_kernel(const rrq8_cuda_tables *tables,pg8::Nodes g,int first,int patches,Patch<double> *frames)
{
    const size_t i=index(),p=first+i;
    const auto at=[&](const double *a,size_t n) { return a ? a+n*p:nullptr; };
    if(i<size_t(patches)) make_patch(*tables,{at(g.sx,3*nv),at(g.jn,3*nv),at(g.vertices,9),at(g.edge,3*ng),at(g.deriv,3*ng)},frames[i]);
}

// ---- Apply ----
// The stored rows of the near and self pairs times the density.
template<class A,int in,int out,bool complex> __global__ void close_kernel(const long long *offsets,const int *ids,const long long *place,
    const A *rows,const A *sigma,A *u)
{
    constexpr int parts=complex ? 2:1;
    const size_t p=blockIdx.x;
    const long long begin=offsets[classes*p+levels],n=offsets[classes*(p+1)]-begin,c0=place[p];
    sigma+=p*nv*in*parts;
    // A warp takes the pairs of one group of rows.
    const long long lead=c0%pack;
    for(long long k=(long long)threadIdx.x-lead;k<n;k+=blockDim.x) {
        if(k<0) continue;
        const size_t c=c0+k;
        const Lane<const A> row{rows+c/pack*pack*(size_t(in)*out*parts*nv)+c%pack,pack};
        A s[out*parts];
        for(int o=0;o<out*parts;++o) s[o]=0;
        for(int j=0;j<nv;++j) {
            if constexpr(complex) {
                const Complex<A> f{sigma[2*j],sigma[2*j+1]};
                for(int o=0;o<out;++o) {
                    const Complex<A> h=Complex<A>{row[2*(o*nv+j)],row[2*(o*nv+j)+1]}*f;
                    s[2*o]+=h.re; s[2*o+1]+=h.im;
                }
            } else for(int i=0;i<in;++i) {
                const A f=sigma[in*j+i];
                for(int o=0;o<out;++o) s[o]+=row[(o*in+i)*nv+j]*f;
            }
        }
        const size_t t=ids[begin+k];
        for(int o=0;o<out*parts;++o) atomicAdd(u+out*parts*t+o,s[o]);
    }
}

template<class F> auto with_kernel(int kernel,F f)
{
#define RRQ8_CASE(k) case k: return f(std::integral_constant<int,k>{})
    switch(kernel) {
    RRQ8_CASE(RRQ8_LAP_DLP); RRQ8_CASE(RRQ8_LAP_SLPN); RRQ8_CASE(RRQ8_LAP_SLP); RRQ8_CASE(RRQ8_LAP_DLPN);
    RRQ8_CASE(RRQ8_HELM_DLP); RRQ8_CASE(RRQ8_HELM_SLP); RRQ8_CASE(RRQ8_HELM_SLPN); RRQ8_CASE(RRQ8_HELM_DLPN);
    RRQ8_CASE(RRQ8_STO_DLP); RRQ8_CASE(RRQ8_STO_SLP); RRQ8_CASE(RRQ8_STO_SLPN); RRQ8_CASE(RRQ8_STO_DLPN);
    }
#undef RRQ8_CASE
    throw std::invalid_argument("unknown order-8 kernel");
}

template<class A> class Plan {
    int device,kernel,patches,targets,bits;
    size_t in,out,row;                                 // numbers per node, per target and in a row
    double zk[2]={0,0};
    std::unique_ptr<rrq8_cuda_tables> host;
    Buffer<rrq8_cuda_tables> tables;
    Buffer<double> sx,jn,vertices,edge,deriv,centers,ball,own_xyz,normals;
    Buffer<int> self0,nself,order;
    Buffer<unsigned> key;
    Buffer<A> interp,weight,sigma_buffer,u_buffer;
    pg8::Nodes g{};
    pg8::Search search{};
    lp8::Mid<A> mid{};
    rrq8_cuda_info info{};
    std::unique_ptr<Close<A>> close;                   // made when needed, as are the arrays of a batch
    Buffer<Patch<double>> frames;
    Buffer<int> count,found,ids;
    Buffer<unsigned char> cls;
    Buffer<long long> start,offsets;
    Buffer<unsigned long long> totals;
    struct { Buffer<int> ids; Buffer<long long> offsets,place; Buffer<A> rows; } matrix;

    static int current() { int d; check(cudaGetDevice(&d),"get the device"); return d; }
public:
    Plan(const rrq8_cuda_tables& t,const rrq8_cuda_sources& s,const rrq8_cuda_targets& b,int kernel_,const double *zk_,int close_bits)
        : device(current()),kernel(kernel_),patches(s.patches),targets(b.targets),bits(close_bits),host(new rrq8_cuda_tables(t)),tables(&t,1),totals(classes)
    {
        with_kernel(kernel,[&](auto k) { in=inputs(k)*parts(k); out=outputs(k)*parts(k); row=row_size(k); });
        if(patches<1 || targets<1) throw std::invalid_argument("invalid number of patches or targets");
        if(!s.sx || !s.snx || !s.du || !s.dv || !b.xyz) throw std::invalid_argument("missing geometry");
        if(!s.edge!=!s.deriv) throw std::invalid_argument("edge and deriv go together");
        if(!b.self0!=!b.nself) throw std::invalid_argument("self0 and nself go together");
        if(traction(kernel) && !b.normals) throw std::invalid_argument("missing target normals");
        if(helmholtz(kernel)) {
            if(!zk_ || !std::isfinite(zk_[0]) || !std::isfinite(zk_[1])) throw std::invalid_argument("invalid wavenumber");
            zk[0]=zk_[0]; zk[1]=zk_[1];
            mid.k={A(zk[0]),A(zk[1])};
        }
        if(std::is_same_v<A,double> && bits!=64) throw std::invalid_argument("an FP64 apply needs FP64 close pairs");
        if(b.self0) for(int p=0;p<patches;++p)
            if(b.nself[p]<0 || b.self0[p]<0 || b.self0[p]>targets-b.nself[p]) throw std::invalid_argument("invalid self targets");
        prepare_rules(t);
        const double radius=load_patches(s);
        load_targets(s,b,radius);
        check(cudaDeviceSynchronize(),"finish the order-8 setup");
    }

    rrq8_cuda_info report() const
    {
        rrq8_cuda_info r=info;
        r.bytes=0;
        const auto add=[&](const auto&... b) { ((r.bytes+=b.bytes()),...); };
        add(tables,sx,jn,vertices,edge,deriv,centers,ball,own_xyz,normals,self0,nself,order,key,interp,weight,sigma_buffer,u_buffer,
            frames,count,found,ids,cls,start,offsets,totals,matrix.ids,matrix.offsets,matrix.place,matrix.rows);
        if(close) r.bytes+=close->bytes();
        return r;
    }

    void apply_device(const A *sigma,A *u,cudaStream_t stream)
    {
        if(!sigma || !u) throw std::invalid_argument("missing density or potential");
        if(current()!=device) throw std::invalid_argument("the plan belongs to another device");
        check(cudaMemsetAsync(u,0,size_t(targets)*out*sizeof(A),stream),"clear the potential");
        if(matrix.offsets.size()) { multiply(sigma,u,stream); return; }
        Close<A>& e=evaluator();
        e.begin();
        each_batch(e.most(false),stream,[&](const Batch& b,long long pairs) {
            if(pairs) mid_sums(b,sigma,u,stream);
            if(pairs) e.add(b,sigma,u,stream);
        });
        check(cudaStreamSynchronize(stream),"finish the order-8 apply");
        info.root_failures=e.finish();
    }

    void apply(const A *sigma,A *u)
    {
        if(!sigma || !u) throw std::invalid_argument("missing density or potential");
        if(!sigma_buffer.size()) { sigma_buffer.allocate(in*nv*patches); u_buffer.allocate(out*targets); }
        check(cudaMemcpy(sigma_buffer.data(),sigma,sigma_buffer.bytes(),cudaMemcpyHostToDevice),"copy the density");
        apply_device(sigma_buffer.data(),u_buffer.data(),nullptr);
        u_buffer.download(u);
    }

    // Keeps the pairs and the rows of the near and self pairs for every later apply.
    void store()
    {
        if(matrix.offsets.size()) return;
        Close<A>& e=evaluator();
        each_batch(e.most(true),nullptr,[](const Batch&,long long) {});
        size_t all=0;
        for(long long n:info.pairs) all+=n;
        const size_t rows=info.pairs[levels]+info.pairs[levels+1],P=patches;
        decltype(matrix) m;
        m.ids.allocate(all);
        m.rows.allocate((rows+pack-1)/pack*pack*row);
        std::vector<long long> off(classes*P+1),place(P+1),part;
        long long pairs=0,placed=0;
        Buffer<long long> device_place(e.most(true));
        e.begin();
        each_batch(e.most(true),nullptr,[&](const Batch& b,long long n) {
            part.resize(classes*size_t(b.count)+1);
            check(cudaMemcpy(part.data(),b.offsets,part.size()*sizeof(long long),cudaMemcpyDeviceToHost),"copy the offsets");
            for(size_t i=0;i<part.size();++i) off[classes*size_t(b.first)+i]=pairs+part[i];
            for(int i=0;i<b.count;++i) { place[b.first+i]=placed; placed+=part[classes*(i+1)]-part[classes*i+levels]; }
            check(cudaMemcpy(device_place.data(),place.data()+b.first,b.count*sizeof(long long),cudaMemcpyHostToDevice),"copy the offsets");
            if(!n) return;
            check(cudaMemcpy(m.ids.data()+pairs,b.ids,n*sizeof(int),cudaMemcpyDeviceToDevice),"copy the pairs");
            pairs+=n;
            e.rows(b,device_place.data(),m.rows.data());
        });
        info.root_failures=e.finish();
        place[P]=placed;
        m.offsets.upload(off.data(),off.size());
        m.place.upload(place.data(),place.size());
        std::swap(matrix,m);
        // An apply needs neither the evaluator nor the arrays of a batch.
        close.reset();
        frames=Buffer<Patch<double>>();
        for(Buffer<int> *a:{&count,&found,&ids}) *a=Buffer<int>();
        cls=Buffer<unsigned char>();
        for(Buffer<long long> *a:{&start,&offsets}) *a=Buffer<long long>();
    }

    // All rows on the host, in the layout of rrq8_cuda.h
    void entries(long long *first,int *target,A *a)
    {
        if(!first || !target!=!a) throw std::invalid_argument("missing output of the matrix");
        Close<A>& e=evaluator();
        const int most=e.most(true);
        first[0]=0;
        std::vector<long long> off;
        const auto download=[&](const Batch& b) {
            off.resize(classes*size_t(b.count)+1);
            check(cudaMemcpy(off.data(),b.offsets,off.size()*sizeof(long long),cudaMemcpyDeviceToHost),"copy the offsets");
        };
        long long widest=1;
        each_batch(most,nullptr,[&](const Batch& b,long long) {
            download(b);
            for(int i=0;i<b.count;++i) {
                const long long n=off[classes*(i+1)]-off[classes*i];
                first[b.first+i+1]=first[b.first+i]+n;
                widest=std::max(widest,n);
            }
        });
        if(!a) return;
        // About 256 MB of rows at a time
        const int batch=int(std::clamp<long long>((256LL<<20)/(widest*(long long)(row*sizeof(A))),1,most));
        Buffer<A> rows;
        Buffer<long long> place(batch);
        std::vector<A> values;
        std::vector<int> list,rank;
        std::vector<long long> at(batch);
        e.begin();
        each_batch(batch,nullptr,[&](const Batch& b,long long n) {
            if(!n) return;
            download(b);
            for(int i=0;i<b.count;++i) at[i]=off[classes*i+levels];
            check(cudaMemcpy(place.data(),at.data(),b.count*sizeof(long long),cudaMemcpyHostToDevice),"copy the offsets");
            const size_t size=(size_t(n)+pack-1)/pack*pack*row;
            if(rows.size()<size) rows.allocate(size);
            with_kernel(kernel,[&](auto k) { lp8::mid_row_kernel<A,k,pack><<<b.count,128>>>(mid,b.first,b.offsets,b.ids,rows.data()); });
            check(cudaGetLastError(),"launch the mid rows");
            e.rows(b,place.data(),rows.data());
            values.resize(size);
            list.resize(n);
            check(cudaMemcpy(values.data(),rows.data(),size*sizeof(A),cudaMemcpyDeviceToHost),"copy the rows");
            check(cudaMemcpy(list.data(),b.ids,n*sizeof(int),cudaMemcpyDeviceToHost),"copy the pairs");
            const size_t part=helmholtz(kernel) ? 2:1,no=out/part,ni=in/part;
            for(int i=0;i<b.count;++i) {
                const long long begin=off[classes*i],m=off[classes*(i+1)]-begin,to=first[b.first+i];
                rank.resize(m);
                for(int r=0;r<m;++r) rank[r]=r;
                std::sort(rank.begin(),rank.end(),[&](int x,int y) { return list[begin+x]<list[begin+y]; });
                A *block=a+size_t(to)*row;
                for(int r=0;r<m;++r) {
                    const size_t c=begin+rank[r];
                    const A *h=values.data()+c/pack*pack*row+c%pack;
                    target[to+r]=list[c];
                    for(size_t j=0;j<nv;++j) for(size_t f=0;f<ni;++f) for(size_t o=0;o<no;++o) for(size_t q=0;q<part;++q)
                        block[part*((r*no+o)+no*m*(j*ni+f))+q]=h[pack*(part*((o*ni+f)*nv+j)+q)];
                }
            }
        });
        info.root_failures=e.finish();
    }

private:
    void prepare_rules(const rrq8_cuda_tables& t)
    {
        int total=0;
        for(int l=0;l<levels;++l) {
            if(t.mid_nodes[l]<1 || t.mid_nodes[l]>lp8::largest) throw std::invalid_argument("invalid tables");
            mid.first[l]=total;
            search.rules[l]=t.mid_nodes[l];
            total+=t.mid_nodes[l];
        }
        mid.first[levels]=total;
        if(total!=nmid || t.mid_nodes[0]!=nv) throw std::invalid_argument("invalid tables");
        std::vector<A> a(size_t(nv)*nmid);
        for(size_t i=0;i<a.size();++i) a[i]=A(t.mid_p[i/nmid][i%nmid]);
        interp.upload(a.data(),a.size());
        weight.upload(std::vector<A>(t.mid_w,t.mid_w+nmid).data(),nmid);
        mid.interp=interp.data(); mid.weight=weight.data();
        constexpr int column[]={0,0,1,2,3,4,0,2,1,3,5,6,7,8};      // of the class limits
        const int c=column[kernel];
        pg8::Cuts& cuts=search.cuts;
        for(int l=0;l<levels;++l) { cuts.beside[l]=t.beside[c][l]; cuts.over[l]=t.over[c][l]; cuts.surface[l]=t.surface[c==5][l]; }
        cuts.bent=c==0 || c==5;
        search.sparse=outputs(kernel)>1 ? 2:5;
    }

    // Returns the mean radius of the balls.
    double load_patches(const rrq8_cuda_sources& s)
    {
        const size_t P=patches,most=8192;
        sx.upload(s.sx,3*nv*P);
        jn.allocate(3*nv*P);
        centers.allocate(3*P);
        ball.allocate(4*P);
        if(s.vertices) vertices.upload(s.vertices,9*P);
        if(s.edge) { edge.upload(s.edge,3*ng*P); deriv.upload(s.deriv,3*ng*P); }
        g={sx.data(),jn.data(),vertices.data(),edge.data(),deriv.data()};
        const size_t n=std::min(P,most);
        Buffer<double> snx(3*nv*n),du(3*nv*n),dv(3*nv*n),balls(s.ball ? 4*n:0);
        Buffer<Patch<double>> scratch(n);
        Buffer<Report> report(n);
        std::vector<Report> r(n);
        size_t cut=0,first_cut=0;
        double sum=0;
        for(size_t first=0;first<P;first+=n) {
            const size_t m=std::min(n,P-first);
            const auto copy=[&](Buffer<double>& to,const double *from,size_t w) {
                if(from) check(cudaMemcpy(to.data(),from+w*first,w*m*sizeof(double),cudaMemcpyHostToDevice),"copy the patches");
            };
            copy(snx,s.snx,3*nv); copy(du,s.du,3*nv); copy(dv,s.dv,3*nv); copy(balls,s.ball,4);
            input_kernel<<<blocks(m,32),32>>>(tables.data(),int(first),int(m),snx.data(),du.data(),dv.data(),g,
                jn.data(),balls.data(),centers.data(),ball.data(),scratch.data(),report.data());
            check(cudaGetLastError(),"launch the frames");
            check(cudaMemcpy(r.data(),report.data(),m*sizeof(Report),cudaMemcpyDeviceToHost),"copy the frames");
            for(size_t i=0;i<m;++i) {
                if(r[i].code==1) throw std::runtime_error("patch "+std::to_string(first+i)+" is degenerate");
                if(r[i].code==2 && !cut++) first_cut=first+i;
                sum+=r[i].radius;
            }
        }
        // rrq8_mod cuts these patches. One fit for all of such a patch is wrong in every digit.
        if(cut) throw std::runtime_error(std::to_string(cut)+" patches are too bent or stretched for order 8, the first is "+
            std::to_string(first_cut)+" (from 0). Refine the mesh there");
        mid.nodes=sx.data(); mid.jn=jn.data(); mid.centers=centers.data();
        return sum/P;
    }

    void load_targets(const rrq8_cuda_sources& s,const rrq8_cuda_targets& b,double radius)
    {
        const size_t N=targets;
        // Targets at the nodes share the memory.
        const bool nodes=b.xyz==s.sx && N==size_t(nv)*patches;
        if(!nodes) own_xyz.upload(b.xyz,3*N);
        const double *xyz=nodes ? sx.data():own_xyz.data();
        if(traction(kernel)) normals.upload(b.normals,3*N);
        if(b.self0) { self0.upload(b.self0,patches); nself.upload(b.nself,patches); }
        double lo[3],hi[3],extent=0;
        for(int k=0;k<3;++k) lo[k]=hi[k]=b.xyz[k];
        for(size_t j=0;j<N;++j) for(int k=0;k<3;++k) {
            const double x=b.xyz[3*j+k];
            if(!std::isfinite(x)) throw std::invalid_argument("target "+std::to_string(j)+" is not finite");
            lo[k]=std::min(lo[k],x); hi[k]=std::max(hi[k],x);
        }
        for(int k=0;k<3;++k) extent=std::max(extent,hi[k]-lo[k]);
        pg8::Cells& c=search.cells;
        c.size=std::max(radius,extent/1600);           // fewer than 2^32 cells
        c.targets=targets;
        for(int k=0;k<3;++k) { c.origin[k]=lo[k]; c.n[k]=int((hi[k]-lo[k])/c.size)+1; }
        key.allocate(N);
        order.allocate(N);
        pg8::cell_kernel<<<blocks(N,256),256>>>(c,xyz,key.data(),order.data());
        check(cudaGetLastError(),"launch the cells");
        thrust::sort_by_key(thrust::cuda::par,key.data(),key.data()+N,order.data());
        c.key=key.data(); c.order=order.data();
        search.xyz=mid.xyz=xyz; search.ball=ball.data(); search.self0=self0.data(); search.nself=nself.data();
        mid.normals=normals.data();
    }

    Close<A>& evaluator()
    {
        if(!close) {
            Close<A> *(*make)(int,const rrq8_cuda_tables&,const double*,int,int,const double*,const double*)=
                stokes(kernel) ? make_close<3,A>:helmholtz(kernel) ? make_close<2,A>:make_close<1,A>;
            close.reset(make(kernel,*host,zk,patches,bits,mid.xyz,mid.normals));
        }
        return *close;
    }

    // Finds the pairs of most patches at a time and passes them on.
    template<class F> void each_batch(int most,cudaStream_t stream,F use)
    {
        const size_t n=std::min(patches,most);
        if(frames.size()<n) {
            frames.allocate(n); count.allocate(n); start.allocate(n); offsets.allocate(classes*n+1);
        }
        check(cudaMemsetAsync(totals.data(),0,totals.bytes(),stream),"clear the pairs");
        std::vector<int> number(n);
        std::vector<long long> base(n);
        for(int first=0;first<patches;first+=int(n)) {
            const int m=std::min(int(n),patches-first);
            frame_kernel<<<blocks(m,32),32,0,stream>>>(tables.data(),g,first,m,frames.data());
            pg8::count_kernel<<<m,128,0,stream>>>(search,first,count.data());
            check(cudaGetLastError(),"launch the target search");
            check(cudaMemcpyAsync(number.data(),count.data(),m*sizeof(int),cudaMemcpyDeviceToHost,stream),"copy the counts");
            check(cudaStreamSynchronize(stream),"find the targets");
            long long pairs=0;
            for(int i=0;i<m;++i) { base[i]=pairs; pairs+=number[i]; }
            if(ids.size()<size_t(pairs)) {
                const size_t size=pairs+pairs/8;
                ids.allocate(size); found.allocate(size); cls.allocate(size);
            }
            check(cudaMemcpyAsync(start.data(),base.data(),m*sizeof(long long),cudaMemcpyHostToDevice,stream),"copy the offsets");
            pg8::pair_kernel<<<m,128,0,stream>>>(search,first,frames.data(),start.data(),found.data(),cls.data(),ids.data(),offsets.data(),totals.data());
            check(cudaGetLastError(),"launch the pairs");
            use(Batch{first,m,frames.data(),offsets.data(),ids.data()},pairs);
        }
        unsigned long long sum[classes];
        check(cudaMemcpyAsync(sum,totals.data(),sizeof sum,cudaMemcpyDeviceToHost,stream),"copy the pairs");
        check(cudaStreamSynchronize(stream),"finish the pairs");
        for(int l=0;l<classes;++l) info.pairs[l]=(long long)sum[l];
    }

    void mid_sums(const Batch& b,const A *sigma,A *u,cudaStream_t stream)
    {
        with_kernel(kernel,[&](auto k) { lp8::mid_kernel<A,k><<<b.count,128,0,stream>>>(mid,b.first,b.offsets,b.ids,sigma,u); });
        check(cudaGetLastError(),"launch the mid sums");
    }

    void multiply(const A *sigma,A *u,cudaStream_t stream)
    {
        mid_sums(Batch{0,patches,nullptr,matrix.offsets.data(),matrix.ids.data()},sigma,u,stream);
        const auto go=[&](auto i,auto o,auto c) {
            close_kernel<A,i,o,c><<<patches,128,0,stream>>>(matrix.offsets.data(),matrix.ids.data(),matrix.place.data(),matrix.rows.data(),sigma,u);
        };
        using One=std::integral_constant<int,1>;
        using Three=std::integral_constant<int,3>;
        const bool vector=outputs(kernel)==3;
        if(stokes(kernel)) go(Three{},Three{},std::false_type{});
        else if(helmholtz(kernel)) { if(vector) go(One{},Three{},std::true_type{}); else go(One{},One{},std::true_type{}); }
        else if(vector) go(One{},Three{},std::false_type{});
        else go(One{},One{},std::false_type{});
        check(cudaGetLastError(),"launch the matrix");
    }
};

thread_local char diagnostic[512];
template<class F> int protect(F f) noexcept
{
    diagnostic[0]=0;
    try { f(); return 0; }
    catch(const std::exception& e) { std::snprintf(diagnostic,sizeof diagnostic,"%s",e.what()); }
    catch(...) { std::snprintf(diagnostic,sizeof diagnostic,"unknown failure of the order-8 plan"); }
    cudaGetLastError();
    return 1;
}
}
}

struct rrq8_cuda_plan {
    std::unique_ptr<rrq8::Plan<float>> r32;
    std::unique_ptr<rrq8::Plan<double>> r64;
};

namespace {
template<class A> auto& find(rrq8_cuda_plan *plan)
{
    if(!plan) throw std::invalid_argument("missing plan");
    if constexpr(std::is_same_v<A,float>) { if(plan->r32) return *plan->r32; }
    else if(plan->r64) return *plan->r64;
    throw std::invalid_argument("the plan has the other precision");
}
}

extern "C" {
int rrq8_cuda_create(rrq8_cuda_plan **out,const rrq8_cuda_tables *tables,const rrq8_cuda_sources *sources,
    const rrq8_cuda_targets *targets,int kernel,const double *zk,int close_bits,int apply_bits)
{
    return rrq8::protect([&] {
        if(!out) throw std::invalid_argument("missing plan output");
        *out=nullptr;
        if(!tables || !sources || !targets) throw std::invalid_argument("missing input");
        if((close_bits!=32 && close_bits!=64) || (apply_bits!=32 && apply_bits!=64)) throw std::invalid_argument("the precisions are 32 or 64");
        auto plan=std::make_unique<rrq8_cuda_plan>();
        if(apply_bits==32) plan->r32=std::make_unique<rrq8::Plan<float>>(*tables,*sources,*targets,kernel,zk,close_bits);
        else plan->r64=std::make_unique<rrq8::Plan<double>>(*tables,*sources,*targets,kernel,zk,close_bits);
        *out=plan.release();
    });
}
int rrq8_cuda_apply_r32(rrq8_cuda_plan *plan,const float *sigma,float *u)
{
    return rrq8::protect([&] { find<float>(plan).apply(sigma,u); });
}
int rrq8_cuda_apply_r64(rrq8_cuda_plan *plan,const double *sigma,double *u)
{
    return rrq8::protect([&] { find<double>(plan).apply(sigma,u); });
}
int rrq8_cuda_apply_device_r32(rrq8_cuda_plan *plan,const float *sigma,float *u,void *stream)
{
    return rrq8::protect([&] { find<float>(plan).apply_device(sigma,u,static_cast<cudaStream_t>(stream)); });
}
int rrq8_cuda_apply_device_r64(rrq8_cuda_plan *plan,const double *sigma,double *u,void *stream)
{
    return rrq8::protect([&] { find<double>(plan).apply_device(sigma,u,static_cast<cudaStream_t>(stream)); });
}
int rrq8_cuda_store_matrix(rrq8_cuda_plan *plan)
{
    return rrq8::protect([&] {
        if(!plan) throw std::invalid_argument("missing plan");
        if(plan->r32) plan->r32->store();
        else plan->r64->store();
    });
}
int rrq8_cuda_matrix_r32(rrq8_cuda_plan *plan,long long *start,int *target,float *a)
{
    return rrq8::protect([&] { find<float>(plan).entries(start,target,a); });
}
int rrq8_cuda_matrix_r64(rrq8_cuda_plan *plan,long long *start,int *target,double *a)
{
    return rrq8::protect([&] { find<double>(plan).entries(start,target,a); });
}
int rrq8_cuda_query(const rrq8_cuda_plan *plan,rrq8_cuda_info *info)
{
    return rrq8::protect([&] {
        if(!plan || !info) throw std::invalid_argument("missing plan or output");
        *info=plan->r32 ? plan->r32->report():plan->r64->report();
    });
}
const char *rrq8_cuda_last_error(void) { return rrq8::diagnostic; }
void rrq8_cuda_destroy(rrq8_cuda_plan *plan) { delete plan; }
}
