// Internal parts of the order-8 plan, see rrq8_cuda.h and rrq8_patch.cuh.
#pragma once
#include "rrq8_cuda.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace rrq8 {
inline void check(cudaError_t status,const char *what)
{
    if(status!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(status));
}

// Device memory of one owner.
template<class T> class Buffer {
    T *p=nullptr;
    size_t n=0;
public:
    Buffer()=default;
    explicit Buffer(size_t count) { allocate(count); }
    Buffer(const T *host,size_t count) { upload(host,count); }
    Buffer(Buffer&& b) noexcept { swap(b); }
    Buffer& operator=(Buffer&& b) noexcept { swap(b); return *this; }
    ~Buffer() { if(p) cudaFree(p); }
    void swap(Buffer& b) { std::swap(p,b.p); std::swap(n,b.n); }
    void allocate(size_t count)
    {
        if(p) { cudaFree(p); p=nullptr; n=0; }
        if(count) check(cudaMalloc(&p,count*sizeof(T)),"allocate device memory");
        n=count;
    }
    void upload(const T *host,size_t count)
    {
        allocate(count);
        if(count) check(cudaMemcpy(p,host,count*sizeof(T),cudaMemcpyHostToDevice),"copy to the device");
    }
    void download(T *host) const
    {
        if(n) check(cudaMemcpy(host,p,n*sizeof(T),cudaMemcpyDeviceToHost),"copy from the device");
    }
    void zero() { if(n) check(cudaMemset(p,0,n*sizeof(T)),"clear device memory"); }
    T *data() const { return p; }
    size_t size() const { return n; }
    size_t bytes() const { return n*sizeof(T); }
};

constexpr int pack=32;                                 // rows of 32 pairs are interleaved

template<class T> struct Patch;

// The pairs of some patches on the device. Classes 0 to 7 of patch first+i start at
// offsets[8i+class] in ids: the six rules, near and self.
struct Batch {
    int first,count;
    const Patch<double> *frames;                       // (count)
    const long long *offsets;                          // (8 count+1)
    const int *ids;
};

// The near and self pairs of a batch. Calls lie between begin and finish, which
// reports failures of all of them.
template<class A> struct Close {
    virtual ~Close()=default;
    virtual int most(bool rows) const=0;               // patches in a batch
    virtual size_t bytes() const=0;
    virtual void begin()=0;
    virtual long long finish()=0;                      // the number of root failures
    // u += the potential of sigma, without any row in memory
    virtual void add(const Batch& b,const A *sigma,A *u,cudaStream_t stream)=0;
    // rows(row_size,...), the first close pair of patch i at row place[i]
    virtual void rows(const Batch& b,const long long *place,A *rows)=0;
};
// family: 1 Laplace, 2 Helmholtz, 3 Stokes. bits: the precision of the fits and integrals.
// xyz and the normals, only for the tractions, are on the device.
template<int family,class A> Close<A> *make_close(int kernel,const rrq8_cuda_tables& tables,const double *zk,int patches,int bits,
    const double *xyz,const double *normals);
}
