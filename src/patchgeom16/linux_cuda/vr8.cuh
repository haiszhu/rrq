// Order 8: the frame of a patch for its fit and for routing, for device code, in FP64. The
// CPU has them in orders/vr8.f90 and portable/vr8.c.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace pg8 {
constexpr int nv=36,ng=24;                             // VR8 nodes, and GL8 nodes of the three edges
constexpr double inv4pi=0.079577471545947667884441881686257181;

template<class A,class B> __device__ inline auto dot(const A *a,const B *b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
template<class T> __device__ inline void cross(const T *a,const T *b,T *c)
{
    c[0]=a[1]*b[2]-a[2]*b[1]; c[1]=a[2]*b[0]-a[0]*b[2]; c[2]=a[0]*b[1]-a[1]*b[0];
}

// The local x is scale rotation (x-origin). A solver can round the fields from R on.
template<class T> struct Frame {
    double center[3],origin[3],rotation[3][3],scale;
    double vertex[3][3],inward[3][3],bend[7];          // for route
    T R[3][3],alpha,orientation;                       // rotation, scale and the side of the normals
    T end[3][3],q[3];                                  // vertices and mean normal, local
    T edge[ng][3],deriv[ng][3];                        // edge nodes and dx/dt, local
    T x[nv][3],n[nv][3];                               // local nodes and oriented unit normals
    T y[nv][3],normal[nv][3],weight[nv];               // x-center, supplied normals, sw/(4 pi), global axes
    T size;                                            // largest |y|
};

// Of the VR8 rule, all from values at its nodes: corners(node,vertex), and p(node,.) and
// dp(node,.) to the edge nodes 3->1, 1->2, 2->3 and to d/dt.
struct Reference { const double *weight,(*corners)[3],(*edge_p)[ng],(*edge_dp)[ng]; double on_surface; };

// One patch: the nodes, and the Jacobian times the normal. Vertices and edges can be null
// and then come from the nodes.
struct Nodes { const double *sx,*jn,*vertices,*edge,*deriv; };

// Frame, edges and routing data. False if the patch is degenerate.
__device__ inline bool frame(const Reference& t,Nodes g,Frame<double>& p)
{
    using std::sqrt; using std::fabs;
    double sum=0,mean[3]={0,0,0},snx[nv][3],sw[nv];
    for(int i=0;i<nv;++i) {
        const double a=sqrt(dot(g.jn+3*i,g.jn+3*i));
        if(!(a>0)) return false;
        sw[i]=t.weight[i]*a;
        sum+=sw[i];
        for(int k=0;k<3;++k) { snx[i][k]=g.jn[3*i+k]/a; mean[k]+=snx[i][k]; }
    }
    double q=1/sqrt(dot(mean,mean));
    for(int k=0;k<3;++k) mean[k]*=q;
    const double *x0=g.sx;
    for(int v=0;v<3;++v) for(int k=0;k<3;++k) {
        if(g.vertices) { p.vertex[v][k]=g.vertices[3*v+k]; continue; }
        double s=0;
        for(int i=0;i<nv;++i) s+=t.corners[i][v]*(g.sx[3*i+k]-x0[k]);
        p.vertex[v][k]=s+x0[k];
    }
    double u[3],v[3],e3[3],e1[3],e2[3],c0[3];
    for(int k=0;k<3;++k) {
        u[k]=p.vertex[1][k]-p.vertex[0][k]; v[k]=p.vertex[2][k]-p.vertex[0][k];
        c0[k]=(p.vertex[0][k]+p.vertex[1][k]+p.vertex[2][k])/3;
    }
    cross(u,v,e3);
    const double area2=dot(e3,e3);
    if(!(area2>0)) return false;
    for(int e=0;e<3;++e) {
        double w[3];
        for(int k=0;k<3;++k) w[k]=p.vertex[(e+1)%3][k]-p.vertex[e][k];
        cross(e3,w,p.inward[e]);
        for(int k=0;k<3;++k) p.inward[e][k]/=area2;
    }
    q=1/sqrt(area2);
    for(int k=0;k<3;++k) e3[k]*=q;
    for(int k=0;k<3;++k) e1[k]=p.vertex[0][k]-c0[k];
    q=1/sqrt(dot(e1,e1));
    for(int k=0;k<3;++k) e1[k]*=q;
    cross(e3,e1,e2);
    constexpr double offset=1.25;
    double lowest=0;
    for(int i=0;i<nv;++i) {
        const double d[3]={g.sx[3*i]-c0[0],g.sx[3*i+1]-c0[1],g.sx[3*i+2]-c0[2]};
        const double h=dot(e3,d);
        if(h<lowest) lowest=h;
    }
    const double alpha=offset/sqrt(2*sum);
    for(int k=0;k<3;++k) {
        p.rotation[0][k]=e1[k]; p.rotation[1][k]=e2[k]; p.rotation[2][k]=e3[k];
        p.origin[k]=c0[k]+offset*lowest*e3[k];
        p.center[k]=c0[k];
    }
    p.scale=alpha;
    p.alpha=alpha;
    const double sign=dot(e3,mean)<0 ? -1.:1.;
    p.orientation=sign;
    for(int a=0;a<3;++a) for(int k=0;k<3;++k) p.R[a][k]=p.rotation[a][k];
    for(int a=0;a<3;++a) p.q[a]=sign*dot(p.rotation[a],mean);
    const auto local=[&](const double *x,double *y) {
        const double d[3]={x[0]-p.origin[0],x[1]-p.origin[1],x[2]-p.origin[2]};
        for(int a=0;a<3;++a) y[a]=alpha*dot(p.rotation[a],d);
    };
    double w[3],size2=0;
    for(int e=0;e<3;++e) { local(p.vertex[e],w); for(int a=0;a<3;++a) p.end[e][a]=w[a]; }
    for(int i=0;i<nv;++i) {
        local(g.sx+3*i,w);
        double d2=0;
        for(int a=0;a<3;++a) {
            const double d=g.sx[3*i+a]-p.center[a];
            d2+=d*d;
            p.x[i][a]=w[a];
            p.n[i][a]=sign*dot(p.rotation[a],snx[i]);
            p.y[i][a]=d;
            p.normal[i][a]=snx[i][a];
        }
        p.weight[i]=inv4pi*sw[i];
        if(d2>size2) size2=d2;
    }
    p.size=sqrt(size2);

    // Edges in local coordinates
    for(int j=0;j<ng;++j) {
        double y[3],d[3];
        for(int k=0;k<3;++k) {
            if(g.edge) { y[k]=g.edge[3*j+k]; d[k]=g.deriv[3*j+k]; continue; }
            double s=0,r=0;
            for(int i=0;i<nv;++i) { const double h=g.sx[3*i+k]-x0[k]; s+=t.edge_p[i][j]*h; r+=t.edge_dp[i][j]*h; }
            y[k]=s+x0[k]; d[k]=r;
        }
        local(y,p.edge[j]);
        for(int a=0;a<3;++a) p.deriv[j][a]=alpha*dot(p.rotation[a],d);
    }

    // Height of the surface over the vertex plane, quadratic in the barycentric coordinates.
    double G[3][3]={},b[3]={},c[3][3];
    for(int i=0;i<nv;++i) {
        double l[3],d[3];
        for(int e=0;e<3;++e) { for(int k=0;k<3;++k) d[k]=g.sx[3*i+k]-p.vertex[e][k]; l[e]=dot(p.inward[e],d); }
        for(int k=0;k<3;++k) d[k]=g.sx[3*i+k]-p.vertex[0][k];
        const double r[3]={l[1]*l[2],l[2]*l[0],l[0]*l[1]},h=dot(e3,d);
        for(int e=0;e<3;++e) { b[e]+=h*r[e]; for(int k=0;k<3;++k) G[e][k]+=r[e]*r[k]; }
    }
    for(int e=0;e<3;++e) cross(G[(e+1)%3],G[(e+2)%3],c[e]);
    const double det=dot(G[0],c[0]);
    double most=1e-9*sqrt(dot(u,u));
    for(int e=0;e<3;++e) { p.bend[e]=e3[e]; p.bend[3+e]=dot(b,c[e])/det; if(fabs(p.bend[3+e])>most) most=fabs(p.bend[3+e]); }
    p.bend[6]=t.on_surface*most/4;
    return true;
}

// True if the CPU would cut the patch into pieces: normals at two vertices more than
// 40 degrees apart, or a rise over the vertex plane above 0.2 of the shortest altitude.
__device__ inline bool bent(const double (*corners)[3],const double *sx,const double *du,const double *dv)
{
    using std::sqrt; using std::fabs;
    double x[3][3]={},u[3][3]={},v[3][3]={},n[3][3],plane[3],gap=0,longest=0,height=0;
    for(int c=0;c<3;++c) {
        for(int i=0;i<nv;++i) for(int k=0;k<3;++k) {
            x[c][k]+=corners[i][c]*(sx[3*i+k]-sx[k]);
            u[c][k]+=corners[i][c]*du[3*i+k];
            v[c][k]+=corners[i][c]*dv[3*i+k];
        }
        cross(u[c],v[c],n[c]);
        const double q=1/sqrt(dot(n[c],n[c]));
        for(int k=0;k<3;++k) n[c][k]*=q;
    }
    for(int c=0;c<3;++c) {
        const int f=(c+1)%3;
        const double a[3]={n[f][0]-n[c][0],n[f][1]-n[c][1],n[f][2]-n[c][2]},b[3]={x[f][0]-x[c][0],x[f][1]-x[c][1],x[f][2]-x[c][2]};
        if(dot(a,a)>gap) gap=dot(a,a);
        if(dot(b,b)>longest) longest=dot(b,b);
    }
    const double a[3]={x[1][0]-x[0][0],x[1][1]-x[0][1],x[1][2]-x[0][2]},b[3]={x[2][0]-x[0][0],x[2][1]-x[0][1],x[2][2]-x[0][2]};
    cross(a,b,plane);
    const double area=sqrt(dot(plane,plane));
    for(int i=0;i<nv;++i) {
        const double d[3]={sx[3*i]-sx[0]-x[0][0],sx[3*i+1]-sx[1]-x[0][1],sx[3*i+2]-sx[2]-x[0][2]};
        const double h=fabs(dot(plane,d))/area;
        if(h>height) height=h;
    }
    constexpr double normal_gap=.68404028665133746609;     // 2 sin(20 degrees)
    return gap>normal_gap*normal_gap || height*sqrt(longest)>.2*area;
}
}
