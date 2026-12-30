// Order 4: the frame of a patch, the rule of a target and what the finer nodes come from, for device code. Frames are in FP64. The CPU
// has them in rrq_frame_r64, rrq_edge_r64, pg4_route_r64 and pg4_interpolate_r64.
#pragma once
#include "vr8.cuh"

namespace pg4 {
using pg8::dot; using pg8::cross;
constexpr int nv=10,ng=8,nq=15,levels=6;               // VR4 nodes, nodes of an edge, nodes with the five bubbles, rules

// The rules' ellipses around the edges 12, 23, 31 and the medians, and the quadric through the patch at node 1, whose heights are in
// units of 0.0003 sqrt(area). All is less node 1.
struct Quadric { float focus[6][3],over[6],along[3],across[3],up[3],bend[3],reach; bool fits; };

// The local x is scale rotation (x-origin). The z axis is the vertex plane's normal on the side of the patch's normals, and all nodes lie
// above the origin: the quaternion fits need that. orientation is the direction of the edges about it.
template<class T> struct Frame {
    double center[3],origin[3],rotation[3][3],scale,orientation;   // center is node 1
    double vertex[3][3],edge[3][ng][3];                // local: the vertices, and the edges 3->1, 1->2 and 2->3 in powers of t
    double x[nv][3],n[nv][3],du[nv][3],dv[nv][3];      // local: the nodes, normals and tangents
    double node[12][3],slope[12][3];                   // local: the edges at their four nodes, and dx/dt
    T y[nv][3],normal[nv][3],weight[nv],size;          // x-center, unit normals and weights/(4 pi), global axes, and the largest |y|
    float nodal[nq][6];                                // x-center and the Jacobian times the normal at the nodes and as bubbles
    Quadric quadric;
};

// From the caller: nodes, normals and tangents, vertices, and optional edges at the four nodes
struct Nodes { const double *sx,*snx,*du,*dv,*vertices,*edge,*deriv; };

// Tables needs hermite, hermite8, legendre, edge_p, edge_dp, foci, corners, curvature, misfit and vr_w, see launch.cuh. 0, or 1 if the patch
// is degenerate and 2 if the CPU would cut it.
template<class Tables,class T> __device__ inline int frame(const Tables& t,Nodes g,Frame<T>& p)
{
    using std::sqrt; using std::fabs;
    double mean[3]={0,0,0},c[3],u[3],v[3],e[3][3],area=0,lowest=0,size2=0,x1[nv][3],jn[nv][3];
    for(int i=0;i<nv;++i) {
        cross(g.du+3*i,g.dv+3*i,jn[i]);
        const double side=dot(jn[i],g.snx+3*i)<0 ? -1:1,a=sqrt(dot(jn[i],jn[i]));
        if(!(a>0)) return 1;
        area+=t.vr_w[i]*a;
        double d2=0;
        for(int k=0;k<3;++k) {
            jn[i][k]*=side;
            mean[k]+=jn[i][k]/a;
            x1[i][k]=g.sx[3*i+k]-g.sx[k];
            d2+=x1[i][k]*x1[i][k];
            p.y[i][k]=T(x1[i][k]); p.normal[i][k]=T(jn[i][k]/a);
        }
        p.weight[i]=T(pg8::inv4pi*t.vr_w[i]*a);
        size2=d2>size2 ? d2:size2;
    }
    p.size=T(sqrt(size2));
    for(int k=0;k<3;++k) {
        p.center[k]=g.sx[k];
        c[k]=(g.vertices[k]+g.vertices[3+k]+g.vertices[6+k])/3;
        u[k]=g.vertices[3+k]-g.vertices[k]; v[k]=g.vertices[6+k]-g.vertices[k];
        e[0][k]=g.vertices[k]-c[k];
    }
    cross(u,v,e[2]);
    const double plane=sqrt(dot(e[2],e[2])),first=sqrt(dot(e[0],e[0]));
    if(!(plane>0) || !(area>0)) return 1;
    p.orientation=dot(e[2],mean)<0 ? -1:1;
    for(int k=0;k<3;++k) { e[2][k]*=p.orientation/plane; e[0][k]/=first; }
    cross(e[2],e[0],e[1]);
    double height[nv],longest=0,rise=0;
    for(int i=0;i<nv;++i) {
        const double d[3]={g.sx[3*i]-c[0],g.sx[3*i+1]-c[1],g.sx[3*i+2]-c[2]};
        height[i]=dot(e[2],d);
        lowest=height[i]<lowest ? height[i]:lowest;
        rise=fabs(height[i])>rise ? fabs(height[i]):rise;
    }
    p.scale=1.25/sqrt(2*area);
    for(int k=0;k<3;++k) { p.origin[k]=c[k]+1.25*lowest*e[2][k]; for(int a=0;a<3;++a) p.rotation[a][k]=e[a][k]; }
    const auto turn=[&](const double *a,double s,double *b) { for(int k=0;k<3;++k) b[k]=s*dot(p.rotation[k],a); };
    const auto local=[&](const double *a,double *b) {
        const double d[3]={a[0]-p.origin[0],a[1]-p.origin[1],a[2]-p.origin[2]};
        turn(d,p.scale,b);
    };
    for(int i=0;i<nv;++i) {
        local(g.sx+3*i,p.x[i]);
        turn(jn[i],1/sqrt(dot(jn[i],jn[i])),p.n[i]);
        turn(g.du+3*i,p.scale,p.du[i]); turn(g.dv+3*i,p.scale,p.dv[i]);
    }

    // Too bent for one fit, by the rule of rrq_har_r64: normals at two vertices more than 40 degrees apart, or a rise over the vertex
    // plane, at the nodes or the middles of the edges, above 0.2 of the shortest altitude.
    double n[3][3];
    for(int k=0;k<3;++k) {
        double a[3]={0,0,0},b[3]={0,0,0},h=0,d2=0;
        for(int i=0;i<nv;++i) {
            for(int l=0;l<3;++l) { a[l]+=t.corners[k][i]*g.du[3*i+l]; b[l]+=t.corners[k][i]*g.dv[3*i+l]; }
            h+=t.foci[3+k][i]*height[i];
        }
        cross(a,b,n[k]);
        const double s=1/sqrt(dot(n[k],n[k]));
        for(int l=0;l<3;++l) { n[k][l]*=s; const double d=g.vertices[3*k+l]-g.vertices[3*((k+1)%3)+l]; d2+=d*d; }
        rise=fabs(h)>rise ? fabs(h):rise;
        longest=d2>longest ? d2:longest;
    }
    bool bent=!(rise*sqrt(longest)<=0.2*plane);
    for(int k=0;k<3;++k) bent=bent || !(dot(n[k],n[(k+1)%3])>=0.76604444311897804);         // cos 40 degrees

    // The edges: four nodes with their slopes, the caller's or from the patch, and the eight that these give
    for(int k=0;k<3;++k) {
        local(g.vertices+3*k,p.vertex[k]);
        for(int j=4*k;j<4*k+4;++j) {
            double y[3],d[3];
            for(int l=0;l<3;++l) {
                if(g.edge) { y[l]=g.edge[3*j+l]; d[l]=g.deriv[3*j+l]; continue; }
                y[l]=g.sx[l]; d[l]=0;
                for(int i=0;i<nv;++i) { y[l]+=t.edge_p[j][i]*x1[i][l]; d[l]+=t.edge_dp[j][i]*x1[i][l]; }
            }
            local(y,p.node[j]);
            turn(d,p.scale,p.slope[j]);
        }
        for(int l=0;l<3;++l) {
            double y[ng],a[ng];
            for(int i=0;i<ng;++i) {
                y[i]=0;
                for(int j=0;j<4;++j) y[i]+=t.hermite8[i][j]*p.node[4*k+j][l]+t.hermite8[i][4+j]*p.slope[4*k+j][l];
            }
            for(int i=0;i<ng;++i) { a[i]=0; for(int j=0;j<ng;++j) a[i]+=t.legendre[i][j]*y[j]; }
            const double s[ng]={a[0]-.5*a[2]+.375*a[4]-.3125*a[6],a[1]-1.5*a[3]+1.875*a[5]-2.1875*a[7],
                1.5*a[2]-3.75*a[4]+6.5625*a[6],2.5*a[3]-8.75*a[5]+19.6875*a[7],4.375*a[4]-19.6875*a[6],
                7.875*a[5]-43.3125*a[7],14.4375*a[6],26.8125*a[7]};
            for(int i=0;i<ng;++i) p.edge[k][i][l]=s[i];
        }
    }

    // What the finer nodes come from: the positions of degree 4 by nodes and slopes, and the normals of the nodes alone.
    for(int i=0;i<nq;++i) for(int k=0;k<3;++k) {
        double s=0;
        for(int j=0;j<nv;++j) s+=t.hermite[i][j]*x1[j][k]+t.hermite[i][nv+j]*g.du[3*j+k]+t.hermite[i][2*nv+j]*g.dv[3*j+k];
        p.nodal[i][k]=float(s);
        p.nodal[i][3+k]=i<nv ? float(jn[i][k]):0.f;
    }
    // The quadric, from the tangents at node 1
    Quadric& q=p.quadric;
    double focus[6][3]={},bend[3]={0,0,0},along[3],across[3],up[3],misfit=0;
    cross(g.du,g.dv,n[0]);
    const double jacobian=sqrt(dot(n[0],n[0]));
    cross(g.dv,n[0],along); cross(n[0],g.du,across);
    for(int k=0;k<3;++k) { along[k]/=jacobian*jacobian; across[k]/=jacobian*jacobian; up[k]=n[0][k]/(0.0003*jacobian*sqrt(.5*jacobian)); }
    for(int j=0;j<nv;++j) for(int k=0;k<3;++k) {
        for(int i=0;i<6;++i) focus[i][k]+=t.foci[i][j]*x1[j][k];
        bend[k]+=t.curvature[k][j]*dot(up,x1[j]);
    }
    for(int j=0;j<nv;++j) {
        const double a=dot(along,x1[j]),b=dot(across,x1[j]),h=dot(up,x1[j])-a*(bend[0]*a+bend[1]*b)-bend[2]*b*b;
        misfit+=h*h;
    }
    q.fits=t.misfit*misfit<=2.25;
    q.reach=float(1/(0.75*jacobian));
    constexpr int from[6]={0,1,2,0,1,2},to[6]={1,2,0,5,3,4};
    for(int i=0;i<6;++i) {
        const double *a=focus[from[i]],*b=focus[to[i]],d[3]={a[0]-b[0],a[1]-b[1],a[2]-b[2]};
        q.over[i]=float((i<3 ? 1:.5)/sqrt(dot(d,d)));
        for(int k=0;k<3;++k) q.focus[i][k]=float(focus[i][k]);
    }
    for(int k=0;k<3;++k) { q.along[k]=float(along[k]); q.across[k]=float(across[k]); q.up[k]=float(up[k]); q.bend[k]=float(bend[k]); }
    return bent ? 2:0;
}

// The class of a target d less node 1: the first rule whose ellipses all exclude it, 0 to 5, or 6 for near. A target nearer to the quadric
// than max(1, (d^2/(0.75 J))^2) takes the cuts surface. For the Stokes SLPn, tilt, its normal n has to be the quadric's too.
template<bool tilt> __device__ inline int route(const Quadric& q,const float *cut,const float *surface,const float *d,const float *n)
{
    constexpr int from[6]={0,1,2,0,1,2},to[6]={1,2,0,5,3,4};
    float r[6],ratio=INFINITY;
    for(int k=0;k<6;++k) { const float x=d[0]-q.focus[k][0],y=d[1]-q.focus[k][1],z=d[2]-q.focus[k][2]; r[k]=sqrtf(x*x+y*y+z*z); }
    for(int k=0;k<6;++k) ratio=fminf(ratio,(k<3 ? 0.f:.5f)+(r[from[k]]+r[to[k]])*q.over[k]);
    const float a=dot(d,q.along),b=dot(d,q.across),pa=q.bend[0]*a+q.bend[1]*b,pb=q.bend[2]*b;
    const float far=dot(d,d)*q.reach,w=fmaxf(1,far*far);
    bool on=q.fits && fabsf(dot(d,q.up)-a*pa-b*pb)<=w;
    if constexpr(tilt) if(on) {
        const float ga=pa+q.bend[0]*a,gb=pb+q.bend[2]*b+q.bend[1]*a,s=0.01f*w;
        float g[3];
        for(int k=0;k<3;++k) g[k]=q.up[k]-ga*q.along[k]-gb*q.across[k];
        const float ng=dot(n,g);
        on=!(s<1) || ng*ng>=(1-s*s)*dot(g,g);
    }
    const float *limit=on ? surface:cut;
    int c=0;
    while(c<levels && ratio<=limit[c]) ++c;
    return c;
}
}
