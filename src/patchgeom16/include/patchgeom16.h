#ifndef PATCHGEOM16_H
#define PATCHGEOM16_H
#ifdef __cplusplus
extern "C" {
#endif
/* One source and one rule. Column-major sx,du,dv(3,136), p(m,136),
 * weight(m), x and normal(3,m), sw(m). Orientation is du cross dv. */
void pg_upsample_r64(int nv,int m,const double *sx,const double *du,const double *dv,
    const double *p,const double *weight,double *x,double *normal,double *sw,int *info);
/* Fortran reference. Column-major tx(3,n), center(3), centers(3,nb).
 * offsets(5) are zero-based subregion boundaries. All radii are squared.
 * Supply room for n IDs. Read only the first sum(counts) upon info==0.
 * Output segments are L1..L4, near, self with zero-based IDs in input order. */
void pg_ball_route_r64(int n,const double *tx,int self0,int nself,
    const double *center,double r2,const int *offsets,int nb,
    const double *centers,const double *radii2,int *counts,int *ids,int *info);
#ifdef __cplusplus
}
#endif
#endif
