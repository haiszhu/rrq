"""The compiled steps of src/patchgeom16/patchgeom.f90, as in matlab/patchgeom.mw, on the CPU."""
from pg_launch import f8, i4, i8, info, step


def pg_interpolate_r64(ikernel,ref,device,npatches,nv,sx,snx,rts,rps,nin,sigma,ptr):
    """Step 1: finer nodes on every patch, with the density on them. With nin = 0 only the nodes."""
    n = int(ref.n[ikernel-1,int(device != 0)])
    # For order 4 Laplace DLP pack holds the origin and the apply dipoles. The matrix uses centered x and weighted nx.
    packed = (nv == 10 and ikernel == 1)*npatches*(1+n if nin > 0 else 1)
    x, nx, w, rho, pack = f8(None,3,n,npatches), f8(None,3,n,npatches), f8(None,n,npatches), f8(None,nin,n,npatches), f8(None,8,packed)
    step('pg_interpolate_r64', f'ikernel {ikernel}, nv {nv}', device, ikernel,ref.pg,device,npatches,nv,f8(sx,3,nv,npatches),
         f8(snx,3,nv,npatches),f8(rts,3,nv,npatches),f8(rps,3,nv,npatches),nin,f8(sigma,nin,nv,npatches),n,x,nx,w,rho,info,
         ptr.shape[0],i8(ptr,ptr.shape[0],npatches),pack)
    return n, x, nx, w, rho, pack


def pg_route_r64(ikernel,ref,device,npatches,local_start,m,tx,self,hself,nv,sx,rts,rps,r_vert,n,x,w,tnx):
    """Step 2: sort the targets of each patch: up to 2 far enough, 3 near, 4 on the patch. With n = 0 also the lists ptr and ids."""
    nptr = int(ref.nptr[ikernel-1]) if n == 0 else 0
    group, ptr, ids = i4(None,m), i8(None,nptr,npatches), i8(None,(nptr > 0)*m)
    step('pg_route_r64', f'ikernel {ikernel}, nv {nv}', device, ikernel,ref.pg,device,npatches,i8(local_start,npatches+1),i8(m),
         f8(tx,3,m),i4(self,m),i4(hself,m),nv,f8(sx,3,nv,npatches),f8(rts,3,nv,npatches),f8(rps,3,nv,npatches),
         f8(r_vert,3,3,npatches),n,f8(x,3,n,npatches),f8(w,n,npatches),group,info,f8(tnx,3,m),nptr,ptr,ids)
    return group, ptr, ids
