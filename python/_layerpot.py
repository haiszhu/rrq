"""The compiled steps of src/layerpot16/layerpot.f90, as in matlab/layerpot.mw, on the CPU."""
from pg_launch import f8, i4, i8, info, step


def lp_direct_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,nout,tnx,ptr,ids,pack):
    """Step 3: the sum over the finer nodes, at the targets far enough for it."""
    pot = f8(None,nout,m)
    step('lp_direct_r64', f'ikernel {ikernel}, nv {ref.nv}', device, ikernel,complex(zk),ref.pg,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),n,f8(x,3,n,npatches),f8(nx,3,n,npatches),f8(w,n,npatches),
         nin,f8(rho,nin,n,npatches),nout,pot,info,f8(tnx,3,m),ptr.shape[0],i8(ptr,ptr.shape[0],npatches),i8(ids,len(ids)),pack)
    return pot


def lp_paired_matrix_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,nout,tnx,ptr,ids,pack):
    """Step 3 of the matrix: the rows of that sum."""
    far = f8(None,nout*nin*ref.nv//(1+(6 <= ikernel <= 9)),m)
    step('lp_paired_matrix_r64', f'ikernel {ikernel}, nv {ref.nv}', device, ikernel,complex(zk),ref.pg,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),n,f8(x,3,n,npatches),f8(nx,3,n,npatches),f8(w,n,npatches),
         nin,nout,far,info,f8(tnx,3,m),ptr.shape[0],i8(ptr,ptr.shape[0],npatches),i8(ids,len(ids)),pack)
    return far
