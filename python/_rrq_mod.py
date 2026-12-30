"""The compiled steps of src/rrq_mod.f90 and the copies of src/rrq_device.f90, as in matlab/rrq_mod.mw, on the CPU.
Loads the library of make -C src python, and finds the bridges of the other libraries."""
import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path += [str(root/'external'/lib/'python') for lib in ('QuatApproximation','LineQuaaadrature')]
import pg_launch
from pg_launch import call, f8, i4, i8, info, step
pg_launch.library = ctypes.CDLL(str(root/'build/rrq/librrq_wrap.so'))


def rrq_density_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,nv,sx,snx,sw,nin,sigma):
    """Step 4: the densities to fit, f, and what puts their results together again, back."""
    nd, nf, nback = int(ref.nd[ikernel-1]), np.array(ref.nf[ikernel-1],np.int32), int(ref.nback[ikernel-1])
    f, back = f8(None,nd,nv,int(nf),npatches), f8(None,nback,m)
    step('rrq_density_r64', f'ikernel {ikernel}, nv {nv}', device, ikernel,complex(zk),ref.address,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),nv,f8(sx,3,nv,npatches),f8(snx,3,nv,npatches),f8(sw,nv,npatches),
         nin,f8(sigma,nin,nv,npatches),nd,nf,f,back,info)
    nf = int(nf)                                              # Fortran has packed them to the number there is
    return nd, nf, f.ravel('F')[:nd*nv*nf*npatches].reshape(nd,nv,nf,npatches,order='F'), back


def rrq_frame_r64(ikernel,ref,device,npatches,nv,sx,snx,sw,r_vert):
    """Step 4: the frame of each patch, and the direction of its normals."""
    frame, qhat = f8(None,13,npatches), f8(None,3,npatches)
    step('rrq_frame_r64', f'ikernel {ikernel}, nv {nv}', device, ikernel,ref.address,device,npatches,nv,f8(sx,3,nv,npatches),
         f8(snx,3,nv,npatches),f8(sw,nv,npatches),f8(r_vert,3,3,npatches),frame,qhat,info)
    return frame, qhat


def rrq_edge_r64(ref,device,npatches,nv,sx,ne,sxbd,sxbd_deriv):
    """Step 4: the nodes and tangents of the three edges."""
    nr = ref.nr
    edge, deriv = f8(None,3,nr,3,npatches), f8(None,3,nr,3,npatches)
    step('rrq_edge_r64', f'nv {nv}', device, ref.address,device,npatches,nv,f8(sx,3,nv,npatches),ne,f8(sxbd,3,ne,3,npatches),
         f8(sxbd_deriv,3,ne,3,npatches),nr,edge,deriv,info)
    return nr, edge, deriv


def rrq_close_r64(ikernel,ref,device,npatches,local_start,m,group,frame,qhat,nc,nf,uc,back,nout,pot,nclose,near_ids):
    """Step 8: the results put together and turned back to the original axes, added to pot."""
    pot = f8(pot,nout,m).copy('F')
    step('rrq_close_r64', f'ikernel {ikernel}, nv {ref.nv}', device, ikernel,ref.address,device,npatches,i8(local_start,npatches+1),
         i8(m),i4(group,m),f8(frame,13,npatches),f8(qhat,3,npatches),nc,nf,f8(uc,nc,nf,m),f8(back,int(ref.nback[ikernel-1]),m),
         nout,pot,info,npatches,i8(nclose,npatches),i8(near_ids,m))
    return pot


def rrq_close_matrix_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,frame,qhat,nv,sx,snx,sw,P,nin,far,nc,near,nout,A,
        nclose,near_ids,inplace):
    """Step 8 of the matrix: the rows, back to the original axes and the whole patch, added to A. A = 0 to start. With inplace step
    3 has already started A."""
    na = nout*nin*nv//(1+(6 <= ikernel <= 9))
    A = f8(None,na,m) if np.ndim(A) == 0 else f8(A,na,m).copy('F')
    step('rrq_close_matrix_r64', f'ikernel {ikernel}, nv {nv}', device, ikernel,complex(zk),ref.address,device,npatches,
         i8(local_start,npatches+1),i8(m),f8(tx,3,m),i4(group,m),f8(frame,13,npatches),f8(qhat,3,npatches),nv,f8(sx,3,nv,npatches),
         f8(snx,3,nv,npatches),f8(sw,nv,npatches),f8(P,nv,nv,npatches),nin,f8(far,na,m),nc,
         f8(near,nc*int(ref.nd[ikernel-1])*nv,m),nout,A,info,npatches,i8(nclose,npatches),i8(near_ids,m),int(inplace))
    return f8(A,nout*m,na//nout) if npatches == 1 else A      # one patch: a row for each target and component


def rrq_reference_r64(nv):
    """The tables of one order: nv = 136, 36 or 10 nodes on a patch, for order 16, 8 or 4. ref has the addresses of the compiled
    tables, one for each library, the sizes of what the steps return, for kernel k in entry k-1, and part, the nodes that each list of
    targets sums over, as in pg_tables. uv and w are the nodes and weights on the triangle."""
    ref, edge, size, part = i8(None,5), i4(None,3), i4(None,13,12), i4(None,3,3,6,13)
    uv, w = f8(None,2,nv), f8(None,nv)
    status = call('rrq_reference_r64_wrap',nv,ref,edge,size,part,uv,w,info)
    if status != 0: raise RuntimeError(f'rrq_reference_r64: info = {status}')
    address, pg, qa, linepot, solidangle = ref
    nr, ng, ncorr = map(int,edge)
    return SimpleNamespace(address=address,pg=pg,qa=qa,linepot=linepot,solidangle=solidangle,nv=nv,nr=nr,ng=ng,ncorr=ncorr,
        n=size[:,[0,7]],nd=size[:,1],nf=size[:,2],nc=size[:,3],nfit=size[:,[4,8]],nmap=size[:,5],nback=size[:,6],nmoment=size[:,9],
        nptr=size[:,10],inplace=size[:,11] != 0,part=part,uv=uv,w=w)


def rrq_har_r64(ref,npatches,local_start,m,ids,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma):
    """Cut the high aspect ratio patches into pieces, on the CPU: nh patches with hm targets."""
    def shapes(n): return (3,nv,n),(3,nv,n),(nv,n),(3,nv,n),(3,nv,n),(3,3,n),(3,ne,3,n),(3,ne,3,n),(nin,nv,n)
    patches = [f8(x,*s) for x,s in zip((sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,sigma),shapes(npatches))]
    nh, hm = np.zeros((),np.int32), np.zeros((),np.int64)
    for fetch in range(2):                                    # the first call cuts, the second fetches the pieces
        n, k = int(nh), int(hm)
        lists, pieces = [i8(None,n+1),i4(None,k),i4(None,k),i4(None,k)], [f8(None,*s) for s in shapes(n)]
        status = call('rrq_har_r64_wrap',ref.address,npatches,i8(local_start,npatches+1),i8(m),i4(ids,m),i4(self,m),nv,*patches[:6],ne,
                      *patches[6:8],nin,patches[8],fetch,nh,hm,*lists,*pieces,info)
        if status != 0: raise RuntimeError(f'rrq_har_r64: info = {status}')
        if nh == npatches: break                              # nothing is cut
    if nh == npatches: lists, pieces = [local_start,ids,self,self], patches
    start, hids, pself, hself = lists
    return int(nh), start, int(hm), hids, pself, hself, *pieces[:6], ne, *pieces[6:]


def rrq_copy_in_r64(device,npatches,local_start,m,tx,tnx,self,hself,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma):
    """Copy a group's inputs to the GPU, once. On the CPU nothing is copied."""
    if device != 0: step('rrq_copy_in_r64',f'nv {nv}',device)
    return local_start, tx, tnx, self, hself, sx, snx, sw, rts, rps, r_vert, sxbd, sxbd_deriv, sigma


def rrq_copy_out_r64(device,nt,m,ids,nout,u):
    """Wait, add up the patches' values at each target, and copy them out, once."""
    pot = f8(None,nout,nt)
    step('rrq_copy_out_r64',f'nout {nout}',device,device,nt,i8(m),i4(ids,m),nout,f8(u,nout,m),pot,info)
    return pot, 0
