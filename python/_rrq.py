"""The compiled mesh of src/rrq.f90 and its plan, as in matlab/rrq.mw, on the CPU."""
from types import SimpleNamespace
import numpy as np
from _rrq_mod import call, f8, i4, i8, info
from pg_launch import c16


def rrq_create(kernel,coef,zk,patches,targets,device='cpu',precision='double'):
    """A plan for the local part of a whole mesh, with the arguments of matlab/rrq.mw. patches has sx, snx, sw, rts, rps, r_vert, sxbd
    and sxbd_deriv, and targets has tx, patch and, for Stokes traction, tnx. Free the plan with rrq_destroy. info is as in
    src/rrq_device.f90, and message says why there is no plan."""
    kernel, coef, zk = np.atleast_1d(kernel), np.atleast_1d(coef), np.atleast_1d(zk)
    nl, (_, nv, npatches), nt = len(kernel), patches.sx.shape, targets.tx.shape[1]
    sxbd, sxbd_deriv = getattr(patches,'sxbd',None), getattr(patches,'sxbd_deriv',None)
    ne = 0 if sxbd is None else sxbd.shape[1]
    tnx = getattr(targets,'tnx',None)
    nn = 0 if tnx is None else tnx.shape[1]
    text, bits = [ord(c) for c in device], {'double': 64, 'single': 32}[precision]
    address, ball, npair, message = i8(None), f8(None,4,npatches), i8(None), i4(None,256)
    status = call('rrq_create',nl,i4(kernel,nl),c16(coef,nl),c16(zk,nl),npatches,nv,ne,f8(patches.sx,3,nv,npatches),
        f8(patches.snx,3,nv,npatches),f8(patches.sw,nv,npatches),f8(patches.rts,3,nv,npatches),f8(patches.rps,3,nv,npatches),
        f8(patches.r_vert,3,3,npatches),f8(sxbd,3,ne,3,npatches),f8(sxbd_deriv,3,ne,3,npatches),nt,nn,f8(targets.tx,3,nt),f8(tnx,3,nn),
        i4(targets.patch,nt),len(text),i4(text,len(text)),bits,256,address,ball,npair,info,message)
    c = 1+(6 <= kernel[0] <= 9)                               # reals in one number
    nout = (1,3,1,3,6,1,1,3,3,3,3,3,3)[kernel[0]-1]
    plan = SimpleNamespace(address=address,device=int(not device.startswith('cpu')),npatches=npatches,nv=nv,nt=nt,npair=int(npair),
        nin=int(c*(3 if kernel[0] >= 10 else 1)),nout=int(c*nout))
    return plan, ball, status, ''.join(map(chr,message[message > 0]))


def rrq_apply_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow,nv,sx,snx,sw,rts,rps,
        r_vert,ne,sxbd,sxbd_deriv,nin,sigma,nout,tnx=None):
    """The local potential pot(nout,nt) of the density sigma(nin,nv,npatches), by the compiled loop over patches."""
    pot = f8(None,nout,nt)
    status = call('rrq_apply_mesh_r64_wrap',ikernel,complex(zk),ref.address,nt,f8(tx,3,nt),i4(self_patch,nt),npatches,
        i8(local_start,npatches+1),i8(npair),i4(local_targets,npair),plan.address,flow,nv,f8(sx,3,nv,npatches),f8(snx,3,nv,npatches),
        f8(sw,nv,npatches),f8(rts,3,nv,npatches),f8(rps,3,nv,npatches),f8(r_vert,3,3,npatches),ne,f8(sxbd,3,ne,3,npatches),
        f8(sxbd_deriv,3,ne,3,npatches),nin,f8(sigma,nin,nv,npatches),nout,pot,info,f8(tnx,3,nt))
    return pot, status


def rrq_matrix_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow,nv,sx,snx,sw,rts,rps,
        r_vert,ne,sxbd,sxbd_deriv,nin,nout,tnx=None):
    """The local matrix, one block per patch in the vector A."""
    A = f8(None,nout*nin*nv//(1+(6 <= ikernel <= 9))*npair)
    status = call('rrq_matrix_mesh_r64_wrap',ikernel,complex(zk),ref.address,nt,f8(tx,3,nt),i4(self_patch,nt),npatches,
        i8(local_start,npatches+1),i8(npair),i4(local_targets,npair),plan.address,flow,nv,f8(sx,3,nv,npatches),f8(snx,3,nv,npatches),
        f8(sw,nv,npatches),f8(rts,3,nv,npatches),f8(rps,3,nv,npatches),f8(r_vert,3,3,npatches),ne,f8(sxbd,3,ne,3,npatches),
        f8(sxbd_deriv,3,ne,3,npatches),nin,nout,A,info,f8(tnx,3,nt))
    return A, status


def rrq_destroy(plan):
    """Free the plan. Freeing it twice does nothing."""
    call('rrq_destroy',plan.address)
