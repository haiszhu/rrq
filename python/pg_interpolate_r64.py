"""Step 1 in PyTorch, with the arguments and results of the compiled one in _patchgeom.py, for every kernel and order."""
from math import pi
from types import SimpleNamespace
import numpy as np
import torch
import _patchgeom
from pg_generate import dipole, python_interpolate


def reverse(x):
    """An array or tensor with its axes in the other order, x(3,nv,npatches) as x[p,j,c], and back. Nothing is copied."""
    x = torch.as_tensor(x)
    return x.permute(*range(x.ndim)[::-1])


def pg_tables_r64(ikernel, ref, like):
    """The finer nodes of all levels of a kernel, on the device and in the precision of like: P(n,nv) for the density and
    the normals, H(n,:) for the positions, from sx or from sx, rts and rps, the weights w(n), and for each list of targets its ranges of nodes [first,last).
    The compiled step is linear in these data, so its results for unit data are the columns."""
    key = ikernel, like.device, like.dtype
    tables = vars(ref).setdefault('tables',{})
    if key not in tables:
        nv = ref.nv
        k = 3*nv                                              # so many flat patches, the k-th unit in the third coordinate
        e, zero, one = np.eye(k).reshape(nv,3,k,order='F'), np.zeros((nv,k)), np.ones((nv,k))
        sx, snx, rts, rps = (np.stack(a) for a in ((zero,zero,e[:,0]),(zero,zero,one),(one,zero,e[:,1]),(zero,one,e[:,2])))
        n, x, _, w, rho, _ = _patchgeom.pg_interpolate_r64(ikernel,ref,0,k,nv,sx,snx,rts,rps,1,e[None,:,0],np.zeros((0,k)))
        P, H, w = (torch.as_tensor(a.copy()).to(like) for a in (rho[0,:,:nv],x[2],w[:,0]))
        lists = [tuple((int(a),int(b)) for _,a,b in ref.part[:,:,l,ikernel-1].T if a < b) for l in range(int(ref.nptr[ikernel-1])-3)]
        tables[key] = SimpleNamespace(P=P,H=H if H[:,nv:].any() else H[:,:nv],w=w,lists=lists)
    return tables[key]


nodes = python_interpolate()


@torch.compile(dynamic=True)
def packed(origin, x, nx, w, rho):
    """What the compiled step 3 of the order 4 Laplace DLP takes: x from the origin, normals times weight, and in pack the origin, what
    the density's precision leaves of it, and for the apply the dipoles."""
    s, d, low = (x-origin).to(w), nx*w[:,:,None], origin.to(w)
    pack = torch.cat([low,0*low[:,:,:1],(origin-low).to(w),0*low[:,:,:1]],2)
    if rho.shape[2] > 0: pack = torch.cat([pack,torch.stack(dipole(s.unbind(2),(d*rho/(4*pi)).unbind(2)),2)],1)
    return s, d, pack


def pg_interpolate_r64(ikernel,ref,device,npatches,nv,sx,snx,rts,rps,nin,sigma,ptr):
    """Step 1: finer nodes on every patch, with the density on them, up to the last one that targets need. With nin = 0 only the
    nodes. On tensors it runs where they are, with the density's precision."""
    data = [reverse(a).reshape(npatches,nv,3) for a in (sx,snx,rts,rps)]
    data.append(reverse(sigma).reshape(npatches,nv,nin) if nin > 0 else data[0][:,:,:0])
    t, ptr = pg_tables_r64(ikernel,ref,data[-1]), torch.as_tensor(ptr)
    n = max([last for ranges, used in zip(t.lists,(ptr[1:] > ptr[:-1]).any(1).tolist()) if used for _,last in ranges],default=0)
    x, nx, w, rho = nodes(t.P[:n],t.H[:n],t.w[:n],*data)
    pack = w.new_zeros(npatches,0,8)
    if (nv,ikernel) == (10,1): x, nx, pack = packed(data[0][:,:1],x,nx,w,rho)
    out = [reverse(a) for a in (x,nx,w,rho,pack.flatten(0,1))]
    return n, *([a.numpy() for a in out] if isinstance(sx,np.ndarray) else out)
