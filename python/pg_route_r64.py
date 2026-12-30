"""Step 2 in PyTorch, with the arguments and results of the compiled one in _patchgeom.py, for every kernel and order."""
import ctypes
from functools import cache
import numpy as np
import torch
import pg_launch
from pg_generate import python_classify
from pg_interpolate_r64 import reverse
from pg_launch import f8, i8
from pg_operators import limits

classify = cache(python_classify)


@cache
def pg_triangle_r64(order):
    """The patch's nodes in the triangle, uv(2,nv), and edge_mid(3,nv), which takes values at them to the middle of the edges 3->1,
    1->2 and 2->3: the library's polynomials there, times the inverse of those at the nodes."""
    nv = order*(order+1)//2
    def run(name, *args): pg_launch.library['__koorn_geom_mod_MOD_'+name](*(ctypes.c_void_p(a.ctypes.data) for a in args))
    def polynomials(uv):
        out = f8(None,uv.shape[1],nv)
        run('koorn_pols_batch_r64',i8(uv.shape[1]),uv,i8(order-1),i8(nv),out)
        return out
    uv = f8(None,2,nv)
    run('get_vioreanu_nodes',i8(order-1),i8(nv),uv)
    return uv, np.linalg.solve(polynomials(uv).T,polynomials(f8([[0,.5,.5],[.5,0,.5]],2,3)).T).T


def pg_route_r64(ikernel,ref,device,npatches,local_start,m,tx,self,hself,nv,sx,rts,rps,r_vert,n,x,w,tnx):
    """Step 2: sort the targets of each patch: up to 2 far enough, 3 near, 4 on the patch. With n = 0 also the lists ptr and ids.
    On tensors it runs where they are, with the precision of the patches' nodes."""
    order = {136: 16, 36: 8, 10: 4}[nv]
    s, v, t = reverse(sx).reshape(npatches,nv,3), reverse(r_vert).reshape(npatches,3,3), reverse(tx).reshape(m,3)
    start = torch.as_tensor(local_start,device=s.device)
    patch = torch.repeat_interleave(torch.arange(npatches,device=s.device),start.diff(),output_size=m)
    tables = [torch.as_tensor(np.ascontiguousarray(a)).to(s) for a in (*pg_triangle_r64(order),np.array(limits(order))[ikernel-1].T)]
    group = classify(order,ikernel)(*tables,s,v,t,patch)
    group = group.masked_fill(torch.as_tensor(hself,device=s.device).bool(),4).int()

    lists = int(ref.nptr[ikernel-1])-1 if n == 0 else 0        # the groups up to 4, the first of them 5-lists
    ptr, ids = start.new_zeros(npatches,0), start.new_zeros(0)
    if lists > 0:
        key = patch*lists+group+lists-5
        count = torch.bincount(key,minlength=npatches*lists).reshape(npatches,lists)
        ptr = torch.cat([start[:-1,None],start[:-1,None]+count.cumsum(1)],1)-1
        ids = torch.argsort(key,stable=True)+1
    out = group, reverse(ptr), ids
    return tuple(a.numpy() for a in out) if isinstance(tx,np.ndarray) else out
