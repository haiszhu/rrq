"""Step 3 in PyTorch, with the arguments and results of the compiled one in _layerpot.py, for every kernel and order."""
from functools import cache
import numpy as np
import torch
import lp_operators as o
from pg_interpolate_r64 import pg_tables_r64, reverse
from lp_generate import python_sum

kernels = [(K,o.lap3d[K]) for K in ('DLP','SLPn','SLP','DLPn','DLPnn')]+[(K,o.helm3d[K],o.helm3d_small[K]) for K in ('DLP','SLP','SLPn','DLPn')]+[
    (K,o.sto3d[K]) for K in ('DLP','SLP','SLPn','DLPn')]                              # ikernel 1 to 13
total = cache(lambda ikernel: python_sum(*kernels[ikernel-1]))


def lp_direct_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,nout,tnx,ptr,ids,pack):
    """Step 3: sum_j K(t-x_j) w_j rho_j over the finer nodes, at the targets far enough for it."""
    t, group = reverse(tx), torch.as_tensor(group)
    count = torch.diff(torch.as_tensor(local_start)).to(t.device)
    patch = torch.repeat_interleave(torch.arange(npatches,device=t.device),count,output_size=m)
    if pack.shape[1] > 0:                                     # step 1 made dipoles [s,|s|^2,-d/2,-s.d] from an origin
        nodes = reverse(pack).reshape(npatches,1+n,8)
        t = (t-nodes[patch,0,:3]-nodes[patch,0,4:7]).to(nodes)
        x, nx, q = nodes[:,1:,:3], nodes[:,1:,4:7], nodes.new_tensor(-8*torch.pi).expand(npatches,n,1)
    else:
        x, nx, q = reverse(x), reverse(nx), reverse(w)[:,:,None]*reverse(rho)
    a = t if tnx is None else reverse(tnx).to(t)
    pot, lists = t.new_zeros(m,nout), pg_tables_r64(ikernel,ref,t).lists
    for ranges in dict.fromkeys(lists):                       # lists with the same nodes make one sum
        l = [i+3-len(lists) for i in range(len(lists)) if lists[i] == ranges]     # the group of list i+1
        i = torch.nonzero((group >= l[0])&(group <= l[-1]))[:,0]
        if len(i) == 0: continue
        for first, last in ranges: pot[i] += total(ikernel)(t[i],x[:,first:last],nx[:,first:last],q[:,first:last],patch[i],a[i],zk)
    return reverse(pot).numpy() if isinstance(pack,np.ndarray) else reverse(pot)
