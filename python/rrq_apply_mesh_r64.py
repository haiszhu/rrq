import numpy as np
from _rrq_mod import rrq_copy_in_r64, rrq_copy_out_r64
from rrq_apply_r64 import *                  # with the steps it imports: both use the same versions


def rrq_apply_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,nout,tnx=None):
    """matlab/rrq_apply_mesh_r64.m: group of patches ops. tnx, the target normals, only for Stokes SLPn and DLPn.

    flow 1: patch by patch, on the CPU. Each patch goes through all steps before the next one starts.
    flow 2: step by step, on the CPU or the GPU, as plan.device says. Each step takes all patches at once."""
    if tnx is None: tnx = np.zeros((3,nt),order='F')

    if flow == 1:
        pot, info = np.zeros((nout,nt),order='F'), 0
        for p in range(npatches):
            ids = local_targets[local_start[p]-1:local_start[p+1]-1]
            self = self_patch[ids-1] == p+1
            ud,info = rrq_apply_r64(ikernel,zk,ref,len(ids),tx[:,ids-1],self,nv,sx[:,:,p],snx[:,:,p],sw[:,p],
                rts[:,:,p],rps[:,:,p],r_vert[:,:,p],ne,sxbd[:,:,:,p],sxbd_deriv[:,:,:,p],nin,sigma[:,:,p],nout,tnx[:,ids-1])
            if info != 0: return pot, info
            pot[:,ids-1] += ud
        return pot, info

    if flow == 2:
        device = plan.device          # 0 CPU, 1 GPU

        # on the CPU: cut the high aspect ratio patches; the pieces are more patches in the group, nh in all
        self = self_patch[local_targets-1] == np.repeat(np.arange(1,npatches+1),np.diff(local_start))
        nh,start,m,ids,self,hself,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,hsigma = rrq_har_r64(ref,npatches,local_start,npair,local_targets,self,
            nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma)

        # copy in once; on a GPU these are addresses from here on, on the CPU nothing is copied
        start,htx,htnx,self,hself,hx,hnx,hw,hts,hps,hvert,hxbd,hxbd_deriv,hsigma = rrq_copy_in_r64(device,nh,start,m,tx[:,ids-1],tnx[:,ids-1],self,hself,
            nv,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,nin,hsigma)

        # 2. route targets before interpolating
        group,ptr,mid_ids = pg_route_r64(ikernel,ref,device,nh,start,m,htx,self,hself,nv,hx,hts,hps,hvert,0,None,None,htnx)
        # 1. finer nodes on occupied levels
        n,x,nx,w,rho,pack = pg_interpolate_r64(ikernel,ref,device,nh,nv,hx,hnx,hts,hps,nin,hsigma,ptr)

        # 3. far enough: sum over the finer nodes
        u = lp_direct_r64(ikernel,zk,ref,device,nh,start,m,htx,group,n,x,nx,w,nin,rho,nout,htnx,ptr,mid_ids,pack)

        # 4. near and on the patch: fit the density once, in each patch's own frame
        # f(nd,nv,nf,nh) has the densities to fit: the density itself, for Helmholtz times a few smooth functions; back puts the results together
        nd,nf,f,back = rrq_density_r64(ikernel,zk,ref,device,nh,start,m,htx,group,nv,hx,hnx,hw,nin,hsigma)
        frame,qhat = rrq_frame_r64(ikernel,ref,device,nh,nv,hx,hnx,hw,hvert)
        nr,edge,deriv = rrq_edge_r64(ref,device,nh,nv,hx,ne,hxbd,hxbd_deriv)
        fit = qa_build_fit_r64(ikernel,ref,device,nh,frame,nv,hx,hnx,hts,hps,hvert,nr,edge,deriv,nd,nf,f)

        # 5. weights on the three edges
        rfc,troot,weff1,weff3,weff5,correction,tswap,wswap = linepot_build_ssq_weights_r64(ikernel,ref,device,nh,start,m,htx,group,nr,edge)
        weff1,weff3,weff5 = linepot_line3weights_uniform_refinement_r64(ikernel,ref,device,nh,start,m,htx,group,nr,edge,rfc,weff1,weff3,weff5)

        # 6. solid angle, with 2 pi for targets on the patch
        nmoment,moments,omega = solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref,device,nh,start,m,htx,self,hself,group,qhat,nr,edge,deriv,hvert,rfc,troot,weff1,weff3,weff5,tswap,wswap)

        # 7. edge integrals, in each patch's own frame
        nc,uc,nclose,near_ids = qa_translate_edge_integrand_r64(ikernel,ref,device,nh,start,m,htx,group,frame,qhat,nr,edge,deriv,nd,nf,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,htnx,tswap,wswap)

        # 8. put together and back to the original axes, added to u
        u = rrq_close_r64(ikernel,ref,device,nh,start,m,group,frame,qhat,nc,nf,uc,back,nout,u,nclose,near_ids)

        # wait, add up the patches' values at each target, copy out once
        return rrq_copy_out_r64(device,nt,m,ids,nout,u)

    raise ValueError('flow must be 1, patch by patch, or 2, step by step')
