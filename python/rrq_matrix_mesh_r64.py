import numpy as np
from _rrq_mod import rrq_copy_in_r64, rrq_copy_out_r64
from rrq_matrix_r64 import *                  # with the steps it imports: both use the same versions


def rrq_matrix_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,nout,tnx=None):
    """matlab/rrq_matrix_mesh_r64.m: group of patches ops. tnx, the target normals, only for Stokes SLPn and DLPn.

    flow 1: patch by patch, on the CPU. Each patch goes through all steps before the next one starts.
    flow 2: step by step, on the CPU or the GPU, as plan.device says. Each step takes all patches at once."""
    if tnx is None: tnx = np.zeros((3,nt),order='F')

    if flow == 1:
        blocks, info = [], 0
        for p in range(npatches):
            ids = local_targets[local_start[p]-1:local_start[p+1]-1]
            self = self_patch[ids-1] == p+1
            Ap,info = rrq_matrix_r64(ikernel,zk,ref,len(ids),tx[:,ids-1],self,nv,sx[:,:,p],snx[:,:,p],sw[:,p],
                rts[:,:,p],rps[:,:,p],r_vert[:,:,p],ne,sxbd[:,:,:,p],sxbd_deriv[:,:,:,p],nin,nout,tnx[:,ids-1])
            if info != 0: return np.zeros(0), info
            blocks.append(Ap.ravel('F'))
        return np.concatenate(blocks), info        # one block per patch, one after another

    if flow == 2:
        device = plan.device          # 0 CPU, 1 GPU

        # on the CPU: cut the high aspect ratio patches, with the unit densities on them; the pieces are more patches in the group, nh in all
        # pair(m) is the place of each row in local_targets, so the pieces of one patch have the same rows
        self = self_patch[local_targets-1] == np.repeat(np.arange(1,npatches+1),np.diff(local_start))
        nh,start,m,pair,self,hself,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,hP = rrq_har_r64(ref,npatches,local_start,npair,np.arange(1,npair+1),self,
            nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nv,np.repeat(np.eye(nv)[:,:,None],npatches,2))

        # copy in once; on a GPU these are addresses from here on, on the CPU nothing is copied
        ids = local_targets[pair-1]
        start,htx,htnx,self,hself,hx,hnx,hw,hts,hps,hvert,hxbd,hxbd_deriv,hP = rrq_copy_in_r64(device,nh,start,m,tx[:,ids-1],tnx[:,ids-1],self,hself,
            nv,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,nv,hP)

        # 2. route targets before interpolating
        group,ptr,mid_ids = pg_route_r64(ikernel,ref,device,nh,start,m,htx,self,hself,nv,hx,hts,hps,hvert,0,None,None,htnx)
        # 1. finer nodes on occupied levels
        n,x,nx,w,_,pack = pg_interpolate_r64(ikernel,ref,device,nh,nv,hx,hnx,hts,hps,0,None,ptr)

        # 3. far enough: rows of the sum over the finer nodes
        inplace = nh == npatches and ref.inplace[ikernel-1]
        A = 0
        far = lp_paired_matrix_r64(ikernel,zk,ref,device,nh,start,m,htx,group,n,x,nx,w,nin,nout,htnx,ptr,mid_ids,pack)
        if inplace: A = far

        # 4. near and on the patch: fit all unit densities once, in each patch's own frame
        frame,qhat = rrq_frame_r64(ikernel,ref,device,nh,nv,hx,hnx,hw,hvert)
        nr,edge,deriv = rrq_edge_r64(ref,device,nh,nv,hx,ne,hxbd,hxbd_deriv)
        fit = qa_build_fit_map_r64(ikernel,ref,device,nh,frame,nv,hx,hnx,hts,hps,hvert,nr,edge,deriv,nin)

        # 5. weights on the three edges
        rfc,troot,weff1,weff3,weff5,correction,tswap,wswap = linepot_build_ssq_weights_r64(ikernel,ref,device,nh,start,m,htx,group,nr,edge)
        weff1,weff3,weff5 = linepot_line3weights_uniform_refinement_r64(ikernel,ref,device,nh,start,m,htx,group,nr,edge,rfc,weff1,weff3,weff5)

        # 6. solid angle, with 2 pi for targets on the patch
        nmoment,moments,omega = solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref,device,nh,start,m,htx,self,hself,group,qhat,nr,edge,deriv,hvert,rfc,troot,weff1,weff3,weff5,tswap,wswap)

        # 7. rows of the edge integrals, in each patch's own frame
        nc,near,nclose,near_ids = qa_edge_translate_r64(ikernel,ref,device,nh,start,m,htx,group,frame,qhat,nr,edge,deriv,nin,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,htnx,tswap,wswap)

        # 8. back to the original axes and the whole patch's nodes, one block per piece
        A = rrq_close_matrix_r64(ikernel,zk,ref,device,nh,start,m,htx,group,frame,qhat,nv,hx,hnx,hw,hP,nin,far,nc,near,nout,A,nclose,near_ids,inplace)

        # wait, add up the pieces of each patch, copy out once: one block per patch, one after another
        na = nout*nin*nv//(1+(6 <= ikernel <= 9))      # reals of A for each target of a patch; for Helmholtz an entry is two
        A,info = rrq_copy_out_r64(device,npair,m,pair,na,A)
        return A.ravel('F'), info

    raise ValueError('flow must be 1, patch by patch, or 2, step by step')
