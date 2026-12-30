import numpy as np
from _rrq_mod import rrq_har_r64, rrq_frame_r64, rrq_edge_r64, rrq_close_matrix_r64
from _patchgeom import pg_route_r64, pg_interpolate_r64
from _layerpot import lp_paired_matrix_r64
from _quatapprox import qa_build_fit_map_r64, qa_edge_translate_r64
from _line3_weights import linepot_build_ssq_weights_r64, linepot_line3weights_uniform_refinement_r64
from _asvestas_solid_angle import solidangle_evaluate_solid_angle_integral_fast_r64


def rrq_matrix_r64(ikernel,zk,ref,m,tx,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,nout,tnx=None):
    """matlab/rrq_matrix_r64.m: per patch ops, therefore device cpu is assumed. tnx, the target normals, only for Stokes SLPn and DLPn."""
    # cut a high aspect ratio patch into nh pieces, with the unit densities on them; nh = 1 if it is not cut
    nh,start,_,_,_,hself,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,hP = rrq_har_r64(ref,1,[1,m+1],m,range(1,m+1),self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nv,np.eye(nv))

    inplace = nh == 1 and ref.inplace[ikernel-1]
    A = 0
    for h in range(nh):
        on = hself[start[h]-1:start[h+1]-1]
        # 2. route targets before interpolating
        group,ptr,mid_ids = pg_route_r64(ikernel,ref,0,1,[1,m+1],m,tx,self,on,nv,hx[:,:,h],hts[:,:,h],hps[:,:,h],hvert[:,:,h],0,None,None,tnx)
        # 1. finer nodes on occupied levels
        n,x,nx,w,_,pack = pg_interpolate_r64(ikernel,ref,0,1,nv,hx[:,:,h],hnx[:,:,h],hts[:,:,h],hps[:,:,h],0,None,ptr)

        # 3. far enough: rows of the sum over the finer nodes
        far = lp_paired_matrix_r64(ikernel,zk,ref,0,1,[1,m+1],m,tx,group,n,x,nx,w,nin,nout,tnx,ptr,mid_ids,pack)
        if inplace: A = far

        # 4. near and on the patch: fit all unit densities once, in the patch's own frame
        frame,qhat = rrq_frame_r64(ikernel,ref,0,1,nv,hx[:,:,h],hnx[:,:,h],hw[:,h],hvert[:,:,h])
        nr,edge,deriv = rrq_edge_r64(ref,0,1,nv,hx[:,:,h],ne,hxbd[:,:,:,h],hxbd_deriv[:,:,:,h])
        fit = qa_build_fit_map_r64(ikernel,ref,0,1,frame,nv,hx[:,:,h],hnx[:,:,h],hts[:,:,h],hps[:,:,h],hvert[:,:,h],nr,edge,deriv,nin)

        # 5. weights on the three edges
        rfc,troot,weff1,weff3,weff5,correction,tswap,wswap = linepot_build_ssq_weights_r64(ikernel,ref,0,1,[1,m+1],m,tx,group,nr,edge)
        weff1,weff3,weff5 = linepot_line3weights_uniform_refinement_r64(ikernel,ref,0,1,[1,m+1],m,tx,group,nr,edge,rfc,weff1,weff3,weff5)

        # 6. solid angle, with 2 pi for targets on the patch
        nmoment,moments,omega = solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref,0,1,[1,m+1],m,tx,self,on,group,qhat,nr,edge,deriv,hvert[:,:,h],rfc,troot,weff1,weff3,weff5,tswap,wswap)

        # 7. rows of the edge integrals, in the patch's own frame
        nc,near,nclose,near_ids = qa_edge_translate_r64(ikernel,ref,0,1,[1,m+1],m,tx,group,frame,qhat,nr,edge,deriv,nin,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,tnx,tswap,wswap)

        # 8. back to the original axes and the whole patch's nodes, added to A
        A = rrq_close_matrix_r64(ikernel,zk,ref,0,1,[1,m+1],m,tx,group,frame,qhat,nv,hx[:,:,h],hnx[:,:,h],hw[:,h],hP[:,:,h],nin,far,nc,near,nout,A,nclose,near_ids,inplace)
    return A, 0
