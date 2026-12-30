function [A,info] = rrq_matrix_r64(ikernel,zk,ref,m,tx,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,nout,tnx)
% per patch ops, therefore device cpu is assumed
if nargin < 19, tnx = []; end   % target normals, only for Stokes SLPn and DLPn

% cut a high aspect ratio patch into nh pieces, with the unit densities on them; nh = 1 if it is not cut
[nh,start,~,~,~,hself,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,hP] = rrq_har_r64_mex(ref,1,[1 m+1],m,1:m,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nv,eye(nv));

inplace = nh == 1 && ref.inplace(ikernel);
A = 0;
for h = 1:nh
  on = hself(start(h):start(h+1)-1);
  % 2. route targets before interpolating
  [group,ptr,mid_ids] = pg_route_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,self,on,nv,hx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h),0,[],[],tnx);
  % 1. finer nodes on occupied levels
  [n,x,nx,w,~,pack] = pg_interpolate_r64_mex(ikernel,ref,0,1,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),0,[],ptr);

  % 3. far enough: rows of the sum over the finer nodes
  far = lp_paired_matrix_r64_mex(ikernel,zk,ref,0,1,[1 m+1],m,tx,group,n,x,nx,w,nin,nout,tnx,ptr,mid_ids,pack);
  if inplace, A = far; end

  % 4. near and on the patch: fit all unit densities once, in the patch's own frame
  [frame,qhat] = rrq_frame_r64_mex(ikernel,ref,0,1,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),hvert(:,:,h));
  [nr,edge,deriv] = rrq_edge_r64_mex(ref,0,1,nv,hx(:,:,h),ne,hxbd(:,:,:,h),hxbd_deriv(:,:,:,h));
  fit = qa_build_fit_map_r64_mex(ikernel,ref,0,1,frame,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h),nr,edge,deriv,nin);

  % 5. weights on the three edges
  [rfc,troot,weff1,weff3,weff5,correction,tswap,wswap] = linepot_build_ssq_weights_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,group,nr,edge);
  [weff1,weff3,weff5] = linepot_line3weights_uniform_refinement_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,group,nr,edge,rfc,weff1,weff3,weff5);

  % 6. solid angle, with 2 pi for targets on the patch
  [nmoment,moments,omega] = solidangle_evaluate_solid_angle_integral_fast_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,self,on,group,qhat,nr,edge,deriv,hvert(:,:,h),rfc,troot,weff1,weff3,weff5,tswap,wswap);

  % 7. rows of the edge integrals, in the patch's own frame
  [nc,near,nclose,near_ids] = qa_edge_translate_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,group,frame,qhat,nr,edge,deriv,nin,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,tnx,tswap,wswap);

  % 8. back to the original axes and the whole patch's nodes, added to A
  A = rrq_close_matrix_r64_mex(ikernel,zk,ref,0,1,[1 m+1],m,tx,group,frame,qhat,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),hP(:,:,h),nin,far,nc,near,nout,A,nclose,near_ids,inplace);
end
info = 0;
end
