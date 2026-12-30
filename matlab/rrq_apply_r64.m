function [pot,info] = rrq_apply_r64(ikernel,zk,ref,m,tx,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,nout,tnx)
% per patch ops, therefore device cpu is assumed
if nargin < 20, tnx = []; end   % target normals, only for Stokes SLPn and DLPn

% cut a high aspect ratio patch into nh pieces, with the density on them; nh = 1 if it is not cut
[nh,start,~,~,~,hself,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,hsigma] = rrq_har_r64_mex(ref,1,[1 m+1],m,1:m,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma);

for h = 1:nh
  on = hself(start(h):start(h+1)-1);
  % 2. route targets before interpolating
  [group,ptr,mid_ids] = pg_route_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,self,on,nv,hx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h),0,[],[],tnx);
  % 1. finer nodes on occupied levels
  [n,x,nx,w,rho,pack] = pg_interpolate_r64_mex(ikernel,ref,0,1,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),nin,hsigma(:,:,h),ptr);

  % 3. far enough: sum over the finer nodes
  u = lp_direct_r64_mex(ikernel,zk,ref,0,1,[1 m+1],m,tx,group,n,x,nx,w,nin,rho,nout,tnx,ptr,mid_ids,pack);
  if h == 1, pot = u; else, pot = pot+u; end

  % 4. near and on the patch: fit the density once, in the patch's own frame
  % f(nd,nv,nf) has the densities to fit: the density itself, for Helmholtz times a few smooth functions; back puts the results together
  [nd,nf,f,back] = rrq_density_r64_mex(ikernel,zk,ref,0,1,[1 m+1],m,tx,group,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),nin,hsigma(:,:,h));
  [frame,qhat] = rrq_frame_r64_mex(ikernel,ref,0,1,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),hvert(:,:,h));
  [nr,edge,deriv] = rrq_edge_r64_mex(ref,0,1,nv,hx(:,:,h),ne,hxbd(:,:,:,h),hxbd_deriv(:,:,:,h));
  fit = qa_build_fit_r64_mex(ikernel,ref,0,1,frame,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h),nr,edge,deriv,nd,nf,f);

  % 5. weights on the three edges
  [rfc,troot,weff1,weff3,weff5,correction,tswap,wswap] = linepot_build_ssq_weights_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,group,nr,edge);
  [weff1,weff3,weff5] = linepot_line3weights_uniform_refinement_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,group,nr,edge,rfc,weff1,weff3,weff5);

  % 6. solid angle, with 2 pi for targets on the patch
  [nmoment,moments,omega] = solidangle_evaluate_solid_angle_integral_fast_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,self,on,group,qhat,nr,edge,deriv,hvert(:,:,h),rfc,troot,weff1,weff3,weff5,tswap,wswap);

  % 7. edge integrals, in the patch's own frame
  [nc,uc,nclose,near_ids] = qa_translate_edge_integrand_r64_mex(ikernel,ref,0,1,[1 m+1],m,tx,group,frame,qhat,nr,edge,deriv,nd,nf,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,tnx,tswap,wswap);

  % 8. put together and back to the original axes, added to pot
  pot = rrq_close_r64_mex(ikernel,ref,0,1,[1 m+1],m,group,frame,qhat,nc,nf,uc,back,nout,pot,nclose,near_ids);
end
info = 0;
end
