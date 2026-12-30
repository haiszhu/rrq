function [pot,info] = rrq_apply_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,nout,tnx)
% group of patches ops, therefore device cpu or gpu can be assumed
% meaning rrq_apply_mesh_r64_mex, or groups of patches per gpu substep can
% be carried out.
%
% flow 1: patch by patch, on the CPU. Each patch goes through all steps before the next one starts.
% flow 2: step by step, on the CPU or the GPU, as plan.device says. Each step takes all patches at once.
if nargin < 26, tnx = zeros(3,nt); end   % target normals, only for Stokes SLPn and DLPn

switch flow
case 1
  pot = zeros(nout,nt); info = 0;
  for p = 1:npatches
    ids = local_targets(local_start(p):local_start(p+1)-1);
    self = self_patch(ids) == p;
    [ud,info] = rrq_apply_r64(ikernel,zk,ref,numel(ids),tx(:,ids),self,nv,sx(:,:,p),snx(:,:,p),sw(:,p), ...
        rts(:,:,p),rps(:,:,p),r_vert(:,:,p),ne,sxbd(:,:,:,p),sxbd_deriv(:,:,:,p),nin,sigma(:,:,p),nout,tnx(:,ids));
    if info ~= 0, return, end
    pot(:,ids) = pot(:,ids)+ud;
  end

case 2
  device = plan.device;         % 0 CPU, 1 GPU

  % on the CPU: cut the high aspect ratio patches; the pieces are more patches in the group, nh in all
  self = reshape(self_patch(local_targets),[],1) == reshape(repelem(1:npatches,diff(local_start)),[],1);
  [nh,start,m,ids,self,hself,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,hsigma] = rrq_har_r64_mex(ref,npatches,local_start,npair,local_targets,self, ...
      nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma);

  % copy in once; on a GPU these are addresses from here on, on the CPU nothing is copied
  [start,htx,htnx,self,hself,hx,hnx,hw,hts,hps,hvert,hxbd,hxbd_deriv,hsigma] = rrq_copy_in_r64_mex(device,nh,start,m,tx(:,ids),tnx(:,ids),self,hself, ...
      nv,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,nin,hsigma);

  % 2. route targets before interpolating
  [group,ptr,mid_ids] = pg_route_r64_mex(ikernel,ref,device,nh,start,m,htx,self,hself,nv,hx,hts,hps,hvert,0,[],[],htnx);
  % 1. finer nodes on occupied levels
  [n,x,nx,w,rho,pack] = pg_interpolate_r64_mex(ikernel,ref,device,nh,nv,hx,hnx,hts,hps,nin,hsigma,ptr);

  % 3. far enough: sum over the finer nodes
  u = lp_direct_r64_mex(ikernel,zk,ref,device,nh,start,m,htx,group,n,x,nx,w,nin,rho,nout,htnx,ptr,mid_ids,pack);

  % 4. near and on the patch: fit the density once, in each patch's own frame
  % f(nd,nv,nf,nh) has the densities to fit: the density itself, for Helmholtz times a few smooth functions; back puts the results together
  [nd,nf,f,back] = rrq_density_r64_mex(ikernel,zk,ref,device,nh,start,m,htx,group,nv,hx,hnx,hw,nin,hsigma);
  [frame,qhat] = rrq_frame_r64_mex(ikernel,ref,device,nh,nv,hx,hnx,hw,hvert);
  [nr,edge,deriv] = rrq_edge_r64_mex(ref,device,nh,nv,hx,ne,hxbd,hxbd_deriv);
  fit = qa_build_fit_r64_mex(ikernel,ref,device,nh,frame,nv,hx,hnx,hts,hps,hvert,nr,edge,deriv,nd,nf,f);

  % 5. weights on the three edges
  [rfc,troot,weff1,weff3,weff5,correction,tswap,wswap] = linepot_build_ssq_weights_r64_mex(ikernel,ref,device,nh,start,m,htx,group,nr,edge);
  [weff1,weff3,weff5] = linepot_line3weights_uniform_refinement_r64_mex(ikernel,ref,device,nh,start,m,htx,group,nr,edge,rfc,weff1,weff3,weff5);

  % 6. solid angle, with 2 pi for targets on the patch
  [nmoment,moments,omega] = solidangle_evaluate_solid_angle_integral_fast_r64_mex(ikernel,ref,device,nh,start,m,htx,self,hself,group,qhat,nr,edge,deriv,hvert,rfc,troot,weff1,weff3,weff5,tswap,wswap);

  % 7. edge integrals, in each patch's own frame
  [nc,uc,nclose,near_ids] = qa_translate_edge_integrand_r64_mex(ikernel,ref,device,nh,start,m,htx,group,frame,qhat,nr,edge,deriv,nd,nf,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,htnx,tswap,wswap);

  % 8. put together and back to the original axes, added to u
  u = rrq_close_r64_mex(ikernel,ref,device,nh,start,m,group,frame,qhat,nc,nf,uc,back,nout,u,nclose,near_ids);

  % wait, add up the patches' values at each target, copy out once
  [pot,info] = rrq_copy_out_r64_mex(device,nt,m,ids,nout,u);

otherwise
  error('rrq:flow','flow must be 1, patch by patch, or 2, step by step');
end
end
