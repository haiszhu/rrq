function [A,info] = rrq_matrix_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,nout,tnx)
% flow 1: patch by patch, on the CPU. Each patch goes through all steps before the next one starts.
% flow 2: step by step, on the CPU or the GPU, as plan.device says. Each step takes all patches at once.
if nargin < 25, tnx = zeros(3,nt); end   % target normals, only for Stokes SLPn and DLPn

switch flow
case 1
  A = []; info = 0; blocks = cell(npatches,1);
  for p = 1:npatches
    ids = local_targets(local_start(p):local_start(p+1)-1);
    self = self_patch(ids) == p;
    [Ap,info] = rrq_matrix_r64(ikernel,zk,ref,numel(ids),tx(:,ids),self,nv,sx(:,:,p),snx(:,:,p),sw(:,p), ...
        rts(:,:,p),rps(:,:,p),r_vert(:,:,p),ne,sxbd(:,:,:,p),sxbd_deriv(:,:,:,p),nin,nout,tnx(:,ids));
    if info ~= 0, return, end
    blocks{p} = Ap(:);
  end
  A = vertcat(blocks{:});       % one block per patch, one after another

case 2
  device = plan.device;         % 0 CPU, 1 GPU

  % on the CPU: cut the high aspect ratio patches, with the unit densities on them; the pieces are more patches in the group, nh in all
  % pair(m) is the place of each row in local_targets, so the pieces of one patch have the same rows
  self = reshape(self_patch(local_targets),[],1) == reshape(repelem(1:npatches,diff(local_start)),[],1);
  [nh,start,m,pair,self,hself,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,hP] = rrq_har_r64_mex(ref,npatches,local_start,npair,1:npair,self, ...
      nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nv,repmat(eye(nv),1,1,npatches));

  % copy in once; on a GPU these are addresses from here on, on the CPU nothing is copied
  ids = local_targets(pair);
  [start,htx,htnx,self,hself,hx,hnx,hw,hts,hps,hvert,hxbd,hxbd_deriv,hP] = rrq_copy_in_r64_mex(device,nh,start,m,tx(:,ids),tnx(:,ids),self,hself, ...
      nv,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,nv,hP);

  % 2. route targets before interpolating
  [group,ptr,mid_ids] = pg_route_r64_mex(ikernel,ref,device,nh,start,m,htx,self,hself,nv,hx,hts,hps,hvert,0,[],[],htnx);
  % 1. finer nodes on occupied levels
  [n,x,nx,w,~,pack] = pg_interpolate_r64_mex(ikernel,ref,device,nh,nv,hx,hnx,hts,hps,0,[],ptr);

  % 3. far enough: rows of the sum over the finer nodes
  inplace = nh == npatches && ref.inplace(ikernel);
  A = 0;
  far = lp_paired_matrix_r64_mex(ikernel,zk,ref,device,nh,start,m,htx,group,n,x,nx,w,nin,nout,htnx,ptr,mid_ids,pack);
  if inplace, A = far; end

  % 4. near and on the patch: fit all unit densities once, in each patch's own frame
  [frame,qhat] = rrq_frame_r64_mex(ikernel,ref,device,nh,nv,hx,hnx,hw,hvert);
  [nr,edge,deriv] = rrq_edge_r64_mex(ref,device,nh,nv,hx,ne,hxbd,hxbd_deriv);
  fit = qa_build_fit_map_r64_mex(ikernel,ref,device,nh,frame,nv,hx,hnx,hts,hps,hvert,nr,edge,deriv,nin);

  % 5. weights on the three edges
  [rfc,troot,weff1,weff3,weff5,correction,tswap,wswap] = linepot_build_ssq_weights_r64_mex(ikernel,ref,device,nh,start,m,htx,group,nr,edge);
  [weff1,weff3,weff5] = linepot_line3weights_uniform_refinement_r64_mex(ikernel,ref,device,nh,start,m,htx,group,nr,edge,rfc,weff1,weff3,weff5);

  % 6. solid angle, with 2 pi for targets on the patch
  [nmoment,moments,omega] = solidangle_evaluate_solid_angle_integral_fast_r64_mex(ikernel,ref,device,nh,start,m,htx,self,hself,group,qhat,nr,edge,deriv,hvert,rfc,troot,weff1,weff3,weff5,tswap,wswap);

  % 7. rows of the edge integrals, in each patch's own frame
  [nc,near,nclose,near_ids] = qa_edge_translate_r64_mex(ikernel,ref,device,nh,start,m,htx,group,frame,qhat,nr,edge,deriv,nin,fit,rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,htnx,tswap,wswap);

  % 8. back to the original axes and the whole patch's nodes, one block per piece
  A = rrq_close_matrix_r64_mex(ikernel,zk,ref,device,nh,start,m,htx,group,frame,qhat,nv,hx,hnx,hw,hP,nin,far,nc,near,nout,A,nclose,near_ids,inplace);

  % wait, add up the pieces of each patch, copy out once: one block per patch, one after another
  na = nout*nin*nv/(1+any(ikernel==6:9));   % reals of A for each target of a patch; for Helmholtz an entry is two
  [A,info] = rrq_copy_out_r64_mex(device,npair,m,pair,na,A);
  A = A(:);

otherwise
  error('rrq:flow','flow must be 1, patch by patch, or 2, step by step');
end
end
