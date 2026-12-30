% Run make mex in this directory first. Use CPU_ONLY=1 to omit Metal.
run(fullfile(fileparts(mfilename('fullpath')),'..','test','rrq16','lap3ddlp.m'));
local_start = [1 1+cumsum(cellfun(@numel,local))];
local_targets = [local{:}];

gpu = "metal:0";
if isunix && ~ismac, gpu = "cuda:0"; end
for device = ["cpu:1" "cpu:4" "cpu:12" gpu]
  [plan,~,info] = rrq_create(1,1,0,patches,targets,device);
  if info == -3, fprintf('%-8s not built in\n',device); continue; end
  assert(info == 0,'rrq_create failed on %s (info=%d).',device,info);
  flow = 1+plan.device;
  tick = tic;
  [pot,info] = rrq_apply_mesh_r64_mex(1,0,ref,ntarget,tx,targets.patch,npatch,local_start,numel(local_targets), ...
      local_targets,plan,flow,136,sx,snx,sw,rts,rps,r_vert,16,sxbd,sxbd_deriv,1,sigma,1);
  seconds = toc(tick);
  rrq_destroy(plan);
  assert(info == 0,'rrq_apply_mesh_r64_mex failed on %s (info=%d).',device,info);
  fprintf('%-8s %.3f s   max error %.1e\n',device,seconds,max(abs(pot(:)+far-exact)));
end
