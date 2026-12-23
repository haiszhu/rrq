% Run make mex in this directory first. Use CPU_ONLY=1 to omit Metal.
run(fullfile(fileparts(mfilename('fullpath')),'..','test','rrq16','lap3ddlp.m'));
patches = struct('sx',sx,'snx',snx,'sw',sw,'rts',rts,'rps',rps,'r_vert',r_vert,'sxbd',sxbd,'sxbd_deriv',sxbd_deriv);
targets = struct('tx',tx,'patch',repelem(1:npatch,136));
[plan,ball] = rrq_create_r64(1,1,0,patches,targets,'cpu:1');
rrq_destroy(plan);

% Use the plan's bounds for the complementary far sum.
far = zeros(ntarget,1);
for patch = 1:npatch
  outside = sum((tx-ball(1:3,patch)).^2,1) >= ball(4,patch);
  outside(136*(patch-1)+(1:136)) = false;
  far(outside) = far(outside)+lp16_lap3ddlp_direct_r64(nnz(outside),tx(:,outside),136,sx(:,:,patch), ...
      snx(:,:,patch),sw(:,patch),sigma(:,patch));
end

gpu = "metal:0";
if isunix && ~ismac, gpu = "cuda:0"; end
for device = ["cpu:1" "cpu:4" "cpu:12" gpu]
  [plan,~,info] = rrq_create_r64(1,1,0,patches,targets,device);
  if info == -3, fprintf('%-8s not built in\n',device); continue; end
  assert(info == 0,'rrq_create_r64 failed on %s (info=%d).',device,info);
  tick = tic;
  pot = rrq_apply_r64(plan,sigma);
  seconds = toc(tick);
  rrq_destroy(plan);
  fprintf('%-8s %.3f s   max error %.1e\n',device,seconds,max(abs(pot+far-exact)));
end
