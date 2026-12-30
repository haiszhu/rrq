addpath(fullfile(fileparts(mfilename('fullpath')),'..','..','matlab'));

mode = 'apply';
% mode = 'matrix';

zk = 2+3i;
ngrid = 8;
% ngrid = 16;

assert(strcmp(mode,'apply') || strcmp(mode,'matrix'),'Expected apply or matrix.');
ikernel = 6;
npatch = 12*ngrid^2;
ntarget = 136*npatch;
ref = rrq_reference_r64_mex(136);
uv = ref.uv;
weight = ref.w;
beta = (1:15)./sqrt(4*(1:15).^2-1);
tgl = eig(diag(beta,1)+diag(beta,-1));

chart = zeros(3,3,npatch);
sx = zeros(3,136,npatch);
snx = zeros(size(sx));
rts = zeros(size(sx));
rps = zeros(size(sx));
sw = zeros(136,npatch);
r_vert = zeros(3,3,npatch);
sxbd = zeros(3,16,3,npatch);
sxbd_deriv = zeros(size(sxbd));

patch = 0;
for axis = 1:3
  for side = [1 -1]
    for j = 0:ngrid-1
      for i = 0:ngrid-1
        for k = 0:1
          patch = patch+1;
          st = -1+(2/ngrid)*reshape([i+k,j+k,i+1-k,j+k,i+k,j+1-k],[2,3]);
          chart(1,:,patch) = side;
          chart(2,:,patch) = st(1,:);
          chart(3,:,patch) = side*st(2,:);
          chart(:,:,patch) = circshift(chart(:,:,patch),axis-1,1);
        end
      end
    end
  end
end

for patch = 1:npatch
  [sx(:,:,patch),snx(:,:,patch),sw(:,patch),rts(:,:,patch),rps(:,:,patch)] = ...
      sphere(uv,weight,chart(:,:,patch));
  [sxbd(:,:,:,patch),sxbd_deriv(:,:,:,patch),r_vert(:,:,patch)] = ...
      sphere_edges(tgl,chart(:,:,patch));
end
tx = reshape(sx,3,ntarget);
[sigma,exact] = sphere_density(tx,zk);
sigma = reshape(sigma,136,npatch);
exact = exact.';

pot = complex(zeros(ntarget,1));
patches = struct('sx',sx,'snx',snx,'sw',sw,'rts',rts,'rps',rps,'r_vert',r_vert,'sxbd',sxbd,'sxbd_deriv',sxbd_deriv);
targets = struct('tx',tx,'patch',repelem(1:npatch,136));
[plan,ball] = rrq_create(ikernel,1,zk,patches,targets,'cpu:1');
rrq_destroy(plan);
local = cell(1,npatch);
seconds = 0;
product = 0;
shown = tic;
for patch = 1:npatch
  lo = 136*(patch-1)+1;
  hi = 136*patch;
  inside = sum((tx-ball(1:3,patch)).^2,1) < ball(4,patch);
  inside(lo:hi) = true;
  ids = find(inside);
  local{patch} = ids;
  self = ids >= lo & ids <= hi;
  txc = tx(:,ids);
  density = [real(sigma(:,patch)).';imag(sigma(:,patch)).'];

  tick = tic;
  if strcmp(mode,'apply')
    [ud,info] = rrq_apply_r64(ikernel,zk,ref,numel(ids),txc,self,136,sx(:,:,patch),snx(:,:,patch),sw(:,patch), ...
        rts(:,:,patch),rps(:,:,patch),r_vert(:,:,patch),16,sxbd(:,:,:,patch),sxbd_deriv(:,:,:,patch),2,density,2);
    seconds = seconds+toc(tick);
    ud = complex(ud(1,:),ud(2,:));
  else
    [A,info] = rrq_matrix_r64(ikernel,zk,ref,numel(ids),txc,self,136,sx(:,:,patch),snx(:,:,patch),sw(:,patch), ...
        rts(:,:,patch),rps(:,:,patch),r_vert(:,:,patch),16,sxbd(:,:,:,patch),sxbd_deriv(:,:,:,patch),2,2);
    seconds = seconds+toc(tick);
    tick = tic;
    ud = complex(A(1:2:end,:),A(2:2:end,:))*sigma(:,patch);
    product = product+toc(tick);
  end
  assert(info == 0,'RRQ16 failed on patch %d (info=%d).',patch,info);
  pot(ids) = pot(ids)+ud(:);
  if toc(shown) >= 1
    fprintf('\r%s %d / %d',mode,patch,npatch);
    shown = tic;
  end
end
fprintf('\r%s %d / %d   %.4f s   %.0f points/s/core\n',mode,npatch,npatch,seconds,ntarget/seconds);
if strcmp(mode,'matrix'), fprintf('A * sigma   %.4f s\n',product); end

far = complex(zeros(ntarget,1));
tick = tic;
shown = tick;
for patch = 1:npatch
  outside = true(ntarget,1);
  outside(local{patch}) = false;
  ids = find(outside);
  if isempty(ids), continue; end
  ud = lp_helm3ddlp_direct_r64(numel(ids),tx(:,ids),136,sx(:,:,patch),snx(:,:,patch), ...
      sw(:,patch),zk,sigma(:,patch));
  far(ids) = far(ids)+ud;
  if toc(shown) >= 1
    fprintf('\rfar %d / %d',patch,npatch);
    shown = tic;
  end
end
pot = pot+far;
fprintf('\rfar %d / %d   %.4f s   max absolute error %.3e\n',npatch,npatch,toc(tick),max(abs(pot-exact)));

function [sigma,exact] = sphere_density(tx,zk)
x = ([1 2 3]/sqrt(14))*tx;
c = [1 .7 -.6 .5 -.45 .4 -.35 .3 -.25];
l = 0:8;
if zk == 0
  eigval = -1./(2*(2*l+1));
else
  j = sqrt(pi/(2*zk))*besselj((0:9)+0.5,zk);
  h = sqrt(pi/(2*zk))*besselh((0:9)+0.5,1,zk);
  dj = l.*j(1:9)/zk-j(2:10);
  dh = l.*h(1:9)/zk-h(2:10);
  eigval = 0.5i*zk^2*(dj.*h(1:9)+j(1:9).*dh);
end
prev = zeros(size(x));
current = ones(size(x));
sigma = zeros(size(x));
exact = zeros(size(x));
for l = 0:8
  sigma = sigma+c(l+1)*current;
  exact = exact+c(l+1)*eigval(l+1)*current;
  next = ((2*l+1)*x.*current-l*prev)/(l+1);
  prev = current;
  current = next;
end
end

function [x,normal,sw,du,dv] = sphere(uv,weight,data)
a = data(:,2)-data(:,1);
b = data(:,3)-data(:,1);
y = data(:,1)+a*uv(1,:)+b*uv(2,:);
x = y./vecnorm(y);
du = (a-x.*(a.'*x))./vecnorm(y);
dv = (b-x.*(b.'*x))./vecnorm(y);
normal = cross(du,dv);
sw = vecnorm(normal).'.*weight;
normal = normal./vecnorm(normal);
end

function [x,dx,vertices3d] = sphere_edges(t,data)
vertices = [0 1 0;0 0 1];
a = data(:,2)-data(:,1);
b = data(:,3)-data(:,1);
x = zeros(3,numel(t),3);
dx = zeros(3,numel(t),3);
vertices3d = data./vecnorm(data);
for e = 1:3
  k = mod(e+1,3)+1;
  half = (vertices(:,e)-vertices(:,k))/2;
  uv = vertices(:,k)+half*(1+t.');
  y = data(:,1)+a*uv(1,:)+b*uv(2,:);
  x(:,:,e) = y./vecnorm(y);
  du = (a-x(:,:,e).*(a.'*x(:,:,e)))./vecnorm(y);
  dv = (b-x(:,:,e).*(b.'*x(:,:,e)))./vecnorm(y);
  dx(:,:,e) = half(1)*du+half(2)*dv;
end
end
