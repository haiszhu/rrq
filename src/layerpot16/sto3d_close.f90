module lp16_sto3d_close_mod
  ! The Stokes SLP of one source patch at its near and self targets, with the
  ! 1/(8 pi) Stokeslet of lp16_sto3dslp_direct_r64, from the Laplace
  ! close-panel pieces of lp16_lap3d_close_mod. With r=x-y,
  ! r_i r_j/r^3 = -(x_j-y_j) d_i(1/r), so for the vector density f and the
  ! Laplace SLP S[sigma] = int sigma/(4 pi r),
  !   u_i = (S[f_i] + d_i S[(y-c).f] - (x-c)_j d_i S[f_j])/2
  ! for any point c. c is the mean VR node, so both factors are as small as the
  ! patch. The four densities f_1, f_2, f_3 and (y-c).f do not depend on the
  ! target, and one set of line weights and solid angles serves them all. Each
  ! f_j takes the SLP (lp16_lap3dslp_closepanel_r64), which starts from the fit
  ! d of [0; f_j*n] that the gradient (lp16_lap3dslpn_closepanel_r64) also uses.
  ! The gradient part d_i S[(y-c).f] - (x-c)_j d_i S[f_j] = d_i S[(y-x).f] is
  ! linear in the translated coefficients. RRQ16 shares backward LocLoc across
  ! the four gradients and three scalar SLPs. The forward translation path
  ! combines the four translated sets before evaluating the gradient.
  ! On self targets the gradients are principal values, whose jumps
  ! -+(1/2) sigma n cancel in u.
  use, intrinsic :: iso_fortran_env, only: int32, int64, real64
  use qa16_lap3d_mod, only: qa16_lap3ddlp_fit_r64, qa16_lap3ddlp_translate_r64, qa16_lap3ddlp_edge_integrand_r64, &
       qa16_lap3dslp_translate_r64, qa16_lap3dslp_edge_integrand_r64, qa16_lap3ddlpn_translate_r64, &
       qa16_lap3ddlpn_edge_integrand_r64, qa16_build_tc_chialpha_r64, qa16_omegasdlp_r64, qa16_lap3ddlp_build_matrix_r64
  use quaternion_lu_mod, only: quaternion_factor
  use linepot16_line_weights_mod, only: linepot16_build_ssq_weights_r64, linepot16_line3weights_uniform_refinement_r64
  use solidangle16_mod, only: solidangle16_evaluate_solid_angle_integral_fast_r64
#ifdef LP16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_arm_sme_available, qa16_arm_gemm
#endif
  implicit none
  private
  public :: lp16_sto3dslp_closepanel_r64, lp16_sto3ddlp_closepanel_r64, lp16_sto3dslpn_closepanel_r64
  public :: lp16_sto3ddlpn_closepanel_r64

  integer(int64), parameter :: nsource=136, ncoeff=153
  real(real64), parameter :: pi=acos(-1.0_real64)

contains

  ! The arguments are those of lp16_lap3dslp_closepanel_r64, with the density
  ! sigma(:,k) at VR node k and the velocity us(:,j) at target j three-vectors.
  ! RRQ16 supplies factors of Q and the parent self flags on HAR leaves.
  subroutine lp16_sto3dslp_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, us, sigma, rfc, forward_lu, har_leaf)
#ifdef LP16_APPLE_ARM64
    use quaternion_lu_mod, only: quaternion_solve
    use qa16_lap3d_mod, only: qa16_lap3dslp_edge_translate_r64
#endif
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: us(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    logical, intent(in), optional :: forward_lu, har_leaf
    logical :: forward, leaf
#ifdef LP16_APPLE_ARM64
    integer(int64), parameter :: batch=120
    integer(int32), parameter :: ns=int(nsource,int32), fit_size=4*ns, ncols=15
    integer(int64) :: first, last, nt, i
    integer :: col
    real(real64) :: drhs(4,nsource,4), grhs(3,nsource,4), rhs(nsource,4,ncols), chi_rhs(nsource,4,3)
    real(real64), allocatable :: moments(:,:,:), chi(:,:,:), val(:,:)
    external :: dgemm
#endif
    integer(int64) :: n, nbd, levels(3,m), j, e, k
    real(real64) :: omega(m), d(4,nsource), g(4,nsource), density(nsource,4), normal(3,nsource), c(3)
    real(real64) :: rho(nsource), s(m,3), gs(3,m), xc(3,m), local(3), s1, s3
    complex(real64), allocatable :: at_comb(:,:,:)
    integer :: f, q, part
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(real64), allocatable :: txt(:,:), g1(:,:), g3(:,:), gas(:), g1_0123(:,:,:), g3_0123(:,:,:), gas_0123(:,:)
    complex(real64), allocatable :: troot(:,:), at(:,:,:)
    integer :: info

    if (m == 0) return
    forward=.false.
    if (present(forward_lu)) forward=if_lu.and.forward_lu
    leaf=.false.
    if (present(har_leaf)) leaf=har_leaf
    if (.not. if_lu) then
      ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
      lu(:,:,1)=0
      lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
      lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
      lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
      call quaternion_factor(int(nsource),lu,pivots,info)
      if (info /= 0) error stop 'layerpot16: DLP factorization failed'
    end if
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega)
    where (self.and.(.not.leaf.or.omega < -pi)) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    normal=matmul(rot,snx)
    allocate(txt(3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    c=sum(sx,dim=2)/nsource
    xc=tx-spread(c,2,m)
    if (forward) then
#ifdef LP16_APPLE_ARM64
      ! Q D = [0, rho R n] for the three components of f and (y-c).f.
      rho=sum((sx-spread(c,2,nsource))*sigma,dim=1)
      drhs(:,:,1)=0
      do k=1,nsource
        do q=1,3
          drhs(1:3,k,q+1)=sigma(:,k)*normal(q,k)
          drhs(4,k,q+1)=rho(k)*normal(q,k)
        end do
      end do
      call quaternion_solve(ns,4,lu,pivots,drhs)

      ! Only the three scalar SLPs need Q G = -F D. RHS storage is transposed.
      do q=1,4
        call dgemm('N','T',3,ns,ns,-1.0_real64,drhs(:,:,q),4,fm,ns,0.0_real64,grhs(:,:,q),3)
      end do
      call quaternion_solve(ns,3,lu,pivots,grhs)

      ! Columns 1:12 project the four gradients via D*conjg(e_i).
      ! Columns 13:15 accumulate W_alpha G + W_chi D.
      do f=1,4
        d=transpose(drhs(f,:,:))
        col=3*(f-1)
        rhs(:,1,col+1)= d(2,:)
        rhs(:,2,col+1)=-d(1,:)
        rhs(:,3,col+1)=-d(4,:)
        rhs(:,4,col+1)= d(3,:)
        rhs(:,1,col+2)= d(3,:)
        rhs(:,2,col+2)= d(4,:)
        rhs(:,3,col+2)=-d(1,:)
        rhs(:,4,col+2)=-d(2,:)
        rhs(:,1,col+3)= d(4,:)
        rhs(:,2,col+3)=-d(3,:)
        rhs(:,3,col+3)= d(2,:)
        rhs(:,4,col+3)=-d(1,:)
      end do
      do f=1,3
        rhs(:,:,12+f)=grhs(f,:,:)
        chi_rhs(:,:,f)=drhs(f,:,:)
      end do

      do first=1,m,batch
        last=min(first+batch-1,m)
        nt=last-first+1
        allocate(moments(nt,nsource,4),chi(nt,nsource,4),val(nt,ncols))
        call qa16_lap3dslp_edge_translate_r64(nt,txt(:,first:last),nbd,local_edge,local_deriv, &
             edge_basis,edge_values,w1(:,:,first:last),w3(:,:,first:last),omega(first:last),moments,chi)
        call dgemm('N','N',int(nt,int32),ncols,fit_size,1.0_real64,moments,int(nt,int32), &
             rhs,fit_size,0.0_real64,val,int(nt,int32))
        call dgemm('N','N',int(nt,int32),3,fit_size,1.0_real64,chi,int(nt,int32), &
             chi_rhs,fit_size,1.0_real64,val(:,13:15),int(nt,int32))
        do i=1,nt
          j=first+i-1
          local=val(i,10:12)-xc(1,j)*val(i,1:3)-xc(2,j)*val(i,4:6)-xc(3,j)*val(i,7:9)
          us(:,j)=(matmul(local,rot)+val(i,13:15)/alpha)/(8*pi)
        end do
        deallocate(moments,chi,val)
      end do
      return
#else
      error stop 'layerpot16: Stokes SLP forward LU requires Apple NEON'
#endif
    end if

    allocate(g1(nbd,m),g3(nbd,m),gas(m),at(4,ncoeff,m))
    allocate(g1_0123(nbd,0:3,m),g3_0123(nbd,0:3,m),gas_0123(0:3,m))
    allocate(at_comb(4,ncoeff,m))
    do f=1,4
      if (f <= 3) then
        rho=sigma(f,:)
      else
        rho=sum((sx-spread(c,2,nsource))*sigma,dim=1)
      end if
      density(:,1)=0
      do q=1,3
        density(:,q+1)=rho*normal(q,:)
      end do
      call qa16_lap3ddlp_fit_r64(md,density,d,lu,pivots)
      ! The gradient's translated coefficients, as lp16_lap3dslpn_closepanel_r64
      ! translates them, combined over the densities target by target.
      call qa16_lap3ddlp_translate_r64(m,txt,d,at)
      if (f == 4) then
        at_comb=at_comb+at
      else
        do j=1,m
          if (f == 1) at_comb(:,:,j)=0
          at_comb(:,:,j)=at_comb(:,:,j)-xc(f,j)*at(:,:,j)
        end do
      end if
      if (f == 4) cycle
      ! The SLP, as lp16_lap3dslp_closepanel_r64.
      do q=1,4
        density(:,q)=-matmul(fm,d(q,:))
      end do
      call qa16_lap3ddlp_fit_r64(md,density,g,lu,pivots)
      s(:,f)=0
      do part=1,2
        if (part == 1) then
          call qa16_lap3dslp_translate_r64(m,txt,d,at)
          call qa16_lap3dslp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
               edge_values,at,g1,g3,gas)
        else
          call qa16_lap3ddlp_translate_r64(m,txt,g,at)
          call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
               at,g1,g3,gas)
        end if
        do j=1,m
          s1=0
          s3=0
          do e=1,3
            do k=1,n
              s1=s1+g1(k+(e-1)*n,j)*w1(k,e,j)
              s3=s3+g3(k+(e-1)*n,j)*w3(k,e,j)
            end do
          end do
          s(j,f)=s(j,f)+(s1+s3+gas(j)*omega(j))
        end do
      end do
      s(:,f)=s(:,f)/(4*pi*alpha)
    end do
    ! The edge integrand of the combined coefficients: components i, j, k are
    ! 1:3 of g1_0123(:,0:3,:).
    call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at_comb,g1_0123,g3_0123,gas_0123)
    do j=1,m
      do q=1,3
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+g1_0123(k+(e-1)*n,q,j)*w1(k,e,j)
            s3=s3+g3_0123(k+(e-1)*n,q,j)*w3(k,e,j)
          end do
        end do
        local(q)=s1+s3+gas_0123(q,j)*omega(j)
      end do
      gs(:,j)=matmul(local,rot)/(4*pi)
      us(:,j)=(s(j,:)+gs(:,j))/2
    end do
  end subroutine

  ! The Stokes DLP of one source patch at its near and self targets, with the
  ! stresslet of lp16_sto3ddlp_direct_r64, (3/(4 pi)) r_i r_j r_k n_k/r^5 for
  ! r=x-y. With the DLP's kernel K_D=(r.n)/(4 pi r^3), 3 r_i (r.n)/r^5 =
  ! n_i/r^3 - 4 pi d_i K_D, so
  !   u_i = d_i D[g_x] + (1/(4 pi)) int (r.f) n_i/r^3,   g_x(y) = (y-x).f(y),
  ! where d_i acts on the kernel only. With C[mu] = (1/(4 pi)) int r n mu/r^3
  ! the quaternion integral of the edge integrands, whose scalar part with
  ! mu = sigma is -D[sigma] and whose vector part with mu = [0; sigma n] is
  ! grad S[sigma], the second term is vec C[[0; f_t]] + D[f] for the tangential
  ! part f_t = f - (n.f) n. The DLP gradient takes the patch's surface gradient
  ! instead of the 1/R^5 line weights (Maue's identity, Stokes' theorem on the
  ! patch):
  !   grad D[sigma] = -vec C[[0; grad_s sigma]] + (1/(4 pi)) int_edges sigma r x dl/r^3,
  ! and grad_s g_x = f_t + sum_j (y-x)_j grad_s f_j, so
  !   u = D[f] - vec C[[0; sum_j (y-x)_j grad_s f_j]] + (1/(4 pi)) int_edges g_x r x dl/r^3.
  ! The quaternion density vanishes at the target and the edge density g_x near
  ! it. grad_s f_j is the tangential part of the gradient of f_j's fit at the VR
  ! nodes, and f_j on the edges is the value of the same fit. NEON evaluates
  ! these directly from the three sets of fitted coefficients.
  ! The vector C combines (y-c).grad_s f and the grad_s f_j at each target,
  ! for c the mean VR node. NEON shares one backward LocLoc across all seven fits.
  ! The arguments are those of lp16_sto3dslp_closepanel_r64, with the velocity
  ! ud(:,j) at target j.
  ! On the pairs that linepot16 gives singularity swap weights (rfc = 4) the
  ! edge term runs on the edge's four level-2 panels, each a GL panel with its
  ! own level from linepot16 and f's fit at its nodes. g_x r x dl is about d^2
  ! near a target at distance d but L^2 along an edge of length L, so its
  ! rounded values at the 16 nodes of the whole edge leave about
  ! eps (L/d)^2 |f| after the 1/r^3 weights, 1e-11 next to the patch vertices
  ! on the full sphere; a quarter of the edge divides L by 4.
  ! RRQ16 supplies factors of Q (forward_lu) in place of the usual Q^H.
  ! On a HAR leaf, self refers to the parent patch.
  subroutine lp16_sto3ddlp_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, ud, sigma, rfc, forward_lu, har_leaf)
    use quaternion_lu_mod, only: quaternion_solve
#ifdef LP16_APPLE_ARM64
    use qa16_arm_mod, only: qa16_arm_fit_trace3
    use qa16_lap3d_mod, only: qa16_lap3ddlp_edge_translate_r64
#endif
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: ud(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    logical, intent(in), optional :: forward_lu, har_leaf
    logical :: forward, leaf
    integer(int64) :: n, nbd, levels(3,m), i, j, e, k, my
    real(real64) :: omega(m), a(4,nsource,3), d(4,nsource), c(3), xc(3,m), local(3)
    real(real64) :: scalar_rhs(3,nsource,4), maue_rhs(4,nsource,4)
#ifdef LP16_APPLE_ARM64
    integer(int64), parameter :: batch=256
    integer(int32), parameter :: fit_size=int(4*nsource,int32), ncols=15
    integer(int64) :: first, last, nt
    integer :: col
    real(real64) :: rhs(nsource,4,ncols)
    real(real64), allocatable :: moments(:,:,:), val(:,:)
    external :: dgemm
#endif
    real(real64) :: grad_trace(nsource,3,3)
    real(real64), allocatable :: edge_trace(:,:)
    real(real64) :: grads(3,nsource,3), fe(3,3*nquad), r(3), dy(3), g, s1, s3, line(3), nk(3)
    complex(real64), allocatable :: at_y(:,:,:,:), at(:,:,:), at_comb(:,:,:), at_dlp(:,:,:)
    real(real64), allocatable :: ty(:,:), g_y(:,:), none1(:,:,:), none3(:,:,:), none5(:,:,:), nonef(:,:,:)
    real(real64), allocatable :: txt(:,:), txt3(:,:), g1(:,:,:), g3(:,:,:), gas(:,:), h1(:,:), h3(:,:), hgas(:)
    integer :: f, comp
    integer(int64) :: s, lo, hi, level, me, offset(3)
    logical :: quarter(3)
    real(real64) :: fq(3,4*nquad,3)
    integer(int64), allocatable :: je(:), lq(:,:)
    complex(real64), allocatable :: tq(:,:)
    real(real64), allocatable :: sq(:,:,:), sqall(:,:,:), qline(:,:)
    real(real64), allocatable :: wq1(:,:,:), wq3(:,:,:), wq5(:,:,:), wqf1(:,:,:), wqf3(:,:,:), wqf5(:,:,:)
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    complex(real64), allocatable :: troot(:,:)
    integer :: info

    if (m == 0) return
    forward=.false.
    if (present(forward_lu)) forward=if_lu.and.forward_lu
    leaf=.false.
    if (present(har_leaf)) leaf=har_leaf
    if (.not. if_lu) then
      ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
      lu(:,:,1)=0
      lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
      lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
      lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
      call quaternion_factor(int(nsource),lu,pivots,info)
      if (info /= 0) error stop 'layerpot16: DLP factorization failed'
    end if
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega)
    where (self.and.(.not.leaf.or.omega < -pi)) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    ! The fits of f_j, their gradients at the VR nodes and their values at the
    ! edge nodes, and at the level-2 nodes of the edges with an rfc = 4 pair.
    quarter=[(any(levels(e,:)==4),e=1,3)]
    my=nsource+nbd+4*n*count(quarter)
    allocate(ty(3,my),edge_trace(nsource+1:my,3))
    ty(:,:nsource)=sx
    lo=nsource+nbd
    do e=1,3
      ty(:,nsource+(e-1)*n+1:nsource+e*n)=sxbd(:,:n,e)
      offset(e)=lo
      if (.not.quarter(e)) cycle
      ty(:,lo+1:lo+4*n)=sxbd(:,n+1:5*n,e)
      lo=lo+4*n
    end do
    ty=alpha*matmul(rot,ty-spread(origin,2,my))
    if (forward) then
      scalar_rhs(:,:,1)=sigma
      scalar_rhs(:,:,2:4)=0
      call quaternion_solve(int(nsource),3,lu,pivots,scalar_rhs)
      do f=1,3
        a(:,:,f)=transpose(scalar_rhs(f,:,:))
      end do
    else
      do f=1,3
        call qa16_lap3ddlp_fit_r64(md,sigma(f,:),a(:,:,f),lu,pivots)
      end do
    end if
#ifdef LP16_APPLE_ARM64
    if (qa16_arm_sme_available()==0) then
      call qa16_arm_fit_trace3(my,ty,a,grad_trace,edge_trace)
    else
#endif
      allocate(at_y(4,ncoeff,0:3,my),g_y(0:3,my),none1(0,3,my),none3(0,3,my),none5(0,3,my),nonef(0,3,my))
      do f=1,3
        call qa16_lap3ddlpn_translate_r64(my,ty,a(:,:,f),at_y)
        call qa16_lap3ddlpn_edge_integrand_r64(my,ty,0_int64,local_edge,local_deriv,edge_basis, &
             at_y,none1,none3,none5,g_y,nonef)
        grad_trace(:,:,f)=transpose(g_y(1:3,:nsource))
        edge_trace(:,f)=g_y(0,nsource+1:my)
      end do
      deallocate(at_y,g_y,none1,none3,none5,nonef)
#ifdef LP16_APPLE_ARM64
    end if
#endif
    do f=1,3
      do k=1,nsource
        nk=snx(:,k)
        grads(:,k,f)=alpha*matmul(grad_trace(k,:,f),rot)
        grads(:,k,f)=grads(:,k,f)-dot_product(nk,grads(:,k,f))*nk
      end do
      fe(f,:)=edge_trace(nsource+1:nsource+nbd,f)
      do e=1,3
        if (quarter(e)) fq(f,:,e)=edge_trace(offset(e)+1:offset(e)+4*n,f)
      end do
    end do
    deallocate(ty,edge_trace)

    ! vec C of sum_j (y-c)_j grad_s f_j minus (x-c)_j times that of grad_s f_j.
    allocate(txt(3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    c=sum(sx,dim=2)/nsource
    xc=tx-spread(c,2,m)
    maue_rhs(:,:,1)=0
    do f=1,3
      maue_rhs(f,:,2:4)=transpose(matmul(rot,grads(:,:,f)))
    end do
    do k=1,nsource
      maue_rhs(4,k,2:4)=matmul(rot,matmul(grads(:,k,:),sx(:,k)-c))
    end do
    if (forward) call quaternion_solve(int(nsource),4,lu,pivots,maue_rhs)
#ifdef LP16_APPLE_ARM64
    if (qa16_arm_sme_available()==0) then
      ! Columns 1:12 take the three vector components of each Maue fit
      ! through the scalar DLP moments using d*conjg(e_i). Columns 13:15 give D[f].
      do f=1,4
        if (forward) then
          d=transpose(maue_rhs(f,:,:))
        else
          call qa16_lap3ddlp_fit_r64(md,maue_rhs(f,:,:),d,lu,pivots)
        end if
        col=3*(f-1)
        rhs(:,1,col+1)= d(2,:)
        rhs(:,2,col+1)=-d(1,:)
        rhs(:,3,col+1)=-d(4,:)
        rhs(:,4,col+1)= d(3,:)
        rhs(:,1,col+2)= d(3,:)
        rhs(:,2,col+2)= d(4,:)
        rhs(:,3,col+2)=-d(1,:)
        rhs(:,4,col+2)=-d(2,:)
        rhs(:,1,col+3)= d(4,:)
        rhs(:,2,col+3)=-d(3,:)
        rhs(:,3,col+3)= d(2,:)
        rhs(:,4,col+3)=-d(1,:)
      end do
      do f=1,3
        rhs(:,:,12+f)=transpose(a(:,:,f))
      end do
      do first=1,m,batch
        last=min(first+batch-1,m)
        nt=last-first+1
        allocate(moments(nt,nsource,4),val(nt,ncols))
        call qa16_lap3ddlp_edge_translate_r64(nt,txt(:,first:last),nbd,local_edge,local_deriv,edge_basis, &
             w1(:,:,first:last),w3(:,:,first:last),omega(first:last),moments)
        call dgemm('N','N',int(nt,int32),ncols,fit_size,1.0_real64,moments,int(nt,int32), &
             rhs,fit_size,0.0_real64,val,int(nt,int32))
        do i=1,nt
          j=first+i-1
          local=val(i,10:12)-xc(1,j)*val(i,1:3)-xc(2,j)*val(i,4:6)-xc(3,j)*val(i,7:9)
          ud(:,j)=-(matmul(local,rot)+val(i,13:15))/(4*pi)
        end do
        deallocate(moments,val)
      end do
    else
#endif
    allocate(txt3(3,3*m),at(4,ncoeff,m),at_comb(4,ncoeff,m),at_dlp(4,ncoeff,3*m))
    do f=1,4
      if (forward) then
        d=transpose(maue_rhs(f,:,:))
      else
        call qa16_lap3ddlp_fit_r64(md,maue_rhs(f,:,:),d,lu,pivots)
      end if
      call qa16_lap3ddlp_translate_r64(m,txt,d,at)
      if (f == 4) then
        at_comb=at_comb+at
      else
        do j=1,m
          if (f == 1) at_comb(:,:,j)=0
          at_comb(:,:,j)=at_comb(:,:,j)-xc(f,j)*at(:,:,j)
        end do
      end if
    end do
    allocate(g1(nbd,0:3,m),g3(nbd,0:3,m),gas(0:3,m))
    call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at_comb,g1,g3,gas)
    do j=1,m
      do comp=1,3
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+g1(k+(e-1)*n,comp,j)*w1(k,e,j)
            s3=s3+g3(k+(e-1)*n,comp,j)*w3(k,e,j)
          end do
        end do
        local(comp)=s1+s3+gas(comp,j)*omega(j)
      end do
      ud(:,j)=-matmul(local,rot)/(4*pi)
    end do
    deallocate(at_comb,g1,g3,gas)

    ! D[f_j], the three densities as 3m targets of one edge integrand.
    do f=1,3
      call qa16_lap3ddlp_translate_r64(m,txt,a(:,:,f),at)
      at_dlp(:,:,(f-1)*m+1:f*m)=at
      txt3(:,(f-1)*m+1:f*m)=txt
    end do
    allocate(h1(nbd,3*m),h3(nbd,3*m),hgas(3*m))
    call qa16_lap3ddlp_edge_integrand_r64(3*m,txt3,nbd,local_edge,local_deriv,edge_basis, &
         at_dlp,h1,h3,hgas)
    do f=1,3
      do j=1,m
        i=(f-1)*m+j
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+h1(k+(e-1)*n,i)*w1(k,e,j)
            s3=s3+h3(k+(e-1)*n,i)*w3(k,e,j)
          end do
        end do
        ud(f,j)=ud(f,j)-(s1+s3+hgas(i)*omega(j))/(4*pi)
      end do
    end do
#ifdef LP16_APPLE_ARM64
    end if
#endif

    ! The edges' g_x r x dl/r^3 on the 1/R^3 weights, as the solid angle's
    ! gradient takes them in lp16_lap3ddlpn_closepanel_r64 (r there is y-x).
    ! An rfc = 4 pair takes it on the edge's quarters, with dtau = dt/4 for
    ! their local parameter t.
    allocate(qline(3,m))
    qline=0
    do e=1,3
      if (.not.quarter(e)) cycle
      je=pack([(j,j=1,m)],levels(e,:)==4)
      me=size(je)
      allocate(sq(3,n,4),sqall(3,sum(nq),4),lq(4,me),tq(4,me),wq1(n,4,me),wq3(n,4,me),wq5(n,4,me), &
           wqf1(n,4,me),wqf3(n,4,me),wqf5(n,4,me))
      do s=1,4
        sq(:,:,s)=sxbd(:,s*n+1:(s+1)*n,e)
        sqall(:,:n,s)=sq(:,:,s)
        lo=nq(1)+1
        do level=2,4
          hi=lo+nq(level)-1
          sqall(:,lo:hi,s)=matmul(sq(:,:,s),transpose(p(lo:hi,:)))
          lo=hi+1
        end do
      end do
      call linepot16_build_ssq_weights_r64(me,tx(:,je),n,4_int64,nq,sq,tgl,legmat, &
           transform_hi,transform_lo,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
      call linepot16_line3weights_uniform_refinement_r64(me,tx(:,je),n,4_int64,lq,nq,sq, &
           sqall,wparam,p,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
      do i=1,me
        j=je(i)
        do s=1,4
          do k=1,n
            r=sq(:,k,s)-tx(:,j)
            dy=sxbd_deriv(:,s*n+k,e)
            g=dot_product(r,fq(:,(s-1)*n+k,e))*wq3(k,s,i)/(4*norm2(r)**3)
            qline(:,j)=qline(:,j)+g*[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
          end do
        end do
      end do
      deallocate(sq,sqall,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5)
    end do
    do j=1,m
      line=qline(:,j)
      do e=1,3
        if (levels(e,j)==4) cycle
        do k=1,n
          r=sxbd(:,k,e)-tx(:,j)
          dy=sxbd_deriv(:,k,e)
          g=dot_product(r,fe(:,(e-1)*n+k))*w3(k,e,j)/norm2(r)**3
          line=line+g*[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
        end do
      end do
      ud(:,j)=ud(:,j)-line/(4*pi)
    end do
  end subroutine
  ! The Stokes SLP's traction of one source patch at its near and self targets,
  ! with the target normal a of lp16_sto3dslpn_direct_r64:
  ! -(3/(4 pi)) int (r.f)(r.a) r/r^5 for r=x-y. With the Laplace SLP S,
  ! 3 r_i (r.f)/r^5 = f_k d_i d_k(1/r) + f_i/r^3 and (r.a)/r^3 = -a.grad(1/r),
  ! so for v(y) = ((y-x).a) f(y), which vanishes at the target,
  !   t = (a.grad) S[f] + grad div S[v],
  ! the divergence and gradient on the kernel only. grad S[f_i] is
  ! vec C[[0; f_i n]] with C[mu] = (1/(4 pi)) int r n mu/r^3 as in
  ! lp16_sto3ddlp_closepanel_r64. For a vector density, Stokes' theorem on the
  ! patch gives div S[v] = -D[n.v] - int_edges G (n x v).dl + S[div_s v - kappa n.v]
  ! with kappa = div_s n, and Maue's identity for the DLP's gradient leaves
  !   grad div S[v] = vec C[[0; W[v]]]
  !     + (1/(4 pi)) int_edges (((n x v).dl) r - (n.v) r x dl)/r^3,
  ! W[v] = grad_s(n.v) + (div_s v - kappa n.v) n, on the 1/R and 1/R^3 line
  ! weights only. With c the mean VR node and s = n.f,
  ! W[v] = sum_m a_m G_m - (a.(x-c)) W[f] for G_m = (y-c)_m W[f] + s e_m
  ! + (f_m - 2 n_m s) n, four densities that do not depend on the target,
  ! combined with the three gradients using one backward LocLoc per NEON batch.
  ! The surface gradients and edge values of f and n come from one vector
  ! quaternion fit each. RRQ16 supplies forward factors of Q and the parent
  ! self flags on HAR leaves. The edge term runs on the
  ! quarters of the edges with an rfc = 4 pair, as the Stokes DLP's does. The
  ! arguments are those of lp16_sto3ddlp_closepanel_r64, with the target
  ! normals tnx and the traction usn(:,j) at target j.
  subroutine lp16_sto3dslpn_closepanel_r64(m, tx, tnx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, usn, sigma, rfc, forward_lu, har_leaf)
#ifdef LP16_APPLE_ARM64
    use quaternion_lu_mod, only: quaternion_solve
    use qa16_arm_mod, only: qa16_arm_fit_trace3
    use qa16_lap3d_mod, only: qa16_lap3ddlp_edge_translate_r64
#endif
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), tnx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: usn(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    logical, intent(in), optional :: forward_lu, har_leaf
    logical :: forward, leaf
    real(real64) :: trace_rhs(2,nsource,4), fits(7,nsource,4)
#ifdef LP16_APPLE_ARM64
    integer(int64), parameter :: batch=256
    integer(int32), parameter :: fit_size=int(4*nsource,int32), ncols=12
    integer(int64) :: first, last, nt
    integer :: col
    real(real64) :: trace_a(4,nsource,3), projected(nsource,4), rhs(nsource,4,ncols)
    real(real64), allocatable :: moments(:,:,:), val(:,:)
#endif
    integer(int64) :: n, nbd, levels(3,m), i, j, e, k, kk, my, s, lo, hi, level, me, offset(3)
    real(real64) :: omega(m), a(4,nsource), d(4,nsource), c(3), xc(3,m), local(3)
    real(real64) :: grads(3,nsource,6), fe(6,3*nquad), fq(6,4*nquad,3), kappa(nsource)
    real(real64) :: v(3), nk(3), coef, r(3), dy(3), ne(3), fv(3), an(3), g, s1, s3, line(3), sk, gs(3)
    real(real64) :: wf(3,nsource), none(0,nsource), ones(nsource), zeros(3,nsource), acolt(6,4*nsource)
    complex(real64), allocatable :: at(:,:,:), at_comb(:,:,:), at3(:,:,:), ialpha4(:,:,:,:)
    real(real64), allocatable :: ty(:,:), gmom(:,:,:,:), be(:,:), gv(:,:,:), edge(:,:)
    real(real64), allocatable :: txt(:,:), txt3(:,:), g1(:,:,:), g3(:,:,:), gas(:,:)
    integer :: f, q, comp
    logical :: quarter(3)
    integer(int64), allocatable :: je(:), lq(:,:)
    complex(real64), allocatable :: tq(:,:)
    real(real64), allocatable :: sq(:,:,:), sqall(:,:,:), qline(:,:)
    real(real64), allocatable :: wq1(:,:,:), wq3(:,:,:), wq5(:,:,:), wqf1(:,:,:), wqf3(:,:,:), wqf5(:,:,:)
    external :: dgemm
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    complex(real64), allocatable :: troot(:,:)
    integer :: info

    if (m == 0) return
    forward=.false.
    if (present(forward_lu)) forward=if_lu.and.forward_lu
    leaf=.false.
    if (present(har_leaf)) leaf=har_leaf
    if (forward) then
#ifdef LP16_APPLE_ARM64
      if (qa16_arm_sme_available()/=0) error stop 'layerpot16: Stokes SLPn forward LU requires Apple NEON'
#else
      error stop 'layerpot16: Stokes SLPn forward LU requires Apple NEON'
#endif
    end if
    if (.not. if_lu) then
      ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
      lu(:,:,1)=0
      lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
      lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
      lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
      call quaternion_factor(int(nsource),lu,pivots,info)
      if (info /= 0) error stop 'layerpot16: DLP factorization failed'
    end if
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega)
    where (self.and.(.not.leaf.or.omega < -pi)) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    ! The fits of f_j and n_m, their frame gradients at the VR nodes and values
    ! at the edge nodes, and at the level-2 nodes of the edges with an rfc = 4 pair.
    quarter=[(any(levels(e,:)==4),e=1,3)]
    my=nbd+4*n*count(quarter)
    allocate(ty(3,nsource+my))
    ty(:,:nsource)=sx
    lo=nbd
    do e=1,3
      ty(:,nsource+(e-1)*n+1:nsource+e*n)=sxbd(:,:n,e)
      offset(e)=lo
      if (.not.quarter(e)) cycle
      ty(:,nsource+lo+1:nsource+lo+4*n)=sxbd(:,n+1:5*n,e)
      lo=lo+4*n
    end do
    ty=alpha*matmul(rot,ty-spread(origin,2,nsource+my))

    ! Right multiplication by [0,-R(:,j)] extracts the world component j
    ! of the fitted vector, including the cross terms of its quaternion extension.
    trace_rhs(:,:,1)=0
    do k=1,nsource
      trace_rhs(1,k,2:4)=matmul(rot,sigma(:,k))
      trace_rhs(2,k,2:4)=matmul(rot,snx(:,k))
    end do
#ifdef LP16_APPLE_ARM64
    if (forward) call quaternion_solve(int(nsource),2,lu,pivots,trace_rhs)
#endif
    do f=1,2
      if (forward) then
        a=transpose(trace_rhs(f,:,:))
      else
        call qa16_lap3ddlp_fit_r64(md,trace_rhs(f,:,:),a,lu,pivots)
      end if
      do j=1,3
        kk=3*(f-1)+j
        acolt(kk,1:nsource)=rot(1,j)*a(2,:)+rot(2,j)*a(3,:)+rot(3,j)*a(4,:)
        acolt(kk,nsource+1:2*nsource)=-rot(1,j)*a(1,:)+rot(2,j)*a(4,:)-rot(3,j)*a(3,:)
        acolt(kk,2*nsource+1:3*nsource)=-rot(1,j)*a(4,:)-rot(2,j)*a(1,:)+rot(3,j)*a(2,:)
        acolt(kk,3*nsource+1:4*nsource)=rot(1,j)*a(3,:)-rot(2,j)*a(2,:)-rot(3,j)*a(1,:)
      end do
    end do
    allocate(gv(nsource,3,6),edge(my,6))
#ifdef LP16_APPLE_ARM64
    if (forward) then
      do f=1,6,3
        do comp=1,4
          trace_a(comp,:,:)=transpose(acolt(f:f+2,(comp-1)*nsource+1:comp*nsource))
        end do
        call qa16_arm_fit_trace3(nsource+my,ty,trace_a,gv(:,:,f:f+2),edge(:,f:f+2))
      end do
    else
#endif
      allocate(be(4*my,4*nsource))
      call qa16_lap3ddlp_build_matrix_r64(my,ty(:,nsource+1:),be)
      ones=1
      zeros=0
      allocate(ialpha4(4,ncoeff,0:3,nsource),gmom(nsource,4*nsource,1,3))
      call qa16_build_tc_chialpha_r64(nsource,ty(:,:nsource),0_int64,local_edge,local_deriv,edge_basis, &
           none,none,none,ones,zeros,ialpha4)
      call qa16_omegasdlp_r64(nsource,ty(:,:nsource),ialpha4,gmom,gradient=.true.)
      deallocate(ialpha4)
#ifdef LP16_APPLE_ARM64
      if (qa16_arm_sme_available() /= 0) then
        ! qa16_arm_gemm takes its right factor row-major: acolt.
        do comp=1,3
          call qa16_arm_gemm(int(nsource,int64),6_int64,int(4*nsource,int64),gmom(1,1,1,comp),int(nsource,int64), &
               acolt,6_int64,gv(1,comp,1),int(3*nsource,int64),0)
        end do
        call qa16_arm_gemm(my,6_int64,int(4*nsource,int64),be,4*my,acolt,6_int64,edge,my,0)
      else
#endif
        do comp=1,3
          call dgemm('N','T',int(nsource,int32),6_int32,int(4*nsource,int32),1.0_real64,gmom(1,1,1,comp), &
               int(nsource,int32),acolt,6_int32,0.0_real64,gv(1,comp,1),int(3*nsource,int32))
        end do
        call dgemm('N','T',int(my,int32),6_int32,int(4*nsource,int32),1.0_real64,be,int(4*my,int32),acolt,6_int32, &
             0.0_real64,edge,int(my,int32))
#ifdef LP16_APPLE_ARM64
      end if
#endif
      deallocate(gmom,be)
#ifdef LP16_APPLE_ARM64
    end if
#endif
    deallocate(ty)
    do f=1,6
      do k=1,nsource
        nk=snx(:,k)
        gs=alpha*(rot(1,:)*gv(k,1,f)+rot(2,:)*gv(k,2,f)+rot(3,:)*gv(k,3,f))
        grads(:,k,f)=gs-dot_product(nk,gs)*nk
      end do
      fe(f,:)=edge(:nbd,f)
      do e=1,3
        if (quarter(e)) fq(f,:,e)=edge(offset(e)+1:offset(e)+4*n,f)
      end do
    end do
    deallocate(gv,edge)
    do k=1,nbd
      fe(4:6,k)=fe(4:6,k)/norm2(fe(4:6,k))
    end do
    do e=1,3
      if (.not.quarter(e)) cycle
      do k=1,4*n
        fq(4:6,k,e)=fq(4:6,k,e)/norm2(fq(4:6,k,e))
      end do
    end do
    do k=1,nsource
      kappa(k)=grads(1,k,4)+grads(2,k,5)+grads(3,k,6)
    end do

    ! The seven vector densities are W[f], G_1:3 and f_1:3 n, in that order.
    allocate(txt(3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    c=sum(sx,dim=2)/nsource
    xc=tx-spread(c,2,m)
    fits(:,:,1)=0
    do k=1,nsource
      nk=snx(:,k)
      sk=dot_product(nk,sigma(:,k))
      gs=0
      do i=1,3
        gs=gs+nk(i)*grads(:,k,i)+sigma(i,k)*grads(:,k,3+i)
      end do
      wf(:,k)=gs+(grads(1,k,1)+grads(2,k,2)+grads(3,k,3)-kappa(k)*sk)*nk
      fits(1,k,2:4)=matmul(rot,wf(:,k))
      do q=1,3
        v=(sx(q,k)-c(q))*wf(:,k)+(sigma(q,k)-2*nk(q)*sk)*nk
        v(q)=v(q)+sk
        fits(q+1,k,2:4)=matmul(rot,v)
        fits(q+4,k,2:4)=matmul(rot,sigma(q,k)*nk)
      end do
    end do

#ifdef LP16_APPLE_ARM64
    if (forward) then
      call quaternion_solve(int(nsource),7,lu,pivots,fits)
      ! Columns 1:3 give C[W]. Column 3*j+i combines C[G_j]_i and
      ! d_j S[f_i] in physical coordinates before the moment contraction.
      do f=1,7
        d=transpose(fits(f,:,:))
        do q=1,3
          projected(:,1)= rot(1,q)*d(2,:)+rot(2,q)*d(3,:)+rot(3,q)*d(4,:)
          projected(:,2)=-rot(1,q)*d(1,:)+rot(2,q)*d(4,:)-rot(3,q)*d(3,:)
          projected(:,3)=-rot(1,q)*d(4,:)-rot(2,q)*d(1,:)+rot(3,q)*d(2,:)
          projected(:,4)= rot(1,q)*d(3,:)-rot(2,q)*d(2,:)-rot(3,q)*d(1,:)
          if (f<=4) then
            rhs(:,:,3*(f-1)+q)=projected
          else
            col=3*q+(f-4)
            rhs(:,:,col)=rhs(:,:,col)+projected
          end if
        end do
      end do
      do first=1,m,batch
        last=min(first+batch-1,m)
        nt=last-first+1
        allocate(moments(nt,nsource,4),val(nt,ncols))
        call qa16_lap3ddlp_edge_translate_r64(nt,txt(:,first:last),nbd,local_edge,local_deriv,edge_basis, &
             w1(:,:,first:last),w3(:,:,first:last),omega(first:last),moments)
        call dgemm('N','N',int(nt,int32),ncols,fit_size,1.0_real64,moments,int(nt,int32), &
             rhs,fit_size,0.0_real64,val,int(nt,int32))
        do i=1,nt
          j=first+i-1
          an=tnx(:,j)
          usn(:,j)=(an(1)*val(i,4:6)+an(2)*val(i,7:9)+an(3)*val(i,10:12) &
                    -dot_product(an,xc(:,j))*val(i,1:3))/(4*pi)
        end do
        deallocate(moments,val)
      end do
    else
#endif
    ! (a.grad) S[f]: vec C[[0; f_i n]] for the three f_i as 3m targets of one
    ! edge integrand, each dotted with the target's normal.
    allocate(txt3(3,3*m),at(4,ncoeff,m),at3(4,ncoeff,3*m))
    do i=1,3
      call qa16_lap3ddlp_fit_r64(md,fits(i+4,:,:),d,lu,pivots)
      call qa16_lap3ddlp_translate_r64(m,txt,d,at3(:,:,(i-1)*m+1:i*m))
      txt3(:,(i-1)*m+1:i*m)=txt
    end do
    allocate(g1(nbd,0:3,3*m),g3(nbd,0:3,3*m),gas(0:3,3*m))
    call qa16_lap3ddlp_edge_integrand_r64(3*m,txt3,nbd,local_edge,local_deriv,edge_basis, &
         at3,g1,g3,gas)
    deallocate(at3,txt3)
    do i=1,3
      do j=1,m
        kk=(i-1)*m+j
        do comp=1,3
          s1=0
          s3=0
          do e=1,3
            do k=1,n
              s1=s1+g1(k+(e-1)*n,comp,kk)*w1(k,e,j)
              s3=s3+g3(k+(e-1)*n,comp,kk)*w3(k,e,j)
            end do
          end do
          local(comp)=s1+s3+gas(comp,kk)*omega(j)
        end do
        gs=rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3)
        usn(i,j)=dot_product(tnx(:,j),gs)/(4*pi)
      end do
    end do
    deallocate(g1,g3,gas)

    ! grad div S[v]: vec C of sum_m a_m G_m - (a.(x-c)) W[f], components i, j, k
    ! of g1(:,0:3,:).
    allocate(at_comb(4,ncoeff,m))
    do q=0,3
      call qa16_lap3ddlp_fit_r64(md,fits(q+1,:,:),d,lu,pivots)
      call qa16_lap3ddlp_translate_r64(m,txt,d,at)
      do j=1,m
        if (q == 0) then
          coef=-dot_product(tnx(:,j),xc(:,j))
          at_comb(:,:,j)=coef*at(:,:,j)
        else
          at_comb(:,:,j)=at_comb(:,:,j)+tnx(q,j)*at(:,:,j)
        end if
      end do
    end do
    deallocate(at)
    allocate(g1(nbd,0:3,m),g3(nbd,0:3,m),gas(0:3,m))
    call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at_comb,g1,g3,gas)
    do j=1,m
      do comp=1,3
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+g1(k+(e-1)*n,comp,j)*w1(k,e,j)
            s3=s3+g3(k+(e-1)*n,comp,j)*w3(k,e,j)
          end do
        end do
        local(comp)=s1+s3+gas(comp,j)*omega(j)
      end do
      usn(:,j)=usn(:,j)+(rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3))/(4*pi)
    end do
    deallocate(at_comb,g1,g3,gas)
#ifdef LP16_APPLE_ARM64
    end if
#endif
    deallocate(txt)

    ! The edges' (((n x v).dl) r - (n.v) r x dl)/r^3 for v = ((y-x).a) f on the
    ! 1/R^3 weights, r here y-x, so the term is subtracted; an rfc = 4 pair takes
    ! it on the edge's quarters, with dtau = dt/4 for their local parameter t.
    allocate(qline(3,m))
    qline=0
    do e=1,3
      if (.not.quarter(e)) cycle
      je=pack([(j,j=1,m)],levels(e,:)==4)
      me=size(je)
      allocate(sq(3,n,4),sqall(3,sum(nq),4),lq(4,me),tq(4,me),wq1(n,4,me),wq3(n,4,me),wq5(n,4,me), &
           wqf1(n,4,me),wqf3(n,4,me),wqf5(n,4,me))
      do s=1,4
        sq(:,:,s)=sxbd(:,s*n+1:(s+1)*n,e)
        sqall(:,:n,s)=sq(:,:,s)
        lo=nq(1)+1
        do level=2,4
          hi=lo+nq(level)-1
          sqall(:,lo:hi,s)=matmul(sq(:,:,s),transpose(p(lo:hi,:)))
          lo=hi+1
        end do
      end do
      call linepot16_build_ssq_weights_r64(me,tx(:,je),n,4_int64,nq,sq,tgl,legmat, &
           transform_hi,transform_lo,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
      call linepot16_line3weights_uniform_refinement_r64(me,tx(:,je),n,4_int64,lq,nq,sq, &
           sqall,wparam,p,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
      do i=1,me
        j=je(i)
        an=tnx(:,j)
        do s=1,4
          do k=1,n
            r=sq(:,k,s)-tx(:,j)
            dy=sxbd_deriv(:,s*n+k,e)
            fv=fq(1:3,(s-1)*n+k,e)
            ne=fq(4:6,(s-1)*n+k,e)
            g=dot_product(r,an)*wq3(k,s,i)/(4*norm2(r)**3)
            qline(:,j)=qline(:,j)+g*(((ne(2)*fv(3)-ne(3)*fv(2))*dy(1)+(ne(3)*fv(1)-ne(1)*fv(3))*dy(2) &
                 +(ne(1)*fv(2)-ne(2)*fv(1))*dy(3))*r-dot_product(ne,fv) &
                 *[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)])
          end do
        end do
      end do
      deallocate(sq,sqall,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5)
    end do
    do j=1,m
      line=qline(:,j)
      an=tnx(:,j)
      do e=1,3
        if (levels(e,j)==4) cycle
        do k=1,n
          r=sxbd(:,k,e)-tx(:,j)
          dy=sxbd_deriv(:,k,e)
          fv=fe(1:3,(e-1)*n+k)
          ne=fe(4:6,(e-1)*n+k)
          g=dot_product(r,an)*w3(k,e,j)/norm2(r)**3
          line=line+g*(((ne(2)*fv(3)-ne(3)*fv(2))*dy(1)+(ne(3)*fv(1)-ne(1)*fv(3))*dy(2) &
               +(ne(1)*fv(2)-ne(2)*fv(1))*dy(3))*r-dot_product(ne,fv) &
               *[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)])
        end do
      end do
      usn(:,j)=usn(:,j)-line/(4*pi)
    end do
  end subroutine

  ! The Stokes DLP's traction of one source patch at its near and self targets,
  ! with the target normal a of lp16_sto3ddlpn_direct_r64. One Stokes' theorem
  ! on the patch takes the hypersingular kernel to the patch's surface gradient
  ! of f, as Maue's identity does for the Laplace DLP's gradient. With r=x-y,
  ! F_j = grad_s f_j, g = sum_j n_j F_j - (div_s f) n (so n.g = -div_s f), the
  ! Laplace layers S, D componentwise and T_S the Stokes SLP's traction
  ! (lp16_sto3dslpn_closepanel_r64),
  !   t = 2 a div D[f] + (a.grad) D[f] + grad(a.D[f])
  !     + 2 T_S[g] - 2 a div S[g] - (a.grad) S[g] - grad S[a.g]
  !     - (1/(4 pi)) int_edges ((2 a (r.q) + (r.a) q + r (a.q))/r^3
  !                             - 6 r (r.a)(r.q)/r^5),   q = dl x f,
  ! where grad D[f_j] = -vec C[[0; F_j]] + (1/(4 pi)) int_edges f_j r x dl/r^3
  ! and grad S[sigma] = vec C[[0; sigma n]], C as in lp16_sto3ddlp_closepanel_r64.
  ! The surface parts of 2 a div D[f] and 2 a div S[g] are the same integral,
  ! and so are the edges' two 2 a (r.q) terms, so neither is formed. What is
  ! left of the surface part is
  !   t_i = a.vec C[[0; g_i n - F_i]] + (vec C[[0; sum_m a_m Z_m - 2 (a.(x-c)) W[g]]])_i,
  !   Z_m = 2 (y-c)_m W[g] - 2 (div_s f) e_m + (g_m + 4 n_m div_s f) n - F_m,
  ! with W of lp16_sto3dslpn_closepanel_r64 and c the mean VR node: three
  ! densities as 3m targets of one edge integrand, and four that do not depend on
  ! the target, combined target by target before one more. The edges take
  !   (1/(4 pi)) int_edges ((-(r.a) q - r (a.q) + f (a.(r x dl)) + (a.f) r x dl
  !        - 2 (r.a) (((n x g).dl) r + (div_s f) r x dl))/r^3 + 6 r (r.a) (f.(r x dl))/r^5)
  ! on the 1/R^3 and 1/R^5 line weights, on the quarters of the edges with an
  ! rfc = 4 pair as the Stokes DLP's. On a quarter that takes the singularity
  ! swap the 1/R^5 sum is split as in lp16_lap3ddlpn_closepanel_r64: its
  ! numerator is (r x dl).W with W = (r.a) f r, W = A + |t-z|^2 B for the swap's
  ! root z and the linear A(t) = Im(W(z) (t-conj z))/Im z, so the sum takes the
  ! 1/R^3 weights plus Im(W(z).K)/Im z, K = sum (w5-w3) (t-conj z) (r x dy)/R^5,
  ! with r(z) and f(z) from the barycentric interpolants of the quarter's nodes.
  ! f, n and g take one quaternion fit each
  ! for their surface gradients at the VR nodes and their values on the edges;
  ! g is formed from f's gradient, so W[g] holds the second derivatives of f's
  ! fit. sigma_x(:,j) is taken off f at target j, which changes the edges'
  ! f only: on a closed surface the traction of a constant density is zero, so
  ! with f(x_j) there and in the direct regions (lp16_sto3ddlpn_direct_r64) the
  ! edge densities vanish at the target and the patches' edge terms no longer
  ! cancel from large values. The other arguments are those of
  ! lp16_sto3dslpn_closepanel_r64, with the traction udn(:,j) at target j.
  subroutine lp16_sto3ddlpn_closepanel_r64(m, tx, tnx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, udn, sigma, rfc, sigma_x)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), tnx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: udn(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    real(real64), intent(in), optional :: sigma_x(3,m)
    integer(int64) :: n, nbd, levels(3,m), i, j, e, k, kk, my, s, lo, hi, level, me, offset(3), first, ncol
    real(real64) :: omega(m), a(4,nsource), d(4,nsource), density(nsource,4), c(3), xc(3,m), local(3)
    real(real64) :: grads(3,nsource,9), fe(9,3*nquad), fq(9,4*nquad,3), kappa(nsource), gm(3,nsource)
    real(real64) :: v(3), nk(3), coef, r(3), dy(3), ne(3), ft(3), ge(3), an(3), fx(3), rxd(3), qv(3), ra, rr, s1, s3
    real(real64) :: line(3), sk, gs(3), divf, lambda(nquad)
    complex(real64) :: z, zq, s0, rz(3), fz(3), kz(3)
    logical :: swap
    real(real64) :: wf(3,nsource), sxt(3,nsource), none(0,nsource), ones(nsource), zeros(3,nsource), acolt(9,4*nsource)
    complex(real64), allocatable :: at(:,:,:), at_comb(:,:,:), at3(:,:,:), ialpha4(:,:,:,:)
    real(real64), allocatable :: ty(:,:), gmom(:,:,:,:), be(:,:), gv(:,:,:), edge(:,:)
    real(real64), allocatable :: txt(:,:), txt3(:,:), g1(:,:,:), g3(:,:,:), gas(:,:)
    integer :: f, q, comp, pass
    logical :: quarter(3)
    integer(int64), allocatable :: je(:), lq(:,:)
    complex(real64), allocatable :: tq(:,:)
    real(real64), allocatable :: sq(:,:,:), sqall(:,:,:), qline(:,:)
    real(real64), allocatable :: wq1(:,:,:), wq3(:,:,:), wq5(:,:,:), wqf1(:,:,:), wqf3(:,:,:), wqf5(:,:,:)
    external :: dgemm
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    complex(real64), allocatable :: troot(:,:)
    integer :: info

    if (m == 0) return
    if (.not. if_lu) then
      ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
      lu(:,:,1)=0
      lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
      lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
      lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
      call quaternion_factor(int(nsource),lu,pivots,info)
      if (info /= 0) error stop 'layerpot16: DLP factorization failed'
    end if
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=5)
    call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=5)
    omega=0
    call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega)
    where (self) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    ! The fits of f_j, n_m and g_l, their frame gradients at the VR nodes and
    ! values at the edge nodes, and at the level-2 nodes of the edges with an
    ! rfc = 4 pair, through the maps of lp16_sto3dslpn_closepanel_r64: f and n
    ! first, then g from f's gradient.
    quarter=[(any(levels(e,:)==4),e=1,3)]
    my=nbd+4*n*count(quarter)
    allocate(ty(3,my))
    lo=nbd
    do e=1,3
      ty(:,(e-1)*n+1:e*n)=sxbd(:,:n,e)
      offset(e)=lo
      if (.not.quarter(e)) cycle
      ty(:,lo+1:lo+4*n)=sxbd(:,n+1:5*n,e)
      lo=lo+4*n
    end do
    allocate(be(4*my,4*nsource))
    call qa16_lap3ddlp_build_matrix_r64(my,alpha*matmul(rot,ty-spread(origin,2,my)),be)
    sxt=alpha*matmul(rot,sx-spread(origin,2,nsource))
    ones=1
    zeros=0
    allocate(ialpha4(4,ncoeff,0:3,nsource),gmom(nsource,4*nsource,1,3))
    call qa16_build_tc_chialpha_r64(nsource,sxt,0_int64,local_edge,local_deriv,edge_basis, &
         none,none,none,ones,zeros,ialpha4)
    call qa16_omegasdlp_r64(nsource,sxt,ialpha4,gmom,gradient=.true.)
    deallocate(ialpha4)
    allocate(gv(nsource,3,9),edge(my,9))
    density(:,1)=0
    do pass=1,2
      first=merge(1,7,pass==1)
      ncol=merge(6,3,pass==1)
      do f=merge(1,3,pass==1),merge(2,3,pass==1)
        do k=1,nsource
          if (f == 1) then
            v=sigma(:,k)
          else if (f == 2) then
            v=snx(:,k)
          else
            v=gm(:,k)
          end if
          density(k,2:4)=rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3)
        end do
        call qa16_lap3ddlp_fit_r64(md,density,a,lu,pivots)
        do j=1,3
          kk=3*(f-1)+j
          acolt(kk,1:nsource)=rot(1,j)*a(2,:)+rot(2,j)*a(3,:)+rot(3,j)*a(4,:)
          acolt(kk,nsource+1:2*nsource)=-rot(1,j)*a(1,:)+rot(2,j)*a(4,:)-rot(3,j)*a(3,:)
          acolt(kk,2*nsource+1:3*nsource)=-rot(1,j)*a(4,:)-rot(2,j)*a(1,:)+rot(3,j)*a(2,:)
          acolt(kk,3*nsource+1:4*nsource)=rot(1,j)*a(3,:)-rot(2,j)*a(2,:)-rot(3,j)*a(1,:)
        end do
      end do
#ifdef LP16_APPLE_ARM64
      if (qa16_arm_sme_available() /= 0) then
        do comp=1,3
          call qa16_arm_gemm(int(nsource,int64),ncol,int(4*nsource,int64),gmom(1,1,1,comp),int(nsource,int64), &
               acolt(first,1),9_int64,gv(1,comp,first),int(3*nsource,int64),0)
        end do
        call qa16_arm_gemm(my,ncol,int(4*nsource,int64),be,4*my,acolt(first,1),9_int64,edge(1,first),my,0)
      else
#endif
        do comp=1,3
          call dgemm('N','T',int(nsource,int32),int(ncol,int32),int(4*nsource,int32),1.0_real64,gmom(1,1,1,comp), &
               int(nsource,int32),acolt(first,1),9_int32,0.0_real64,gv(1,comp,first),int(3*nsource,int32))
        end do
        call dgemm('N','T',int(my,int32),int(ncol,int32),int(4*nsource,int32),1.0_real64,be,int(4*my,int32), &
             acolt(first,1),9_int32,0.0_real64,edge(1,first),int(my,int32))
#ifdef LP16_APPLE_ARM64
      end if
#endif
      do f=int(first),int(first+ncol-1)
        do k=1,nsource
          nk=snx(:,k)
          gs=alpha*(rot(1,:)*gv(k,1,f)+rot(2,:)*gv(k,2,f)+rot(3,:)*gv(k,3,f))
          grads(:,k,f)=gs-dot_product(nk,gs)*nk
        end do
        fe(f,:)=edge(:nbd,f)
        do e=1,3
          if (quarter(e)) fq(f,:,e)=edge(offset(e)+1:offset(e)+4*n,f)
        end do
      end do
      if (pass == 2) exit
      do k=1,nsource
        nk=snx(:,k)
        divf=grads(1,k,1)+grads(2,k,2)+grads(3,k,3)
        gm(:,k)=nk(1)*grads(:,k,1)+nk(2)*grads(:,k,2)+nk(3)*grads(:,k,3)-divf*nk
      end do
    end do
    deallocate(gmom,be,ty,gv,edge)
    do k=1,nbd
      fe(4:6,k)=fe(4:6,k)/norm2(fe(4:6,k))
    end do
    do e=1,3
      if (.not.quarter(e)) cycle
      do k=1,4*n
        fq(4:6,k,e)=fq(4:6,k,e)/norm2(fq(4:6,k,e))
      end do
    end do
    do k=1,nsource
      kappa(k)=grads(1,k,4)+grads(2,k,5)+grads(3,k,6)
    end do

    ! a.vec C[[0; g_i n - F_i]]: the three densities as 3m targets of one edge
    ! integrand, each dotted with the target's normal.
    allocate(txt(3,m),txt3(3,3*m),at(4,ncoeff,m),at3(4,ncoeff,3*m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    density(:,1)=0
    do i=1,3
      do k=1,nsource
        v=gm(i,k)*snx(:,k)-grads(:,k,i)
        density(k,2:4)=rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3)
      end do
      call qa16_lap3ddlp_fit_r64(md,density,d,lu,pivots)
      call qa16_lap3ddlp_translate_r64(m,txt,d,at3(:,:,(i-1)*m+1:i*m))
      txt3(:,(i-1)*m+1:i*m)=txt
    end do
    allocate(g1(nbd,0:3,3*m),g3(nbd,0:3,3*m),gas(0:3,3*m))
    call qa16_lap3ddlp_edge_integrand_r64(3*m,txt3,nbd,local_edge,local_deriv,edge_basis, &
         at3,g1,g3,gas)
    deallocate(at3,txt3)
    do i=1,3
      do j=1,m
        kk=(i-1)*m+j
        do comp=1,3
          s1=0
          s3=0
          do e=1,3
            do k=1,n
              s1=s1+g1(k+(e-1)*n,comp,kk)*w1(k,e,j)
              s3=s3+g3(k+(e-1)*n,comp,kk)*w3(k,e,j)
            end do
          end do
          local(comp)=s1+s3+gas(comp,kk)*omega(j)
        end do
        gs=rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3)
        udn(i,j)=dot_product(tnx(:,j),gs)/(4*pi)
      end do
    end do
    deallocate(g1,g3,gas)

    ! vec C of sum_m a_m Z_m - 2 (a.(x-c)) W[g], components i, j, k of g1(:,0:3,:).
    c=sum(sx,dim=2)/nsource
    xc=tx-spread(c,2,m)
    do k=1,nsource
      nk=snx(:,k)
      sk=dot_product(nk,gm(:,k))
      gs=0
      do i=1,3
        gs=gs+nk(i)*grads(:,k,6+i)+gm(i,k)*grads(:,k,3+i)
      end do
      wf(:,k)=gs+(grads(1,k,7)+grads(2,k,8)+grads(3,k,9)-kappa(k)*sk)*nk
    end do
    allocate(at_comb(4,ncoeff,m))
    density(:,1)=0
    do q=0,3
      do k=1,nsource
        nk=snx(:,k)
        if (q == 0) then
          v=wf(:,k)
        else
          sk=dot_product(nk,gm(:,k))
          v=2*(sx(q,k)-c(q))*wf(:,k)+(gm(q,k)-4*nk(q)*sk)*nk-grads(:,k,q)
          v(q)=v(q)+2*sk
        end if
        density(k,2:4)=rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3)
      end do
      call qa16_lap3ddlp_fit_r64(md,density,d,lu,pivots)
      call qa16_lap3ddlp_translate_r64(m,txt,d,at)
      do j=1,m
        if (q == 0) then
          coef=-2*dot_product(tnx(:,j),xc(:,j))
          at_comb(:,:,j)=coef*at(:,:,j)
        else
          at_comb(:,:,j)=at_comb(:,:,j)+tnx(q,j)*at(:,:,j)
        end if
      end do
    end do
    deallocate(at)
    allocate(g1(nbd,0:3,m),g3(nbd,0:3,m),gas(0:3,m))
    call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at_comb,g1,g3,gas)
    do j=1,m
      do comp=1,3
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+g1(k+(e-1)*n,comp,j)*w1(k,e,j)
            s3=s3+g3(k+(e-1)*n,comp,j)*w3(k,e,j)
          end do
        end do
        local(comp)=s1+s3+gas(comp,j)*omega(j)
      end do
      udn(:,j)=udn(:,j)+(rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3))/(4*pi)
    end do
    deallocate(at_comb,g1,g3,gas,txt)

    ! The edges, with r here y-x and q = dl x f; an rfc = 4 pair takes them on
    ! the edge's quarters, with dtau = dt/4 for their local parameter t.
    allocate(qline(3,m))
    qline=0
    fx=0
    ! Barycentric weights of the Gauss nodes.
    do k=1,n
      lambda(k)=1
      do i=1,n
        if (i /= k) lambda(k)=lambda(k)*(tgl(k)-tgl(i))
      end do
      lambda(k)=1/lambda(k)
    end do
    do e=1,3
      if (.not.quarter(e)) cycle
      je=pack([(j,j=1,m)],levels(e,:)==4)
      me=size(je)
      allocate(sq(3,n,4),sqall(3,sum(nq),4),lq(4,me),tq(4,me),wq1(n,4,me),wq3(n,4,me),wq5(n,4,me), &
           wqf1(n,4,me),wqf3(n,4,me),wqf5(n,4,me))
      do s=1,4
        sq(:,:,s)=sxbd(:,s*n+1:(s+1)*n,e)
        sqall(:,:n,s)=sq(:,:,s)
        lo=nq(1)+1
        do level=2,4
          hi=lo+nq(level)-1
          sqall(:,lo:hi,s)=matmul(sq(:,:,s),transpose(p(lo:hi,:)))
          lo=hi+1
        end do
      end do
      call linepot16_build_ssq_weights_r64(me,tx(:,je),n,4_int64,nq,sq,tgl,legmat, &
           transform_hi,transform_lo,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=5)
      call linepot16_line3weights_uniform_refinement_r64(me,tx(:,je),n,4_int64,lq,nq,sq, &
           sqall,wparam,p,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=5)
      do i=1,me
        j=je(i)
        an=tnx(:,j)
        if (present(sigma_x)) fx=sigma_x(:,j)
        do s=1,4
          z=tq(s,i)
          swap=lq(s,i) == 4 .and. aimag(z) /= 0
          s0=0
          rz=0
          fz=0
          kz=0
          do k=1,n
            r=sq(:,k,s)-tx(:,j)
            dy=sxbd_deriv(:,s*n+k,e)
            ft=fq(1:3,(s-1)*n+k,e)-fx
            ne=fq(4:6,(s-1)*n+k,e)
            ge=fq(7:9,(s-1)*n+k,e)
            rxd=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
            qv=[dy(2)*ft(3)-dy(3)*ft(2),dy(3)*ft(1)-dy(1)*ft(3),dy(1)*ft(2)-dy(2)*ft(1)]
            ra=dot_product(r,an)
            rr=norm2(r)
            qline(:,j)=qline(:,j)+((ra*qv+dot_product(an,qv)*r-dot_product(an,rxd)*ft-dot_product(an,ft)*rxd &
                 -2*ra*(((ne(2)*ge(3)-ne(3)*ge(2))*dy(1)+(ne(3)*ge(1)-ne(1)*ge(3))*dy(2) &
                 +(ne(1)*ge(2)-ne(2)*ge(1))*dy(3))*r-dot_product(ne,ge)*rxd))*wq3(k,s,i)/rr**3 &
                 -6*ra*dot_product(ft,rxd)*r*merge(wq3(k,s,i),wq5(k,s,i),swap)/rr**5)/4
            if (.not.swap) cycle
            zq=lambda(k)/(z-tgl(k))
            s0=s0+zq
            rz=rz+zq*r
            fz=fz+zq*ft
            kz=kz+(wq5(k,s,i)-wq3(k,s,i))/rr**5*(tgl(k)-conjg(z))*rxd
          end do
          if (swap) qline(:,j)=qline(:,j)-6*aimag(sum(rz*an)*sum(fz*kz)*rz/s0**3)/aimag(z)/4
        end do
      end do
      deallocate(sq,sqall,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5)
    end do
    do j=1,m
      line=qline(:,j)
      an=tnx(:,j)
      if (present(sigma_x)) fx=sigma_x(:,j)
      do e=1,3
        if (levels(e,j)==4) cycle
        do k=1,n
          r=sxbd(:,k,e)-tx(:,j)
          dy=sxbd_deriv(:,k,e)
          ft=fe(1:3,(e-1)*n+k)-fx
          ne=fe(4:6,(e-1)*n+k)
          ge=fe(7:9,(e-1)*n+k)
          rxd=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
          qv=[dy(2)*ft(3)-dy(3)*ft(2),dy(3)*ft(1)-dy(1)*ft(3),dy(1)*ft(2)-dy(2)*ft(1)]
          ra=dot_product(r,an)
          rr=norm2(r)
          line=line+(ra*qv+dot_product(an,qv)*r-dot_product(an,rxd)*ft-dot_product(an,ft)*rxd &
               -2*ra*(((ne(2)*ge(3)-ne(3)*ge(2))*dy(1)+(ne(3)*ge(1)-ne(1)*ge(3))*dy(2) &
               +(ne(1)*ge(2)-ne(2)*ge(1))*dy(3))*r-dot_product(ne,ge)*rxd))*w3(k,e,j)/rr**3 &
               -6*ra*dot_product(ft,rxd)*r*w5(k,e,j)/rr**5
        end do
      end do
      udn(:,j)=udn(:,j)+line/(4*pi)
    end do
  end subroutine

end module
