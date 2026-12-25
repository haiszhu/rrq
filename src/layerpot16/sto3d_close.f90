! FP64 order-8 Stokes layers near and on the patch, unit viscosity: the order-8
! counterparts of the closepanel routines below, with one 8-node
! panel per edge. frame holds the rotation, the origin and the scale of the fit,
! frame(:9), frame(10:12) and frame(13), and the edge nodes local_edge with the
! tangents local_deriv are in that frame. snx are the normals of the edge
! winding, qhat is the gauge direction of the solid angle, and fit_order takes
! the VR8 values to the VR10 nodes of the fit. self marks the targets on the patch and
! har_leaf a piece of one. rfc is the level of each edge, and info is nonzero if
! the fit fails.
module lp8_sto3d_close_mod
  use iso_fortran_env, only: int64, real64
  use iso_c_binding, only: c_int, c_int32_t
  use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64, linepot_line3weights_uniform_refinement_r64
  use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64
  implicit none
  private
  public :: lp8_sto3dslp_closepanel_r64, lp8_sto3dslpn_closepanel_r64, lp8_sto3ddlp_closepanel_r64, lp8_sto3ddlpn_closepanel_r64
  integer, parameter :: nsource=36
  real(real64), parameter :: pi=acos(-1._real64)
contains

  subroutine lp8_sto3dslp_closepanel_r64(m, tx, self, sx, snx, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, fit_order, local_edge, local_deriv, tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, &
       us, sigma, info, har_leaf)
    use quatapprox, only: qa_sto3d_fit, qa_sto3d_build_fit_r64, qa_sto3d_translate_edge_integrand_r64
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m), har_leaf
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(in) :: qhat(3), frame(13)
    real(real64), intent(in) :: fit_order(56,nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(out) :: us(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(c_int32_t), intent(out) :: info
    integer(int64) :: nbd, j, k, rfc(3,m)
    real(real64) :: rot(3,3), origin(3), alpha, sxbd_end(3,2,3), omega(m), v(3)
    real(real64) :: txt(3,m), none(3,1), sxt(3,nsource), nxt(3,nsource), density(3,nsource)
    type(qa_sto3d_fit) :: fit
    real(real64), allocatable :: weff1(:,:,:), weff3(:,:,:), weff5(:,:,:), w1(:,:,:), line(:,:,:)
    complex(real64) :: troot(3,m)
    complex(real64), allocatable :: correction(:,:,:)
    if (m == 0) return
    nbd=3*nquad
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    do j=1,m
      v=tx(:,j)-origin
      txt(:,j)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    ! The levels, roots and weights, then the solid angle from the same roots.
    allocate(weff1(nquad,3,m),weff3(nquad,3,0),weff5(nquad,3,0),w1(nquad,3,m),correction(0,3,m))
    call linepot_build_ssq_weights_r64(m,tx,nquad,3_int64,nq,sxbd(:,:nquad,:),tgl,legmat,transform_hi,transform_lo, &
         rfc,troot,w1,weff1,max_power=1,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,nquad,3_int64,rfc,nq,sxbd,wparam,p,weff1,weff3,weff5,max_power=1)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,nquad,3_int64,nq,sxbd,sxbd_deriv,wparam,sxbd_end, &
         qhat,tgl,wgl,legmat,transform_hi,transform_lo,rfc,troot,omega,ssq_w1=w1,weff1=weff1)
    where (self.and.(.not.har_leaf.or.omega < -pi)) omega=omega+2*pi
    ! The weights of the distance in the frame of the fit.
    weff1=weff1/alpha
    ! The fits of the density.
    do k=1,nsource
      v=sx(:,k)-origin
      sxt(:,k)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=snx(:,k)
      nxt(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=sigma(:,k)
      density(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    call qa_sto3d_build_fit_r64(11_c_int,sxt,nxt,fit_order,density,nbd,local_edge,local_deriv,fit,info)
    if (info /= 0) return
    allocate(line(nbd,1,1))
    call qa_sto3d_translate_edge_integrand_r64(11_c_int,m,txt,none,nbd,local_edge,local_deriv,fit,weff1,line,omega,us)
    do j=1,m
      v=us(:,j)
      us(:,j)=(v(1)*rot(1,:)+v(2)*rot(2,:)+v(3)*rot(3,:))/alpha
    end do
  end subroutine

  subroutine lp8_sto3dslpn_closepanel_r64(m, tx, tnx, self, sx, snx, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, fit_order, local_edge, local_deriv, tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, &
       usn, sigma, info, har_leaf)
    use quatapprox, only: qa_sto3d_fit, qa_sto3d_build_fit_r64, qa_sto3d_translate_edge_integrand_r64
    use linepot_lap3d_edge_weights_mod, only: linepot_sto3dslpn_edge_weights_r64
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), tnx(3,m)
    logical, intent(in) :: self(m), har_leaf
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(in) :: qhat(3), frame(13)
    real(real64), intent(in) :: fit_order(56,nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(out) :: usn(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(c_int32_t), intent(out) :: info
    integer(int64), parameter :: batch=256
    integer(int64) :: nbd, i, j, k, first, nt, rfc(3,m)
    real(real64) :: rot(3,3), origin(3), alpha, sxbd_end(3,2,3), omega(m), v(3)
    real(real64) :: txt(3,m), tnt(3,m), sxt(3,nsource), nxt(3,nsource), density(3,nsource), lambda(nquad)
    type(qa_sto3d_fit) :: fit
    real(real64), allocatable :: weff1(:,:,:), weff3(:,:,:), weff5(:,:,:), w1(:,:,:), line(:,:,:)
    complex(real64) :: troot(3,m)
    complex(real64), allocatable :: correction(:,:,:)
    if (m == 0) return
    nbd=3*nquad
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    do j=1,m
      v=tx(:,j)-origin
      txt(:,j)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=tnx(:,j)
      tnt(:,j)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    ! The levels, roots and weights, then the solid angle from the same roots.
    allocate(weff1(nquad,3,m),weff3(nquad,3,m),weff5(nquad,3,0),w1(nquad,3,m),correction(1,3,m))
    call linepot_build_ssq_weights_r64(m,tx,nquad,3_int64,nq,sxbd(:,:nquad,:),tgl,legmat,transform_hi,transform_lo, &
         rfc,troot,w1,weff1,max_power=3,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,nquad,3_int64,rfc,nq,sxbd,wparam,p,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,nquad,3_int64,nq,sxbd,sxbd_deriv,wparam,sxbd_end, &
         qhat,tgl,wgl,legmat,transform_hi,transform_lo,rfc,troot,omega,ssq_w1=w1,weff1=weff1)
    where (self.and.(.not.har_leaf.or.omega < -pi)) omega=omega+2*pi
    ! The weights of the distance in the frame of the fit.
    weff1=weff1/alpha
    weff3=weff3/alpha**3
    ! The fits of the density.
    do k=1,nsource
      v=sx(:,k)-origin
      sxt(:,k)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=snx(:,k)
      nxt(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=sigma(:,k)
      density(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    call qa_sto3d_build_fit_r64(12_c_int,sxt,nxt,fit_order,density,nbd,local_edge,local_deriv,fit,info)
    if (info /= 0) return
    ! The edge weights and the edge integrals.
    lambda=[(sqrt((1-tgl(i)**2)*wgl(i))*(-1)**i,i=1,nquad)]
    allocate(line(nbd,3,min(batch,m)))
    do first=1,m,batch
      nt=min(batch,m-first+1)
      call linepot_sto3dslpn_edge_weights_r64(nt,txt(:,first:),tnt(:,first:),local_edge,tgl,lambda,rfc(:,first:),troot(:,first:), &
           correction(:,:,first:),weff1(:,:,first:),weff3(:,:,first:),line)
      call qa_sto3d_translate_edge_integrand_r64(12_c_int,nt,txt(:,first:),tnt(:,first:),nbd,local_edge,local_deriv,fit, &
           weff1(:,:,first:),line,omega(first:),usn(:,first:))
    end do
    do j=1,m
      v=usn(:,j)
      usn(:,j)=(v(1)*rot(1,:)+v(2)*rot(2,:)+v(3)*rot(3,:))
    end do
  end subroutine

  subroutine lp8_sto3ddlp_closepanel_r64(m, tx, self, sx, snx, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, fit_order, local_edge, local_deriv, tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, &
       ud, sigma, info, har_leaf)
    use quatapprox, only: qa_sto3d_fit, qa_sto3d_build_fit_r64, qa_sto3d_translate_edge_integrand_r64
    use linepot_lap3d_edge_weights_mod, only: linepot_sto3ddlp_edge_weights_r64
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m), har_leaf
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(in) :: qhat(3), frame(13)
    real(real64), intent(in) :: fit_order(56,nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(out) :: ud(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(c_int32_t), intent(out) :: info
    integer(int64), parameter :: batch=256
    integer(int64) :: nbd, i, j, k, first, nt, rfc(3,m)
    real(real64) :: rot(3,3), origin(3), alpha, sxbd_end(3,2,3), omega(m), v(3)
    real(real64) :: txt(3,m), none(3,1), sxt(3,nsource), nxt(3,nsource), density(3,nsource), lambda(nquad)
    type(qa_sto3d_fit) :: fit
    real(real64), allocatable :: weff1(:,:,:), weff3(:,:,:), weff5(:,:,:), w1(:,:,:), line(:,:,:)
    complex(real64) :: troot(3,m)
    complex(real64), allocatable :: correction(:,:,:)
    if (m == 0) return
    nbd=3*nquad
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    do j=1,m
      v=tx(:,j)-origin
      txt(:,j)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    ! The levels, roots and weights, then the solid angle from the same roots.
    allocate(weff1(nquad,3,m),weff3(nquad,3,m),weff5(nquad,3,0),w1(nquad,3,m),correction(1,3,m))
    call linepot_build_ssq_weights_r64(m,tx,nquad,3_int64,nq,sxbd(:,:nquad,:),tgl,legmat,transform_hi,transform_lo, &
         rfc,troot,w1,weff1,max_power=3,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,nquad,3_int64,rfc,nq,sxbd,wparam,p,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,nquad,3_int64,nq,sxbd,sxbd_deriv,wparam,sxbd_end, &
         qhat,tgl,wgl,legmat,transform_hi,transform_lo,rfc,troot,omega,ssq_w1=w1,weff1=weff1)
    where (self.and.(.not.har_leaf.or.omega < -pi)) omega=omega+2*pi
    ! The weights of the distance in the frame of the fit.
    weff1=weff1/alpha
    weff3=weff3/alpha**3
    ! The fits of the density.
    do k=1,nsource
      v=sx(:,k)-origin
      sxt(:,k)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=snx(:,k)
      nxt(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=sigma(:,k)
      density(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    call qa_sto3d_build_fit_r64(10_c_int,sxt,nxt,fit_order,density,nbd,local_edge,local_deriv,fit,info)
    if (info /= 0) return
    ! The edge weights and the edge integrals.
    lambda=[(sqrt((1-tgl(i)**2)*wgl(i))*(-1)**i,i=1,nquad)]
    allocate(line(nbd,6,min(batch,m)))
    do first=1,m,batch
      nt=min(batch,m-first+1)
      call linepot_sto3ddlp_edge_weights_r64(nt,txt(:,first:),local_edge,tgl,lambda,rfc(:,first:),troot(:,first:), &
           correction(:,:,first:),weff1(:,:,first:),weff3(:,:,first:),line)
      call qa_sto3d_translate_edge_integrand_r64(10_c_int,nt,txt(:,first:),none,nbd,local_edge,local_deriv,fit, &
           weff1(:,:,first:),line,omega(first:),ud(:,first:))
    end do
    do j=1,m
      v=ud(:,j)
      ud(:,j)=(v(1)*rot(1,:)+v(2)*rot(2,:)+v(3)*rot(3,:))
    end do
  end subroutine

  subroutine lp8_sto3ddlpn_closepanel_r64(m, tx, tnx, self, sx, snx, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, fit_order, local_edge, local_deriv, tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, &
       udn, sigma, info, har_leaf)
    use quatapprox, only: qa_sto3d_fit, qa_sto3d_build_fit_r64, qa_sto3d_translate_edge_integrand_r64
    use linepot_lap3d_edge_weights_mod, only: linepot_sto3ddlpn_edge_weights_r64
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), tnx(3,m)
    logical, intent(in) :: self(m), har_leaf
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(in) :: qhat(3), frame(13)
    real(real64), intent(in) :: fit_order(56,nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(out) :: udn(3,m)
    real(real64), intent(in) :: sigma(3,nsource)
    integer(c_int32_t), intent(out) :: info
    integer(int64), parameter :: batch=256
    integer(int64) :: nbd, i, j, k, first, nt, rfc(3,m)
    real(real64) :: rot(3,3), origin(3), alpha, sxbd_end(3,2,3), omega(m), v(3)
    real(real64) :: txt(3,m), tnt(3,m), sxt(3,nsource), nxt(3,nsource), density(3,nsource), lambda(nquad)
    type(qa_sto3d_fit) :: fit
    real(real64), allocatable :: weff1(:,:,:), weff3(:,:,:), weff5(:,:,:), w1(:,:,:), line(:,:,:)
    complex(real64) :: troot(3,m)
    complex(real64), allocatable :: correction(:,:,:)
    if (m == 0) return
    nbd=3*nquad
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    do j=1,m
      v=tx(:,j)-origin
      txt(:,j)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=tnx(:,j)
      tnt(:,j)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    ! The levels, roots and weights, then the solid angle from the same roots.
    allocate(weff1(nquad,3,m),weff3(nquad,3,m),weff5(nquad,3,m),w1(nquad,3,m),correction(2,3,m))
    call linepot_build_ssq_weights_r64(m,tx,nquad,3_int64,nq,sxbd(:,:nquad,:),tgl,legmat,transform_hi,transform_lo, &
         rfc,troot,w1,weff1,max_power=5,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,nquad,3_int64,rfc,nq,sxbd,wparam,p,weff1,weff3,weff5,max_power=5)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,nquad,3_int64,nq,sxbd,sxbd_deriv,wparam,sxbd_end, &
         qhat,tgl,wgl,legmat,transform_hi,transform_lo,rfc,troot,omega,ssq_w1=w1,weff1=weff1)
    where (self.and.(.not.har_leaf.or.omega < -pi)) omega=omega+2*pi
    ! The weights of the distance in the frame of the fit.
    weff1=weff1/alpha
    weff3=weff3/alpha**3
    weff5=weff5/alpha**5
    ! The fits of the density.
    do k=1,nsource
      v=sx(:,k)-origin
      sxt(:,k)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=snx(:,k)
      nxt(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      v=sigma(:,k)
      density(:,k)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
    end do
    call qa_sto3d_build_fit_r64(13_c_int,sxt,nxt,fit_order,density,nbd,local_edge,local_deriv,fit,info)
    if (info /= 0) return
    ! The edge weights and the edge integrals.
    lambda=[(sqrt((1-tgl(i)**2)*wgl(i))*(-1)**i,i=1,nquad)]
    allocate(line(nbd,12,min(batch,m)))
    do first=1,m,batch
      nt=min(batch,m-first+1)
      call linepot_sto3ddlpn_edge_weights_r64(nt,txt(:,first:),tnt(:,first:),local_edge,tgl,lambda,rfc(:,first:),troot(:,first:), &
           correction(:,:,first:),weff1(:,:,first:),weff3(:,:,first:),weff5(:,:,first:),line)
      call qa_sto3d_translate_edge_integrand_r64(13_c_int,nt,txt(:,first:),tnt(:,first:),nbd,local_edge,local_deriv,fit, &
           weff1(:,:,first:),line,omega(first:),udn(:,first:))
    end do
    do j=1,m
      v=udn(:,j)
      udn(:,j)=alpha*(v(1)*rot(1,:)+v(2)*rot(2,:)+v(3)*rot(3,:))
    end do
  end subroutine
end module

module lp_sto3d_close_mod
  ! The Stokes SLP of one source patch at its near and self targets, with the
  ! 1/(8 pi) Stokeslet of lp_sto3dslp_direct_r64, from the Laplace
  ! close-panel pieces of lp_lap3d_close_mod. With r=x-y,
  ! r_i r_j/r^3 = -(x_j-y_j) d_i(1/r), so for the vector density f and the
  ! Laplace SLP S[sigma] = int sigma/(4 pi r),
  !   u_i = (S[f_i] + d_i S[(y-c).f] - (x-c)_j d_i S[f_j])/2
  ! for any point c. c is the mean VR node, so both factors are as small as the
  ! patch. The four densities f_1, f_2, f_3 and (y-c).f do not depend on the
  ! target, and one set of line weights and solid angles serves them all. Each
  ! f_j takes the SLP (lp_lap3dslp_closepanel_r64), which starts from the fit
  ! d of [0; f_j*n] that the gradient (lp_lap3dslpn_closepanel_r64) also uses.
  ! The gradient part d_i S[(y-c).f] - (x-c)_j d_i S[f_j] = d_i S[(y-x).f] is
  ! linear in the translated coefficients. RRQ16 shares backward LocLoc across
  ! the four gradients and three scalar SLPs. The forward translation path
  ! combines the four translated sets before evaluating the gradient.
  ! On self targets the gradients are principal values, whose jumps
  ! -+(1/2) sigma n cancel in u. The rfc = 4 pairs take the cubic remainder of
  ! lp_lap3d_close_mod in all of them.
  use, intrinsic :: iso_fortran_env, only: int32, int64, real64
  use quatapprox, only: qa_lap3ddlp_fit_r64, qa_lap3ddlp_translate_r64, qa_lap3ddlp_edge_integrand_r64, &
       qa_lap3dslp_translate_r64, qa_lap3dslp_edge_integrand_r64, &
       qa_build_tc_chialpha_r64, qa_omegasdlp_r64, qa_lap3ddlp_build_matrix_r64
  use lp_lap3d_close_mod, only: cubic_swaps, swap_projection
  use quatapprox, only: quaternion_factor
  use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64, linepot_line3weights_uniform_refinement_r64
  use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64
  use quatapprox, only: qa_fit_trace3
  use lp8_sto3d_close_mod, only: lp8_sto3dslp_closepanel_r64, lp8_sto3ddlp_closepanel_r64, &
       lp8_sto3dslpn_closepanel_r64, lp8_sto3ddlpn_closepanel_r64
  use, intrinsic :: iso_c_binding, only: c_bool
  implicit none
  private
  public :: lp_sto3dslp_closepanel_r64, lp_sto3ddlp_closepanel_r64, lp_sto3dslpn_closepanel_r64
  public :: lp_sto3ddlpn_closepanel_r64

  ! Order 8 has its own routines above. Its callers name the order on the use line.
  public :: lp8_sto3dslp_closepanel_r64, lp8_sto3ddlp_closepanel_r64, lp8_sto3dslpn_closepanel_r64
  public :: lp8_sto3ddlpn_closepanel_r64

  integer(int64), parameter :: nsource=136, ncoeff=153
  real(real64), parameter :: pi=acos(-1.0_real64)

contains

  ! The arguments are those of lp_lap3dslp_closepanel_r64, with the density
  ! sigma(:,k) at VR node k and the velocity us(:,j) at target j three-vectors.
  ! RRQ16 supplies factors of Q and the parent self flags on HAR leaves.
  subroutine lp_sto3dslp_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, us, sigma, rfc, forward_lu, har_leaf)
    use quatapprox, only: quaternion_solve
    use quatapprox, only: qa16_lap3dslp_edge_translate_r64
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
    integer(int64), parameter :: batch=120
    integer(int32), parameter :: ns=int(nsource,int32), fit_size=4*ns, ncols=15
    integer(int64) :: first, last, nt, i
    integer :: col
    real(real64) :: drhs(4,nsource,4), grhs(3,nsource,4), rhs(nsource,4,ncols), chi_rhs(nsource,4,3)
    real(real64), allocatable :: moments(:,:,:), chi(:,:,:), val(:,:)
    external :: dgemm
    integer(int64) :: n, nbd, levels(3,m), j, e, k
    real(real64) :: omega(m), d(4,nsource), g(4,nsource), density(nsource,4), normal(3,nsource), c(3)
    real(real64) :: rho(nsource), s(m,3), gs(3,m), xc(3,m), local(3), s1, s3
    complex(real64), allocatable :: at_comb(:,:,:)
    integer :: f, q, part
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(real64), allocatable :: txt(:,:), g1(:,:), g3(:,:), gas(:), g1_0123(:,:,:), g3_0123(:,:,:), gas_0123(:,:)
    complex(real64), allocatable :: troot(:,:), at(:,:,:), correction(:,:,:)
    complex(real64) :: ell(nquad), proj(3)
    real(real64) :: lambda(nquad)
    real(real64), allocatable :: f0_weights(:,:,:), f0(:,:,:), field_0123(:,:,:)
    integer(int64), allocatable :: js(:)
    real(real64), allocatable :: values(:,:,:)
    complex(real64), allocatable :: at_weights(:,:,:)
    logical :: swap(3,m)
    integer(int64) :: h
    integer :: info

    if (m == 0) return
    forward=.false.
    if (present(forward_lu)) forward=if_lu.and.forward_lu
    leaf=.false.
    if (present(har_leaf)) leaf=har_leaf
    if (.not. if_lu) then
      ! The factor of md^H, as qa_build_closepanel_precomp_r64 makes it with if_lu.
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
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m),correction(1,3,m))
    call linepot_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega,ssq_w1=w1)
    where (self.and.(.not.leaf.or.omega < -pi)) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    normal=matmul(rot,snx)
    allocate(txt(3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    c=sum(sx,dim=2)/nsource
    xc=tx-spread(c,2,m)
    ! The swapped 1/R^3 edges take the 1/R weights and the remainder at the root
    ! (swap_projection). f0_weights applies it to the fields at the edge nodes.
    call cubic_swaps(n,m,levels,troot,tgl,wgl,swap,lambda)
    ! r vanishes at a real root outside the edge, so the 1/R weights alone suffice.
    where (spread(levels==4.and..not.swap.and.abs(real(troot,real64)) > 1,1,n)) w3=w1
    allocate(f0_weights(nbd,3,m))
    f0_weights=0
    do j=1,m
      do e=1,3
        if (.not.swap(e,j)) cycle
        h=(e-1)*n
        call swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,j,e,ell,proj,correction)
        w3(:,e,j)=w1(:,e,j)
        do q=1,3
          f0_weights(h+1:h+n,q,j)=aimag(ell*proj(q))
        end do
      end do
    end do
    if (forward) then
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
             edge_basis,edge_values,w1(:,:,first:last),w3(:,:,first:last),omega(first:last),moments,chi, &
             f0_weights(:,:,first:last),apply=.true._c_bool)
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
    end if

    allocate(g1(nbd,m),g3(nbd,m),gas(m),at(4,ncoeff,m))
    allocate(g1_0123(nbd,0:3,m),g3_0123(nbd,0:3,m),gas_0123(0:3,m))
    allocate(at_comb(4,ncoeff,m))
    if (any(swap)) then
      ! The SLP's field on the 1/R^3 weights is minus the value of the fit.
      ! at_weights applies f0_weights to the coefficients that at translates.
      allocate(f0(nbd,3,m),field_0123(nbd,4,m),at_weights(3,2:ncoeff,m))
      at_weights=0
      do e=1,3
        js=pack([(j,j=1,m)],swap(e,:))
        if (size(js) == 0) cycle
        h=(e-1)*n
        allocate(values(2*(ncoeff-1),3,size(js)))
        call dgemm('T','N',size(values,1),3*size(js),int(n,int32),-1.0_real64,edge_values(h+1,1),int(nbd,int32), &
             f0_weights(h+1:h+n,:,js),int(n,int32),0.0_real64,values,size(values,1))
        do k=1,size(js)
          at_weights(:,:,js(k))=at_weights(:,:,js(k)) &
               +transpose(cmplx(values(:ncoeff-1,:,k),values(ncoeff:,:,k),real64))
        end do
        deallocate(values)
      end do
    end if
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
      call qa_lap3ddlp_fit_r64(md,density,d,lu,pivots)
      ! The gradient's translated coefficients, as lp_lap3dslpn_closepanel_r64
      ! translates them, combined over the densities target by target.
      call qa_lap3ddlp_translate_r64(m,txt,d,at)
      if (f == 4) then
        at_comb=at_comb+at
      else
        do j=1,m
          if (f == 1) at_comb(:,:,j)=0
          at_comb(:,:,j)=at_comb(:,:,j)-xc(f,j)*at(:,:,j)
        end do
      end if
      if (f == 4) cycle
      ! The SLP, as lp_lap3dslp_closepanel_r64.
      do q=1,4
        density(:,q)=-matmul(fm,d(q,:))
      end do
      call qa_lap3ddlp_fit_r64(md,density,g,lu,pivots)
      s(:,f)=0
      do part=1,2
        if (part == 1) then
          call qa_lap3dslp_translate_r64(m,txt,d,at)
          call qa_lap3dslp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
               edge_values,at,g1,g3,gas)
        else
          call qa_lap3ddlp_translate_r64(m,txt,g,at)
          call qa_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
               at,g1,g3,gas,f0=f0)
        end if
        do j=1,m
          s1=0
          s3=0
          if (part == 1 .and. any(swap(:,j))) then
            local=0
            do k=2,ncoeff
              local=local+real(at_weights(:,k,j),real64)*real(at(2:4,k,j),real64)+aimag(at_weights(:,k,j))*aimag(at(2:4,k,j))
            end do
            s3=sum(local)
          end if
          do e=1,3
            h=(e-1)*n
            if (part == 2 .and. swap(e,j)) s3=s3+sum(f0_weights(h+1:h+n,:,j)*f0(h+1:h+n,:,j))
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
    call qa_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at_comb,g1_0123,g3_0123,gas_0123,f0=field_0123)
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
      ! The vector parts take the four fields as (d,-c,b), (c,d,-a) and (-b,a,d).
      if (any(swap(:,j))) then
        associate(q0=>f0_weights(:,:,j),fj=>field_0123(:,:,j))
          local=local+[sum(q0(:,1)*fj(:,4)-q0(:,2)*fj(:,3)+q0(:,3)*fj(:,2)), &
                       sum(q0(:,1)*fj(:,3)+q0(:,2)*fj(:,4)-q0(:,3)*fj(:,1)), &
                       sum(-q0(:,1)*fj(:,2)+q0(:,2)*fj(:,1)+q0(:,3)*fj(:,4))]
        end associate
      end if
      gs(:,j)=matmul(local,rot)/(4*pi)
      us(:,j)=(s(j,:)+gs(:,j))/2
    end do
  end subroutine

  ! The Stokes DLP of one source patch at its near and self targets, with the
  ! stresslet of lp_sto3ddlp_direct_r64, (3/(4 pi)) r_i r_j r_k n_k/r^5 for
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
  ! nodes, and f_j on the edges is the value of the same fit. qa_fit_trace3 gives
  ! both directly from the three sets of fitted coefficients.
  ! The vector C combines (y-c).grad_s f and the grad_s f_j at each target,
  ! for c the mean VR node. One backward LocLoc serves all seven fits.
  ! The arguments are those of lp_sto3dslp_closepanel_r64, with the velocity
  ! ud(:,j) at target j.
  ! The 1/r^3 numerators of the seven fits and of the edge term have two factors
  ! of r, so they are about d^2 near a target at distance d but L^2 along an edge
  ! of length L. Weights for 1/r^3 on their nodal values would turn an error
  ! eps in those values into eps (L/d)^2. On the pairs that linepot16 gives
  ! singularity swap weights (rfc = 4), both therefore take the 1/r weights and
  ! the cubic remainder at the complex root (swap_projection in
  ! lp_lap3d_close_mod), where r, dy and f are interpolated separately.
  ! RRQ16 supplies factors of Q (forward_lu) in place of the usual Q^H.
  ! On a HAR leaf, self refers to the parent patch.
  subroutine lp_sto3ddlp_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, ud, sigma, rfc, forward_lu, har_leaf)
    use quatapprox, only: quaternion_solve
    use quatapprox, only: qa16_lap3ddlp_edge_translate_r64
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
    integer(int64), parameter :: batch=256
    integer(int32), parameter :: fit_size=int(4*nsource,int32), ncols=15
    integer(int64) :: first, last, nt
    integer :: col
    real(real64) :: rhs(nsource,4,ncols)
    real(real64), allocatable :: moments(:,:,:), val(:,:)
    external :: dgemm
    real(real64) :: grad_trace(nsource,3,3)
    real(real64), allocatable :: edge_trace(:,:)
    real(real64) :: grads(3,nsource,3), fe(3,3*nquad), r(3), dy(3), g, line(3), nk(3)
    real(real64), allocatable :: ty(:,:)
    real(real64), allocatable :: txt(:,:)
    integer :: f
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    complex(real64), allocatable :: troot(:,:), correction(:,:,:)
    complex(real64) :: ell(nquad), proj(3), rz(3), tz(3), moment, fz(3)
    real(real64) :: lambda(nquad)
    real(real64), allocatable :: f0_weights(:,:,:), root_line(:,:)
    logical :: swap(3,m)
    integer(int64) :: h
    integer :: info

    if (m == 0) return
    forward=.false.
    if (present(forward_lu)) forward=if_lu.and.forward_lu
    leaf=.false.
    if (present(har_leaf)) leaf=har_leaf
    if (.not. if_lu) then
      ! The factor of md^H, as qa_build_closepanel_precomp_r64 makes it with if_lu.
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
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m),correction(1,3,m))
    call linepot_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega,ssq_w1=w1)
    where (self.and.(.not.leaf.or.omega < -pi)) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    ! The fits of f_j, their gradients at the VR nodes and their values at the
    ! edge nodes.
    my=nsource+nbd
    allocate(ty(3,my),edge_trace(nsource+1:my,3))
    ty(:,:nsource)=sx
    do e=1,3
      ty(:,nsource+(e-1)*n+1:nsource+e*n)=sxbd(:,:n,e)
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
        call qa_lap3ddlp_fit_r64(md,sigma(f,:),a(:,:,f),lu,pivots)
      end do
    end if
    call qa_fit_trace3(my,ty,a,grad_trace,edge_trace)
    do f=1,3
      do k=1,nsource
        nk=snx(:,k)
        grads(:,k,f)=alpha*matmul(grad_trace(k,:,f),rot)
        grads(:,k,f)=grads(:,k,f)-dot_product(nk,grads(:,k,f))*nk
      end do
      fe(f,:)=edge_trace(nsource+1:nsource+nbd,f)
    end do
    deallocate(ty,edge_trace)

    ! vec C of sum_j (y-c)_j grad_s f_j minus (x-c)_j times that of grad_s f_j.
    allocate(txt(3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    c=sum(sx,dim=2)/nsource
    xc=tx-spread(c,2,m)
    ! The swapped 1/R^3 edges take the 1/R weights and the remainder at the root
    ! (swap_projection). f0_weights applies it to the fields at the edge nodes
    ! and root_line is the edge term's.
    call cubic_swaps(n,m,levels,troot,tgl,wgl,swap,lambda)
    ! r vanishes at a real root outside the edge, so the 1/R weights alone suffice.
    where (spread(levels==4.and..not.swap.and.abs(real(troot,real64)) > 1,1,n)) w3=w1
    allocate(f0_weights(nbd,3,m),root_line(3,m))
    f0_weights=0
    root_line=0
    do j=1,m
      do e=1,3
        if (.not.swap(e,j)) cycle
        h=(e-1)*n
        call swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,j,e,ell,proj,correction, &
             rz,tz,moment)
        w3(:,e,j)=w1(:,e,j)
        do f=1,3
          f0_weights(h+1:h+n,f,j)=aimag(ell*proj(f))
        end do
        ! The factors of the edge term at the root, in physical coordinates.
        rz=matmul(rz,rot)/alpha
        tz=matmul(tz,rot)/alpha
        moment=moment*alpha**3
        fz=matmul(fe(:,h+1:h+n),ell)
        root_line(:,j)=root_line(:,j)+aimag(sum(rz*fz)*moment* &
             [rz(2)*tz(3)-rz(3)*tz(2),rz(3)*tz(1)-rz(1)*tz(3),rz(1)*tz(2)-rz(2)*tz(1)])
      end do
    end do
    maue_rhs(:,:,1)=0
    do f=1,3
      maue_rhs(f,:,2:4)=transpose(matmul(rot,grads(:,:,f)))
    end do
    do k=1,nsource
      maue_rhs(4,k,2:4)=matmul(rot,matmul(grads(:,k,:),sx(:,k)-c))
    end do
    if (forward) call quaternion_solve(int(nsource),4,lu,pivots,maue_rhs)
    ! Columns 1:12 take the three vector components of each Maue fit
    ! through the scalar DLP moments using d*conjg(e_i). Columns 13:15 give D[f].
    do f=1,4
      if (forward) then
        d=transpose(maue_rhs(f,:,:))
      else
        call qa_lap3ddlp_fit_r64(md,maue_rhs(f,:,:),d,lu,pivots)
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
           w1(:,:,first:last),w3(:,:,first:last),omega(first:last),moments, &
           f0_weights(:,:,first:last),apply=.true._c_bool)
      call dgemm('N','N',int(nt,int32),ncols,fit_size,1.0_real64,moments,int(nt,int32), &
           rhs,fit_size,0.0_real64,val,int(nt,int32))
      do i=1,nt
        j=first+i-1
        local=val(i,10:12)-xc(1,j)*val(i,1:3)-xc(2,j)*val(i,4:6)-xc(3,j)*val(i,7:9)
        ud(:,j)=-(matmul(local,rot)+val(i,13:15))/(4*pi)
      end do
      deallocate(moments,val)
    end do

    ! The edges' g_x r x dl/r^3 on the 1/R^3 weights, as the solid angle's
    ! gradient takes them in lp_lap3ddlpn_closepanel_r64 (r there is y-x).
    do j=1,m
      line=root_line(:,j)
      do e=1,3
        do k=1,n
          r=sxbd(:,k,e)-tx(:,j)
          dy=sxbd_deriv(:,k,e)
          g=dot_product(r,fe(:,(e-1)*n+k))*w3(k,e,j)/sqrt(sum(r*r))**3
          line=line+g*[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
        end do
      end do
      ud(:,j)=ud(:,j)-line/(4*pi)
    end do
  end subroutine
  ! The Stokes SLP's traction of one source patch at its near and self targets,
  ! with the target normal a of lp_sto3dslpn_direct_r64:
  ! -(3/(4 pi)) int (r.f)(r.a) r/r^5 for r=x-y. With the Laplace SLP S,
  ! 3 r_i (r.f)/r^5 = f_k d_i d_k(1/r) + f_i/r^3 and (r.a)/r^3 = -a.grad(1/r),
  ! so for v(y) = ((y-x).a) f(y), which vanishes at the target,
  !   t = (a.grad) S[f] + grad div S[v],
  ! the divergence and gradient on the kernel only. grad S[f_i] is
  ! vec C[[0; f_i n]] with C[mu] = (1/(4 pi)) int r n mu/r^3 as in
  ! lp_sto3ddlp_closepanel_r64. For a vector density, Stokes' theorem on the
  ! patch gives div S[v] = -D[n.v] - int_edges G (n x v).dl + S[div_s v - kappa n.v]
  ! with kappa = div_s n, and Maue's identity for the DLP's gradient leaves
  !   grad div S[v] = vec C[[0; W[v]]]
  !     + (1/(4 pi)) int_edges (((n x v).dl) r - (n.v) r x dl)/r^3,
  ! W[v] = grad_s(n.v) + (div_s v - kappa n.v) n, on the 1/R and 1/R^3 line
  ! weights only. With c the mean VR node and s = n.f,
  ! W[v] = sum_m a_m G_m - (a.(x-c)) W[f] for G_m = (y-c)_m W[f] + s e_m
  ! + (f_m - 2 n_m s) n, four densities that do not depend on the target,
  ! combined with the three gradients using one backward LocLoc per batch of targets.
  ! The surface gradients and edge values of f and n come from one vector
  ! quaternion fit each. RRQ16 supplies forward factors of Q and the parent
  ! self flags on HAR leaves. On an rfc = 4 pair the seven fits and the edge
  ! term take the cubic remainder, as the Stokes DLP's do. The
  ! arguments are those of lp_sto3ddlp_closepanel_r64, with the target
  ! normals tnx and the traction usn(:,j) at target j.
  subroutine lp_sto3dslpn_closepanel_r64(m, tx, tnx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, usn, sigma, rfc, forward_lu, har_leaf)
    use quatapprox, only: quaternion_solve
    use quatapprox, only: qa16_lap3ddlp_edge_translate_r64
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
    integer(int64), parameter :: batch=256
    integer(int32), parameter :: fit_size=int(4*nsource,int32), ncols=12
    integer(int64) :: first, last, nt
    integer :: col
    real(real64) :: trace_a(4,nsource,3), projected(nsource,4), rhs(nsource,4,ncols)
    real(real64), allocatable :: moments(:,:,:), val(:,:)
    integer(int64) :: n, nbd, levels(3,m), i, j, e, k, kk, my
    real(real64) :: omega(m), a(4,nsource), d(4,nsource), c(3), xc(3,m), local(3)
    real(real64) :: grads(3,nsource,6), fe(6,3*nquad), kappa(nsource)
    real(real64) :: v(3), nk(3), coef, r(3), dy(3), ne(3), fv(3), an(3), g, s1, s3, line(3), sk, gs(3)
    real(real64) :: wf(3,nsource), none(0,nsource), ones(nsource), zeros(3,nsource), acolt(6,4*nsource)
    complex(real64), allocatable :: at(:,:,:), at_comb(:,:,:), at3(:,:,:), ialpha4(:,:,:,:)
    real(real64), allocatable :: ty(:,:), gmom(:,:,:,:), be(:,:), gv(:,:,:), edge(:,:)
    real(real64), allocatable :: txt(:,:), txt3(:,:), g1(:,:,:), g3(:,:,:), gas(:,:)
    integer :: f, q, comp
    external :: dgemm
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    complex(real64), allocatable :: troot(:,:), correction(:,:,:)
    complex(real64) :: ell(nquad), proj(3), rz(3), tz(3), moment, fz(6), pz(3)
    real(real64) :: lambda(nquad)
    real(real64), allocatable :: f0_weights(:,:,:), field_0123(:,:,:), root_line(:,:)
    logical :: swap(3,m)
    integer(int64) :: h
    integer :: info

    if (m == 0) return
    forward=.false.
    if (present(forward_lu)) forward=if_lu.and.forward_lu
    leaf=.false.
    if (present(har_leaf)) leaf=har_leaf
    if (.not. if_lu) then
      ! The factor of md^H, as qa_build_closepanel_precomp_r64 makes it with if_lu.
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
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m),correction(1,3,m))
    call linepot_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega,ssq_w1=w1)
    where (self.and.(.not.leaf.or.omega < -pi)) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    ! The fits of f_j and n_m, their frame gradients at the VR nodes and values
    ! at the edge nodes.
    my=nbd
    allocate(ty(3,nsource+my))
    ty(:,:nsource)=sx
    do e=1,3
      ty(:,nsource+(e-1)*n+1:nsource+e*n)=sxbd(:,:n,e)
    end do
    ty=alpha*matmul(rot,ty-spread(origin,2,nsource+my))

    ! Right multiplication by [0,-R(:,j)] extracts the world component j
    ! of the fitted vector, including the cross terms of its quaternion extension.
    trace_rhs(:,:,1)=0
    do k=1,nsource
      trace_rhs(1,k,2:4)=matmul(rot,sigma(:,k))
      trace_rhs(2,k,2:4)=matmul(rot,snx(:,k))
    end do
    if (forward) call quaternion_solve(int(nsource),2,lu,pivots,trace_rhs)
    do f=1,2
      if (forward) then
        a=transpose(trace_rhs(f,:,:))
      else
        call qa_lap3ddlp_fit_r64(md,trace_rhs(f,:,:),a,lu,pivots)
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
    if (forward) then
      do f=1,6,3
        do comp=1,4
          trace_a(comp,:,:)=transpose(acolt(f:f+2,(comp-1)*nsource+1:comp*nsource))
        end do
        call qa_fit_trace3(nsource+my,ty,trace_a,gv(:,:,f:f+2),edge(:,f:f+2))
      end do
    else
      allocate(be(4*my,4*nsource))
      call qa_lap3ddlp_build_matrix_r64(my,ty(:,nsource+1:),be)
      ones=1
      zeros=0
      allocate(ialpha4(4,ncoeff,0:3,nsource),gmom(nsource,4*nsource,1,3))
      call qa_build_tc_chialpha_r64(nsource,ty(:,:nsource),0_int64,local_edge,local_deriv,edge_basis, &
           none,none,none,ones,zeros,ialpha4)
      call qa_omegasdlp_r64(nsource,ty(:,:nsource),ialpha4,gmom,gradient=.true.)
      deallocate(ialpha4)
      do comp=1,3
        call dgemm('N','T',int(nsource,int32),6_int32,int(4*nsource,int32),1.0_real64,gmom(1,1,1,comp), &
             int(nsource,int32),acolt,6_int32,0.0_real64,gv(1,comp,1),int(3*nsource,int32))
      end do
      call dgemm('N','T',int(my,int32),6_int32,int(4*nsource,int32),1.0_real64,be,int(4*my,int32),acolt,6_int32, &
           0.0_real64,edge,int(my,int32))
      deallocate(gmom,be)
    end if
    deallocate(ty)
    do f=1,6
      do k=1,nsource
        nk=snx(:,k)
        gs=alpha*(rot(1,:)*gv(k,1,f)+rot(2,:)*gv(k,2,f)+rot(3,:)*gv(k,3,f))
        grads(:,k,f)=gs-dot_product(nk,gs)*nk
      end do
      fe(f,:)=edge(:nbd,f)
    end do
    deallocate(gv,edge)
    do k=1,nbd
      fe(4:6,k)=fe(4:6,k)/norm2(fe(4:6,k))
    end do
    do k=1,nsource
      kappa(k)=grads(1,k,4)+grads(2,k,5)+grads(3,k,6)
    end do

    ! The seven vector densities are W[f], G_1:3 and f_1:3 n, in that order.
    allocate(txt(3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    c=sum(sx,dim=2)/nsource
    xc=tx-spread(c,2,m)
    ! The swapped 1/R^3 edges take the 1/R weights and the remainder at the root
    ! (swap_projection). f0_weights applies it to the fields at the edge nodes
    ! and root_line is the edge term's.
    call cubic_swaps(n,m,levels,troot,tgl,wgl,swap,lambda)
    ! r vanishes at a real root outside the edge, so the 1/R weights alone suffice.
    where (spread(levels==4.and..not.swap.and.abs(real(troot,real64)) > 1,1,n)) w3=w1
    allocate(f0_weights(nbd,3,m),root_line(3,m))
    f0_weights=0
    root_line=0
    do j=1,m
      do e=1,3
        if (.not.swap(e,j)) cycle
        h=(e-1)*n
        call swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,j,e,ell,proj,correction, &
             rz,tz,moment)
        w3(:,e,j)=w1(:,e,j)
        do q=1,3
          f0_weights(h+1:h+n,q,j)=aimag(ell*proj(q))
        end do
        ! The factors of the edge term at the root, in physical coordinates.
        rz=matmul(rz,rot)/alpha
        tz=matmul(tz,rot)/alpha
        moment=moment*alpha**3
        fz=matmul(fe(:,h+1:h+n),ell)
        ! ((n x f).dy) r - (n.f) r x dy, with r.a the second factor of r.
        pz=[fz(5)*fz(3)-fz(6)*fz(2),fz(6)*fz(1)-fz(4)*fz(3),fz(4)*fz(2)-fz(5)*fz(1)]
        root_line(:,j)=root_line(:,j)+aimag(sum(rz*tnx(:,j))*moment*(sum(pz*tz)*rz-sum(fz(4:6)*fz(1:3))* &
             [rz(2)*tz(3)-rz(3)*tz(2),rz(3)*tz(1)-rz(1)*tz(3),rz(1)*tz(2)-rz(2)*tz(1)]))
      end do
    end do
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
             w1(:,:,first:last),w3(:,:,first:last),omega(first:last),moments, &
             f0_weights(:,:,first:last),apply=.true._c_bool)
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
    ! (a.grad) S[f]: vec C[[0; f_i n]] for the three f_i as 3m targets of one
    ! edge integrand, each dotted with the target's normal.
    allocate(txt3(3,3*m),at(4,ncoeff,m),at3(4,ncoeff,3*m))
    do i=1,3
      call qa_lap3ddlp_fit_r64(md,fits(i+4,:,:),d,lu,pivots)
      call qa_lap3ddlp_translate_r64(m,txt,d,at3(:,:,(i-1)*m+1:i*m))
      txt3(:,(i-1)*m+1:i*m)=txt
    end do
    allocate(g1(nbd,0:3,3*m),g3(nbd,0:3,3*m),gas(0:3,3*m))
    if (any(swap)) allocate(field_0123(nbd,4,3*m))
    call qa_lap3ddlp_edge_integrand_r64(3*m,txt3,nbd,local_edge,local_deriv,edge_basis, &
         at3,g1,g3,gas,f0=field_0123)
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
        ! The vector parts take the four fields as (d,-c,b), (c,d,-a) and (-b,a,d).
        if (any(swap(:,j))) then
          associate(q0=>f0_weights(:,:,j),fj=>field_0123(:,:,kk))
            local=local+[sum(q0(:,1)*fj(:,4)-q0(:,2)*fj(:,3)+q0(:,3)*fj(:,2)), &
                         sum(q0(:,1)*fj(:,3)+q0(:,2)*fj(:,4)-q0(:,3)*fj(:,1)), &
                         sum(-q0(:,1)*fj(:,2)+q0(:,2)*fj(:,1)+q0(:,3)*fj(:,4))]
          end associate
        end if
        gs=rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3)
        usn(i,j)=dot_product(tnx(:,j),gs)/(4*pi)
      end do
    end do
    deallocate(g1,g3,gas)

    ! grad div S[v]: vec C of sum_m a_m G_m - (a.(x-c)) W[f], components i, j, k
    ! of g1(:,0:3,:).
    allocate(at_comb(4,ncoeff,m))
    do q=0,3
      call qa_lap3ddlp_fit_r64(md,fits(q+1,:,:),d,lu,pivots)
      call qa_lap3ddlp_translate_r64(m,txt,d,at)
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
    call qa_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at_comb,g1,g3,gas,f0=field_0123)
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
      ! The vector parts take the four fields as (d,-c,b), (c,d,-a) and (-b,a,d).
      if (any(swap(:,j))) then
        associate(q0=>f0_weights(:,:,j),fj=>field_0123(:,:,j))
          local=local+[sum(q0(:,1)*fj(:,4)-q0(:,2)*fj(:,3)+q0(:,3)*fj(:,2)), &
                       sum(q0(:,1)*fj(:,3)+q0(:,2)*fj(:,4)-q0(:,3)*fj(:,1)), &
                       sum(-q0(:,1)*fj(:,2)+q0(:,2)*fj(:,1)+q0(:,3)*fj(:,4))]
        end associate
      end if
      usn(:,j)=usn(:,j)+(rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3))/(4*pi)
    end do
    deallocate(at_comb,g1,g3,gas)
    if (allocated(field_0123)) deallocate(field_0123)
    end if
    deallocate(txt)

    ! The edges' (((n x v).dl) r - (n.v) r x dl)/r^3 for v = ((y-x).a) f on the
    ! 1/R^3 weights, r here y-x, so the term is subtracted.
    do j=1,m
      line=root_line(:,j)
      an=tnx(:,j)
      do e=1,3
        do k=1,n
          r=sxbd(:,k,e)-tx(:,j)
          dy=sxbd_deriv(:,k,e)
          fv=fe(1:3,(e-1)*n+k)
          ne=fe(4:6,(e-1)*n+k)
          g=dot_product(r,an)*w3(k,e,j)/sqrt(sum(r*r))**3
          line=line+g*(((ne(2)*fv(3)-ne(3)*fv(2))*dy(1)+(ne(3)*fv(1)-ne(1)*fv(3))*dy(2) &
               +(ne(1)*fv(2)-ne(2)*fv(1))*dy(3))*r-dot_product(ne,fv) &
               *[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)])
        end do
      end do
      usn(:,j)=usn(:,j)-line/(4*pi)
    end do
  end subroutine

  ! The Stokes DLP's traction of one source patch at its near and self targets,
  ! with the target normal a of lp_sto3ddlpn_direct_r64. One Stokes' theorem
  ! on the patch takes the hypersingular kernel to the patch's surface gradient
  ! of f, as Maue's identity does for the Laplace DLP's gradient. With r=x-y,
  ! F_j = grad_s f_j, g = sum_j n_j F_j - (div_s f) n (so n.g = -div_s f), the
  ! Laplace layers S, D componentwise and T_S the Stokes SLP's traction
  ! (lp_sto3dslpn_closepanel_r64),
  !   t = 2 a div D[f] + (a.grad) D[f] + grad(a.D[f])
  !     + 2 T_S[g] - 2 a div S[g] - (a.grad) S[g] - grad S[a.g]
  !     - (1/(4 pi)) int_edges ((2 a (r.q) + (r.a) q + r (a.q))/r^3
  !                             - 6 r (r.a)(r.q)/r^5),   q = dl x f,
  ! where grad D[f_j] = -vec C[[0; F_j]] + (1/(4 pi)) int_edges f_j r x dl/r^3
  ! and grad S[sigma] = vec C[[0; sigma n]], C as in lp_sto3ddlp_closepanel_r64.
  ! The surface parts of 2 a div D[f] and 2 a div S[g] are the same integral,
  ! and so are the edges' two 2 a (r.q) terms, so neither is formed. What is
  ! left of the surface part is
  !   t_i = a.vec C[[0; g_i n - F_i]] + (vec C[[0; sum_m a_m Z_m - 2 (a.(x-c)) W[g]]])_i,
  !   Z_m = 2 (y-c)_m W[g] - 2 (div_s f) e_m + (g_m + 4 n_m div_s f) n - F_m,
  ! with W of lp_sto3dslpn_closepanel_r64 and c the mean VR node: three
  ! densities as 3m targets of one edge integrand, and four that do not depend on
  ! the target, combined target by target before one more. The edges take
  !   (1/(4 pi)) int_edges ((-(r.a) q - r (a.q) + f (a.(r x dl)) + (a.f) r x dl
  !        - 2 (r.a) (((n x g).dl) r + (div_s f) r x dl))/r^3 + 6 r (r.a) (f.(r x dl))/r^5)
  ! on the 1/R^3 and 1/R^5 line weights. On an rfc = 4 pair the seven fits take
  ! the cubic remainder of lp_sto3dslpn_closepanel_r64, and the edges the 1/R
  ! weights at the nodes and the remainders of both powers at the root z. For
  ! the numerator N of 1/R^5 and M = N H^(-5/2), H = R^2/|t-z|^2, that is
  !   Im((K5 - Im(eta)/Im z) M(z) + eta M'(z))/Im z,  eta = K3/(2i Im z),
  ! K3 and K5 linepot16's corrections, as in its Laplace DLPn edge weights. N
  ! has factors of r that are small only near the target, so r, dl, f, n, g
  ! and H are interpolated to z one by one.
  ! f, n and g take one quaternion fit each
  ! for their surface gradients at the VR nodes and their values on the edges;
  ! g is formed from f's gradient, so W[g] holds the second derivatives of f's
  ! fit. sigma_x(:,j) is taken off f at target j, which changes the edges'
  ! f only: on a closed surface the traction of a constant density is zero, so
  ! with f(x_j) there and in the direct regions (lp_sto3ddlpn_direct_r64) the
  ! edge densities vanish at the target and the patches' edge terms no longer
  ! cancel from large values. The other arguments are those of
  ! lp_sto3dslpn_closepanel_r64, with the traction udn(:,j) at target j.
  ! With forward_lu, as in RRQ16, f and g take three scalar fits each, one per
  ! component, and one set of DLP moments per target serves all seven densities.
  ! RRQ16's matrix is this discretization with the density left open.
  subroutine lp_sto3ddlpn_closepanel_r64(m, tx, tnx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, udn, sigma, rfc, sigma_x, forward_lu, har_leaf)
    use lp16_kernels_mod, only: lp16_sto3ddlpn_edge_r64
    use quatapprox, only: quaternion_solve
    use quatapprox, only: qa16_lap3ddlp_edge_translate_r64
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
    logical, intent(in), optional :: forward_lu, har_leaf
    logical :: forward, leaf
    integer(int64), parameter :: batch=256
    integer(int32), parameter :: fit_size=int(4*nsource,int32), ncols=12
    integer(int64) :: last, nt
    integer :: col
    real(real64) :: trace_a(4,nsource,3), f_rhs(4,nsource,4), g_rhs(3,nsource,4), fits(7,nsource,4)
    real(real64) :: projected(nsource,4), rhs(nsource,4,ncols)
    real(real64), allocatable :: moments(:,:,:), val(:,:), ty(:,:)
    integer(int64) :: n, nbd, levels(3,m), i, j, e, k, kk, first, ncol, h, anchor
    real(real64) :: omega(m), a(4,nsource), d(4,nsource), density(nsource,4), c(3), xc(3,m), local(3)
    real(real64) :: grads(3,nsource,9), fe(9,3*nquad), kappa(nsource), gm(3,nsource)
    real(real64) :: v(3), nk(3), coef, r(3), dy(3), ne(3), ft(3), ge(3), an(3), fx(3), rxd(3), qv(3), ra, rr, s1, s3
    real(real64) :: line(3), sk, gs(3), divf, lambda(nquad), dist2(nquad)
    complex(real64) :: z, eta, rz(3), rp(3), dz(3), dp(3), fz(3), fp(3), nz(3), gz(3), cz(3), cp(3), qz(3), kz(3)
    complex(real64) :: raz, fcz, hz, hp, iz(nquad), ell(nquad), de(nquad), proj(3)
    logical :: swaps(3,m)
    real(real64) :: wf(3,nsource), sxt(3,nsource), none(0,nsource), ones(nsource), zeros(3,nsource), acolt(9,4*nsource)
    complex(real64), allocatable :: at(:,:,:), at_comb(:,:,:), at3(:,:,:), ialpha4(:,:,:,:)
    real(real64), allocatable :: gmom(:,:,:,:), be(:,:), gv(:,:,:), edge(:,:)
    real(real64), allocatable :: txt(:,:), txt3(:,:), g1(:,:,:), g3(:,:,:), gas(:,:), f0_weights(:,:,:), field_0123(:,:,:)
    integer :: f, q, comp, pass
    external :: dgemm
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), w3_swap(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    complex(real64), allocatable :: troot(:,:), correction(:,:,:), correction3(:,:,:)
    integer :: info

    if (m == 0) return
    forward=.false.
    if (present(forward_lu)) forward=if_lu.and.forward_lu
    leaf=.false.
    if (present(har_leaf)) leaf=har_leaf
    if (.not. if_lu) then
      ! The factor of md^H, as qa_build_closepanel_precomp_r64 makes it with if_lu.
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
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m),correction(2,3,m))
    call linepot_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=5,correction=correction)
    call linepot_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=5)
    omega=0
    call solidangle_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega,ssq_w1=w1)
    where (self.and.(.not.leaf.or.omega < -pi)) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    ! The fits of f_j, n_m and g_l, their frame gradients at the VR nodes and
    ! values at the edge nodes, through the maps of lp_sto3dslpn_closepanel_r64:
    ! f and n first, then g from f's gradient.
    allocate(gv(nsource,3,9),edge(nbd,9))
    if (forward) then
      ! Fit the components of f and g as scalars, as the matrix does, and n as a vector.
      allocate(ty(3,nsource+nbd))
      ty(:,:nsource)=alpha*matmul(rot,sx-spread(origin,2,nsource))
      ty(:,nsource+1:)=local_edge
      f_rhs=0
      do k=1,nsource
        f_rhs(:3,k,1)=sigma(:,k)
        f_rhs(4,k,2:4)=matmul(rot,snx(:,k))
      end do
      call quaternion_solve(int(nsource),4,lu,pivots,f_rhs)
      do i=1,3
        trace_a(:,:,i)=transpose(f_rhs(i,:,:))
      end do
      call qa_fit_trace3(nsource+nbd,ty,trace_a,gv(:,:,1:3),edge(:,1:3))
      a=transpose(f_rhs(4,:,:))
      do i=1,3
        trace_a(1,:,i)=rot(1,i)*a(2,:)+rot(2,i)*a(3,:)+rot(3,i)*a(4,:)
        trace_a(2,:,i)=-rot(1,i)*a(1,:)+rot(2,i)*a(4,:)-rot(3,i)*a(3,:)
        trace_a(3,:,i)=-rot(1,i)*a(4,:)-rot(2,i)*a(1,:)+rot(3,i)*a(2,:)
        trace_a(4,:,i)=rot(1,i)*a(3,:)-rot(2,i)*a(2,:)-rot(3,i)*a(1,:)
      end do
      call qa_fit_trace3(nsource+nbd,ty,trace_a,gv(:,:,4:6),edge(:,4:6))
    end if
    if (.not.forward) then
    allocate(be(4*nbd,4*nsource))
    call qa_lap3ddlp_build_matrix_r64(nbd,local_edge,be)
    sxt=alpha*matmul(rot,sx-spread(origin,2,nsource))
    ones=1
    zeros=0
    allocate(ialpha4(4,ncoeff,0:3,nsource),gmom(nsource,4*nsource,1,3))
    call qa_build_tc_chialpha_r64(nsource,sxt,0_int64,local_edge,local_deriv,edge_basis, &
         none,none,none,ones,zeros,ialpha4)
    call qa_omegasdlp_r64(nsource,sxt,ialpha4,gmom,gradient=.true.)
    deallocate(ialpha4)
    end if
    density(:,1)=0
    do pass=1,2
      first=merge(1,7,pass==1)
      ncol=merge(6,3,pass==1)
      if (forward.and.pass == 2) then
        g_rhs=0
        g_rhs(:,:,1)=gm
        call quaternion_solve(int(nsource),3,lu,pivots,g_rhs)
        do i=1,3
          trace_a(:,:,i)=transpose(g_rhs(i,:,:))
        end do
        call qa_fit_trace3(nsource+nbd,ty,trace_a,gv(:,:,7:9),edge(:,7:9))
      end if
      if (.not.forward) then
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
        call qa_lap3ddlp_fit_r64(md,density,a,lu,pivots)
        do j=1,3
          kk=3*(f-1)+j
          acolt(kk,1:nsource)=rot(1,j)*a(2,:)+rot(2,j)*a(3,:)+rot(3,j)*a(4,:)
          acolt(kk,nsource+1:2*nsource)=-rot(1,j)*a(1,:)+rot(2,j)*a(4,:)-rot(3,j)*a(3,:)
          acolt(kk,2*nsource+1:3*nsource)=-rot(1,j)*a(4,:)-rot(2,j)*a(1,:)+rot(3,j)*a(2,:)
          acolt(kk,3*nsource+1:4*nsource)=rot(1,j)*a(3,:)-rot(2,j)*a(2,:)-rot(3,j)*a(1,:)
        end do
      end do
      do comp=1,3
        call dgemm('N','T',int(nsource,int32),int(ncol,int32),int(4*nsource,int32),1.0_real64,gmom(1,1,1,comp), &
             int(nsource,int32),acolt(first,1),9_int32,0.0_real64,gv(1,comp,first),int(3*nsource,int32))
      end do
      call dgemm('N','T',int(nbd,int32),int(ncol,int32),int(4*nsource,int32),1.0_real64,be,int(4*nbd,int32), &
           acolt(first,1),9_int32,0.0_real64,edge(1,first),int(nbd,int32))
      end if
      do f=int(first),int(first+ncol-1)
        do k=1,nsource
          nk=snx(:,k)
          gs=alpha*(rot(1,:)*gv(k,1,f)+rot(2,:)*gv(k,2,f)+rot(3,:)*gv(k,3,f))
          grads(:,k,f)=gs-dot_product(nk,gs)*nk
        end do
        fe(f,:)=edge(:,f)
      end do
      if (pass == 2) exit
      do k=1,nsource
        nk=snx(:,k)
        divf=grads(1,k,1)+grads(2,k,2)+grads(3,k,3)
        gm(:,k)=nk(1)*grads(:,k,1)+nk(2)*grads(:,k,2)+nk(3)*grads(:,k,3)-divf*nk
      end do
    end do
    if (allocated(be)) deallocate(gmom,be)
    deallocate(gv,edge)
    do k=1,nbd
      fe(4:6,k)=fe(4:6,k)/norm2(fe(4:6,k))
    end do
    do k=1,nsource
      kappa(k)=grads(1,k,4)+grads(2,k,5)+grads(3,k,6)
    end do

    ! a.vec C[[0; g_i n - F_i]]: the three densities as 3m targets of one edge
    ! integrand, each dotted with the target's normal.
    allocate(txt(3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    ! The fits' swapped 1/R^3 edges take the 1/R weights and the remainder at the
    ! root, as in lp_sto3dslpn_closepanel_r64.
    call cubic_swaps(n,m,levels,troot,tgl,wgl,swaps,lambda)
    w3_swap=w3
    where (spread(levels==4.and.(swaps.or.abs(real(troot,real64)) > 1),1,n)) w3_swap=w1
    allocate(f0_weights(nbd,3,m))
    correction3=correction(:1,:,:)
    f0_weights=0
    do j=1,m
      do e=1,3
        if (.not.swaps(e,j)) cycle
        h=(e-1)*n
        call swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,j,e,ell,proj,correction3)
        do q=1,3
          f0_weights(h+1:h+n,q,j)=aimag(ell*proj(q))
        end do
      end do
    end do
    if (forward) then
      c=sum(sx,dim=2)/nsource
      xc=tx-spread(c,2,m)
      fits(:,:,1)=0
      do k=1,nsource
        nk=snx(:,k)
        sk=dot_product(nk,gm(:,k))
        gs=0
        do i=1,3
          gs=gs+nk(i)*grads(:,k,6+i)+gm(i,k)*grads(:,k,3+i)
        end do
        wf(:,k)=gs+(grads(1,k,7)+grads(2,k,8)+grads(3,k,9)-kappa(k)*sk)*nk
        fits(1,k,2:4)=matmul(rot,wf(:,k))
        do q=1,3
          v=2*(sx(q,k)-c(q))*wf(:,k)+(gm(q,k)-4*nk(q)*sk)*nk-grads(:,k,q)
          v(q)=v(q)+2*sk
          fits(q+1,k,2:4)=matmul(rot,v)
          fits(q+4,k,2:4)=matmul(rot,gm(q,k)*nk-grads(:,k,q))
        end do
      end do
      call quaternion_solve(int(nsource),7,lu,pivots,fits)
      ! Columns 1:3 give C[W[g]]. Column 3*j+i combines C[Z_j]_i and C[g_i n-F_i]_j
      ! in physical coordinates before the moment contraction.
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
             w1(:,:,first:last),w3_swap(:,:,first:last),omega(first:last),moments, &
             f0_weights(:,:,first:last),apply=.true._c_bool)
        call dgemm('N','N',int(nt,int32),ncols,fit_size,1.0_real64,moments,int(nt,int32), &
             rhs,fit_size,0.0_real64,val,int(nt,int32))
        do i=1,nt
          j=first+i-1
          an=tnx(:,j)
          udn(:,j)=(an(1)*val(i,4:6)+an(2)*val(i,7:9)+an(3)*val(i,10:12) &
                    -2*dot_product(an,xc(:,j))*val(i,1:3))/(4*pi)
        end do
        deallocate(moments,val)
      end do
    else
    allocate(txt3(3,3*m),at(4,ncoeff,m),at3(4,ncoeff,3*m))
    density(:,1)=0
    do i=1,3
      do k=1,nsource
        v=gm(i,k)*snx(:,k)-grads(:,k,i)
        density(k,2:4)=rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3)
      end do
      call qa_lap3ddlp_fit_r64(md,density,d,lu,pivots)
      call qa_lap3ddlp_translate_r64(m,txt,d,at3(:,:,(i-1)*m+1:i*m))
      txt3(:,(i-1)*m+1:i*m)=txt
    end do
    allocate(g1(nbd,0:3,3*m),g3(nbd,0:3,3*m),gas(0:3,3*m),field_0123(nbd,4,3*m))
    call qa_lap3ddlp_edge_integrand_r64(3*m,txt3,nbd,local_edge,local_deriv,edge_basis, &
         at3,g1,g3,gas,f0=field_0123)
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
              s3=s3+g3(k+(e-1)*n,comp,kk)*w3_swap(k,e,j)
            end do
          end do
          local(comp)=s1+s3+gas(comp,kk)*omega(j)
        end do
        ! The vector parts take the four fields as (d,-c,b), (c,d,-a) and (-b,a,d).
        if (any(swaps(:,j))) then
          associate(q0=>f0_weights(:,:,j),fj=>field_0123(:,:,kk))
            local=local+[sum(q0(:,1)*fj(:,4)-q0(:,2)*fj(:,3)+q0(:,3)*fj(:,2)), &
                         sum(q0(:,1)*fj(:,3)+q0(:,2)*fj(:,4)-q0(:,3)*fj(:,1)), &
                         sum(-q0(:,1)*fj(:,2)+q0(:,2)*fj(:,1)+q0(:,3)*fj(:,4))]
          end associate
        end if
        gs=rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3)
        udn(i,j)=dot_product(tnx(:,j),gs)/(4*pi)
      end do
    end do
    deallocate(g1,g3,gas,field_0123)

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
      call qa_lap3ddlp_fit_r64(md,density,d,lu,pivots)
      call qa_lap3ddlp_translate_r64(m,txt,d,at)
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
    allocate(g1(nbd,0:3,m),g3(nbd,0:3,m),gas(0:3,m),field_0123(nbd,4,m))
    call qa_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at_comb,g1,g3,gas,f0=field_0123)
    do j=1,m
      do comp=1,3
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+g1(k+(e-1)*n,comp,j)*w1(k,e,j)
            s3=s3+g3(k+(e-1)*n,comp,j)*w3_swap(k,e,j)
          end do
        end do
        local(comp)=s1+s3+gas(comp,j)*omega(j)
      end do
      ! The vector parts take the four fields as (d,-c,b), (c,d,-a) and (-b,a,d).
      if (any(swaps(:,j))) then
        associate(q0=>f0_weights(:,:,j),fj=>field_0123(:,:,j))
          local=local+[sum(q0(:,1)*fj(:,4)-q0(:,2)*fj(:,3)+q0(:,3)*fj(:,2)), &
                       sum(q0(:,1)*fj(:,3)+q0(:,2)*fj(:,4)-q0(:,3)*fj(:,1)), &
                       sum(-q0(:,1)*fj(:,2)+q0(:,2)*fj(:,1)+q0(:,3)*fj(:,4))]
        end associate
      end if
      udn(:,j)=udn(:,j)+(rot(1,:)*local(1)+rot(2,:)*local(2)+rot(3,:)*local(3))/(4*pi)
    end do
    deallocate(at_comb,g1,g3,gas,field_0123)
    end if
    deallocate(txt,f0_weights)

    ! The edges, with r here y-x and q = dl x f. A swapped edge takes the 1/R
    ! weights at its nodes and the remainders of the third and fifth powers at
    ! the root z, as linepot_lap3ddlpn_edge_weights_r64: r, the tangent, the
    ! densities and H=R^2/|t-z|^2 are interpolated to z one by one.
    fx=0
    do j=1,m
      line=0
      an=tnx(:,j)
      if (present(sigma_x)) fx=sigma_x(:,j)
      do e=1,3
        h=(e-1)*n
        if (lp16_sto3ddlpn_edge_r64(n,tx(:,j),an,fx,sxbd(1,1,e),sxbd_deriv(1,1,e),fe(1,h+1), &
             merge(w1(:,e,j),w3(:,e,j),swaps(e,j)),merge(w1(:,e,j),w5(:,e,j),swaps(e,j)),line) /= 0) then
          do k=1,n
            r=sxbd(:,k,e)-tx(:,j)
            dy=sxbd_deriv(:,k,e)
            ft=fe(1:3,h+k)-fx
            ne=fe(4:6,h+k)
            ge=fe(7:9,h+k)
            rxd=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
            qv=[dy(2)*ft(3)-dy(3)*ft(2),dy(3)*ft(1)-dy(1)*ft(3),dy(1)*ft(2)-dy(2)*ft(1)]
            ra=dot_product(r,an)
            rr=sqrt(sum(r*r))
            line=line+(ra*qv+dot_product(an,qv)*r-dot_product(an,rxd)*ft-dot_product(an,ft)*rxd &
                 -2*ra*(((ne(2)*ge(3)-ne(3)*ge(2))*dy(1)+(ne(3)*ge(1)-ne(1)*ge(3))*dy(2) &
                 +(ne(1)*ge(2)-ne(2)*ge(1))*dy(3))*r-dot_product(ne,ge)*rxd))*(merge(w1(k,e,j),w3(k,e,j),swaps(e,j))/rr**3) &
                 -(6*ra*dot_product(ft,rxd)*merge(w1(k,e,j),w5(k,e,j),swaps(e,j))/rr**5)*r
          end do
        end if
        if (.not.swaps(e,j)) cycle
        z=troot(e,j)
        dist2=(real(z,real64)-tgl)**2+aimag(z)**2
        iz=(conjg(z)-tgl)/dist2
        ell=lambda*iz
        anchor=maxloc(real(ell)**2+aimag(ell)**2,dim=1)
        ell=ell/sum(ell)
        ! The cardinal derivatives sum to zero; take them from the largest one.
        de=ell*(sum(ell*iz)-iz)
        de(anchor)=0
        de(anchor)=-sum(de)
        rz=0
        rp=0
        dz=0
        dp=0
        hz=0
        hp=0
        do k=1,n
          r=sxbd(:,k,e)-tx(:,j)
          rr=sum(r*r)/dist2(k)
          rz=rz+ell(k)*r
          rp=rp+de(k)*(sxbd(:,k,e)-sxbd(:,anchor,e))
          dz=dz+ell(k)*sxbd_deriv(:,k,e)
          dp=dp+de(k)*(sxbd_deriv(:,k,e)-sxbd_deriv(:,anchor,e))
          hz=hz+ell(k)*rr
          hp=hp+de(k)*rr
        end do
        fz=matmul(fe(1:3,h+1:h+n),ell)-fx
        fp=matmul(fe(1:3,h+1:h+n)-spread(fe(1:3,h+anchor),2,n),de)
        nz=matmul(fe(4:6,h+1:h+n),ell)
        gz=matmul(fe(7:9,h+1:h+n),ell)
        cz=[rz(2)*dz(3)-rz(3)*dz(2),rz(3)*dz(1)-rz(1)*dz(3),rz(1)*dz(2)-rz(2)*dz(1)]
        cp=[rp(2)*dz(3)-rp(3)*dz(2),rp(3)*dz(1)-rp(1)*dz(3),rp(1)*dz(2)-rp(2)*dz(1)] &
          +[rz(2)*dp(3)-rz(3)*dp(2),rz(3)*dp(1)-rz(1)*dp(3),rz(1)*dp(2)-rz(2)*dp(1)]
        qz=[dz(2)*fz(3)-dz(3)*fz(2),dz(3)*fz(1)-dz(1)*fz(3),dz(1)*fz(2)-dz(2)*fz(1)]
        raz=sum(rz*an)
        fcz=sum(fz*cz)
        kz=raz*qz+sum(an*qz)*rz-sum(an*cz)*fz-sum(an*fz)*cz &
          -2*raz*(((nz(2)*gz(3)-nz(3)*gz(2))*dz(1)+(nz(3)*gz(1)-nz(1)*gz(3))*dz(2) &
          +(nz(1)*gz(2)-nz(2)*gz(1))*dz(3))*rz-sum(nz*gz)*cz)
        eta=correction(1,e,j)/cmplx(0,2*aimag(z),real64)
        line=line+aimag(correction(1,e,j)/(hz*sqrt(hz))*kz &
             -6/(hz*hz*sqrt(hz))*((correction(2,e,j)-aimag(eta)/aimag(z))*raz*fcz*rz &
             +eta*(sum(rp*an)*fcz*rz+raz*(sum(fp*cz)+sum(fz*cp))*rz+raz*fcz*rp &
             -2.5_real64*hp/hz*raz*fcz*rz)))/aimag(z)
      end do
      udn(:,j)=udn(:,j)+line/(4*pi)
    end do
  end subroutine

end module
