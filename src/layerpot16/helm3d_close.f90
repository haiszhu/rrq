! Helmholtz near and self evaluation by rrq-master's kernel splitting
! (expts2/helmssq: Helm3dSDLP_closepanelslmssqv3, Helm3dSLPn_closepanelslmssqv3,
! Helm3dDLPn_closepanelslmssqv2new). With d=x-y, r=|d|, n the source normal and
! g(r)=sin(kr)-kr*cos(kr), each kernel of e^(ikr)/(4 pi r) splits exactly into
! its Laplace kernel times a smooth factor and a smooth remainder,
!   S_k      = S cos(kr)                       + i sin(kr)/(4 pi r)
!   D_k      = D (cos(kr)+kr*sin(kr))          + i (d.n) g/(4 pi r^3)
!   grad S_k = grad S (cos(kr)+kr*sin(kr))     - i d g/(4 pi r^3)
!   grad D_k = grad D (cos(kr)+kr*sin(kr)) + D k^2 cos(kr) d
!            + i (n g/r^3 + d (d.n) (k^2 sin(kr)/r - 3 g/r^3)/r^2)/(4 pi).
! The Laplace parts take the rows of lp16_lap3d_close_mod (alaps, alapd, alapsn,
! alapdn: RRQ's correction matrices, the weights of the VR-node density at each
! near or self target), which do not depend on k; the remainders are summed with
! the patch's own weights sw at its VR nodes sx. Each routine returns the
! Helmholtz rows, rrq-master's As, Ad, ASn and ADn: us = matmul(as,sigma).
! The remainders' series in kr, for |kr| < 1, replace rrq-master's limits at
! r=0, where the self target is a VR node.
module lp16_helm3d_close_mod
  use, intrinsic :: iso_fortran_env, only: int64, real64
  implicit none
  private
  public :: lp16_helm3dsdlp_closepanel_r64, lp16_helm3dslpn_closepanel_r64, lp16_helm3ddlpn_closepanel_r64

  integer(int64), parameter :: nsource=136
  integer, parameter :: nseries=10
  real(real64), parameter :: pi=acos(-1.0_real64)

  public :: lp16_helm3dslpn_split_r64, lp16_helm3dslpn_split_apply_r64, lp16_helm3ddlpn_split_r64
  public :: lp16_helm3ddlpn_split_apply_r64
  public :: lp16_helm3ddlp_rmax_r64, lp16_helm3ddlp_split_apply_r64, lp16_helm3dslp_split_apply_r64

  interface
    function lp16_helm3ddlp_rmax_r64(m,tx,sx) bind(C,name='lp16_helm3ddlp_rmax_r64') result(rmax)
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource)
      real(c_double) :: rmax
    end function

    ! H has m rows for real k and 2*m rows (real above imaginary) for complex k.
    subroutine lp16_helm3ddlp_split_apply_r64(m,tx,sx,snx,sw,zk,sigma,h,smooth) &
        bind(C,name='lp16_helm3ddlp_split_apply_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
      complex(c_double_complex), intent(in) :: zk, sigma(nsource)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(m)
    end subroutine

    subroutine lp16_helm3dslp_split_apply_r64(m,tx,sx,sw,zk,sigma,h,smooth) &
        bind(C,name='lp16_helm3dslp_split_apply_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource)
      complex(c_double_complex), intent(in) :: zk, sigma(nsource)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(m)
    end subroutine

    ! One phase matrix for all axes and three blocks of physical gradient values.
    subroutine lp16_helm3dslpn_split_apply_r64(m,tx,sx,sw,zk,sigma,h,smooth) &
        bind(C,name='lp16_helm3dslpn_split_apply_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource)
      complex(c_double_complex), intent(in) :: zk, sigma(nsource)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(m,3)
    end subroutine

    ! Stack F-1 and its xyz derivatives in four m-row blocks per real or imaginary part.
    subroutine lp16_helm3ddlpn_split_apply_r64(m,tx,sx,snx,sw,zk,sigma,h,smooth) &
        bind(C,name='lp16_helm3ddlpn_split_apply_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
      complex(c_double_complex), intent(in) :: zk, sigma(nsource)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(m,3)
    end subroutine

    subroutine lp16_helm3dslp_split_r64(m,tx,sx,sw,zk,alaps,as) bind(C,name='lp16_helm3dslp_split_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource), alaps(m,nsource)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: as(m,nsource)
    end subroutine

    ! Each source has three blocks of m local rows on input and xyz per target on output.
    subroutine lp16_helm3dslpn_split_r64(m,tx,sx,sw,zk,rot,alapsn,asn) bind(C,name='lp16_helm3dslpn_split_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource), rot(3,3), alapsn(3*m,nsource)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: asn(3*m,nsource)
    end subroutine

    ! Each source has three local gradient blocks followed by the scalar DLP block.
    subroutine lp16_helm3ddlpn_split_r64(m,tx,sx,snx,sw,zk,rot,lap,adn) bind(C,name='lp16_helm3ddlpn_split_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource), rot(3,3), lap(4*m,nsource)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: adn(3*m,nsource)
    end subroutine

    subroutine lp16_helm3ddlp_split_r64(m,tx,sx,snx,sw,zk,alapd,ad) bind(C,name='lp16_helm3ddlp_split_r64')
      use, intrinsic :: iso_c_binding, only: c_int64_t, c_double, c_double_complex
      import :: nsource
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource), alapd(m,nsource)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: ad(m,nsource)
    end subroutine
  end interface

contains

  ! The SLP and DLP rows as and ad at m targets tx, from the Laplace rows alaps
  ! and alapd of the patch with VR nodes sx, normals snx and weights sw. Either
  ! kernel may be omitted: as takes alaps, and ad takes alapd.
  subroutine lp16_helm3dsdlp_closepanel_r64(m, tx, sx, snx, sw, zk, alaps, alapd, as, ad)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk
    real(real64), intent(in), optional :: alaps(m,nsource), alapd(m,nsource)
    complex(real64), intent(out), optional :: as(m,nsource), ad(m,nsource)
    real(real64) :: d(3), r, sinc_coef(0:nseries), g_coef(0:nseries), factorial
    complex(real64) :: x, x2, c, s, sinc, g3, weight
    integer(int64) :: j, k
    integer :: q

    if (present(as) .neqv. present(alaps)) error stop 'layerpot16: as takes alaps'
    if (present(ad) .neqv. present(alapd)) error stop 'layerpot16: ad takes alapd'
    if (.not.present(as) .and. .not.present(ad)) error stop 'layerpot16: give as or ad'

#if defined(LP16_APPLE_ARM64) || defined(LP16_LINUX_X86)
    if (present(as) .and. .not.present(ad)) then
      call lp16_helm3dslp_split_r64(m,tx,sx,sw,zk,alaps,as)
      return
    end if
    if (present(ad) .and. .not.present(as)) then
      call lp16_helm3ddlp_split_r64(m,tx,sx,snx,sw,zk,alapd,ad)
      return
    end if
#endif

    ! sin(x)/x and (sin x - x cos x)/x^3 in powers of x^2.
    factorial=1
    do q=0,nseries
      if (q > 0) factorial=factorial*(2*q)*(2*q+1)
      sinc_coef(q)=(-1)**q/factorial
      g_coef(q)=(-1)**q*(2*q+2)/(factorial*(2*q+2)*(2*q+3))
    end do
    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        r=norm2(d)
        x=zk*r
        c=cos(x)
        s=sin(x)
        if (abs(x) < 1) then
          x2=x*x
          sinc=sinc_coef(nseries)
          g3=g_coef(nseries)
          do q=nseries-1,0,-1
            sinc=sinc*x2+sinc_coef(q)
            g3=g3*x2+g_coef(q)
          end do
          sinc=zk*sinc
          g3=zk**3*g3
        else
          sinc=s/r
          g3=(s-x*c)/r**3
        end if
        if (present(as)) as(j,k)=alaps(j,k)*c+weight*sinc
        if (present(ad)) ad(j,k)=alapd(j,k)*(c+x*s)+weight*dot_product(d,snx(:,k))*g3
      end do
    end do
  end subroutine

  ! The rows asn(:,:,c) of the SLP's target gradient's component c, from the
  ! Laplace rows alapsn.
  subroutine lp16_helm3dslpn_closepanel_r64(m, tx, sx, sw, zk, alapsn, asn)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk
    real(real64), intent(in) :: alapsn(m,nsource,3)
    complex(real64), intent(out) :: asn(m,nsource,3)
    real(real64) :: d(3), r, g_coef(0:nseries), factorial
    complex(real64) :: x, x2, c, s, g3, f, weight
    integer(int64) :: j, k
    integer :: q

    factorial=1
    do q=0,nseries
      if (q > 0) factorial=factorial*(2*q)*(2*q+1)
      g_coef(q)=(-1)**q*(2*q+2)/(factorial*(2*q+2)*(2*q+3))
    end do
    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        r=norm2(d)
        x=zk*r
        c=cos(x)
        s=sin(x)
        if (abs(x) < 1) then
          x2=x*x
          g3=g_coef(nseries)
          do q=nseries-1,0,-1
            g3=g3*x2+g_coef(q)
          end do
          g3=zk**3*g3
        else
          g3=(s-x*c)/r**3
        end if
        f=c+x*s
        asn(j,k,:)=alapsn(j,k,:)*f-weight*d*g3
      end do
    end do
  end subroutine

  ! The rows adn(:,:,c) of the DLP's target gradient's component c, from the
  ! Laplace rows alapd and alapdn.
  !
  ! With the rows lp16_lap3ddlpn_closepanel_r64 gives with sigma_x, for
  ! densities that vanish at the target, adn serve those densities too: the
  ! leading factor f below is 1 at r=0. Then adn_x(:,j) is the row sum of
  ! adn - alapdn, grad (D_k - D_0)[1] on the patch, with f-1 in powers of
  ! x^2, and the patch's part of grad D_k[sigma] - sigma_x(j) grad D_0[1] is
  !   sum_k adn(j,k,:) (sigma_k - sigma_x(j)) + sigma_x(j) adn_x(:,j).
  ! The far and mid sums take sigma_x as in lp16_helm3ddlpn_direct_r64; on a
  ! closed surface the dropped sigma_x(j) grad D_0[1] sums to zero.
  subroutine lp16_helm3ddlpn_closepanel_r64(m, tx, sx, snx, sw, zk, alapd, alapdn, adn, adn_x)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk
    real(real64), intent(in) :: alapd(m,nsource), alapdn(m,nsource,3)
    complex(real64), intent(out) :: adn(m,nsource,3)
    complex(real64), intent(out), optional :: adn_x(3,m)
    real(real64) :: d(3), r, g_coef(0:nseries), h_coef(0:nseries), f_coef(nseries+1), factorial
    complex(real64) :: x, x2, c, s, g3, h5, f, weight, f1, rest(3)
    integer(int64) :: j, k
    integer :: q

    ! (sin x - x cos x)/x^3 and (sin(x)/x - 3 (sin x - x cos x)/x^3)/x^2 in
    ! powers of x^2.
    factorial=1
    do q=0,nseries
      if (q > 0) factorial=factorial*(2*q)*(2*q+1)
      g_coef(q)=(-1)**q*(2*q+2)/(factorial*(2*q+2)*(2*q+3))
      h_coef(q)=(-1)**(q+1)*(2*q+4)*(2*q+2)/(factorial*(2*q+2)*(2*q+3)*(2*q+4)*(2*q+5))
    end do
    ! cos x + x sin x - 1 = sum_{p>=1} (-1)^p (1-2p)/(2p)! x^(2p).
    factorial=1
    do q=1,nseries+1
      factorial=factorial*(2*q-1)*(2*q)
      f_coef(q)=(-1)**q*(1-2*q)/factorial
    end do
    if (present(adn_x)) adn_x=0
    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        r=norm2(d)
        x=zk*r
        c=cos(x)
        s=sin(x)
        if (abs(x) < 1) then
          x2=x*x
          g3=g_coef(nseries)
          h5=h_coef(nseries)
          do q=nseries-1,0,-1
            g3=g3*x2+g_coef(q)
            h5=h5*x2+h_coef(q)
          end do
          g3=zk**3*g3
          h5=zk**5*h5
        else
          g3=(s-x*c)/r**3
          h5=(zk*zk*s/r-3*g3)/r**2
        end if
        f=c+x*s
        adn(j,k,:)=alapdn(j,k,:)*f+alapd(j,k)*zk*zk*c*d+weight*(snx(:,k)*g3+d*dot_product(d,snx(:,k))*h5)
        if (present(adn_x)) then
          rest=alapd(j,k)*zk*zk*c*d+weight*(snx(:,k)*g3+d*dot_product(d,snx(:,k))*h5)
          if (abs(x) < 1) then
            f1=f_coef(nseries+1)
            do q=nseries,1,-1
              f1=f1*x2+f_coef(q)
            end do
            f1=f1*x2
          else
            f1=f-1
          end if
          adn_x(:,j)=adn_x(:,j)+alapdn(j,k,:)*f1+rest
        end if
      end do
    end do
  end subroutine
end module
