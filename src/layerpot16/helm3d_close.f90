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
! The Laplace parts take the rows of lp_lap3d_close_mod (alaps, alapd, alapsn,
! alapdn: RRQ's correction matrices, the weights of the VR-node density at each
! near or self target), which do not depend on k; the remainders are summed with
! the patch's own weights sw at its VR nodes sx. Each routine returns the
! Helmholtz rows, rrq-master's As, Ad, ASn and ADn: us = matmul(as,sigma).
! The remainders' series in kr, for |kr| < 1, replace rrq-master's limits at
! r=0, where the self target is a VR node.
! The closepanel routines return these rows. The split routines do the same with
! Laplace gradients in the patch's own axes, and split_apply keeps the smooth
! factors apart from the Laplace rows. Each tries the platform's tuned kernel
! first (orders/vr16.f90, vr8.f90 and vr4.f90). Orders 8 and 4 are at the end.
module lp_helm3d_close_mod
  use, intrinsic :: iso_fortran_env, only: int64, real64
  use lp16_kernels_mod, only: lp16_helm3ddlp_rmax_r64, lp16_helm3dslp_split_r64, lp16_helm3ddlp_split_r64, &
       lp16_helm3dslpn_split_r64, lp16_helm3ddlpn_split_r64, lp16_helm3dslp_split_apply_r64, &
       lp16_helm3ddlp_split_apply_r64, lp16_helm3dslpn_split_apply_r64, lp16_helm3ddlpn_split_apply_r64
  use lp8_kernels_mod, only: lp8_helm3ddlp_rmax, lp8_helm3d_split_basis, lp8_helm3ddlp_split_apply, &
       lp8_helm3dslp_split_apply, lp8_helm3dslpn_split_apply, lp8_helm3ddlp_split, lp8_helm3dslp_split, &
       lp8_helm3dslpn_split, lp8_helm3ddlpn_split
  use lp4_kernels_mod, only: lp4_helm3dslp_split_apply, lp4_helm3ddlp_split_apply, lp4_helm3dslpn_split_apply, &
       lp4_helm3ddlpn_split_apply, lp4_helm3dslp_split, lp4_helm3ddlp_split, lp4_helm3dslpn_split, lp4_helm3ddlpn_split, &
       lp4_helm3d_nfactors
  use lp_helm3d_mod, only: split_factors, distance_bound
  implicit none
  private
  public :: lp_helm3d_density_r64
  public :: lp_helm3dsdlp_closepanel_r64, lp_helm3dslpn_closepanel_r64, lp_helm3ddlpn_closepanel_r64
  public :: lp_helm3dslpn_split_r64, lp_helm3ddlpn_split_r64, lp_helm3ddlp_rmax_r64, lp_helm3dslp_split_apply_r64
  public :: lp_helm3ddlp_split_apply_r64, lp_helm3dslpn_split_apply_r64, lp_helm3ddlpn_split_apply_r64

  ! Orders 8 and 4 split the same way at their own nodes. Their callers name the order on the use line.
  public :: lp8_helm3ddlp_rmax_r64, lp8_helm3d_split_basis_r64, lp8_helm3ddlp_split_apply_r64
  public :: lp8_helm3dslp_split_apply_r64, lp8_helm3dslpn_split_apply_r64, lp8_helm3ddlp_split_r64
  public :: lp8_helm3dslp_split_r64, lp8_helm3dslpn_split_r64, lp8_helm3ddlpn_split_r64, lp8_helm3d_waves
  public :: lp4_helm3dslp_split_apply_r64, lp4_helm3ddlp_split_apply_r64, lp4_helm3dslpn_split_apply_r64
  public :: lp4_helm3ddlpn_split_apply_r64, lp4_helm3dslp_split_r64, lp4_helm3ddlp_split_r64, lp4_helm3dslpn_split_r64
  public :: lp4_helm3ddlpn_split_r64

  integer(int64), parameter :: nsource=136
  integer, parameter :: SLP=7, DLP=6, SLPn=8, DLPn=9
  ! Order 8 splits a patch where |zk| times lp8_helm3ddlp_rmax_r64 is at most this: its 36 nodes do not resolve more waves.
  real(real64), parameter :: lp8_helm3d_waves=12
  real(real64), parameter :: pi=acos(-1.0_real64)

contains

  ! The SLP and DLP rows as and ad at m targets tx, from the Laplace rows alaps
  ! and alapd of the patch with VR nodes sx, normals snx and weights sw. Either
  ! kernel may be omitted: as takes alaps, and ad takes alapd.
  subroutine lp_helm3dsdlp_closepanel_r64(m, tx, sx, snx, sw, zk, alaps, alapd, as, ad)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk
    real(real64), intent(in), optional :: alaps(m,nsource), alapd(m,nsource)
    complex(real64), intent(out), optional :: as(m,nsource), ad(m,nsource)
    real(real64) :: d(3)
    complex(real64) :: c, f, sinc, g3, h5, weight
    integer(int64) :: j, k

    if (present(as) .neqv. present(alaps)) error stop 'layerpot16: as takes alaps'
    if (present(ad) .neqv. present(alapd)) error stop 'layerpot16: ad takes alapd'
    if (.not.present(as) .and. .not.present(ad)) error stop 'layerpot16: give as or ad'

    if (.not.present(ad)) then
      if (lp16_helm3dslp_split_r64(m,tx,sx,sw,zk,alaps,as)==0) return
    else if (.not.present(as)) then
      if (lp16_helm3ddlp_split_r64(m,tx,sx,snx,sw,zk,alapd,ad)==0) return
    end if
    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        call split_factors(zk,sqrt(sum(d*d)),c,f,sinc,g3,h5)
        if (present(as)) as(j,k)=alaps(j,k)*c+weight*sinc
        if (present(ad)) ad(j,k)=alapd(j,k)*f+weight*dot_product(d,snx(:,k))*g3
      end do
    end do
  end subroutine

  ! The rows asn(:,:,c) of the SLP's target gradient's component c, from the
  ! Laplace rows alapsn.
  subroutine lp_helm3dslpn_closepanel_r64(m, tx, sx, sw, zk, alapsn, asn)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk
    real(real64), intent(in) :: alapsn(m,nsource,3)
    complex(real64), intent(out) :: asn(m,nsource,3)
    real(real64) :: d(3)
    complex(real64) :: c, f, sinc, g3, h5, weight
    integer(int64) :: j, k

    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        call split_factors(zk,sqrt(sum(d*d)),c,f,sinc,g3,h5)
        asn(j,k,:)=alapsn(j,k,:)*f-weight*d*g3
      end do
    end do
  end subroutine

  ! The rows adn(:,:,c) of the DLP's target gradient's component c, from the
  ! Laplace rows alapd and alapdn.
  !
  ! With the rows lp_lap3ddlpn_closepanel_r64 gives with sigma_x, for
  ! densities that vanish at the target, adn serve those densities too: the
  ! leading factor f below is 1 at r=0. Then adn_x(:,j) is the row sum of
  ! adn - alapdn, grad (D_k - D_0)[1] on the patch, with f-1 free of
  ! cancellation, and the patch's part of grad D_k[sigma] - sigma_x(j) grad D_0[1] is
  !   sum_k adn(j,k,:) (sigma_k - sigma_x(j)) + sigma_x(j) adn_x(:,j).
  ! The far and mid sums take sigma_x as in lp_helm3ddlpn_direct_r64; on a
  ! closed surface the dropped sigma_x(j) grad D_0[1] sums to zero.
  subroutine lp_helm3ddlpn_closepanel_r64(m, tx, sx, snx, sw, zk, alapd, alapdn, adn, adn_x)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk
    real(real64), intent(in) :: alapd(m,nsource), alapdn(m,nsource,3)
    complex(real64), intent(out) :: adn(m,nsource,3)
    complex(real64), intent(out), optional :: adn_x(3,m)
    real(real64) :: d(3), r
    complex(real64) :: c, f, sinc, g3, h5, weight, rest(3)
    integer(int64) :: j, k

    if (present(adn_x)) adn_x=0
    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        r=sqrt(sum(d*d))
        call split_factors(zk,r,c,f,sinc,g3,h5)
        rest=alapd(j,k)*zk*zk*c*d+weight*(snx(:,k)*g3+d*dot_product(d,snx(:,k))*h5)
        adn(j,k,:)=alapdn(j,k,:)*f+rest
        if (present(adn_x)) adn_x(:,j)=adn_x(:,j)+alapdn(j,k,:)*factor_less_1(DLPn,zk,r)+rest
      end do
    end do
  end subroutine

  ! cos x - 1 for the SLP and cos x + x sin x - 1 for the others, x=kr, by cos x - 1 = -2 sin(x/2)^2.
  pure complex(real64) function factor_less_1(layer, zk, r)
    integer, intent(in) :: layer
    complex(real64), intent(in) :: zk
    real(real64), intent(in) :: r

    factor_less_1=-2*sin(zk*r/2)**2
    if (layer/=SLP) factor_less_1=factor_less_1+zk*r*sin(zk*r)
  end function

  ! The same rows from Laplace gradients in the axes rot(c,:) of the patch: each source has three blocks of m rows, one per
  ! axis, and asn has the gradient's x, y and z in consecutive rows for each target.
  subroutine lp_helm3dslpn_split_r64(m, tx, sx, sw, zk, rot, alapsn, asn)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource), rot(3,3), alapsn(m,3,nsource)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: asn(3,m,nsource)
    real(real64) :: d(3)
    complex(real64) :: c, f, sinc, g3, h5, weight
    integer(int64) :: j, k

    if (lp16_helm3dslpn_split_r64(m,tx,sx,sw,zk,rot,alapsn,asn)==0) return
    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        call split_factors(zk,sqrt(sum(d*d)),c,f,sinc,g3,h5)
        asn(:,j,k)=matmul(alapsn(j,:,k),rot)*f-weight*d*g3
      end do
    end do
  end subroutine

  ! For the DLP a fourth block has the rows of the DLP itself.
  subroutine lp_helm3ddlpn_split_r64(m, tx, sx, snx, sw, zk, rot, lap, adn)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource), rot(3,3), lap(m,4,nsource)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: adn(3,m,nsource)
    real(real64) :: d(3)
    complex(real64) :: c, f, sinc, g3, h5, weight
    integer(int64) :: j, k

    if (lp16_helm3ddlpn_split_r64(m,tx,sx,snx,sw,zk,rot,lap,adn)==0) return
    do k=1,nsource
      weight=cmplx(0,1,real64)*sw(k)/(4*pi)
      do j=1,m
        d=tx(:,j)-sx(:,k)
        call split_factors(zk,sqrt(sum(d*d)),c,f,sinc,g3,h5)
        adn(:,j,k)=matmul(lap(j,:3,k),rot)*f+lap(j,4,k)*zk*zk*c*d+weight*(snx(:,k)*g3+d*dot_product(d,snx(:,k))*h5)
      end do
    end do
  end subroutine

  ! The largest distance between a target and a node, which decides between split_apply and the rows.
  function lp_helm3ddlp_rmax_r64(m, tx, sx) result(rmax)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource)
    real(real64) :: rmax
    integer(int64) :: j

    rmax=lp16_helm3ddlp_rmax_r64(m,tx,sx)
    if (rmax >= 0) return
    rmax=0
    do j=1,m
      rmax=max(rmax,maxval(norm2(sx-spread(tx(:,j),2,int(nsource)),dim=1)))
    end do
  end function

  ! The splitting with its factors kept apart from the Laplace rows: h(j,k) = cos(kr)-1 for the SLP and cos(kr)+kr sin(kr)-1
  ! for the others, and smooth(j) the sum of the remainder against sigma, so that u = L[(1+h) sigma] + smooth for the Laplace
  ! layer L. h has m rows for real k and 2*m rows (real above imaginary) for complex k.
  subroutine lp_helm3ddlp_split_apply_r64(m, tx, sx, snx, sw, zk, sigma, h, smooth)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk, sigma(nsource)
    real(real64), intent(out) :: h(*)
    complex(real64), intent(out) :: smooth(m)

    if (lp16_helm3ddlp_split_apply_r64(m,tx,sx,snx,sw,zk,sigma,h,smooth)==0) return
    call split_apply(DLP,1,1,m,tx,sx,sw,zk,sigma,h,smooth,snx)
  end subroutine

  subroutine lp_helm3dslp_split_apply_r64(m, tx, sx, sw, zk, sigma, h, smooth)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk, sigma(nsource)
    real(real64), intent(out) :: h(*)
    complex(real64), intent(out) :: smooth(m)

    if (lp16_helm3dslp_split_apply_r64(m,tx,sx,sw,zk,sigma,h,smooth)==0) return
    call split_apply(SLP,1,1,m,tx,sx,sw,zk,sigma,h,smooth)
  end subroutine

  ! One h for all axes and three blocks of physical gradient values.
  subroutine lp_helm3dslpn_split_apply_r64(m, tx, sx, sw, zk, sigma, h, smooth)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk, sigma(nsource)
    real(real64), intent(out) :: h(*)
    complex(real64), intent(out) :: smooth(m,3)

    if (lp16_helm3dslpn_split_apply_r64(m,tx,sx,sw,zk,sigma,h,smooth)==0) return
    call split_apply(SLPn,1,3,m,tx,sx,sw,zk,sigma,h,smooth)
  end subroutine

  ! h stacks the factor less 1 and its gradient k^2 cos(kr) d in four m-row blocks per real or imaginary part.
  subroutine lp_helm3ddlpn_split_apply_r64(m, tx, sx, snx, sw, zk, sigma, h, smooth)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), snx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk, sigma(nsource)
    real(real64), intent(out) :: h(*)
    complex(real64), intent(out) :: smooth(m,3)

    if (lp16_helm3ddlpn_split_apply_r64(m,tx,sx,snx,sw,zk,sigma,h,smooth)==0) return
    call split_apply(DLPn,4,3,m,tx,sx,sw,zk,sigma,h,smooth,snx)
  end subroutine

  subroutine split_apply(layer, blocks, axes, m, tx, sx, sw, zk, sigma, h, smooth, snx)
    integer, intent(in) :: layer, blocks, axes
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,nsource), sw(nsource)
    complex(real64), intent(in) :: zk, sigma(nsource)
    real(real64), intent(out) :: h(m,blocks,merge(1,2,aimag(zk)==0),nsource)
    complex(real64), intent(out) :: smooth(m,axes)
    real(real64), intent(in), optional :: snx(3,nsource)
    real(real64) :: d(3), normal(3), r
    complex(real64) :: c, f, sinc, g3, h5, rest(3), smooth_factor(4)
    integer(int64) :: j, k

    normal=0
    smooth=0
    do k=1,nsource
      do j=1,m
        d=tx(:,j)-sx(:,k)
        r=sqrt(sum(d*d))
        call split_factors(zk,r,c,f,sinc,g3,h5)
        if (present(snx)) normal=snx(:,k)
        rest=remainder(layer,d,normal,sinc,g3,h5)
        smooth(j,:)=smooth(j,:)+(cmplx(0,1,real64)*sw(k)/(4*pi)*sigma(k))*rest(:axes)
        smooth_factor=[factor_less_1(layer,zk,r),zk*zk*c*d]
        h(j,:,1,k)=real(smooth_factor(:blocks),real64)
        if (aimag(zk)/=0) h(j,:,2,k)=aimag(smooth_factor(:blocks))
      end do
    end do
  end subroutine

  ! The smooth remainder of a kernel over i/(4 pi), one component for the SLP and the DLP and three for their gradients.
  pure function remainder(layer, d, normal, sinc, g3, h5) result(rest)
    integer, intent(in) :: layer
    real(real64), intent(in) :: d(3), normal(3)
    complex(real64), intent(in) :: sinc, g3, h5
    complex(real64) :: rest(3)

    select case (layer)
    case (SLP)
      rest=sinc
    case (DLP)
      rest=dot_product(d,normal)*g3
    case (SLPn)
      rest=-d*g3
    case (DLPn)
      rest=normal*g3+d*dot_product(d,normal)*h5
    end select
  end function

  ! ---- Orders 8 and 4 ----
  ! The same splitting at the 36 nodes of order 8 and the n nodes of order 4.

  ! The Helmholtz weight of a node from its Laplace weight lap, by the four formulas at the top of this file: d=x-y, w is the node's
  ! quadrature weight over 4 pi, and lapd its weight in the Laplace DLP, which only the DLPn takes.
  pure function from_laplace(layer, zk, d, normal, w, lap, lapd) result(row)
    integer, intent(in) :: layer
    complex(real64), intent(in) :: zk
    real(real64), intent(in) :: d(3), normal(3), w, lap(3), lapd
    complex(real64) :: row(3), c, f, sinc, g3, h5

    call split_factors(zk,sqrt(sum(d*d)),c,f,sinc,g3,h5)
    if (layer==SLP) f=c
    row=lap*f+cmplx(0,1,real64)*w*remainder(layer,d,normal,sinc,g3,h5)
    if (layer==DLPn) row=row+lapd*zk*zk*c*d
  end function

  ! rows(:,j,k) = from_laplace of the Laplace row lap(:,j,k), for target j and node k.
  subroutine split_rows(layer, nc, m, tx, n, sx, sw, zk, lap, rows, snx, lapd)
    integer, intent(in) :: layer, nc
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), sw(n), lap(nc,m,n)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: rows(nc,m,n)
    real(real64), intent(in), optional :: snx(3,n), lapd(m,n)
    real(real64) :: normal(3), weight(3), dlp_weight
    complex(real64) :: row(3)
    integer(int64) :: j, k

    normal=0
    weight=0
    dlp_weight=0
    do k=1,n
      if (present(snx)) normal=snx(:,k)
      do j=1,m
        weight(:nc)=lap(:,j,k)
        if (present(lapd)) dlp_weight=lapd(j,k)
        row=from_laplace(layer,zk,tx(:,j)-sx(:,k),normal,sw(k)/(4*pi),weight,dlp_weight)
        rows(:,j,k)=row(:nc)
      end do
    end do
  end subroutine

  ! Order 8: a bound on the distances of the targets from the nodes.
  function lp8_helm3ddlp_rmax_r64(m, tx, sx) result(rmax)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36)
    real(real64) :: rmax, radius

    rmax=lp8_helm3ddlp_rmax(m,tx,sx)
    if (rmax < 0) rmax=distance_bound(m,tx,36_int64,sx,radius)
  end function

  ! The rows of order 8, for target j the gradient's x, y and z in consecutive rows.
  ! ad = alapd f + i (d.n) g3 w/(4 pi)
  subroutine lp8_helm3ddlp_split_r64(m, tx, sx, snx, sw, zk, alapd, ad)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), snx(3,36), sw(36), alapd(m,36)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: ad(m,36)

    if (lp8_helm3ddlp_split(m,tx,sx,snx,sw,zk,alapd,ad)==0) return
    call split_rows(DLP,1,m,tx,36_int64,sx,sw,zk,alapd,ad,snx)
  end subroutine

  ! as = alaps c + i sinc w/(4 pi)
  subroutine lp8_helm3dslp_split_r64(m, tx, sx, sw, zk, alaps, as)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), sw(36), alaps(m,36)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: as(m,36)

    if (lp8_helm3dslp_split(m,tx,sx,sw,zk,alaps,as)==0) return
    call split_rows(SLP,1,m,tx,36_int64,sx,sw,zk,alaps,as)
  end subroutine

  ! asn = alapsn f - i d g3 w/(4 pi)
  subroutine lp8_helm3dslpn_split_r64(m, tx, sx, sw, zk, alapsn, asn)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), sw(36), alapsn(3*m,36)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: asn(3*m,36)

    if (lp8_helm3dslpn_split(m,tx,sx,sw,zk,alapsn,asn)==0) return
    call split_rows(SLPn,3,m,tx,36_int64,sx,sw,zk,alapsn,asn)
  end subroutine

  ! adn = alapdn f + alapd k^2 c d + i (n g3 + d (d.n) h5) w/(4 pi)
  subroutine lp8_helm3ddlpn_split_r64(m, tx, sx, snx, sw, zk, alapdn, alapd, adn)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), snx(3,36), sw(36), alapdn(3*m,36), alapd(m,36)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: adn(3*m,36)

    if (lp8_helm3ddlpn_split(m,tx,sx,snx,sw,zk,alapdn,alapd,adn)==0) return
    call split_rows(DLPn,3,m,tx,36_int64,sx,sw,zk,alapdn,adn,snx,alapd)
  end subroutine

  ! Order 8 with a density: u = sum_k L(x_j,y_k) (h(k,1,j) + i h(k,2,j)) + smooth(j) for the Laplace layer L, whose density
  ! h = c sigma for the SLP and f sigma for the others depends on the target x_j. smooth is the sum of the remainder.
  subroutine lp8_helm3ddlp_split_apply_r64(m, tx, sx, snx, sw, zk, sigma, h, smooth)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), snx(3,36), sw(36)
    complex(real64), intent(in) :: zk, sigma(36)
    real(real64), intent(out) :: h(36,2,m)
    complex(real64), intent(out) :: smooth(m)

    if (lp8_helm3ddlp_split_apply(m,tx,sx,snx,sw,zk,sigma,h,smooth)==0) return
    call split_densities(DLP,1,m,tx,sx,sw,zk,sigma,h,smooth,snx)
  end subroutine

  subroutine lp8_helm3dslp_split_apply_r64(m, tx, sx, sw, zk, sigma, h, smooth)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), sw(36)
    complex(real64), intent(in) :: zk, sigma(36)
    real(real64), intent(out) :: h(36,2,m)
    complex(real64), intent(out) :: smooth(m)

    if (lp8_helm3dslp_split_apply(m,tx,sx,sw,zk,sigma,h,smooth)==0) return
    call split_densities(SLP,1,m,tx,sx,sw,zk,sigma,h,smooth)
  end subroutine

  subroutine lp8_helm3dslpn_split_apply_r64(m, tx, sx, sw, zk, sigma, h, smooth)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), sw(36)
    complex(real64), intent(in) :: zk, sigma(36)
    real(real64), intent(out) :: h(36,2,m)
    complex(real64), intent(out) :: smooth(m,3)

    if (lp8_helm3dslpn_split_apply(m,tx,sx,sw,zk,sigma,h,smooth)==0) return
    call split_densities(SLPn,3,m,tx,sx,sw,zk,sigma,h,smooth)
  end subroutine

  subroutine split_densities(layer, axes, m, tx, sx, sw, zk, sigma, h, smooth, snx)
    integer, intent(in) :: layer, axes
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m), sx(3,36), sw(36)
    complex(real64), intent(in) :: zk, sigma(36)
    real(real64), intent(out) :: h(36,2,m)
    complex(real64), intent(out) :: smooth(m,axes)
    real(real64), intent(in), optional :: snx(3,36)
    real(real64) :: d(3), normal(3)
    complex(real64) :: c, f, sinc, g3, h5, rest(3)
    integer(int64) :: j
    integer :: k

    normal=0
    smooth=0
    do j=1,m
      do k=1,36
        if (present(snx)) normal=snx(:,k)
        d=tx(:,j)-sx(:,k)
        call split_factors(zk,sqrt(sum(d*d)),c,f,sinc,g3,h5)
        if (layer==SLP) f=c
        h(k,1,j)=real(f*sigma(k),real64)
        h(k,2,j)=aimag(f*sigma(k))
        rest=remainder(layer,d,normal,sinc,g3,h5)
        smooth(j,:)=smooth(j,:)+(cmplx(0,1,real64)*sw(k)/(4*pi)*sigma(k))*rest(:axes)
      end do
    end do
  end subroutine

  ! An orthonormal basis(:,:nd) of the densities h of all targets, up to tol times the largest: on a patch of few waves they span
  ! few functions, so that the Laplace rows of these serve every target. Gram-Schmidt takes the largest remaining density first. A
  ! zero function makes nd even, and nd=0 where it takes more than 24.
  subroutine lp8_helm3d_split_basis_r64(m, h, tol, nd, basis)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: h(36,2*m), tol
    integer(int64), intent(out) :: nd
    real(real64), intent(out) :: basis(36,24)
    real(real64), allocatable :: rest(:,:), left(:)
    real(real64) :: u(36), most
    integer(int64) :: j

    if (lp8_helm3d_split_basis(m,h,tol,nd,basis)==0) return
    nd=0
    rest=h
    left=sum(rest**2,1)
    most=maxval(left)
    do while (maxval(left) > tol**2*most)
      if (nd==24) then
        nd=0
        return
      end if
      u=rest(:,maxloc(left,1))
      ! once more against the others, whose part has grown
      u=u-matmul(basis(:,:nd),matmul(u,basis(:,:nd)))
      nd=nd+1
      basis(:,nd)=u/norm2(u)
      do j=1,2*m
        rest(:,j)=rest(:,j)-dot_product(basis(:,nd),rest(:,j))*basis(:,nd)
      end do
      left=sum(rest**2,1)
    end do
    do while (nd==0 .or. mod(nd,2_int64)==1)
      nd=nd+1
      basis(:,nd)=0
    end do
  end subroutine

  ! Order 4: the potentials times 4 pi, or their gradients, of sigma at m targets, from the Laplace weights lap times 4 pi of the n
  ! nodes for each target, and for the DLPn those of the DLP, lapd. The array factors belongs to the tuned kernels
  ! (orders/vr4.f90), and the plain code leaves it alone.
  subroutine lp4_helm3dslp_split_apply_r64(m, tx, n, sx, snx, sw, zk, factors, lap, lapd, sigma, u)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(n,m), lapd(n,*)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk, sigma(n)
    complex(real64), intent(out) :: u(m)

    if (lp4_helm3dslp_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,u)==0) return
    call apply_split(SLP,1,m,tx,n,sx,snx,sw,zk,lap,lapd,sigma,u)
  end subroutine

  subroutine lp4_helm3ddlp_split_apply_r64(m, tx, n, sx, snx, sw, zk, factors, lap, lapd, sigma, u)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(n,m), lapd(n,*)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk, sigma(n)
    complex(real64), intent(out) :: u(m)

    if (lp4_helm3ddlp_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,u)==0) return
    call apply_split(DLP,1,m,tx,n,sx,snx,sw,zk,lap,lapd,sigma,u)
  end subroutine

  subroutine lp4_helm3dslpn_split_apply_r64(m, tx, n, sx, snx, sw, zk, factors, lap, lapd, sigma, g)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(3,n,m), lapd(n,*)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk, sigma(n)
    complex(real64), intent(out) :: g(3,m)

    if (lp4_helm3dslpn_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,g)==0) return
    call apply_split(SLPn,3,m,tx,n,sx,snx,sw,zk,lap,lapd,sigma,g)
  end subroutine

  subroutine lp4_helm3ddlpn_split_apply_r64(m, tx, n, sx, snx, sw, zk, factors, lap, lapd, sigma, g)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(3,n,m), lapd(n,*)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk, sigma(n)
    complex(real64), intent(out) :: g(3,m)

    if (lp4_helm3ddlpn_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,g)==0) return
    call apply_split(DLPn,3,m,tx,n,sx,snx,sw,zk,lap,lapd,sigma,g)
  end subroutine

  ! u(:,j) = sum_k from_laplace(lap(:,k,j)) sigma_k, times 4 pi.
  subroutine apply_split(layer, nc, m, tx, n, sx, snx, sw, zk, lap, lapd, sigma, u)
    integer, intent(in) :: layer, nc
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(nc,n,m), lapd(n,*)
    complex(real64), intent(in) :: zk, sigma(n)
    complex(real64), intent(out) :: u(nc,m)
    real(real64) :: weight(3), dlp_weight
    complex(real64) :: row(3)
    integer(int64) :: j, k

    weight=0
    dlp_weight=0
    u=0
    do j=1,m
      do k=1,n
        weight(:nc)=lap(:,k,j)
        if (layer==DLPn) dlp_weight=lapd(k,j)
        row=from_laplace(layer,zk,tx(:,j)-sx(:,k),snx(:,k),sw(k),weight,dlp_weight)
        u(:,j)=u(:,j)+row(:nc)*sigma(k)
      end do
    end do
  end subroutine

  ! The matrix a of order 4 from the Laplace matrix lap, both with x, y and z of a gradient in consecutive rows. The DLPn's lap has
  ! the DLP as a fourth.
  subroutine lp4_helm3dslp_split_r64(m, tx, n, sx, snx, sw, zk, factors, lap, a)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(m,n)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: a(m,n)

    if (lp4_helm3dslp_split(m,tx,n,sx,snx,sw,zk,factors,lap,a)==0) return
    call split_rows(SLP,1,m,tx,n,sx,sw,zk,lap,a)
  end subroutine

  subroutine lp4_helm3ddlp_split_r64(m, tx, n, sx, snx, sw, zk, factors, lap, a)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(m,n)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: a(m,n)

    if (lp4_helm3ddlp_split(m,tx,n,sx,snx,sw,zk,factors,lap,a)==0) return
    call split_rows(DLP,1,m,tx,n,sx,sw,zk,lap,a,snx)
  end subroutine

  subroutine lp4_helm3dslpn_split_r64(m, tx, n, sx, snx, sw, zk, factors, lap, a)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(3*m,n)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: a(3*m,n)

    if (lp4_helm3dslpn_split(m,tx,n,sx,snx,sw,zk,factors,lap,a)==0) return
    call split_rows(SLPn,3,m,tx,n,sx,sw,zk,lap,a)
  end subroutine

  subroutine lp4_helm3ddlpn_split_r64(m, tx, n, sx, snx, sw, zk, factors, lap, a)
    integer(int64), intent(in) :: m, n
    real(real64), intent(in) :: tx(3,m), sx(3,n), snx(3,n), sw(n), lap(4,m,n)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(real64), intent(in) :: zk
    complex(real64), intent(out) :: a(3*m,n)

    if (lp4_helm3ddlpn_split(m,tx,n,sx,snx,sw,zk,factors,lap,a)==0) return
    call split_rows(DLPn,3,m,tx,n,sx,sw,zk,lap(:3,:,:),a,snx,lap(4,:,:))
  end subroutine

  ! ---- The densities to fit, for every order ----
  ! In step 4 of the pipeline. By the splitting above, the value at a near target x is
  !   u(x) = smooth(x) + L[F(x,.) sigma](x),  and for the DLPn + the Laplace DLP of grad F(x,.) sigma,
  ! for the Laplace layer L. The densities F(x,.) sigma depend on the target, but they are sums of nf densities f that do not:
  !   F(x_j,.) sigma = sum_i c_i(x_j) f_i.
  ! Where the patch has few waves, |zk| r <= 1.25, F(x,.) spans few functions: at order 16 f is sigma and sigma times 31 of them,
  ! for the real and the imaginary part of sigma, and at order 8 a basis of all F(x_j,.) sigma. Else f_i is the i-th Koornwinder
  ! polynomial, and c_i the coefficient of F(x_j,.) sigma. At order 4 f_i is 1 at node i and 0 at the others, and c_i is
  ! F(x_j,y_i) sigma_i.
  ! back(:,k), of the k-th near target of patch p counted from local_start(p), has smooth and then c_i and, for the DLPn, the three
  ! of the gradient, for each i, all complex. nf comes in as the most there can be and goes out as the largest number of a patch.
  ! info=-3 for a device that is not written yet, -5 where a patch of order 8 has too many waves.
  subroutine lp_helm3d_density_r64(ikernel, zk, corners, koorn_u, koorn_v, device, npatches, local_start, m, tx, group, nv, sx, &
       snx, sw, sigma, factors, nf, f, nback, back, info)
    integer, intent(in) :: ikernel, device, npatches, nv
    complex(real64), intent(in) :: zk
    real(real64), intent(in) :: corners(3,nv)                ! from the nodes to the corners
    real(real64), intent(in) :: koorn_u(nv,nv), koorn_v(nv,nv)    ! from the nodes to Koornwinder coefficients, and back
    integer(int64), intent(in) :: local_start(npatches+1), m
    real(real64), intent(in) :: tx(3,m)
    integer, intent(in) :: group(m), nback
    real(real64), intent(in) :: sx(3,nv,npatches), snx(3,nv,npatches), sw(nv,npatches)
    complex(real64), intent(in) :: sigma(nv,npatches)
    real(real64), intent(inout) :: factors(lp4_helm3d_nfactors)   ! order 4's polynomials, kept from patch to patch, from 0
    integer, intent(inout) :: nf
    real(real64), intent(inout) :: f(nv,nf,npatches), back(nback,m)
    integer, intent(out) :: info
    external :: dgemm, dgeqp3, dorgqr
    integer, parameter :: qr_width=32
    real(real64), parameter :: qr_cutoff=1.25_real64
    real(real64), allocatable :: txc(:,:), h(:,:,:,:), g(:,:,:,:), c(:,:,:,:), q(:,:), left(:,:,:,:), work(:), lap(:,:,:)
    complex(real64), allocatable :: smooth(:), rows(:,:)
    complex(real64) :: z
    real(real64) :: tau(nsource), vertex(3,3), diameter, waves
    integer(int64) :: j, k, m1, most, nd
    integer :: a, b, i, l, n, nc, ng, p, parts, pivots(256), samples      ! at most 256 samples

    info=-3
    if (device/=0) return
    info=0
    nc=merge(3,1,ikernel==SLPn.or.ikernel==DLPn)             ! components of smooth
    ng=merge(4,1,ikernel==DLPn)                              ! F, or F and its gradient
    parts=merge(1,2,aimag(zk)==0)                            ! F is real for real zk
    f=0
    n=1
    most=0                                                   ! near targets of a patch
    do p=1,npatches
      m1=0
      do j=local_start(p),local_start(p+1)-1
        if (group(j)>=3) m1=m1+1
      end do
      most=max(most,m1)
    end do
    allocate(txc(3,most),g(nv,2,ng,most),smooth(nc*most))
    if (nv/=10) allocate(c(2,ng,most,nv))                    ! c_i(x_j), or its gradient's, is c(:,:,j,i)
    if (nv==36) allocate(q(36,24),h(36,2,most,2))
    if (nv/=136) then
      ! Laplace rows of 0, of 1, and of 1 for the DLP that the DLPn has as a fourth. A row of the kernel is F, or its gradient,
      ! times the Laplace row plus the smooth part, so that rows of 0 leave the smooth part and rows of 1 add F, or its gradient.
      allocate(lap(merge(4,nc,ikernel==DLPn),most*nv,0:2),rows(nc*most*nv,0:2))
      lap=0
      lap(:nc,:,1)=1
      if (ikernel==DLPn) lap(4,:,2)=1
    end if
    do p=1,npatches
      m1=0
      do j=local_start(p),local_start(p+1)-1
        if (group(j)<3) cycle
        m1=m1+1
        txc(:,m1)=tx(:,j)
      end do
      if (m1==0) cycle
      a=0                                                    ! the number of densities of this patch

      if (nv==136) then
        ! h(j,:,:,k) = F-1 and its gradient
        if (allocated(h)) deallocate(h)
        allocate(h(m1,ng,parts,nv))
        select case (ikernel)
        case (DLP); call lp_helm3ddlp_split_apply_r64(m1,txc,sx(:,:,p),snx(:,:,p),sw(:,p),zk,sigma(:,p),h,smooth)
        case (SLP); call lp_helm3dslp_split_apply_r64(m1,txc,sx(:,:,p),sw(:,p),zk,sigma(:,p),h,smooth)
        case (SLPn); call lp_helm3dslpn_split_apply_r64(m1,txc,sx(:,:,p),sw(:,p),zk,sigma(:,p),h,smooth)
        case (DLPn); call lp_helm3ddlpn_split_apply_r64(m1,txc,sx(:,:,p),snx(:,:,p),sw(:,p),zk,sigma(:,p),h,smooth)
        end select
        if (abs(zk)*lp_helm3ddlp_rmax_r64(m1,txc,sx(:,:,p))<=qr_cutoff) then
          ! An orthonormal basis q of h at some of the targets, by a QR with pivots. For the DLPn the samples go through F-1 and its
          ! gradient, which is scaled to the patch.
          samples=merge(256,64,ikernel==DLPn)
          if (allocated(q)) deallocate(q,work,left)
          allocate(q(nv,samples),left(m1,ng,parts,qr_width-1),work(nv*samples))
          vertex=matmul(sx(:,:,p),transpose(corners))
          diameter=maxval(norm2(vertex-cshift(vertex,1,dim=2),dim=1))
          do i=1,samples
            if (ikernel==DLPn) then
              l=mod(i-1,4*parts)
              q(:,i)=h(1+int((i-0.5_real64)*m1/samples),1+mod(l,4),1+l/4,:)
              if (mod(l,4)/=0) q(:,i)=diameter/samples*q(:,i)
            else
              k=int((i-0.5_real64)*m1*parts/samples)
              q(:,i)=h(1+mod(k,m1),1,1+int(k/m1),:)
            end if
          end do
          pivots=0
          call dgeqp3(nv,samples,q,nv,pivots,tau,work,size(work),info)
          if (info==0) call dorgqr(nv,qr_width-1,qr_width-1,q,nv,tau,work,size(work),info)
          if (info/=0) return
          call dgemm('N','N',int(m1)*ng*parts,qr_width-1,nv,1._real64,h,int(m1)*ng*parts,q,nv,0._real64,left,int(m1)*ng*parts)
          ! F sigma = sigma + sum_i (h.q_i) sigma q_i, and i times that for the imaginary part of sigma
          do b=1,merge(2,1,any(aimag(sigma(:,p))/=0))
            f(:,a+1,p)=merge(real(sigma(:,p),real64),aimag(sigma(:,p)),b==1)
            c(:,:,:m1,a+1)=0
            c(b,1,:m1,a+1)=1
            do i=1,qr_width-1
              f(:,a+1+i,p)=f(:,a+1,p)*q(:,i)
              do j=1,m1
                do l=1,ng
                  z=left(j,l,1,i)
                  if (parts==2) z=cmplx(left(j,l,1,i),left(j,l,2,i),real64)
                  if (b==2) z=cmplx(0,1,real64)*z
                  c(:,l,j,a+1+i)=[real(z,real64),aimag(z)]
                end do
              end do
            end do
            a=a+qr_width
          end do
        else
          do k=1,nv
            do l=1,ng
              do j=1,m1
                z=h(j,l,1,k)+merge(1,0,l==1)
                if (parts==2) z=z+cmplx(0,h(j,l,2,k),real64)
                z=z*sigma(k,p)
                g(k,:,l,j)=[real(z,real64),aimag(z)]
              end do
            end do
          end do
        end if
      else if (nv==36) then
        ! g(:,:,:,j) = F sigma and its gradient at the nodes
        waves=abs(zk)*lp8_helm3ddlp_rmax_r64(m1,txc,sx(:,:,p))
        if (waves>lp8_helm3d_waves) info=-5
        if (info/=0) return
        select case (ikernel)
        case (DLP); call lp8_helm3ddlp_split_apply_r64(m1,txc,sx(:,:,p),snx(:,:,p),sw(:,p),zk,sigma(:,p),g,smooth)
        case (SLP); call lp8_helm3dslp_split_apply_r64(m1,txc,sx(:,:,p),sw(:,p),zk,sigma(:,p),g,smooth)
        case (SLPn); call lp8_helm3dslpn_split_apply_r64(m1,txc,sx(:,:,p),sw(:,p),zk,sigma(:,p),g,smooth)
        case (DLPn)
          ! F sigma is the density f sigma of the DLP, its gradient k^2 d times that of the SLP, c sigma, and the smooth part is the
          ! rows without a Laplace part, times sigma.
          call lp8_helm3ddlp_split_apply_r64(m1,txc,sx(:,:,p),snx(:,:,p),sw(:,p),zk,sigma(:,p),h,smooth)
          call lp8_helm3dslp_split_apply_r64(m1,txc,sx(:,:,p),sw(:,p),zk,sigma(:,p),h(:,:,:,2),smooth)
          call lp8_helm3ddlpn_split_r64(m1,txc,sx(:,:,p),snx(:,:,p),sw(:,p),zk,lap,lap,rows)
          do j=1,m1
            g(:,:,1,j)=h(:,:,j,1)
            do l=1,3
              do k=1,36
                z=zk*zk*cmplx(h(k,1,j,2),h(k,2,j,2),real64)
                g(k,1,l+1,j)=(txc(l,j)-sx(l,k,p))*real(z,real64)
                g(k,2,l+1,j)=(txc(l,j)-sx(l,k,p))*aimag(z)
              end do
            end do
          end do
          smooth(:3*m1)=0
          do k=1,36
            do i=1,3
              do j=1,m1
                smooth(j+m1*(i-1))=smooth(j+m1*(i-1))+rows(i+3*(j-1+m1*(k-1)),0)*sigma(k,p)
              end do
            end do
          end do
        end select
        if (ikernel/=DLPn.and.waves<=qr_cutoff) then
          call lp8_helm3d_split_basis_r64(m1,g,1.e-10_real64,nd,q)
          a=int(nd)
          f(:,:a,p)=q(:,:a)
          if (a>0) call dgemm('T','N',2*int(m1),a,36,1._real64,g,36,q,36,0._real64,c,2*int(most))
        end if
      else
        ! c_i(x_j) = g(i,:,:,j), for the densities 1 at one node and 0 at the others
        k=nv
        do b=0,merge(2,1,ikernel==DLPn)
          select case (ikernel)
          case (DLP); call lp4_helm3ddlp_split_r64(m1,txc,k,sx(:,:,p),snx(:,:,p),sw(:,p),zk,factors,lap(1,1,b),rows(1,b))
          case (SLP); call lp4_helm3dslp_split_r64(m1,txc,k,sx(:,:,p),snx(:,:,p),sw(:,p),zk,factors,lap(1,1,b),rows(1,b))
          case (SLPn); call lp4_helm3dslpn_split_r64(m1,txc,k,sx(:,:,p),snx(:,:,p),sw(:,p),zk,factors,lap(1,1,b),rows(1,b))
          case (DLPn); call lp4_helm3ddlpn_split_r64(m1,txc,k,sx(:,:,p),snx(:,:,p),sw(:,p),zk,factors,lap(1,1,b),rows(1,b))
          end select
        end do
        smooth(:nc*m1)=0
        do i=1,nv
          do j=1,m1
            k=nc*(j-1+m1*(i-1))
            do l=1,nc
              smooth(j+m1*(l-1))=smooth(j+m1*(l-1))+rows(k+l,0)*sigma(i,p)
            end do
            do l=1,ng
              z=rows(k+max(l-1,1),min(l,2))-rows(k+max(l-1,1),0)
              z=z*sigma(i,p)
              g(i,1,l,j)=real(z,real64)
              g(i,2,l,j)=aimag(z)
            end do
          end do
        end do
        a=nv
        do i=1,nv
          f(i,i,p)=1
        end do
      end if

      if (a==0) then
        a=nv
        f(:,:nv,p)=koorn_v
        call dgemm('T','T',2*ng*int(m1),nv,nv,1._real64,g,nv,koorn_u,nv,0._real64,c,2*ng*int(most))
      end if
      do j=1,m1
        k=local_start(p)+j-1
        do i=1,nc
          back(2*i-1,k)=real(smooth(j+m1*(i-1)),real64)
          back(2*i,k)=aimag(smooth(j+m1*(i-1)))
        end do
        b=2*nc
        do i=1,a
          do l=1,ng
            if (nv==10) then
              back(b+1,k)=g(i,1,l,j)
              back(b+2,k)=g(i,2,l,j)
            else
              back(b+1,k)=c(1,l,j,i)
              back(b+2,k)=c(2,l,j,i)
            end if
            b=b+2
          end do
        end do
        back(b+1:,k)=0
      end do
      n=max(n,a)
    end do
    ! f without the densities that no patch has
    if (n<nf.and.npatches>1) f=reshape(f(:,:n,:),shape(f),pad=[0._real64])
    nf=n
  end subroutine
end module
