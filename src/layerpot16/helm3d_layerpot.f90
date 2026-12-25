! Helmholtz layer potentials by quadrature: u(x_i) = sum_j K(x_i-y_j) w_j sigma_j for targets x_i away from the nodes y_j, and
! the matrix K w itself for paired nodes, with a complex density and a real or complex wavenumber k. K is one of the four
! kernels of function kernel below. The targets come with their nodes, or with a region 1:4 each, whose rule the density is
! first interpolated to (lp_regions.f90).
! Each routine first tries the platform's tuned kernel (orders/vr16.f90, vr8.f90 and vr4.f90). The plain sums are direct and
! paired_matrix, one code for the three orders.
module lp_helm3d_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use lp_regions_mod, only: lp_rule_r64, region_batch, region_rows, interpolate
  use lp16_kernels_mod, only: lp16_helm3d_backend_r64, lp16_helm3dn_backend_r64, lp16_helm3dslp_paired_matrix_r64, &
       lp16_helm3dslpn_paired_matrix_r64, lp16_helm3ddlp_paired_matrix_r64, lp16_helm3ddlpn_paired_matrix_r64
  use lp8_kernels_mod, only: lp8_helm3ddlp_direct, lp8_helm3dslp_direct, lp8_helm3dslpn_direct, lp8_helm3ddlpn_direct, &
       lp8_helm3ddlp_paired_matrix, lp8_helm3dslp_paired_matrix, lp8_helm3dslpn_paired_matrix, lp8_helm3ddlpn_paired_matrix
  use lp4_kernels_mod, only: lp4_helm3ds, lp4_helm3dd, lp4_helm3dsn, lp4_helm3ddn, lp4_helm3dslp_paired_matrix, &
       lp4_helm3ddlp_paired_matrix, lp4_helm3dslpn_paired_matrix, lp4_helm3ddlpn_paired_matrix, lp4_helm3d_nfactors
  implicit none
  private
  public :: lp_helm3dslp_direct_r64, lp_helm3ddlp_direct_r64, lp_helm3dsdlp_direct_r64, lp_helm3dslpn_direct_r64
  public :: lp_helm3ddlpn_direct_r64, lp_helm3dsdlpn_direct_r64, lp_helm3dslp_paired_matrix_r64
  public :: lp_helm3dslpn_paired_matrix_r64, lp_helm3ddlp_paired_matrix_r64, lp_helm3ddlpn_paired_matrix_r64

  ! Orders 8 and 4 sum the same kernels over their own shorter rules: their routines are at the end of this file. The arguments
  ! of order 8 are those of order 16, so a caller of order 8 names the order once, on its use line:
  !   use lp_helm3d_mod, only: lp_helm3ddlp_direct_r64 => lp8_helm3ddlp_direct_r64
  ! with one more argument at the end, info = -1 where a patch spans too many waves.
  public :: lp8_helm3ddlp_direct_r64, lp8_helm3dslp_direct_r64, lp8_helm3dslpn_direct_r64, lp8_helm3ddlpn_direct_r64
  public :: lp8_helm3ddlp_paired_matrix_r64, lp8_helm3dslp_paired_matrix_r64, lp8_helm3dslpn_paired_matrix_r64
  public :: lp8_helm3ddlpn_paired_matrix_r64
  public :: lp4_helm3ds_r64, lp4_helm3dd_r64, lp4_helm3dsn_r64, lp4_helm3ddn_r64, lp4_helm3dslp_paired_matrix_r64
  public :: lp4_helm3ddlp_paired_matrix_r64, lp4_helm3dslpn_paired_matrix_r64, lp4_helm3ddlpn_paired_matrix_r64
  public :: lp4_helm3d_nfactors
  public :: split_factors, distance_bound

  integer,parameter :: DLP=6, SLP=7, SLPn=8, DLPn=9
  real(r64),parameter :: pi=acos(-1._r64)
contains

  ! The kernels at d=x-y for a source of weight q with normal n, R=|d|, u=d/R and z=kR. All are zero at d=0.
  !   SLP    e/(4 pi R),                       e = q e^(iz)
  !   DLP    a (n.u)/(4 pi R^2),               a = (1-iz) e
  !   SLPn   -a u/(4 pi R^2),                  the target gradient of the SLP
  !   DLPn   (a n - b (n.u) u)/(4 pi R^3),     the target gradient of the DLP, b = 3 a - z^2 e
  ! For |z| < 1 the parts sin(z)-z cos(z) of a and z^2 sin(z)-3 (sin(z)-z cos(z)) of b cancel, and their series replace them.
  ! The weight goes in first, R divides one power at a time, and the decay comes last, so that a product in the range of the
  ! numbers stays in it on the way.
  pure function kernel(layer,zk,d,n,q) result(k)
    integer,intent(in) :: layer
    complex(r64),intent(in) :: zk,q
    real(r64),intent(in) :: d(3),n(3)
    complex(r64) :: k(3),e,z,a,b,c,f,sinc,g3,h5
    real(r64) :: u(3),r

    k=0
    r=sqrt(dot_product(d,d))
    if(r<=1.e-150_r64)return
    u=d/r
    z=zk*r
    e=exp(-aimag(z))*(q/(4*pi)/r*cmplx(cos(real(z)),sin(real(z)),r64))
    if(abs(z)<1)then
      call split_factors(z,1._r64,c,f,sinc,g3,h5)
      a=q/(4*pi)/r*(f+(0,1)*g3)
      b=q/(4*pi)/r*(3*f-z*z*c-(0,1)*h5)
    else
      a=(1-(0,1)*z)*e
      b=3*a-z*z*e
    end if
    select case(layer)
    case(SLP)
      k(1)=e
    case(DLP)
      k(1)=a*dot_product(n,u)/r
    case(SLPn)
      k=-a*u/r
    case(DLPn)
      k=(a*n-b*dot_product(n,u)*u)/r/r
    end select
  end function

  ! The smooth factors of the kernels at distance r, with x=kr, also for the splitting in helm3d_close.f90:
  !   c = cos x,  f = cos x + x sin x,  sinc = sin(x)/r,  g3 = (sin x - x cos x)/r^3,  h5 = (k^2 sinc - 3 g3)/r^2.
  ! For |x| < 1 the last three are power series in x^2, with sum_q (-1)^q x^(2q) times
  !   1/(2q+1)!  for sinc/k,  (2q+2)/(2q+3)!  for g3/k^3  and  -(2q+2)(2q+4)/(2q+5)!  for h5/k^5.
  pure subroutine split_factors(zk, r, c, f, sinc, g3, h5)
    complex(r64), intent(in) :: zk
    real(r64), intent(in) :: r
    complex(r64), intent(out) :: c, f, sinc, g3, h5
    integer, parameter :: nseries=10
    complex(r64) :: x, s, x2
    integer :: q
    real(r64), parameter :: factorial(0:nseries)=gamma([(2*q+2._r64, q=0,nseries)])

    x=zk*r
    c=cos(x)
    s=sin(x)
    f=c+x*s
    if (abs(x) < 1) then
      x2=-x*x
      sinc=0
      g3=0
      h5=0
      do q=nseries,0,-1
        sinc=sinc*x2+1/factorial(q)
        g3=g3*x2+1/(factorial(q)*(2*q+3))
        h5=h5*x2-1/(factorial(q)*(2*q+3)*(2*q+5))
      end do
      sinc=zk*sinc
      g3=zk**3*g3
      h5=zk**5*h5
    else
      sinc=s/r
      g3=(s-x*c)/r**3
      h5=(zk*zk*sinc-3*g3)/r**2
    end if
  end subroutine

  ! pot(:,i) = sum_j K(x_i-y_j) w_j sigma_j, nc components, less sigma_x(i) times the same sum of the Laplace kernel, k=0.
  subroutine direct(layer,nc,m,tx,n,sx,sw,zk,sigma,pot,snx,sigma_x)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk,sigma(n)
    complex(r64),intent(out) :: pot(nc,m)
    real(r64),intent(in),optional :: snx(3,n)
    complex(r64),intent(in),optional :: sigma_x(m)
    real(r64) :: normal(3),d(3)
    complex(r64) :: k(3)
    integer(int64) :: i,j

    normal=0
    pot=0
    do i=1,m
      do j=1,n
        if(present(snx))normal=snx(:,j)
        d=tx(:,i)-sx(:,j)
        k=kernel(layer,zk,d,normal,sw(j)*sigma(j))
        if(present(sigma_x))k=k-kernel(layer,(0._r64,0._r64),d,normal,sw(j)*sigma_x(i))
        pot(:,i)=pot(:,i)+k(:nc)
      end do
    end do
  end subroutine

  ! The single and the double layer, either or both.
  subroutine evaluate(m,tx,n,sx,sw,zk,sigma,snx,us,ud)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk,sigma(n)
    real(r64),intent(in),optional :: snx(3,n)
    complex(r64),intent(out),optional :: us(m),ud(m)

    if(lp16_helm3d_backend_r64(m,tx,n,sx,snx,sw,zk,sigma,us,ud)==0)return
    if(present(us))call direct(SLP,1,m,tx,n,sx,sw,zk,sigma,us)
    if(present(ud))call direct(DLP,1,m,tx,n,sx,sw,zk,sigma,ud,snx)
  end subroutine

  ! Their target gradients. The double layer's takes sigma_x(i) times the gradient of the Laplace double layer of 1 off.
  subroutine derivatives(m,tx,n,sx,sw,zk,sigma,snx,sigma_x,gs,gd)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk,sigma(n)
    real(r64),intent(in),optional :: snx(3,n)
    complex(r64),intent(in),optional :: sigma_x(m)
    complex(r64),intent(out),optional :: gs(3,m),gd(3,m)

    if(lp16_helm3dn_backend_r64(m,tx,n,sx,snx,sw,zk,sigma,sigma_x,gs,gd)==0)return
    if(present(gs))call direct(SLPn,3,m,tx,n,sx,sw,zk,sigma,gs)
    if(present(gd))call direct(DLPn,3,m,tx,n,sx,sw,zk,sigma,gd,snx,sigma_x)
  end subroutine

  subroutine lp_helm3dslp_direct_r64(m,tx,n,sx,sw,zk,sigma,us,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    complex(r64),intent(out) :: us(m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable :: us_l(:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(us_l(m_l))
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,zk,rho,us=us_l)
          us(batch%rows)=us_l
          deallocate(us_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      us=0
      return
    endif
    if(.not.present(sx).or..not.present(sw)) &
      error stop 'layerpot: missing resolved quadrature data'
    call evaluate(m,tx,n,sx,sw,zk,sigma,us=us)
  end subroutine

  subroutine lp_helm3ddlp_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    complex(r64),intent(out) :: ud(m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable :: ud_l(:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(ud_l(m_l))
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,zk,rho,snx=rule%snx,ud=ud_l)
          ud(batch%rows)=ud_l
          deallocate(ud_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      ud=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'layerpot: missing resolved quadrature data'
    call evaluate(m,tx,n,sx,sw,zk,sigma,snx=snx,ud=ud)
  end subroutine

  subroutine lp_helm3dsdlp_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,us,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    complex(r64),intent(out) :: us(m),ud(m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable :: us_l(:),ud_l(:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(us_l(m_l),ud_l(m_l))
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,zk,rho,snx=rule%snx,us=us_l,ud=ud_l)
          us(batch%rows)=us_l
          ud(batch%rows)=ud_l
          deallocate(us_l,ud_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      us=0
      ud=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'layerpot: missing resolved quadrature data'
    call evaluate(m,tx,n,sx,sw,zk,sigma,snx=snx,us=us,ud=ud)
  end subroutine

! Sn/Dn are target gradients; Dn contracts the source normal before summation.
  subroutine lp_helm3dslpn_direct_r64(m,tx,n,sx,sw,zk,sigma,gs,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    complex(r64),intent(out) :: gs(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable :: gs_l(:,:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(gs_l(3,m_l))
          call derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,zk,rho,gs=gs_l)
          gs(:,batch%rows)=gs_l
          deallocate(gs_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      gs=0
      return
    endif
    if(.not.present(sx).or..not.present(sw)) &
      error stop 'layerpot: missing resolved quadrature data'
    call derivatives(m,tx,n,sx,sw,zk,sigma,gs=gs)
  end subroutine

  subroutine lp_helm3ddlpn_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,gd,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    complex(r64),intent(out) :: gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    ! sigma_x: one value per target; gd is grad D_k[sigma] - sigma_x(j) grad D_0[1]
    ! at target j, the Laplace term in the same pass (lp_lap3ddlpn_direct_r64's
    ! sigma_x and lp_helm3ddlpn_closepanel_r64's adn_x).
    complex(r64),intent(in),optional,contiguous :: sigma_x(:)
    complex(r64),allocatable :: rx_l(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable :: gd_l(:,:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(sigma_x))then
      if(size(sigma_x,kind=int64)<m)error stop 'layerpot: sigma_x needs one value per target'
    endif
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(gd_l(3,m_l))
          if(present(sigma_x))rx_l=sigma_x(batch%rows)
          call derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,zk,rho,snx=rule%snx,sigma_x=rx_l,gd=gd_l)
          gd(:,batch%rows)=gd_l
          deallocate(gd_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      gd=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'layerpot: missing resolved quadrature data'
    call derivatives(m,tx,n,sx,sw,zk,sigma,snx=snx,sigma_x=sigma_x,gd=gd)
  end subroutine

  subroutine lp_helm3dsdlpn_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,gs,gd,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    complex(r64),intent(out) :: gs(3,m),gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    ! sigma_x: one value per target; gd is grad D_k[sigma] - sigma_x(j) grad D_0[1]
    ! at target j, the Laplace term in the same pass (lp_lap3ddlpn_direct_r64's
    ! sigma_x and lp_helm3ddlpn_closepanel_r64's adn_x).
    complex(r64),intent(in),optional,contiguous :: sigma_x(:)
    complex(r64),allocatable :: rx_l(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable :: gs_l(:,:),gd_l(:,:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(sigma_x))then
      if(size(sigma_x,kind=int64)<m)error stop 'layerpot: sigma_x needs one value per target'
    endif
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(gs_l(3,m_l),gd_l(3,m_l))
          if(present(sigma_x))rx_l=sigma_x(batch%rows)
          call derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,zk,rho,snx=rule%snx,sigma_x=rx_l,gs=gs_l,gd=gd_l)
          gs(:,batch%rows)=gs_l
          gd(:,batch%rows)=gd_l
          deallocate(gs_l,gd_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      gs=0
      gd=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'layerpot: missing resolved quadrature data'
    call derivatives(m,tx,n,sx,sw,zk,sigma,snx=snx,sigma_x=sigma_x,gs=gs,gd=gd)
  end subroutine

  ! Matrix columns for paired nodes, one-based: the first nodd pairs (a,b) give K(:,a)+K(:,b) in columns 1:nodd and K(:,a)-K(:,b)
  ! in columns neven+1:neven+nodd, and the neven-nodd single nodes give K(:,a) in columns nodd+1:neven. Every column has the
  ! node's weight. Real and
  ! imaginary parts are in adjacent rows, for real matrix products. The gradients have three components per target.
  subroutine lp_helm3dslp_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(2*m*n)

    if(lp16_helm3dslp_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLP,1,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp_helm3dslpn_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp16_helm3dslpn_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLPn,3,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp_helm3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(2*m*n)

    if(lp16_helm3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLP,1,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp_helm3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp16_helm3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLPn,3,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine paired_matrix(layer,nc,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,snx)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    real(r64),intent(in),optional :: snx(3,n)
    real(r64),intent(out) :: K(2,nc,m,n)
    complex(r64) :: a(3),b(3)
    integer(int64) :: i
    integer :: j

    do j=1,neven
      do i=1,m
        a=weighted(pair_a(j))
        call store(a,K(:,:,i,j))
        if(j>nodd)cycle
        b=weighted(pair_b(j))
        call store(a+b,K(:,:,i,j))
        call store(a-b,K(:,:,i,neven+j))
      end do
    end do
  contains
    function weighted(l) result(v)
      integer(c_int),intent(in) :: l
      complex(r64) :: v(3)
      real(r64) :: normal(3)
      normal=0
      if(present(snx))normal=snx(:,l)
      v=kernel(layer,zk,tx(:,i)-sx(:,l),normal,cmplx(sw(l),kind=r64))
    end function
    subroutine store(v,parts)
      complex(r64),intent(in) :: v(3)
      real(r64),intent(out) :: parts(2,nc)
      parts(1,:)=real(v(:nc),r64)
      parts(2,:)=aimag(v(:nc))
    end subroutine
  end subroutine

  ! ---- Order 8: direct sums over the n nodes of one rule, with d=x_i-y_j and R=|d| ----
  ! info=-1, without a result, where the patch spans too many waves for its nodes (function too_many_waves).

  ! ud(i) = sum_j (1-ikR) e^(ikR) (n_j.d)/(4 pi R^3) w_j sigma_j
  subroutine lp8_helm3ddlp_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,ud,info)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk,sigma(n)
    complex(r64),intent(out) :: ud(m)
    integer(c_int),intent(out) :: info

    if(lp8_helm3ddlp_direct(m,tx,n,sx,snx,sw,zk,sigma,ud,info)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info==0)call direct(DLP,1,m,tx,n,sx,sw,zk,sigma,ud,snx)
  end subroutine

  ! us(i) = sum_j e^(ikR)/(4 pi R) w_j sigma_j
  subroutine lp8_helm3dslp_direct_r64(m,tx,n,sx,sw,zk,sigma,us,info)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk,sigma(n)
    complex(r64),intent(out) :: us(m)
    integer(c_int),intent(out) :: info

    if(lp8_helm3dslp_direct(m,tx,n,sx,sw,zk,sigma,us,info)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info==0)call direct(SLP,1,m,tx,n,sx,sw,zk,sigma,us)
  end subroutine

  ! gs(:,i) = -sum_j (1-ikR) e^(ikR) d/(4 pi R^3) w_j sigma_j
  subroutine lp8_helm3dslpn_direct_r64(m,tx,n,sx,sw,zk,sigma,gs,info)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk,sigma(n)
    complex(r64),intent(out) :: gs(3,m)
    integer(c_int),intent(out) :: info

    if(lp8_helm3dslpn_direct(m,tx,n,sx,sw,zk,sigma,gs,info)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info==0)call direct(SLPn,3,m,tx,n,sx,sw,zk,sigma,gs)
  end subroutine

  ! gd(:,i) = sum_j ((1-ikR) n_j - (3 (1-ikR) - k^2 R^2) (n_j.d) d/R^2) e^(ikR)/(4 pi R^3) w_j sigma_j
  subroutine lp8_helm3ddlpn_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,gd,info)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk,sigma(n)
    complex(r64),intent(out) :: gd(3,m)
    integer(c_int),intent(out) :: info

    if(lp8_helm3ddlpn_direct(m,tx,n,sx,snx,sw,zk,sigma,gd,info)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info==0)call direct(DLPn,3,m,tx,n,sx,sw,zk,sigma,gd,snx)
  end subroutine

  ! The matrices of these sums for paired nodes, with the columns and rows of lp_helm3dslp_paired_matrix_r64 and the next three.
  ! Given the 36 nodes vr_sx of the patch and a real k, K has the real rows alone and vr_K the imaginary rows, for unit densities at
  ! those nodes. The imaginary part of the kernel is smooth, so that the patch's own rule serves it.
  subroutine lp8_helm3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
       vr_sx,vr_snx,vr_sw,vr_K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(2*m*n)
    integer(c_int),intent(out) :: info
    real(r64),intent(in),optional :: vr_sx(3,36),vr_snx(3,36),vr_sw(36)
    real(r64),intent(out),optional :: vr_K(m,36)

    if(lp8_helm3ddlp_paired_matrix(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
         vr_sx,vr_snx,vr_sw,vr_K)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info/=0)return
    if(present(vr_sx))then
      call real_matrix(DLP,1,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,vr_sx,vr_sw,vr_K,snx,vr_snx)
    else
      call paired_matrix(DLP,1,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,snx=snx)
    end if
  end subroutine

  subroutine lp8_helm3dslp_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
       vr_sx,vr_sw,vr_K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(2*m*n)
    integer(c_int),intent(out) :: info
    real(r64),intent(in),optional :: vr_sx(3,36),vr_sw(36)
    real(r64),intent(out),optional :: vr_K(m,36)

    if(lp8_helm3dslp_paired_matrix(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
         vr_sx,vr_sw,vr_K)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info/=0)return
    if(present(vr_sx))then
      call real_matrix(SLP,1,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,vr_sx,vr_sw,vr_K)
    else
      call paired_matrix(SLP,1,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
    end if
  end subroutine

  subroutine lp8_helm3dslpn_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
       vr_sx,vr_sw,vr_K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)
    integer(c_int),intent(out) :: info
    real(r64),intent(in),optional :: vr_sx(3,36),vr_sw(36)
    real(r64),intent(out),optional :: vr_K(3*m,36)

    if(lp8_helm3dslpn_paired_matrix(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
         vr_sx,vr_sw,vr_K)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info/=0)return
    if(present(vr_sx))then
      call real_matrix(SLPn,3,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,vr_sx,vr_sw,vr_K)
    else
      call paired_matrix(SLPn,3,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
    end if
  end subroutine

  subroutine lp8_helm3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
       vr_sx,vr_snx,vr_sw,vr_K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)
    integer(c_int),intent(out) :: info
    real(r64),intent(in),optional :: vr_sx(3,36),vr_snx(3,36),vr_sw(36)
    real(r64),intent(out),optional :: vr_K(3*m,36)

    if(lp8_helm3ddlpn_paired_matrix(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K,info, &
         vr_sx,vr_snx,vr_sw,vr_K)==0)return
    info=too_many_waves(m,tx,n,sx,zk)
    if(info/=0)return
    if(present(vr_sx))then
      call real_matrix(DLPn,3,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,vr_sx,vr_sw,vr_K,snx,vr_snx)
    else
      call paired_matrix(DLPn,3,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,snx=snx)
    end if
  end subroutine

  ! The real rows K of paired_matrix, and the imaginary rows vr_K(:,i,l) = Im K(x_i-y_l) w_l of the patch's own nodes y_l.
  subroutine real_matrix(layer,nc,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,vr_sx,vr_sw,vr_K,snx,vr_snx)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),vr_sx(3,36),vr_sw(36)
    complex(r64),intent(in) :: zk
    real(r64),intent(out) :: K(nc,m,n),vr_K(nc,m,36)
    real(r64),intent(in),optional :: snx(3,n),vr_snx(3,36)
    real(r64),allocatable :: parts(:,:,:,:)
    real(r64) :: normal(3)
    complex(r64) :: v(3)
    integer(int64) :: i
    integer :: l

    allocate(parts(2,nc,m,n))
    call paired_matrix(layer,nc,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,parts,snx)
    K=parts(1,:,:,:)
    normal=0
    do l=1,36
      if(present(vr_snx))normal=vr_snx(:,l)
      do i=1,m
        v=kernel(layer,zk,tx(:,i)-vr_sx(:,l),normal,cmplx(vr_sw(l),kind=r64))
        vr_K(:,i,l)=aimag(v(:nc))
      end do
    end do
  end subroutine

  ! -1 where a patch spans too many waves for the 36 nodes of order 8, else 0. With r the largest distance of a node from their
  ! center, |k| r is at most 6. For real k it may be more where |k| times the distance of all targets from all nodes is at most 12.
  function too_many_waves(m,tx,n,sx,zk) result(info)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n)
    complex(r64),intent(in) :: zk
    integer(c_int) :: info
    real(r64) :: radius,longest

    longest=distance_bound(m,tx,n,sx,radius)
    info=0
    if(aimag(zk)==0.and.abs(zk)*longest<=12)return
    if(.not.abs(zk)*radius<=6)info=-1
  end function

  ! A bound on the distances of m targets from n nodes: the largest distance of a target from the center of the nodes plus that of
  ! a node, radius. It is rounded up to a power of 2^(1/4), so that a patch and its neighbours have few of them.
  function distance_bound(m,tx,n,sx,radius) result(longest)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n)
    real(r64),intent(out) :: radius
    real(r64) :: longest,center(3)
    integer(int64) :: i

    center=sum(sx,2)/n
    radius=0
    do i=1,n
      radius=max(radius,norm2(sx(:,i)-center))
    end do
    longest=0
    do i=1,m
      longest=max(longest,norm2(tx(:,i)-center))
    end do
    longest=2**(ceiling(4*log(longest+radius)/log(2._r64))/4._r64)
  end function

  ! ---- Order 4: direct sums over the n nodes of one rule at the targets ids ----
  ! The nodes s_j are relative to origin, so d=x_i-origin-s_j. The weight and 1/(4 pi) are in the normals n_j already, or for the
  ! SLP and SLPn in the density rho_j, so the sums take 4 pi K. The columns of a result that are not in ids stay as they are. The
  ! array factors belongs to the tuned kernels (orders/vr4.f90), and the plain code leaves it alone.

  ! u(i) = sum_j e^(ikR)/R rho_j
  subroutine lp4_helm3ds_r64(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(r64),intent(in) :: rho(n),zk
    complex(r64),intent(inout) :: u(*)

    if(lp4_helm3ds(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u)==0)return
    call direct_at(SLP,1,m,ids,tx,origin,n,sx,zk,rho,u)
  end subroutine

  ! u(i) = sum_j (1-ikR) e^(ikR) (n_j.d)/R^3 rho_j
  subroutine lp4_helm3dd_r64(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(r64),intent(in) :: rho(n),zk
    complex(r64),intent(inout) :: u(*)

    if(lp4_helm3dd(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u)==0)return
    call direct_at(DLP,1,m,ids,tx,origin,n,sx,zk,rho,u,snx)
  end subroutine

  ! g(:,i) = -sum_j (1-ikR) e^(ikR) d/R^3 rho_j
  subroutine lp4_helm3dsn_r64(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(r64),intent(in) :: rho(n),zk
    complex(r64),intent(inout) :: g(3,*)

    if(lp4_helm3dsn(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g)==0)return
    call direct_at(SLPn,3,m,ids,tx,origin,n,sx,zk,rho,g)
  end subroutine

  ! g(:,i) = sum_j ((1-ikR) n_j - (3 (1-ikR) - k^2 R^2) (n_j.d) d/R^2) e^(ikR)/R^3 rho_j
  subroutine lp4_helm3ddn_r64(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    complex(r64),intent(in) :: rho(n),zk
    complex(r64),intent(inout) :: g(3,*)

    if(lp4_helm3ddn(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g)==0)return
    call direct_at(DLPn,3,m,ids,tx,origin,n,sx,zk,rho,g,snx)
  end subroutine

  ! pot(:,i) = sum_j 4 pi K(x_i-origin-s_j) rho_j for i in ids.
  subroutine direct_at(layer,nc,m,ids,tx,origin,n,sx,zk,rho,pot,snx)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n)
    complex(r64),intent(in) :: zk,rho(n)
    complex(r64),intent(inout) :: pot(nc,*)
    real(r64),intent(in),optional :: snx(3,n)
    real(r64) :: weight(n)
    integer(int64) :: i

    weight=4*pi
    do i=1,m
      call direct(layer,nc,1_int64,tx(:,ids(i))-origin,n,sx,weight,zk,rho,pot(:,ids(i)),snx)
    end do
  end subroutine

  ! The matrices of order 4 for paired nodes, with the columns and rows of order 16. The normals of the DLP and DLPn have the
  ! weights already, and the SLP and SLPn take them from sw.
  subroutine lp4_helm3dslp_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(2*m*n)

    if(lp4_helm3dslp_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLP,1,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp4_helm3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(2*m*n)
    real(r64) :: one(n)

    if(lp4_helm3ddlp_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)==0)return
    one=1
    call paired_matrix(DLP,1,m,tx,n,sx,one,zk,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp4_helm3dslpn_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp4_helm3dslpn_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLPn,3,m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp4_helm3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    complex(r64),intent(in) :: zk
    real(r64),intent(inout) :: factors(lp4_helm3d_nfactors)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)
    real(r64) :: one(n)

    if(lp4_helm3ddlpn_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K)==0)return
    one=1
    call paired_matrix(DLPn,3,m,tx,n,sx,one,zk,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine
end module
