! Laplace layer potentials by quadrature: u(x_i) = sum_j K(x_i-y_j) w_j sigma_j for targets x_i away from the nodes y_j, and
! the matrix K w itself for paired nodes. K is one of the five kernels of function kernel below. The targets come with their
! nodes, or with a region 1:4 each, whose rule the density is first interpolated to (lp_regions.f90).
! Each routine first tries the platform's tuned kernel (orders/vr16.f90, vr8.f90 and vr4.f90). The plain sums follow in the same
! routine or in direct and paired_matrix, one code for the three orders.
module lp_lap3d_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use lp_regions_mod, only: lp_lap3d_rule_r64 => lp_rule_r64, region_batch, region_rows, interpolate
  use lp16_kernels_mod, only: lp16_lap3d_backend_r64, lp16_lap3dn_backend_r64, lp16_lap3ddlpnn_backend_r64, &
       lp16_lap3ddlp_paired_matrix_r64, lp16_lap3dslp_paired_matrix_r64, lp16_lap3dslpn_paired_matrix_r64, &
       lp16_lap3ddlpn_paired_matrix_r64, lp16_lap3ddlpnn_paired_matrix_r64
  use lp8_kernels_mod, only: lp8_lap3ddlp_direct, lp8_lap3dslp_direct, lp8_lap3dslpn_direct, lp8_lap3ddlpn_direct, &
       lp8_lap3ddlpnn_direct, lp8_lap3ddlp_paired_matrix, lp8_lap3dslp_paired_matrix, lp8_lap3dslpn_paired_matrix, &
       lp8_lap3ddlpn_paired_matrix, lp8_lap3ddlpnn_paired_matrix
  use lp4_kernels_mod, only: lp4_lap3ddlp_direct, lp4_lap3dslp_direct, lp4_lap3dslpn_direct, lp4_lap3ddlpn_direct, &
       lp4_lap3ddlpnn_direct
  implicit none
  private
  public :: kernel                                           ! for the sum of all operators in layerpot.f90
  public :: lp_lap3d_rule_r64
  public :: lp_lap3dslp_direct_r64, lp_lap3ddlp_direct_r64, lp_lap3dsdlp_direct_r64, lp_lap3dslpn_direct_r64
  public :: lp_lap3ddlpnn_direct_r64, lp_lap3ddlpn_direct_r64, lp_lap3dsdlpn_direct_r64, lp_lap3ddlp_paired_matrix_r64
  public :: lp_lap3dslp_paired_matrix_r64, lp_lap3dslpn_paired_matrix_r64, lp_lap3ddlpn_paired_matrix_r64
  public :: lp_lap3ddlpnn_paired_matrix_r64

  ! Orders 8 and 4 sum the same kernels over their own shorter rules: their routines are at the end of this file. The arguments
  ! of order 8 are those of order 16, so a caller of order 8 names the order once, on its use line:
  !   use lp_lap3d_mod, only: lp_lap3ddlp_direct_r64 => lp8_lap3ddlp_direct_r64
  public :: lp8_lap3ddlp_direct_r64, lp8_lap3dslp_direct_r64, lp8_lap3dslpn_direct_r64, lp8_lap3ddlpn_direct_r64
  public :: lp8_lap3ddlpnn_direct_r64, lp8_lap3ddlp_paired_matrix_r64, lp8_lap3dslp_paired_matrix_r64
  public :: lp8_lap3dslpn_paired_matrix_r64, lp8_lap3ddlpn_paired_matrix_r64, lp8_lap3ddlpnn_paired_matrix_r64
  public :: lp4_lap3ddlp_direct_r64, lp4_lap3dslp_direct_r64, lp4_lap3dslpn_direct_r64, lp4_lap3ddlpn_direct_r64
  public :: lp4_lap3ddlpnn_direct_r64

  integer,parameter :: DLP=1, SLPn=2, SLP=3, DLPn=4, DLPnn=5
  real(r64),parameter :: pi=acos(-1._r64)
contains

  ! The kernels at d=x-y for a source of unit weight with normal n, R=|d| and u=d/R. All are zero at d=0.
  !   SLP     1/(4 pi R)
  !   DLP     (n.u)/(4 pi R^2)
  !   SLPn    -u/(4 pi R^2), the target gradient of the SLP
  !   DLPn    (n - 3 (n.u) u)/(4 pi R^3), the target gradient of the DLP
  !   DLPnn   3 ((n.u) (5 u u^T - I) - u n^T - n u^T)/(4 pi R^4), its Hessian as xx, xy, xz, yy, yz, zz
  pure function kernel(layer,d,n) result(k)
    integer,intent(in) :: layer
    real(r64),intent(in) :: d(3),n(3)
    real(r64) :: k(6),u(3),r,s
    integer,parameter :: ix(6)=[1,1,1,2,2,3], iy(6)=[1,2,3,2,3,3]
    real(r64),parameter :: diag(6)=[1,0,0,1,0,1]

    k=0
    r=sqrt(dot_product(d,d))
    if(r<=1.e-150_r64)return
    s=1/r
    u=d*s
    select case(layer)
    case(SLP)
      k(1)=s/(4*pi)
    case(DLP)
      k(1)=dot_product(n,u)*(s**2/(4*pi))
    case(SLPn)
      k(:3)=-u*(s**2/(4*pi))
    case(DLPn)
      k(:3)=(n-3*dot_product(n,u)*u)*(s**3/(4*pi))
    case(DLPnn)
      k=(dot_product(n,u)*(5*u(ix)*u(iy)-diag)-u(ix)*n(iy)-n(ix)*u(iy))*(3*s**4/(4*pi))
    end select
  end function

  ! pot(:,i) = sum_j K(x_i-y_j) w_j (sigma_j-sigma_x(i)), nc components.
  subroutine direct(layer,nc,m,tx,n,sx,sw,sigma,pot,snx,sigma_x)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
    real(r64),intent(out) :: pot(nc,m)
    real(r64),intent(in),optional :: snx(3,n),sigma_x(m)
    real(r64) :: normal(3),shift,total(6)
    integer(int64) :: i,j

    normal=0
    shift=0
    do i=1,m
      if(present(sigma_x))shift=sigma_x(i)
      total=0
      do j=1,n
        if(present(snx))normal=snx(:,j)
        total=total+kernel(layer,tx(:,i)-sx(:,j),normal)*(sw(j)*(sigma(j)-shift))
      end do
      pot(:,i)=total(:nc)
    end do
  end subroutine

  ! The single and the double layer, either or both.
  subroutine evaluate(m,tx,n,sx,sw,sigma,snx,us,ud)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
    real(r64),intent(in),optional :: snx(3,n)
    real(r64),intent(out),optional :: us(m),ud(m)

    if(lp16_lap3d_backend_r64(m,tx,n,sx,snx,sw,sigma,us,ud)==0)return
    if(present(us))call direct(SLP,1,m,tx,n,sx,sw,sigma,us)
    if(present(ud))call direct(DLP,1,m,tx,n,sx,sw,sigma,ud,snx)
  end subroutine

  ! Their target gradients. The double layer's takes sigma_x(i) off the density at target i.
  subroutine derivatives(m,tx,n,sx,sw,sigma,snx,sigma_x,gs,gd)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
    real(r64),intent(in),optional :: snx(3,n),sigma_x(m)
    real(r64),intent(out),optional :: gs(3,m),gd(3,m)

    if(lp16_lap3dn_backend_r64(m,tx,n,sx,snx,sw,sigma,sigma_x,gs,gd)==0)return
    if(present(gs))call direct(SLPn,3,m,tx,n,sx,sw,sigma,gs)
    if(present(gd))call direct(DLPn,3,m,tx,n,sx,sw,sigma,gd,snx,sigma_x)
  end subroutine

  subroutine lp_lap3dslp_direct_r64(m,tx,n,sx,sw,sigma,us,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out) :: us(m)
    integer,intent(in),optional :: region(:)
    type(lp_lap3d_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: us_l(:)
    real(r64),allocatable :: rho(:)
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
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,us=us_l)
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
    call evaluate(m,tx,n,sx,sw,sigma,us=us)
  end subroutine

  subroutine lp_lap3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: ud(m)
    integer,intent(in),optional :: region(:)
    type(lp_lap3d_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: ud_l(:)
    real(r64),allocatable :: rho(:)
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
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx,ud=ud_l)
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
    call evaluate(m,tx,n,sx,sw,sigma,snx=snx,ud=ud)
  end subroutine

  subroutine lp_lap3dsdlp_direct_r64(m,tx,n,sx,snx,sw,sigma,us,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: us(m),ud(m)
    integer,intent(in),optional :: region(:)
    type(lp_lap3d_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: us_l(:),ud_l(:)
    real(r64),allocatable :: rho(:)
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
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx,us=us_l,ud=ud_l)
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
    call evaluate(m,tx,n,sx,sw,sigma,snx=snx,us=us,ud=ud)
  end subroutine

  subroutine lp_lap3dslpn_direct_r64(m,tx,n,sx,sw,sigma,gs,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out) :: gs(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_lap3d_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: gs_l(:,:)
    real(r64),allocatable :: rho(:)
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
          call derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,gs=gs_l)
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
    call derivatives(m,tx,n,sx,sw,sigma,gs=gs)
  end subroutine

  ! Cartesian target Hessian of the Laplace double layer on resolved nodes.
  ! u=(x-y)/R. All six components share (n.u), R^-4 and the density weight.
  subroutine lp_lap3ddlpnn_direct_r64(m,tx,n,sx,snx,sw,sigma,hd)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
    real(r64),intent(out) :: hd(6,m)
    integer,parameter :: ix(6)=[1,1,1,2,2,3], iy(6)=[1,2,3,2,3,3]
    real(r64),parameter :: diag(6)=[1,0,0,1,0,1], factor=3._r64/(4*acos(-1._r64))
    integer(int64) :: i,j
    real(r64) :: u(3),normal(3),rinv,un,weight,total(6),corr(6),term(6),next(6)

    if(lp16_lap3ddlpnn_backend_r64(m,tx,n,sx,snx,sw,sigma,hd)==0)return
    do i=1,m
      total=0
      corr=0
      do j=1,n
        u=tx(:,i)-sx(:,j)
        rinv=1/sqrt(dot_product(u,u))
        u=u*rinv
        normal=snx(:,j)
        un=dot_product(u,normal)
        weight=factor*sw(j)*sigma(j)*rinv**4
        term=weight*(un*(5*u(ix)*u(iy)-diag)-u(ix)*normal(iy)-normal(ix)*u(iy))-corr
        next=total+term
        corr=(next-total)-term
        total=next
      end do
      hd(:,i)=total
    end do
  end subroutine lp_lap3ddlpnn_direct_r64

  subroutine lp_lap3ddlpn_direct_r64(m,tx,n,sx,snx,sw,sigma,gd,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_lap3d_rule_r64),intent(in),optional :: rules(:)
    ! sigma_x: one value per target, taken off the density at that target, so
    ! gd is the gradient of D[sigma-sigma_x(j)] at target j, in the same pass.
    real(r64),intent(in),optional,contiguous :: sigma_x(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: gd_l(:,:),rx_l(:)
    real(r64),allocatable :: rho(:)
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
          call derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx,sigma_x=rx_l,gd=gd_l)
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
    call derivatives(m,tx,n,sx,sw,sigma,snx=snx,sigma_x=sigma_x,gd=gd)
  end subroutine

  subroutine lp_lap3dsdlpn_direct_r64(m,tx,n,sx,snx,sw,sigma,gs,gd,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: gs(3,m),gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_lap3d_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: gs_l(:,:),gd_l(:,:)
    real(r64),allocatable :: rho(:)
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
          allocate(gs_l(3,m_l),gd_l(3,m_l))
          call derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx,gs=gs_l,gd=gd_l)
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
    call derivatives(m,tx,n,sx,sw,sigma,snx=snx,gs=gs,gd=gd)
  end subroutine

  ! Matrix columns for paired nodes, one-based: the first nodd pairs (a,b) give K(:,a)+K(:,b) in columns 1:nodd and K(:,a)-K(:,b)
  ! in columns neven+1:neven+nodd, and the neven-nodd single nodes give K(:,a) in columns nodd+1:neven. Every column has the
  ! node's weight. DLPn and SLPn pack the three
  ! components of a target in consecutive rows, DLPnn its six.
  subroutine lp_lap3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(m*n)

    if(lp16_lap3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLP,1,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp_lap3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(m*n)

    if(lp16_lap3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLP,1,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp_lap3dslpn_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(3*m*n)

    if(lp16_lap3dslpn_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLPn,3,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp_lap3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(3*m*n)

    if(lp16_lap3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLPn,3,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp_lap3ddlpnn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp16_lap3ddlpnn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLPnn,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine paired_matrix(layer,nc,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    real(r64),intent(in),optional :: snx(3,n)
    real(r64),intent(out) :: K(nc,m,n)
    real(r64) :: a(6),b(6)
    integer(int64) :: i
    integer :: j

    do j=1,neven
      do i=1,m
        a=weighted(pair_a(j))
        K(:,i,j)=a(:nc)
        if(j>nodd)cycle
        b=weighted(pair_b(j))
        K(:,i,j)=a(:nc)+b(:nc)
        K(:,i,neven+j)=a(:nc)-b(:nc)
      end do
    end do
  contains
    function weighted(l) result(v)
      integer(c_int),intent(in) :: l
      real(r64) :: v(6),normal(3)
      normal=0
      if(present(snx))normal=snx(:,l)
      v=sw(l)*kernel(layer,tx(:,i)-sx(:,l),normal)
    end function
  end subroutine

  ! ---- Order 8: direct sums over the n nodes of one rule, with d=x_i-y_j and R=|d| ----

  ! ud(i) = sum_j (n_j.d)/(4 pi R^3) w_j sigma_j
  subroutine lp8_lap3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
    real(r64),intent(out) :: ud(m)

    if(lp8_lap3ddlp_direct(m,tx,n,sx,snx,sw,sigma,ud)==0)return
    call direct(DLP,1,m,tx,n,sx,sw,sigma,ud,snx)
  end subroutine

  ! us(i) = sum_j 1/(4 pi R) w_j sigma_j
  subroutine lp8_lap3dslp_direct_r64(m,tx,n,sx,sw,sigma,us)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
    real(r64),intent(out) :: us(m)

    if(lp8_lap3dslp_direct(m,tx,n,sx,sw,sigma,us)==0)return
    call direct(SLP,1,m,tx,n,sx,sw,sigma,us)
  end subroutine

  ! gs(:,i) = -sum_j d/(4 pi R^3) w_j sigma_j
  subroutine lp8_lap3dslpn_direct_r64(m,tx,n,sx,sw,sigma,gs)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
    real(r64),intent(out) :: gs(3,m)

    if(lp8_lap3dslpn_direct(m,tx,n,sx,sw,sigma,gs)==0)return
    call direct(SLPn,3,m,tx,n,sx,sw,sigma,gs)
  end subroutine

  ! gd(:,i) = sum_j (n_j - 3 (n_j.d) d/R^2)/(4 pi R^3) w_j sigma_j
  subroutine lp8_lap3ddlpn_direct_r64(m,tx,n,sx,snx,sw,sigma,gd)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
    real(r64),intent(out) :: gd(3,m)

    if(lp8_lap3ddlpn_direct(m,tx,n,sx,snx,sw,sigma,gd)==0)return
    call direct(DLPn,3,m,tx,n,sx,sw,sigma,gd,snx)
  end subroutine

  ! hd(:,i) = sum_j 3 ((n_j.d) (5 d d^T/R^2 - I) - d n_j^T - n_j d^T)/(4 pi R^5) w_j sigma_j, as xx, xy, xz, yy, yz, zz
  subroutine lp8_lap3ddlpnn_direct_r64(m,tx,n,sx,snx,sw,sigma,hd)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
    real(r64),intent(out) :: hd(6,m)

    if(lp8_lap3ddlpnn_direct(m,tx,n,sx,snx,sw,sigma,hd)==0)return
    call direct(DLPnn,6,m,tx,n,sx,sw,sigma,hd,snx)
  end subroutine

  ! The matrices of these sums for paired nodes, with the columns and rows of lp_lap3ddlp_paired_matrix_r64 and the next four.
  subroutine lp8_lap3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(m*n)

    if(lp8_lap3ddlp_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLP,1,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp8_lap3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(m*n)

    if(lp8_lap3dslp_paired_matrix(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLP,1,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp8_lap3dslpn_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(3*m*n)

    if(lp8_lap3dslpn_paired_matrix(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLPn,3,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp8_lap3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(3*m*n)

    if(lp8_lap3ddlpn_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLPn,3,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp8_lap3ddlpnn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp8_lap3ddlpnn_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLPnn,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  ! ---- Order 4: direct sums over the n nodes of one rule at the targets ids ----
  ! The nodes s_j are relative to origin, so d=x_i-origin-s_j. The weight, the density and 1/(4 pi) are in the charges q_j or in the
  ! normals n_j already, so the sums take 4 pi K. The columns of a result that are not in ids stay as they are.

  ! ud(i) = sum_j (n_j.d)/R^3. dipole(:,j) = [s_j,|s_j|^2,-n_j/2,-s_j.n_j] has two products ready for the tuned kernel.
  subroutine lp4_lap3ddlp_direct_r64(m,ids,tx,origin,n,dipole,ud)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),dipole(8,n)
    real(r64),intent(inout) :: ud(*)

    if(lp4_lap3ddlp_direct(m,ids,tx,origin,n,dipole,ud)==0)return
    call direct_at(DLP,1,m,ids,tx,origin,n,dipole(:3,:),ud,snx=-2*dipole(5:7,:))
  end subroutine

  ! us(i) = sum_j q_j/R, with monopole(:,j) = [s_j,|s_j|^2,q_j,unused].
  subroutine lp4_lap3dslp_direct_r64(m,ids,tx,origin,n,monopole,us)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),monopole(8,n)
    real(r64),intent(inout) :: us(*)

    if(lp4_lap3dslp_direct(m,ids,tx,origin,n,monopole,us)==0)return
    call direct_at(SLP,1,m,ids,tx,origin,n,monopole(:3,:),us,q=monopole(5,:))
  end subroutine

  ! gs(:,i) = -sum_j q_j d/R^3
  subroutine lp4_lap3dslpn_direct_r64(m,ids,tx,origin,n,sx,sq,gs)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),sq(n)
    real(r64),intent(inout) :: gs(3,*)

    if(lp4_lap3dslpn_direct(m,ids,tx,origin,n,sx,sq,gs)==0)return
    call direct_at(SLPn,3,m,ids,tx,origin,n,sx,gs,q=sq)
  end subroutine

  ! gd(:,i) = sum_j (n_j - 3 (n_j.d) d/R^2)/R^3
  subroutine lp4_lap3ddlpn_direct_r64(m,ids,tx,origin,n,sx,snx,gd)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
    real(r64),intent(inout) :: gd(3,*)

    if(lp4_lap3ddlpn_direct(m,ids,tx,origin,n,sx,snx,gd)==0)return
    call direct_at(DLPn,3,m,ids,tx,origin,n,sx,gd,snx=snx)
  end subroutine

  ! hd(:,i) = sum_j 3 ((n_j.d) (5 d d^T/R^2 - I) - d n_j^T - n_j d^T)/R^5, as xx, xy, xz, yy, yz, zz
  subroutine lp4_lap3ddlpnn_direct_r64(m,ids,tx,origin,n,sx,snx,hd)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
    real(r64),intent(inout) :: hd(6,*)

    if(lp4_lap3ddlpnn_direct(m,ids,tx,origin,n,sx,snx,hd)==0)return
    call direct_at(DLPnn,6,m,ids,tx,origin,n,sx,hd,snx=snx)
  end subroutine

  ! pot(:,i) = sum_j 4 pi K(x_i-origin-s_j) q_j for i in ids, with q=1 where the normals have the strengths.
  subroutine direct_at(layer,nc,m,ids,tx,origin,n,sx,pot,snx,q)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n)
    real(r64),intent(in),optional :: snx(3,n),q(n)
    real(r64),intent(inout) :: pot(nc,*)
    real(r64) :: weight(n),strength(n)
    integer(int64) :: i

    weight=4*pi
    strength=1
    if(present(q))strength=q
    do i=1,m
      call direct(layer,nc,1_int64,tx(:,ids(i))-origin,n,sx,weight,strength,pot(:,ids(i)),snx)
    end do
  end subroutine
end module
