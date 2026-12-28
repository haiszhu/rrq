! Stokes layer potentials by quadrature, unit viscosity: u(x_i) = sum_j K(x_i-y_j) w_j sigma_j for targets x_i away from the
! nodes y_j, and the matrix K w itself for paired nodes. K is one of the four 3 by 3 kernels of function kernel below, for the
! velocity of the single and the double layer and their tractions along the target normals. The targets come with their nodes,
! or with a region 1:4 each, whose rule the density is first interpolated to (lp_regions.f90).
! Each routine first tries the platform's tuned kernel (orders/vr16.f90, vr8.f90 and vr4.f90). The plain sums are direct and
! paired_matrix, one code for the three orders.
module lp_sto3d_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use lp_regions_mod, only: lp_rule_r64, region_batch, region_rows, interpolate
  use lp16_kernels_mod, only: lp16_sto3d_backend_r64, lp16_sto3dn_backend_r64, lp16_sto3dslp_paired_matrix_r64, &
       lp16_sto3ddlp_paired_matrix_r64, lp16_sto3dslpn_paired_matrix_r64, lp16_sto3ddlpn_paired_matrix_r64
  use lp8_kernels_mod, only: lp8_sto3ddlp_direct, lp8_sto3dslp_direct, lp8_sto3dslpn_direct, lp8_sto3ddlpn_direct, &
       lp8_sto3ddlp_paired_matrix, lp8_sto3dslp_paired_matrix, lp8_sto3dslpn_paired_matrix, lp8_sto3ddlpn_paired_matrix
  use lp4_kernels_mod, only: lp4_sto3dslp_direct, lp4_sto3ddlp_direct, lp4_sto3dslpn_direct, lp4_sto3ddlpn_direct
  implicit none
  private
  public :: kernel                                           ! for the sum of all operators in layerpot.f90
  public :: lp_sto3dslp_direct_r64, lp_sto3ddlp_direct_r64, lp_sto3dsdlp_direct_r64, lp_sto3dslpn_direct_r64
  public :: lp_sto3ddlpn_direct_r64, lp_sto3dsdlpn_direct_r64, lp_sto3dslp_paired_matrix_r64
  public :: lp_sto3ddlp_paired_matrix_r64, lp_sto3dslpn_paired_matrix_r64, lp_sto3ddlpn_paired_matrix_r64

  ! Orders 8 and 4 sum the same kernels over their own shorter rules: their routines are at the end of this file. The arguments
  ! of order 8 are those of order 16, so a caller of order 8 names the order once, on its use line:
  !   use lp_sto3d_mod, only: lp_sto3ddlp_direct_r64 => lp8_sto3ddlp_direct_r64
  public :: lp8_sto3ddlp_direct_r64, lp8_sto3dslp_direct_r64, lp8_sto3dslpn_direct_r64, lp8_sto3ddlpn_direct_r64
  public :: lp8_sto3ddlp_paired_matrix_r64, lp8_sto3dslp_paired_matrix_r64, lp8_sto3dslpn_paired_matrix_r64
  public :: lp8_sto3ddlpn_paired_matrix_r64
  public :: lp4_sto3dslp_direct_r64, lp4_sto3ddlp_direct_r64, lp4_sto3dslpn_direct_r64, lp4_sto3ddlpn_direct_r64

  integer,parameter :: DLP=10, SLP=11, SLPn=12, DLPn=13
  real(r64),parameter :: pi=acos(-1._r64)
contains

  ! K f for the force or density f at d=x-y, with the source normal n, the target normal a, R=|d| and u=d/R. K is 0 at d=0.
  !   SLP    (f + (f.u) u)/(8 pi R)
  !   DLP    3 (n.u) (f.u) u/(4 pi R^2)
  !   SLPn   -3 (a.u) (f.u) u/(4 pi R^2), the traction of the SLP
  !   DLPn   (2 (n.f) a + 3 (a.u) (n.u) f + 3 (b.f) u + 3 (a.u) (f.u) n)/(4 pi R^3), the traction of the DLP,
  !          with b = ((a.n) - 10 (a.u) (n.u)) u + (n.u) a
  pure function kernel(layer,d,n,a,f) result(v)
    integer,intent(in) :: layer
    real(r64),intent(in) :: d(3),n(3),a(3),f(3)
    real(r64) :: v(3),u(3),r,s,au,nu,fu,bf

    v=0
    r=sqrt(dot_product(d,d))
    if(r<=1.e-150_r64)return
    s=1/r
    u=d*s
    fu=dot_product(f,u)
    select case(layer)
    case(SLP)
      v=(f+fu*u)*(s/(8*pi))
    case(DLP)
      v=(3*dot_product(n,u)*fu*s**2/(4*pi))*u
    case(SLPn)
      v=(-3*dot_product(a,u)*fu*s**2/(4*pi))*u
    case(DLPn)
      au=dot_product(a,u)
      nu=dot_product(n,u)
      bf=(dot_product(a,n)-10*au*nu)*fu+nu*dot_product(a,f)
      v=(2*dot_product(n,f)*a+3*au*nu*f+3*bf*u+3*au*fu*n)*(s**3/(4*pi))
    end select
  end function

  ! pot(:,i) = sum_j K(x_i-y_j) w_j (sigma_j-sigma_x(:,i)).
  subroutine direct(layer,m,tx,n,sx,sw,sigma,pot,snx,tnx,sigma_x)
    integer,intent(in) :: layer
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(3,n)
    real(r64),intent(out) :: pot(3,m)
    real(r64),intent(in),optional :: snx(3,n),tnx(3,m),sigma_x(3,m)
    real(r64) :: normal(3),a(3),shift(3),total(3)
    integer(int64) :: i,j

    normal=0
    a=0
    shift=0
    do i=1,m
      if(present(tnx))a=tnx(:,i)
      if(present(sigma_x))shift=sigma_x(:,i)
      total=0
      do j=1,n
        if(present(snx))normal=snx(:,j)
        total=total+sw(j)*kernel(layer,tx(:,i)-sx(:,j),normal,a,sigma(:,j)-shift)
      end do
      pot(:,i)=total
    end do
  end subroutine

  ! The velocity of the single and the double layer, either or both.
  subroutine evaluate(m,tx,n,sx,sw,sigma,snx,us,ud)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(3,n)
    real(r64),intent(in),optional :: snx(3,n)
    real(r64),intent(out),optional :: us(3,m),ud(3,m)

    if(lp16_sto3d_backend_r64(m,tx,n,sx,snx,sw,sigma,us,ud)==0)return
    if(present(us))call direct(SLP,m,tx,n,sx,sw,sigma,us)
    if(present(ud))call direct(DLP,m,tx,n,sx,sw,sigma,ud,snx)
  end subroutine

  ! Their tractions. The double layer's takes sigma_x(:,i) off the density at target i.
  subroutine tractions(m,tx,tnx,n,sx,sw,sigma,snx,sigma_x,us,ud)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n),sigma(3,n)
    real(r64),intent(in),optional :: snx(3,n),sigma_x(3,m)
    real(r64),intent(out),optional :: us(3,m),ud(3,m)

    if(lp16_sto3dn_backend_r64(m,tx,tnx,n,sx,snx,sw,sigma,sigma_x,us,ud)==0)return
    if(present(us))call direct(SLPn,m,tx,n,sx,sw,sigma,us,tnx=tnx)
    if(present(ud))call direct(DLPn,m,tx,n,sx,sw,sigma,ud,snx,tnx,sigma_x)
  end subroutine

  subroutine lp_sto3dslp_direct_r64(m,tx,n,sx,sw,sigma,us,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out) :: us(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: us_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'layerpot: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(us_l(3,m_l))
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,us=us_l)
          us(:,batch%rows)=us_l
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

  subroutine lp_sto3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: ud(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: ud_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'layerpot: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(ud_l(3,m_l))
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx,ud=ud_l)
          ud(:,batch%rows)=ud_l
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

  subroutine lp_sto3dsdlp_direct_r64(m,tx,n,sx,snx,sw,sigma,us,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: us(3,m),ud(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: us_l(:,:),ud_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'layerpot: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(us_l(3,m_l),ud_l(3,m_l))
          call evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx,us=us_l,ud=ud_l)
          us(:,batch%rows)=us_l
          ud(:,batch%rows)=ud_l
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

! Sn/Dn are target-normal tractions; Dn uses the positive D velocity convention.
  subroutine lp_sto3dslpn_direct_r64(m,tx,tnx,n,sx,sw,sigma,usn,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out) :: usn(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: usn_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'layerpot: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(usn_l(3,m_l))
          call tractions(m_l,tx(:,batch%rows),tnx(:,batch%rows),n_l,rule%sx,rule%sw,rho,us=usn_l)
          usn(:,batch%rows)=usn_l
          deallocate(usn_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      usn=0
      return
    endif
    if(.not.present(sx).or..not.present(sw)) &
      error stop 'layerpot: missing resolved quadrature data'
    call tractions(m,tx,tnx,n,sx,sw,sigma,us=usn)
  end subroutine

  subroutine lp_sto3ddlpn_direct_r64(m,tx,tnx,n,sx,snx,sw,sigma,udn,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: udn(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    ! sigma_x: one vector per target, taken off the density at that target, so
    ! udn is the traction of D[sigma-sigma_x(:,j)] at target j, in the same pass.
    real(r64),intent(in),optional,contiguous :: sigma_x(:,:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: udn_l(:,:),rx_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(sigma_x))then
      if(size(sigma_x,1)/=3.or.size(sigma_x,2,kind=int64)<m)error stop 'layerpot: sigma_x needs one vector per target'
    endif
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'layerpot: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(udn_l(3,m_l))
          if(present(sigma_x))rx_l=sigma_x(:,batch%rows)
          call tractions(m_l,tx(:,batch%rows),tnx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx, &
               sigma_x=rx_l,ud=udn_l)
          udn(:,batch%rows)=udn_l
          deallocate(udn_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      udn=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'layerpot: missing resolved quadrature data'
    call tractions(m,tx,tnx,n,sx,sw,sigma,snx=snx,sigma_x=sigma_x,ud=udn)
  end subroutine

  subroutine lp_sto3dsdlpn_direct_r64(m,tx,tnx,n,sx,snx,sw,sigma,usn,udn,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous :: snx(:,:)
    real(r64),intent(out) :: usn(3,m),udn(3,m)
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable :: usn_l(:,:),udn_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'layerpot: negative count'
    if(present(n))then
      if(n<0)error stop 'layerpot: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'layerpot: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(usn_l(3,m_l),udn_l(3,m_l))
          call tractions(m_l,tx(:,batch%rows),tnx(:,batch%rows),n_l,rule%sx,rule%sw,rho,snx=rule%snx,us=usn_l,ud=udn_l)
          usn(:,batch%rows)=usn_l
          udn(:,batch%rows)=udn_l
          deallocate(usn_l,udn_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'layerpot: missing source count'
    if(n==0)then
      usn=0
      udn=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'layerpot: missing resolved quadrature data'
    call tractions(m,tx,tnx,n,sx,sw,sigma,snx=snx,us=usn,ud=udn)
  end subroutine

  ! Matrix columns for paired nodes, one-based: the first nodd pairs (a,b) give K(:,a)+K(:,b) in columns 1:nodd and K(:,a)-K(:,b)
  ! in columns neven+1:neven+nodd, and the neven-nodd single nodes give K(:,a) in columns nodd+1:neven. Every column has the
  ! node's weight. The symmetric tensors
  ! give six rows per target, xx, xy, xz, yy, yz, zz, and DLPn all nine by columns.
  subroutine lp_sto3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp16_sto3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLP,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp_sto3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp16_sto3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLP,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp_sto3dslpn_paired_matrix_r64(m,tx,tnx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp16_sto3dslpn_paired_matrix_r64(m,tx,tnx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLPn,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,tnx=tnx)
  end subroutine

  subroutine lp_sto3ddlpn_paired_matrix_r64(m,tx,tnx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(9*m*n)

    if(lp16_sto3ddlpn_paired_matrix_r64(m,tx,tnx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLPn,9,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx,tnx=tnx)
  end subroutine

  subroutine paired_matrix(layer,nc,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx,tnx)
    integer,intent(in) :: layer,nc
    integer(int64),intent(in) :: m,n
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    real(r64),intent(in),optional :: snx(3,n),tnx(3,m)
    real(r64),intent(out) :: K(nc,m,n)
    real(r64) :: a(nc),b(nc)
    integer(int64) :: i
    integer :: j

    do j=1,neven
      do i=1,m
        a=weighted(pair_a(j))
        K(:,i,j)=a
        if(j>nodd)cycle
        b=weighted(pair_b(j))
        K(:,i,j)=a+b
        K(:,i,neven+j)=a-b
      end do
    end do
  contains
    function weighted(l) result(v)
      integer(c_int),intent(in) :: l
      real(r64),parameter :: eye(3,3)=reshape([1._r64,0._r64,0._r64,0._r64,1._r64,0._r64,0._r64,0._r64,1._r64],[3,3])
      real(r64) :: v(nc),normal(3),a(3),t(3,3)
      integer :: q
      normal=0
      a=0
      if(present(snx))normal=snx(:,l)
      if(present(tnx))a=tnx(:,i)
      do q=1,3
        t(:,q)=sw(l)*kernel(layer,tx(:,i)-sx(:,l),normal,a,eye(:,q))
      end do
      if(nc==9)then
        v=reshape(t,[9])
      else
        v=[t(1,1),t(1,2),t(1,3),t(2,2),t(2,3),t(3,3)]
      end if
    end function
  end subroutine

  ! ---- Order 8: direct sums over the n nodes of one rule, with d=x_i-y_j, R=|d| and the target normal a_i ----

  ! ud(:,i) = sum_j 3 (n_j.d) (sigma_j.d) d/(4 pi R^5) w_j
  subroutine lp8_sto3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(3,n)
    real(r64),intent(out) :: ud(3,m)

    if(lp8_sto3ddlp_direct(m,tx,n,sx,snx,sw,sigma,ud)==0)return
    call direct(DLP,m,tx,n,sx,sw,sigma,ud,snx)
  end subroutine

  ! us(:,i) = sum_j (sigma_j + (sigma_j.d) d/R^2)/(8 pi R) w_j
  subroutine lp8_sto3dslp_direct_r64(m,tx,n,sx,sw,sigma,us)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(3,n)
    real(r64),intent(out) :: us(3,m)

    if(lp8_sto3dslp_direct(m,tx,n,sx,sw,sigma,us)==0)return
    call direct(SLP,m,tx,n,sx,sw,sigma,us)
  end subroutine

  ! usn(:,i) = -sum_j 3 (a_i.d) (sigma_j.d) d/(4 pi R^5) w_j
  subroutine lp8_sto3dslpn_direct_r64(m,tx,tnx,n,sx,sw,sigma,usn)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n),sigma(3,n)
    real(r64),intent(out) :: usn(3,m)

    if(lp8_sto3dslpn_direct(m,tx,tnx,n,sx,sw,sigma,usn)==0)return
    call direct(SLPn,m,tx,n,sx,sw,sigma,usn,tnx=tnx)
  end subroutine

  ! udn(:,i) = sum_j K sigma_j w_j with the DLPn of function kernel, the traction of the DLP along a_i
  subroutine lp8_sto3ddlpn_direct_r64(m,tx,tnx,n,sx,snx,sw,sigma,udn)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),snx(3,n),sw(n),sigma(3,n)
    real(r64),intent(out) :: udn(3,m)

    if(lp8_sto3ddlpn_direct(m,tx,tnx,n,sx,snx,sw,sigma,udn)==0)return
    call direct(DLPn,m,tx,n,sx,sw,sigma,udn,snx,tnx)
  end subroutine

  ! The matrices of these sums for paired nodes, with the columns and rows of lp_sto3dslp_paired_matrix_r64 and the next three.
  subroutine lp8_sto3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp8_sto3ddlp_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLP,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx)
  end subroutine

  subroutine lp8_sto3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp8_sto3dslp_paired_matrix(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLP,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
  end subroutine

  subroutine lp8_sto3dslpn_paired_matrix_r64(m,tx,tnx,n,sx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(6*m*n)

    if(lp8_sto3dslpn_paired_matrix(m,tx,tnx,n,sx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(SLPn,6,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,tnx=tnx)
  end subroutine

  subroutine lp8_sto3ddlpn_paired_matrix_r64(m,tx,tnx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)
    integer(int64),intent(in) :: m,n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),snx(3,n),sw(n)
    integer(c_int),intent(in) :: neven,nodd,pair_a(neven),pair_b(neven)
    real(r64),intent(out) :: K(9*m*n)

    if(lp8_sto3ddlpn_paired_matrix(m,tx,tnx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K)==0)return
    call paired_matrix(DLPn,9,m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K,snx=snx,tnx=tnx)
  end subroutine

  ! ---- Order 4: direct sums over the n nodes of one rule at the targets ids ----
  ! The nodes s_j are relative to origin, so d=x_i-origin-s_j. The weight and the kernel's constant are in the forces f_j or in the
  ! normals n_j already, so the sums take K over that constant. The columns of u that are not in ids stay as they are.

  ! u(:,i) = sum_j (f_j + (f_j.d) d/R^2)/R, where f_j has the weight over 8 pi.
  subroutine lp4_sto3dslp_direct_r64(m,ids,tx,origin,n,sx,f,u)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),f(3,n)
    real(r64),intent(inout) :: u(3,*)

    if(lp4_sto3dslp_direct(m,ids,tx,origin,n,sx,f,u)==0)return
    call direct_at(SLP,1/(8*pi),m,ids,tx,origin,n,sx,f,u)
  end subroutine

  ! u(:,i) = sum_j (n_j.d) (f_j.d) d/R^5, where n_j has the weight times 3/(4 pi).
  subroutine lp4_sto3ddlp_direct_r64(m,ids,tx,origin,n,sx,snx,f,u)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n),f(3,n)
    real(r64),intent(inout) :: u(3,*)

    if(lp4_sto3ddlp_direct(m,ids,tx,origin,n,sx,snx,f,u)==0)return
    call direct_at(DLP,3/(4*pi),m,ids,tx,origin,n,sx,f,u,snx=snx)
  end subroutine

  ! u(:,i) = sum_j (a_i.d) (f_j.d) d/R^5, where f_j has the weight times -3/(4 pi).
  subroutine lp4_sto3dslpn_direct_r64(m,ids,tx,tnx,origin,n,sx,f,u)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),tnx(3,*),origin(3),sx(3,n),f(3,n)
    real(r64),intent(inout) :: u(3,*)

    if(lp4_sto3dslpn_direct(m,ids,tx,tnx,origin,n,sx,f,u)==0)return
    call direct_at(SLPn,-3/(4*pi),m,ids,tx,origin,n,sx,f,u,tnx=tnx)
  end subroutine

  ! u(:,i) = sum_j K f_j (4 pi/3) with the DLPn of function kernel, where n_j has the weight times 3/(4 pi).
  subroutine lp4_sto3ddlpn_direct_r64(m,ids,tx,tnx,origin,n,sx,snx,f,u)
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: tx(3,*),tnx(3,*),origin(3),sx(3,n),snx(3,n),f(3,n)
    real(r64),intent(inout) :: u(3,*)

    if(lp4_sto3ddlpn_direct(m,ids,tx,tnx,origin,n,sx,snx,f,u)==0)return
    call direct_at(DLPn,3/(4*pi),m,ids,tx,origin,n,sx,f,u,snx=snx,tnx=tnx)
  end subroutine

  ! u(:,i) = sum_j K(x_i-origin-s_j) f_j/constant for i in ids.
  subroutine direct_at(layer,constant,m,ids,tx,origin,n,sx,f,u,snx,tnx)
    integer,intent(in) :: layer
    integer(int64),intent(in) :: m,n,ids(m)
    real(r64),intent(in) :: constant,tx(3,*),origin(3),sx(3,n),f(3,n)
    real(r64),intent(in),optional :: snx(3,n),tnx(3,*)
    real(r64),intent(inout) :: u(3,*)
    real(r64) :: weight(n),a(3)
    integer(int64) :: i

    weight=1/constant
    a=0
    do i=1,m
      if(present(tnx))a=tnx(:,ids(i))
      call direct(layer,1_int64,tx(:,ids(i))-origin,n,sx,weight,f,u(:,ids(i)),snx,a)
    end do
  end subroutine
end module
