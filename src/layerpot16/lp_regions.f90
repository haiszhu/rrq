! Shared input and interpolation for targets with preassigned L1-L4 regions.
module lp_regions_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_size_t
  use lp16_kernels_mod, only: lp16_interpolate136
  implicit none
  private
  public :: region_rows, interpolate

  type, public :: lp_rule_r64
    real(r64), allocatable :: sx(:,:), sw(:), p(:,:), snx(:,:)
  end type

  type, public :: region_batch
    integer(int64), allocatable :: rows(:)
  end type

  interface interpolate
    module procedure interpolate_real, interpolate_complex, interpolate_vector
  end interface
contains
  function region_rows(m,nodal_count,region,rules,need_normals) result(batches)
    integer(int64),intent(in) :: m,nodal_count
    integer,intent(in),optional :: region(:)
    type(lp_rule_r64),intent(in),optional :: rules(:)
    logical,intent(in) :: need_normals
    type(region_batch) :: batches(4)
    integer(int64) :: i,n
    integer :: l

    if(.not.present(region).or..not.present(rules))error stop 'layerpot: region and rules must be supplied together'
    if(size(region,kind=int64)/=m.or.size(rules)/=4)error stop 'layerpot: incompatible region or rule count'
    if(any(region<1.or.region>4))error stop 'layerpot: target region must be in 1:4'
    if(nodal_count==0)error stop 'layerpot: empty nodal density'

    do l=1,4
      if(.not.any(region==l))cycle
      associate(rule=>rules(l))
        if(.not.allocated(rule%sx).or..not.allocated(rule%sw).or..not.allocated(rule%p)) &
          error stop 'layerpot: missing quadrature data for a used region'
        n=size(rule%sw,kind=int64)
        if(n==0.or.size(rule%sx,1)/=3.or.size(rule%sx,2,kind=int64)/=n.or. &
           size(rule%p,1,kind=int64)/=n.or.size(rule%p,2,kind=int64)/=nodal_count) &
          error stop 'layerpot: incompatible region quadrature or interpolation shape'
        if(need_normals)then
          if(.not.allocated(rule%snx))error stop 'layerpot: missing source normals for a used region'
          if(size(rule%snx,1)/=3.or.size(rule%snx,2,kind=int64)/=n) &
            error stop 'layerpot: incompatible region normal shape'
        endif
        batches(l)%rows=pack([(i,i=1,m)],region==l)
      end associate
    enddo
  end function

  function interpolate_real(p,sigma) result(rho)
    real(r64),intent(in) :: p(:,:),sigma(:)
    real(r64),allocatable :: rho(:),correction(:)
    real(r64) :: term,total
    integer(int64) :: i,n,k

    n=size(p,1,kind=int64)
    allocate(rho(n))
    if(size(sigma,kind=int64)==136)then
      if(lp16_interpolate136(int(n,c_size_t),p,sigma,rho)==0)return
    endif
    allocate(correction(n))
    rho=0
    correction=0
    ! Compensate column sums to retain accuracy for cancelling densities.
    do k=1,size(sigma,kind=int64)
      do i=1,n
        term=p(i,k)*sigma(k)-correction(i)
        total=rho(i)+term
        correction(i)=(total-rho(i))-term
        rho(i)=total
      enddo
    enddo
  end function

  function interpolate_complex(p,sigma) result(rho)
    real(r64),intent(in) :: p(:,:)
    complex(r64),intent(in) :: sigma(:)
    complex(r64),allocatable :: rho(:)

    rho=cmplx(interpolate_real(p,real(sigma,r64)),interpolate_real(p,aimag(sigma)),r64)
  end function

  function interpolate_vector(p,sigma) result(rho)
    real(r64),intent(in) :: p(:,:),sigma(:,:)
    real(r64),allocatable :: rho(:,:)
    integer :: component

    allocate(rho(3,size(p,1,kind=int64)))
    do component=1,3
      rho(component,:)=interpolate_real(p,sigma(component,:))
    enddo
  end function
end module
