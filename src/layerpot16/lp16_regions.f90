! Shared input and interpolation for targets with preassigned L1-L4 regions.
module lp16_regions_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int, c_size_t, c_double
  implicit none
  private
  public :: region_rows, interpolate

  type, public :: lp16_rule_r64
    real(r64), allocatable :: sx(:,:), sw(:), p(:,:), snx(:,:)
  end type

  type, public :: region_batch
    integer(int64), allocatable :: rows(:)
    logical :: use_sme = .false.
  end type

  interface
    function sme_available() bind(C,name='lp16_gemv136_sme_available') result(ok)
      import :: c_int
      integer(c_int) :: ok
    end function
    subroutine sme(n,p,sigma,rho) bind(C,name='lp16_gemv136_sme')
      import :: c_size_t, c_double
      integer(c_size_t),value :: n
      real(c_double),intent(in) :: p(*),sigma(*)
      real(c_double),intent(out) :: rho(*)
    end subroutine
#ifdef LP16_LINUX_X86
    function x86_avx2_enabled() bind(C,name='lp16_x86_avx2_enabled') result(ok)
      import c_int
      integer(c_int) :: ok
    end function
    subroutine interpolate136_avx2(n,p,sigma,rho) bind(C,name='lp16_interpolate136_avx2')
      import c_size_t, c_double
#else
    subroutine neon(n,p,sigma,rho) bind(C,name='lp16_gemv136_neon')
      import :: c_size_t, c_double
#endif
      integer(c_size_t),value :: n
      real(c_double),intent(in) :: p(*),sigma(*)
      real(c_double),intent(out) :: rho(*)
    end subroutine
  end interface

  interface interpolate
    module procedure interpolate_real, interpolate_complex, interpolate_vector
  end interface
contains
  function region_rows(m,nodal_count,region,rules,need_normals) result(batches)
    integer(int64),intent(in) :: m,nodal_count
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional :: rules(:)
    logical,intent(in) :: need_normals
    type(region_batch) :: batches(4)
    integer(int64) :: i,n
    integer :: l
    logical :: use_sme

    if(.not.present(region).or..not.present(rules))error stop 'lp16: region and rules must be supplied together'
    if(size(region,kind=int64)/=m.or.size(rules)/=4)error stop 'lp16: incompatible region or rule count'
    if(any(region<1.or.region>4))error stop 'lp16: target region must be in 1:4'
    if(nodal_count==0)error stop 'lp16: empty nodal density'

    use_sme=.false.
    if(nodal_count==136)use_sme=sme_available()/=0
    do l=1,4
      if(.not.any(region==l))cycle
      associate(rule=>rules(l))
        if(.not.allocated(rule%sx).or..not.allocated(rule%sw).or..not.allocated(rule%p)) &
          error stop 'lp16: missing quadrature data for a used region'
        n=size(rule%sw,kind=int64)
        if(n==0.or.size(rule%sx,1)/=3.or.size(rule%sx,2,kind=int64)/=n.or. &
           size(rule%p,1,kind=int64)/=n.or.size(rule%p,2,kind=int64)/=nodal_count) &
          error stop 'lp16: incompatible region quadrature or interpolation shape'
        if(need_normals)then
          if(.not.allocated(rule%snx))error stop 'lp16: missing source normals for a used region'
          if(size(rule%snx,1)/=3.or.size(rule%snx,2,kind=int64)/=n) &
            error stop 'lp16: incompatible region normal shape'
        endif
        batches(l)%rows=pack([(i,i=1,m)],region==l)
        batches(l)%use_sme=use_sme
      end associate
    enddo
  end function

  function interpolate_real(p,sigma,use_sme) result(rho)
    real(r64),intent(in) :: p(:,:),sigma(:)
    logical,intent(in) :: use_sme
    real(r64),allocatable :: rho(:),correction(:)
    real(r64) :: term,total
    integer(int64) :: i,n,k

    n=size(p,1,kind=int64)
    allocate(rho(n))
#ifndef LP16_LINUX_X86
    if(use_sme)then
      call sme(int(n,c_size_t),p,sigma,rho)
      return
    endif
#endif
#ifdef LP16_LINUX_X86
    if(size(sigma,kind=int64)==136)then
      if(x86_avx2_enabled()/=0)then
        call interpolate136_avx2(int(n,c_size_t),p,sigma,rho)
        return
      endif
    endif
#else
    ! Without SME the 136-node product runs on NEON, with the same bits.
    if(size(sigma,kind=int64)==136)then
      call neon(int(n,c_size_t),p,sigma,rho)
      return
    endif
#endif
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

  function interpolate_complex(p,sigma,use_sme) result(rho)
    real(r64),intent(in) :: p(:,:)
    complex(r64),intent(in) :: sigma(:)
    logical,intent(in) :: use_sme
    complex(r64),allocatable :: rho(:)

    rho=cmplx(interpolate_real(p,real(sigma,r64),use_sme),interpolate_real(p,aimag(sigma),use_sme),r64)
  end function

  function interpolate_vector(p,sigma,use_sme) result(rho)
    real(r64),intent(in) :: p(:,:),sigma(:,:)
    logical,intent(in) :: use_sme
    real(r64),allocatable :: rho(:,:)
    integer :: component

    allocate(rho(3,size(p,1,kind=int64)))
    do component=1,3
      rho(component,:)=interpolate_real(p,sigma(component,:),use_sme)
    enddo
  end function
end module
