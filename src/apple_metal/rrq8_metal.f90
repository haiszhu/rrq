! Order 8 of the local Laplace, Helmholtz and Stokes DLP, SLP, SLPn and DLPn on
! the Apple GPU in FP32. See rrq8_metal.h for the array extents and rrq8_tables.f90 for the
! tables.
module rrq8_metal
  use iso_c_binding, only: c_int, c_long_long, c_float, c_double, c_float_complex, c_double_complex, c_ptr, c_null_ptr, &
      c_char, c_associated, c_f_pointer
  implicit none
  private
  public :: rrq8_metal_sources, rrq8_metal_tables, rrq8_metal_targets
  public :: rrq8_metal_create_r32, rrq8_metal_apply_r32, rrq8_metal_apply_c32, rrq8_metal_destroy
  public :: rrq8_metal_pairs, rrq8_metal_root_failures, rrq8_metal_last_error, rrq8_metal_error
  public :: RRQ8_DLP, RRQ8_SLP, RRQ8_SLPN, RRQ8_DLPN
  public :: RRQ8_HELM_DLP, RRQ8_HELM_SLP, RRQ8_HELM_SLPN, RRQ8_HELM_DLPN
  public :: RRQ8_STO_DLP, RRQ8_STO_SLP, RRQ8_STO_SLPN, RRQ8_STO_DLPN

  ! The layer of a plan.
  integer(c_int), parameter :: RRQ8_DLP=0, RRQ8_SLP=1, RRQ8_SLPN=2, RRQ8_DLPN=3
  integer(c_int), parameter :: RRQ8_HELM_DLP=4, RRQ8_HELM_SLP=5, RRQ8_HELM_SLPN=6, RRQ8_HELM_DLPN=7
  integer(c_int), parameter :: RRQ8_STO_DLP=8, RRQ8_STO_SLP=9, RRQ8_STO_SLPN=10, RRQ8_STO_DLPN=11

  ! Use c_loc on contiguous real(c_double) arrays with TARGET. Keep them alive
  ! until create returns.
  type, bind(C) :: rrq8_metal_sources
    integer(c_int) :: patches=0
    type(c_ptr) :: sx=c_null_ptr, snx=c_null_ptr, sw=c_null_ptr
    type(c_ptr) :: vertices=c_null_ptr, sxbd=c_null_ptr, dsxbd=c_null_ptr
    type(c_ptr) :: ball=c_null_ptr            ! (4,P) center and r2, null for 2.5 sqrt(area)
    real(c_double) :: margin=0                ! 0 for 1
    complex(c_double_complex) :: zk=0         ! the Helmholtz wavenumber
  end type
  type, bind(C) :: rrq8_metal_tables
    type(c_ptr) :: mid_interp=c_null_ptr, mid_weights=c_null_ptr
    type(c_ptr) :: gl=c_null_ptr, wgl=c_null_ptr, leg=c_null_ptr
    type(c_ptr) :: koorn_v=c_null_ptr, koorn_u=c_null_ptr
    type(c_ptr) :: koorn_du=c_null_ptr, koorn_dv=c_null_ptr, edge_interp=c_null_ptr
  end type
  type, bind(C) :: rrq8_metal_targets
    integer(c_int) :: targets=0
    type(c_ptr) :: xyz=c_null_ptr
    type(c_ptr) :: self0=c_null_ptr, nself=c_null_ptr ! zero-based
    type(c_ptr) :: normals=c_null_ptr         ! (3,N) for the Stokes tractions
  end type

  interface
    integer(c_int) function rrq8_metal_create_r32(plan,sources,tables,targets,layer) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq8_metal_sources), intent(in) :: sources
      type(rrq8_metal_tables), intent(in) :: tables
      type(rrq8_metal_targets), intent(in) :: targets
      integer(c_int), value :: layer
    end function
    ! sigma(36,P) and u(N), or u(3,N) for SLPn and DLPn. Stokes has sigma(3,36,P)
    ! and u(3,N).
    integer(c_int) function rrq8_metal_apply_r32(plan,sigma,u) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_float), intent(in) :: sigma(*)
      real(c_float), intent(out) :: u(*)
    end function
    ! The same for Helmholtz.
    integer(c_int) function rrq8_metal_apply_c32(plan,sigma,u) bind(C)
      import
      type(c_ptr), value :: plan
      complex(c_float_complex), intent(in) :: sigma(*)
      complex(c_float_complex), intent(out) :: u(*)
    end function
    subroutine rrq8_metal_pairs(plan,pairs) bind(C)
      import
      type(c_ptr), value :: plan
      integer(c_long_long), intent(out) :: pairs(8)
    end subroutine
    integer(c_int) function rrq8_metal_root_failures(plan) bind(C)
      import
      type(c_ptr), value :: plan
    end function
    type(c_ptr) function rrq8_metal_last_error() bind(C)
      import
    end function
    subroutine rrq8_metal_destroy(plan) bind(C)
      import
      type(c_ptr), value :: plan
    end subroutine
  end interface

contains
  ! The message of the last failure on this thread.
  function rrq8_metal_error() result(message)
    character(:), allocatable :: message
    character(kind=c_char), pointer :: text(:)
    type(c_ptr) :: p
    integer :: n
    message=''
    p=rrq8_metal_last_error()
    if(.not.c_associated(p))return
    call c_f_pointer(p,text,[256])
    do n=1,256
      if(text(n)==char(0))exit
      message=message//text(n)
    end do
  end function
end module
