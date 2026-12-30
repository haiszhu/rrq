! Order 8 of the local Laplace, Helmholtz and Stokes DLP, SLP, SLPn and DLPn on
! the Apple GPU in FP32. See rrq8_metal.h for the array extents and rrq8_tables.f90 for the
! tables.
module rrq8_metal
  use iso_c_binding, only: c_int, c_int64_t, c_long_long, c_float, c_double, c_float_complex, c_double_complex, c_ptr, c_null_ptr
  implicit none
  private
  public :: rrq8_metal_sources, rrq8_metal_tables, rrq8_metal_targets
  public :: rrq8_metal_create_r32, rrq8_metal_apply_r32, rrq8_metal_apply_c32, rrq8_metal_destroy
  public :: rrq8_metal_copy_in_r32, rrq8_metal_copy_out_r32, rrq8_metal_close_r32
  public :: rrq8_metal_pairs, rrq8_metal_root_failures, rrq8_metal_last_error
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
    type(c_ptr) :: rts=c_null_ptr, rps=c_null_ptr ! order 4 alone
  end type
  type, bind(C) :: rrq8_metal_tables
    type(c_ptr) :: mid_interp=c_null_ptr, mid_weights=c_null_ptr
    type(c_ptr) :: gl=c_null_ptr, wgl=c_null_ptr, leg=c_null_ptr
    type(c_ptr) :: koorn_v=c_null_ptr, koorn_u=c_null_ptr
    type(c_ptr) :: koorn_du=c_null_ptr, koorn_dv=c_null_ptr, edge_interp=c_null_ptr
    type(c_ptr) :: first=c_null_ptr, last=c_null_ptr, shift=c_null_ptr, rho_off=c_null_ptr, rho=c_null_ptr ! from here on order 4 alone
    type(c_ptr) :: hermite=c_null_ptr, foci=c_null_ptr, curvature=c_null_ptr, cubic=c_null_ptr
    type(c_ptr) :: gl4=c_null_ptr, hermite8=c_null_ptr, panel=c_null_ptr, wparam=c_null_ptr, weights=c_null_ptr
    type(c_ptr) :: harmonic_value=c_null_ptr, harmonic_index=c_null_ptr
    integer(c_int) :: rows=0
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
    ! For the steps one by one. An array on the device is its address.
    integer(c_int) function rrq8_metal_copy_in_r32(sources,tables,local_start,m,tx,tnx,self,hself,nin,sigma,address) bind(C)
      import
      type(rrq8_metal_sources), intent(in) :: sources
      type(rrq8_metal_tables), intent(in) :: tables
      integer(c_int64_t), intent(in) :: local_start(*)
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(*),tnx(*),sigma(*)
      type(*), intent(in) :: self(*),hself(*)                 ! default logicals
      integer(c_int), value :: nin
      integer(c_int64_t), intent(out) :: address(7)
    end function
    integer(c_int) function rrq8_metal_copy_out_r32(u,m,ids,nout,nt,pot) bind(C)
      import
      type(*), intent(in) :: u(*)
      integer(c_int64_t), value :: m
      integer(c_int), intent(in) :: ids(*)
      integer(c_int), value :: nout,nt
      real(c_double), intent(inout) :: pot(*)
    end function
    ! Step 8, of what steps 7 and 4 left, uc and back: added to pot.
    integer(c_int) function rrq8_metal_close_r32(ikernel,tables,nv,m,local_start,group,frame,uc,back,pot) bind(C)
      import
      integer(c_int), intent(in) :: ikernel,nv
      type(c_ptr), value :: tables
      integer(c_int64_t), intent(in) :: m
      type(*), intent(in) :: local_start(*),group(*),frame(*),uc(*),back(*)
      type(*), intent(inout) :: pot(*)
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
end module
