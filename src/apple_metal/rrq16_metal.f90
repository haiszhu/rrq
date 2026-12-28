! Apple Metal backend for the local scalar Laplace and Helmholtz DLP, SLP, SLPn
! and DLPn and the local Stokes layers. See rrq16_metal.h for the column-major array extents and the orientation of sampled edges.
module rrq16_metal
  use iso_c_binding, only: c_int, c_int64_t, c_float, c_double, c_double_complex, c_ptr, c_null_ptr
  implicit none
  private
  public :: rrq16_geometry
  public :: rrq16_metal_sources, rrq16_metal_vr_sources, rrq16_metal_targets
  public :: rrq16_metal_create_local_r64, rrq16_metal_create_local_r32
  public :: rrq16_metal_create_vr_r64, rrq16_metal_create_vr_r32
  public :: rrq16_metal_create_local_slp_r64, rrq16_metal_create_local_slp_r32
  public :: rrq16_metal_create_vr_slp_r64, rrq16_metal_create_vr_slp_r32
  public :: rrq16_metal_create_local_slpn_r64, rrq16_metal_create_local_slpn_r32
  public :: rrq16_metal_create_vr_slpn_r64, rrq16_metal_create_vr_slpn_r32
  public :: rrq16_metal_create_local_dlpn_r64, rrq16_metal_create_local_dlpn_r32
  public :: rrq16_metal_create_vr_dlpn_r64, rrq16_metal_create_vr_dlpn_r32
  public :: rrq16_metal_create_local_stokes_r64, rrq16_metal_create_local_stokes_r32
  public :: rrq16_metal_create_vr_stokes_r64, rrq16_metal_create_vr_stokes_r32
  public :: RRQ16_STOKES_SLP, RRQ16_STOKES_DLP, RRQ16_STOKES_SLPN, RRQ16_STOKES_DLPN
  public :: rrq16_metal_create_local_helmholtz_r64, rrq16_metal_create_vr_helmholtz_r64
  public :: RRQ16_HELMHOLTZ_DLP, RRQ16_HELMHOLTZ_SLP, RRQ16_HELMHOLTZ_SLPN, RRQ16_HELMHOLTZ_DLPN
  public :: rrq16_metal_create_r64, rrq16_metal_apply_r64, rrq16_metal_apply_pairs_r64
  public :: rrq16_metal_create_r32, rrq16_metal_apply_r32, rrq16_metal_apply_pairs_r32
  public :: rrq16_metal_tables, rrq16_metal_copy_in_r64, rrq16_metal_density_r64, rrq16_metal_close_r64
  public :: rrq16_metal_destroy, rrq16_metal_last_error, rrq16_metal_fallback_edges

  ! The fields of a Stokes plan's mask.
  integer(c_int), parameter :: RRQ16_STOKES_SLP=1, RRQ16_STOKES_DLP=2, RRQ16_STOKES_SLPN=4, &
      RRQ16_STOKES_DLPN=8
  ! The layer of a Helmholtz plan.
  integer(c_int), parameter :: RRQ16_HELMHOLTZ_DLP=0, RRQ16_HELMHOLTZ_SLP=1, RRQ16_HELMHOLTZ_SLPN=2, &
      RRQ16_HELMHOLTZ_DLPN=3

  ! Use c_loc on contiguous host arrays with TARGET. Keep them alive until
  ! create returns. All geometric data are real(c_double), for the FP32 plan
  ! too.
  type, bind(C) :: rrq16_geometry
    integer(c_int) :: patches=0, targets=0, order=0, mid_nodes(4)=0
    type(c_ptr) :: mid_counts=c_null_ptr, mid_ids=c_null_ptr, offsets=c_null_ptr
    type(c_ptr) :: close_ids=c_null_ptr, self=c_null_ptr, targets_xyz=c_null_ptr
    type(c_ptr) :: mid_sx=c_null_ptr, mid_snx=c_null_ptr, mid_sw=c_null_ptr, mid_interp=c_null_ptr
    type(c_ptr) :: sx=c_null_ptr, snx=c_null_ptr, sw=c_null_ptr
    type(c_ptr) :: vertices=c_null_ptr, sxbd=c_null_ptr, dsxbd=c_null_ptr
    type(c_ptr) :: wparam=c_null_ptr, interp=c_null_ptr, gl=c_null_ptr, wgl=c_null_ptr
    type(c_ptr) :: leg=c_null_ptr, hi=c_null_ptr, lo=c_null_ptr
    integer(c_int) :: edge_nodes=0            ! samples per edge: n, or 29n (also 0)
  end type

  ! The tables of the steps, the same for all patches: rrq16_metal_tables of patchgeom16's launch.h.
  type, bind(C) :: rrq16_metal_tables
    integer(c_int) :: nodes(4)=0, groups(4)=0
    type(c_ptr) :: offsets=c_null_ptr, types=c_null_ptr, interp=c_null_ptr, weights=c_null_ptr
    type(c_ptr) :: gl=c_null_ptr, wgl=c_null_ptr, leg=c_null_ptr, wparam=c_null_ptr, refine=c_null_ptr
    type(c_ptr) :: koorn_v=c_null_ptr, koorn_u=c_null_ptr
  end type

  ! The sources and targets of rrq16_cuda in src/linux_cuda, field for field.
  type, bind(C) :: rrq16_metal_sources
    integer(c_int) :: patches=0, order=0, mid_nodes(4)=0, mid_groups(4)=0
    type(c_ptr) :: mid_offsets=c_null_ptr, mid_types=c_null_ptr
    type(c_ptr) :: sx=c_null_ptr, snx=c_null_ptr, sw=c_null_ptr
    type(c_ptr) :: vertices=c_null_ptr, sxbd=c_null_ptr, dsxbd=c_null_ptr
    type(c_ptr) :: mid_sx=c_null_ptr, mid_snx=c_null_ptr, mid_sw=c_null_ptr, mid_interp=c_null_ptr
    type(c_ptr) :: wparam=c_null_ptr, interp=c_null_ptr, gl=c_null_ptr, wgl=c_null_ptr
    type(c_ptr) :: leg=c_null_ptr, hi=c_null_ptr, lo=c_null_ptr
    type(c_ptr) :: ball=c_null_ptr            ! (4,P) center and r2, null for 1.75 sqrt(area)
    integer(c_int) :: edge_nodes=0            ! samples per edge: n, or 29n (also 0)
  end type
  ! Keep base%mid_interp and exact edges. Leave the three mapped mid
  ! pointers null. The shared weights are in reference triangle coordinates.
  type, bind(C) :: rrq16_metal_vr_sources
    type(rrq16_metal_sources) :: base
    type(c_ptr) :: du=c_null_ptr, dv=c_null_ptr, mid_weights=c_null_ptr
  end type
  type, bind(C) :: rrq16_metal_targets
    integer(c_int) :: targets=0
    type(c_ptr) :: xyz=c_null_ptr, self0=c_null_ptr, nself=c_null_ptr
  end type

  interface
    ! For the steps one by one. An array on the device is its address, and a value two FP32 numbers.
    integer(c_int) function rrq16_metal_copy_in_r64(tables,npatches,ne,sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,local_start,m, &
        tx,tnx,self,hself,nin,sigma,address) bind(C)
      import
      type(rrq16_metal_tables), intent(in) :: tables
      integer(c_int), value :: npatches,ne,nin
      real(c_double), intent(in) :: sx(*),snx(*),sw(*),rts(*),rps(*),r_vert(*),sxbd(*),sxbd_deriv(*),tx(*),tnx(*),sigma(*)
      integer(c_int64_t), intent(in) :: local_start(*)
      integer(c_int64_t), value :: m
      type(*), intent(in) :: self(*),hself(*)                 ! default logicals
      integer(c_int64_t), intent(out) :: address(7)
    end function
    ! Step 4 for Helmholtz: back gets the density and the wave number's constants.
    integer(c_int) function rrq16_metal_density_r64(zk,sigma,back) bind(C)
      import
      complex(c_double_complex), intent(in) :: zk
      type(*), intent(in) :: sigma(*)
      type(*), intent(inout) :: back(*)
    end function
    ! Step 8, of what step 7 left in uc: added to pot.
    integer(c_int) function rrq16_metal_close_r64(ikernel,tables,npatches,group,frame,uc,back,pot) bind(C)
      import
      integer(c_int), value :: ikernel,npatches
      type(rrq16_metal_tables), intent(in) :: tables
      type(*), intent(in) :: group(*),frame(*),uc(*),back(*)
      type(*), intent(inout) :: pot(*)
    end function
    integer(c_int) function rrq16_metal_create_local_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_local_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_local_slp_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_local_slp_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_slp_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_slp_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_local_slpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_local_slpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_slpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_slpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_local_dlpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_local_dlpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_dlpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_metal_create_vr_dlpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
    end function
    ! Stokes: tnx(3,N) the targets' unit normals, c_null_ptr without a
    ! traction, and mask the sum of the fields, DLPN in _r64 only. apply takes
    ! sigma(3,136,P) and returns u(3,N,popcnt(mask)), S, D, Sn, Dn in bit order.
    integer(c_int) function rrq16_metal_create_local_stokes_r64(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    integer(c_int) function rrq16_metal_create_local_stokes_r32(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    integer(c_int) function rrq16_metal_create_vr_stokes_r64(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    integer(c_int) function rrq16_metal_create_vr_stokes_r32(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    ! Helmholtz: k the wave number and layer one of the four above. koorn_v
    ! holds the Koornwinder polynomials at the VR nodes, one a column, and
    ! koorn_u its inverse. apply takes the complex sigma(136,P) and returns the
    ! complex u(N) or u(3,N) as real arrays with a leading dimension of two.
    integer(c_int) function rrq16_metal_create_local_helmholtz_r64(plan,a,b,layer,k,koorn_v,koorn_u) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
      integer(c_int), value :: layer
      complex(c_double_complex), intent(in) :: k
      real(c_double), intent(in) :: koorn_v(136,136),koorn_u(136,136)
    end function
    integer(c_int) function rrq16_metal_create_vr_helmholtz_r64(plan,a,b,layer,k,koorn_v,koorn_u) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_metal_vr_sources), intent(in) :: a
      type(rrq16_metal_targets), intent(in) :: b
      integer(c_int), value :: layer
      complex(c_double_complex), intent(in) :: k
      real(c_double), intent(in) :: koorn_v(136,136),koorn_u(136,136)
    end function
    integer(c_int) function rrq16_metal_create_r64(plan,geometry) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_geometry), intent(in) :: geometry
    end function
    integer(c_int) function rrq16_metal_apply_r64(plan,sigma,u) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_metal_apply_pairs_r64(plan,sigma,mid,close) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: mid(*),close(*)
    end function
    integer(c_int) function rrq16_metal_create_r32(plan,geometry) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_geometry), intent(in) :: geometry
    end function
    integer(c_int) function rrq16_metal_apply_r32(plan,sigma,u) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_metal_apply_pairs_r32(plan,sigma,mid,close) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: mid(*),close(*)
    end function
    integer(c_int) function rrq16_metal_fallback_edges(plan) bind(C)
      import
      type(c_ptr), value :: plan
    end function
    type(c_ptr) function rrq16_metal_last_error() bind(C)
      import
    end function
    subroutine rrq16_metal_destroy(plan) bind(C)
      import
      type(c_ptr), value :: plan
    end subroutine
  end interface
end module
