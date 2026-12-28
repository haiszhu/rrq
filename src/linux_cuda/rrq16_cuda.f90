! Linux CUDA backend for local Laplace and Stokes layers. See rrq16_cuda.h
! for the column-major array extents and the orientation of sampled edges.
module rrq16_cuda
  use iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex, c_float, c_ptr, c_null_ptr
  implicit none
  private
  public :: rrq16_cuda_create_vr_stokes_r64
  public :: rrq16_cuda_create_vr_stokes_r32
  public :: rrq16_cuda_create_local_stokes_r64
  public :: rrq16_cuda_create_local_stokes_r32
  integer(c_int), parameter, public :: RRQ16_STOKES_SLP=1, RRQ16_STOKES_DLP=2, RRQ16_STOKES_SLPN=4, RRQ16_STOKES_DLPN=8
  public :: rrq16_cuda_create_vr_helmholtz_r64
  integer(c_int), parameter, public :: RRQ16_HELMHOLTZ_DLP=1, RRQ16_HELMHOLTZ_SLP=2, RRQ16_HELMHOLTZ_SLPN=3, RRQ16_HELMHOLTZ_DLPN=4
  public :: rrq16_cuda_local_slp, rrq16_cuda_local_slp_r64, rrq16_cuda_local_slp_r32
  public :: rrq16_cuda_vr_slp_r64, rrq16_cuda_vr_slp_r32
  public :: rrq16_cuda_create_local_slp_r64, rrq16_cuda_create_local_slp_r32
  public :: rrq16_cuda_create_vr_slp_r64, rrq16_cuda_create_vr_slp_r32
  public :: rrq16_cuda_local_slpn, rrq16_cuda_local_slpn_r64, rrq16_cuda_local_slpn_r32
  public :: rrq16_cuda_vr_slpn_r64, rrq16_cuda_vr_slpn_r32
  public :: rrq16_cuda_create_local_slpn_r64, rrq16_cuda_create_local_slpn_r32
  public :: rrq16_cuda_create_vr_slpn_r64, rrq16_cuda_create_vr_slpn_r32
  public :: rrq16_cuda_local_dlpn, rrq16_cuda_local_dlpn_r64, rrq16_cuda_local_dlpn_r32
  public :: rrq16_cuda_vr_dlpn_r64, rrq16_cuda_vr_dlpn_r32
  public :: rrq16_cuda_create_local_dlpn_r64, rrq16_cuda_create_local_dlpn_r32
  public :: rrq16_cuda_create_vr_dlpn_r64, rrq16_cuda_create_vr_dlpn_r32
  public :: rrq16_cuda_sources, rrq16_cuda_targets, rrq16_cuda_local_dlp
  public :: rrq16_cuda_vr_sources, rrq16_cuda_vr_dlp_r64, rrq16_cuda_vr_dlp_r32
  public :: rrq16_cuda_create_vr_r64, rrq16_cuda_create_vr_r32
  public :: rrq16_cuda_local_dlp_r64, rrq16_cuda_local_dlp_r32
  public :: rrq16_cuda_create_local_r64, rrq16_cuda_create_local_r32
  public :: rrq16_cuda_apply_shifted_r64, rrq16_cuda_apply_shifted_device_r64
  public :: rrq16_cuda_apply_r64, rrq16_cuda_apply_r32
  public :: rrq16_cuda_apply_device_r64, rrq16_cuda_apply_device_r32
  public :: rrq16_cuda_destroy, rrq16_cuda_last_error, rrq16_cuda_fallback_edges
  public :: rrq16_cuda_reserve_r64, rrq16_cuda_copy_in_r64

  ! Use c_loc on contiguous host arrays with TARGET. Keep them alive until
  ! plan creation or one-shot evaluation returns. All geometric data are real(c_double).
  type, bind(C) :: rrq16_cuda_sources
    integer(c_int) :: patches=0, order=0, mid_nodes(4)=0, mid_groups(4)=0
    type(c_ptr) :: mid_offsets=c_null_ptr, mid_types=c_null_ptr
    type(c_ptr) :: sx=c_null_ptr, snx=c_null_ptr, sw=c_null_ptr
    type(c_ptr) :: vertices=c_null_ptr, sxbd=c_null_ptr, dsxbd=c_null_ptr
    type(c_ptr) :: mid_sx=c_null_ptr, mid_snx=c_null_ptr, mid_sw=c_null_ptr, mid_interp=c_null_ptr
    type(c_ptr) :: wparam=c_null_ptr, interp=c_null_ptr, gl=c_null_ptr, wgl=c_null_ptr
    type(c_ptr) :: leg=c_null_ptr, hi=c_null_ptr, lo=c_null_ptr
    type(c_ptr) :: ball=c_null_ptr            ! optional (4,P) centers and squared radii for the local sum
    integer(c_int) :: edge_nodes=0            ! order for base samples, 29*order or 0 for all samples
  end type
  ! Keep base%mid_interp and exact edges. Leave the three mapped mid
  ! pointers null. The shared weights are in reference triangle coordinates.
  type, bind(C) :: rrq16_cuda_vr_sources
    type(rrq16_cuda_sources) :: base
    type(c_ptr) :: du=c_null_ptr, dv=c_null_ptr, mid_weights=c_null_ptr
  end type
  type, bind(C) :: rrq16_cuda_targets
    integer(c_int) :: targets=0
    type(c_ptr) :: xyz=c_null_ptr, self0=c_null_ptr, nself=c_null_ptr
  end type

  interface rrq16_cuda_local_dlp
    integer(c_int) function rrq16_cuda_local_dlp_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_cuda_local_dlp_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_cuda_vr_dlp_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_cuda_vr_dlp_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(*)
    end function
  end interface

  interface rrq16_cuda_local_slp
    integer(c_int) function rrq16_cuda_local_slp_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_cuda_local_slp_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_cuda_vr_slp_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_cuda_vr_slp_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(*)
    end function
  end interface
  ! SLPn returns the target gradient in global coordinates. Supply a
  ! (3,targets) output also when using apply or apply_device on this plan.
  interface rrq16_cuda_local_slpn
    integer(c_int) function rrq16_cuda_local_slpn_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(3,*)
    end function
    integer(c_int) function rrq16_cuda_local_slpn_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(3,*)
    end function
    integer(c_int) function rrq16_cuda_vr_slpn_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(3,*)
    end function
    integer(c_int) function rrq16_cuda_vr_slpn_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(3,*)
    end function
  end interface
  ! DLPn returns the target gradient in global coordinates. Supply a
  ! (3,targets) output also when using apply or apply_device on this plan.
  interface rrq16_cuda_local_dlpn
    integer(c_int) function rrq16_cuda_local_dlpn_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(3,*)
    end function
    integer(c_int) function rrq16_cuda_local_dlpn_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(3,*)
    end function
    integer(c_int) function rrq16_cuda_vr_dlpn_r64(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(3,*)
    end function
    integer(c_int) function rrq16_cuda_vr_dlpn_r32(a,b,sigma,u) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(3,*)
    end function
  end interface

  interface
    integer(c_int) function rrq16_cuda_create_local_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_local_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_local_slp_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_local_slp_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_slp_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_slp_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_local_slpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_local_slpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_slpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_slpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function

    integer(c_int) function rrq16_cuda_create_local_dlpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_local_dlpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_dlpn_r64(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_create_vr_dlpn_r32(plan,a,b) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
    end function
    integer(c_int) function rrq16_cuda_apply_r64(plan,sigma,u) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_double), intent(in) :: sigma(136,*)
      real(c_double), intent(out) :: u(*)
    end function
    integer(c_int) function rrq16_cuda_apply_shifted_r64(plan,sigma,sigma_x,u) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_double), intent(in) :: sigma(3,136,*),sigma_x(3,*)
      real(c_double), intent(out) :: u(3,*)
    end function
    integer(c_int) function rrq16_cuda_apply_shifted_device_r64(plan,sigma,sigma_x,u,stream) bind(C)
      import
      type(c_ptr), value :: plan,sigma,sigma_x,u,stream
    end function
    integer(c_int) function rrq16_cuda_apply_r32(plan,sigma,u) bind(C)
      import
      type(c_ptr), value :: plan
      real(c_float), intent(in) :: sigma(136,*)
      real(c_float), intent(out) :: u(*)
    end function
    ! Device addresses. Use c_null_ptr for the default stream.
    integer(c_int) function rrq16_cuda_apply_device_r64(plan,sigma,u,stream) bind(C)
      import
      type(c_ptr), value :: plan,sigma,u,stream
    end function
    integer(c_int) function rrq16_cuda_apply_device_r32(plan,sigma,u,stream) bind(C)
      import
      type(c_ptr), value :: plan,sigma,u,stream
    end function
    integer(c_int) function rrq16_cuda_fallback_edges(plan) bind(C)
      import
      type(c_ptr), value :: plan
    end function
    type(c_ptr) function rrq16_cuda_last_error() bind(C)
      import
    end function
    ! Both VR and mapped Stokes plans use sigma(3,136,P) at the VR16 nodes.
    ! For close interactions, r64 uses full quaternion LU and direct cubic weights.
    ! Experimental r32 fits 36 coefficients through degree 8 by fixed QR and
    ! projects the vector cubic term separately on level-4 parent edges with
    ! nonreal roots. Use r64 for high-frequency densities within a patch or for DLPn.
    integer(c_int) function rrq16_cuda_create_vr_stokes_r64(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    integer(c_int) function rrq16_cuda_create_vr_stokes_r32(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    integer(c_int) function rrq16_cuda_create_local_stokes_r64(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    integer(c_int) function rrq16_cuda_create_local_stokes_r32(plan,a,b,tnx,mask) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      type(c_ptr), value :: tnx
      integer(c_int), value :: mask
    end function
    ! One FP64 Helmholtz layer. Pass complex densities and potentials as (real,imaginary)
    ! pairs: sigma(2,136,P), and u(2,N) for DLP and SLP or u(2,3,N) for SLPn and DLPn.
    ! values has the 136 polynomials of a basis at the nodes. coefficients is its inverse.
    integer(c_int) function rrq16_cuda_create_vr_helmholtz_r64(plan,a,b,layer,zk,values,coefficients) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_cuda_vr_sources), intent(in) :: a
      type(rrq16_cuda_targets), intent(in) :: b
      integer(c_int), value :: layer
      complex(c_double_complex), intent(in) :: zk
      real(c_double), intent(in) :: values(136,136),coefficients(136,136)
    end function
    subroutine rrq16_cuda_destroy(plan) bind(C)
      import
      type(c_ptr), value :: plan
    end subroutine
    ! The step-by-step flow, in FP64: rrq16_steps.cu. Every address is one struct on the host, which the steps share.
    integer(c_int) function rrq16_cuda_reserve_r64(ikernel,npatches,m,address) bind(C)
      import
      integer(c_int), intent(in) :: ikernel,npatches
      integer(c_int64_t), intent(in) :: m
      integer(c_int64_t), intent(out) :: address(13)
    end function
    integer(c_int) function rrq16_cuda_copy_in_r64(sources,start,tx,tnx,self,hself,nin,sigma, &
        koorn_v,koorn_u,address) bind(C)
      import
      type(rrq16_cuda_vr_sources), intent(in) :: sources
      integer(c_int64_t), intent(in) :: start(*)
      real(c_double), intent(in) :: tx(3,*),tnx(3,*),sigma(*)
      type(*), intent(in) :: self(*),hself(*)                ! default logicals
      integer(c_int), intent(in) :: nin
      real(c_double), intent(in), target :: koorn_v(136,136),koorn_u(136,136)     ! for Helmholtz. They stay on the host
      integer(c_int64_t), intent(out) :: address(7)
    end function
  end interface
end module
