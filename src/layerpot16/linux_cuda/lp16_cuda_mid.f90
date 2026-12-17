! Host-side CUDA bindings. Geometry, density, scratch and result arguments
! are device addresses. A null stream selects CUDA's default stream.
module lp16_cuda_mid_mod
  use iso_c_binding, only: c_int, c_ptr, c_double, c_float
  implicit none
  private
  public :: lp16_cuda_mid_create, lp16_cuda_mid_create_device, lp16_cuda_mid_destroy
  public :: lp16_cuda_lap3ddlp_mid_r64, lp16_cuda_mid_gather_r64
  public :: lp16_cuda_lap3ddlp_mid_r32, lp16_cuda_mid_gather_r32
  public :: lp16_cuda_mid_pack_patch_r32

  interface
    integer(c_int) function lp16_cuda_mid_create(plan, patches, nodes, counts, targets, ids) bind(C)
      import c_int, c_ptr
      type(c_ptr), intent(out) :: plan
      integer(c_int), value :: patches, targets
      integer(c_int), intent(in) :: nodes(4), counts(4,*)
      ! Zero-based target IDs in packed pair order. Omit when targets=0.
      integer(c_int), intent(in), optional :: ids(*)
    end function

    ! Borrow device regions(4,4,patches) and optional gather arrays.
    integer(c_int) function lp16_cuda_mid_create_device(plan, patches, nodes, regions, targets, offsets, pair) bind(C)
      import c_int, c_ptr
      type(c_ptr), intent(out) :: plan
      integer(c_int), value :: patches, targets
      integer(c_int), intent(in) :: nodes(4)
      type(c_ptr), value :: regions, offsets, pair
    end function

    integer(c_int) function lp16_cuda_lap3ddlp_mid_r64(plan, sx, snx, sw, p, tx, sigma, q, values, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, sx, snx, sw, p, tx, sigma, q, values, stream
    end function

    integer(c_int) function lp16_cuda_mid_gather_r64(plan, values, result, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, values, result, stream
    end function

    ! One patch at a time. These geometry arrays are on the host.
    integer(c_int) function lp16_cuda_mid_pack_patch_r32(rows, pairs, sx, snx, tx, s, normal, t) bind(C)
      import c_int, c_double, c_float
      integer(c_int), value :: rows, pairs
      real(c_double), intent(in) :: sx(3,*), snx(3,*), tx(3,*)
      real(c_float), intent(out) :: s(3,*), normal(3,*), t(3,*)
    end function

    integer(c_int) function lp16_cuda_lap3ddlp_mid_r32(plan, sx, snx, sw, p, tx, sigma, q, values, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, sx, snx, sw, p, tx, sigma, q, values, stream
    end function

    integer(c_int) function lp16_cuda_mid_gather_r32(plan, values, result, stream) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan, values, result, stream
    end function

    integer(c_int) function lp16_cuda_mid_destroy(plan) bind(C)
      import c_int, c_ptr
      type(c_ptr), value :: plan
    end function
  end interface
end module lp16_cuda_mid_mod
