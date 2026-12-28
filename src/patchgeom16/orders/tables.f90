! The tables of one order that pg_interpolate_r64 and pg_route_r64 use. rrq_reference_r64 sets them.
module pg_tables_mod
  use iso_fortran_env, only: int64
  use iso_c_binding, only: dp=>c_double, c_int, c_ptr, c_null_ptr
  implicit none
  public
  type :: pg_tables
    integer :: nv=0                                               ! nodes of a patch
    ! For each ikernel its levels, the rule of each, and that level's nodes, first+1 to last of the n finer nodes.
    integer :: nlevel(13)=0,rule(6,13)=0,first(6,13)=0,last(6,13)=0,n(13)=0
    ! The rules, counted from 0 as in the arrays they point at: rule 0 is the patch's own nodes. Nodes pair_a and pair_b swap under a reflection of the triangle, so
    ! the interpolation p goes by its even and odd parts, half the products.
    integer(int64), pointer, contiguous :: mid(:)=>null()         ! cumulative nodes
    integer(c_int), pointer, contiguous :: neven(:)=>null(),nodd(:)=>null(),pair_a(:,:)=>null(),pair_b(:,:)=>null()
    real(dp), pointer, contiguous :: p_even(:,:,:)=>null(),p_odd(:,:,:)=>null(),weight(:)=>null()
    ! Order 16: the subregions of its levels, which have one ball each.
    integer(int64), pointer, contiguous :: levels(:)=>null(),offsets(:)=>null(),types(:)=>null()
    ! Order 8: the ratios of its ellipses, see rrq8_reference, and p by the reflections too, for the matrix.
    real(dp) :: margin=0,cut(2,9)=0,over(2,9)=0,surf(2,2)=0,on_surface=0
    real(dp), pointer, contiguous :: q_even(:,:,:)=>null(),q_odd(:,:,:)=>null()
    ! Order 4: positions from the nodes and their tangents, the corners and edge midpoints, and the quadric of the patch.
    real(dp), pointer, contiguous :: hermite_even(:,:)=>null(),hermite_odd(:,:)=>null()
    real(dp), pointer, contiguous :: corners(:,:)=>null(),edge_mid(:,:)=>null(),curvature(:,:)=>null()
    real(dp) :: cubic=0
    ! The tables on the GPU, where its levels are others, as at order 8 on Metal, and n there.
    type(c_ptr) :: gpu=c_null_ptr
    integer :: ngpu(13)=0
  end type
contains
  pure function cross(a,b) result(c)
    real(dp), intent(in) :: a(3),b(3)
    real(dp) :: c(3)
    c=[a(2)*b(3)-a(3)*b(2),a(3)*b(1)-a(1)*b(3),a(1)*b(2)-a(2)*b(1)]
  end function
end module
