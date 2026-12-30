! The tables of one order that pg_interpolate_r64 and pg_route_r64 use.
module pg_tables_mod
  use iso_fortran_env, only: int64
  use iso_c_binding, only: dp=>c_double, c_int, c_ptr, c_null_ptr
  implicit none
  public
  type :: pg_tables
    integer :: nv=0                                               ! nodes of a patch
    ! For each ikernel its levels, the rule of each, and that level's nodes, first+1 to last of the n finer nodes.
    integer :: nlevel(13)=0,rule(6,13)=0,first(6,13)=0,last(6,13)=0,n(13)=0
    ! The lists of targets, and up to three ranges of nodes that each sums over: the level, first and last. A list is for one level, but
    ! at order 16 the last level goes by rectangle: lists 3 to 5 take it on one of the three and the level before on the others, and list
    ! 6 on all.
    integer :: nlist(13)=0,part(3,3,6,13)=0
    integer :: nptr(13)=0                                         ! offsets of the lists, with near and self
    ! The rules, counted from 0 as in the arrays they point at: rule 0 is the patch's own nodes. Nodes pair_a and pair_b swap under a reflection of the triangle, so
    ! the interpolation p goes by its even and odd parts, half the products.
    integer(int64), pointer, contiguous :: mid(:)=>null()         ! cumulative nodes
    integer(c_int), pointer, contiguous :: neven(:)=>null(),nodd(:)=>null(),pair_a(:,:)=>null(),pair_b(:,:)=>null()
    real(dp), pointer, contiguous :: p_even(:,:,:)=>null(),p_odd(:,:,:)=>null(),weight(:)=>null()
    real(dp), pointer, contiguous :: p(:,:)=>null()               ! and whole, for the nodes of all rules
    real(dp), pointer, contiguous :: half(:,:)=>null()            ! order 16: from GL16 to GL24, in each direction of a rectangle
    ! Order 8: how much the ellipses are larger on the GPU, and p by the reflections too, for the matrix.
    real(dp) :: margin=0
    real(dp), pointer, contiguous :: q_even(:,:,:)=>null(),q_odd(:,:,:)=>null()
    real(dp), pointer, contiguous :: uv(:,:)=>null()              ! the patch's nodes in the triangle
    real(dp), pointer, contiguous :: edge_mid(:,:)=>null()        ! from sx to the middle of the edges, 3->1, 1->2 and 2->3
    ! Order 4: positions from the nodes and their tangents, for the nodes of all rules, and by their even and odd parts.
    real(dp), pointer, contiguous :: hermite(:,:)=>null(),hermite_even(:,:)=>null(),hermite_odd(:,:)=>null()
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
