! The reference tables of rrq8_metal, one set for all patches, in FP64.
module rrq8_tables_mod
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_loc
  use rrq8_metal, only: rrq8_metal_tables
  implicit none
  private
  public :: rrq8_reference_tables, rrq8_metal_reference_r64

  integer(int64), parameter :: nv=36, gl=8, degree=7
  ! The mid rules' VR orders. The first is the patch's own.
  integer(int64), parameter :: order(6)=[8,9,11,14,18,21]
  integer(int64), parameter :: nmid=654

  type :: rrq8_reference_tables
    real(r64) :: uv(2,nv)                          ! the VR8 nodes
    real(r64) :: mid_interp(nmid,nv), mid_weights(nmid)
    real(r64) :: tgl(gl), wgl(gl), leg(gl,gl)
    real(r64) :: koorn_v(nv,nv), koorn_u(nv,nv)
    real(r64) :: koorn_du(nv,nv), koorn_dv(nv,nv), edge_interp(3*gl,nv)
  end type

contains

  ! Fill ref and point tables to it. ref needs TARGET and has to outlive the
  ! calls that take tables.
  subroutine rrq8_metal_reference_r64(ref,tables)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
    type(rrq8_reference_tables), intent(out), target :: ref
    type(rrq8_metal_tables), intent(out) :: tables
    real(r64), parameter :: difference(4)=[4/5._r64,-1/5._r64,4/105._r64,-1/280._r64], step=0.1_r64
    real(r64), parameter :: corner(2,0:3)=reshape([0,1,0,0,1,0,0,1],[2,4])
    real(r64) :: dgl(gl,gl), bary(gl), uv(2,nmid), basis(nmid,nv), at(2,nv), ahead(nv,nv), behind(nv,nv)
    real(r64) :: derivative(nv,nv,2), edge(2,gl,3), trace(3*gl,nv)
    integer(int64) :: a, n
    integer :: l, i, k

    call get_vioreanu_nodes(degree,nv,ref%uv)
    call simplex_precomp_r64(gl,degree,nv,ref%tgl,ref%wgl,dgl,bary,ref%leg,ref%koorn_u,ref%koorn_v)
    a=0
    do l=1,size(order)
      n=order(l)*(order(l)+1)/2
      call get_vioreanu_nodes(order(l)-1,n,uv(:,a+1:a+n))
      call get_vioreanu_wts(order(l)-1,n,ref%mid_weights(a+1:a+n))
      a=a+n
    end do
    call koorn_pols_batch_r64(nmid,uv,degree,nv,basis)
    ref%mid_interp=matmul(basis,ref%koorn_u)
    ref%mid_interp(:nv,:)=0
    do i=1,int(nv)
      ref%mid_interp(i,i)=1
    end do

    ! This difference is the derivative of a polynomial of degree 8 or less.
    derivative=0
    do k=1,2
      do i=1,4
        at=ref%uv
        at(k,:)=ref%uv(k,:)+i*step
        call koorn_pols_batch_r64(nv,at,degree,nv,ahead)
        at(k,:)=ref%uv(k,:)-i*step
        call koorn_pols_batch_r64(nv,at,degree,nv,behind)
        derivative(:,:,k)=derivative(:,:,k)+difference(i)/step*(ahead-behind)
      end do
    end do
    ref%koorn_du=matmul(derivative(:,:,1),ref%koorn_u)
    ref%koorn_dv=matmul(derivative(:,:,2),ref%koorn_u)
    ! Edges 3->1, 1->2, 2->3.
    do k=1,3
      do i=1,int(gl)
        edge(:,i,k)=((1-ref%tgl(i))*corner(:,k-1)+(1+ref%tgl(i))*corner(:,k))/2
      end do
    end do
    call koorn_pols_batch_r64(3*gl,edge,degree,nv,trace)
    ref%edge_interp=matmul(trace,ref%koorn_u)

    tables%mid_interp=c_loc(ref%mid_interp)
    tables%mid_weights=c_loc(ref%mid_weights)
    tables%gl=c_loc(ref%tgl)
    tables%wgl=c_loc(ref%wgl)
    tables%leg=c_loc(ref%leg)
    tables%koorn_v=c_loc(ref%koorn_v)
    tables%koorn_u=c_loc(ref%koorn_u)
    tables%koorn_du=c_loc(ref%koorn_du)
    tables%koorn_dv=c_loc(ref%koorn_dv)
    tables%edge_interp=c_loc(ref%edge_interp)
  end subroutine
end module
