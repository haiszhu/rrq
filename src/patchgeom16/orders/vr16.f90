! Order 16: its part of the two steps, and the loops in the platform's folder, vr16.c.
module pg_vr16
  use iso_c_binding, only: dp=>c_double, c_int
  use iso_fortran_env, only: int64
  use pg_tables_mod
  implicit none
  public
  interface
    ! geo(ldg,9) = p(ldp,nv) src(nv,9), the first m rows.
    subroutine pg16_upsample_r64(m,nv,p,ldp,src,geo,ldg) bind(C)
      import c_int,dp
      integer(c_int), value :: m,nv,ldp,ldg
      real(dp), intent(in) :: p(ldp,*),src(nv,9)
      real(dp), intent(inout) :: geo(ldg,9)
    end subroutine
    ! The loops of pg_route_grouped_r64, with its arguments checked. info=1 for a target that is not finite.
    subroutine pg16_route_grouped_r64(n,tx,self0,nself,c,r2,offsets,centers,radii2,counts,ids,info,width,balls) bind(C)
      import c_int,dp
      integer(c_int), value :: n,self0,nself,width
      real(dp), value :: r2
      integer(c_int), intent(in) :: offsets(5)
      real(dp), intent(in) :: tx(3,*),c(3),centers(3,*),radii2(*)
      real(dp), intent(in), optional :: balls(4,*)
      integer(c_int), intent(inout) :: counts(6),ids(*),info
    end subroutine
    ! x, w_i N and rho at the nodes of the levels l with made(l)/=0, all at once. The level's rows of p and weight start after row(l), its
    ! nodes after first(l). half takes the values of L2-1 to L2-2. It returns 1 where the platform has none.
    integer(c_int) function pg16_interpolate_r64(made,nin,p,ldp,row,half,weight,sx,normal,sigma,first,x,nx,rho) bind(C)
      import c_int,dp
      integer(c_int), value :: nin,ldp
      integer(c_int), intent(in) :: made(3),row(3),first(3)
      real(dp), intent(in) :: p(ldp,136),half(24,16),weight(*),sx(3,136),normal(3,136),sigma(nin,136)
      real(dp), intent(inout) :: x(3,*),nx(3,*),rho(nin,*)
    end function
    ! The groups -3 to 3 as in pg16_classify_autogen, or 1 where the platform has no loop of its own.
    integer(c_int) function pg16_classify_r64(uv,ikernel,m,edge_mid,sx,tx,v,group) bind(C)
      import c_int,dp
      real(dp), intent(in) :: uv(2,136),edge_mid(3,136),sx(3,136),tx(3,*),v(3,3)
      integer(c_int), value :: ikernel,m
      integer(c_int), intent(inout) :: group(*)
    end function
  end interface
contains
  include 'vr16_autogen.f90'

  ! x, w_i N and rho at the finer nodes of the levels with targets: L1 is VR20, L2-1 has three GL16 x GL16 rectangles, L2-2 three
  ! GL24 x GL24. The math is in python/pg_operators.py.
  integer function pg16_interpolate(ikernel,ref,sx,rts,rps,normal,nin,sigma,n,x,nx,rho,ptr)
    integer, intent(in) :: ikernel,nin,n
    integer(int64), optional, intent(in) :: ptr(0:3)
    type(pg_tables), intent(in) :: ref
    real(dp), intent(in) :: sx(3,ref%nv),rts(3,ref%nv),rps(3,ref%nv),normal(3,ref%nv),sigma(nin,ref%nv)
    real(dp), intent(inout) :: x(3,n),nx(3,n),rho(nin,n)
    integer(c_int) :: made(3),row(3)
    integer :: l,a
    pg16_interpolate=1
    if(ref%nv/=136)return
    pg16_interpolate=0
    made=1; row=int(ref%mid(ref%rule(:3,ikernel)-1))
    if(present(ptr))made=merge(1,0,ptr(1:3)>ptr(0:2))
    if(pg16_interpolate_r64(made,nin,ref%p,size(ref%p,1),row,ref%half,ref%weight,sx,normal,sigma,ref%first(:3,ikernel), &
        x,nx,rho)==0)return
    do l=1,3
      if(made(l)==0)cycle
      a=ref%first(l,ikernel)
      call pg16_interpolate_autogen(size(ref%p,1),row(l),ref%last(l,ikernel)-a,nin,ref%p,ref%weight,sx,rts,rps,sigma, &
          x(1,a+1),nx(1,a+1),rho(1,a+1))
    end do
  end function

  ! The group of each target, by its distance from the balls around the patch and its three rectangles, and near from the ellipsoids
  ! around the edges.
  integer function pg16_classify(ikernel,ref,m,tx,hself,sx,v,group)
    integer, intent(in) :: ikernel
    type(pg_tables), intent(in) :: ref
    integer(int64), intent(in) :: m
    real(dp), intent(in) :: tx(3,m),sx(3,ref%nv),v(3,3)
    logical, intent(in) :: hself(m)
    integer, intent(inout) :: group(m)
    pg16_classify=1
    if(ref%nv/=136)return
    if(pg16_classify_r64(ref%uv,ikernel,int(m),ref%edge_mid,sx,tx,v,group)/=0) &
      call pg16_classify_autogen(ref%uv,ikernel,int(m),ref%edge_mid,sx,tx,v,group)
    where(hself)group=4
    pg16_classify=0
  end function
end module
