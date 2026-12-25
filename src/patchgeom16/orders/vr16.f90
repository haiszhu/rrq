! Order 16: the loops in the platform's folder, vr16.c.
module pg_vr16
  use iso_c_binding, only: dp=>c_double, c_int
  implicit none
  public
  interface
    ! geo(ldg,9) = p(ldp,nv) src(nv,9), the first m rows.
    subroutine pg16_interpolate_r64(m,nv,p,ldp,src,geo,ldg) bind(C)
      import c_int,dp
      integer(c_int), value :: m,nv,ldp,ldg
      real(dp), intent(in) :: p(ldp,*),src(nv,9)
      real(dp), intent(inout) :: geo(ldg,9)
    end subroutine
    ! The loops of pg_route_grouped_r64, with its arguments checked. info=1 for a target that is not finite.
    subroutine pg16_classify_r64(n,tx,self0,nself,c,r2,offsets,centers,radii2,counts,ids,info,width,balls) bind(C)
      import c_int,dp
      integer(c_int), value :: n,self0,nself,width
      real(dp), value :: r2
      integer(c_int), intent(in) :: offsets(5)
      real(dp), intent(in) :: tx(3,*),c(3),centers(3,*),radii2(*)
      real(dp), intent(in), optional :: balls(4,*)
      integer(c_int), intent(inout) :: counts(6),ids(*),info
    end subroutine
  end interface
end module
