! Order 8: the loops in the platform's folder, vr8.c.
module pg_vr8
  use iso_c_binding, only: dp=>c_double, c_int32_t, c_int64_t
  implicit none
  public
  interface
    ! Positions sx, density rho and normals snx at the nodes of a rule, in the
    ! order pair_a(:neven), pair_b(:nodd), from the fields src of the 36 nodes:
    ! the positions less x0, rho, snx, and a zero if nf would be odd.
    subroutine pg8_interpolate_r64(nf,nrho,vr_a,vr_b,neven,nodd,p_even,p_odd,ldp,src,x0,sx,rho,snx) bind(C)
      import :: dp,c_int32_t,c_int64_t
      integer(c_int64_t),value :: nf,nrho,neven,nodd,ldp
      integer(c_int32_t),intent(in) :: vr_a(20),vr_b(20)
      real(dp),intent(in) :: p_even(ldp,20),p_odd(ldp,16),src(*),x0(3)        ! src(nf,36)
      real(dp),intent(out) :: sx(3,*),rho(*)                  ! rho(nrho,nodes)
      real(dp),intent(out),optional :: snx(3,*)
    end subroutine
    ! The class group(j) of each target, 1 and 2 for the mid levels, 3 near and
    ! 4 self, and the class sizes. On entry group
    ! is nonzero for the self targets. cut and over are the ratios at the class
    ! limits, and surf those of the targets on the surface, whose bend is from
    ! pg8_surface_bend_r64.
    subroutine pg8_route_r64(m,tx,vertex,cut,over,surf,bend,group,counts) bind(C)
      import :: dp,c_int32_t,c_int64_t
      integer(c_int64_t),value :: m
      real(dp),intent(in) :: tx(3,m),vertex(3,3),cut(2),over(2)
      real(dp),intent(in),optional :: surf(2),bend(7)
      integer(c_int32_t),intent(inout) :: group(m)
      integer(c_int64_t),intent(out) :: counts(4)
    end subroutine
  end interface
end module
