! Order 16: its part of the two steps, and the loops in the platform's folder, vr16.c.
module pg_vr16
  use iso_c_binding, only: dp=>c_double, c_int
  use iso_fortran_env, only: int64
  use ieee_arithmetic, only: ieee_is_finite
  use pg_tables_mod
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
contains
  ! Positions, tangents and density together, and the normal from the tangents at each node.
  integer function pg16_interpolate(ikernel,ref,sx,rts,rps,nin,sigma,n,x,nx,rho)
    integer, intent(in) :: ikernel,nin,n
    type(pg_tables), intent(in) :: ref
    real(dp), intent(in) :: sx(3,ref%nv),rts(3,ref%nv),rps(3,ref%nv),sigma(nin,ref%nv)
    real(dp), intent(inout) :: x(3,n),nx(3,n),rho(nin,n)
    integer :: i,j,l,r,nf,ldp,neven,nodd,s
    external :: dgemm
    pg16_interpolate=1
    if(ref%nv/=136)return
    block                                           ! arrays only for this order
      real(dp) :: even(9+nin,72),odd(9+nin,64),a(9+nin),b(9+nin),geo(9+nin,n)
      nf=9+nin; ldp=size(ref%p_even,1)
      do j=1,72
        i=ref%pair_a(j,0)
        a(1:3)=sx(:,i)-sx(:,1); a(4:6)=rts(:,i); a(7:9)=rps(:,i); a(10:)=sigma(:,i)
        even(:,j)=a
        if(j>64)cycle
        i=ref%pair_b(j,0)
        b(1:3)=sx(:,i)-sx(:,1); b(4:6)=rts(:,i); b(7:9)=rps(:,i); b(10:)=sigma(:,i)
        odd(:,j)=a-b
        even(:,j)=a+b
      end do
      do l=1,ref%nlevel(ikernel)
        r=ref%rule(l,ikernel); neven=ref%neven(r); nodd=ref%nodd(r)
        call dgemm('N','T',nf,neven,72,1._dp,even,nf,ref%p_even(1,1,r),ldp,0._dp,geo,nf)
        call dgemm('N','T',nf,nodd,64,1._dp,odd,nf,ref%p_odd(1,1,r),ldp,0._dp,geo(1,neven+1),nf)
        do j=1,neven
          do s=1,merge(-1,1,j<=nodd),-2
            i=merge(ref%pair_a(j,r),ref%pair_b(j,r),s==1)
            a=geo(:,j)
            if(j<=nodd)a=a+s*geo(:,neven+j)
            x(:,ref%first(l,ikernel)+i)=sx(:,1)+a(1:3)
            nx(:,ref%first(l,ikernel)+i)=ref%weight(ref%mid(r-1)+i)*cross(a(4:6),a(7:9))
            rho(:,ref%first(l,ikernel)+i)=a(10:)
          end do
        end do
      end do
      pg16_interpolate=0
    end block
  end function

  ! Each level has a few subregions, with one ball each, |y-c| < r. A target takes the first level whose balls all
  ! exclude it. The third level is for many near targets only: fewer do not repay it.
  integer function pg16_classify(ikernel,ref,m,tx,hself,n,x,w,group,info)
    integer, intent(in) :: ikernel,n
    type(pg_tables), intent(in) :: ref
    integer(int64), intent(in) :: m
    real(dp), intent(in) :: tx(3,m),x(3,n),w(n)
    logical, intent(in) :: hself(m)
    integer, intent(inout) :: group(m)
    integer, intent(out) :: info
    integer, parameter :: l3_near=128
    real(dp) :: c(3),d(3),area,r2,centers(3,14),radii2(14)
    integer :: l,k,i,top
    integer(int64) :: j
    pg16_classify=1; info=0
    if(ref%nv/=136)return
    pg16_classify=0
    top=ref%nlevel(ikernel)-2                       ! level l is group l-top
    group=merge(4,3,hself)
    do l=1,ref%nlevel(ikernel)
      if(l==3.and.count(group==3)<l3_near)exit
      do k=int(ref%levels(l-1))+1,int(ref%levels(l))
        area=0; c=0
        do i=int(ref%offsets(k))+1,int(ref%offsets(k+1))
          area=area+w(i)
          c=c+w(i)*x(:,i)
        end do
        info=-2
        if(area<=0.or..not.ieee_is_finite(area))return
        c=c/area
        r2=0
        do i=int(ref%offsets(k))+1,int(ref%offsets(k+1))
          d=x(:,i)-c
          r2=max(r2,dot_product(d,d))
        end do
        if(ref%types(k)==1)area=0.5_dp*area         ! a square subregion
        ! The quadrilaterals of the second level need balls 7% larger for gradients.
        centers(:,k)=c
        radii2(k)=merge(1.5_dp,1.4_dp,l==2)**2*max(r2,area)
        if(.not.ieee_is_finite(radii2(k)))return
        info=0
      end do
      targets: do j=1,m
        if(group(j)/=3)cycle
        do k=int(ref%levels(l-1))+1,int(ref%levels(l))
          d=tx(:,j)-centers(:,k)
          if(dot_product(d,d)<radii2(k))cycle targets
        end do
        group(j)=l-top
      end do targets
    end do
  end function
end module
