! Order 4: its part of the two steps, and the loops in the platform's folder, vr4.c.
module pg_vr4
  use iso_c_binding, only: dp=>c_double, c_int, c_int32_t, c_int64_t, c_ptr
  use ieee_arithmetic, only: ieee_fma
  use pg_tables_mod
  implicit none
  public

  ! For rrq4_mod and the GPUs, which have the six earlier levels.
  ! Where a level's rule is trusted: outside the Bernstein ellipses of the
  ! patch's edges, foci at the vertices, and medians, at parameter
  ! bernstein_rho(l,ikernel), outermost of six levels first (pg4_route_r64);
  ! a level with the cutoff of the one before it is empty. ikernel
  ! is a kernel number of the rrq modules: the Laplace DLP, SLPn, SLP, DLPn and
  ! DLPnn, the Helmholtz DLP, SLP, SLPn and DLPn with the Laplace values, and
  ! the Stokes DLP, SLP, SLPn and DLPn. The DLPs, and the Stokes SLPn along
  ! the surface's normal, almost vanish on the surface. Off it they take
  ! bernstein_rho_off; the others take the same values everywhere.
  ! The rules are those of rrq4_mod, mid_rule: 28, 66 and 105 nodes for the Laplace and
  ! Helmholtz DLP, 15, 36 and 105 for the SLPs and the Stokes DLP and SLPn, and
  ! 12, 15, 28, 45 and 105 for the Laplace and Helmholtz SLPn, 15, 28, 36, 60
  ! and 105 for the DLPn, and these and 12 for the DLPnn. The values bound
  ! the error of one patch, on all patches of a grid-30 sphere and on and above
  ! samples of two ellipsoids:
  ! for the Laplace DLP to 3e-8 on the sphere and 8e-7 elsewhere, for the
  ! others to 1e-7 (SLP), 2e-6 (SLPn), 2e-4 (DLPn) and 7e-3 (DLPnn), and for
  ! Stokes to 1.3e-6 (DLP and SLPn), 2e-7 (SLP) and 5e-4 (DLPn). That bound
  ! alone is not enough: the errors of a target's many
  ! patches add up, so the values also keep the sum of a target's mid and far
  ! errors on the 32, 64 and 96 meshes of a sphere, and the potential's maximum
  ! at the worst-shaped patches up to mesh 128, at what the 28 and 78-node
  ! rules with ellipsoids around the patch gave.
  real(dp), parameter :: bernstein_rho(6,13)=reshape([ &
       1.93_dp,1.93_dp,1.93_dp,1.93_dp,1.47_dp,1.35_dp, 3.80_dp,3.80_dp,3.15_dp,2.55_dp,2.10_dp,1.60_dp, &
       3.45_dp,3.45_dp,3.45_dp,3.45_dp,2.10_dp,1.41_dp, 3.35_dp,3.35_dp,2.75_dp,2.45_dp,2.10_dp,1.75_dp, &
       3.85_dp,3.45_dp,2.85_dp,2.55_dp,2.25_dp,1.90_dp, 1.93_dp,1.93_dp,1.93_dp,1.93_dp,1.47_dp,1.35_dp, &
       3.45_dp,3.45_dp,3.45_dp,3.45_dp,2.10_dp,1.41_dp, 3.80_dp,3.80_dp,3.15_dp,2.55_dp,2.10_dp,1.60_dp, &
       3.35_dp,3.35_dp,2.75_dp,2.45_dp,2.10_dp,1.75_dp, 2.45_dp,2.45_dp,2.45_dp,2.45_dp,1.90_dp,1.45_dp, &
       2.75_dp,2.75_dp,2.75_dp,2.75_dp,2.15_dp,1.45_dp, 2.65_dp,2.65_dp,2.65_dp,2.65_dp,2.00_dp,1.45_dp, &
       3.40_dp,3.40_dp,2.80_dp,2.55_dp,2.20_dp,1.81_dp],[6,13])
  real(dp), parameter :: bernstein_rho_off(6,13)=reshape([3.06_dp,3.06_dp,3.06_dp,3.06_dp,2.15_dp,1.62_dp, bernstein_rho(:,2:5), &
       3.06_dp,3.06_dp,3.06_dp,3.06_dp,2.15_dp,1.62_dp, bernstein_rho(:,7:9), &
       3.25_dp,3.25_dp,3.25_dp,3.25_dp,2.37_dp,1.70_dp, bernstein_rho(:,11), &
       3.25_dp,3.25_dp,3.25_dp,3.25_dp,2.37_dp,1.70_dp, bernstein_rho(:,13)],[6,13])

  ! In the platform's folder, vr4.
  interface
    ! One level's mid-node sources, by the parts even and odd in (u,v) -> (v,u): row
    ! pair_a(k) is pe(k,:) se+po(k,:) so, and pair_b(k) for k<=nodd is
    ! pe(k,:) se-po(k,:) so. se and so (1:7,:) = [x-x0, N, sigma], N = rt x rp
    ! at the sources, columns 7:9 of se and 5:6 of so moving x only; x = x-x0,
    ! nw = scale w sigma N or the charges q = scale w sigma |N|, whichever is
    ! given; or, without x, the packed sources of lp4_lap3ddlp_direct_r64,
    ! dipole, or of lp4_lap3dslp_direct_r64, monopole. Given rho too, it has the density, sigma, on its own:
    ! x = x0+(x-x0) and nw = scale w N.
    ! ldp is a multiple of four, and the rows of po past nodd are zero.
    ! info is 1 for an |N| that is not positive or not finite, and 2 where the platform has no loop of its own that takes rho.
    subroutine pg4_interpolate_r64(neven,nodd,ldp,pe,po,se,so, &
        pair_a,pair_b,w,scale,x,nw,q,dipole,monopole,info,x0,rho) bind(C)
      import c_int32_t,c_int64_t,dp
      integer(c_int64_t),value :: neven,nodd,ldp
      real(dp),intent(in) :: pe(ldp,9),po(ldp,6),se(8,9),so(8,6),w(neven+nodd)
      integer(c_int32_t),intent(in) :: pair_a(neven),pair_b(neven)
      real(dp),value :: scale
      real(dp),intent(out),optional :: x(3,neven+nodd),nw(3,neven+nodd),q(neven+nodd)
      real(dp),intent(out),optional :: dipole(8,neven+nodd),monopole(8,neven+nodd)
      integer(c_int32_t),intent(out) :: info
      real(dp),intent(in),optional :: x0(3)
      real(dp),intent(out),optional :: rho(neven+nodd)
    end subroutine
    ! The density of nc=2 or 3 components at the same nodes,
    ! scale w(i) density as reals (nc,i), from its even and odd parts at the
    ! sources and the first columns of pe and po.
    subroutine pg4_density_r64(nc,neven,ldp,pe,po,de,dod,pair_a,pair_b,w,scale,rho) bind(C)
      import c_int32_t,c_int64_t,dp
      integer(c_int64_t),value :: nc,neven,ldp
      real(dp),intent(in) :: pe(ldp,*),po(ldp,*),de(3,6),dod(3,4),w(*)
      integer(c_int32_t),intent(in) :: pair_a(neven),pair_b(neven)
      real(dp),value :: scale
      type(*),intent(inout) :: rho(*)            ! real (nc,nodes) or complex (nodes)
      !GCC$ ATTRIBUTES NO_ARG_CHECK :: rho
    end subroutine
    ! The groups 1 to 3 as in pg4_classify_autogen, or 1 where the platform has no loop of its own.
    integer(c_int) function pg4_classify_r64(uv,ikernel,m,edge_mid,sx,tx,v,group) bind(C)
      import :: dp,c_int,c_int32_t
      real(dp),intent(in) :: uv(2,10),edge_mid(3,10),sx(3,10),tx(3,*),v(3,3)
      integer(c_int),value :: ikernel,m
      integer(c_int32_t),intent(inout) :: group(*)
    end function
    ! For rrq4_mod only: the groups of one source's targets, the first level 1..6 whose
    ! Bernstein ellipses all exclude a target, 7 inside one of every
    ! level, 8 when self, integers or logicals (m), is not zero. For a
    ! chord pq the target's ratio is (|y-p|+|y-q|)/|p-q|; the smallest ratio
    ! of the edges and 1+(ratio-1)/2 of the medians has to pass
    ! (rho(l)+1/rho(l))/2, rho nonincreasing. points holds the vertices 1:3
    ! and the midpoints of edges 31, 12 and 23, from x0. counts and one-based
    ! ids by group; group is scratch. At most 2**31-1 targets.
    ! Given surface, real(dp) (3,4), rho_off holds for a target off the
    ! source's surface. With d=tx-x0, a and b the products of d with
    ! surface(:,1:2) and S=surface(:,4), it is off for |s|>w,
    ! s=surface(:,3).d-a*(S(1)*a+S(2)*b)-S(3)*b**2, and for tilt<1 also with
    ! a sine of tilt*w or more between its unit normal tnx and grad s;
    ! w=max(1,(reach*|d|**2)**2).
    subroutine pg4_route_r64(m,tx,tnx,x0,self,points,rho,rho_off,surface,reach,tilt,group,counts,ids) bind(C)
      import c_int32_t,c_int64_t,dp,c_ptr
      integer(c_int64_t),value :: m
      real(dp),intent(in) :: tx(3,m),x0(3),points(3,6),rho(6),rho_off(6)
      real(dp),intent(in),optional :: tnx(3,m)
      type(c_ptr),value :: self,surface
      real(dp),value :: reach,tilt
      integer(c_int32_t),intent(out) :: group(*)     ! (m+3,9)
      integer(c_int64_t),intent(out) :: counts(8)
      integer(c_int64_t),intent(out) :: ids(m)
    end subroutine
  end interface
contains
  include 'vr4_autogen.f90'

  ! x, w_i N and rho at the finer nodes of the levels with targets: L1 is VR5, L2 is VR9. The math is in python/pg_operators.py. The
  ! positions have degree 4, from the nodes and their tangents. For the lists of the Laplace DLP, pack has the dipoles instead.
  integer function pg4_interpolate(ikernel,ref,sx,rts,rps,normal,nin,sigma,n,x,nx,rho,info,orient,ptr,pack)
    integer, intent(in) :: ikernel,nin,n
    type(pg_tables), intent(in) :: ref
    real(dp), intent(in) :: sx(3,ref%nv),rts(3,ref%nv),rps(3,ref%nv),normal(3,ref%nv),sigma(nin,ref%nv)
    real(dp), intent(inout) :: x(3,n),nx(3,n),rho(nin,n)
    integer, intent(out) :: info
    real(dp), optional, intent(in) :: orient
    integer(c_int64_t), optional, intent(in) :: ptr(0:2)
    real(dp), optional, intent(out) :: pack(8,0:*)
    ! 6 even and 4 odd nodes, and 3 and 2 bubbles, which move the positions only.
    real(dp) :: he(3,16),ho(3,14),even(10,3),odd(6,3),se(8,9),so(8,6),de(3,6),dod(3,4)
    real(dp), parameter :: one(45)=1                              ! no rule has more nodes
    real(dp) :: first(45)                                         ! the density's first component
    integer :: j,k,c,a,b,l,r,m
    pg4_interpolate=1; info=0
    if(ref%nv/=10)return
    pg4_interpolate=0
    associate(pair_a=>ref%pair_a(:,0),pair_b=>ref%pair_b(:,0))
    de=0; dod=0
    do j=1,4
      de(:nin,j)=sigma(:,pair_a(j))+sigma(:,pair_b(j)); dod(:nin,j)=sigma(:,pair_a(j))-sigma(:,pair_b(j))
    end do
    do j=5,6
      de(:nin,j)=sigma(:,pair_a(j))
    end do
    do j=1,4
      a=pair_a(j); b=pair_b(j)
      he(:,j)=(sx(:,a)-sx(:,1))+(sx(:,b)-sx(:,1)); ho(:,j)=(sx(:,a)-sx(:,1))-(sx(:,b)-sx(:,1))
      he(:,6+j)=rts(:,a)+rps(:,b); ho(:,4+j)=rts(:,a)-rps(:,b)
      he(:,12+j)=rts(:,b)+rps(:,a); ho(:,10+j)=rts(:,b)-rps(:,a)
      se(4:6,j)=normal(:,a)+normal(:,b); so(4:6,j)=normal(:,a)-normal(:,b)
      se(7,j)=de(1,j); so(7,j)=dod(1,j)
    end do
    do j=5,6
      a=pair_a(j)
      he(:,j)=sx(:,a)-sx(:,1)
      he(:,6+j)=rts(:,a)+rps(:,a); ho(:,4+j)=rts(:,a)-rps(:,a)
      se(4:6,j)=normal(:,a); se(7,j)=de(1,j)
    end do
    even=0; odd=0
    do j=1,16,4
      do c=1,3
        do k=1,10
          even(k,c)=ieee_fma(ref%hermite_even(k,j+3),he(c,j+3),ieee_fma(ref%hermite_even(k,j+2),he(c,j+2), &
               ieee_fma(ref%hermite_even(k,j+1),he(c,j+1),ieee_fma(ref%hermite_even(k,j),he(c,j),even(k,c)))))
        end do
      end do
    end do
    do j=1,14,7
      do c=1,3
        do k=1,6
          odd(k,c)=ieee_fma(ref%hermite_odd(k,j+6),ho(c,j+6),ieee_fma(ref%hermite_odd(k,j+5),ho(c,j+5), &
               ieee_fma(ref%hermite_odd(k,j+4),ho(c,j+4),ieee_fma(ref%hermite_odd(k,j+3),ho(c,j+3), &
               ieee_fma(ref%hermite_odd(k,j+2),ho(c,j+2),ieee_fma(ref%hermite_odd(k,j+1),ho(c,j+1), &
               ieee_fma(ref%hermite_odd(k,j),ho(c,j),odd(k,c))))))))
        end do
      end do
    end do
    do j=1,9
      se(1:3,j)=even(j,:)
    end do
    do j=1,6
      so(1:3,j)=odd(j,:)
    end do
    end associate
    if(present(pack))then
      pack(1:3,0)=sx(:,1)
      if(nin==0)then                                            ! unit density for matrix rows
        se(7,1:4)=2; se(7,5:6)=1; so(7,1:4)=0
      end if
    end if
    do l=1,ref%nlevel(ikernel)
      a=ref%first(l,ikernel); m=ref%last(l,ikernel)-a
      r=ref%rule(l,ikernel)
      if(present(ptr))then
        if(ptr(l)==ptr(l-1))cycle
      end if
      if(present(pack))then
        if(nin>0)then
          call pg4_interpolate_r64(int(ref%neven(r),c_int64_t),int(ref%nodd(r),c_int64_t),size(ref%p_even,1,c_int64_t), &
               ref%p_even(:,:,r),ref%p_odd(:,:,r),se,so,ref%pair_a(:,r),ref%pair_b(:,r),ref%weight(ref%mid(r-1)+1:), &
               orient/(16*atan(1._dp)),dipole=pack(:,a+1:a+m),info=info)
        else
          call pg4_interpolate_r64(int(ref%neven(r),c_int64_t),int(ref%nodd(r),c_int64_t),size(ref%p_even,1,c_int64_t), &
               ref%p_even(:,:,r),ref%p_odd(:,:,r),se,so,ref%pair_a(:,r),ref%pair_b(:,r),ref%weight(ref%mid(r-1)+1:), &
               orient,x=x(:,a+1:),nw=nx(:,a+1:),info=info)
        end if
        if(info/=0)return
        cycle
      end if
      call pg4_interpolate_r64(int(ref%neven(r),c_int64_t),int(ref%nodd(r),c_int64_t),size(ref%p_even,1,c_int64_t), &
           ref%p_even(:,:,r),ref%p_odd(:,:,r),se,so,ref%pair_a(:,r),ref%pair_b(:,r),ref%weight(ref%mid(r-1)+1:),1._dp, &
           x=x(:,a+1:),nw=nx(:,a+1:),info=info,x0=sx(:,1),rho=first)
      if(info==2)then
        info=0
        call pg4_interpolate_autogen(size(ref%p,1),int(ref%mid(r-1)),m,nin,ref%p,ref%hermite,ref%weight,sx,rts,rps,sigma, &
             x(1,a+1),nx(1,a+1),rho(1,a+1))
        cycle
      end if
      if(info/=0)return
      if(nin==1)rho(1,a+1:a+m)=first(:m)
      if(nin>1)call pg4_density_r64(int(nin,c_int64_t),int(ref%neven(r),c_int64_t),size(ref%p_even,1,c_int64_t), &
           ref%p_even(:,:,r),ref%p_odd(:,:,r),de,dod,ref%pair_a(:,r),ref%pair_b(:,r),one,1._dp,rho(1,a+1))
    end do
  end function

  ! The group of each target, by its distance from the ellipsoids around the edges.
  integer function pg4_classify(ikernel,ref,m,tx,hself,sx,v,group)
    integer, intent(in) :: ikernel
    type(pg_tables), intent(in) :: ref
    integer(c_int64_t), intent(in) :: m
    real(dp), intent(in) :: tx(3,m),sx(3,ref%nv),v(3,3)
    logical, intent(in) :: hself(m)
    integer, intent(inout) :: group(m)
    pg4_classify=1
    if(ref%nv/=10)return
    if(pg4_classify_r64(ref%uv,ikernel,int(m),ref%edge_mid,sx,tx,v,group)/=0) &
      call pg4_classify_autogen(ref%uv,ikernel,int(m),ref%edge_mid,sx,tx,v,group)
    where(hself)group=4
    pg4_classify=0
  end function
end module
