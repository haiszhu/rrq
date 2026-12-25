! Order 4: the cutoffs of its mid levels, and the loops in the platform's folder, vr4.c.
module pg_vr4
  use iso_c_binding, only: dp=>c_double, c_int32_t, c_int64_t, c_ptr
  implicit none
  public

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
    ! given; or, without x, the packed sources of lp4_lap3dd_r64, dipole, or
    ! of lp4_lap3ds_r64, monopole.
    ! ldp is a multiple of four, and the rows of po past nodd are zero.
    ! info is nonzero for an |N| that is not positive or not finite.
    subroutine pg4_interpolate_r64(neven,nodd,ldp,pe,po,se,so, &
        pair_a,pair_b,w,scale,x,nw,q,dipole,monopole,info) bind(C)
      import c_int32_t,c_int64_t,dp
      integer(c_int64_t),value :: neven,nodd,ldp
      real(dp),intent(in) :: pe(ldp,9),po(ldp,6),se(8,9),so(8,6),w(neven+nodd)
      integer(c_int32_t),intent(in) :: pair_a(neven),pair_b(neven)
      real(dp),value :: scale
      real(dp),intent(out),optional :: x(3,neven+nodd),nw(3,neven+nodd),q(neven+nodd)
      real(dp),intent(out),optional :: dipole(8,neven+nodd),monopole(8,neven+nodd)
      integer(c_int32_t),intent(out) :: info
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
    ! The groups of one source's targets: the first level 1..6 whose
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
      integer(c_int64_t),intent(out) :: counts(8),ids(m)
    end subroutine
  end interface
end module
