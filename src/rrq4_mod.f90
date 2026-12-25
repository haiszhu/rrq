! Single-patch layer potentials on a VR4 triangle, FP64.
! The order-4 counterpart of rrq16_mod with the same arguments and steps.
module rrq4_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int, c_loc, c_ptr, c_null_ptr, c_f_pointer
  ! At module scope, so the procedures do not save and restore the IEEE
  ! state on every call.
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_fma
  use lp_helm3d_mod, only: lp_helm3d_nfactors => lp4_helm3d_nfactors
  implicit none
  private
  public :: rrq4_reference_r64, rrq4_apply_r64, rrq4_matrix_r64

  ! Each value identifies a complete operator.
  integer, parameter, public :: RRQ4_LAP3DDLP = 1
  integer, parameter, public :: RRQ4_LAP3DSLPN=2, RRQ4_LAP3DSLP=3, RRQ4_LAP3DDLPN=4, RRQ4_LAP3DDLPNN=5
  integer, parameter, public :: RRQ4_HELM3DDLP=6, RRQ4_HELM3DSLP=7, RRQ4_HELM3DSLPN=8, RRQ4_HELM3DDLPN=9
  integer, parameter, public :: RRQ4_STO3DDLP=10, RRQ4_STO3DSLP=11, RRQ4_STO3DSLPN=12, RRQ4_STO3DDLPN=13

  integer(int64), parameter :: degree=3, nv=10, gl=4
  ! The edges take rrq16_mod's scheme: uniform panels for rfc = 0..3 and the
  ! singularity swap for rfc = 4, for every target. rootfinder16's Newton runs
  ! to 1e-9, not 1e-15; the swap weights amplify a root error by 1/Im(z), and
  ! at 1e-6 the errors at 0.1 to 0.3 patch sizes from an edge stood at 1e-6.
  ! The solid angle takes GL5 on edges of degree 7, Hermite from the GL4
  ! positions and tangents. GL4 on the cubic edge leaves it order 3, from the
  ! edge shape and from the quadrature both; this keeps near targets order 4.
  ! 1/R, 1/R^3 and 1/R^5 take this GL5 rule too, so that one set of weights
  ! serves both; GL4 left the K3 and K5 remainders of the DLPn and DLPnn less
  ! accurate next to an edge. The roots come from the GL4 nodes, where the
  ! edge is a cubic.
  integer(int64), parameter :: gl5=5
  ! Mid-node positions come from the degree-4 least-squares fit to the VR4
  ! positions and tangents, 30 values for 15 coefficients per coordinate.
  ! Degree-3 positions are off by h^4, which leaves L3 order 3. The fit is
  ! split exactly into its node positions, interpolated like the other
  ! nodal values, and nbubble degree-4 polynomials that vanish at the VR4
  ! nodes. In (u,v) -> (v,u) six of the VR4 combinations and three of the
  ! bubbles are even, the other four and two odd.
  integer(int64), parameter :: nbubble=5, nh=nv+nbubble
  integer(int64), parameter :: nve=6, nvo=4, nbe=3, nbo=2, nhe=nve+nbe, nho=nvo+nbo
  ! The mid levels, from the outer band to the inner one, take rules on the
  ! whole triangle. Rules 1 to 6 are the Vioreanu rules of mid_degree with 15,
  ! 28, 36, 45, 66 and 105 nodes. Rules 7 to 9 have 15, 12 and 60 nodes and are
  ! exact to degree 7, 6 and 17: mid_orbit holds the weight and barycentric
  ! coordinates of one node of each orbit, whose distinct permutations are the
  ! others. mid_rule(l,ikernel) is level l's rule; repeated entries are levels
  ! that patchgeom's cutoffs leave empty. A target inside an ellipse of every
  ! level is near (pg_route_r64).
  integer, parameter :: nlevel=6, nrule=9, nvr=6
  integer(int64), parameter :: mid_degree(nvr)=[4,6,7,8,10,13]
  integer(int64), parameter :: n1(nrule)=[(mid_degree+1)*(mid_degree+2)/2,15_int64,12_int64,60_int64]
  real(r64), parameter :: mid_orbit(4,20)=reshape([ &
       0.03760634856068463538_r64,0.05138653227368014664_r64,0.47430673386315991280_r64,0.47430673386315991280_r64, &
       0.00970811455700763826_r64,0.92395526440199349238_r64,0.03802236779900323993_r64,0.03802236779900323993_r64, &
       0.06375005219200872986_r64,0.51626303477847923507_r64,0.24186848261076038247_r64,0.24186848261076038247_r64, &
       0.02780107567848283390_r64,0.74781349801207108730_r64,0.20461729093189745532_r64,0.04756921105603149208_r64, &
       0.05839313786318968301_r64,0.50142650965817915742_r64,0.24928674517091042129_r64,0.24928674517091042129_r64, &
       0.02542245318510340846_r64,0.87382197101699554332_r64,0.06308901449150222834_r64,0.06308901449150222834_r64, &
       0.04142553780918678760_r64,0.63650249912139864723_r64,0.31035245103378440542_r64,0.05314504984481694735_r64, &
       0.01885811857639764000_r64,0.42858699512682674399_r64,0.28570650243658662800_r64,0.28570650243658662800_r64, &
       0.00138694378881882107_r64,0.97048901667849209319_r64,0.01475549166075395340_r64,0.01475549166075395340_r64, &
       0.00622950040115272104_r64,0.86669187304080614048_r64,0.06665406347959692975_r64,0.06665406347959692975_r64, &
       0.01250972547524867889_r64,0.06880425676221939620_r64,0.46559787161889030189_r64,0.46559787161889030189_r64, &
       0.01315631529400899247_r64,0.63928376746725875962_r64,0.18035811626637062018_r64,0.18035811626637062018_r64, &
       0.01365546326405105376_r64,0.16579311127680159678_r64,0.41710344436159920160_r64,0.41710344436159920160_r64, &
       0.00229217420086793342_r64,0.91591935329781695837_r64,0.07250547079900242627_r64,0.01157517590318061534_r64, &
       0.01308581296766849362_r64,0.29921894247697032086_r64,0.54327557959615977410_r64,0.15750547792686990502_r64, &
       0.00398915010296479666_r64,0.82479007016508802443_r64,0.01601764236211929684_r64,0.15919228747279267872_r64, &
       0.00434610725050059578_r64,0.27179187005535484351_r64,0.71507225911064246151_r64,0.01313587083400269496_r64, &
       0.01027894916022725874_r64,0.16872251349525945693_r64,0.75323514593645811889_r64,0.07804234056828242417_r64, &
       0.01124388627334553322_r64,0.62636903038645226206_r64,0.06734937786736119639_r64,0.30628159174618654153_r64, &
       0.00519921997791976823_r64,0.41547545929522905484_r64,0.01322967276008689330_r64,0.57129486794468405185_r64],[4,20])
  integer, parameter :: mid_first(nrule-nvr+1)=[1,5,8,21]    ! each rule's first orbit
  ! The uniform levels of the edges, as in rrq16_mod: GL8 on 1 to 4 equal
  ! panels for rfc = 0..3. A pair with rfc = 4 takes the SSQ.
  integer(int64), parameter :: gl8=8, segments(4)=[1,2,3,4]
  integer, parameter :: mid_rule(nlevel,13)=reshape([ &
       2,2,2,2,5,6, 8,8,7,2,4,6, 1,1,1,1,3,6, 7,7,2,3,9,6, 8,7,2,3,9,6, &
       2,2,2,2,5,6, 1,1,1,1,3,6, 8,8,7,2,4,6, 7,7,2,3,9,6, 1,1,1,1,3,6, &
       1,1,1,1,3,6, 1,1,1,1,3,6, 7,7,2,3,9,6],[nlevel,13])
  ! The DLPs, and the Stokes SLPn along the surface's normal, almost vanish on
  ! the surface, so their cutoffs there are far too tight elsewhere. For them
  ! a target further than off_height*sqrt(area) from the patch's quadric, or
  ! for the SLPn with a normal off_tilt (a sine) or more from the quadric's,
  ! takes patchgeom's bernstein_rho_off instead of bernstein_rho.
  real(r64), parameter :: off_height=0.0003_r64, off_tilt=0.01_r64

  ! A patch of high aspect ratio (HAR) is cut into panels by rrq16_mod's
  ! limits: 40 degrees between corner normals, and 0.20 for the distance to
  ! the corner plane over the shortest altitude.
  integer, parameter :: maxpanel=8
  real(r64), parameter :: har_angle=40, har_eta=0.20_r64
  real(r64), parameter :: har_normal_gap=2*sin(har_angle*acos(-1._r64)/360)

  ! Shared by all patches with the same quadrature rules.
  type, public :: rrq4_reference
    real(r64) :: uv(2,nv), vr_w(nv)
    ! Zero-based cumulative node counts of the mid rules.
    integer(int64) :: mid(0:nrule)
    real(r64), allocatable :: mid_p(:,:), mid_w(:)
    ! Map the sums of mirrored VR4 data, x-x0 by pairs and rt with rp, to the
    ! fit's even node sums and bubble coefficients, and the differences to
    ! the odd ones. A zero row fills the last vector of the even part.
    real(r64) :: mid_hermite_even(nhe+1,nve+nv), mid_hermite_odd(nho,nvo+nv)
    ! The reflection of the reference simplex halves the interpolation to the
    ! mid nodes and the matrix assembly of step 4: rows pair_a and pair_b
    ! swap, and the VR4 columns are followed by the bubbles.
    integer(c_int) :: neven(0:nrule), nodd(0:nrule)
    integer(c_int), allocatable :: pair_a(:,:), pair_b(:,:)
    real(r64), allocatable :: mid_p_even(:,:,:), mid_p_odd(:,:,:)
    ! Each oriented edge uses the same GL rule.
    real(r64) :: tgl(gl), wgl(gl), dgl(gl,gl), legmat(gl,gl)
    real(r64) :: corners(3,nv), edge_p(3*gl,nv), edge_dp(3*gl,nv)
    ! GL5 for the solid angle, as GL24 in rrq16_mod. Rows of hermite5 map the
    ! GL4 positions (first gl columns) and tangents to the GL5 nodes;
    ! dhermite5 gives the tangents there.
    real(r64) :: tgl5(gl5), wgl5(gl5), legmat5(gl5,gl5)
    real(r64) :: transform_hi5(gl5,gl5), transform_lo5(gl5,gl5)
    real(r64) :: hermite5(gl5,2*gl), dhermite5(gl5,2*gl)
    ! The uniform levels: nq(l) nodes, GL8 on segments(l) panels, for rfc = l-1.
    ! uniform(i,:,k), i=1:2, holds a pair of nodes -t and t as t and w t**j,
    ! j=0:7, one level after the other.
    integer(int64) :: nq(4)
    real(r64) :: uniform(2,9,gl8*sum(segments)/4)
    ! U maps VR4 nodal values to Koornwinder coefficients, V maps back.
    real(r64) :: koorn_u(nv,nv), koorn_v(nv,nv)
    ! Derivatives of the VR4 interpolant in u and v at the nodes.
    real(r64) :: du(nv,nv), dv(nv,nv)
    ! Rows of the VR4 interpolant's u**2, u*v and v**2 coefficients about the
    ! centroid, node 1.
    real(r64) :: curvature(nv,3), cubic
    ! The cut of a HAR patch, as in rrq16_mod. cycle_vr(:,e) gathers samples
    ! with edge e turned to 3->1, and transfer(:,:,b) maps them to child b.
    ! Tangents use cycle_jac(:,:,e) * child_jac(:,:,b). edge_mid gives the
    ! values at the edge midpoints: the VR4 nodes alone miss the largest
    ! distance to the corner plane, on the edges, that the VR16 nodes reach.
    integer :: cycle_vr(nv,3)
    real(r64) :: cycle_jac(2,2,3), child_jac(2,2,2), transfer(nv,nv,2), edge_mid(3,nv)
  end type rrq4_reference

  ! Reuse storage across patches, with one workspace per worker.
  type, public :: rrq4_workspace
    real(r64) :: src(nv,10)                        ! [x-x0, rts, rps, sigma]
    ! The mid sources: positions from sx(:,1), and normals scaled by the
    ! weights or, for the SLP and SLPn, the area weights (in the Laplace
    ! apply, both times density and 1/(4 pi)).
    ! mid_one holds the matrix's unit weights.
    real(r64), allocatable :: mid_sx(:,:), mid_snx(:,:), mid_sw(:), mid_one(:)
    real(r64), allocatable :: mid_pack(:,:)         ! the same, packed for the Laplace potentials
    integer, allocatable :: group(:)                ! scratch of pg_route_r64
    integer(int64), allocatable :: ids(:)           ! one-based target indices in group order
    integer(int64) :: ptr(0:nlevel+2)               ! cumulative target counts
    real(r64), allocatable :: mid_rho(:,:)          ! Stokes densities at the mid nodes
    real(r64), allocatable :: txbuf(:,:), potbuf(:) ! packed targets and results
    real(r64), allocatable :: tnxbuf(:,:)           ! packed target normals of the Stokes kernels
    real(r64), allocatable :: Kbuf(:), Abuf(:,:)    ! packed kernel and VR4 rows for one matrix batch
    ! Near and self data.
    real(r64) :: edge(3,gl,3), deriv(3,gl,3)
    real(r64) :: edge5(3,gl5,3), deriv5(3,gl5,3)
    real(r64) :: local_edge(3,3*gl), local_deriv(3,3*gl)
    real(r64) :: fit_map(4,nv,nv)                     ! fitted coefficients for each VR4 column
    ! Close targets in the local frame.
    real(r64), allocatable :: txt(:,:)
    ! SSQ buffers, grown to the largest count so far.
    integer(int64), allocatable :: rfc(:,:)
    complex(r64), allocatable :: troot(:,:), correction(:,:,:)
    real(r64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), moments(:,:,:), omega(:)
    ! Helmholtz: the smooth factors by mid level and for the close targets, the
    ! density at the mid nodes, packed results and the matrix's Laplace rows.
    ! The factors are kept while the distances stay within a factor of two, so
    ! each leaf of a HAR patch has its own; 0 is for a patch in one panel.
    real(r64) :: factors(lp_helm3d_nfactors,nlevel+1,0:maxpanel)=0
    complex(r64), allocatable :: mid_zrho(:), zpotbuf(:)
    real(r64), allocatable :: lap(:)
    ! The leaves' sum on a HAR patch, har_zsum for the Helmholtz apply.
    real(r64), allocatable :: har_sum(:)
    complex(r64), allocatable :: har_zsum(:)
  end type rrq4_workspace

contains

  ! Initialize once before the patch loop. No source geometry or density is needed.
  subroutine rrq4_reference_r64(ref, info)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
    use quatapproximation_mod, only: gauss_r64
    use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
    use patchgeom, only: pg_child_r64
    type(rrq4_reference), intent(out) :: ref
    integer, intent(out) :: info
    real(r64) :: bary(gl), u(nv,nv), v(nv,nv)
    real(r64), parameter :: vertex(2,3)=reshape([0,0,1,0,0,1],[2,3])
    integer, parameter :: rows=3+3*gl
    real(r64) :: uv(2), pols(nv,rows), maps(rows,nv)
    real(r64) :: d5(gl5,gl5), bary5(gl5), slope(gl), lk, dlk
    integer(int64) :: npols,a,i,j,k
    integer :: e,first,l
    external :: dgemm

    call get_vioreanu_nodes(degree,nv,ref%uv)
    call get_vioreanu_wts(degree,nv,ref%vr_w)
    call simplex_precomp_r64(gl,degree,nv,ref%tgl,ref%wgl,ref%dgl,bary,ref%legmat,u,v)
    ref%koorn_u=u
    ref%koorn_v=v

    ! Central differences of steps 1/4 and 1/2 at the nodes, exact for cubics.
    do i=1,nv
      ref%du(i,:)=0
      ref%dv(i,:)=0
      do j=-2,2
        if (j==0) cycle
        call koorn_pols(ref%uv(:,i)+[0.25_r64*j,0._r64],degree,npols,pols(:,1))
        call koorn_pols(ref%uv(:,i)+[0._r64,0.25_r64*j],degree,npols,pols(:,2))
        lk=merge(8,-1,abs(j)==1)*sign(1._r64/3,real(j,r64))
        ref%du(i,:)=ref%du(i,:)+lk*matmul(pols(:,1),u)
        ref%dv(i,:)=ref%dv(i,:)+lk*matmul(pols(:,2),u)
      end do
    end do

    ! Central differences of step 1/4 about the centroid, exact for cubics.
    ! For a height in cubic terms, its mean square at sqrt(1.5 area) over the
    ! sum of its squares at the nodes, on an equilateral patch.
    ref%cubic=1/sum(((ref%uv(1,:)-1/3._r64)**2+(ref%uv(2,:)-1/3._r64)**2+ &
         (ref%uv(1,:)-1/3._r64)*(ref%uv(2,:)-1/3._r64))**3*(4/sqrt(3._r64)/1.5_r64)**3)
    ref%curvature=0
    do i=-1,1
      do j=-1,1
        call koorn_pols(ref%uv(:,1)+0.25_r64*[i,j],degree,npols,pols(:,1))
        pols(:,2)=matmul(pols(:,1),u)
        if (j==0) ref%curvature(:,1)=ref%curvature(:,1)+(8-24*(1-abs(i)))*pols(:,2)
        ref%curvature(:,2)=ref%curvature(:,2)+4*i*j*pols(:,2)
        if (i==0) ref%curvature(:,3)=ref%curvature(:,3)+(8-24*(1-abs(j)))*pols(:,2)
      end do
    end do

    ! RRQ's build_patch_ref_r64 with the VR4 rules.
    block
      real(r64), allocatable :: mid_uv(:,:), basis(:,:), bubble(:,:)
      ! The fit from [x-x0; rts; rps] at the VR4 nodes to node positions and
      ! bubble coefficients, then to their even (rows 1:nhe) and odd parts.
      real(r64) :: mid_hermite(nh,3*nv)
      integer(int64) :: n

      ref%mid(0)=0
      do l=1,nrule
        ref%mid(l)=ref%mid(l-1)+n1(l)
      end do
      allocate(ref%mid_p(ref%mid(nrule),nv),ref%mid_w(ref%mid(nrule)),mid_uv(2,ref%mid(nrule)),stat=info)
      if (info/=0) return
      do l=1,nrule
        a=ref%mid(l-1)
        n=n1(l)
        if (l<=nvr) then
          call get_vioreanu_nodes(mid_degree(l),n,mid_uv(:,a+1:a+n))
          call get_vioreanu_wts(mid_degree(l),n,ref%mid_w(a+1:a+n))
        else
          k=a
          do j=mid_first(l-nvr),mid_first(l-nvr+1)-1
            do e=1,6
              if (e>3.and.mid_orbit(3,j)==mid_orbit(4,j)) exit
              k=k+1
              ref%mid_w(k)=mid_orbit(1,j)
              mid_uv(:,k)=mid_orbit(2+modulo([e,merge(e+1,e+2,e<=3)],3),j)
            end do
          end do
        end if

        ! Map VR4 nodal values to this level using the shared Koornwinder inverse.
        allocate(basis(n,nv),stat=info)
        if (info/=0) return
        call koorn_pols_batch_r64(n,mid_uv(:,a+1:a+n),degree,nv,basis)
        call dgemm('N','N',int(n),int(nv),int(nv),1._r64,basis,int(n),u,int(nv), &
                   0._r64,ref%mid_p(a+1,1),int(ref%mid(nrule)))
        deallocate(basis)
      end do

      ! The degree-4 fit, in monomials about the centroid: pinv gives its
      ! coefficients, e4 the coefficients of the degree-3 interpolant of its
      ! node values, and the null space of v4 the bubbles.
      block
        integer, parameter :: nc=15, nd=3*int(nv), nn=int(nv)
        real(r64) :: a4(nd,nc), pinv(nd,nd), v4(nn,nc), vcopy(nn,nc), v3(nn,nn), inv3(nn,nn)
        real(r64) :: e4(nc,nn), sv(nn), vt(nc,nc), nb(nc,int(nbubble)), lw(64*nd*nc), uu(1,1), du, dv
        real(r64) :: swap(nc,nc), parity(nbubble,nbubble), eigen(nbubble)
        integer :: ia, ib, k, kk, ipiv(nn), lapinfo, place(0:4,0:4)
        external :: dgels, dgesvd, dgesv, dsyev

        k=0
        kk=0
        do ia=0,4
          do ib=0,4-ia
            k=k+1
            do j=1,nv
              du=ref%uv(1,j)-1._r64/3
              dv=ref%uv(2,j)-1._r64/3
              a4(j,k)=du**ia*dv**ib
              a4(nv+j,k)=0
              a4(2*nv+j,k)=0
              if (ia>0) a4(nv+j,k)=ia*du**(ia-1)*dv**ib
              if (ib>0) a4(2*nv+j,k)=ib*du**ia*dv**(ib-1)
            end do
            if (ia+ib<=3) then
              kk=kk+1
              v3(:,kk)=a4(1:nn,k)
            end if
          end do
        end do
        v4=a4(1:nn,:)
        pinv=0
        inv3=0
        do j=1,nd
          pinv(j,j)=1
        end do
        do j=1,nv
          inv3(j,j)=1
        end do
        info=-1
        call dgels('N',nd,nc,nd,a4,nd,pinv,nd,lw,size(lw),lapinfo)
        if (lapinfo/=0) return
        call dgesv(nn,nn,v3,nn,ipiv,inv3,nn,lapinfo)
        if (lapinfo/=0) return
        vcopy=v4
        call dgesvd('N','A',nn,nc,vcopy,nn,sv,uu,1,vt,nc,lw,size(lw),lapinfo)
        if (lapinfo/=0) return
        e4=0
        k=0
        kk=0
        do ia=0,4
          do ib=0,4-ia
            k=k+1
            if (ia+ib<=3) then
              kk=kk+1
              e4(k,:)=inv3(kk,:)
            end if
          end do
        end do
        nb=transpose(vt(nn+1:nc,:))
        ! Turn the bubbles to even and odd ones, the reflection's eigenvectors
        ! at 1 and -1.
        k=0
        do ia=0,4
          do ib=0,4-ia
            k=k+1
            place(ia,ib)=k
          end do
        end do
        swap=0
        do ia=0,4
          do ib=0,4-ia
            swap(place(ib,ia),place(ia,ib))=1
          end do
        end do
        parity=matmul(transpose(nb),matmul(swap,nb))
        call dsyev('V','U',int(nbubble),parity,int(nbubble),eigen,lw,size(lw),lapinfo)
        if (lapinfo/=0) return
        if (any(abs(eigen(:nbo)+1)>1.e-10_r64).or.any(abs(eigen(nbo+1:)-1)>1.e-10_r64)) return
        nb=matmul(nb,parity(:,[3,4,5,1,2]))
        mid_hermite(1:nv,:)=matmul(v4,pinv(1:nc,:))
        mid_hermite(nv+1:nh,:)=matmul(transpose(nb),pinv(1:nc,:)-matmul(e4,matmul(v4,pinv(1:nc,:))))
        allocate(bubble(ref%mid(nrule),nbubble),stat=info)
        if (info/=0) return
        bubble=0
        do ia=0,4
          do ib=0,4-ia
            do i=1,ref%mid(nrule)
              bubble(i,:)=bubble(i,:)+(mid_uv(1,i)-1._r64/3)**ia*(mid_uv(2,i)-1._r64/3)**ib*nb(place(ia,ib),:)
            end do
          end do
        end do
      end block

      ! Reflection (u,v) -> (v,u) commutes with the reference interpolation.
      ! Column 0 of the tables indexes the VR4 columns, column l rule l's nodes.
      block
        integer :: lev, nn, offset, ii, jj, kpair, i1, i2, j1, j2, nmax
        integer, allocatable :: mirror(:)
        real(r64), allocatable :: xy(:,:)
        real(r64) :: same, swapped, node_rows(nv,3*nv), bubble_rows(nbubble,3*nv)

        nmax=int(max(nv,maxval(ref%mid(1:nrule)-ref%mid(0:nrule-1))))
        allocate(mirror(nmax),xy(2,nmax),ref%pair_a(nmax,0:nrule),ref%pair_b(nmax,0:nrule),stat=info)
        if (info/=0) return
        info=-1
        do lev=0,nrule
          if (lev==0) then
            nn=int(nv)
            xy(:,:nn)=ref%uv
          else
            offset=int(ref%mid(lev-1))
            nn=int(ref%mid(lev))-offset
            xy(:,:nn)=mid_uv(:,offset+1:offset+nn)
          end if
          do ii=1,nn
            jj=minloc((xy(1,:nn)-xy(2,ii))**2+(xy(2,:nn)-xy(1,ii))**2,dim=1)
            if (maxval(abs(xy(:,ii)-xy(2:1:-1,jj)))>1.e-12_r64) return
            mirror(ii)=jj
          end do

          ! Each distinct pair contributes one even and one odd mode.
          ! Nodes on the diagonal follow the pairs and contribute only once.
          kpair=0
          do ii=1,nn
            jj=mirror(ii)
            if (mirror(jj)/=ii) return
            if (ii>=jj) cycle
            kpair=kpair+1
            ref%pair_a(kpair,lev)=ii
            ref%pair_b(kpair,lev)=jj
          end do
          ref%nodd(lev)=kpair
          do ii=1,nn
            if (mirror(ii)/=ii) cycle
            kpair=kpair+1
            ref%pair_a(kpair,lev)=ii
            ref%pair_b(kpair,lev)=ii
          end do
          ref%neven(lev)=kpair
        end do
        if (ref%neven(0)/=nve.or.ref%nodd(0)/=nvo) return
        nn=4*((maxval(ref%neven(1:nrule))+3)/4)
        allocate(ref%mid_p_even(nn,nhe,nrule),ref%mid_p_odd(nn,nho,nrule),stat=info)
        if (info/=0) return

        ! Average reflected entries to remove tabulation roundoff, then take
        ! half sums and differences.
        ref%mid_p_even=0
        ref%mid_p_odd=0
        do lev=1,nrule
          offset=int(ref%mid(lev-1))
          do jj=1,ref%neven(0)
            j1=ref%pair_a(jj,0)
            j2=ref%pair_b(jj,0)
            do ii=1,ref%neven(lev)
              i1=offset+ref%pair_a(ii,lev)
              i2=offset+ref%pair_b(ii,lev)
              same=0.25_r64*(ref%mid_p(i1,j1)+ref%mid_p(i2,j2))
              swapped=0.25_r64*(ref%mid_p(i1,j2)+ref%mid_p(i2,j1))
              ref%mid_p_even(ii,jj,lev)=same+swapped
              if (ii<=ref%nodd(lev).and.jj<=ref%nodd(0)) ref%mid_p_odd(ii,jj,lev)=same-swapped
            end do
          end do
          do ii=1,ref%neven(lev)
            i1=offset+ref%pair_a(ii,lev)
            i2=offset+ref%pair_b(ii,lev)
            ref%mid_p_even(ii,nve+1:nhe,lev)=0.5_r64*(bubble(i1,:nbe)+bubble(i2,:nbe))
            if (ii<=ref%nodd(lev)) ref%mid_p_odd(ii,nvo+1:nho,lev)=0.5_r64*(bubble(i1,nbe+1:)-bubble(i2,nbe+1:))
          end do
        end do
        ! The even modes take the sum of a pair of nodes, the odd ones the
        ! difference; a node on the diagonal counts once. The reflection
        ! takes rt to rp of the mirrored node, so each parity needs the
        ! sums or the differences of mirrored data alone: the positions of
        ! the pairs, then rt(a) with rp(b), then rt(b) with rp(a).
        node_rows=mid_hermite(1:nv,:)
        bubble_rows=mid_hermite(nv+1:nh,:)
        do jj=1,ref%neven(0)
          j1=ref%pair_a(jj,0)
          j2=ref%pair_b(jj,0)
          mid_hermite(jj,:)=node_rows(j1,:)
          if (jj>ref%nodd(0)) cycle
          mid_hermite(jj,:)=node_rows(j1,:)+node_rows(j2,:)
          mid_hermite(nhe+jj,:)=node_rows(j1,:)-node_rows(j2,:)
        end do
        mid_hermite(nve+1:nhe,:)=bubble_rows(:nbe,:)
        mid_hermite(nhe+nvo+1:nh,:)=bubble_rows(nbe+1:,:)
        ref%mid_hermite_even=0
        do jj=1,ref%neven(0)
          j1=ref%pair_a(jj,0)
          j2=ref%pair_b(jj,0)
          ref%mid_hermite_even(1:nhe,jj)=mid_hermite(1:nhe,j1)
          ref%mid_hermite_even(1:nhe,nve+jj)=0.5_r64*(mid_hermite(1:nhe,nv+j1)+mid_hermite(1:nhe,2*nv+j2))
          ref%mid_hermite_odd(:,nvo+jj)=0.5_r64*(mid_hermite(nhe+1:nh,nv+j1)-mid_hermite(nhe+1:nh,2*nv+j2))
          if (jj>ref%nodd(0)) cycle
          ref%mid_hermite_odd(:,jj)=mid_hermite(nhe+1:nh,j1)
          ref%mid_hermite_even(1:nhe,2*nve+jj)=0.5_r64*(mid_hermite(1:nhe,nv+j2)+mid_hermite(1:nhe,2*nv+j1))
          ref%mid_hermite_odd(:,nvo+nve+jj)=0.5_r64*(mid_hermite(nhe+1:nh,nv+j2)-mid_hermite(nhe+1:nh,2*nv+j1))
        end do
        info=0
      end block
    end block

    ! RRQ traverses the edges 3->1, 1->2, 2->3 with t in [-1,1].
    do e=1,3
      call koorn_pols(vertex(:,e),degree,npols,pols(:,e))
      first=mod(e+1,3)+1
      do j=1,gl
        uv=vertex(:,first)+(1+ref%tgl(j))/2*(vertex(:,e)-vertex(:,first))
        call koorn_pols(uv,degree,npols,pols(:,3+(e-1)*gl+j))
      end do
    end do
    call dgemm('T','N',rows,int(nv),int(nv),1._r64,pols,int(nv),u,int(nv),0._r64,maps,rows)
    ref%corners=maps(:3,:)
    ref%edge_p=maps(4:,:)
    do e=1,3
      a=1+(e-1)*gl
      call dgemm('N','N',int(gl),int(nv),int(gl),1._r64,ref%dgl,int(gl), &
                 ref%edge_p(a,1),int(3*gl),0._r64,ref%edge_dp(a,1),int(3*gl))
    end do

    ! Edge e becomes 3->1 in the cyclically ordered parent frame.
    ! C(u,v) = (1-u-v,u) sends vertices (1,2,3) to (2,3,1).
    do e=1,3
      first=mod(e,3)+1
      ref%cycle_jac(:,1,e)=vertex(:,first)-vertex(:,e)
      ref%cycle_jac(:,2,e)=vertex(:,mod(first,3)+1)-vertex(:,e)
    end do
    do i=1,nv
      ref%cycle_vr(i,1)=int(i)
      uv=[1-ref%uv(1,i)-ref%uv(2,i),ref%uv(1,i)]
      ref%cycle_vr(i,2)=minloc((ref%uv(1,:)-uv(1))**2+(ref%uv(2,:)-uv(2))**2,dim=1)
    end do
    ref%cycle_vr(:,3)=ref%cycle_vr(ref%cycle_vr(:,2),2)
    do l=1,2
      block
        real(r64) :: child(2,3), at(nv,nv)

        child=pg_child_r64(vertex,int(l,c_int))
        ref%child_jac(:,1,l)=child(:,2)-child(:,1)
        ref%child_jac(:,2,l)=child(:,3)-child(:,1)
        do i=1,nv
          uv=child(:,1)+ref%uv(1,i)*ref%child_jac(:,1,l)+ref%uv(2,i)*ref%child_jac(:,2,l)
          call koorn_pols(uv,degree,npols,at(:,i))
        end do
        ref%transfer(:,:,l)=matmul(transpose(at),u)
      end block
    end do
    do e=1,3
      uv=(vertex(:,mod(e+1,3)+1)+vertex(:,e))/2
      call koorn_pols(uv,degree,npols,pols(:,e))
      ref%edge_mid(e,:)=matmul(pols(:,e),u)
    end do

    ! GL5 for the solid angle.
    call simplex_precomp_r64(gl5,degree,nv,ref%tgl5,ref%wgl5,d5,bary5,ref%legmat5,u,v)
    call rsqrt_pow_integrals_prepare_gl_transform_r64(gl5,ref%tgl5,ref%transform_hi5,ref%transform_lo5)
    ! The positive nodes of the panels. They lie symmetric about 0.
    ref%nq=gl8*segments
    k=0
    block
      real(r64) :: t(gl8), w(gl8), d(gl8,gl8), b(gl8,3), leg(gl8,gl8), node

      call simplex_precomp_r64(gl8,degree,nv,t,w,d,b,leg,u,v)
      do l=1,4
        do j=1,segments(l)
          do i=1,gl8
            node=(t(i)+2*j-1-segments(l))/segments(l)
            if (node<0) cycle
            k=k+1
            ref%uniform(2-mod(k,2),:,(k+1)/2)=[node,w(i)/segments(l)*node**[0,1,2,3,4,5,6,7]]
          end do
        end do
      end do
    end block
    ! Hermite basis of the GL4 nodes t_k at the GL5 nodes, with l_k the
    ! Lagrange basis: (1-2 l_k'(t_k)(t-t_k)) l_k^2 for positions and
    ! (t-t_k) l_k^2 for tangents, then their derivatives in t.
    do k=1,gl
      slope(k)=0
      do j=1,gl
        if (j/=k) slope(k)=slope(k)+1/(ref%tgl(k)-ref%tgl(j))
      end do
    end do
    do i=1,gl5
      do k=1,gl
        lk=1
        dlk=0
        do j=1,gl
          if (j==k) cycle
          lk=lk*(ref%tgl5(i)-ref%tgl(j))/(ref%tgl(k)-ref%tgl(j))
          dlk=dlk+1/(ref%tgl5(i)-ref%tgl(j))
        end do
        dlk=dlk*lk
        ref%hermite5(i,k)=(1-2*slope(k)*(ref%tgl5(i)-ref%tgl(k)))*lk**2
        ref%hermite5(i,gl+k)=(ref%tgl5(i)-ref%tgl(k))*lk**2
        ref%dhermite5(i,k)=-2*slope(k)*lk**2+(1-2*slope(k)*(ref%tgl5(i)-ref%tgl(k)))*2*lk*dlk
        ref%dhermite5(i,gl+k)=lk**2+(ref%tgl5(i)-ref%tgl(k))*2*lk*dlk
      end do
    end do
    info=0
  end subroutine rrq4_reference_r64

  ! The caller selects the m targets. self(i) identifies a target on this patch.
  ! A far sum over the 10 nodes serves the DLP beyond 1.75 sqrt(area) for
  ! targets on the surface, and beyond 3 sqrt(area) for targets off it.
  ! ikernel determines the kernel formula and the meaning of its parameters.
  ! nin and nout count components per source node and per target independently.
  ! Supply one density (sigma or zsigma) and one result (pot or zpot).
  ! RRQ4_LAP3DDLP and RRQ4_LAP3DSLP use nin=1, nout=1, sigma and pot, with no extra parameters.
  ! RRQ4_LAP3DSLPN and RRQ4_LAP3DDLPN use nin=1, nout=3 and return the Cartesian gradient.
  ! On self targets DLPn returns the mean of the two traces, with the finite part in the normal direction.
  ! RRQ4_LAP3DDLPNN uses nin=1, nout=6 for the Cartesian Hessian xx,xy,xz,yy,yz,zz.
  ! Smooth interior self targets use the mean of the two Hessian traces.
  ! RRQ4_HELM3DDLP and RRQ4_HELM3DSLP use nin=nout=1, zsigma, zpot and the complex wavenumber zpars(1).
  ! RRQ4_HELM3DSLPN and RRQ4_HELM3DDLPN use nin=1, nout=3, zsigma, zpot(3,m) in xyz order and zpars(1).
  ! RRQ4_STO3DDLP and RRQ4_STO3DSLP use nin=nout=3, sigma(3,10) and velocity pot(3,m) in xyz order.
  ! RRQ4_STO3DSLPN and RRQ4_STO3DDLPN use nin=nout=3, sigma(3,10) and tnx(3,m) for traction pot(3,m).
  ! Stokes SLP uses unit viscosity.
  ! Optional physical vertices follow the reference order. Edges run 3->1,
  ! 1->2, 2->3 with derivatives dx/dt for t in [-1,1] on the entire edge.
  ! Supply their (3,gl,3) samples at the GL nodes; either may be omitted.
  ! info=-4 indicates incompatible boundary arrays.
  subroutine rrq4_apply_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                            nin, nout, ref, work, timeinfo, info, &
                            sigma, pot, zsigma, zpot, rpars, zpars, tnx, &
                            r_vert, sxbd, sxbd_deriv)
    use lp_lap3d_mod, only: lp_lap3dd_r64 => lp4_lap3dd_r64, lp_lap3ds_r64 => lp4_lap3ds_r64, &
         lp_lap3dsn_r64 => lp4_lap3dsn_r64, lp_lap3ddn_r64 => lp4_lap3ddn_r64, lp_lap3ddnn_r64 => lp4_lap3ddnn_r64
    use lp_sto3d_mod, only: lp_sto3ds_r64 => lp4_sto3ds_r64, lp_sto3dd_r64 => lp4_sto3dd_r64, &
         lp_sto3dsn_r64 => lp4_sto3dsn_r64, lp_sto3ddn_r64 => lp4_sto3ddn_r64
    use lp_helm3d_mod, only: lp_helm3ds_r64 => lp4_helm3ds_r64, lp_helm3dd_r64 => lp4_helm3dd_r64, &
         lp_helm3dsn_r64 => lp4_helm3dsn_r64, lp_helm3ddn_r64 => lp4_helm3ddn_r64
    integer, intent(in) :: ikernel, nin, nout
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in), target :: self(m)
    real(r64), intent(in) :: sx(3,10), snx(3,10), sw(10)
    real(r64), intent(in) :: rts(3,10), rps(3,10)
    type(rrq4_reference), intent(in) :: ref
    type(rrq4_workspace), intent(inout) :: work
    real(r64), intent(inout) :: timeinfo(10)
    integer, intent(out) :: info

    real(r64), intent(in), optional :: sigma(nin,10)
    real(r64), intent(out), optional :: pot(nout,m)
    complex(r64), intent(in), optional :: zsigma(nin,10)
    complex(r64), intent(out), optional :: zpot(nout,m)

    ! Kernel parameters and target normals for operators that need them.
    real(r64), intent(in), optional :: rpars(:)       ! e.g. Stokes viscosity
    complex(r64), intent(in), optional :: zpars(:)    ! e.g. Helmholtz wavenumber
    real(r64), intent(in), optional :: tnx(3,m)       ! e.g. Stokes traction
    real(r64), intent(in), optional :: r_vert(3,3), sxbd(:,:,:), sxbd_deriv(:,:,:)
    integer(int64) :: nclose
    logical :: helm
    logical :: dlp, slp, slpn, dlpn, dlpnn, stokes, sto_dlp, sto_slp, sto_slpn, sto_dlpn, traction
    ! The panels of a HAR patch, as in rrq16_mod.
    integer :: npanel, ipanel, leaf, i, b, p, e, k, idx, level, rule(nlevel)
    integer :: depth(maxpanel), cut_edge(maxpanel-1,maxpanel), branch(maxpanel-1,maxpanel), longest(maxpanel)
    real(r64) :: normal_ratio(maxpanel), eta(maxpanel), corner(3,3), corner_normal(3,3), gap2(3), chord2(3), height(nv)
    real(r64) :: geo(9,nv,maxpanel), samples(9,nv), at(9,3), child_jac(2,2), u(3), v(3), cross(3), area, orient
    real(r64) :: px(3,nv), pnx(3,nv), pw(nv), pts(3,nv), pps(3,nv)
    logical, allocatable, target :: leaf_self(:)
    type(c_ptr) :: pself
    integer(int64) :: j
    real(r64) :: psigma(3,nv)
    complex(r64) :: pzsigma(1,nv)

    ! 1. Check ikernel, component counts and the required inputs and outputs.
    ! The Laplace kernels take no parameters. The Helmholtz ones share the
    ! Laplace flags: they differ in the density, sums and close evaluation.
    helm=ikernel>=RRQ4_HELM3DDLP.and.ikernel<=RRQ4_HELM3DDLPN
    dlp=ikernel==RRQ4_LAP3DDLP.or.ikernel==RRQ4_HELM3DDLP
    slp=ikernel==RRQ4_LAP3DSLP.or.ikernel==RRQ4_HELM3DSLP
    slpn=ikernel==RRQ4_LAP3DSLPN.or.ikernel==RRQ4_HELM3DSLPN
    dlpn=ikernel==RRQ4_LAP3DDLPN.or.ikernel==RRQ4_HELM3DDLPN
    dlpnn=ikernel==RRQ4_LAP3DDLPNN
    sto_dlp=ikernel==RRQ4_STO3DDLP
    sto_slp=ikernel==RRQ4_STO3DSLP
    sto_slpn=ikernel==RRQ4_STO3DSLPN
    sto_dlpn=ikernel==RRQ4_STO3DDLPN
    traction=sto_slpn.or.sto_dlpn
    stokes=sto_dlp.or.sto_slp.or.traction
    info=-3
    if (.not.(dlp.or.slp.or.slpn.or.dlpn.or.dlpnn.or.stokes)) return
    rule=mid_rule(:,ikernel)
    if (helm) then
      if (present(sigma).or.present(pot).or..not.present(zsigma).or..not.present(zpot).or..not.present(zpars)) return
      if (size(zpars)==0) return
      if (.not.ieee_is_finite(real(zpars(1),r64)).or..not.ieee_is_finite(aimag(zpars(1)))) return
    else
      if (.not.present(sigma).or..not.present(pot)) return
    end if
    if (stokes) then
      if (nin/=3.or.nout/=3.or.present(zsigma).or.present(zpot).or.(traction.and..not.present(tnx))) return
    else
      if (nin/=1.or.nout/=merge(6,merge(3,1,slpn.or.dlpn),dlpnn)) return
    end if

    ! Prepare source geometry only. Regular patches keep the original input arrays.
    npanel=1
    depth(1)=0
    do idx=1,int(nv)
      geo(1:3,idx,1)=sx(:,idx)-sx(:,1)
      geo(4:6,idx,1)=rts(:,idx)
      geo(7:9,idx,1)=rps(:,idx)
    end do
    info=-1
    i=1
    do while (npanel<maxpanel)
      ! Rate the root once, then only the two children of the last cut.
      do b=1,min(npanel,2)
        p=merge(i,npanel,b==1)
        do idx=1,3
          at(:,idx)=0
          do j=1,nv,5
            at(:,idx)=ieee_fma(geo(:,j+4,p),ref%corners(idx,j+4),ieee_fma(geo(:,j+3,p),ref%corners(idx,j+3), &
                 ieee_fma(geo(:,j+2,p),ref%corners(idx,j+2),ieee_fma(geo(:,j+1,p),ref%corners(idx,j+1), &
                 ieee_fma(geo(:,j,p),ref%corners(idx,j),at(:,idx))))))
          end do
          corner(:,idx)=at(1:3,idx)
          u=at(4:6,idx)
          v=at(7:9,idx)
          cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
          area=sqrt(cross(1)**2+cross(2)**2+cross(3)**2)
          if (.not.ieee_is_finite(area).or.area<=0) return
          corner_normal(:,idx)=cross/area
        end do
        do idx=1,3
          k=mod(idx+1,3)+1
          gap2(idx)=sum((corner_normal(:,idx)-corner_normal(:,k))**2)
          chord2(idx)=sum((corner(:,idx)-corner(:,k))**2)
        end do
        if (.not.all(ieee_is_finite(chord2)).or.minval(chord2)<=0) return
        longest(p)=maxloc(chord2,dim=1)
        normal_ratio(p)=maxval(gap2)/har_normal_gap**2

        ! Eta is the maximum distance to the corner plane divided by the
        ! shortest altitude. It and normal_ratio are kept squared: they only
        ! take part in comparisons.
        u=corner(:,2)-corner(:,1)
        v=corner(:,3)-corner(:,1)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=cross(1)**2+cross(2)**2+cross(3)**2
        if (.not.ieee_is_finite(area).or.area<=0) return
        ! The distances times the normal's length, also at the edge midpoints.
        do idx=1,int(nv)
          height(idx)=cross(1)*(geo(1,idx,p)-corner(1,1))+cross(2)*(geo(2,idx,p)-corner(2,1))+cross(3)*(geo(3,idx,p)-corner(3,1))
        end do
        gap2=0
        do idx=1,int(nv),5
          gap2=gap2+ieee_fma(ref%edge_mid(:,idx+4),height(idx+4),ieee_fma(ref%edge_mid(:,idx+3),height(idx+3), &
               ieee_fma(ref%edge_mid(:,idx+2),height(idx+2),ieee_fma(ref%edge_mid(:,idx+1),height(idx+1), &
               ref%edge_mid(:,idx)*height(idx)))))
        end do
        eta(p)=(max(maxval(abs(height)),maxval(abs(gap2)))/area)**2*chord2(longest(p))
        if (.not.ieee_is_finite(eta(p))) return
      end do

      ! Resolve excessive normal variation before selecting a leaf by eta.
      i=maxloc(normal_ratio(:npanel),dim=1)
      if (normal_ratio(i)<=1._r64) then
        i=maxloc(eta(:npanel),dim=1)
        if (eta(i)<=har_eta**2) exit
      end if
      e=longest(i)

      ! Rotate the longest edge to 3->1 before applying the canonical maps.
      samples=geo(:,ref%cycle_vr(:,e),i)

      ! Keep the sequence of cyclic shifts and child maps for density transfer.
      level=depth(i)+1
      npanel=npanel+1
      cut_edge(:level-1,npanel)=cut_edge(:level-1,i)
      branch(:level-1,npanel)=branch(:level-1,i)
      do b=1,2
        p=merge(i,npanel,b==1)
        depth(p)=level
        cut_edge(level,p)=e
        branch(level,p)=b
        geo(:,:,p)=matmul(samples,transpose(ref%transfer(:,:,b)))
        do k=1,2
          child_jac(:,k)=ref%cycle_jac(:,1,e)*ref%child_jac(1,k,b)+ref%cycle_jac(:,2,e)*ref%child_jac(2,k,b)
        end do
        do idx=1,int(nv)
          u=geo(4:6,idx,p)
          v=geo(7:9,idx,p)
          geo(4:6,idx,p)=child_jac(1,1)*u+child_jac(2,1)*v
          geo(7:9,idx,p)=child_jac(1,2)*u+child_jac(2,2)*v
        end do
      end do
    end do

    pself=c_loc(self)
    orient=0
    if (npanel>1) then
      ! Preserve the supplied normal orientation on all leaves.
      do idx=1,int(nv)
        u=rts(:,idx)
        v=rps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      ! The leaves see no self targets: a target on the parent can be well
      ! separated from a leaf. pot or zpot holds one leaf's results at a time.
      allocate(leaf_self(m),stat=info)
      if (info/=0) return
      leaf_self=.false.
      pself=c_loc(leaf_self)
      if (helm) then
        if (allocated(work%har_zsum)) then
          if (size(work%har_zsum,kind=int64)<nout*m) deallocate(work%har_zsum)
        end if
        if (.not.allocated(work%har_zsum)) then
          allocate(work%har_zsum(nout*m),stat=info)
          if (info/=0) return
        end if
        work%har_zsum(:nout*m)=0
      else
        if (allocated(work%har_sum)) then
          if (size(work%har_sum,kind=int64)<nout*m) deallocate(work%har_sum)
        end if
        if (.not.allocated(work%har_sum)) then
          allocate(work%har_sum(nout*m),stat=info)
          if (info/=0) return
        end if
        work%har_sum(:nout*m)=0
      end if
    end if
    info=0

    panels: do ipanel=1,npanel
    leaf=merge(0,ipanel,npanel==1)

    if (npanel==1) then
      px=sx
      pnx=snx
      pw=sw
      pts=rts
      pps=rps
    else
      info=-1
      do idx=1,int(nv)
        px(:,idx)=geo(1:3,idx,ipanel)+sx(:,1)
        pts(:,idx)=geo(4:6,idx,ipanel)
        pps(:,idx)=geo(7:9,idx,ipanel)
        u=pts(:,idx)
        v=pps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=sqrt(sum(cross**2))
        if (.not.ieee_is_finite(area).or.area<=0) return
        pnx(:,idx)=cross*(orient/area)
        pw(idx)=ref%vr_w(idx)*area
      end do
      info=0
    end if

    ! Follow the same cyclic shifts and child maps as the leaf geometry.
    if (helm) then
      pzsigma=zsigma
      do level=1,depth(ipanel)
        pzsigma(1,:)=matmul(ref%transfer(:,:,branch(level,ipanel)),pzsigma(1,ref%cycle_vr(:,cut_edge(level,ipanel))))
      end do
    else
      if (stokes) psigma=sigma(:3,:)
      if (.not.stokes) psigma(1,:)=sigma(1,:)
      do level=1,depth(ipanel)
        psigma(:nin,:)=matmul(psigma(:nin,ref%cycle_vr(:,cut_edge(level,ipanel))),transpose(ref%transfer(:,:,branch(level,ipanel))))
      end do
    end if

    associate(sx=>px, snx=>pnx, sw=>pw, rts=>pts, rps=>pps, sigma=>psigma, zsigma=>pzsigma)

    ! Every target belongs to one group, whose step sets its pot.
    ! 2. Classify the supplied targets, by the positions relative to the
    ! first node and the tangents there.
    do j=1,int(nv)
      work%src(j,1:3)=sx(:,j)-sx(:,1)
      work%src(j,4:6)=rts(:,j)
      work%src(j,7:9)=rps(:,j)
      if (.not.helm) work%src(j,10)=sigma(1,j)
    end do
    block
      use patchgeom, only: pg_route_r64, bernstein_rho, bernstein_rho_off
      integer(int64) :: counts(nlevel+2)
      real(r64), target :: surface(3,4)
      real(r64) :: rt(3), rp(3), cross(3), det, z(nv), a(nv), b(nv), points(3,6), rho(nlevel)
      logical :: thin
      integer :: l

      if (allocated(work%group)) then
        if (size(work%ids,kind=int64)<m) deallocate(work%group,work%ids)
      end if
      if (.not.allocated(work%group)) then
        allocate(work%group((nlevel+3)*(m+3)),work%ids(m),stat=info)
        if (info/=0) return
      end if

      ! A target takes the first level whose ellipses exclude it; one inside
      ! an ellipse of every level is near (nlevel+1 in ptr), and a self target
      ! is nlevel+2. ids lists the groups one after another.
      ! The other cutoffs for targets off the surface need the patch's
      ! quadric about its centroid x0, node 1: a and b are the
      ! reference coordinates from x0, on the tangents there, and z the nodes'
      ! heights over the tangent plane, in units of off_height*sqrt(area).
      thin=dlp.or.sto_dlp.or.sto_slpn
      rho=bernstein_rho(:,ikernel)
      det=1
      if (thin) then
        rt=work%src(1,4:6)
        rp=work%src(1,7:9)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        det=sqrt(sum(cross**2))
        surface(:,1)=[rp(2)*cross(3)-rp(3)*cross(2),rp(3)*cross(1)-rp(1)*cross(3),rp(1)*cross(2)-rp(2)*cross(1)]/det**2
        surface(:,2)=[cross(2)*rt(3)-cross(3)*rt(2),cross(3)*rt(1)-cross(1)*rt(3),cross(1)*rt(2)-cross(2)*rt(1)]/det**2
        surface(:,3)=cross/(off_height*det*sqrt(0.5_r64*det))
        z=work%src(:,1)*surface(1,3)+work%src(:,2)*surface(2,3)+work%src(:,3)*surface(3,3)
        do l=1,3
          surface(l,4)=sum(ref%curvature(:,l)*z)
        end do
        ! The quadric leaves out the patch's cubic terms, which grow as the cube
        ! of the distance. Where they pass 1.5 times the height allowed at
        ! sqrt(1.5 area), the test says nothing and every target takes the
        ! wider cutoffs.
        a=work%src(:,1)*surface(1,1)+work%src(:,2)*surface(2,1)+work%src(:,3)*surface(3,1)
        b=work%src(:,1)*surface(1,2)+work%src(:,2)*surface(2,2)+work%src(:,3)*surface(3,2)
        z=(z-a*(surface(1,4)*a+surface(2,4)*b)-surface(3,4)*b**2)**2
        if (.not.ref%cubic*(sum(z(:5))+sum(z(6:)))<=2.25_r64) then
          thin=.false.
          rho=bernstein_rho_off(:,ikernel)
        end if
      end if
      points=0
      do i=1,int(nv)
        do l=1,3
          points(:,l)=points(:,l)+work%src(i,1:3)*ref%corners(l,i)
          points(:,l+3)=points(:,l+3)+work%src(i,1:3)*ref%edge_mid(l,i)
        end do
      end do
      call pg_route_r64(m,tx,tnx,sx(:,1),pself,points,rho,bernstein_rho_off(:,ikernel), &
           merge(c_loc(surface),c_null_ptr,thin),1/(0.75_r64*det),merge(off_tilt,1._r64,sto_slpn),work%group,counts,work%ids)
      work%ptr(0)=0
      do l=1,nlevel+2
        work%ptr(l)=work%ptr(l-1)+counts(l)
      end do
    end block

    ! 3. Build the mid geometry of the levels with targets.
    block
      use patchgeom, only: pg_interpolate_r64, pg_density_r64
      real(r64), parameter :: pi4=1/(16*atan(1._r64))
      integer :: j, k, lev, l, c, ja, jb
      integer(int64) :: a
      real(r64) :: rt(3), rp(3), cross(3), orient
      real(r64) :: de(3,nve), dod(3,nvo), scale
      real(r64) :: src(4:7,nv), se(8,nhe), so(8,nho), he(3,nve+nv), ho(3,nvo+nv), even(nhe+1,3), odd(nho,3)

      if (.not.allocated(work%mid_sx)) then
        allocate(work%mid_sx(3,ref%mid(nrule)),work%mid_snx(3,ref%mid(nrule)), &
                 work%mid_sw(ref%mid(nrule)),work%mid_one(ref%mid(nrule)),work%mid_rho(3,ref%mid(nrule)), &
                 work%mid_pack(8,ref%mid(nrule)),stat=info)
        if (info/=0) return
        work%mid_one=1
      end if

      ! Center positions before interpolation. Choose one orientation for the
      ! whole patch so the refined normals agree with the supplied VR normals.
      orient=0
      do j=1,int(nv)
        rt=rts(:,j)
        rp=rps(:,j)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        orient=orient+dot_product(cross,snx(:,j))
        src(4:6,j)=cross
        src(7,j)=1
        if (.not.(stokes.or.helm)) src(7,j)=sigma(1,j)
      end do
      info=-1
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      ! Each level's sources for lp_lap3dd_r64 in one pass: positions from
      ! sx(:,1), and the normal scaled by weight, density and 1/(4 pi), or the
      ! charges, |N| in its place, for the SLP and SLPn. A BLAS call
      ! would repack the constant interpolation rows on every patch. The
      ! normal N = rt x rp is interpolated from the nodes.
      ! Degree-4 positions, then N and the density, by their even and odd parts.
      do j=1,int(nvo)
        ja=ref%pair_a(j,0)
        jb=ref%pair_b(j,0)
        rt=sx(:,ja)-sx(:,1)
        rp=sx(:,jb)-sx(:,1)
        he(:,j)=rt+rp
        ho(:,j)=rt-rp
        he(:,nve+j)=rts(:,ja)+rps(:,jb)
        ho(:,nvo+j)=rts(:,ja)-rps(:,jb)
        he(:,2*nve+j)=rts(:,jb)+rps(:,ja)
        ho(:,nvo+nve+j)=rts(:,jb)-rps(:,ja)
      end do
      do j=int(nvo)+1,int(nve)
        ja=ref%pair_a(j,0)
        he(:,j)=sx(:,ja)-sx(:,1)
        he(:,nve+j)=rts(:,ja)+rps(:,ja)
        ho(:,nvo+j)=rts(:,ja)-rps(:,ja)
      end do
      ! Small products as loops: a library matmul costs more than its sums.
      ! Fused, the three columns side by side.
      even=0
      odd=0
      do j=1,int(nve+nv),4
        do c=1,3
          do k=1,int(nhe)+1
            even(k,c)=ieee_fma(ref%mid_hermite_even(k,j+3),he(c,j+3),ieee_fma(ref%mid_hermite_even(k,j+2),he(c,j+2), &
                 ieee_fma(ref%mid_hermite_even(k,j+1),he(c,j+1),ieee_fma(ref%mid_hermite_even(k,j),he(c,j),even(k,c)))))
          end do
        end do
      end do
      do j=1,int(nvo+nv),7
        do c=1,3
          do k=1,int(nho)
            odd(k,c)=ieee_fma(ref%mid_hermite_odd(k,j+6),ho(c,j+6),ieee_fma(ref%mid_hermite_odd(k,j+5),ho(c,j+5), &
                 ieee_fma(ref%mid_hermite_odd(k,j+4),ho(c,j+4),ieee_fma(ref%mid_hermite_odd(k,j+3),ho(c,j+3), &
                 ieee_fma(ref%mid_hermite_odd(k,j+2),ho(c,j+2),ieee_fma(ref%mid_hermite_odd(k,j+1),ho(c,j+1), &
                 ieee_fma(ref%mid_hermite_odd(k,j),ho(c,j),odd(k,c))))))))
          end do
        end do
      end do
      do j=1,int(nhe)
        se(1:3,j)=even(j,:)
      end do
      do j=1,int(nho)
        so(1:3,j)=odd(j,:)
      end do
      do j=1,int(nvo)
        se(4:7,j)=src(:,ref%pair_a(j,0))+src(:,ref%pair_b(j,0))
        so(4:7,j)=src(:,ref%pair_a(j,0))-src(:,ref%pair_b(j,0))
      end do
      do j=int(nvo)+1,int(nve)
        se(4:7,j)=src(:,ref%pair_a(j,0))
      end do
      ! A degenerate node gives a zero weight.
      info=-2
      do lev=1,nlevel
        l=rule(lev)
        if (work%ptr(lev)==work%ptr(lev-1)) cycle
        a=ref%mid(l-1)+1
        if (slp.and..not.helm) then
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(a:),pi4,monopole=work%mid_pack(:,a:),info=k)
        else if (dlp.and..not.helm) then
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(a:),pi4*orient,dipole=work%mid_pack(:,a:),info=k)
        else if (slp.or.slpn.or.sto_slp.or.sto_slpn) then
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(a:),merge(1._r64,pi4,stokes.or.helm), &
               x=work%mid_sx(:,a:),q=work%mid_sw(a:),info=k)
        else
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(a:),merge(3*pi4*orient,pi4*orient,stokes), &
               x=work%mid_sx(:,a:),nw=work%mid_snx(:,a:),info=k)
        end if
        if (k/=0) return
      end do
      if (stokes.or.helm) then
        ! The density at the mid nodes, by its even and odd parts. The SLP and
        ! SLPn take charges, weight times density over 4 pi, the Stokes ones
        ! forces, over 8 pi or times -3/(4 pi). The other kernels' weights and
        ! constants are in the normals.
        info=0
        if (helm) then
          if (.not.allocated(work%mid_zrho)) allocate(work%mid_zrho(ref%mid(nrule)),stat=info)
          src(4,:)=real(zsigma(1,:),r64)
          src(5,:)=aimag(zsigma(1,:))
        else
          src(4:3+nin,:)=sigma
        end if
        if (info/=0) return
        do j=1,int(nvo)
          de(:,j)=src(4:6,ref%pair_a(j,0))+src(4:6,ref%pair_b(j,0))
          dod(:,j)=src(4:6,ref%pair_a(j,0))-src(4:6,ref%pair_b(j,0))
        end do
        do j=int(nvo)+1,int(nve)
          de(:,j)=src(4:6,ref%pair_a(j,0))
        end do
        scale=pi4
        if (sto_slp) scale=pi4/2
        if (sto_slpn) scale=-3*pi4
        do lev=1,nlevel
          l=rule(lev)
          if (work%ptr(lev)==work%ptr(lev-1)) cycle
          a=ref%mid(l-1)+1
          associate(ne=>int(ref%neven(l),int64), pe=>ref%mid_p_even(:,:,l), po=>ref%mid_p_odd(:,:,l), &
               pa=>ref%pair_a(:,l), pb=>ref%pair_b(:,l), ldp=>size(ref%mid_p_even,1,int64))
          if (helm.and.(slp.or.slpn)) then
            call pg_density_r64(2_int64,ne,ldp,pe,po,de,dod,pa,pb,work%mid_sw(a:),scale,work%mid_zrho(a:))
          else if (helm) then
            call pg_density_r64(2_int64,ne,ldp,pe,po,de,dod,pa,pb,work%mid_one(a:),1._r64,work%mid_zrho(a:))
          else if (sto_slp.or.sto_slpn) then
            call pg_density_r64(3_int64,ne,ldp,pe,po,de,dod,pa,pb,work%mid_sw(a:),scale,work%mid_rho(:,a:))
          else
            call pg_density_r64(3_int64,ne,ldp,pe,po,de,dod,pa,pb,work%mid_one(a:),1._r64,work%mid_rho(:,a:))
          end if
          end associate
        end do
      end if
      info=0
    end block

    ! 4. Evaluate the mid interactions, each level's targets in place: ids picks
    ! its columns of tx, tnx and the results.
    direct: block
      integer :: l
      integer(int64) :: k, nt, a, ns

      do l=1,nlevel
        k=work%ptr(l-1)+1
        nt=work%ptr(l)-work%ptr(l-1)
        if (nt==0) cycle

        a=ref%mid(rule(l)-1)+1
        ns=ref%mid(rule(l))-a+1
        if (helm) then
          if (slp) then
            call lp_helm3ds_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a),work%mid_zrho(a), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          else if (dlp) then
            call lp_helm3dd_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a),work%mid_zrho(a), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          else if (slpn) then
            call lp_helm3dsn_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a),work%mid_zrho(a), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          else
            call lp_helm3ddn_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a),work%mid_zrho(a), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          end if
        else if (sto_slp) then
          call lp_sto3ds_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_rho(1,a),pot)
        else if (sto_dlp) then
          call lp_sto3dd_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a),work%mid_rho(1,a),pot)
        else if (sto_slpn) then
          call lp_sto3dsn_r64(nt,work%ids(k),tx,tnx,sx(:,1),ns,work%mid_sx(1,a),work%mid_rho(1,a),pot)
        else if (sto_dlpn) then
          call lp_sto3ddn_r64(nt,work%ids(k),tx,tnx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a), &
               work%mid_rho(1,a),pot)
        else if (dlp) then
          call lp_lap3dd_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_pack(1,a),pot)
        else if (slp) then
          call lp_lap3ds_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_pack(1,a),pot)
        else if (slpn) then
          call lp_lap3dsn_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_sw(a),pot)
        else if (dlpn) then
          call lp_lap3ddn_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a),pot)
        else
          call lp_lap3ddnn_r64(nt,work%ids(k),tx,sx(:,1),ns,work%mid_sx(1,a),work%mid_snx(1,a),pot)
        end if
      end do
    end block direct

    ! 5. Use one GL panel and one density fit for all near and self targets.
    near: block
      use quatapprox, only: qa_lap3ddlp_build_fit_r64, qa_lap3dslpn_build_fit_r64
      integer, parameter :: n=int(nv), nf=int(nv), g=int(gl), nbd=3*g
      real(r64), parameter :: offset_factor=1.25_r64
      logical :: have_edge, have_deriv
      integer :: e, i, k, c
      integer(int64) :: j, id
      real(r64) :: vertex(3,3), bt(3*g,3), dt(3*g,3), c5(3,g)
      real(r64) :: qhat(3), frame(13), orientation, a(4,nf,1)
      integer :: depth, nmoment
      external :: dgemm

      nclose=work%ptr(nlevel+2)-work%ptr(nlevel)
      if (nclose==0) exit near
      ! Buffers for the near and self targets and their results.
      if (allocated(work%potbuf)) then
        if (size(work%txbuf,2,int64)<nclose.or.size(work%potbuf,kind=int64)<nout*nclose) deallocate(work%txbuf,work%potbuf)
      end if
      if (.not.allocated(work%potbuf)) then
        allocate(work%txbuf(3,nclose),work%potbuf(nout*nclose),stat=info)
        if (info/=0) return
      end if
      if (stokes) then
        if (allocated(work%tnxbuf)) then
          if (size(work%tnxbuf,2,int64)<nclose) deallocate(work%tnxbuf)
        end if
        if (.not.allocated(work%tnxbuf)) then
          allocate(work%tnxbuf(3,nclose),stat=info)
          if (info/=0) return
        end if
      end if
      if (helm) then
        if (allocated(work%zpotbuf)) then
          if (size(work%zpotbuf,kind=int64)<nout*nclose) deallocate(work%zpotbuf)
        end if
        if (.not.allocated(work%zpotbuf)) then
          allocate(work%zpotbuf(nout*nclose),stat=info)
          if (info/=0) return
        end if
      end if
      ! Parent boundary data only apply to an unsplit patch.
      have_edge=npanel==1.and.present(sxbd)
      have_deriv=npanel==1.and.present(sxbd_deriv)

      info=-4
      if (have_edge) then
        if (any(shape(sxbd)/=[3,g,3])) return
      end if
      if (have_deriv) then
        if (any(shape(sxbd_deriv)/=[3,g,3])) return
      end if
      info=0

      if (allocated(work%txt)) then
        if (size(work%txt,2,int64)<nclose) deallocate(work%txt)
      end if
      if (.not.allocated(work%txt)) then
        allocate(work%txt(3,nclose),stat=info)
        if (info/=0) return
      end if
      ! The remainders of 1/R^3 for the DLPn and DLPnn, and of 1/R^5 for the
      ! DLPnn. The other kernels need 1/R alone. moments takes the integrals of
      ! t^k over R, k=0:3, and over R^3 and R^5, k=0:5 or for the Stokes DLPn,
      ! with numerators of higher degree, k=0:7.
      depth=merge(1,0,dlpn.or.dlpnn.or.sto_dlp.or.traction)+merge(1,0,dlpnn.or.sto_dlpn)
      nmoment=4+merge(8,6,sto_dlpn)*depth
      if (allocated(work%omega)) then
        if (size(work%omega,kind=int64)<nclose.or.size(work%moments,1)/=nmoment) &
             deallocate(work%rfc,work%troot,work%correction,work%w1,work%w3,work%w5,work%moments,work%omega)
      end if
      if (.not.allocated(work%omega)) then
        allocate(work%rfc(3,nclose),work%troot(3,nclose),work%correction(depth,3,nclose), &
             work%w1(gl5,3,nclose),work%w3(gl5,3,nclose),work%w5(gl5,3,nclose),work%moments(nmoment,3,nclose), &
             work%omega(nclose),stat=info)
        if (info/=0) return
      end if

      ! The first three columns of src are VR positions relative to sx(:,1).
      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
        ! Small products as loops: a BLAS call costs more than its sums.
        ! Sources outside: the nine sums run side by side, in the same order.
        do i=1,3
          vertex(:,i)=sx(:,1)
        end do
        do j=1,n
          do i=1,3
            vertex(:,i)=vertex(:,i)+work%src(j,1:3)*ref%corners(i,j)
          end do
        end do
      end if

      ! The base GL4 nodes and tangents.
      if (have_edge) then
        work%edge=sxbd
      else
        ! Positions and tangents at the 3g edge nodes, five sources to a
        ! pass over them.
        bt=0
        dt=0
        do c=1,3
          do j=1,n,5
            do i=1,3*g
              bt(i,c)=ieee_fma(ref%edge_p(i,j+4),work%src(j+4,c),ieee_fma(ref%edge_p(i,j+3),work%src(j+3,c), &
                   ieee_fma(ref%edge_p(i,j+2),work%src(j+2,c),ieee_fma(ref%edge_p(i,j+1),work%src(j+1,c), &
                   ieee_fma(ref%edge_p(i,j),work%src(j,c),bt(i,c))))))
            end do
            do i=1,3*g
              dt(i,c)=ieee_fma(ref%edge_dp(i,j+4),work%src(j+4,c),ieee_fma(ref%edge_dp(i,j+3),work%src(j+3,c), &
                   ieee_fma(ref%edge_dp(i,j+2),work%src(j+2,c),ieee_fma(ref%edge_dp(i,j+1),work%src(j+1,c), &
                   ieee_fma(ref%edge_dp(i,j),work%src(j,c),dt(i,c))))))
            end do
          end do
        end do
        do e=1,3
          do i=1,g
            work%edge(:,i,e)=bt((e-1)*g+i,:)+sx(:,1)
          end do
        end do
      end if
      if (have_deriv) then
        work%deriv=sxbd_deriv
      else if (.not.have_edge) then
        do e=1,3
          do i=1,g
            work%deriv(:,i,e)=dt((e-1)*g+i,:)
          end do
        end do
      else
        ! Center before differentiating.
        do e=1,3
          do i=1,g
            work%deriv(:,i,e)=0
            do k=1,g
              work%deriv(:,i,e)=work%deriv(:,i,e)+(sxbd(:,k,e)-sx(:,1))*ref%dgl(i,k)
            end do
          end do
        end do
      end if

      ! The GL5 edges from the GL4 positions and tangents, centered.
      do e=1,3
        do k=1,g
          c5(:,k)=work%edge(:,k,e)-sx(:,1)
        end do
        ! Fused: each node's sum takes the base positions and tangents in
        ! turn, the components side by side.
        do i=1,gl5
          do c=1,3
            work%edge5(c,i,e)=ieee_fma(ref%hermite5(i,g+4),work%deriv(c,4,e),ieee_fma(ref%hermite5(i,4),c5(c,4), &
                 ieee_fma(ref%hermite5(i,g+3),work%deriv(c,3,e),ieee_fma(ref%hermite5(i,3),c5(c,3), &
                 ieee_fma(ref%hermite5(i,g+2),work%deriv(c,2,e),ieee_fma(ref%hermite5(i,2),c5(c,2), &
                 ieee_fma(ref%hermite5(i,g+1),work%deriv(c,1,e),ref%hermite5(i,1)*c5(c,1))))))))+sx(c,1)
            work%deriv5(c,i,e)=ieee_fma(ref%dhermite5(i,g+4),work%deriv(c,4,e),ieee_fma(ref%dhermite5(i,4),c5(c,4), &
                 ieee_fma(ref%dhermite5(i,g+3),work%deriv(c,3,e),ieee_fma(ref%dhermite5(i,3),c5(c,3), &
                 ieee_fma(ref%dhermite5(i,g+2),work%deriv(c,2,e),ieee_fma(ref%dhermite5(i,2),c5(c,2), &
                 ieee_fma(ref%dhermite5(i,g+1),work%deriv(c,1,e),ref%dhermite5(i,1)*c5(c,1))))))))
          end do
        end do
      end do

      ! 5.1. Gauge direction of the solid angle: the mean VR normal, along the
      ! vertex winding. The results return in the snx orientation.
      block
        real(r64) :: u(3), v(3)

        qhat=sum(snx,dim=2)
        qhat=qhat/sqrt(sum(qhat**2))
        u=vertex(:,2)-vertex(:,1)
        v=vertex(:,3)-vertex(:,1)
        orientation=sign(1._r64,qhat(1)*(u(2)*v(3)-u(3)*v(2))+qhat(2)*(u(3)*v(1)-u(1)*v(3))+qhat(3)*(u(1)*v(2)-u(2)*v(1)))
        qhat=orientation*qhat
      end block

      block
        use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64
        use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64 => &
             solidangle4_evaluate_solid_angle_integral_fast_r64
        real(r64), parameter :: pi=acos(-1._r64)
        real(r64) :: endpoints(3,2,3)

        associate(txc=>work%txbuf(:,:nclose), rfc=>work%rfc(:,:nclose), troot=>work%troot(:,:nclose), &
             correction=>work%correction(:,:,:nclose), &
             w1=>work%w1(:,:,:nclose), w3=>work%w3(:,:,:nclose), w5=>work%w5(:,:,:nclose), moments=>work%moments(:,:,:nclose), &
             omega=>work%omega(:nclose))
        k=int(work%ptr(nlevel))
        associate(ids=>work%ids)
        do j=1,nclose
          id=ids(k+j)
          txc(1,j)=tx(1,id)
          txc(2,j)=tx(2,id)
          txc(3,j)=tx(3,id)
        end do
        end associate

        ! 5.2-5.3. Find each target-edge root, choose rfc and build the
        ! weights. Nonreal SSQ roots use w1 and the remainders in correction.
        ! The uniform levels give the integrals of t^k over R, R^3 and R^5.
        call linepot_build_ssq_weights_r64(nclose,txc,3_int64,work%edge,ref%legmat,1.e-9_r64, &
             gl5,ref%tgl5,ref%wgl5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,w3,w5,correction,ref%nq)

        ! 5.4. Use the same roots for the solid angle on the GL5 edges and
        ! add 2*pi on self targets. The moments count R in the local frame, where
        ! lengths are alpha times as large.
        endpoints(:,1,:)=vertex(:,[3,1,2])
        endpoints(:,2,:)=vertex
        omega=0
        call solidangle_evaluate_solid_angle_integral_fast_r64(nclose,txc,3_int64,work%edge5,work%deriv5,endpoints, &
             qhat,ref%tgl5,ref%wgl5,ref%legmat5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,omega, &
             ref%nq,ref%uniform,moments,offset_factor/sqrt(2*sum(sw)))
        ! For a parent self target, distinguish the branch near -2*pi on its
        ! own leaf from the branch near zero on the other leaves.
        do j=1,nclose
          if (self(work%ids(work%ptr(nlevel)+j)).and.(npanel==1.or.omega(j)<-pi)) omega(j)=omega(j)+2*pi
        end do
        end associate
      end block

      ! The SLP, DLPn and DLPnn from one harmonic fit: phi=density on the patch
      ! and dphi/dn=0 for the DLP's derivatives, phi=0 and dphi/dn=-density for
      ! the SLP. The z axis of the frame is the gauge direction.
      if (slp.or.dlpn.or.dlpnn.or.stokes.or.helm) then
        block
          use quatapprox, only: qa_lap3d_build_fit_r64, qa_lap3d_fit_nodes, qa_lap3dslp_edge_integration_r64, &
               qa_lap3ddlpn_edge_integration_r64, qa_lap3ddlpnn_edge_integration_r64
          real(r64), parameter :: pi=acos(-1._r64)
          ! Entry k of a symmetric 3 x 3 matrix, by rows of the upper triangle.
          integer, parameter :: row(6)=[1,1,1,2,2,3], col6(6)=[1,2,3,2,3,3]
          real(r64) :: rhs(25,1), phi(25,1), h(6), hr(3,3), back(6,6)
          real(r64) :: rot(3,3), origin(3), alpha, factor, u(3), v(3), e1(3), e3(3), sxt(3,n), snxt(3,n)

          e3=qhat
          origin=(vertex(:,1)+vertex(:,2)+vertex(:,3))/3
          e1=vertex(:,1)-origin
          e1=e1-(e1(1)*e3(1)+e1(2)*e3(2)+e1(3)*e3(3))*e3
          e1=e1/sqrt(sum(e1**2))
          rot(1,:)=e1
          rot(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
          rot(3,:)=e3
          factor=0
          do i=1,n
            u=sx(:,i)-origin
            factor=factor+(u(1)*e3(1)+u(2)*e3(2)+u(3)*e3(3))
          end do
          origin=origin+factor/n*e3
          alpha=offset_factor/sqrt(2*sum(sw))
          do i=1,n
            u=sx(:,i)-origin
            v=snx(:,i)
            sxt(:,i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
            snxt(:,i)=orientation*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
          end do
          do e=1,3
            do i=1,g
              u=work%edge(:,i,e)-origin
              v=work%deriv(:,i,e)
              work%local_edge(:,(e-1)*g+i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
              work%local_deriv(:,(e-1)*g+i)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
            end do
          end do
          if (stokes) then
            ! The rows of rot act on the tangents, density and targets.
            block
              use quatapprox, only: qa_sto3d_build_fit_r64, qa_sto3d_edge_integration_r64
              real(r64) :: ru(3,n), rv(3,n), f(3,n,1), cf(3,0:3,25,1), ef(3,0:3,nbd,1), vf(5,nbd,1)

              do i=1,n
                u=alpha*rts(:,i)
                v=alpha*rps(:,i)
                ru(:,i)=rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3)
                rv(:,i)=rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3)
                f(:,i,1)=rot(:,1)*sigma(1,i)+rot(:,2)*sigma(2,i)+rot(:,3)*sigma(3,i)
              end do
              hr=alpha*rot
              associate(t=>work%txbuf, s=>work%txt)
              do j=1,nclose
                u(1)=t(1,j)-origin(1)
                u(2)=t(2,j)-origin(2)
                u(3)=t(3,j)-origin(3)
                s(1,j)=hr(1,1)*u(1)+hr(1,2)*u(2)+hr(1,3)*u(3)
                s(2,j)=hr(2,1)*u(1)+hr(2,2)*u(2)+hr(2,3)*u(3)
                s(3,j)=hr(3,1)*u(1)+hr(3,2)*u(2)+hr(3,3)*u(3)
              end do
              end associate
              if (traction) then
                k=int(work%ptr(nlevel))
                associate(ids=>work%ids, s=>work%tnxbuf)
                do j=1,nclose
                  id=ids(k+j)
                  s(1,j)=rot(1,1)*tnx(1,id)+rot(1,2)*tnx(2,id)+rot(1,3)*tnx(3,id)
                  s(2,j)=rot(2,1)*tnx(1,id)+rot(2,2)*tnx(2,id)+rot(2,3)*tnx(3,id)
                  s(3,j)=rot(3,1)*tnx(1,id)+rot(3,2)*tnx(2,id)+rot(3,3)*tnx(3,id)
                end do
                end associate
              end if
              call qa_sto3d_build_fit_r64(ikernel,sxt,snxt,ru,rv,work%local_edge,work%local_deriv,ref%du,ref%dv, &
                   ref%edge_p,1,f,cf,ef,vf)
              call qa_sto3d_edge_integration_r64(ikernel,nclose,work%txt,work%tnxbuf,work%local_edge,work%local_deriv,1, &
                   cf,ef,vf,ref%tgl5,work%rfc,work%troot,depth,work%correction,work%w1,work%omega,work%potbuf, &
                   work%moments)
              factor=orientation/(4*pi)
              if (sto_slp) factor=1/(8*pi*alpha)
              if (sto_slpn) factor=1/(4*pi)
              if (sto_dlpn) factor=orientation*alpha/(4*pi)
              hr=factor*rot
              k=int(work%ptr(nlevel))
              associate(ids=>work%ids, buf=>work%potbuf)
              do j=1,nclose
                id=ids(k+j)
                u=buf(3*j-2:3*j)
                pot(1,id)=hr(1,1)*u(1)+hr(2,1)*u(2)+hr(3,1)*u(3)
                pot(2,id)=hr(1,2)*u(1)+hr(2,2)*u(2)+hr(3,2)*u(3)
                pot(3,id)=hr(1,3)*u(1)+hr(2,3)*u(2)+hr(3,3)*u(3)
              end do
              end associate
            end block
            exit near
          end if
          if (helm) then
            ! Laplace rows for the ten unit densities, then the smooth factors
            ! and remainder of the split, both in the local frame, where the
            ! wavenumber is zpars(1)/alpha.
            block
              use lp_helm3d_close_mod, only: lp_helm3dslp_split_apply_r64 => lp4_helm3dslp_split_apply_r64, &
                   lp_helm3ddlp_split_apply_r64 => lp4_helm3ddlp_split_apply_r64, &
                   lp_helm3dslpn_split_apply_r64 => lp4_helm3dslpn_split_apply_r64, &
                   lp_helm3ddlpn_split_apply_r64 => lp4_helm3ddlpn_split_apply_r64
              real(r64) :: rhs10(25,n), phi10(25,n), rows(nout,n,nclose), rowsd(n,merge(nclose,1_int64,dlpn)), swt(n)
              complex(r64) :: zk, zu(3)

              rhs10=0
              if (slp.or.slpn) then
                do i=1,n
                  rhs10(n+i,i)=-1
                end do
              else
                do i=1,n
                  rhs10(i,i)=1
                end do
                rhs10(2*n+1:,:)=ref%edge_p(qa_lap3d_fit_nodes,:)
              end if
              call qa_lap3d_build_fit_r64(sxt,snxt,work%local_edge,n,rhs10,phi10)
              hr=alpha*rot
              associate(t=>work%txbuf, s=>work%txt)
              do j=1,nclose
                u(1)=t(1,j)-origin(1)
                u(2)=t(2,j)-origin(2)
                u(3)=t(3,j)-origin(3)
                s(1,j)=hr(1,1)*u(1)+hr(1,2)*u(2)+hr(1,3)*u(3)
                s(2,j)=hr(2,1)*u(1)+hr(2,2)*u(2)+hr(2,3)*u(3)
                s(3,j)=hr(3,1)*u(1)+hr(3,2)*u(2)+hr(3,3)*u(3)
              end do
              end associate
              if (slp.or.dlp) then
                call qa_lap3dslp_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi10,ref%tgl5, &
                     work%w1,work%omega,rows,work%moments)
              else if (slpn) then
                call qa_lap3ddlpn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi10,ref%tgl5, &
                     w1=work%w1,omega=work%omega,grad=rows,moments=work%moments)
              else
                call qa_lap3ddlpn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi10,ref%tgl5, &
                     work%rfc,work%troot,work%correction,work%w1,work%omega,rows,work%moments)
                call qa_lap3dslp_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi10, &
                     ref%tgl5,work%w1,work%omega,rowsd,work%moments)
              end if
              zk=zpars(1)/alpha
              swt=alpha**2*sw
              if (slp) then
                call lp_helm3dslp_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                     rows,rowsd,zsigma,work%zpotbuf)
                factor=1/(4*pi*alpha)
              else if (dlp) then
                call lp_helm3ddlp_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                     rows,rowsd,zsigma,work%zpotbuf)
                factor=orientation/(4*pi)
              else if (slpn) then
                call lp_helm3dslpn_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                     rows,rowsd,zsigma,work%zpotbuf)
                factor=1/(4*pi)
              else
                call lp_helm3ddlpn_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                     rows,rowsd,zsigma,work%zpotbuf)
                factor=orientation*alpha/(4*pi)
              end if
              k=int(work%ptr(nlevel))
              hr=factor*rot
              associate(ids=>work%ids, buf=>work%zpotbuf)
              if (nout==1) then
                do j=1,nclose
                  zpot(1,ids(k+j))=factor*buf(j)
                end do
              else
                do j=1,nclose
                  id=ids(k+j)
                  zu=buf(3*j-2:3*j)
                  zpot(1,id)=hr(1,1)*zu(1)+hr(2,1)*zu(2)+hr(3,1)*zu(3)
                  zpot(2,id)=hr(1,2)*zu(1)+hr(2,2)*zu(2)+hr(3,2)*zu(3)
                  zpot(3,id)=hr(1,3)*zu(1)+hr(2,3)*zu(2)+hr(3,3)*zu(3)
                end do
              end if
              end associate
            end block
            exit near
          end if
          rhs=0
          if (slp) then
            do i=1,n
              rhs(n+i,1)=-sigma(1,i)
            end do
          else
            do i=1,n
              rhs(i,1)=sigma(1,i)
              do k=1,size(qa_lap3d_fit_nodes)
                rhs(2*n+k,1)=rhs(2*n+k,1)+ref%edge_p(qa_lap3d_fit_nodes(k),i)*sigma(1,i)
              end do
            end do
          end if
          call qa_lap3d_build_fit_r64(sxt,snxt,work%local_edge,1,rhs,phi)

          hr=alpha*rot
          associate(t=>work%txbuf, s=>work%txt)
          do j=1,nclose
            u(1)=t(1,j)-origin(1)
            u(2)=t(2,j)-origin(2)
            u(3)=t(3,j)-origin(3)
            s(1,j)=hr(1,1)*u(1)+hr(1,2)*u(2)+hr(1,3)*u(3)
            s(2,j)=hr(2,1)*u(1)+hr(2,2)*u(2)+hr(2,3)*u(3)
            s(3,j)=hr(3,1)*u(1)+hr(3,2)*u(2)+hr(3,3)*u(3)
          end do
          end associate
          if (slp) then
            call qa_lap3dslp_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,phi,ref%tgl5, &
                 work%w1,work%omega,work%potbuf,work%moments)
            factor=1/(4*pi*alpha)
            k=int(work%ptr(nlevel))
            associate(ids=>work%ids, buf=>work%potbuf)
            do j=1,nclose
              pot(1,ids(k+j))=factor*buf(j)
            end do
            end associate
          else if (dlpn) then
            call qa_lap3ddlpn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,phi,ref%tgl5, &
                 work%rfc,work%troot,work%correction,work%w1,work%omega,work%potbuf,work%moments)
            hr=orientation*alpha/(4*pi)*rot
            k=int(work%ptr(nlevel))
            associate(ids=>work%ids, buf=>work%potbuf)
            do j=1,nclose
              id=ids(k+j)
              u=buf(3*j-2:3*j)
              pot(1,id)=hr(1,1)*u(1)+hr(2,1)*u(2)+hr(3,1)*u(3)
              pot(2,id)=hr(1,2)*u(1)+hr(2,2)*u(2)+hr(3,2)*u(3)
              pot(3,id)=hr(1,3)*u(1)+hr(2,3)*u(2)+hr(3,3)*u(3)
            end do
            end associate
          else
            call qa_lap3ddlpnn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,phi,ref%tgl5, &
                 work%rfc,work%troot,work%correction,work%w1,work%omega,work%potbuf,work%moments)
            ! Rotated back, R^T H R, H from xx, xy, xz, yy, yz and zz: column k
            ! of back is the image of entry k.
            do k=1,6
              do i=1,6
                back(i,k)=rot(row(k),row(i))*rot(col6(k),col6(i))
                if (row(k)/=col6(k)) back(i,k)=back(i,k)+rot(col6(k),row(i))*rot(row(k),col6(i))
              end do
            end do
            back=orientation*alpha**2/(4*pi)*back
            k=int(work%ptr(nlevel))
            associate(ids=>work%ids, buf=>work%potbuf)
            do j=1,nclose
              h=back(:,1)*buf(6*j-5)
              do i=2,6
                h=ieee_fma(back(:,i),buf(6*j-6+i),h)
              end do
              pot(:,ids(k+j))=h
            end do
            end associate
          end if
        end block
        exit near
      end if

      ! The close-panel precomputation of rrq16_apply_r64 with the order-4 fit.
      block
        real(r64) :: R(3,3), c(3), alpha, c0(3), u(3), v(3), e1(3), e3(3), lowest, sxt(3,n), f(3,n,1)

        ! 5.5. Construct the local frame and lower the origin below the VR nodes.
        c0=sum(vertex,dim=2)/3
        u=vertex(:,2)-vertex(:,1)
        v=vertex(:,3)-vertex(:,1)
        e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        e3=e3/sqrt(sum(e3**2))
        e1=(vertex(:,1)-c0)/sqrt(sum((vertex(:,1)-c0)**2))
        R(1,:)=e1
        R(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
        R(3,:)=e3
        alpha=offset_factor/sqrt(2*sum(sw))
        lowest=huge(1._r64)
        do i=1,n
          lowest=min(lowest,e3(1)*(sx(1,i)-c0(1))+e3(2)*(sx(2,i)-c0(2))+e3(3)*(sx(3,i)-c0(3)))
        end do
        c=c0-offset_factor*max(0._r64,-lowest)*e3
        frame=[R(:,1),R(:,2),R(:,3),c,alpha]

        ! 5.6. Fit this density once at the local VR4 nodes: build the
        ! quaternion fit matrix, factor its adjoint and solve.
        do i=1,n
          u=sx(:,i)-c
          sxt(:,i)=alpha*(R(:,1)*u(1)+R(:,2)*u(2)+R(:,3)*u(3))
        end do
        if (slpn) then
          do i=1,n
            v=-orientation*sigma(1,i)*snx(:,i)
            f(:,i,1)=R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3)
          end do
          call qa_lap3dslpn_build_fit_r64(sxt,1,f,a)
        else
          call qa_lap3ddlp_build_fit_r64(sxt,work%src(:,10),a(:,:,1))
        end if

        ! 5.7. Pack the base GL nodes of all three edges in the patch frame.
        do e=1,3
          do i=1,g
            u=work%edge(:,i,e)-c
            v=work%deriv(:,i,e)
            work%local_edge(:,(e-1)*g+i)=alpha*(R(:,1)*u(1)+R(:,2)*u(2)+R(:,3)*u(3))
            work%local_deriv(:,(e-1)*g+i)=alpha*(R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3))
          end do
        end do
      end block

      ! 6. Evaluate the Laplace DLP or SLPn at the packed near and self targets.
      block
        use quatapprox, only: qa_lap3ddlp_edge_integration_r64, qa_lap3dslpn_edge_integration_r64
        real(r64), parameter :: pi=acos(-1._r64)
        real(r64) :: rot(3,3), hr(3,3), origin(3), alpha, r(3)

        rot(:,1)=frame(1:3)
        rot(:,2)=frame(4:6)
        rot(:,3)=frame(7:9)
        origin=frame(10:12)
        alpha=frame(13)

        ! 6.1. Move the targets to the local frame.
        hr=alpha*rot
        associate(t=>work%txbuf, s=>work%txt)
        do j=1,nclose
          r(1)=t(1,j)-origin(1)
          r(2)=t(2,j)-origin(2)
          r(3)=t(3,j)-origin(3)
          s(1,j)=hr(1,1)*r(1)+hr(1,2)*r(2)+hr(1,3)*r(3)
          s(2,j)=hr(2,1)*r(1)+hr(2,2)*r(2)+hr(2,3)*r(3)
          s(3,j)=hr(3,1)*r(1)+hr(3,2)*r(2)+hr(3,3)*r(3)
        end do
        end associate
        if (slpn) then
          call qa_lap3dslpn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,a,ref%tgl5, &
               work%w1,work%omega,work%potbuf,work%moments)
          hr=-1/(4*pi)*rot
          k=int(work%ptr(nlevel))
          associate(ids=>work%ids, buf=>work%potbuf)
          do j=1,nclose
            id=ids(k+j)
            r=buf(3*j-2:3*j)
            pot(1,id)=hr(1,1)*r(1)+hr(2,1)*r(2)+hr(3,1)*r(3)
            pot(2,id)=hr(1,2)*r(1)+hr(2,2)*r(2)+hr(3,2)*r(3)
            pot(3,id)=hr(1,3)*r(1)+hr(2,3)*r(2)+hr(3,3)*r(3)
          end do
          end associate
          exit near
        end if

        ! 6.2. The edge integrals of the translated fields over R and the solid
        ! angle's term. Integration by parts leaves 1/R alone, so the weights
        ! w1 need no remainder.
        call qa_lap3ddlp_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,a,ref%tgl5, &
             work%w1,work%omega,work%potbuf,work%moments)
        orientation=-orientation/(4*pi)
        k=int(work%ptr(nlevel))
        associate(ids=>work%ids, buf=>work%potbuf)
        do j=1,nclose
          pot(1,ids(k+j))=orientation*buf(j)
        end do
        end associate
      end block
    end block near
    end associate

    if (npanel>1) then
      if (helm) then
        work%har_zsum(:nout*m)=work%har_zsum(:nout*m)+reshape(zpot,[nout*m])
      else
        work%har_sum(:nout*m)=work%har_sum(:nout*m)+reshape(pot,[nout*m])
      end if
    end if
    end do panels

    if (npanel>1) then
      if (helm) then
        zpot=reshape(work%har_zsum(:nout*m),[int(nout,int64),m])
      else
        pot=reshape(work%har_sum(:nout*m),[int(nout,int64),m])
      end if
    end if
  end subroutine rrq4_apply_r64

  ! Matrix for one VR4 source patch and the m supplied targets.
  ! Supply A for a real kernel or zA for a complex kernel. Components
  ! vary fastest, matching sigma(nin,10) and pot(nout,m) in rrq4_apply_r64.
  ! Entry ((i-1)*nout+b, (j-1)*nin+a) maps component a at source node j
  ! to component b at target i. Laplace DLP and SLP use nin=nout=1 and A(m,10).
  ! Laplace SLPn and DLPn use nin=1, nout=3 and A(3*m,10) in xyz order per target.
  ! Laplace DLPnn uses nin=1, nout=6 and A(6*m,10) in xx, xy, xz, yy, yz, zz order.
  ! Helmholtz SLP and DLP use nin=nout=1, complex wavenumber zpars(1) and zA(m,10).
  ! Helmholtz SLPn and DLPn use nin=1, nout=3, zpars(1) and zA(3*m,10) in xyz order per target.
  ! Stokes SLP, DLP, SLPn and DLPn use nin=nout=3 and A(3*m,30) with xyz components at each node.
  ! Stokes SLPn and DLPn require tnx(3,m) and return traction. Stokes SLP uses unit viscosity.
  ! Assemble mid, near and self rows in the original target order.
  subroutine rrq4_matrix_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                             nin, nout, ref, work, timeinfo, info, &
                             A, zA, rpars, zpars, tnx, &
                             r_vert, sxbd, sxbd_deriv)
    use lp_lap3d_mod, only: lp_lap3ddlp_paired_matrix_r64, lp_lap3dslp_paired_matrix_r64, &
         lp_lap3dslpn_paired_matrix_r64, lp_lap3ddlpn_paired_matrix_r64, lp_lap3ddlpnn_paired_matrix_r64
    use lp_sto3d_mod, only: lp_sto3ddlp_paired_matrix_r64, lp_sto3dslp_paired_matrix_r64, &
         lp_sto3dslpn_paired_matrix_r64, lp_sto3ddlpn_paired_matrix_r64
    integer, intent(in) :: ikernel, nin, nout
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in), target :: self(m)
    real(r64), intent(in) :: sx(3,10), snx(3,10), sw(10)
    real(r64), intent(in) :: rts(3,10), rps(3,10)
    type(rrq4_reference), intent(in) :: ref
    type(rrq4_workspace), intent(inout) :: work
    real(r64), intent(inout) :: timeinfo(10)
    integer, intent(out) :: info

    real(r64), intent(out), optional, target :: A(nout*m,nin*10)
    complex(r64), intent(out), optional, target :: zA(nout*m,nin*10)
    real(r64), intent(in), optional :: rpars(:)
    complex(r64), intent(in), optional :: zpars(:)
    real(r64), intent(in), optional :: tnx(3,m)
    real(r64), intent(in), optional :: r_vert(3,3), sxbd(:,:,:), sxbd_deriv(:,:,:)
    integer(int64), parameter :: batch=256
    integer(int64) :: nclose
    logical :: helm
    logical :: dlp, slp, slpn, dlpn, dlpnn, stokes, sto_dlp, sto_slp, sto_slpn, sto_dlpn, traction
    ! The panels of a HAR patch, as in rrq16_mod.
    integer :: npanel, ipanel, leaf, i, b, p, e, k, idx, level, rule(nlevel)
    integer :: depth(maxpanel), cut_edge(maxpanel-1,maxpanel), branch(maxpanel-1,maxpanel), longest(maxpanel)
    real(r64) :: normal_ratio(maxpanel), eta(maxpanel), corner(3,3), corner_normal(3,3), gap2(3), chord2(3), height(nv)
    real(r64) :: geo(9,nv,maxpanel), samples(9,nv), at(9,3), child_jac(2,2), u(3), v(3), cross(3), area, orient
    real(r64) :: px(3,nv), pnx(3,nv), pw(nv), pts(3,nv), pps(3,nv)
    logical, allocatable, target :: leaf_self(:)
    type(c_ptr) :: pself
    real(r64) :: har_P(nv,nv)
    real(r64), pointer, contiguous :: leaf_rows(:,:)
    integer :: nrow
    integer(int64) :: j
    ! The Laplace rows, nlap per target: A, or for a Helmholtz kernel lap, with
    ! x, y, z and the DLP for its DLPn. The Stokes kernels write A.
    real(r64), pointer, contiguous :: Arows(:,:)
    real(r64), allocatable, target :: lap(:)
    integer :: nlap
    external :: dgemm

    ! 1. Check ikernel, component counts and the required inputs and outputs.
    ! The Laplace kernels take no parameters. The Helmholtz ones share the
    ! Laplace flags up to step 8.
    helm=ikernel>=RRQ4_HELM3DDLP.and.ikernel<=RRQ4_HELM3DDLPN
    dlp=ikernel==RRQ4_LAP3DDLP.or.ikernel==RRQ4_HELM3DDLP
    slp=ikernel==RRQ4_LAP3DSLP.or.ikernel==RRQ4_HELM3DSLP
    slpn=ikernel==RRQ4_LAP3DSLPN.or.ikernel==RRQ4_HELM3DSLPN
    dlpn=ikernel==RRQ4_LAP3DDLPN.or.ikernel==RRQ4_HELM3DDLPN
    dlpnn=ikernel==RRQ4_LAP3DDLPNN
    sto_dlp=ikernel==RRQ4_STO3DDLP
    sto_slp=ikernel==RRQ4_STO3DSLP
    sto_slpn=ikernel==RRQ4_STO3DSLPN
    sto_dlpn=ikernel==RRQ4_STO3DDLPN
    traction=sto_slpn.or.sto_dlpn
    stokes=sto_dlp.or.sto_slp.or.traction
    info=-3
    if (.not.(dlp.or.slp.or.slpn.or.dlpn.or.dlpnn.or.stokes)) return
    rule=mid_rule(:,ikernel)
    if (helm) then
      if (present(A).or..not.present(zA).or..not.present(zpars)) return
      if (size(zpars)==0) return
      if (.not.ieee_is_finite(real(zpars(1),r64)).or..not.ieee_is_finite(aimag(zpars(1)))) return
    else
      if (.not.present(A).or.present(zA)) return
    end if
    if (stokes) then
      if (nin/=3.or.nout/=3.or.(traction.and..not.present(tnx))) return
    else
      if (nin/=1.or.nout/=merge(6,merge(3,1,slpn.or.dlpn),dlpnn)) return
    end if
    nlap=merge(4,nout,helm.and.dlpn)
    if (helm) then
      call move_alloc(work%lap,lap)
      if (allocated(lap)) then
        if (size(lap,kind=int64)<nlap*m*nv) deallocate(lap)
      end if
      if (.not.allocated(lap)) then
        allocate(lap(nlap*m*nv),stat=info)
        if (info/=0) return
      end if
      Arows(1:nlap*m,1:nv)=>lap
    else
      Arows=>A
    end if

    ! Prepare source geometry only. Regular patches keep the original input arrays.
    npanel=1
    depth(1)=0
    do idx=1,int(nv)
      geo(1:3,idx,1)=sx(:,idx)-sx(:,1)
      geo(4:6,idx,1)=rts(:,idx)
      geo(7:9,idx,1)=rps(:,idx)
    end do
    info=-1
    i=1
    do while (npanel<maxpanel)
      ! Rate the root once, then only the two children of the last cut.
      do b=1,min(npanel,2)
        p=merge(i,npanel,b==1)
        do idx=1,3
          at(:,idx)=0
          do j=1,nv,5
            at(:,idx)=ieee_fma(geo(:,j+4,p),ref%corners(idx,j+4),ieee_fma(geo(:,j+3,p),ref%corners(idx,j+3), &
                 ieee_fma(geo(:,j+2,p),ref%corners(idx,j+2),ieee_fma(geo(:,j+1,p),ref%corners(idx,j+1), &
                 ieee_fma(geo(:,j,p),ref%corners(idx,j),at(:,idx))))))
          end do
          corner(:,idx)=at(1:3,idx)
          u=at(4:6,idx)
          v=at(7:9,idx)
          cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
          area=sqrt(cross(1)**2+cross(2)**2+cross(3)**2)
          if (.not.ieee_is_finite(area).or.area<=0) return
          corner_normal(:,idx)=cross/area
        end do
        do idx=1,3
          k=mod(idx+1,3)+1
          gap2(idx)=sum((corner_normal(:,idx)-corner_normal(:,k))**2)
          chord2(idx)=sum((corner(:,idx)-corner(:,k))**2)
        end do
        if (.not.all(ieee_is_finite(chord2)).or.minval(chord2)<=0) return
        longest(p)=maxloc(chord2,dim=1)
        normal_ratio(p)=maxval(gap2)/har_normal_gap**2

        ! Eta is the maximum distance to the corner plane divided by the
        ! shortest altitude. It and normal_ratio are kept squared: they only
        ! take part in comparisons.
        u=corner(:,2)-corner(:,1)
        v=corner(:,3)-corner(:,1)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=cross(1)**2+cross(2)**2+cross(3)**2
        if (.not.ieee_is_finite(area).or.area<=0) return
        ! The distances times the normal's length, also at the edge midpoints.
        do idx=1,int(nv)
          height(idx)=cross(1)*(geo(1,idx,p)-corner(1,1))+cross(2)*(geo(2,idx,p)-corner(2,1))+cross(3)*(geo(3,idx,p)-corner(3,1))
        end do
        gap2=0
        do idx=1,int(nv),5
          gap2=gap2+ieee_fma(ref%edge_mid(:,idx+4),height(idx+4),ieee_fma(ref%edge_mid(:,idx+3),height(idx+3), &
               ieee_fma(ref%edge_mid(:,idx+2),height(idx+2),ieee_fma(ref%edge_mid(:,idx+1),height(idx+1), &
               ref%edge_mid(:,idx)*height(idx)))))
        end do
        eta(p)=(max(maxval(abs(height)),maxval(abs(gap2)))/area)**2*chord2(longest(p))
        if (.not.ieee_is_finite(eta(p))) return
      end do

      ! Resolve excessive normal variation before selecting a leaf by eta.
      i=maxloc(normal_ratio(:npanel),dim=1)
      if (normal_ratio(i)<=1._r64) then
        i=maxloc(eta(:npanel),dim=1)
        if (eta(i)<=har_eta**2) exit
      end if
      e=longest(i)

      ! Rotate the longest edge to 3->1 before applying the canonical maps.
      samples=geo(:,ref%cycle_vr(:,e),i)

      ! Keep the sequence of cyclic shifts and child maps for density transfer.
      level=depth(i)+1
      npanel=npanel+1
      cut_edge(:level-1,npanel)=cut_edge(:level-1,i)
      branch(:level-1,npanel)=branch(:level-1,i)
      do b=1,2
        p=merge(i,npanel,b==1)
        depth(p)=level
        cut_edge(level,p)=e
        branch(level,p)=b
        geo(:,:,p)=matmul(samples,transpose(ref%transfer(:,:,b)))
        do k=1,2
          child_jac(:,k)=ref%cycle_jac(:,1,e)*ref%child_jac(1,k,b)+ref%cycle_jac(:,2,e)*ref%child_jac(2,k,b)
        end do
        do idx=1,int(nv)
          u=geo(4:6,idx,p)
          v=geo(7:9,idx,p)
          geo(4:6,idx,p)=child_jac(1,1)*u+child_jac(2,1)*v
          geo(7:9,idx,p)=child_jac(1,2)*u+child_jac(2,2)*v
        end do
      end do
    end do

    pself=c_loc(self)
    orient=0
    if (npanel>1) then
      ! Preserve the supplied normal orientation on all leaves.
      do idx=1,int(nv)
        u=rts(:,idx)
        v=rps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      ! The leaves see no self targets: a target on the parent can be well
      ! separated from a leaf. A or zA holds one leaf's rows at a time.
      allocate(leaf_self(m),stat=info)
      if (info/=0) return
      leaf_self=.false.
      pself=c_loc(leaf_self)
      ! One column per source node, the real and imaginary parts of zA in turn.
      nrow=nin*nout*int(m)
      if (helm) then
        nrow=2*nrow
        call c_f_pointer(c_loc(zA),leaf_rows,[nrow,int(nv)])
      else
        leaf_rows(1:nrow,1:nv)=>A
      end if
      if (allocated(work%har_sum)) then
        if (size(work%har_sum,kind=int64)<nrow*nv) deallocate(work%har_sum)
      end if
      if (.not.allocated(work%har_sum)) then
        allocate(work%har_sum(nrow*nv),stat=info)
        if (info/=0) return
      end if
      work%har_sum(:nrow*nv)=0
    end if
    info=0

    panels: do ipanel=1,npanel
    leaf=merge(0,ipanel,npanel==1)

    if (npanel==1) then
      px=sx
      pnx=snx
      pw=sw
      pts=rts
      pps=rps
    else
      info=-1
      do idx=1,int(nv)
        px(:,idx)=geo(1:3,idx,ipanel)+sx(:,1)
        pts(:,idx)=geo(4:6,idx,ipanel)
        pps(:,idx)=geo(7:9,idx,ipanel)
        u=pts(:,idx)
        v=pps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=sqrt(sum(cross**2))
        if (.not.ieee_is_finite(area).or.area<=0) return
        pnx(:,idx)=cross*(orient/area)
        pw(idx)=ref%vr_w(idx)*area
      end do
      info=0

      ! Follow the same cyclic shifts and child maps as the leaf geometry.
      har_P(:,ref%cycle_vr(:,cut_edge(1,ipanel)))=ref%transfer(:,:,branch(1,ipanel))
      do level=2,depth(ipanel)
        har_P=matmul(ref%transfer(:,:,branch(level,ipanel)),har_P(ref%cycle_vr(:,cut_edge(level,ipanel)),:))
      end do
    end if

    associate(sx=>px, snx=>pnx, sw=>pw, rts=>pts, rps=>pps)

    ! 2. Classify the supplied targets as in the apply, by the positions relative to the
    ! first node and the tangents there.
    do j=1,int(nv)
      work%src(j,1:3)=sx(:,j)-sx(:,1)
      work%src(j,4:6)=rts(:,j)
      work%src(j,7:9)=rps(:,j)
    end do
    block
      use patchgeom, only: pg_route_r64, bernstein_rho, bernstein_rho_off
      integer(int64) :: counts(nlevel+2)
      real(r64), target :: surface(3,4)
      real(r64) :: rt(3), rp(3), cross(3), det, z(nv), a(nv), b(nv), points(3,6), rho(nlevel)
      logical :: thin
      integer :: l

      if (allocated(work%group)) then
        if (size(work%ids,kind=int64)<m) deallocate(work%group,work%ids)
      end if
      if (.not.allocated(work%group)) then
        allocate(work%group((nlevel+3)*(m+3)),work%ids(m),stat=info)
        if (info/=0) return
      end if
      thin=dlp.or.sto_dlp.or.sto_slpn
      rho=bernstein_rho(:,ikernel)
      det=1
      if (thin) then
        rt=work%src(1,4:6)
        rp=work%src(1,7:9)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        det=sqrt(sum(cross**2))
        surface(:,1)=[rp(2)*cross(3)-rp(3)*cross(2),rp(3)*cross(1)-rp(1)*cross(3),rp(1)*cross(2)-rp(2)*cross(1)]/det**2
        surface(:,2)=[cross(2)*rt(3)-cross(3)*rt(2),cross(3)*rt(1)-cross(1)*rt(3),cross(1)*rt(2)-cross(2)*rt(1)]/det**2
        surface(:,3)=cross/(off_height*det*sqrt(0.5_r64*det))
        z=work%src(:,1)*surface(1,3)+work%src(:,2)*surface(2,3)+work%src(:,3)*surface(3,3)
        do l=1,3
          surface(l,4)=sum(ref%curvature(:,l)*z)
        end do
        ! The quadric leaves out the patch's cubic terms, which grow as the cube
        ! of the distance. Where they pass 1.5 times the height allowed at
        ! sqrt(1.5 area), the test says nothing and every target takes the
        ! wider cutoffs.
        a=work%src(:,1)*surface(1,1)+work%src(:,2)*surface(2,1)+work%src(:,3)*surface(3,1)
        b=work%src(:,1)*surface(1,2)+work%src(:,2)*surface(2,2)+work%src(:,3)*surface(3,2)
        z=(z-a*(surface(1,4)*a+surface(2,4)*b)-surface(3,4)*b**2)**2
        if (.not.ref%cubic*(sum(z(:5))+sum(z(6:)))<=2.25_r64) then
          thin=.false.
          rho=bernstein_rho_off(:,ikernel)
        end if
      end if
      points=0
      do i=1,int(nv)
        do l=1,3
          points(:,l)=points(:,l)+work%src(i,1:3)*ref%corners(l,i)
          points(:,l+3)=points(:,l+3)+work%src(i,1:3)*ref%edge_mid(l,i)
        end do
      end do
      call pg_route_r64(m,tx,tnx,sx(:,1),pself,points,rho,bernstein_rho_off(:,ikernel), &
           merge(c_loc(surface),c_null_ptr,thin),1/(0.75_r64*det),merge(off_tilt,1._r64,sto_slpn),work%group,counts,work%ids)
      work%ptr(0)=0
      do l=1,nlevel+2
        work%ptr(l)=work%ptr(l-1)+counts(l)
      end do
    end block

    ! 3. Build the mid geometry of the levels with targets, as in the apply with unit
    ! density.
    block
      use patchgeom, only: pg_interpolate_r64
      integer :: j, k, lev, l, c, ja, jb
      integer(int64) :: lo
      real(r64) :: rt(3), rp(3), cross(3), orient
      real(r64) :: src(4:7,nv), se(8,nhe), so(8,nho), he(3,nve+nv), ho(3,nvo+nv), even(nhe+1,3), odd(nho,3)

      if (.not.allocated(work%mid_sx)) then
        allocate(work%mid_sx(3,ref%mid(nrule)),work%mid_snx(3,ref%mid(nrule)), &
                 work%mid_sw(ref%mid(nrule)),work%mid_one(ref%mid(nrule)),work%mid_rho(3,ref%mid(nrule)), &
                 work%mid_pack(8,ref%mid(nrule)),stat=info)
        if (info/=0) return
        work%mid_one=1
      end if

      ! Center positions before interpolation. Choose one orientation for the
      ! whole patch so the refined normals agree with the supplied VR normals.
      orient=0
      do j=1,int(nv)
        rt=rts(:,j)
        rp=rps(:,j)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        orient=orient+dot_product(cross,snx(:,j))
        src(4:6,j)=cross
        src(7,j)=1
      end do
      info=-1
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      ! Degree-4 positions, then N and the density, by their even and odd parts.
      do j=1,int(nvo)
        ja=ref%pair_a(j,0)
        jb=ref%pair_b(j,0)
        rt=sx(:,ja)-sx(:,1)
        rp=sx(:,jb)-sx(:,1)
        he(:,j)=rt+rp
        ho(:,j)=rt-rp
        he(:,nve+j)=rts(:,ja)+rps(:,jb)
        ho(:,nvo+j)=rts(:,ja)-rps(:,jb)
        he(:,2*nve+j)=rts(:,jb)+rps(:,ja)
        ho(:,nvo+nve+j)=rts(:,jb)-rps(:,ja)
      end do
      do j=int(nvo)+1,int(nve)
        ja=ref%pair_a(j,0)
        he(:,j)=sx(:,ja)-sx(:,1)
        he(:,nve+j)=rts(:,ja)+rps(:,ja)
        ho(:,nvo+j)=rts(:,ja)-rps(:,ja)
      end do
      ! Small products as loops: a library matmul costs more than its sums.
      ! Fused, the three columns side by side.
      even=0
      odd=0
      do j=1,int(nve+nv),4
        do c=1,3
          do k=1,int(nhe)+1
            even(k,c)=ieee_fma(ref%mid_hermite_even(k,j+3),he(c,j+3),ieee_fma(ref%mid_hermite_even(k,j+2),he(c,j+2), &
                 ieee_fma(ref%mid_hermite_even(k,j+1),he(c,j+1),ieee_fma(ref%mid_hermite_even(k,j),he(c,j),even(k,c)))))
          end do
        end do
      end do
      do j=1,int(nvo+nv),7
        do c=1,3
          do k=1,int(nho)
            odd(k,c)=ieee_fma(ref%mid_hermite_odd(k,j+6),ho(c,j+6),ieee_fma(ref%mid_hermite_odd(k,j+5),ho(c,j+5), &
                 ieee_fma(ref%mid_hermite_odd(k,j+4),ho(c,j+4),ieee_fma(ref%mid_hermite_odd(k,j+3),ho(c,j+3), &
                 ieee_fma(ref%mid_hermite_odd(k,j+2),ho(c,j+2),ieee_fma(ref%mid_hermite_odd(k,j+1),ho(c,j+1), &
                 ieee_fma(ref%mid_hermite_odd(k,j),ho(c,j),odd(k,c))))))))
          end do
        end do
      end do
      do j=1,int(nhe)
        se(1:3,j)=even(j,:)
      end do
      do j=1,int(nho)
        so(1:3,j)=odd(j,:)
      end do
      do j=1,int(nvo)
        se(4:7,j)=src(:,ref%pair_a(j,0))+src(:,ref%pair_b(j,0))
        so(4:7,j)=src(:,ref%pair_a(j,0))-src(:,ref%pair_b(j,0))
      end do
      do j=int(nvo)+1,int(nve)
        se(4:7,j)=src(:,ref%pair_a(j,0))
      end do
      ! The apply's sources, level by level. The normals carry
      ! the weights; lp_lap3ddlp_paired_matrix_r64 applies 1/(4 pi).
      info=-2
      do lev=1,nlevel
        l=rule(lev)
        if (work%ptr(lev)==work%ptr(lev-1)) cycle
        lo=ref%mid(l-1)+1
        if (slp.or.slpn.or.sto_slp.or.sto_slpn) then
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(lo:),1._r64, &
               x=work%mid_sx(:,lo:),q=work%mid_sw(lo:),info=k)
        else
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(lo:),orient, &
               x=work%mid_sx(:,lo:),nw=work%mid_snx(:,lo:),info=k)
        end if
        if (k/=0) return
      end do
      info=0
    end block

    ! 4. Multiply the even and odd blocks of the weighted kernel and P for each active level.
    direct: block
      use lp_helm3d_mod, only: lp_helm3ddlp_paired_matrix_r64 => lp4_helm3ddlp_paired_matrix_r64, &
           lp_helm3dslp_paired_matrix_r64 => lp4_helm3dslp_paired_matrix_r64, &
           lp_helm3dslpn_paired_matrix_r64 => lp4_helm3dslpn_paired_matrix_r64, &
           lp_helm3ddlpn_paired_matrix_r64 => lp4_helm3ddlpn_paired_matrix_r64
      use quatapprox, only: qa_gemm
      integer :: lev, l, odd_start, col, c, comp, k
      complex(r64) :: ze, zo
      real(r64) :: tn(3,batch), h(9), hodd(9)
      integer, parameter :: sym(9)=[1,2,3,2,4,5,3,5,6]
      integer(int64) :: first, nt, lo, ns, j, id, nrow, neven, nodd

      if (work%ptr(nlevel)==0) exit direct
      odd_start=ref%neven(0)+1
      neven=ref%neven(0)
      nodd=ref%nodd(0)

      if (allocated(work%potbuf)) then
        if (size(work%txbuf,2,int64)<batch) deallocate(work%txbuf,work%potbuf)
      end if
      if (.not.allocated(work%potbuf)) then
        allocate(work%txbuf(3,batch),work%potbuf(batch),stat=info)
        if (info/=0) return
      end if
      ! The Stokes 3 x 3 blocks are symmetric but for the DLPn's.
      ! The Helmholtz rows keep real and imaginary parts apart.
      comp=merge(merge(9,6,sto_dlpn),merge(2,1,helm)*nout,stokes)
      if (allocated(work%Abuf)) then
        if (size(work%Abuf,1)<comp*batch) deallocate(work%Kbuf,work%Abuf)
      end if
      if (.not.allocated(work%Kbuf)) then
        allocate(work%Kbuf(comp*batch*maxval(ref%mid(1:nrule)-ref%mid(0:nrule-1))),work%Abuf(comp*batch,nv),stat=info)
        if (info/=0) return
      end if

      do lev=1,nlevel
        l=rule(lev)
        lo=ref%mid(l-1)+1
        ns=ref%mid(l)-ref%mid(l-1)
        do first=work%ptr(lev-1)+1,work%ptr(lev),batch
          nt=min(batch,work%ptr(lev)-first+1)
          do j=1,nt
            work%txbuf(:,j)=tx(:,work%ids(first+j-1))-sx(:,1)
          end do

          ! Form sums and differences of independently weighted physical columns.
          ! The two blocks share Kbuf and retain stride nt on the last batch.
          nrow=comp*nt
          if (traction) then
            do j=1,nt
              tn(:,j)=tnx(:,work%ids(first+j-1))
            end do
          end if
          if (helm.and.dlp) then
            call lp_helm3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_sw(lo), &
                 zpars(1),work%factors(1,lev,leaf),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (helm.and.slp) then
            call lp_helm3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_sw(lo), &
                 zpars(1),work%factors(1,lev,leaf),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (helm.and.slpn) then
            call lp_helm3dslpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_sw(lo), &
                 zpars(1),work%factors(1,lev,leaf),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (helm) then
            call lp_helm3ddlpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_sw(lo), &
                 zpars(1),work%factors(1,lev,leaf),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (sto_dlp) then
            call lp_sto3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo), &
                 work%mid_one,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (sto_slp) then
            call lp_sto3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_sw(lo), &
                 ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (sto_slpn) then
            call lp_sto3dslpn_paired_matrix_r64(nt,work%txbuf,tn,ns,work%mid_sx(1,lo),work%mid_sw(lo), &
                 ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (sto_dlpn) then
            call lp_sto3ddlpn_paired_matrix_r64(nt,work%txbuf,tn,ns,work%mid_sx(1,lo),work%mid_snx(1,lo), &
                 work%mid_one,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (dlp) then
            call lp_lap3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo), &
                 work%mid_one,ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (slp) then
            call lp_lap3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_sw(lo), &
                 ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (slpn) then
            call lp_lap3dslpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_sw(lo), &
                 ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (dlpn) then
            call lp_lap3ddlpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo), &
                 work%mid_one,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else
            call lp_lap3ddlpnn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(1,lo),work%mid_snx(1,lo), &
                 work%mid_one,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          end if
          call qa_gemm(nrow,neven,int(ref%neven(l),int64),work%Kbuf,nrow, &
                     ref%mid_p_even(:,:,l),size(ref%mid_p_even,1,int64),work%Abuf,size(work%Abuf,1,int64))
          call qa_gemm(nrow,nodd,int(ref%nodd(l),int64),work%Kbuf(1+nrow*ref%neven(l):),nrow, &
                     ref%mid_p_odd(:,:,l),size(ref%mid_p_odd,1,int64),work%Abuf(:,odd_start:),size(work%Abuf,1,int64))

          if (stokes) then
            do col=1,ref%neven(0)
              do j=1,nt
                id=3*(work%ids(first+j-1)-1)
                if (sto_dlpn) then
                  h=work%Abuf(9*j-8:9*j,col)
                else
                  h=work%Abuf(6*(j-1)+sym,col)
                end if
                hodd=0
                if (col<=ref%nodd(0)) then
                  if (sto_dlpn) then
                    hodd=work%Abuf(9*j-8:9*j,odd_start+col-1)
                  else
                    hodd=work%Abuf(6*(j-1)+sym,odd_start+col-1)
                  end if
                  do c=1,3
                    A(id+1:id+3,3*(ref%pair_b(col,0)-1)+c)=h(3*c-2:3*c)-hodd(3*c-2:3*c)
                  end do
                end if
                do c=1,3
                  A(id+1:id+3,3*(ref%pair_a(col,0)-1)+c)=h(3*c-2:3*c)+hodd(3*c-2:3*c)
                end do
              end do
            end do
            cycle
          end if

          if (helm) then
            do col=1,ref%neven(0)
              do j=1,nt
                id=nout*(work%ids(first+j-1)-1)
                do c=1,nout
                  k=2*(nout*(int(j)-1)+c)-1
                  ze=cmplx(work%Abuf(k,col),work%Abuf(k+1,col),r64)
                  zo=0
                  if (col<=ref%nodd(0)) then
                    zo=cmplx(work%Abuf(k,odd_start+col-1),work%Abuf(k+1,odd_start+col-1),r64)
                    zA(id+c,ref%pair_b(col,0))=ze-zo
                  end if
                  zA(id+c,ref%pair_a(col,0))=ze+zo
                end do
              end do
            end do
            cycle
          end if

          ! Reconstruct the original VR4 columns while scattering target rows.
          do col=1,ref%nodd(0)
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              do c=1,nout
                Arows(id+c,ref%pair_a(col,0))=work%Abuf(nout*(j-1)+c,col)+work%Abuf(nout*(j-1)+c,odd_start+col-1)
                Arows(id+c,ref%pair_b(col,0))=work%Abuf(nout*(j-1)+c,col)-work%Abuf(nout*(j-1)+c,odd_start+col-1)
              end do
            end do
          end do
          do col=ref%nodd(0)+1,ref%neven(0)
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              Arows(id+1:id+nout,ref%pair_a(col,0))=work%Abuf(nout*(j-1)+1:nout*j,col)
            end do
          end do
        end do
      end do
    end block direct

    ! 5. For near and self targets, reconstruct missing vertices and edge data.
    !    Prepare the patch frame, orientation, edge basis and Koornwinder fits once.
    nclose=work%ptr(nlevel+2)-work%ptr(nlevel)
    near: block
      use quatapprox, only: qa_lap3ddlp_build_fit_map_r64
      integer, parameter :: n=int(nv), nf=int(nv), g=int(gl), nbd=3*g
      real(r64), parameter :: offset_factor=1.25_r64
      logical :: have_edge, have_deriv
      integer :: e, i, j, k, c
      real(r64) :: vertex(3,3), bt(3*g,3), dt(3*g,3), c5(3,g)
      real(r64) :: qhat(3), frame(13), orientation
      integer :: depth, nmoment

      if (nclose==0) exit near
      ! Parent boundary data only apply to an unsplit patch.
      have_edge=npanel==1.and.present(sxbd)
      have_deriv=npanel==1.and.present(sxbd_deriv)

      info=-4
      if (have_edge) then
        if (any(shape(sxbd)/=[3,g,3])) return
      end if
      if (have_deriv) then
        if (any(shape(sxbd_deriv)/=[3,g,3])) return
      end if
      info=0

      ! The remainders of 1/R^3 for the DLPn and DLPnn, and of 1/R^5 for the
      ! DLPnn. The other kernels need 1/R alone. moments takes the integrals of
      ! t^k over R, k=0:3, and over R^3 and R^5, k=0:5 or for the Stokes DLPn,
      ! with numerators of higher degree, k=0:7.
      depth=merge(1,0,dlpn.or.dlpnn.or.sto_dlp.or.traction)+merge(1,0,dlpnn.or.sto_dlpn)
      nmoment=4+merge(8,6,sto_dlpn)*depth
      if (allocated(work%omega)) then
        if (size(work%omega,kind=int64)<nclose.or.size(work%moments,1)/=nmoment) &
             deallocate(work%rfc,work%troot,work%correction,work%w1,work%w3,work%w5,work%moments,work%omega)
      end if
      if (allocated(work%txbuf)) then
        if (size(work%txbuf,2,int64)<nclose) deallocate(work%txbuf,work%potbuf)
      end if
      if (.not.allocated(work%txbuf)) then
        allocate(work%txbuf(3,nclose),work%potbuf(nclose),stat=info)
        if (info/=0) return
      end if
      if (.not.allocated(work%omega)) then
        allocate(work%rfc(3,nclose),work%troot(3,nclose),work%correction(depth,3,nclose), &
             work%w1(gl5,3,nclose),work%w3(gl5,3,nclose),work%w5(gl5,3,nclose),work%moments(nmoment,3,nclose), &
             work%omega(nclose),stat=info)
        if (info/=0) return
      end if

      ! The first three columns of src are VR positions relative to sx(:,1).
      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
        ! Small products as loops: a BLAS call costs more than its sums.
        ! Sources outside: the nine sums run side by side, in the same order.
        do i=1,3
          vertex(:,i)=sx(:,1)
        end do
        do j=1,n
          do i=1,3
            vertex(:,i)=vertex(:,i)+work%src(j,1:3)*ref%corners(i,j)
          end do
        end do
      end if

      if (have_edge) then
        work%edge=sxbd
      else
        ! Positions and tangents at the 3g edge nodes, five sources to a
        ! pass over them.
        bt=0
        dt=0
        do c=1,3
          do j=1,n,5
            do i=1,3*g
              bt(i,c)=ieee_fma(ref%edge_p(i,j+4),work%src(j+4,c),ieee_fma(ref%edge_p(i,j+3),work%src(j+3,c), &
                   ieee_fma(ref%edge_p(i,j+2),work%src(j+2,c),ieee_fma(ref%edge_p(i,j+1),work%src(j+1,c), &
                   ieee_fma(ref%edge_p(i,j),work%src(j,c),bt(i,c))))))
            end do
            do i=1,3*g
              dt(i,c)=ieee_fma(ref%edge_dp(i,j+4),work%src(j+4,c),ieee_fma(ref%edge_dp(i,j+3),work%src(j+3,c), &
                   ieee_fma(ref%edge_dp(i,j+2),work%src(j+2,c),ieee_fma(ref%edge_dp(i,j+1),work%src(j+1,c), &
                   ieee_fma(ref%edge_dp(i,j),work%src(j,c),dt(i,c))))))
            end do
          end do
        end do
        do e=1,3
          do i=1,g
            work%edge(:,i,e)=bt((e-1)*g+i,:)+sx(:,1)
          end do
        end do
      end if
      if (have_deriv) then
        work%deriv=sxbd_deriv
      else if (.not.have_edge) then
        do e=1,3
          do i=1,g
            work%deriv(:,i,e)=dt((e-1)*g+i,:)
          end do
        end do
      else
        ! Center before differentiating.
        do e=1,3
          do i=1,g
            work%deriv(:,i,e)=0
            do k=1,g
              work%deriv(:,i,e)=work%deriv(:,i,e)+(sxbd(:,k,e)-sx(:,1))*ref%dgl(i,k)
            end do
          end do
        end do
      end if

      ! The GL5 edges from the GL4 positions and tangents, centered.
      do e=1,3
        do k=1,g
          c5(:,k)=work%edge(:,k,e)-sx(:,1)
        end do
        ! Fused: each node's sum takes the base positions and tangents in
        ! turn, the components side by side.
        do i=1,gl5
          do c=1,3
            work%edge5(c,i,e)=ieee_fma(ref%hermite5(i,g+4),work%deriv(c,4,e),ieee_fma(ref%hermite5(i,4),c5(c,4), &
                 ieee_fma(ref%hermite5(i,g+3),work%deriv(c,3,e),ieee_fma(ref%hermite5(i,3),c5(c,3), &
                 ieee_fma(ref%hermite5(i,g+2),work%deriv(c,2,e),ieee_fma(ref%hermite5(i,2),c5(c,2), &
                 ieee_fma(ref%hermite5(i,g+1),work%deriv(c,1,e),ref%hermite5(i,1)*c5(c,1))))))))+sx(c,1)
            work%deriv5(c,i,e)=ieee_fma(ref%dhermite5(i,g+4),work%deriv(c,4,e),ieee_fma(ref%dhermite5(i,4),c5(c,4), &
                 ieee_fma(ref%dhermite5(i,g+3),work%deriv(c,3,e),ieee_fma(ref%dhermite5(i,3),c5(c,3), &
                 ieee_fma(ref%dhermite5(i,g+2),work%deriv(c,2,e),ieee_fma(ref%dhermite5(i,2),c5(c,2), &
                 ieee_fma(ref%dhermite5(i,g+1),work%deriv(c,1,e),ref%dhermite5(i,1)*c5(c,1))))))))
          end do
        end do
      end do

      ! 5.1. Gauge direction of the solid angle: the mean VR normal, along the
      ! vertex winding. The results return in the snx orientation.
      block
        real(r64) :: u(3), v(3)

        qhat=sum(snx,dim=2)
        qhat=qhat/sqrt(sum(qhat**2))
        u=vertex(:,2)-vertex(:,1)
        v=vertex(:,3)-vertex(:,1)
        orientation=sign(1._r64,qhat(1)*(u(2)*v(3)-u(3)*v(2))+qhat(2)*(u(3)*v(1)-u(1)*v(3))+qhat(3)*(u(1)*v(2)-u(2)*v(1)))
        qhat=orientation*qhat
      end block

      block
        use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64
        use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64 => &
             solidangle4_evaluate_solid_angle_integral_fast_r64
        real(r64), parameter :: pi=acos(-1._r64)
        real(r64) :: endpoints(3,2,3)
        integer(int64) :: j, id

        associate(txc=>work%txbuf(:,:nclose), rfc=>work%rfc(:,:nclose), troot=>work%troot(:,:nclose), &
             correction=>work%correction(:,:,:nclose), &
             w1=>work%w1(:,:,:nclose), w3=>work%w3(:,:,:nclose), w5=>work%w5(:,:,:nclose), moments=>work%moments(:,:,:nclose), &
             omega=>work%omega(:nclose))
        do j=1,nclose
          id=work%ids(work%ptr(nlevel)+j)
          txc(:,j)=tx(:,id)
        end do

        ! 5.2-5.3. Find each target-edge root, choose rfc and build the
        ! weights. Nonreal SSQ roots use w1 and the remainders in correction.
        ! The uniform levels give the integrals of t^k over R, R^3 and R^5.
        call linepot_build_ssq_weights_r64(nclose,txc,3_int64,work%edge,ref%legmat,1.e-9_r64, &
             gl5,ref%tgl5,ref%wgl5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,w3,w5,correction,ref%nq)

        ! 5.4. Use the same roots for the solid angle on the GL5 edges and
        ! add 2*pi on self targets. The moments count R in the local frame, where
        ! lengths are alpha times as large.
        endpoints(:,1,:)=vertex(:,[3,1,2])
        endpoints(:,2,:)=vertex
        omega=0
        call solidangle_evaluate_solid_angle_integral_fast_r64(nclose,txc,3_int64,work%edge5,work%deriv5,endpoints, &
             qhat,ref%tgl5,ref%wgl5,ref%legmat5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,omega, &
             ref%nq,ref%uniform,moments,offset_factor/sqrt(2*sum(sw)))
        ! For a parent self target, distinguish the branch near -2*pi on its
        ! own leaf from the branch near zero on the other leaves.
        do j=1,nclose
          if (self(work%ids(work%ptr(nlevel)+j)).and.(npanel==1.or.omega(j)<-pi)) omega(j)=omega(j)+2*pi
        end do
        end associate
      end block

      ! The SLP, DLPn and DLPnn from the harmonic fit of rrq4_apply_r64, one
      ! column for the unit density at each VR4 node.
      if (slp.or.dlpn.or.dlpnn.or.stokes.or.helm) then
        block
          use quatapprox, only: qa_lap3d_build_fit_r64, qa_lap3d_fit_nodes, qa_lap3dslp_edge_integration_r64, &
               qa_lap3ddlpn_edge_integration_r64, qa_lap3ddlpnn_edge_integration_r64
          real(r64), parameter :: pi=acos(-1._r64)
          ! Entry k of a symmetric 3 x 3 matrix, by rows of the upper triangle.
          integer, parameter :: row(6)=[1,1,1,2,2,3], col6(6)=[1,2,3,2,3,3]
          real(r64) :: rhs(25,n), phi(25,n), h(6), hr(3,3), back(6,6)
          real(r64), allocatable :: rows(:,:,:), rowsd(:,:)
          integer(int64) :: j, id
          real(r64) :: rot(3,3), origin(3), alpha, factor, u(3), v(3), e1(3), e3(3), sxt(3,n), snxt(3,n)

          e3=qhat
          origin=(vertex(:,1)+vertex(:,2)+vertex(:,3))/3
          e1=vertex(:,1)-origin
          e1=e1-(e1(1)*e3(1)+e1(2)*e3(2)+e1(3)*e3(3))*e3
          e1=e1/sqrt(sum(e1**2))
          rot(1,:)=e1
          rot(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
          rot(3,:)=e3
          factor=0
          do i=1,n
            u=sx(:,i)-origin
            factor=factor+(u(1)*e3(1)+u(2)*e3(2)+u(3)*e3(3))
          end do
          origin=origin+factor/n*e3
          alpha=offset_factor/sqrt(2*sum(sw))
          do i=1,n
            u=sx(:,i)-origin
            v=snx(:,i)
            sxt(:,i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
            snxt(:,i)=orientation*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
          end do
          do e=1,3
            do i=1,g
              u=work%edge(:,i,e)-origin
              v=work%deriv(:,i,e)
              work%local_edge(:,(e-1)*g+i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
              work%local_deriv(:,(e-1)*g+i)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
            end do
          end do
          if (stokes) then
            block
              use quatapprox, only: qa_sto3d_edge_translate_r64
              real(r64) :: ru(3,n), rv(3,n), tnt(3,nclose)

              if (allocated(work%txt)) then
                if (size(work%txt,2,int64)<nclose) deallocate(work%txt)
              end if
              if (.not.allocated(work%txt)) allocate(work%txt(3,nclose))
              allocate(rows(9,n,nclose),stat=info)
              if (info/=0) return
              do i=1,n
                u=rts(:,i)
                v=rps(:,i)
                ru(:,i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
                rv(:,i)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
              end do
              hr=alpha*rot
              do j=1,nclose
                id=work%ids(work%ptr(nlevel)+j)
                u=tx(:,id)-origin
                work%txt(:,j)=hr(:,1)*u(1)+hr(:,2)*u(2)+hr(:,3)*u(3)
                if (traction) tnt(:,j)=rot(:,1)*tnx(1,id)+rot(:,2)*tnx(2,id)+rot(:,3)*tnx(3,id)
              end do
              call qa_sto3d_edge_translate_r64(ikernel,nclose,work%txt,tnt,sxt,snxt,ru,rv,work%local_edge,work%local_deriv, &
                   ref%du,ref%dv,ref%edge_p,ref%tgl5,work%rfc,work%troot,depth,work%correction,work%w1,work%omega,rows, &
                   work%moments)
              factor=orientation/(4*pi)
              if (sto_slp) factor=1/(8*pi*alpha)
              if (sto_slpn) factor=1/(4*pi)
              if (sto_dlpn) factor=orientation*alpha/(4*pi)
              ! Rotated back, R^T B R.
              hr=factor*rot
              do j=1,nclose
                id=3*(work%ids(work%ptr(nlevel)+j)-1)
                do i=1,n
                  do k=1,3
                    u=rows(1:3,i,j)*rot(1,k)+rows(4:6,i,j)*rot(2,k)+rows(7:9,i,j)*rot(3,k)
                    A(id+1:id+3,3*(i-1)+k)=u(1)*hr(1,:)+u(2)*hr(2,:)+u(3)*hr(3,:)
                  end do
                end do
              end do
            end block
            exit near
          end if
          rhs=0
          if (slp.or.slpn) then
            do i=1,n
              rhs(n+i,i)=-1
            end do
          else
            do i=1,n
              rhs(i,i)=1
            end do
            rhs(2*n+1:,:)=ref%edge_p(qa_lap3d_fit_nodes,:)
          end if
          call qa_lap3d_build_fit_r64(sxt,snxt,work%local_edge,n,rhs,phi)

          if (allocated(work%txt)) then
            if (size(work%txt,2,int64)<nclose) deallocate(work%txt)
          end if
          if (.not.allocated(work%txt)) allocate(work%txt(3,nclose))
          allocate(rows(nout,n,nclose),stat=info)
          if (info/=0) return
          hr=alpha*rot
          do j=1,nclose
            id=work%ids(work%ptr(nlevel)+j)
            u=tx(:,id)-origin
            work%txt(:,j)=hr(:,1)*u(1)+hr(:,2)*u(2)+hr(:,3)*u(3)
          end do
          if (slp.or.dlp) then
            call qa_lap3dslp_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                 work%w1,work%omega,rows,work%moments)
            factor=1/(4*pi*alpha)
            if (dlp) factor=orientation/(4*pi)
            do j=1,nclose
              Arows(work%ids(work%ptr(nlevel)+j),:)=factor*rows(1,:,j)
            end do
          else if (dlpn.or.slpn) then
            if (slpn) then
              call qa_lap3ddlpn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                   w1=work%w1,omega=work%omega,grad=rows,moments=work%moments)
            else
              call qa_lap3ddlpn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                   work%rfc,work%troot,work%correction,work%w1,work%omega,rows,work%moments)
            end if
            factor=orientation*alpha/(4*pi)
            if (slpn) factor=1/(4*pi)
            rot=factor*rot
            do j=1,nclose
              id=nlap*(work%ids(work%ptr(nlevel)+j)-1)
              do i=1,n
                u=rows(:,i,j)
                Arows(id+1:id+3,i)=u(1)*rot(1,:)+u(2)*rot(2,:)+u(3)*rot(3,:)
              end do
            end do
            if (helm.and.dlpn) then
              allocate(rowsd(n,nclose),stat=info)
              if (info/=0) return
              call qa_lap3dslp_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                   work%w1,work%omega,rowsd,work%moments)
              factor=orientation/(4*pi)
              do j=1,nclose
                id=4*work%ids(work%ptr(nlevel)+j)
                do i=1,n
                  Arows(id,i)=factor*rowsd(i,j)
                end do
              end do
            end if
          else
            call qa_lap3ddlpnn_edge_integration_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                 work%rfc,work%troot,work%correction,work%w1,work%omega,rows,work%moments)
            ! Rotated back as in rrq4_apply_r64.
            do k=1,6
              do i=1,6
                back(i,k)=rot(row(k),row(i))*rot(col6(k),col6(i))
                if (row(k)/=col6(k)) back(i,k)=back(i,k)+rot(col6(k),row(i))*rot(row(k),col6(i))
              end do
            end do
            back=orientation*alpha**2/(4*pi)*back
            do j=1,nclose
              id=6*(work%ids(work%ptr(nlevel)+j)-1)
              do i=1,n
                h=back(:,1)*rows(1,i,j)
                do k=2,6
                  h=ieee_fma(back(:,k),rows(k,i,j),h)
                end do
                Arows(id+1:id+6,i)=h
              end do
            end do
          end if
        end block
        exit near
      end if

      ! The close-panel precomputation of rrq4_apply_r64.
      block
        real(r64) :: R(3,3), c(3), alpha, c0(3), u(3), v(3), e1(3), e3(3), lowest, sxt(3,n)
        real(r64) :: bx(3,nbd), dbx(3,nbd)

        c0=sum(vertex,dim=2)/3
        u=vertex(:,2)-vertex(:,1)
        v=vertex(:,3)-vertex(:,1)
        e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        e3=e3/sqrt(sum(e3**2))
        e1=(vertex(:,1)-c0)/sqrt(sum((vertex(:,1)-c0)**2))
        R(1,:)=e1
        R(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
        R(3,:)=e3
        alpha=offset_factor/sqrt(2*sum(sw))
        lowest=minval(matmul(e3,sx-spread(c0,2,n)))
        c=c0-offset_factor*max(0._r64,-lowest)*e3
        frame=[R(:,1),R(:,2),R(:,3),c,alpha]
        sxt=alpha*matmul(R,sx-spread(c,2,n))
        ! The fits to the unit density at each VR4 node.
        call qa_lap3ddlp_build_fit_map_r64(sxt,work%fit_map)
        bx=reshape(work%edge,[3,nbd])
        dbx=reshape(work%deriv,[3,nbd])
        work%local_edge=alpha*matmul(R,bx-spread(c,2,nbd))
        work%local_deriv=alpha*matmul(R,dbx)
      end block

      ! 6. Construct the Laplace DLP or SLPn rows for near and self targets.
      block
        use quatapprox, only: qa_lap3ddlp_edge_integration_r64, qa_lap3dslpn_edge_integration_r64
        integer(int64) :: first, nt, at, j, id
        real(r64), parameter :: pi=acos(-1._r64)
        real(r64) :: rot(3,3), hr(3,3), origin(3), alpha, r(3), coeff(4,nf,n), q(4), f(3)
        integer :: col

        rot(:,1)=frame(1:3)
        rot(:,2)=frame(4:6)
        rot(:,3)=frame(7:9)
        origin=frame(10:12)
        alpha=frame(13)
        if (slpn) then
          ! The vector part of the DLP's edge sum. By linearity the fit to
          ! f=-normal at node i is the scalar fit there times f.
          do col=1,n
            f=-orientation*(rot(:,1)*snx(1,col)+rot(:,2)*snx(2,col)+rot(:,3)*snx(3,col))
            do k=1,nf
              q=work%fit_map(:,k,col)
              coeff(1,k,col)=-sum(q(2:)*f)
              coeff(2:,k,col)=q(1)*f+[q(3)*f(3)-q(4)*f(2),q(4)*f(1)-q(2)*f(3),q(2)*f(2)-q(3)*f(1)]
            end do
          end do
        end if

        do first=work%ptr(nlevel)+1,work%ptr(nlevel+2),batch
          nt=min(batch,work%ptr(nlevel+2)-first+1)
          at=first-work%ptr(nlevel)

          block
            real(r64) :: txt(3,nt), rows(nout,n,nt)

            ! 6.1. Move this batch's targets to the local frame.
            hr=alpha*rot
            do j=1,nt
              r=tx(:,work%ids(first+j-1))-origin
              txt(:,j)=hr(:,1)*r(1)+hr(:,2)*r(2)+hr(:,3)*r(3)
            end do

            ! 6.2. The apply's edge integrals and solid angle for the fits to
            ! the unit densities.
            ! 7. Apply orientation and scatter matrix rows.
            if (slpn) then
              call qa_lap3dslpn_edge_integration_r64(nt,txt,work%local_edge,work%local_deriv,n,coeff,ref%tgl5, &
                   work%w1(:,:,at),work%omega(at),rows,work%moments(:,:,at))
              do j=1,nt
                id=3*(work%ids(first+j-1)-1)
                do col=1,n
                  r=-1/(4*pi)*rows(:,col,j)
                  Arows(id+1:id+3,col)=r(1)*rot(1,:)+r(2)*rot(2,:)+r(3)*rot(3,:)
                end do
              end do
            else
              call qa_lap3ddlp_edge_integration_r64(nt,txt,work%local_edge,work%local_deriv,n,work%fit_map,ref%tgl5, &
                   work%w1(:,:,at),work%omega(at),rows,work%moments(:,:,at))
              do col=1,n
                do j=1,nt
                  Arows(work%ids(first+j-1),col)=-orientation/(4*pi)*rows(1,col,j)
                end do
              end do
            end if
          end block
        end do
      end block
    end block near

    ! 8. Helmholtz near and self targets: the Laplace rows times smooth
    ! factors plus a smooth remainder.
    if (helm) then
    block
      use lp_helm3d_close_mod, only: lp_helm3dslp_split_r64 => lp4_helm3dslp_split_r64, &
           lp_helm3ddlp_split_r64 => lp4_helm3ddlp_split_r64, lp_helm3dslpn_split_r64 => lp4_helm3dslpn_split_r64, &
           lp_helm3ddlpn_split_r64 => lp4_helm3ddlpn_split_r64

      ! rows(nlap*nt,10) and zrows(nout*nt,10), without gaps on the last batch.
      real(r64) :: txc(3,batch), rows(nlap*batch*nv)
      complex(r64) :: zrows(nout*batch*nv)
      integer(int64) :: first, nt, j, id, k
      integer :: col

      do first=1,nclose,batch
        nt=min(batch,nclose-first+1)
        do j=1,nt
          id=work%ids(work%ptr(nlevel)+first+j-1)
          txc(:,j)=tx(:,id)
          do col=1,nv
            k=nlap*(j-1+nt*(col-1))
            rows(k+1:k+nlap)=Arows(nlap*(id-1)+1:nlap*id,col)
          end do
        end do
        select case (ikernel)
        case (RRQ4_HELM3DDLP)
          call lp_helm3ddlp_split_r64(nt,txc,nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),rows,zrows)
        case (RRQ4_HELM3DSLP)
          call lp_helm3dslp_split_r64(nt,txc,nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),rows,zrows)
        case (RRQ4_HELM3DSLPN)
          call lp_helm3dslpn_split_r64(nt,txc,nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),rows,zrows)
        case (RRQ4_HELM3DDLPN)
          call lp_helm3ddlpn_split_r64(nt,txc,nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),rows,zrows)
        end select
        do col=1,nv
          do j=1,nt
            id=work%ids(work%ptr(nlevel)+first+j-1)
            k=nout*(j-1+nt*(col-1))
            zA(nout*(id-1)+1:nout*id,col)=zrows(k+1:k+nout)
          end do
        end do
      end do
    end block
    end if
    end associate

    ! Accumulate the leaf's rows times har_P.
    if (npanel>1.and.m>0) call dgemm('N','N',nrow,int(nv),int(nv),1._r64,leaf_rows,nrow,har_P,int(nv), &
                                     1._r64,work%har_sum,nrow)
    end do panels

    if (helm) call move_alloc(lap,work%lap)
    if (npanel>1) leaf_rows=reshape(work%har_sum(:nrow*nv),[nrow,int(nv)])
  end subroutine rrq4_matrix_r64

end module rrq4_mod
