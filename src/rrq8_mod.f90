! Single-patch layer potentials on a VR8 triangle, FP64. rrq16_mod.f90 for order
! 8, with its interface, steps and names. GL8 edges on regular and subdivided
! patches. Laplace, Helmholtz and Stokes layers.
module rrq8_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use quatapprox, only: qa_sto3d_fit_map
  implicit none
  private
  public :: rrq8_reference_r64, rrq8_apply_r64, rrq8_matrix_r64

  ! Each value identifies a complete operator.
  integer, parameter, public :: RRQ8_LAP3DDLP = 1, RRQ8_LAP3DSLPN = 2, RRQ8_LAP3DSLP = 3, RRQ8_LAP3DDLPN = 4
  integer, parameter, public :: RRQ8_LAP3DDLPNN = 5, RRQ8_HELM3DDLP = 6, RRQ8_HELM3DSLP = 7
  integer, parameter, public :: RRQ8_HELM3DSLPN = 8, RRQ8_HELM3DDLPN = 9
  integer, parameter, public :: RRQ8_STO3DDLP = 10, RRQ8_STO3DSLP = 11, RRQ8_STO3DSLPN = 12
  integer, parameter, public :: RRQ8_STO3DDLPN = 13
  integer, parameter :: hrow(6)=[1,1,1,2,2,3], hcol(6)=[1,2,3,2,3,3]

  integer(int64), parameter :: degree=7, nv=36, gl=8
  integer(int64), parameter :: segments(4)=[1,2,3,4], ne=gl*sum(segments)
  ! Two mid levels as in RRQ16: L1 is the VR12 rule and L2 the VR18 rule, both on the whole patch.
  integer(int64), parameter :: order(2)=[12,18], nmid=249, nmax=171
  integer(int64), parameter :: batch=256
  integer, parameter :: maxpanel=8
  real(r64), parameter :: har_angle=40._r64, har_eta=0.20_r64
  real(r64), parameter :: har_normal_gap=2*sin(har_angle*acos(-1._r64)/360)
  ! Column of the class cuts for each kernel. Helmholtz takes the Laplace cuts.
  integer, parameter :: cuts(13)=[1,2,3,4,5,1,3,2,4,6,7,8,9]

  ! Shared by all patches with the same quadrature rules.
  type, public :: rrq8_reference
    real(r64) :: uv(2,nv), vr_w(nv)
    ! Zero-based cumulative node counts of the levels, and their weights.
    integer(int64) :: mid(0:2)
    real(r64) :: mid_w(nmid)
    ! Step 4 uses a reflection of the reference simplex. Level 0 indexes the VR8
    ! columns. The nodes of the other levels are in pair order: pair_a(:neven),
    ! then pair_b(:nodd).
    integer(c_int) :: neven(0:2), nodd(0:2), pair_a(nmax,0:2), pair_b(nmax,0:2)
    ! The cyclic shift C(u,v) = (1-u-v,u) permutes three pairs, or a pair and a fixed
    ! node. The neven-nodd pairs of the latter come first, then the first, second and
    ! third pairs of the others, then the fixed nodes.
    ! Rows past neven or nodd fill up blocks of eight.
    real(r64), allocatable :: mid_p_even(:,:,:), mid_p_odd(:,:,:)
    ! The same maps between the combinations of these pairs in qa_paired_gemm.
    real(r64), allocatable :: mid_q_even(:,:,:), mid_q_odd(:,:,:)
    ! Class cuts, see pg_route_r64, beside and over the triangle, before the
    ! margin. On the grid-24 sphere and next to it each rule stays below the error
    ! of a fit of degree 7 on the surface. The Laplace DLP takes the cuts of the
    ! SLPn. For both DLPs these hold off the surface. On it r.n = O(r**2) weakens
    ! the kernel, and targets beside the triangle take surf.
    ! The distance of all cuts from 1 is multiplied by margin. A larger one is more
    ! accurate on fine meshes and slower. It may be changed after the reference call.
    real(r64) :: margin=1.5_r64
    real(r64) :: cut(2,9)=reshape([ &
         1.534_r64,1.22_r64, 1.534_r64,1.22_r64, 1.43_r64,1.14_r64, 1.579_r64,1.255_r64, 1.843_r64,1.4_r64, &
         1.598_r64,1.235_r64, 1.375_r64,1.14_r64, 1.608_r64,1.24_r64, 1.753_r64,1.325_r64],[2,9])
    real(r64) :: over(2,9)=reshape([ &
         1.595_r64,1.31_r64, 1.595_r64,1.31_r64, 1.506_r64,1.25_r64, 1.641_r64,1.34_r64, 1.917_r64,1.48_r64, &
         1.648_r64,1.33_r64, 1.45_r64,1.25_r64, 1.664_r64,1.33_r64, 1.815_r64,1.4_r64],[2,9])
    real(r64) :: surf(2,2)=reshape([1.243_r64,1.085_r64,1.259_r64,1.095_r64],[2,2])
    ! A target is on the surface if its height over it is below this part of
    ! the patch's rise over the target's distance. At 0.1 the error over the
    ! grid-24 sphere is that of the wide cuts at every height.
    real(r64) :: on_surface=0.1_r64
    ! Each oriented edge uses the base GL rule and 1, 2, 3 and 4 subpanels.
    integer(int64) :: nq(4)
    real(r64) :: tgl(gl), wgl(gl), dgl(gl,gl), legmat(gl,gl)
    real(r64) :: wparam(ne), refine(ne,gl)
    real(r64) :: corners(3,nv), edge_p(3*gl,nv), edge_dp(3*gl,nv)
    real(r64) :: transform_hi(gl,gl), transform_lo(gl,gl)
    ! U maps VR8 nodal values to Koornwinder coefficients, V maps back.
    real(r64) :: koorn_u(nv,nv), koorn_v(nv,nv)
    ! SLP, SLPn, DLPn and DLPnn matrix rows use even and odd Koornwinder modes under (u,v) -> (1-u-v,v).
    real(r64) :: koorn_u_even(20,20), koorn_u_odd(16,16)
    integer :: koorn_order(nv), koorn_pair_a(20), koorn_pair_b(20)
    ! From VR8 nodal values to the VR10 nodes of the fit, the last one twice, in
    ! the order in which the fit eliminates them. Page 2 has in rows 37 to 56 the
    ! combinations of rows 1 to 36 that are equal to rows 37 to 56 of page 1.
    real(r64) :: fit_order(56,nv,2)
    ! Rotate the selected edge to the canonical edge 3->1 before each binary cut.
    integer :: cycle_vertex(3,3), cycle_vr(nv,3)
    real(r64) :: cycle_jac(2,2,3), child_uv(2,3,2), child_jac(2,2,2)
    real(r64) :: transfer(nv,nv,2)                 ! canonical VR8 children
  end type rrq8_reference

  ! Reuse storage across patches, with one workspace per worker.
  type, public :: rrq8_workspace
    ! HAR leaf geometry at the VR8 nodes.
    real(r64), allocatable :: har_sx(:,:,:), har_snx(:,:,:)        ! (3,nv,maxpanel)
    real(r64), allocatable :: har_sw(:,:)                          ! (nv,maxpanel)
    real(r64), allocatable :: har_rts(:,:,:), har_rps(:,:,:)       ! (3,nv,maxpanel)
    real(r64) :: har_P(nv,nv)                      ! matrix only

    real(r64) :: src(nv,9)                         ! [x-x0, rts, rps]
    real(r64) :: geo(10*nv)                        ! per node x-x0, the density and the normal to interpolate
    real(r64) :: jac(nv)
    real(r64) :: mid_sx(3,nmid), mid_snx(3,nmid)   ! levels in use only
    integer(c_int), allocatable :: group(:)         ! original target to L1, L2, near (3) or self (4)
    integer(int64), allocatable :: ids(:)           ! one-based target indices in group order
    integer(int64) :: ptr(0:4)                      ! cumulative target counts
    real(r64) :: rho(3*nmax)                        ! one level, xyz per node for Stokes, re and im for Helmholtz
    complex(r64) :: zrho(nmax)
    complex(r64), allocatable :: zpotbuf(:)
    real(r64), allocatable :: txbuf(:,:), potbuf(:) ! packed targets and scalar results
    real(r64), allocatable :: tnxbuf(:,:)          ! Stokes traction normals in packed target order
    real(r64), allocatable :: gradbuf(:,:)          ! packed gradients or velocities (3,capacity)
    real(r64), allocatable :: hessbuf(:,:)          ! packed DLP Hessians (6,capacity)
    real(r64), allocatable :: Kbuf(:), Abuf(:,:)    ! packed kernel and VR8 rows for one matrix batch
    real(r64), allocatable :: modal_rows(:,:)       ! close rows of the Laplace layers, or VR8 rows of one batch
    complex(r64), allocatable :: helm_rows(:)        ! close rows, packed as (nout*nt,nv)
    ! Allocated only for patches with near or self targets, one batch at a time.
    real(r64), allocatable :: edge(:,:,:), deriv(:,:,:)
    real(r64), allocatable :: local_edge(:,:), local_deriv(:,:)
    real(r64), allocatable :: fit_map(:), fit_pot(:)       ! fields of up to nv fits, and potentials for the SLP
    type(qa_sto3d_fit_map), allocatable :: sto_map
    logical, allocatable :: selfbuf(:)
    integer(int64), allocatable :: rfc(:,:)
    complex(r64), allocatable :: troot(:,:), correction(:)
    real(r64), allocatable :: w1(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:), line(:)
    real(r64), allocatable :: omega(:), txt(:,:)
  end type rrq8_workspace

contains

  ! Initialize once before the patch loop. No source geometry or density is needed.
  subroutine rrq8_reference_r64(ref, info)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
    use patchgeom, only: pg_child_r64
    use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
    use lq_kernel_mod, only: bary_rows_r64
    use quatapprox, only: qa_lap3ddlp_fit_order_r64
    type(rrq8_reference), intent(out) :: ref
    integer, intent(out) :: info

    real(r64), parameter :: vertex(2,3)=reshape([0,0,1,0,0,1],[2,3])
    integer, parameter :: rows=3+3*gl, n=int(nv)
    external :: dgemm

    real(r64) :: bary(gl), u(nv,nv), v(nv,nv), uv(2), t(ne), bt(gl,ne)
    real(r64) :: edge_uv(2,rows), pols(rows,nv), maps(rows,nv), mapped(2,nv)
    real(r64) :: mid_uv(2,nmid), wt(nmid), basis(nmid,nv), mid_p(nmid,nv), refx(3,nv), radius
    real(r64) :: fit_uv(2,56), fit_pols(56,nv)
    integer(int64) :: a, nn, j
    integer :: e, first, l, i, r, branch
    integer :: lev, offset, ii, jj, kpair, i1, i2, j1, j2, mirror(nmax), shift(nmax), nfix, ntri
    logical :: done(nmax)
    integer :: mode, parity, q, col, ia, ib
    real(r64) :: xy(2,nmax), same, swapped
    real(r64) :: comb(nmax,nmax,0:1), half(nmax,nv)

    call get_vioreanu_nodes(degree,nv,ref%uv)
    call get_vioreanu_wts(degree,nv,ref%vr_w)
    call simplex_precomp_r64(gl,degree,nv,ref%tgl,ref%wgl,ref%dgl,bary,ref%legmat,u,v)

    ref%koorn_u=u
    ref%koorn_v=v

    ! Map VR8 nodal values to each level using the shared Koornwinder inverse.
    ref%mid(0)=0
    do l=1,2
      nn=order(l)*(order(l)+1)/2
      a=ref%mid(l-1)
      ref%mid(l)=a+nn
      call get_vioreanu_nodes(order(l)-1,nn,mid_uv(:,a+1:a+nn))
      call get_vioreanu_wts(order(l)-1,nn,wt(a+1:a+nn))
    end do
    call koorn_pols_batch_r64(nmid,mid_uv,degree,nv,basis)
    call dgemm('N','N',int(nmid),n,n,1._r64,basis,int(nmid),u,n,0._r64,mid_p,int(nmid))

    ! Reflection (u,v) -> (v,u) and the shift C commute with the reference interpolation.
    info=-1
    if (ref%mid(2)/=nmid) return
    do lev=0,2
      if (lev==0) then
        nn=nv
        xy(:,:nn)=ref%uv
      else
        offset=int(ref%mid(lev-1))
        nn=ref%mid(lev)-offset
        xy(:,:nn)=mid_uv(:,offset+1:offset+nn)
      end if
      do ii=1,int(nn)
        jj=minloc((xy(1,:nn)-xy(2,ii))**2+(xy(2,:nn)-xy(1,ii))**2,dim=1)
        if (maxval(abs(xy(:,ii)-xy(2:1:-1,jj)))>1.e-12_r64) return
        mirror(ii)=jj
        uv=[1-xy(1,ii)-xy(2,ii),xy(1,ii)]
        jj=minloc((xy(1,:nn)-uv(1))**2+(xy(2,:nn)-uv(2))**2,dim=1)
        if (maxval(abs(xy(:,jj)-uv))>1.e-12_r64.or.jj==ii) return
        shift(ii)=jj
      end do

      ! Each distinct pair contributes one even and one odd mode.
      ! Nodes on the diagonal follow the pairs and contribute only once.
      nfix=count(mirror(:nn)==[(ii,ii=1,int(nn))])
      ntri=(int(nn)-3*nfix)/6
      ref%nodd(lev)=nfix+3*ntri
      ref%neven(lev)=ref%nodd(lev)+nfix
      done=.false.
      kpair=0
      do ii=1,int(nn)
        if (mirror(ii)/=ii) cycle
        kpair=kpair+1
        i1=shift(ii)
        i2=shift(i1)
        if (mirror(i1)/=i2) return
        ref%pair_a([kpair,ref%nodd(lev)+kpair],lev)=[i1,ii]
        ref%pair_b([kpair,ref%nodd(lev)+kpair],lev)=[i2,ii]
        done([ii,i1,i2])=.true.
      end do
      do ii=1,int(nn)
        if (done(ii)) cycle
        kpair=kpair+1
        jj=ii
        do i=0,2
          ref%pair_a(kpair+i*ntri,lev)=jj
          ref%pair_b(kpair+i*ntri,lev)=mirror(jj)
          done([jj,mirror(jj)])=.true.
          jj=shift(jj)
        end do
      end do
    end do
    if (ref%neven(0)/=20.or.ref%nodd(0)/=16) return

    ! Average reflected entries to remove tabulation roundoff, then take
    ! half sums and differences, and put the nodes in pair order.
    ii=8*((maxval(ref%neven)+7)/8)
    allocate(ref%mid_p_even(ii,ref%neven(0),2),ref%mid_p_odd(ii,ref%nodd(0),2), &
             ref%mid_q_even(ii,ref%neven(0),2),ref%mid_q_odd(ii,ref%nodd(0),2),stat=info)
    if (info/=0) return
    ref%mid_p_odd=0
    do lev=1,2
      offset=int(ref%mid(lev-1))
      do jj=1,ref%neven(0)
        j1=ref%pair_a(jj,0)
        j2=ref%pair_b(jj,0)
        do ii=1,ref%neven(lev)
          i1=offset+ref%pair_a(ii,lev)
          i2=offset+ref%pair_b(ii,lev)
          same=0.25_r64*(mid_p(i1,j1)+mid_p(i2,j2))
          swapped=0.25_r64*(mid_p(i1,j2)+mid_p(i2,j1))
          ref%mid_p_even(ii,jj,lev)=same+swapped
          if (ii<=ref%nodd(lev).and.jj<=ref%nodd(0)) ref%mid_p_odd(ii,jj,lev)=same-swapped
        end do
        ref%mid_p_even(ref%neven(lev)+1:,jj,lev)=ref%mid_p_even(ref%neven(lev),jj,lev)
      end do
      do ii=1,ref%neven(lev)
        ref%mid_w(offset+ii)=wt(offset+ref%pair_a(ii,lev))
        if (ii<=ref%nodd(lev)) ref%mid_w(offset+ref%neven(lev)+ii)=wt(offset+ref%pair_b(ii,lev))
        ref%pair_a(ii,lev)=ii
        ref%pair_b(ii,lev)=ii+merge(ref%neven(lev),0,ii<=ref%nodd(lev))
      end do
    end do

    ! Column k of comb has the parts of the pairs in combination k. The odd columns
    ! have no fixed nodes.
    do i=0,1
      do lev=0,2
        nfix=ref%neven(lev)-ref%nodd(lev)
        ntri=(ref%nodd(lev)-nfix)/3
        q=min(lev,1)
        comb(:,:,q)=0
        do ii=nfix+1,nfix+ntri
          comb([ii,ii+ntri,ii+2*ntri],ii,q)=[2,-1,-1]/3._r64
          comb([ii+ntri,ii+2*ntri],ii+ntri,q)=[1,-1]/2._r64
          comb([ii,ii+ntri,ii+2*ntri],ii+2*ntri,q)=1/3._r64
        end do
        do ii=1,nfix
          jj=ref%nodd(lev)+ii
          comb(ii,ii,q)=1
          if (i==1) cycle
          comb([jj,ii],ii,q)=[2,-2]/3._r64
          comb([jj,ii],jj,q)=[1,2]/3._r64
        end do
        if (lev==0) cycle
        ii=size(ref%mid_p_even,1)
        if (i==0) then
          j1=ref%neven(0)
          j2=ref%neven(lev)
          call dgemm('N','N',j2,j1,j1,1._r64,ref%mid_p_even(1,1,lev),ii,comb(1,1,0),int(nmax),0._r64,half,int(nmax))
          call dgemm('T','N',j2,j1,j2,1._r64,comb(1,1,1),int(nmax),half,int(nmax),0._r64,ref%mid_q_even(1,1,lev),ii)
        else
          j1=ref%nodd(0)
          j2=ref%nodd(lev)
          call dgemm('N','N',j2,j1,j1,1._r64,ref%mid_p_odd(1,1,lev),ii,comb(1,1,0),int(nmax),0._r64,half,int(nmax))
          call dgemm('T','N',j2,j1,j2,1._r64,comb(1,1,1),int(nmax),half,int(nmax),0._r64,ref%mid_q_odd(1,1,lev),ii)
        end if
      end do
    end do

    ! RRQ traverses the edges 3->1, 1->2, 2->3 with t in [-1,1].
    edge_uv(:,:3)=vertex
    do e=1,3
      first=mod(e+1,3)+1
      do j=1,gl
        edge_uv(:,3+(e-1)*gl+j)=vertex(:,first)+(1+ref%tgl(j))/2*(vertex(:,e)-vertex(:,first))
      end do
    end do
    call koorn_pols_batch_r64(int(rows,int64),edge_uv,degree,nv,pols)
    call dgemm('N','N',rows,n,n,1._r64,pols,rows,u,n,0._r64,maps,rows)
    ref%corners=maps(:3,:)
    ref%edge_p=maps(4:,:)
    do e=1,3
      a=1+(e-1)*gl
      call dgemm('N','N',int(gl),n,int(gl),1._r64,ref%dgl,int(gl), &
                 ref%edge_p(a,1),int(3*gl),0._r64,ref%edge_dp(a,1),int(3*gl))
    end do
    ! Map the base rule to each uniform subinterval, in level and panel order.
    ref%nq=gl*segments
    a=0
    do l=1,4
      do i=0,int(segments(l))-1
        t(a+1:a+gl)=(ref%tgl+(2*i+1-segments(l)))/segments(l)
        ref%wparam(a+1:a+gl)=ref%wgl/segments(l)
        a=a+gl
      end do
    end do
    call bary_rows_r64(gl,ref%tgl,bary,ne,t,bt)
    ref%refine=transpose(bt)
    call rsqrt_pow_integrals_prepare_gl_transform_r64(gl,ref%tgl,ref%transform_hi,ref%transform_lo)

    ! Pivots of the fit on an equilateral triangle in the frame of step 5.2.
    radius=1.25_r64/sqrt(1.5_r64*sqrt(3._r64))
    refx(1,:)=radius*(1-1.5_r64*(ref%uv(1,:)+ref%uv(2,:)))
    refx(2,:)=radius*sqrt(0.75_r64)*(ref%uv(1,:)-ref%uv(2,:))
    refx(3,:)=0
    call get_vioreanu_nodes(9_int64,55_int64,fit_uv)
    fit_uv(:,56)=fit_uv(:,55)
    call koorn_pols_batch_r64(56_int64,fit_uv,degree,nv,fit_pols)
    call dgemm('N','N',56,n,n,1._r64,fit_pols,56,u,n,0._r64,ref%fit_order,56)
    call qa_lap3ddlp_fit_order_r64(refx,ref%fit_order)

    ! Edge e becomes 3->1 in the cyclically ordered parent frame.
    ! C(u,v) = (1-u-v,u) sends vertices (1,2,3) to (2,3,1).
    do e=1,3
      ref%cycle_vertex(:,e)=cshift([1,2,3],e-1)
      first=ref%cycle_vertex(1,e)
      ref%cycle_jac(:,1,e)=vertex(:,ref%cycle_vertex(2,e))-vertex(:,first)
      ref%cycle_jac(:,2,e)=vertex(:,ref%cycle_vertex(3,e))-vertex(:,first)
    end do
    do r=1,n
      ref%cycle_vr(r,1)=r
      uv=[1-ref%uv(1,r)-ref%uv(2,r),ref%uv(1,r)]
      ref%cycle_vr(r,2)=minloc((ref%uv(1,:)-uv(1))**2+(ref%uv(2,:)-uv(2))**2,dim=1)
    end do
    ref%cycle_vr(:,3)=ref%cycle_vr(ref%cycle_vr(:,2),2)

    ! The second cyclic shift maps the Step 4 pairs (u,v), (v,u) to
    ! (v,1-u-v), (u,1-u-v). The Koornwinder factor of order k has parity (-1)^k.
    ref%koorn_pair_a=ref%cycle_vr(ref%pair_a(1:20,0),3)
    ref%koorn_pair_b=ref%cycle_vr(ref%pair_b(1:20,0),3)
    mode=0
    do parity=0,1
      do q=0,int(degree)
        do r=parity,q,2
          mode=mode+1
          ref%koorn_order(mode)=q*(q+1)/2+r+1
        end do
      end do
    end do

    ! Average reflected entries to remove tabulation roundoff. The last
    ! four VR nodes are fixed by reflection and have only an even column.
    do col=1,20
      ia=ref%koorn_pair_a(col)
      ib=ref%koorn_pair_b(col)
      ref%koorn_u_even(:,col)=0.5_r64*(ref%koorn_u(ref%koorn_order(:20),ia)+ &
                                       ref%koorn_u(ref%koorn_order(:20),ib))
    end do
    do col=1,16
      ia=ref%koorn_pair_a(col)
      ib=ref%koorn_pair_b(col)
      ref%koorn_u_odd(:,col)=0.5_r64*(ref%koorn_u(ref%koorn_order(21:),ia)- &
                                      ref%koorn_u(ref%koorn_order(21:),ib))
    end do

    ! Repeat in each child's local frame at the next depth. For edge e and
    ! child b, apply transfer(:,:,b) to samples gathered by cycle_vr(:,e).
    ! Tangents use cycle_jac(:,:,e) * child_jac(:,:,b).
    do branch=1,2
      ref%child_uv(:,:,branch)=pg_child_r64(vertex,int(branch,c_int))
      associate(child=>ref%child_uv(:,:,branch),jac=>ref%child_jac(:,:,branch))
        jac(:,1)=child(:,2)-child(:,1)
        jac(:,2)=child(:,3)-child(:,1)
        do i=1,n
          mapped(:,i)=child(:,1)+ref%uv(1,i)*jac(:,1)+ref%uv(2,i)*jac(:,2)
        end do
        call koorn_pols_batch_r64(nv,mapped,degree,nv,v)
        call dgemm('N','N',n,n,n,1._r64,v,n,u,n,0._r64,ref%transfer(1,1,branch),n)
      end associate
    end do
    info=0
  end subroutine rrq8_reference_r64

  ! The caller selects the m targets. self(i) identifies a target on this patch.
  ! The arguments are those of rrq16_apply_r64 with 36 nodes for 136.
  ! nin and nout count components per source node and per target independently.
  ! Supply one density (sigma or zsigma) and one result (pot or zpot).
  ! RRQ8_LAP3DDLP and RRQ8_LAP3DSLP use nin=1, nout=1, sigma and pot, with no extra parameters.
  ! RRQ8_LAP3DSLPN and RRQ8_LAP3DDLPN use nin=1, nout=3 and return the Cartesian gradient.
  ! On self targets DLPn returns the mean of the two traces, with the finite part in the normal direction.
  ! RRQ8_LAP3DDLPNN uses nin=1, nout=6 for the Cartesian Hessian xx,xy,xz,yy,yz,zz.
  ! RRQ8_HELM3DDLP and RRQ8_HELM3DSLP use nin=nout=1, zsigma, zpot and the complex wavenumber zpars(1).
  ! RRQ8_HELM3DSLPN and RRQ8_HELM3DDLPN use nin=1, nout=3, zsigma, zpot(3,m) in xyz order and zpars(1).
  ! RRQ8_STO3DDLP and RRQ8_STO3DSLP use nin=nout=3, sigma(3,36) and velocity pot(3,m) in xyz order.
  ! RRQ8_STO3DSLPN and RRQ8_STO3DDLPN use nin=nout=3, sigma(3,36) and tnx(3,m) for traction pot(3,m).
  ! The Stokes kernels use unit viscosity.
  ! Optional physical vertices follow the reference order. Edges run 3->1,
  ! 1->2, 2->3 with derivatives dx/dt for t in [-1,1] on the entire edge.
  ! Supply (3,8,3) GL8 samples or both (3,80,3) arrays in ref%nq order.
  ! info=-1 or -2 indicates a degenerate patch, -3 wrong arguments and -4
  ! incompatible boundary arrays. Only RRQ8 has info=-5: the patch spans too
  ! many waves for its order.
  subroutine rrq8_apply_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                            nin, nout, ref, work, timeinfo, info, &
                            sigma, pot, zsigma, zpot, rpars, zpars, tnx, &
                            r_vert, sxbd, sxbd_deriv)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    use patchgeom, only: pg_route_r64, pg_surface_bend_r64, pg_interpolate_r64
    use lp_lap3d_mod, only: lp_lap3ddlp_direct_r64 => lp8_lap3ddlp_direct_r64, &
         lp_lap3dslpn_direct_r64 => lp8_lap3dslpn_direct_r64, lp_lap3dslp_direct_r64 => lp8_lap3dslp_direct_r64, &
         lp_lap3ddlpn_direct_r64 => lp8_lap3ddlpn_direct_r64, lp_lap3ddlpnn_direct_r64 => lp8_lap3ddlpnn_direct_r64
    use lp_sto3d_mod, only: lp_sto3ddlp_direct_r64 => lp8_sto3ddlp_direct_r64, &
         lp_sto3dslp_direct_r64 => lp8_sto3dslp_direct_r64, lp_sto3dslpn_direct_r64 => lp8_sto3dslpn_direct_r64, &
         lp_sto3ddlpn_direct_r64 => lp8_sto3ddlpn_direct_r64
    use lp_sto3d_close_mod, only: lp_sto3ddlp_closepanel_r64 => lp8_sto3ddlp_closepanel_r64, &
         lp_sto3dslp_closepanel_r64 => lp8_sto3dslp_closepanel_r64, &
         lp_sto3dslpn_closepanel_r64 => lp8_sto3dslpn_closepanel_r64, &
         lp_sto3ddlpn_closepanel_r64 => lp8_sto3ddlpn_closepanel_r64
    use lp_helm3d_mod, only: lp_helm3ddlp_direct_r64 => lp8_helm3ddlp_direct_r64, &
         lp_helm3dslp_direct_r64 => lp8_helm3dslp_direct_r64, lp_helm3dslpn_direct_r64 => lp8_helm3dslpn_direct_r64, &
         lp_helm3ddlpn_direct_r64 => lp8_helm3ddlpn_direct_r64
    use lp_helm3d_close_mod, only: lp_helm3d_waves => lp8_helm3d_waves, &
         lp_helm3ddlp_rmax_r64 => lp8_helm3ddlp_rmax_r64, lp_helm3d_split_basis_r64 => lp8_helm3d_split_basis_r64, &
         lp_helm3ddlp_split_apply_r64 => lp8_helm3ddlp_split_apply_r64, &
         lp_helm3dslp_split_apply_r64 => lp8_helm3dslp_split_apply_r64, &
         lp_helm3dslpn_split_apply_r64 => lp8_helm3dslpn_split_apply_r64, &
         lp_helm3ddlpn_split_r64 => lp8_helm3ddlpn_split_r64
    use quatapprox, only: qa_lap3ddlp_build_fit_r64, qa_lap3dslp_build_fit_r64, &
         qa_lap3ddlp_translate_edge_integrand_r64, qa_lap3dslp_translate_edge_integrand_r64, &
         qa_lap3dslpn_translate_edge_integrand_r64, qa_lap3ddlpn_translate_edge_integrand_r64, &
         qa_lap3ddlpnn_translate_edge_integrand_r64, &
         qa_lap3ddlp_edge_translate_r64, qa_lap3dslp_edge_translate_r64, qa_lap3dslpn_edge_translate_r64, &
         qa_lap3ddlpn_edge_translate_r64
    use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64 => linepot8_build_ssq_weights_r64, &
         linepot_line3weights_uniform_refinement_r64
    use linepot_lap3d_edge_weights_mod, only: linepot_lap3ddlpn_edge_weights_r64 => linepot8_lap3ddlpn_edge_weights_r64, &
         linepot_lap3ddlpnn_edge_weights_r64
    use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64
    integer, intent(in) :: ikernel, nin, nout
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(r64), intent(in), target :: sx(3,36), snx(3,36), sw(36)
    real(r64), intent(in), target :: rts(3,36), rps(3,36)
    type(rrq8_reference), intent(in) :: ref
    type(rrq8_workspace), intent(inout), target :: work
    real(r64), intent(inout) :: timeinfo(10)
    integer, intent(out) :: info

    real(r64), intent(in), optional, target :: sigma(nin,36)
    real(r64), intent(out), optional :: pot(nout,m)
    complex(r64), intent(in), optional :: zsigma(nin,36)
    complex(r64), intent(out), optional :: zpot(nout,m)

    ! Kernel parameters and target normals for operators that need them.
    real(r64), intent(in), optional :: rpars(:)       ! e.g. Stokes viscosity
    complex(r64), intent(in), optional :: zpars(:)    ! e.g. Helmholtz wavenumber
    real(r64), intent(in), optional :: tnx(3,m)       ! e.g. Stokes traction
    real(r64), intent(in), optional :: r_vert(3,3), sxbd(:,:,:), sxbd_deriv(:,:,:)

    integer, parameter :: n=int(nv), g=int(gl), nr=int(ne), nbd=3*g
    real(r64), parameter :: offset_factor=1.25_r64, pi=acos(-1._r64)
    integer, parameter :: qr_width=24
    real(r64), parameter :: qr_cutoff=1.25_r64
    external :: dgemm, dgemv, zgemv

    integer :: i, idx, k, l, p, e, b, component, col
    integer(int64) :: j, id, capacity, nclose, close_batch
    logical :: slpn, slp, dlpn, dlpnn, helm, helm_slp, helm_slpn, helm_dlpn, stokes, sto_slp, sto_slpn
    logical :: sto_dlpn, traction, second_order, double_layer
    complex(r64) :: zk
    complex(r64), target :: zsigma_leaf(n)
    complex(r64), pointer, contiguous :: zrows(:,:), zgrad(:,:)
    real(r64), pointer, contiguous :: packed(:,:)
    real(r64), allocatable :: rows(:,:), chi(:,:), modal_chi(:,:)
    real(r64) :: factor

    logical :: use_qr
    integer(int64) :: nfit
    integer :: nrow
    real(r64) :: wave
    real(r64), allocatable :: close_tx(:,:), phase(:,:,:), qr_basis(:,:), qr_left(:,:,:), fit(:,:,:)
    complex(r64), allocatable :: smooth(:)

    integer :: npanel, ipanel, level, depth(maxpanel)
    integer :: cut_edge(maxpanel-1,maxpanel), branch(maxpanel-1,maxpanel)
    integer :: longest(maxpanel)
    real(r64), target :: centered(3,n)
    real(r64) :: du(3,3), dv(3,3), corner(3,3), corner_normal(3,3), chord2(3), gap2(3)
    real(r64) :: normal_ratio(maxpanel), eta(maxpanel), height
    real(r64) :: samples(n,9), child_jac(2,2), u(3), v(3), cross(3), area, orient
    real(r64), pointer, contiguous :: px(:,:), pnx(:,:), pw(:)
    real(r64), pointer, contiguous :: pts(:,:), pps(:,:), psigma(:,:)
    real(r64), target :: sigma_leaf(nv,2)
    real(r64) :: sigma_tmp(nv)
    real(r64), target :: sigma3_leaf(3,n)
    real(r64), pointer, contiguous :: rho3(:,:)

    real(r64) :: rt(3), rp(3), normal(3,n), bend(7), cut(2,3)
    integer(int64) :: it, counts(4), cursor(4)
    integer(int64) :: first, nt, lo, hi, ns, nf, nrho

    logical :: have_edge, have_deriv
    integer :: nodes, add_from
    real(r64) :: vertex(3,3), base(3,g,3), tangent(3,g,3)
    real(r64) :: qhat(3), frame(13), orientation
    real(r64) :: R(3,3), c(3), alpha, c0(3), e1(3), e3(3), lowest, sxt(3,n)

    real(r64) :: rot(3,3), origin(3), endpoints(3,2,3), lambda(g)
    real(r64) :: density(4,n), local_hess(3,3), physical(3,3)
    integer :: max_power

    ! 1. Check ikernel, component counts and the required inputs and outputs.
    sto_slp=ikernel==RRQ8_STO3DSLP
    sto_slpn=ikernel==RRQ8_STO3DSLPN
    sto_dlpn=ikernel==RRQ8_STO3DDLPN
    traction=sto_slpn.or.sto_dlpn
    stokes=ikernel==RRQ8_STO3DDLP.or.sto_slp.or.traction
    second_order=ikernel==RRQ8_LAP3DDLPNN
    slpn=ikernel==RRQ8_LAP3DSLPN
    slp=ikernel==RRQ8_LAP3DSLP
    helm_dlpn=ikernel==RRQ8_HELM3DDLPN
    dlpn=ikernel==RRQ8_LAP3DDLPN.or.helm_dlpn
    dlpnn=ikernel==RRQ8_LAP3DDLPNN
    helm_slp=ikernel==RRQ8_HELM3DSLP
    helm_slpn=ikernel==RRQ8_HELM3DSLPN
    helm=ikernel==RRQ8_HELM3DDLP.or.helm_slp.or.helm_slpn.or.helm_dlpn
    info=-3
    if (helm) then
      if (nin/=1.or.nout/=merge(3,1,helm_slpn.or.helm_dlpn).or.present(sigma).or.present(pot)) return
      if (.not.present(zsigma).or..not.present(zpot).or..not.present(zpars)) return
      if (size(zpars)==0) return
      zk=zpars(1)
      if (.not.ieee_is_finite(real(zk,r64)).or..not.ieee_is_finite(aimag(zk))) return
    else if (stokes) then
      if (nin/=3.or.nout/=3.or..not.present(sigma).or..not.present(pot)) return
      if (present(zsigma).or.present(zpot)) return
      if (traction.and..not.present(tnx)) return
    else
      if (ikernel/=RRQ8_LAP3DDLP.and..not.slpn.and..not.slp.and..not.dlpn.and..not.dlpnn) return
      if (nin/=1.or.nout/=merge(6,merge(3,1,slpn.or.dlpn),dlpnn).or..not.present(sigma).or..not.present(pot)) return
    end if
    info=0
    double_layer=.not.(slp.or.slpn.or.helm_slp.or.helm_slpn.or.sto_slp.or.sto_slpn)
    work%ptr=0

    ! Prepare source geometry only. Regular patches keep the original input arrays.
    npanel=1
    depth(1)=0
    centered=sx-spread(sx(:,1),2,n)
    px=>centered
    pts=>rts
    pps=>rps
    info=-1
    i=1
    do while (npanel<maxpanel)
      ! Rate the root once, then only the two children of the last cut.
      do b=1,min(npanel,2)
        p=merge(i,npanel,b==1)
        if (npanel>1) then
          px=>work%har_sx(:,:,p)
          pts=>work%har_rts(:,:,p)
          pps=>work%har_rps(:,:,p)
        end if
        call dgemm('N','T',3,3,n,1._r64,px,3,ref%corners,3,0._r64,corner,3)
        call dgemm('N','T',3,3,n,1._r64,pts,3,ref%corners,3,0._r64,du,3)
        call dgemm('N','T',3,3,n,1._r64,pps,3,ref%corners,3,0._r64,dv,3)
        do idx=1,3
          u=du(:,idx)
          v=dv(:,idx)
          cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
          area=norm2(cross)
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
        normal_ratio(p)=sqrt(maxval(gap2))/har_normal_gap

        ! Eta is the maximum distance to the corner plane divided by the shortest altitude.
        u=corner(:,2)-corner(:,1)
        v=corner(:,3)-corner(:,1)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=norm2(cross)
        if (.not.ieee_is_finite(area).or.area<=0) return
        cross=cross/area
        height=0
        do idx=1,n
          height=max(height,abs(dot_product(cross,px(:,idx)-corner(:,1))))
        end do
        eta(p)=height*sqrt(chord2(longest(p)))/area
        if (.not.ieee_is_finite(eta(p))) return
      end do

      ! Resolve excessive normal variation before selecting a leaf by eta.
      i=maxloc(normal_ratio(:npanel),dim=1)
      if (normal_ratio(i)<=1._r64) then
        i=maxloc(eta(:npanel),dim=1)
        if (eta(i)<=har_eta) exit
      end if
      e=longest(i)
      if (npanel==1) then
        if (.not.allocated(work%har_sx)) then
          allocate(work%har_sx(3,n,maxpanel),work%har_snx(3,n,maxpanel),work%har_sw(n,maxpanel), &
                   work%har_rts(3,n,maxpanel),work%har_rps(3,n,maxpanel),stat=info)
          if (info/=0) then
            if (allocated(work%har_sx)) deallocate(work%har_sx)
            if (allocated(work%har_snx)) deallocate(work%har_snx)
            if (allocated(work%har_sw)) deallocate(work%har_sw)
            if (allocated(work%har_rts)) deallocate(work%har_rts)
            if (allocated(work%har_rps)) deallocate(work%har_rps)
            return
          end if
        end if
        info=-1
      else
        px=>work%har_sx(:,:,i)
        pts=>work%har_rts(:,:,i)
        pps=>work%har_rps(:,:,i)
      end if

      ! Rotate the longest edge to 3->1 before applying the canonical maps.
      do idx=1,n
        k=ref%cycle_vr(idx,e)
        samples(idx,1:3)=px(:,k)
        samples(idx,4:6)=pts(:,k)
        samples(idx,7:9)=pps(:,k)
      end do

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
        call dgemm('N','N',n,9,n,1._r64,ref%transfer(1,1,b),n,samples,n,0._r64,work%src,n)
        do k=1,2
          child_jac(:,k)=ref%cycle_jac(:,1,e)*ref%child_jac(1,k,b)+ref%cycle_jac(:,2,e)*ref%child_jac(2,k,b)
        end do
        do idx=1,n
          work%har_sx(:,idx,p)=work%src(idx,1:3)
          work%har_rts(:,idx,p)=child_jac(1,1)*work%src(idx,4:6)+child_jac(2,1)*work%src(idx,7:9)
          work%har_rps(:,idx,p)=child_jac(1,2)*work%src(idx,4:6)+child_jac(2,2)*work%src(idx,7:9)
        end do
      end do
    end do

    if (npanel>1) then
      ! Preserve the supplied normal orientation on all leaves.
      orient=0
      do idx=1,n
        u=rts(:,idx)
        v=rps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      do i=1,npanel
        ! Finish the VR8 geometry. Step 5 reconstructs the boundary only if needed.
        do idx=1,n
          u=work%har_rts(:,idx,i)
          v=work%har_rps(:,idx,i)
          cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
          area=norm2(cross)
          if (.not.ieee_is_finite(area).or.area<=0) return
          work%har_sx(:,idx,i)=work%har_sx(:,idx,i)+sx(:,1)
          work%har_snx(:,idx,i)=cross*(orient/area)
          work%har_sw(idx,i)=ref%vr_w(idx)*area
        end do
      end do
    end if
    info=0

    if (nout==3.and..not.helm) then
      do it=1,m
        pot(1:3,it)=0
      end do
    else
      do i=1,nout
        if (helm) then
          zpot(i,:)=0
        else
          pot(i,:)=0
        end if
      end do
    end if
    panels: do ipanel=1,npanel

    if (npanel==1) then
      px=>sx
      pnx=>snx
      pw=>sw
      pts=>rts
      pps=>rps
    else
      px=>work%har_sx(:,:,ipanel)
      pnx=>work%har_snx(:,:,ipanel)
      pw=>work%har_sw(:,ipanel)
      pts=>work%har_rts(:,:,ipanel)
      pps=>work%har_rps(:,:,ipanel)
    end if

    if (npanel==1.and..not.helm) then
      psigma=>sigma
    else if (stokes) then
      sigma3_leaf=sigma
      do level=1,depth(ipanel)
        e=cut_edge(level,ipanel)
        b=branch(level,ipanel)
        samples(:,1:3)=transpose(sigma3_leaf(:,ref%cycle_vr(:,e)))
        call dgemm('T','T',3,n,n,1._r64,samples,n,ref%transfer(1,1,b),n,0._r64,sigma3_leaf,3)
      end do
      psigma=>sigma3_leaf
    else
      if (helm) then
        sigma_leaf(:,1)=real(zsigma(1,:),r64)
        sigma_leaf(:,2)=aimag(zsigma(1,:))
      else
        sigma_leaf(:,1)=sigma(1,:)
      end if
      ! Follow the same cyclic shifts and child maps as the leaf geometry.
      do level=1,depth(ipanel)
        e=cut_edge(level,ipanel)
        b=branch(level,ipanel)
        do component=1,merge(2,1,helm)
          sigma_tmp=sigma_leaf(ref%cycle_vr(:,e),component)
          call dgemv('N',n,n,1._r64,ref%transfer(1,1,b),n,sigma_tmp,1,0._r64,sigma_leaf(1,component),1)
        end do
      end do
      psigma(1:1,1:n)=>sigma_leaf(:,1)
      if (helm) zsigma_leaf=cmplx(sigma_leaf(:,1),sigma_leaf(:,2),r64)
    end if

    associate(sx=>px, snx=>pnx, sw=>pw, rts=>pts, rps=>pps, sigma=>psigma)

      ! 2. Prepare the fields of the VR8 nodes that L1 and L2 interpolate.
      ! Center positions before interpolation. Choose one orientation for the
      ! whole patch so the refined normals agree with the supplied VR normals.
      orient=0
      do idx=1,n
        rt=rts(:,idx)
        rp=rps(:,idx)
        work%src(idx,1:3)=sx(:,idx)-sx(:,1)
        work%src(idx,4:6)=rt
        work%src(idx,7:9)=rp
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        normal(:,idx)=cross
        work%jac(idx)=norm2(cross)
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      info=-1
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0.or..not.minval(work%jac)>0) return
      orient=sign(1._r64,orient)

      ! The Jacobian goes with the density of a single layer and with the normal
      ! of a double layer, so that the weights of the rules are constants.
      nrho=merge(2,nin,helm)
      nf=3+nrho+merge(3,0,double_layer)
      nf=nf+mod(nf,2_int64)
      do idx=1,n
        k=int(nf)*(idx-1)
        work%geo(k+nf)=0
        work%geo(k+1:k+3)=work%src(idx,1:3)
        do i=1,int(nrho)
          if (helm) then
            factor=sigma_leaf(idx,i)
          else
            factor=sigma(i,idx)
          end if
          if (.not.double_layer) factor=factor*work%jac(idx)
          work%geo(k+3+i)=factor
        end do
        if (double_layer) work%geo(k+nrho+4:k+nrho+6)=orient*normal(:,idx)
      end do

      ! The first three columns of src are VR positions relative to sx(:,1).
      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
        vertex=0
        do i=1,n
          do k=1,3
            vertex(:,k)=vertex(:,k)+ref%corners(k,i)*work%src(i,1:3)
          end do
        end do
        do i=1,3
          vertex(:,i)=vertex(:,i)+sx(:,1)
        end do
      end if
      u=vertex(:,2)-vertex(:,1)
      v=vertex(:,3)-vertex(:,1)
      if (.not.norm2([u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)])>0) return
      info=0

      ! 3. Classify the supplied targets.
      if (allocated(work%group)) then
        if (size(work%group,kind=int64)<m) deallocate(work%group,work%ids)
      end if
      if (.not.allocated(work%group)) then
        allocate(work%group(m),work%ids(m),stat=info)
        if (info/=0) then
          if (allocated(work%group)) deallocate(work%group)
          if (allocated(work%ids)) deallocate(work%ids)
          return
        end if
      end if

      ! A target on the parent can be well separated from a child.
      do it=1,m
        work%group(it)=merge(1,0,npanel==1.and.self(it))
      end do
      k=cuts(ikernel)
      cut=1+ref%margin*(reshape([ref%cut(:,k),ref%over(:,k),ref%surf(:,merge(1,2,k==1))],[2,3])-1)
      if (k==1.or.k==6) then
        call pg_surface_bend_r64(sx,vertex,ref%on_surface,bend)
        call pg_route_r64(m,tx,vertex,cut(:,1),cut(:,2),cut(:,3),bend, &
                           group=work%group,counts=counts)
      else
        call pg_route_r64(m,tx,vertex,cut(:,1),cut(:,2),group=work%group,counts=counts)
      end if
      if (npanel>1) then
        ! On its own leaf it is near, also where a bend raises it to the cuts.
        do it=1,m
          l=work%group(it)
          if (.not.self(it).or.l/=2) cycle
          counts(l)=counts(l)-1
          work%group(it)=3
          counts(3)=counts(3)+1
        end do
      end if

      ! Pack each group in input order into ids(ptr(l-1)+1:ptr(l)).
      do l=1,4
        work%ptr(l)=work%ptr(l-1)+counts(l)
      end do
      cursor=work%ptr(0:3)
      do it=1,m
        l=work%group(it)
        cursor(l)=cursor(l)+1
        work%ids(cursor(l))=it
      end do

      ! Bound the close weights and rows. Stokes shares its maps across the leaf.
      nclose=work%ptr(4)-work%ptr(2)
      close_batch=nclose
      if (.not.stokes) close_batch=min(batch,nclose)
      capacity=max(maxval(work%ptr(1:2)-work%ptr(0:1)),close_batch)
      if (capacity==0) cycle panels
      if (allocated(work%potbuf)) then
        if (size(work%potbuf,kind=int64)<capacity) deallocate(work%txbuf,work%potbuf)
      end if
      if (.not.allocated(work%potbuf)) then
        allocate(work%txbuf(3,capacity),work%potbuf(capacity),stat=info)
        if (info/=0) then
          if (allocated(work%txbuf)) deallocate(work%txbuf)
          if (allocated(work%potbuf)) deallocate(work%potbuf)
          return
        end if
      end if

      if (helm) then
        if (allocated(work%zpotbuf)) then
          if (size(work%zpotbuf,kind=int64)<nout*capacity) deallocate(work%zpotbuf)
        end if
        if (.not.allocated(work%zpotbuf)) then
          allocate(work%zpotbuf(nout*capacity),stat=info)
          if (info/=0) return
        end if
        if (helm_slpn.or.helm_dlpn) zgrad(1:3,1:capacity)=>work%zpotbuf
      end if

      if (traction) then
        if (allocated(work%tnxbuf)) then
          if (size(work%tnxbuf,2,kind=int64)<capacity) deallocate(work%tnxbuf)
        end if
        if (.not.allocated(work%tnxbuf)) then
          allocate(work%tnxbuf(3,capacity),stat=info)
          if (info/=0) return
        end if
      end if

      if ((slpn.or.dlpn.or.stokes).and..not.helm) then
        if (allocated(work%gradbuf)) then
          if (size(work%gradbuf,2,kind=int64)<capacity) deallocate(work%gradbuf)
        end if
        if (.not.allocated(work%gradbuf)) then
          allocate(work%gradbuf(3,capacity),stat=info)
          if (info/=0) return
        end if
      end if

      if (dlpnn) then
        if (allocated(work%hessbuf)) then
          if (size(work%hessbuf,2,kind=int64)<capacity) deallocate(work%hessbuf)
        end if
        if (.not.allocated(work%hessbuf)) then
          allocate(work%hessbuf(6,capacity),stat=info)
          if (info/=0) return
        end if
      end if

      ! 4. Evaluate L1 and L2 interactions.
      do l=1,2
        first=work%ptr(l-1)+1
        nt=work%ptr(l)-work%ptr(l-1)
        if (nt==0) cycle

        ! Build this level's geometry and density.
        lo=ref%mid(l-1)+1
        hi=ref%mid(l)
        ns=hi-lo+1
        if (double_layer) then
          call pg_interpolate_r64(nf,nrho,ref%pair_a(:,0),ref%pair_b(:,0),int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),size(ref%mid_p_even,1,int64),work%geo,sx(:,1), &
               work%mid_sx(:,lo:hi),work%rho,work%mid_snx(:,lo:hi))
        else
          call pg_interpolate_r64(nf,nrho,ref%pair_a(:,0),ref%pair_b(:,0),int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),size(ref%mid_p_even,1,int64),work%geo,sx(:,1), &
               work%mid_sx(:,lo:hi),work%rho)
        end if
        do j=1,nt
          work%txbuf(:,j)=tx(:,work%ids(first+j-1))
        end do
        if (stokes) then
          rho3(1:3,1:ns)=>work%rho
          if (traction) then
            do j=1,nt
              work%tnxbuf(:,j)=tnx(:,work%ids(first+j-1))
            end do
          end if
          if (sto_dlpn) then
            call lp_sto3ddlpn_direct_r64(nt,work%txbuf(:,:nt),work%tnxbuf(:,:nt),ns, &
                 work%mid_sx(:,lo:hi),work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),rho3,work%gradbuf(:,:nt))
          else if (sto_slpn) then
            call lp_sto3dslpn_direct_r64(nt,work%txbuf(:,:nt),work%tnxbuf(:,:nt),ns, &
                 work%mid_sx(:,lo:hi),ref%mid_w(lo:hi),rho3,work%gradbuf(:,:nt))
          else if (sto_slp) then
            call lp_sto3dslp_direct_r64(nt,work%txbuf(:,:nt),ns,work%mid_sx(:,lo:hi), &
                 ref%mid_w(lo:hi),rho3,work%gradbuf(:,:nt))
          else
            call lp_sto3ddlp_direct_r64(nt,work%txbuf(:,:nt),ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),rho3,work%gradbuf(:,:nt))
          end if
          do j=1,nt
            id=work%ids(first+j-1)
            pot(1:3,id)=pot(1:3,id)+work%gradbuf(1:3,j)
          end do
          cycle
        end if
        if (helm) then
          work%zrho(:ns)=cmplx(work%rho(1:2*ns-1:2),work%rho(2:2*ns:2),r64)
          if (helm_slpn.or.helm_dlpn) then
            if (helm_dlpn) then
              call lp_helm3ddlpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),zk,work%zrho(:ns),zgrad(:,:nt),info)
            else
              call lp_helm3dslpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                   ref%mid_w(lo:hi),zk,work%zrho(:ns),zgrad(:,:nt),info)
            end if
          else if (helm_slp) then
            call lp_helm3dslp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                 ref%mid_w(lo:hi),zk,work%zrho(:ns),work%zpotbuf(:nt),info)
          else
            call lp_helm3ddlp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),zk,work%zrho(:ns),work%zpotbuf(:nt),info)
          end if
          if (info/=0) then
            info=-5
            return
          end if
          if (helm_slpn.or.helm_dlpn) then
            do j=1,nt
              id=work%ids(first+j-1)
              zpot(1:3,id)=zpot(1:3,id)+zgrad(1:3,j)
            end do
          else
            do j=1,nt
              id=work%ids(first+j-1)
              zpot(1,id)=zpot(1,id)+work%zpotbuf(j)
            end do
          end if
          cycle
        end if
        if (dlpnn) then
          call lp_lap3ddlpnn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
               work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),work%rho(1:ns),work%hessbuf(:,:nt))
          do j=1,nt
            pot(1:6,work%ids(first+j-1))=pot(1:6,work%ids(first+j-1))+work%hessbuf(1:6,j)
          end do
          cycle
        end if
        if (slpn.or.dlpn) then
          if (dlpn) then
            call lp_lap3ddlpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),work%rho(1:ns),work%gradbuf(:,:nt))
          else
            call lp_lap3dslpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                 ref%mid_w(lo:hi),work%rho(1:ns),work%gradbuf(:,:nt))
          end if
          do j=1,nt
            pot(1:3,work%ids(first+j-1))=pot(1:3,work%ids(first+j-1))+work%gradbuf(1:3,j)
          end do
          cycle
        end if
        if (slp) then
          call lp_lap3dslp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
               ref%mid_w(lo:hi),work%rho(1:ns),work%potbuf(1:nt))
        else
          call lp_lap3ddlp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
               work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),work%rho(1:ns),work%potbuf(1:nt))
        end if
        do j=1,nt
          pot(1,work%ids(first+j-1))=pot(1,work%ids(first+j-1))+work%potbuf(j)
        end do
      end do

      ! 5. Prepare one GL8 panel for the remaining near and all self targets.
      if (nclose==0) cycle panels

      ! Parent boundary data only apply to an unsplit patch.
      have_edge=npanel==1.and.present(sxbd)
      have_deriv=npanel==1.and.present(sxbd_deriv)

      ! A fully sampled boundary supplies both arrays. At the base rule
      ! either array may be omitted independently.
      info=-4
      nodes=g
      if (have_edge) then
        nodes=size(sxbd,2)
        if (nodes/=g.and.nodes/=nr) return
        if (any(shape(sxbd)/=[3,nodes,3])) return
      end if
      if (have_deriv) then
        if (any(shape(sxbd_deriv)/=[3,nodes,3])) return
      else if (nodes==nr) then
        return
      end if
      info=0

      if (.not.allocated(work%edge)) then
        allocate(work%edge(3,nr,3),work%deriv(3,nr,3),work%local_edge(3,nbd),work%local_deriv(3,nbd), &
                 work%fit_map(n*100*4),work%fit_pot(n*121*4),work%troot(3,batch),work%correction(6*batch), &
                 work%weff1(g,3,batch),work%weff3(g,3,batch),work%weff5(g,3,batch),work%w1(g,3,batch), &
                 work%line(12*nbd*batch),work%omega(batch),work%txt(3,batch),stat=info)
        if (info/=0) then
          if (allocated(work%edge)) deallocate(work%edge)
          if (allocated(work%deriv)) deallocate(work%deriv)
          if (allocated(work%local_edge)) deallocate(work%local_edge)
          if (allocated(work%local_deriv)) deallocate(work%local_deriv)
          if (allocated(work%fit_map)) deallocate(work%fit_map)
          if (allocated(work%fit_pot)) deallocate(work%fit_pot)
          if (allocated(work%troot)) deallocate(work%troot)
          if (allocated(work%correction)) deallocate(work%correction)
          if (allocated(work%weff1)) deallocate(work%weff1)
          if (allocated(work%weff3)) deallocate(work%weff3)
          if (allocated(work%weff5)) deallocate(work%weff5)
          if (allocated(work%w1)) deallocate(work%w1)
          if (allocated(work%line)) deallocate(work%line)
          if (allocated(work%omega)) deallocate(work%omega)
          if (allocated(work%txt)) deallocate(work%txt)
          return
        end if
      end if
      if (.not.allocated(work%rfc)) then
        allocate(work%rfc(3,batch),stat=info)
        if (info/=0) return
      end if

      if (nodes==nr) then
        work%edge(:,:,:)=sxbd
        work%deriv(:,:,:)=sxbd_deriv
      else
        ! Center before differentiating or refining, preserving supplied
        ! GL8 coordinates exactly in the first block of each edge.
        if (have_edge) then
          work%edge(:,:g,:)=sxbd
          do e=1,3
            do i=1,g
              base(:,i,e)=sxbd(:,i,e)-sx(:,1)
            end do
          end do
          add_from=g+1
        else
          call dgemm('T','T',3,nbd,n,1._r64,work%src,n,ref%edge_p,nbd,0._r64,base(1,1,1),3)
          work%edge(:,:g,:)=base
          add_from=1
        end if
        if (have_deriv) then
          tangent=sxbd_deriv
        else if (have_edge) then
          do e=1,3
            call dgemm('N','T',3,g,g,1._r64,base(1,1,e),3,ref%dgl,g,0._r64,tangent(1,1,e),3)
          end do
        else
          call dgemm('T','T',3,nbd,n,1._r64,work%src,n,ref%edge_dp,nbd,0._r64,tangent(1,1,1),3)
        end if
        work%deriv(:,:g,:)=tangent
        do e=1,3
          call dgemm('N','T',3,nr-g,g,1._r64,base(1,1,e),3,ref%refine(g+1,1),nr, &
                     0._r64,work%edge(1,g+1,e),3)
          call dgemm('N','T',3,nr-g,g,1._r64,tangent(1,1,e),3,ref%refine(g+1,1),nr, &
                     0._r64,work%deriv(1,g+1,e),3)
          do i=add_from,nr
            work%edge(:,i,e)=work%edge(:,i,e)+sx(:,1)
          end do
        end do
      end if

      ! 5.1. Gauge direction from the VR normals.
      qhat=sum(snx,dim=2)
      qhat=qhat/norm2(qhat)

      ! 5.2. Construct the local frame and lower the origin below the VR nodes.
      c0=sum(vertex,dim=2)/3
      u=vertex(:,2)-vertex(:,1)
      v=vertex(:,3)-vertex(:,1)
      e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
      e3=e3/norm2(e3)
      e1=(vertex(:,1)-c0)/norm2(vertex(:,1)-c0)
      R(1,:)=e1
      R(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
      R(3,:)=e3
      alpha=offset_factor/sqrt(2*sum(sw))
      lowest=minval(matmul(e3,sx-spread(c0,2,n)))
      c=c0-offset_factor*max(0._r64,-lowest)*e3
      frame=[reshape(R,[9]),c,alpha]

      ! 5.3. Local VR nodes. The order-8 fit builds, factors and solves in one step, see 6.1.
      do idx=1,n
        v=sx(:,idx)-c
        sxt(:,idx)=alpha*(R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3))
      end do

      ! 5.6. Pack the base GL nodes of all three edges in the patch frame.
      do e=1,3
        do i=1,g
          v=work%edge(:,i,e)-c
          work%local_edge(:,(e-1)*g+i)=alpha*(R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3))
          v=work%deriv(:,i,e)
          work%local_deriv(:,(e-1)*g+i)=alpha*(R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3))
        end do
      end do

      ! 5.7 and 5.8. The edge harmonics are part of the translation in 6.6.

      ! The third row of the frame follows the vertex winding. Use that
      ! gauge for the edge integral, then return the DLP in the snx orientation.
      orientation=sign(1._r64,dot_product(frame(3:9:3),qhat))
      qhat=orientation*qhat

      if (allocated(work%selfbuf)) then
        if (size(work%selfbuf,kind=int64)<close_batch) deallocate(work%selfbuf)
      end if
      if (.not.allocated(work%selfbuf)) then
        allocate(work%selfbuf(max(batch,close_batch)),stat=info)
        if (info/=0) return
      end if

      ! 6. Evaluate the selected operator at the near and self targets.
      rot=reshape(frame(:9),[3,3])
      origin=frame(10:12)
      alpha=frame(13)
      if (stokes) then
        first=work%ptr(2)+1
        do j=1,nclose
          id=work%ids(first+j-1)
          work%txbuf(:,j)=tx(:,id)
          work%selfbuf(j)=self(id)
          if (traction) work%tnxbuf(:,j)=tnx(:,id)
        end do
        ! Match source normals to the edge winding. Traction keeps the supplied target normal.
        if (sto_slpn) then
          call lp_sto3dslpn_closepanel_r64(nclose,work%txbuf(:,:nclose),work%tnxbuf(:,:nclose), &
               work%selfbuf(:nclose),sx,orientation*snx,vertex,gl,ref%nq,work%edge,work%deriv,qhat,frame,ref%fit_order,work%local_edge,work%local_deriv, &
               ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,ref%wparam,ref%refine, &
               work%gradbuf(:,:nclose),sigma,info,har_leaf=npanel>1)
        else if (sto_slp) then
          call lp_sto3dslp_closepanel_r64(nclose,work%txbuf(:,:nclose),work%selfbuf(:nclose), &
               sx,orientation*snx,vertex,gl,ref%nq,work%edge,work%deriv,qhat,frame,ref%fit_order,work%local_edge,work%local_deriv, &
               ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,ref%wparam,ref%refine, &
               work%gradbuf(:,:nclose),sigma,info,har_leaf=npanel>1)
        else if (sto_dlpn) then
          call lp_sto3ddlpn_closepanel_r64(nclose,work%txbuf(:,:nclose),work%tnxbuf(:,:nclose), &
               work%selfbuf(:nclose),sx,orientation*snx,vertex,gl,ref%nq,work%edge,work%deriv,qhat,frame,ref%fit_order,work%local_edge,work%local_deriv, &
               ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,ref%wparam,ref%refine, &
               work%gradbuf(:,:nclose),sigma,info,har_leaf=npanel>1)
        else
          call lp_sto3ddlp_closepanel_r64(nclose,work%txbuf(:,:nclose),work%selfbuf(:nclose), &
               sx,orientation*snx,vertex,gl,ref%nq,work%edge,work%deriv,qhat,frame,ref%fit_order,work%local_edge,work%local_deriv, &
               ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,ref%wparam,ref%refine, &
               work%gradbuf(:,:nclose),sigma,info,har_leaf=npanel>1)
        end if
        if (info/=0) return
        factor=merge(1._r64,orientation,sto_slp.or.sto_slpn)
        do j=1,nclose
          id=work%ids(first+j-1)
          pot(1:3,id)=pot(1:3,id)+factor*work%gradbuf(1:3,j)
        end do
        cycle panels
      end if

      ! 6.1. SLP and SLPn both fit [0, sigma*R*n] using the edge winding.
      do idx=1,n
        v=snx(:,idx)
        normal(:,idx)=orientation*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      end do
      if (helm) then
        ! Decide once per leaf using all near/self pairs, before the 256-target batches.
        allocate(close_tx(3,nclose),stat=info)
        if (info/=0) return
        do j=1,nclose
          close_tx(:,j)=tx(:,work%ids(work%ptr(2)+j))
        end do
        wave=abs(zk)*lp_helm3ddlp_rmax_r64(nclose,close_tx,sx)
        if (wave>lp_helm3d_waves) then
          info=-5
          return
        end if
        nfit=n
        if (.not.helm_dlpn) then
          ! Separate the smooth part, and reduce the densities of all targets to a shared real basis.
          allocate(phase(n,2,nclose),smooth(nout*nclose),qr_basis(n,qr_width),stat=info)
          if (info/=0) return
          if (helm_slpn) then
            call lp_helm3dslpn_split_apply_r64(nclose,close_tx,sx,sw,zk,zsigma_leaf,phase,smooth)
          else if (helm_slp) then
            call lp_helm3dslp_split_apply_r64(nclose,close_tx,sx,sw,zk,zsigma_leaf,phase,smooth)
          else
            call lp_helm3ddlp_split_apply_r64(nclose,close_tx,sx,orientation*snx,sw,zk,zsigma_leaf,phase,smooth)
          end if
          use_qr=wave<=qr_cutoff
          if (use_qr) then
            call lp_helm3d_split_basis_r64(nclose,phase,1.e-10_r64,nfit,qr_basis)
            use_qr=nfit>0
          end if
          ! The coefficients of each density in the basis, or in the Koornwinder modes.
          if (.not.use_qr) nfit=n
          allocate(qr_left(2,nclose,nfit),stat=info)
          if (info/=0) return
          if (use_qr) then
            call dgemm('T','N',2*int(nclose),int(nfit),n,1._r64,phase,n,qr_basis,n,0._r64,qr_left,2*int(nclose))
          else
            call dgemm('T','T',2*int(nclose),n,n,1._r64,phase,n,ref%koorn_u,n,0._r64,qr_left,2*int(nclose))
          end if
          deallocate(phase)
        else
          use_qr=.false.
        end if
        deallocate(close_tx)

        ! Fit the basis, or all Koornwinder modes, once per leaf.
        allocate(fit(4,n,nfit),stat=info)
        if (info/=0) return
        do i=1,int(nfit)
          if (use_qr) then
            density(1,:)=qr_basis(:,i)
          else if (helm_dlpn) then
            density(1,:)=ref%koorn_v(:,ref%koorn_order(i))
          else
            density(1,:)=ref%koorn_v(:,i)
          end if
          if (helm_slp.or.helm_slpn) then
            ! Lift each scalar RHS B into the vector part of [0, orientation*R*n B].
            do idx=1,n
              fit(1,idx,i)=0
              fit(2:4,idx,i)=normal(:,idx)*density(1,idx)
            end do
          else
            fit(1,:,i)=density(1,:)
            fit(2:4,:,i)=0
          end if
        end do
        if (allocated(qr_basis)) deallocate(qr_basis)
        if (helm_slp) then
          call qa_lap3dslp_build_fit_r64(nfit,sxt,ref%fit_order,fit,work%fit_map,work%fit_pot,info)
        else
          call qa_lap3ddlp_build_fit_r64(nfit,sxt,ref%fit_order,fit,work%fit_map,info)
        end if
        deallocate(fit)
        if (info/=0) return
        nrow=nout*int(batch)
        if (allocated(work%modal_rows)) then
          if (size(work%modal_rows,1)<nrow) deallocate(work%modal_rows)
        end if
        if (.not.allocated(work%modal_rows)) then
          allocate(work%modal_rows(nrow,n),stat=info)
          if (info/=0) return
        end if
        if (helm_dlpn) then
          if (allocated(work%helm_rows)) then
            if (size(work%helm_rows,kind=int64)<nout*batch*nv) deallocate(work%helm_rows)
          end if
          if (.not.allocated(work%helm_rows)) then
            allocate(work%helm_rows(nout*batch*nv),stat=info)
            if (info/=0) return
          end if
        end if
      else
        if (slpn.or.slp) then
          do idx=1,n
            density(1,idx)=0
            density(2:4,idx)=normal(:,idx)*sigma(1,idx)
          end do
        else
          density(1,:)=sigma(1,:)
          density(2:4,:)=0
        end if
        if (slp) then
          call qa_lap3dslp_build_fit_r64(1_int64,sxt,ref%fit_order,density,work%fit_map,work%fit_pot,info)
        else
          call qa_lap3ddlp_build_fit_r64(1_int64,sxt,ref%fit_order,density,work%fit_map,info)
        end if
        if (info/=0) return
      end if

    close_batches: do first=work%ptr(2)+1,work%ptr(4),close_batch
      nclose=min(close_batch,work%ptr(4)-first+1)
      do j=1,nclose
        id=work%ids(first+j-1)
        work%txbuf(:,j)=tx(:,id)
        work%selfbuf(j)=self(id)
      end do

      ! 6.2. Find each target-edge root, choose rfc and build SSQ weights.
      max_power=merge(5,merge(3,1,dlpn),second_order)
      call linepot_build_ssq_weights_r64(nclose,work%txbuf,gl,3_int64,ref%nq,work%edge(:,:g,:), &
           ref%tgl,ref%legmat,ref%transform_hi,ref%transform_lo,work%rfc,work%troot,work%w1,work%weff1, &
           max_power=max_power,correction=work%correction)

      ! 6.3. Use 1, 2, 3 or 4 subpanels for rfc=0:3. Preserve the rfc=4 SSQ weights.
      call linepot_line3weights_uniform_refinement_r64(nclose,work%txbuf,gl,3_int64,work%rfc,ref%nq,work%edge, &
           ref%wparam,ref%refine,work%weff1,work%weff3,work%weff5,max_power=max_power)

      ! 6.4. Use the same roots and levels for the solid angle and add 2*pi on self targets.
      endpoints(:,1,:)=vertex(:,[3,1,2])
      endpoints(:,2,:)=vertex
      work%omega(:nclose)=0
      call solidangle_evaluate_solid_angle_integral_fast_r64(nclose,work%txbuf,gl,3_int64,ref%nq, &
           work%edge,work%deriv,ref%wparam,endpoints,qhat,ref%tgl,ref%wgl,ref%legmat, &
           ref%transform_hi,ref%transform_lo,work%rfc,work%troot,work%omega,ssq_w1=work%w1,weff1=work%weff1)
      ! For a parent self target, distinguish the branch near -2*pi on its
      ! own leaf from the branch near zero on the other leaves.
      where (work%selfbuf(:nclose).and.(npanel==1.or.work%omega(:nclose) < -pi)) work%omega(:nclose)=work%omega(:nclose)+2*pi

      ! 6.5. Prepare the local targets, the weights of the local distance and the SSQ remainder.
      ! Only DLPn and DLPnn have powers above 1/R.
      do j=1,nclose
        v=work%txbuf(:,j)-origin
        work%txt(:,j)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      end do
      work%weff1(:,:,:nclose)=(1/alpha)*work%weff1(:,:,:nclose)
      if (max_power>1) work%weff3(:,:,:nclose)=(1/alpha**3)*work%weff3(:,:,:nclose)
      if (max_power>3) work%weff5(:,:,:nclose)=(1/alpha**5)*work%weff5(:,:,:nclose)
      if (dlpn.or.second_order) lambda=[(sqrt((1-ref%tgl(i)**2)*ref%wgl(i))*(-1)**i,i=1,g)]
      if (second_order) then
        call linepot_lap3ddlpnn_edge_weights_r64(nclose,work%txt,work%local_edge,ref%tgl,lambda, &
             work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%weff5,work%line)
      else if (dlpn) then
        call linepot_lap3ddlpn_edge_weights_r64(nclose,work%txt,work%local_edge,ref%tgl,lambda, &
             work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%line)
      end if

      ! 6.6 and 6.7. Translate the fitted coefficients, contract the edge integrands and add the
      ! solid-angle term in one pass. Then rotate out of the local frame.
      if (helm) then
        nrow=nout*int(nclose)
        packed(1:nrow,1:nfit)=>work%modal_rows
        if (helm_dlpn) then
          zrows(1:nrow,1:n)=>work%helm_rows
          allocate(rows(nrow,n),chi(nclose,n),modal_chi(nclose,n),stat=info)
          if (info/=0) return
          call qa_lap3ddlpn_edge_translate_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
               nfit,work%fit_map,work%weff1,work%line,work%omega,alpha*transpose(rot),packed,modal_chi)
          call dgemm('N','N',nrow,20,20,1._r64,packed,nrow,ref%koorn_u_even,20,0._r64,rows,nrow)
          call dgemm('N','N',nrow,16,16,1._r64,packed(:,21:n),nrow,ref%koorn_u_odd,16,0._r64,rows(1,21),nrow)
          call dgemm('N','N',int(nclose),20,20,1._r64,modal_chi,int(nclose),ref%koorn_u_even,20,0._r64,chi,int(nclose))
          call dgemm('N','N',int(nclose),16,16,1._r64,modal_chi(1,21),int(nclose),ref%koorn_u_odd,16, &
                     0._r64,chi(1,21),int(nclose))
          ! Recover the leaf nodes in compact storage before the distance-dependent split.
          do col=1,16
            packed(:,ref%koorn_pair_a(col))=rows(:,col)+rows(:,20+col)
            packed(:,ref%koorn_pair_b(col))=rows(:,col)-rows(:,20+col)
            modal_chi(:,ref%koorn_pair_a(col))=chi(:,col)+chi(:,20+col)
            modal_chi(:,ref%koorn_pair_b(col))=chi(:,col)-chi(:,20+col)
          end do
          do col=17,20
            packed(:,ref%koorn_pair_a(col))=rows(:,col)
            modal_chi(:,ref%koorn_pair_a(col))=chi(:,col)
          end do
          call lp_helm3ddlpn_split_r64(nclose,work%txbuf,sx,orientation*snx,sw,zk,packed,modal_chi,zrows)
          deallocate(rows,chi,modal_chi)
          call zgemv('N',nrow,n,(1._r64,0._r64),zrows,nrow,zsigma_leaf,1,(0._r64,0._r64),work%zpotbuf,1)
        else
          if (helm_slpn) then
            call qa_lap3dslpn_edge_translate_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
                 nfit,work%fit_map,work%weff1,work%omega,transpose(rot),packed)
          else if (helm_slp) then
            call qa_lap3dslp_edge_translate_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
                 nfit,work%fit_map,work%fit_pot,work%weff1,work%omega,packed)
            packed=packed/alpha
          else
            call qa_lap3ddlp_edge_translate_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
                 nfit,work%fit_map,work%weff1,work%omega,packed)
          end if
          ! Contract with the densities of each target and add its smooth part.
          id=first-work%ptr(2)-1
          do i=1,nout
            do j=1,nclose
              work%zpotbuf(nout*(j-1)+i)=smooth((i-1)*size(smooth,kind=int64)/nout+id+j)
            end do
          end do
          do i=1,int(nfit)
            if (helm_slpn) then
              do j=1,nclose
                do l=1,3
                  zgrad(l,j)=zgrad(l,j)+cmplx(packed(3*(j-1)+l,i)*qr_left(1,id+j,i),packed(3*(j-1)+l,i)*qr_left(2,id+j,i),r64)
                end do
              end do
            else
              do j=1,nclose
                work%zpotbuf(j)=work%zpotbuf(j)+cmplx(packed(j,i)*qr_left(1,id+j,i),packed(j,i)*qr_left(2,id+j,i),r64)
              end do
            end if
          end do
        end if
      else if (dlpnn) then
        call qa_lap3ddlpnn_translate_edge_integrand_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
             work%fit_map,work%weff1,work%line,work%omega,work%hessbuf)
        do j=1,nclose
          do l=1,6
            local_hess(hrow(l),hcol(l))=work%hessbuf(l,j)
            local_hess(hcol(l),hrow(l))=work%hessbuf(l,j)
          end do
          physical=alpha**2*matmul(transpose(rot),matmul(local_hess,rot))
          do l=1,6
            work%hessbuf(l,j)=physical(hrow(l),hcol(l))
          end do
        end do
      else if (dlpn) then
        call qa_lap3ddlpn_translate_edge_integrand_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
             work%fit_map,work%weff1,work%line,work%omega,work%gradbuf)
        do j=1,nclose
          u=work%gradbuf(:,j)
          work%gradbuf(:,j)=alpha*(u(1)*rot(1,:)+u(2)*rot(2,:)+u(3)*rot(3,:))
        end do
      else if (slpn) then
        call qa_lap3dslpn_translate_edge_integrand_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
             work%fit_map,work%weff1,work%omega,work%gradbuf)
        do j=1,nclose
          u=work%gradbuf(:,j)
          work%gradbuf(:,j)=(u(1)*rot(1,:)+u(2)*rot(2,:)+u(3)*rot(3,:))
        end do
      else if (slp) then
        call qa_lap3dslp_translate_edge_integrand_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
             work%fit_map,work%fit_pot,work%weff1,work%omega,work%potbuf)
        work%potbuf(:nclose)=work%potbuf(:nclose)/alpha
      else
        call qa_lap3ddlp_translate_edge_integrand_r64(nclose,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
             work%fit_map,work%weff1,work%omega,work%potbuf)
      end if

      ! 7. Add the close results in target order.
      do j=1,nclose
        id=work%ids(first+j-1)
        if (helm_dlpn) then
          zpot(1:3,id)=zpot(1:3,id)+orientation*zgrad(1:3,j)
        else if (helm_slpn) then
          zpot(1:3,id)=zpot(1:3,id)+zgrad(1:3,j)
        else if (helm_slp) then
          zpot(1,id)=zpot(1,id)+work%zpotbuf(j)
        else if (helm) then
          zpot(1,id)=zpot(1,id)+orientation*work%zpotbuf(j)
        else if (dlpnn) then
          pot(1:6,id)=pot(1:6,id)+orientation*work%hessbuf(1:6,j)
        else if (dlpn) then
          pot(1:3,id)=pot(1:3,id)+orientation*work%gradbuf(1:3,j)
        else if (slpn) then
          pot(1:3,id)=pot(1:3,id)+work%gradbuf(1:3,j)
        else if (slp) then
          pot(1,id)=pot(1,id)+work%potbuf(j)
        else
          pot(1,id)=pot(1,id)+orientation*work%potbuf(j)
        end if
      end do
    end do close_batches
    if (allocated(qr_left)) deallocate(qr_left,smooth)

    end associate
    end do panels
  end subroutine rrq8_apply_r64

  ! Matrix for one VR8 source patch and the m supplied targets.
  ! Supply A for a real kernel or zA for a complex kernel. Components
  ! vary fastest, matching sigma(nin,36) and pot(nout,m) in rrq8_apply_r64.
  ! Entry ((i-1)*nout+b, (j-1)*nin+a) maps component a at source node j
  ! to component b at target i. Laplace DLP and SLP use nin=nout=1 and A(m,36).
  ! Laplace SLPn and DLPn use nin=1, nout=3 and A(3*m,36) in xyz order per target.
  ! Laplace DLPnn uses nin=1, nout=6 and A(6*m,36) in xx, xy, xz, yy, yz, zz order.
  ! Helmholtz SLP and DLP use nin=nout=1, complex wavenumber zpars(1) and zA(m,36).
  ! Helmholtz SLPn and DLPn use nin=1, nout=3, zpars(1) and zA(3*m,36) in xyz order per target.
  ! Stokes SLP, DLP, SLPn and DLPn use nin=nout=3 and A(3*m,108) with xyz components at each node.
  ! Stokes SLPn and DLPn require tnx(3,m) and return traction.
  ! Assemble L1, L2, near and self rows in the original target order.
  subroutine rrq8_matrix_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                             nin, nout, ref, work, timeinfo, info, &
                             A, zA, rpars, zpars, tnx, &
                             r_vert, sxbd, sxbd_deriv)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    use patchgeom, only: pg_route_r64, pg_surface_bend_r64, pg_interpolate_r64
    use lp_sto3d_mod, only: lp_sto3ddlp_paired_matrix_r64 => lp8_sto3ddlp_paired_matrix_r64, &
         lp_sto3dslp_paired_matrix_r64 => lp8_sto3dslp_paired_matrix_r64, &
         lp_sto3dslpn_paired_matrix_r64 => lp8_sto3dslpn_paired_matrix_r64, &
         lp_sto3ddlpn_paired_matrix_r64 => lp8_sto3ddlpn_paired_matrix_r64
    use lp_helm3d_mod, only: lp_helm3ddlp_paired_matrix_r64 => lp8_helm3ddlp_paired_matrix_r64, &
         lp_helm3dslp_paired_matrix_r64 => lp8_helm3dslp_paired_matrix_r64, &
         lp_helm3dslpn_paired_matrix_r64 => lp8_helm3dslpn_paired_matrix_r64, &
         lp_helm3ddlpn_paired_matrix_r64 => lp8_helm3ddlpn_paired_matrix_r64
    use lp_lap3d_mod, only: lp_lap3ddlp_paired_matrix_r64 => lp8_lap3ddlp_paired_matrix_r64, &
         lp_lap3dslpn_paired_matrix_r64 => lp8_lap3dslpn_paired_matrix_r64, &
         lp_lap3dslp_paired_matrix_r64 => lp8_lap3dslp_paired_matrix_r64, &
         lp_lap3ddlpn_paired_matrix_r64 => lp8_lap3ddlpn_paired_matrix_r64, &
         lp_lap3ddlpnn_paired_matrix_r64 => lp8_lap3ddlpnn_paired_matrix_r64
    use lp_helm3d_close_mod, only: lp_helm3d_waves => lp8_helm3d_waves, &
         lp_helm3ddlp_rmax_r64 => lp8_helm3ddlp_rmax_r64, lp_helm3ddlp_split_r64 => lp8_helm3ddlp_split_r64, &
         lp_helm3dslp_split_r64 => lp8_helm3dslp_split_r64, lp_helm3dslpn_split_r64 => lp8_helm3dslpn_split_r64, &
         lp_helm3ddlpn_split_r64 => lp8_helm3ddlpn_split_r64
    use quatapprox, only: qa_lap3ddlp_build_fit_r64, qa_lap3dslp_build_fit_r64, &
         qa_lap3ddlp_edge_translate_r64, qa_lap3dslp_edge_translate_r64, &
         qa_lap3dslpn_edge_translate_r64, qa_lap3ddlpn_edge_translate_r64, qa_lap3ddlpnn_edge_translate_r64, &
         qa_gemm, qa_paired_gemm
    use quatapprox, only: qa_sto3d_build_fit_map_r64, qa_sto3d_edge_translate_r64
    use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64 => linepot8_build_ssq_weights_r64, &
         linepot_line3weights_uniform_refinement_r64
    use linepot_lap3d_edge_weights_mod, only: linepot_lap3ddlpn_edge_weights_r64 => linepot8_lap3ddlpn_edge_weights_r64, &
         linepot_lap3ddlpnn_edge_weights_r64, &
         linepot_sto3ddlp_edge_weights_r64, linepot_sto3dslpn_edge_weights_r64, linepot_sto3ddlpn_edge_weights_r64
    use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64
    integer, intent(in) :: ikernel, nin, nout
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(r64), intent(in), target :: sx(3,36), snx(3,36), sw(36)
    real(r64), intent(in), target :: rts(3,36), rps(3,36)
    type(rrq8_reference), intent(in) :: ref
    type(rrq8_workspace), intent(inout), target :: work
    real(r64), intent(inout) :: timeinfo(10)
    integer, intent(out) :: info

    real(r64), intent(out), optional :: A(nout*m,nin*36)
    complex(r64), intent(out), optional :: zA(nout*m,nin*36)
    real(r64), intent(in), optional :: rpars(:)
    complex(r64), intent(in), optional :: zpars(:)
    real(r64), intent(in), optional :: tnx(3,m)
    real(r64), intent(in), optional :: r_vert(3,3), sxbd(:,:,:), sxbd_deriv(:,:,:)

    integer, parameter :: n=int(nv), g=int(gl), nr=int(ne), nbd=3*g
    real(r64), parameter :: offset_factor=1.25_r64, pi=acos(-1._r64)
    external :: dgemm

    integer :: i, idx, k, l, p, e, b
    integer(int64) :: j, id, nclose
    logical :: slpn, slp, dlpn, dlpnn, helm, helm_dlpn, sto_dlp, sto_slp, sto_slpn, stokes
    logical :: sto_dlpn, traction, second_order, double_layer
    complex(r64) :: zk
    complex(r64), pointer, contiguous :: zrows(:,:)

    integer :: npanel, ipanel, level, depth(maxpanel)
    integer :: cut_edge(maxpanel-1,maxpanel), branch(maxpanel-1,maxpanel)
    integer :: longest(maxpanel)
    real(r64), target :: centered(3,n)
    real(r64) :: du(3,3), dv(3,3), corner(3,3), corner_normal(3,3), chord2(3), gap2(3)
    real(r64) :: normal_ratio(maxpanel), eta(maxpanel), height
    real(r64) :: samples(n,9), child_jac(2,2), u(3), v(3), cross(3), area, orient
    real(r64), pointer, contiguous :: px(:,:), pnx(:,:), pw(:)
    real(r64), pointer, contiguous :: pts(:,:), pps(:,:)

    real(r64) :: rt(3), rp(3), normal(3,n), bend(7), cut(2,3)
    integer(int64) :: it, counts(4), cursor(4)
    integer(int64) :: first, nt, lo, hi, ns, nf, mid_batch
    integer :: nrow, row, mid_components, col_a, col_b

    logical :: have_edge, have_deriv
    integer :: nodes, add_from
    real(r64) :: vertex(3,3), base(3,g,3), tangent(3,g,3)
    real(r64) :: qhat(3), frame(13), orientation
    real(r64) :: R(3,3), c(3), alpha, c0(3), e1(3), e3(3), lowest, sxt(3,n)

    real(r64) :: rot(3,3), origin(3), endpoints(3,2,3), lambda(g)
    real(r64) :: txc(3,batch), tnt(3,batch)
    logical :: selfc(batch)
    integer :: max_power
    real(r64), allocatable :: close_tx(:,:)
    real(r64), pointer, contiguous :: chi(:,:), modal_chi(:,:)
    real(r64), pointer, contiguous :: packed(:,:), rows(:,:), smooth(:,:)
    real(r64), pointer, contiguous :: vr_sx(:,:), vr_snx(:,:), vr_sw(:)
    real(r64) :: even, odd

    integer :: col
    real(r64) :: values(6), factor, fit(4,n,n)

    ! 1. Check ikernel, component counts and the required inputs and outputs.
    sto_dlp=ikernel==RRQ8_STO3DDLP
    sto_slp=ikernel==RRQ8_STO3DSLP
    sto_slpn=ikernel==RRQ8_STO3DSLPN
    sto_dlpn=ikernel==RRQ8_STO3DDLPN
    traction=sto_slpn.or.sto_dlpn
    stokes=sto_dlp.or.sto_slp.or.traction
    second_order=ikernel==RRQ8_LAP3DDLPNN
    slpn=ikernel==RRQ8_LAP3DSLPN.or.ikernel==RRQ8_HELM3DSLPN
    slp=ikernel==RRQ8_LAP3DSLP.or.ikernel==RRQ8_HELM3DSLP
    helm_dlpn=ikernel==RRQ8_HELM3DDLPN
    dlpn=ikernel==RRQ8_LAP3DDLPN.or.helm_dlpn
    dlpnn=ikernel==RRQ8_LAP3DDLPNN
    helm=ikernel==RRQ8_HELM3DDLP.or.ikernel==RRQ8_HELM3DSLP.or.ikernel==RRQ8_HELM3DSLPN.or.helm_dlpn
    info=-3
    if (helm) then
      if (nin/=1.or.nout/=merge(3,1,slpn.or.dlpn).or.present(A).or..not.present(zA).or..not.present(zpars)) return
      if (size(zpars)==0) return
      zk=zpars(1)
      if (.not.ieee_is_finite(real(zk,r64)).or..not.ieee_is_finite(aimag(zk))) return
    else if (stokes) then
      if (nin/=3.or.nout/=3.or..not.present(A).or.present(zA)) return
      if (traction.and..not.present(tnx)) return
    else
      if (ikernel/=RRQ8_LAP3DDLP.and..not.slpn.and..not.slp.and..not.dlpn.and..not.dlpnn) return
      if (nin/=1.or.nout/=merge(6,merge(3,1,slpn.or.dlpn),dlpnn).or..not.present(A).or.present(zA)) return
    end if
    info=0
    double_layer=.not.(slp.or.slpn.or.sto_slp.or.sto_slpn)
    work%ptr=0
    ! The real interpolation matrices act on both parts of each complex entry.
    mid_components=merge(2*nout,nout,helm)
    if (stokes) mid_components=merge(9,6,sto_dlpn)

    ! Prepare source geometry only. Regular patches keep the original input arrays.
    npanel=1
    depth(1)=0
    centered=sx-spread(sx(:,1),2,n)
    px=>centered
    pts=>rts
    pps=>rps
    info=-1
    i=1
    do while (npanel<maxpanel)
      ! Rate the root once, then only the two children of the last cut.
      do b=1,min(npanel,2)
        p=merge(i,npanel,b==1)
        if (npanel>1) then
          px=>work%har_sx(:,:,p)
          pts=>work%har_rts(:,:,p)
          pps=>work%har_rps(:,:,p)
        end if
        call dgemm('N','T',3,3,n,1._r64,px,3,ref%corners,3,0._r64,corner,3)
        call dgemm('N','T',3,3,n,1._r64,pts,3,ref%corners,3,0._r64,du,3)
        call dgemm('N','T',3,3,n,1._r64,pps,3,ref%corners,3,0._r64,dv,3)
        do idx=1,3
          u=du(:,idx)
          v=dv(:,idx)
          cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
          area=norm2(cross)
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
        normal_ratio(p)=sqrt(maxval(gap2))/har_normal_gap

        ! Eta is the maximum distance to the corner plane divided by the shortest altitude.
        u=corner(:,2)-corner(:,1)
        v=corner(:,3)-corner(:,1)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=norm2(cross)
        if (.not.ieee_is_finite(area).or.area<=0) return
        cross=cross/area
        height=0
        do idx=1,n
          height=max(height,abs(dot_product(cross,px(:,idx)-corner(:,1))))
        end do
        eta(p)=height*sqrt(chord2(longest(p)))/area
        if (.not.ieee_is_finite(eta(p))) return
      end do

      ! Resolve excessive normal variation before selecting a leaf by eta.
      i=maxloc(normal_ratio(:npanel),dim=1)
      if (normal_ratio(i)<=1._r64) then
        i=maxloc(eta(:npanel),dim=1)
        if (eta(i)<=har_eta) exit
      end if
      e=longest(i)
      if (npanel==1) then
        if (.not.allocated(work%har_sx)) then
          allocate(work%har_sx(3,n,maxpanel),work%har_snx(3,n,maxpanel),work%har_sw(n,maxpanel), &
                   work%har_rts(3,n,maxpanel),work%har_rps(3,n,maxpanel),stat=info)
          if (info/=0) then
            if (allocated(work%har_sx)) deallocate(work%har_sx)
            if (allocated(work%har_snx)) deallocate(work%har_snx)
            if (allocated(work%har_sw)) deallocate(work%har_sw)
            if (allocated(work%har_rts)) deallocate(work%har_rts)
            if (allocated(work%har_rps)) deallocate(work%har_rps)
            return
          end if
        end if
        info=-1
      else
        px=>work%har_sx(:,:,i)
        pts=>work%har_rts(:,:,i)
        pps=>work%har_rps(:,:,i)
      end if

      ! Rotate the longest edge to 3->1 before applying the canonical maps.
      do idx=1,n
        k=ref%cycle_vr(idx,e)
        samples(idx,1:3)=px(:,k)
        samples(idx,4:6)=pts(:,k)
        samples(idx,7:9)=pps(:,k)
      end do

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
        call dgemm('N','N',n,9,n,1._r64,ref%transfer(1,1,b),n,samples,n,0._r64,work%src,n)
        do k=1,2
          child_jac(:,k)=ref%cycle_jac(:,1,e)*ref%child_jac(1,k,b)+ref%cycle_jac(:,2,e)*ref%child_jac(2,k,b)
        end do
        do idx=1,n
          work%har_sx(:,idx,p)=work%src(idx,1:3)
          work%har_rts(:,idx,p)=child_jac(1,1)*work%src(idx,4:6)+child_jac(2,1)*work%src(idx,7:9)
          work%har_rps(:,idx,p)=child_jac(1,2)*work%src(idx,4:6)+child_jac(2,2)*work%src(idx,7:9)
        end do
      end do
    end do

    if (npanel>1) then
      ! Preserve the supplied normal orientation on all leaves.
      orient=0
      do idx=1,n
        u=rts(:,idx)
        v=rps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      do i=1,npanel
        ! Finish the VR8 geometry. Step 5 reconstructs the boundary only if needed.
        do idx=1,n
          u=work%har_rts(:,idx,i)
          v=work%har_rps(:,idx,i)
          cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
          area=norm2(cross)
          if (.not.ieee_is_finite(area).or.area<=0) return
          work%har_sx(:,idx,i)=work%har_sx(:,idx,i)+sx(:,1)
          work%har_snx(:,idx,i)=cross*(orient/area)
          work%har_sw(idx,i)=ref%vr_w(idx)*area
        end do
      end do
    end if
    info=0

    if (traction) then
      if (allocated(work%tnxbuf)) then
        if (size(work%tnxbuf,2,kind=int64)<batch) deallocate(work%tnxbuf)
      end if
      if (.not.allocated(work%tnxbuf)) then
        allocate(work%tnxbuf(3,batch),stat=info)
        if (info/=0) return
      end if
    end if
    ! Close rows of the Stokes layers have nine entries per target and node.
    nrow=merge(9,mid_components,stokes)*int(batch)
    if (allocated(work%modal_rows)) then
      if (size(work%modal_rows,1)<nrow) deallocate(work%modal_rows)
    end if
    if (.not.allocated(work%modal_rows)) then
      allocate(work%modal_rows(nrow,nv),stat=info)
      if (info/=0) return
    end if
    ! Keep the target and potential buffers paired for reuse by rrq8_apply_r64.
    if (allocated(work%potbuf)) then
      if (size(work%potbuf,kind=int64)<batch) deallocate(work%txbuf,work%potbuf)
    end if
    if (.not.allocated(work%potbuf)) then
      allocate(work%txbuf(3,batch),work%potbuf(batch),stat=info)
      if (info/=0) then
        if (allocated(work%txbuf)) deallocate(work%txbuf)
        if (allocated(work%potbuf)) deallocate(work%potbuf)
        return
      end if
    end if
    if (allocated(work%Kbuf)) then
      if (size(work%Abuf,1)<nrow) deallocate(work%Kbuf,work%Abuf)
    end if
    if (.not.allocated(work%Kbuf)) then
      allocate(work%Kbuf(nrow*nmax),work%Abuf(nrow,nv),stat=info)
      if (info/=0) then
        if (allocated(work%Kbuf)) deallocate(work%Kbuf)
        if (allocated(work%Abuf)) deallocate(work%Abuf)
        return
      end if
    end if
    if (npanel>1) then
      if (helm) then
        zA=0
      else
        A=0
      end if
    end if

    panels: do ipanel=1,npanel

    if (npanel==1) then
      px=>sx
      pnx=>snx
      pw=>sw
      pts=>rts
      pps=>rps
    else
      px=>work%har_sx(:,:,ipanel)
      pnx=>work%har_snx(:,:,ipanel)
      pw=>work%har_sw(:,ipanel)
      pts=>work%har_rts(:,:,ipanel)
      pps=>work%har_rps(:,:,ipanel)

      ! Follow the same cyclic shifts and child maps as the leaf geometry.
      ! The first cut permutes columns of the canonical transfer matrix.
      e=cut_edge(1,ipanel)
      b=branch(1,ipanel)
      work%har_P(:,ref%cycle_vr(:,e))=ref%transfer(:,:,b)
      do level=2,depth(ipanel)
        e=cut_edge(level,ipanel)
        b=branch(level,ipanel)
        work%modal_rows(:nv,:)=work%har_P(ref%cycle_vr(:,e),:)
        call dgemm('N','N',int(nv),int(nv),int(nv),1._r64,ref%transfer(1,1,b),int(nv), &
                   work%modal_rows,size(work%modal_rows,1),0._r64,work%har_P,int(nv))
      end do
    end if

    associate(sx=>px, snx=>pnx, sw=>pw, rts=>pts, rps=>pps)

      ! 2. Build L1-L2 geometry for this patch.
      ! Center positions before interpolation. Choose one orientation for the
      ! whole patch so the refined normals agree with the supplied VR normals.
      orient=0
      do idx=1,n
        rt=rts(:,idx)
        rp=rps(:,idx)
        work%src(idx,1:3)=sx(:,idx)-sx(:,1)
        work%src(idx,4:6)=rt
        work%src(idx,7:9)=rp
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        normal(:,idx)=cross
        work%jac(idx)=norm2(cross)
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      info=-1
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0.or..not.minval(work%jac)>0) return
      orient=sign(1._r64,orient)

      ! The Jacobian goes with the columns of a single layer and with the normal
      ! of a double layer, so that the weights of the rules are constants.
      nf=merge(6,4,double_layer)
      do idx=1,n
        k=int(nf)*(idx-1)
        work%geo(k+nf)=0
        work%geo(k+1:k+3)=work%src(idx,1:3)
        if (double_layer) work%geo(k+4:k+6)=orient*normal(:,idx)
      end do

      ! The first three columns of src are VR positions relative to sx(:,1).
      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
        vertex=0
        do i=1,n
          do k=1,3
            vertex(:,k)=vertex(:,k)+ref%corners(k,i)*work%src(i,1:3)
          end do
        end do
        do i=1,3
          vertex(:,i)=vertex(:,i)+sx(:,1)
        end do
      end if
      u=vertex(:,2)-vertex(:,1)
      v=vertex(:,3)-vertex(:,1)
      if (.not.norm2([u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)])>0) return
      do l=1,2
        lo=ref%mid(l-1)+1
        hi=ref%mid(l)
        if (double_layer) then
          call pg_interpolate_r64(nf,0_int64,ref%pair_a(:,0),ref%pair_b(:,0),int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),size(ref%mid_p_even,1,int64),work%geo,sx(:,1), &
               work%mid_sx(:,lo:hi),work%rho,work%mid_snx(:,lo:hi))
        else
          call pg_interpolate_r64(nf,0_int64,ref%pair_a(:,0),ref%pair_b(:,0),int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),size(ref%mid_p_even,1,int64),work%geo,sx(:,1), &
               work%mid_sx(:,lo:hi),work%rho)
        end if
      end do
      info=0

      ! 3. Classify the supplied targets.
      if (allocated(work%group)) then
        if (size(work%group,kind=int64)<m) deallocate(work%group,work%ids)
      end if
      if (.not.allocated(work%group)) then
        allocate(work%group(m),work%ids(m),stat=info)
        if (info/=0) then
          if (allocated(work%group)) deallocate(work%group)
          if (allocated(work%ids)) deallocate(work%ids)
          return
        end if
      end if

      ! A target on the parent can be well separated from a child.
      do it=1,m
        work%group(it)=merge(1,0,npanel==1.and.self(it))
      end do
      k=cuts(ikernel)
      cut=1+ref%margin*(reshape([ref%cut(:,k),ref%over(:,k),ref%surf(:,merge(1,2,k==1))],[2,3])-1)
      if (k==1.or.k==6) then
        call pg_surface_bend_r64(sx,vertex,ref%on_surface,bend)
        call pg_route_r64(m,tx,vertex,cut(:,1),cut(:,2),cut(:,3),bend, &
                           group=work%group,counts=counts)
      else
        call pg_route_r64(m,tx,vertex,cut(:,1),cut(:,2),group=work%group,counts=counts)
      end if
      if (npanel>1) then
        ! On its own leaf it is near, also where a bend raises it to the cuts.
        do it=1,m
          l=work%group(it)
          if (.not.self(it).or.l/=2) cycle
          counts(l)=counts(l)-1
          work%group(it)=3
          counts(3)=counts(3)+1
        end do
      end if

      ! Pack each group in input order into ids(ptr(l-1)+1:ptr(l)).
      do l=1,4
        work%ptr(l)=work%ptr(l-1)+counts(l)
      end do
      cursor=work%ptr(0:3)
      do it=1,m
        l=work%group(it)
        cursor(l)=cursor(l)+1
        work%ids(cursor(l))=it
      end do

      ! 4. Multiply the even and odd blocks of the weighted kernel and P for each active level.
      ! Short batches keep the kernel in or near the first cache.
      mid_batch=max(8,120/(4*mid_components)*4)
      do l=1,2
        if (work%ptr(l)==work%ptr(l-1)) cycle
        lo=ref%mid(l-1)+1
        hi=ref%mid(l)
        ns=hi-lo+1
        do first=work%ptr(l-1)+1,work%ptr(l),mid_batch
          nt=min(mid_batch,work%ptr(l)-first+1)
          do j=1,nt
            work%txbuf(:,j)=tx(:,work%ids(first+j-1))
            if (traction) work%tnxbuf(:,j)=tnx(:,work%ids(first+j-1))
          end do

          ! Form sums and differences of independently weighted physical columns.
          nrow=mid_components*int(nt)
          ! For a real wavenumber the smooth part takes the nodes of the leaf.
          nullify(vr_sx,vr_snx,vr_sw,smooth)
          if (helm) then
            if (aimag(zk)==0) then
              nrow=nout*int(nt)
              vr_sx=>sx
              vr_snx=>snx
              vr_sw=>sw
              smooth(1:nrow,1:n)=>work%Kbuf(1+nrow*ns:)
            end if
          end if
          if (sto_dlp) then
            call lp_sto3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (sto_slp) then
            call lp_sto3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 ref%mid_w(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (sto_slpn) then
            call lp_sto3dslpn_paired_matrix_r64(nt,work%txbuf,work%tnxbuf,ns,work%mid_sx(:,lo:hi), &
                 ref%mid_w(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (sto_dlpn) then
            call lp_sto3ddlpn_paired_matrix_r64(nt,work%txbuf,work%tnxbuf,ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (helm_dlpn) then
            call lp_helm3ddlpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf,info, &
                 vr_sx,vr_snx,vr_sw,smooth)
          else if (helm.and.slpn) then
            call lp_helm3dslpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 ref%mid_w(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf,info, &
                 vr_sx,vr_sw,smooth)
          else if (helm.and.slp) then
            call lp_helm3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 ref%mid_w(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf,info, &
                 vr_sx,vr_sw,smooth)
          else if (helm) then
            call lp_helm3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf,info, &
                 vr_sx,vr_snx,vr_sw,smooth)
          else if (dlpnn) then
            call lp_lap3ddlpnn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (dlpn) then
            call lp_lap3ddlpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (slpn) then
            call lp_lap3dslpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi),ref%mid_w(lo:hi), &
                 ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else if (slp) then
            call lp_lap3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi),ref%mid_w(lo:hi), &
                 ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
          else
            call lp_lap3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),ref%mid_w(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                 ref%neven(l),ref%nodd(l),work%Kbuf)
          end if
          if (info/=0) then
            info=-5
            return
          end if
          rows(1:nrow,1:n)=>work%Abuf
          call qa_paired_gemm(nrow,ref%neven(l),ref%nodd(l),work%Kbuf,nrow, &
                               ref%mid_q_even(:,:,l),ref%mid_q_odd(:,:,l),size(ref%mid_q_even,1), &
                               ref%pair_a(:,0),ref%pair_b(:,0),work%Abuf,nrow)

          if (npanel==1) then
            ! Scatter the target rows, with the Jacobian that a single layer's density takes.
            do col=1,n
              factor=merge(1._r64,work%jac(col),double_layer)
              if (sto_dlpn) then
                do j=1,nt
                  id=3*(work%ids(first+j-1)-1)
                  row=9*(int(j)-1)
                  do k=1,3
                    values(1:3)=factor*rows(row+3*k-2:row+3*k,col)
                    A(id+1:id+3,3*(col-1)+k)=values(1:3)
                  end do
                end do
              else if (stokes) then
                do j=1,nt
                  id=3*(work%ids(first+j-1)-1)
                  row=6*(int(j)-1)
                  values=factor*rows(row+1:row+6,col)
                  A(id+1:id+3,3*col-2)=values(1:3)
                  A(id+1,3*col-1)=values(2)
                  A(id+2:id+3,3*col-1)=values(4:5)
                  A(id+1,3*col)=values(3)
                  A(id+2:id+3,3*col)=values(5:6)
                end do
              else if (helm.and.nout==3) then
                do j=1,nt
                  id=3*(work%ids(first+j-1)-1)
                  if (associated(smooth)) then
                    row=3*(int(j)-1)
                    values(1:3)=factor*rows(row+1:row+3,col)
                    zA(id+1,col)=cmplx(values(1),smooth(row+1,col),r64)
                    zA(id+2,col)=cmplx(values(2),smooth(row+2,col),r64)
                    zA(id+3,col)=cmplx(values(3),smooth(row+3,col),r64)
                  else
                    row=6*(int(j)-1)
                    values=factor*rows(row+1:row+6,col)
                    zA(id+1,col)=cmplx(values(1),values(2),r64)
                    zA(id+2,col)=cmplx(values(3),values(4),r64)
                    zA(id+3,col)=cmplx(values(5),values(6),r64)
                  end if
                end do
              else if (helm) then
                do j=1,nt
                  id=work%ids(first+j-1)
                  if (associated(smooth)) then
                    zA(id,col)=cmplx(factor*rows(j,col),smooth(j,col),r64)
                  else
                    zA(id,col)=cmplx(factor*rows(2*j-1,col), &
                                     factor*rows(2*j,col),r64)
                  end if
                end do
              else if (nout==1) then
                do j=1,nt
                  A(work%ids(first+j-1),col)=factor*rows(j,col)
                end do
              else if (nout==3) then
                do j=1,nt
                  id=3*(work%ids(first+j-1)-1)
                  row=3*(int(j)-1)
                  values(1:3)=factor*rows(row+1:row+3,col)
                  A(id+1:id+3,col)=values(1:3)
                end do
              else
                do j=1,nt
                  id=6*(work%ids(first+j-1)-1)
                  row=6*(int(j)-1)
                  A(id+1:id+6,col)=factor*rows(row+1:row+6,col)
                end do
              end if
            end do
            cycle
          end if

          ! Transfer the columns of a leaf to the VR8 nodes of the patch and add them.
          do col=1,n
            work%modal_rows(:nrow,col)=merge(1._r64,work%jac(col),double_layer)*rows(:nrow,col)
          end do
          call qa_gemm(nrow,int(nv),int(nv),work%modal_rows,size(work%modal_rows,1), &
                        work%har_P,int(nv),work%Abuf,size(work%Abuf,1))
          if (associated(smooth)) &
            call qa_gemm(nrow,int(nv),int(nv),smooth,nrow,work%har_P,int(nv),work%modal_rows,size(work%modal_rows,1))
          do col=1,n
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              row=nout*(int(j)-1)
              if (sto_dlpn) then
                do b=1,3
                  A(id+1:id+3,3*(col-1)+b)=A(id+1:id+3,3*(col-1)+b)+work%Abuf(3*row+3*b-2:3*row+3*b,col)
                end do
              else if (stokes) then
                values=work%Abuf(2*row+1:2*row+6,col)
                A(id+1:id+3,3*col-2)=A(id+1:id+3,3*col-2)+values(1:3)
                A(id+1:id+3,3*col-1)=A(id+1:id+3,3*col-1)+values([2,4,5])
                A(id+1:id+3,3*col)=A(id+1:id+3,3*col)+values([3,5,6])
              else if (associated(smooth)) then
                zA(id+1:id+nout,col)=zA(id+1:id+nout,col)+cmplx(work%Abuf(row+1:row+nout,col), &
                     work%modal_rows(row+1:row+nout,col),r64)
              else if (helm) then
                zA(id+1:id+nout,col)=zA(id+1:id+nout,col)+cmplx(work%Abuf(2*row+1:2*(row+nout)-1:2,col), &
                     work%Abuf(2*row+2:2*(row+nout):2,col),r64)
              else
                A(id+1:id+nout,col)=A(id+1:id+nout,col)+work%Abuf(row+1:row+nout,col)
              end if
            end do
          end do
        end do
      end do

      ! 5. For near and self targets, reconstruct missing vertices and edge data.
      !    Prepare the patch frame, orientation and Koornwinder fits once.
      nclose=work%ptr(4)-work%ptr(2)
      if (nclose==0) cycle panels

      ! Parent boundary data only apply to an unsplit patch.
      have_edge=npanel==1.and.present(sxbd)
      have_deriv=npanel==1.and.present(sxbd_deriv)

      ! A fully sampled boundary supplies both arrays. At the base rule
      ! either array may be omitted independently.
      info=-4
      nodes=g
      if (have_edge) then
        nodes=size(sxbd,2)
        if (nodes/=g.and.nodes/=nr) return
        if (any(shape(sxbd)/=[3,nodes,3])) return
      end if
      if (have_deriv) then
        if (any(shape(sxbd_deriv)/=[3,nodes,3])) return
      else if (nodes==nr) then
        return
      end if
      info=0

      if (.not.allocated(work%edge)) then
        allocate(work%edge(3,nr,3),work%deriv(3,nr,3),work%local_edge(3,nbd),work%local_deriv(3,nbd), &
                 work%fit_map(n*100*4),work%fit_pot(n*121*4),work%troot(3,batch),work%correction(6*batch), &
                 work%weff1(g,3,batch),work%weff3(g,3,batch),work%weff5(g,3,batch),work%w1(g,3,batch), &
                 work%line(12*nbd*batch),work%omega(batch),work%txt(3,batch),stat=info)
        if (info/=0) then
          if (allocated(work%edge)) deallocate(work%edge)
          if (allocated(work%deriv)) deallocate(work%deriv)
          if (allocated(work%local_edge)) deallocate(work%local_edge)
          if (allocated(work%local_deriv)) deallocate(work%local_deriv)
          if (allocated(work%fit_map)) deallocate(work%fit_map)
          if (allocated(work%fit_pot)) deallocate(work%fit_pot)
          if (allocated(work%troot)) deallocate(work%troot)
          if (allocated(work%correction)) deallocate(work%correction)
          if (allocated(work%weff1)) deallocate(work%weff1)
          if (allocated(work%weff3)) deallocate(work%weff3)
          if (allocated(work%weff5)) deallocate(work%weff5)
          if (allocated(work%w1)) deallocate(work%w1)
          if (allocated(work%line)) deallocate(work%line)
          if (allocated(work%omega)) deallocate(work%omega)
          if (allocated(work%txt)) deallocate(work%txt)
          return
        end if
      end if
      if (.not.allocated(work%rfc)) then
        allocate(work%rfc(3,batch),stat=info)
        if (info/=0) return
      end if

      if (nodes==nr) then
        work%edge(:,:,:)=sxbd
        work%deriv(:,:,:)=sxbd_deriv
      else
        ! Center before differentiating or refining, preserving supplied
        ! GL8 coordinates exactly in the first block of each edge.
        if (have_edge) then
          work%edge(:,:g,:)=sxbd
          do e=1,3
            do i=1,g
              base(:,i,e)=sxbd(:,i,e)-sx(:,1)
            end do
          end do
          add_from=g+1
        else
          call dgemm('T','T',3,nbd,n,1._r64,work%src,n,ref%edge_p,nbd,0._r64,base(1,1,1),3)
          work%edge(:,:g,:)=base
          add_from=1
        end if
        if (have_deriv) then
          tangent=sxbd_deriv
        else if (have_edge) then
          do e=1,3
            call dgemm('N','T',3,g,g,1._r64,base(1,1,e),3,ref%dgl,g,0._r64,tangent(1,1,e),3)
          end do
        else
          call dgemm('T','T',3,nbd,n,1._r64,work%src,n,ref%edge_dp,nbd,0._r64,tangent(1,1,1),3)
        end if
        work%deriv(:,:g,:)=tangent
        do e=1,3
          call dgemm('N','T',3,nr-g,g,1._r64,base(1,1,e),3,ref%refine(g+1,1),nr, &
                     0._r64,work%edge(1,g+1,e),3)
          call dgemm('N','T',3,nr-g,g,1._r64,tangent(1,1,e),3,ref%refine(g+1,1),nr, &
                     0._r64,work%deriv(1,g+1,e),3)
          do i=add_from,nr
            work%edge(:,i,e)=work%edge(:,i,e)+sx(:,1)
          end do
        end do
      end if

      ! 5.1. Gauge direction from the VR normals.
      qhat=sum(snx,dim=2)
      qhat=qhat/norm2(qhat)

      ! 5.2. Construct the local frame and lower the origin below the VR nodes.
      c0=sum(vertex,dim=2)/3
      u=vertex(:,2)-vertex(:,1)
      v=vertex(:,3)-vertex(:,1)
      e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
      e3=e3/norm2(e3)
      e1=(vertex(:,1)-c0)/norm2(vertex(:,1)-c0)
      R(1,:)=e1
      R(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
      R(3,:)=e3
      alpha=offset_factor/sqrt(2*sum(sw))
      lowest=minval(matmul(e3,sx-spread(c0,2,n)))
      c=c0-offset_factor*max(0._r64,-lowest)*e3
      frame=[reshape(R,[9]),c,alpha]

      ! 5.3. Local VR nodes. The order-8 fit builds, factors and solves in one step, see 6.1.
      do idx=1,n
        v=sx(:,idx)-c
        sxt(:,idx)=alpha*(R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3))
      end do

      ! 5.6. Pack the base GL nodes of all three edges in the patch frame.
      do e=1,3
        do i=1,g
          v=work%edge(:,i,e)-c
          work%local_edge(:,(e-1)*g+i)=alpha*(R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3))
          v=work%deriv(:,i,e)
          work%local_deriv(:,(e-1)*g+i)=alpha*(R(:,1)*v(1)+R(:,2)*v(2)+R(:,3)*v(3))
        end do
      end do

      ! 5.7 and 5.8. The edge harmonics are part of the translation in 6.6.

      ! The third row of the frame follows the vertex winding. Use that
      ! gauge for the edge integral, then return the DLP in the snx orientation.
      orientation=sign(1._r64,dot_product(frame(3:9:3),qhat))
      qhat=orientation*qhat

      rot=reshape(frame(:9),[3,3])
      origin=frame(10:12)
      alpha=frame(13)
      do idx=1,n
        v=snx(:,idx)
        normal(:,idx)=orientation*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
      end do

      ! 5.9. Fit all Koornwinder modes once per leaf.
      if (stokes) then
        if (.not.allocated(work%sto_map)) then
          allocate(work%sto_map,stat=info)
          if (info/=0) return
        end if
        call qa_sto3d_build_fit_map_r64(int(ikernel,c_int),sxt,normal,ref%fit_order,ref%koorn_u,ref%koorn_v, &
             int(nbd,int64),work%local_edge,work%local_deriv,work%sto_map,info)
      else
        ! SLP and SLPn both fit [0,orientation*R*n] times the modes.
        do i=1,n
          if (slpn.or.slp) then
            do idx=1,n
              fit(1,idx,i)=0
              fit(2:4,idx,i)=normal(:,idx)*ref%koorn_v(idx,ref%koorn_order(i))
            end do
          else
            k=i
            if (dlpn.or.dlpnn) k=ref%koorn_order(i)
            fit(1,:,i)=ref%koorn_v(:,k)
            fit(2:4,:,i)=0
          end if
        end do
        if (slp) then
          call qa_lap3dslp_build_fit_r64(nv,sxt,ref%fit_order,fit,work%fit_map,work%fit_pot,info)
        else
          call qa_lap3ddlp_build_fit_r64(nv,sxt,ref%fit_order,fit,work%fit_map,info)
        end if
      end if
      if (info/=0) return

      ! 6. Construct rows for near and self targets.
      if (helm) then
        allocate(close_tx(3,nclose),stat=info)
        if (info/=0) return
        do j=1,nclose
          close_tx(:,j)=tx(:,work%ids(work%ptr(2)+j))
        end do
        if (abs(zk)*lp_helm3ddlp_rmax_r64(nclose,close_tx,sx)>lp_helm3d_waves) then
          info=-5
          return
        end if
        deallocate(close_tx)
        if (allocated(work%helm_rows)) then
          if (size(work%helm_rows,kind=int64)<nout*batch*nv) deallocate(work%helm_rows)
        end if
        if (.not.allocated(work%helm_rows)) then
          allocate(work%helm_rows(nout*batch*nv),stat=info)
          if (info/=0) return
        end if
      end if

      do first=work%ptr(2)+1,work%ptr(4),batch
        nt=min(batch,work%ptr(4)-first+1)

        ! 6.1. Pack near and self targets for this batch.
        do j=1,nt
          id=work%ids(first+j-1)
          txc(:,j)=tx(:,id)
          selfc(j)=self(id)
          if (traction) then
            v=tnx(:,id)
            tnt(:,j)=(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
          end if
        end do

        ! 6.2. Find each target-edge root, choose rfc and build SSQ weights.
        max_power=merge(5,merge(3,1,dlpn.or.sto_dlp.or.sto_slpn),second_order.or.sto_dlpn)
        call linepot_build_ssq_weights_r64(nt,txc,gl,3_int64,ref%nq,work%edge(:,:g,:), &
             ref%tgl,ref%legmat,ref%transform_hi,ref%transform_lo,work%rfc,work%troot,work%w1,work%weff1, &
             max_power=max_power,correction=work%correction)

        ! 6.3. Use 1, 2, 3 or 4 subpanels for rfc=0:3. Preserve the rfc=4 SSQ weights.
        call linepot_line3weights_uniform_refinement_r64(nt,txc,gl,3_int64,work%rfc,ref%nq,work%edge, &
             ref%wparam,ref%refine,work%weff1,work%weff3,work%weff5,max_power=max_power)

        ! 6.4. Use the same roots and levels for the solid angle and add 2*pi on self targets.
        endpoints(:,1,:)=vertex(:,[3,1,2])
        endpoints(:,2,:)=vertex
        work%omega(:nt)=0
        call solidangle_evaluate_solid_angle_integral_fast_r64(nt,txc,gl,3_int64,ref%nq, &
             work%edge,work%deriv,ref%wparam,endpoints,qhat,ref%tgl,ref%wgl,ref%legmat, &
             ref%transform_hi,ref%transform_lo,work%rfc,work%troot,work%omega,ssq_w1=work%w1,weff1=work%weff1)
        ! For a parent self target, distinguish the branch near -2*pi on its
        ! own leaf from the branch near zero on the other leaves.
        where (selfc(:nt).and.(npanel==1.or.work%omega(:nt) < -pi)) work%omega(:nt)=work%omega(:nt)+2*pi

        ! 6.5. Prepare the local targets, the weights of the local distance and the SSQ remainder.
        do j=1,nt
          v=txc(:,j)-origin
          work%txt(:,j)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
        end do
        work%weff1(:,:,:nt)=(1/alpha)*work%weff1(:,:,:nt)
        if (max_power>1) work%weff3(:,:,:nt)=(1/alpha**3)*work%weff3(:,:,:nt)
        if (max_power>3) work%weff5(:,:,:nt)=(1/alpha**5)*work%weff5(:,:,:nt)
        if (max_power>1) lambda=[(sqrt((1-ref%tgl(i)**2)*ref%wgl(i))*(-1)**i,i=1,g)]
        if (second_order) then
          call linepot_lap3ddlpnn_edge_weights_r64(nt,work%txt,work%local_edge,ref%tgl,lambda, &
               work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%weff5,work%line)
        else if (dlpn) then
          call linepot_lap3ddlpn_edge_weights_r64(nt,work%txt,work%local_edge,ref%tgl,lambda, &
               work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%line)
        else if (sto_dlp) then
          call linepot_sto3ddlp_edge_weights_r64(nt,work%txt,work%local_edge,ref%tgl,lambda, &
               work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%line)
        else if (sto_slpn) then
          call linepot_sto3dslpn_edge_weights_r64(nt,work%txt,tnt,work%local_edge,ref%tgl,lambda, &
               work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%line)
        else if (sto_dlpn) then
          call linepot_sto3ddlpn_edge_weights_r64(nt,work%txt,tnt,work%local_edge,ref%tgl,lambda, &
               work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%weff5,work%line)
        end if

        ! 6.6 and 6.7. Transposed edge moments, contracted with the fitted modes.
        nrow=nout*nin*int(nt)
        packed(1:nrow,1:n)=>work%modal_rows
        if (stokes) then
          call qa_sto3d_edge_translate_r64(int(ikernel,c_int),nt,work%txt,tnt,int(nbd,int64),work%local_edge, &
               work%local_deriv,sxt,normal,ref%koorn_u,work%sto_map,work%weff1,work%line,work%omega,rot,packed)
          factor=1
          if (sto_slp) factor=1/alpha
          if (sto_dlp) factor=orientation
          if (sto_dlpn) factor=orientation*alpha
        else if (dlpnn) then
          call qa_lap3ddlpnn_edge_translate_r64(nt,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
               work%fit_map,work%weff1,work%line,work%omega,alpha*transpose(rot),packed)
          factor=orientation
        else if (helm_dlpn) then
          call qa_lap3ddlpn_edge_translate_r64(nt,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
               nv,work%fit_map,work%weff1,work%line,work%omega,alpha*transpose(rot),packed,work%Kbuf)
          factor=orientation
        else if (dlpn) then
          call qa_lap3ddlpn_edge_translate_r64(nt,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
               nv,work%fit_map,work%weff1,work%line,work%omega,alpha*transpose(rot),packed)
          factor=orientation
        else if (slpn) then
          call qa_lap3dslpn_edge_translate_r64(nt,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
               nv,work%fit_map,work%weff1,work%omega,transpose(rot),packed)
          factor=1
        else if (slp) then
          call qa_lap3dslp_edge_translate_r64(nt,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
               nv,work%fit_map,work%fit_pot,work%weff1,work%omega,packed)
          factor=1/alpha
        else
          call qa_lap3ddlp_edge_translate_r64(nt,work%txt,int(nbd,int64),work%local_edge,work%local_deriv, &
               nv,work%fit_map,work%weff1,work%omega,packed)
          factor=orientation
        end if

        ! The Stokes rows act on the density's nodal values already.
        rows(1:nrow,1:n)=>work%Abuf
        if (slp.or.slpn.or.dlpn.or.dlpnn) then
          call qa_gemm(nrow,20,20,packed,nrow,ref%koorn_u_even,20,rows,nrow)
          call qa_gemm(nrow,16,16,packed(:,21:),nrow,ref%koorn_u_odd,16,rows(:,21:),nrow)
          if (helm.or.npanel>1) then
            ! Recover leaf VR8 columns before splitting or HAR transfer.
            do col=1,16
              packed(:,ref%koorn_pair_a(col))=factor*(rows(:,col)+rows(:,20+col))
              packed(:,ref%koorn_pair_b(col))=factor*(rows(:,col)-rows(:,20+col))
            end do
            do col=17,20
              packed(:,ref%koorn_pair_a(col))=factor*rows(:,col)
            end do
          end if
          if (helm_dlpn) then
            modal_chi(1:nt,1:n)=>work%Kbuf
            chi(1:nt,1:n)=>work%Kbuf(nt*n+1:)
            call qa_gemm(int(nt),20,20,modal_chi,int(nt),ref%koorn_u_even,20,chi,int(nt))
            call qa_gemm(int(nt),16,16,modal_chi(:,21:),int(nt),ref%koorn_u_odd,16,chi(:,21:),int(nt))
            do col=1,16
              modal_chi(:,ref%koorn_pair_a(col))=factor*(chi(:,col)+chi(:,20+col))
              modal_chi(:,ref%koorn_pair_b(col))=factor*(chi(:,col)-chi(:,20+col))
            end do
            do col=17,20
              modal_chi(:,ref%koorn_pair_a(col))=factor*chi(:,col)
            end do
          end if
          if (helm.or.npanel>1) factor=1
        else if (.not.stokes) then
          call qa_gemm(nrow,n,n,packed,nrow,ref%koorn_u,n,rows,nrow)
          packed=>rows
          rows(1:nrow,1:n)=>work%modal_rows
          if (helm) packed=factor*packed
        end if

        ! 6.8. Split the Helmholtz rows.
        if (helm) then
          zrows(1:nrow,1:n)=>work%helm_rows
          if (helm_dlpn) then
            call lp_helm3ddlpn_split_r64(nt,txc,sx,snx,sw,zk,packed,modal_chi,zrows)
          else if (slpn) then
            call lp_helm3dslpn_split_r64(nt,txc,sx,sw,zk,packed,zrows)
          else if (slp) then
            call lp_helm3dslp_split_r64(nt,txc,sx,sw,zk,packed,zrows)
          else
            call lp_helm3ddlp_split_r64(nt,txc,sx,snx,sw,zk,packed,zrows)
          end if
        end if

        ! 7. Restore the VR8 columns, transfer split rows and scatter in target order.
        if (helm) then
          if (npanel>1) then
            ! Reuse the real row buffer for each part of the complex leaf matrix.
            rows(1:nrow,1:n)=>work%Abuf
            rows=real(zrows,r64)
            call qa_gemm(nrow,n,n,rows,nrow,work%har_P,n,work%modal_rows,size(work%modal_rows,1))
            rows=aimag(zrows)
            call qa_gemm(nrow,n,n,rows,nrow,work%har_P,n,work%modal_rows(nrow+1,1),size(work%modal_rows,1))
          end if
          do col=1,n
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              row=nout*(int(j)-1)
              if (npanel>1) then
                zA(id+1:id+nout,col)=zA(id+1:id+nout,col)+cmplx(work%modal_rows(row+1:row+nout,col), &
                     work%modal_rows(nrow+row+1:nrow+row+nout,col),r64)
              else if (nout==3) then
                zA(id+1:id+3,col)=zrows(row+1:row+3,col)
              else
                zA(id+1,col)=zrows(row+1,col)
              end if
            end do
          end do
          cycle
        end if
        if (npanel==1.and.(slp.or.slpn.or.dlpn.or.dlpnn)) then
          ! On a regular panel fuse column recovery with scatter.
          do col=1,16
            col_a=ref%koorn_pair_a(col)
            col_b=ref%koorn_pair_b(col)
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              row=nout*(int(j)-1)
              do i=1,nout
                even=factor*rows(row+i,col)
                odd=factor*rows(row+i,20+col)
                A(id+i,col_a)=even+odd
                A(id+i,col_b)=even-odd
              end do
            end do
          end do
          do col=17,20
            col_a=ref%koorn_pair_a(col)
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              row=nout*(int(j)-1)
              A(id+1:id+nout,col_a)=factor*rows(row+1:row+nout,col)
            end do
          end do
          cycle
        end if
        if (npanel>1) then
          call qa_gemm(nrow,n,n,packed,nrow,work%har_P,n,rows,nrow)
        else
          rows=>packed
        end if
        ! Column b of a Stokes node follows its rows for all targets.
        do col=1,n
          do b=1,nin
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              row=nout*((b-1)*int(nt)+int(j)-1)
              if (npanel>1) then
                A(id+1:id+nout,nin*(col-1)+b)=A(id+1:id+nout,nin*(col-1)+b)+factor*rows(row+1:row+nout,col)
              else if (nout==1) then
                A(id+1,nin*(col-1)+b)=factor*rows(row+1,col)
              else if (nout==3) then
                A(id+1:id+3,nin*(col-1)+b)=factor*rows(row+1:row+3,col)
              else
                A(id+1:id+6,nin*(col-1)+b)=factor*rows(row+1:row+6,col)
              end if
            end do
          end do
        end do
      end do

    end associate
    end do panels
  end subroutine rrq8_matrix_r64
end module rrq8_mod
