module rrq16_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
#ifdef RRQ16_LINUX_X86
  use, intrinsic :: iso_c_binding, only: c_bool
#define QA16_APPLY ,apply=.true._c_bool
#else
#define QA16_APPLY
#endif
  use linepot16_lap3d_edge_weights_mod, only: &
       linepot16_lap3ddlpn_edge_weights_r64, linepot16_lap3ddlpnn_edge_weights_r64
  implicit none
  private
  public :: rrq16_reference_r64, rrq16_apply_r64, rrq16_matrix_r64

  integer, parameter, public :: RRQ16_LAP3DDLP = 1, RRQ16_LAP3DSLPN = 2, RRQ16_LAP3DSLP = 3, RRQ16_LAP3DDLPN = 4
  integer, parameter, public :: RRQ16_LAP3DDLPNN = 5, RRQ16_HELM3DDLP = 6, RRQ16_HELM3DSLP = 7
  integer, parameter, public :: RRQ16_HELM3DSLPN = 8, RRQ16_HELM3DDLPN = 9
  integer, parameter, public :: RRQ16_STO3DDLP = 10, RRQ16_STO3DSLP = 11, RRQ16_STO3DSLPN = 12
  integer, parameter, public :: RRQ16_STO3DDLPN = 13
  integer, parameter :: hrow(6)=[1,1,1,2,2,3], hcol(6)=[1,2,3,2,3,3]

  integer(int64), parameter :: degree=15, nv=136, gl=16
  integer(int64), parameter :: segments(4)=[1,4,8,16], ne=gl*sum(segments)
  integer(int64), parameter :: gl24=24, ne24=gl24*sum(segments)
  integer(int64), parameter :: har_degree=20, n20=(har_degree+1)*(har_degree+2)/2
  integer, parameter :: maxpanel=8
  real(r64), parameter :: har_angle=40._r64, har_eta=0.20_r64
  real(r64), parameter :: har_normal_gap=2*sin(har_angle*acos(-1._r64)/360)

  type, public :: rrq16_reference
    real(r64) :: uv(2,nv), vr_w(nv)
    integer(int64) :: mid(0:4), levels(0:4), offsets(45), types(44)
    real(r64), allocatable :: mid_p(:,:), mid_w(:)
    integer(c_int) :: neven(0:2), nodd(0:2), pair_a(307,0:2), pair_b(307,0:2)
    real(r64), allocatable :: mid_p_even(:,:,:), mid_p_odd(:,:,:)
    integer(int64) :: nq(4)
    real(r64) :: tgl(gl), wgl(gl), dgl(gl,gl), legmat(gl,gl)
    real(r64) :: corners(3,nv), edge_p(3*gl,nv), edge_dp(3*gl,nv)
    real(r64) :: wparam(ne), refine(ne,gl)
    real(r64) :: transform_hi(gl,gl), transform_lo(gl,gl)
    real(r64) :: koorn_u(nv,nv), koorn_v(nv,nv)
    real(r64) :: koorn_u_even(72,72), koorn_u_odd(64,64)
    integer :: koorn_order(nv), koorn_pair_a(72), koorn_pair_b(72)
    real(r64) :: refxy(2,nv), zref_inv(nv,nv), dxi(nv,nv), deta(nv,nv), poly2(nv,6)
    integer(int64) :: nq24(4)
    real(r64) :: tgl24(gl24), wgl24(gl24), legmat24(gl24,gl24)
    real(r64) :: wparam24(ne24), refine24(ne24,gl24)
    real(r64) :: transform_hi24(gl24,gl24), transform_lo24(gl24,gl24)
    real(r64) :: edge_p24(3*gl24,nv), edge_dp24(3*gl24,nv)
    integer :: cycle_vertex(3,3), cycle_vr(nv,3)
    real(r64) :: cycle_jac(2,2,3), child_uv(2,3,2), child_jac(2,2,2)
    real(r64), allocatable :: transfer(:,:,:)
    real(r64), allocatable :: har_fit(:,:)
    real(r64), allocatable :: har_cycle(:,:)
    real(r64), allocatable :: har_restrict(:,:,:)
    real(r64) :: har_edge_p(3*gl24+3,n20)
    real(r64) :: har_edge_dp(3*gl24,n20)
  end type rrq16_reference

  type, public :: rrq16_workspace
    real(r64), allocatable :: har_sx(:,:,:), har_snx(:,:,:)
    real(r64), allocatable :: har_sw(:,:)
    real(r64), allocatable :: har_rts(:,:,:), har_rps(:,:,:)
    real(r64), allocatable :: har_r_vert(:,:,:)
    real(r64), allocatable :: har_sxbd(:,:,:,:), har_sxbd_deriv(:,:,:,:)
    real(r64), allocatable :: har_P(:,:)

    real(r64) :: src(nv,9)
    real(r64), allocatable :: geo(:,:)
    real(r64), allocatable :: mid_sx(:,:), mid_snx(:,:), mid_sw(:)
    real(r64) :: centers(3,14), radii2(14)
    integer, allocatable :: group(:)
    integer(int64), allocatable :: ids(:)
    integer(int64) :: ptr(0:4)
    real(r64), allocatable :: rho(:)
    complex(r64), allocatable :: zrho(:), zpotbuf(:)
    real(r64), allocatable :: txbuf(:,:), potbuf(:)
    real(r64), allocatable :: tnxbuf(:,:)
    real(r64), allocatable :: gradbuf(:,:)
    real(r64), allocatable :: hessbuf(:,:)
    real(r64), allocatable :: Kbuf(:), Abuf(:,:)
    complex(r64), allocatable :: helm_rows(:)
    real(r64), allocatable :: edge(:,:,:), deriv(:,:,:)
    real(r64), allocatable :: md(:,:), lu(:,:,:), fm(:,:)
    real(r64), allocatable :: fit_rhs(:,:,:)
    real(r64), allocatable :: fit_map(:,:)
    real(r64), allocatable :: slpn_work(:,:,:)
    real(r64), allocatable :: modal_rows(:,:)
    real(r64), allocatable :: local_edge(:,:), local_deriv(:,:), edge_basis(:,:), edge_values(:,:)
    logical, allocatable :: selfbuf(:)
    complex(r64), allocatable :: at(:,:,:)
  end type rrq16_workspace

contains

  subroutine rrq16_reference_r64(ref, info)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
    use lq_kernel_mod, only: bary_rows_r64
    use patchgeom16, only: pg16_child_r64
    use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
    use lp16_vr16_reference_mod, only: lp16_vr16_reference_r64
    type(rrq16_reference), intent(out) :: ref
    integer, intent(out) :: info

    real(r64), parameter :: vertex(2,3)=reshape([0,0,1,0,0,1],[2,3])
    integer, parameter :: rows=3+3*gl
    integer(int64), parameter :: n1=171
    integer, parameter :: g=int(gl24), n=int(nv), m=int(n20), nh=m-n
    integer, parameter :: nr=3*g+3, nd=2*n, ndata=3*n
    external :: dgemm, dgemv, dgels

    real(r64) :: bary(gl), u(nv,nv), v(nv,nv)
    real(r64) :: uv(2), pols(nv,rows), maps(rows,nv), t(ne), bt(gl,ne)
    integer(int64) :: npols,a,i,j,k,s
    integer :: e,first,l

    real(r64), allocatable :: tri(:,:,:), mid_uv(:,:), basis(:,:)
    real(r64) :: wt(n1), u01(gl), w01(gl), side, fac, z(2)
    integer :: ncell, ntri, parent, q, ic, jc, ix(64), iy(64), count_cell(0:7,0:7)
    integer, parameter :: l4_keep(39)=[1,2,3,4,7,8,9,10,11,13,14,16,17,27,32,33,34,35,37,40, &
         41,42,43,44,46,47,48,49,50,52,53,55,58,59,60,61,62,63,64]
    real(r64) :: tri2(2,n1,4)
    integer(int64) :: row, region, nlevel
    integer :: lev, nn, offset, ii, jj, kpair, i1, i2, j1, j2, mirror(598)
    real(r64) :: xy(2,598), same, swapped

    integer :: branch,axis,r
    real(r64) :: d24(g,g), bary24(g), t24(ne24), edge_uv(2,nr)
    real(r64) :: uv20(2,m), mapped(2,m), line_uv(2,g), xi(nd), span
    real(r64) :: weights(g,nd), dweights(g,nd), line(g,m)
    real(r64), allocatable :: u20(:,:),v20(:,:),bt24(:,:)
    real(r64), allocatable :: vals(:,:),grad(:,:),project(:,:),design(:,:),rhs(:,:),work(:)

    integer :: parity, order, mode, col, ia, ib

    call get_vioreanu_nodes(degree,nv,ref%uv)
    call get_vioreanu_wts(degree,nv,ref%vr_w)
    call simplex_precomp_r64(gl,degree,nv,ref%tgl,ref%wgl,ref%dgl,bary,ref%legmat,u,v)
    ref%koorn_u=u
    ref%koorn_v=v

    ref%mid=[0,171,769,2989,9224]
    ref%levels=[0,1,4,14,44]
    allocate(ref%mid_p(ref%mid(4),nv),ref%mid_w(ref%mid(4)), &
             tri(2,n1,64),mid_uv(2,ref%mid(4)),stat=info)
    if (info/=0) return
    call get_vioreanu_nodes(17_int64,n1,tri(:,:,1))
    call get_vioreanu_wts(17_int64,n1,wt)
    fac=2*sum(wt)
    u01=0.5_r64*(ref%tgl+1)
    w01=0.5_r64*ref%wgl
    ntri=1
    row=0
    region=0
    ref%offsets(1)=0
    do l=1,4
      ncell=2**(l-1)
      side=1._r64/ncell
      if (l>1) then
        parent=ntri
        ntri=4*parent
        do q=1,parent
          do i=1,n1
            z=2*tri(:,i,q)-1
            tri(:,i,q)=z
            tri(:,i,parent+q)=-z
            tri(:,i,2*parent+q)=z+[0,2]
            tri(:,i,3*parent+q)=z+[2,0]
          end do
        end do
        tri(:,:,:ntri)=((tri(:,:,:ntri)-1)*0.5_r64+1)*0.5_r64
      end if
      if (l==2) tri2=tri(:,:,:4)
      if (l==4) then
        ntri=size(l4_keep)
        do q=1,ntri
          tri(:,:,q)=tri(:,:,l4_keep(q))
        end do
      end if
      count_cell=0
      do q=1,ntri
        ix(q)=int(sum(tri(1,:,q))/n1/side)
        iy(q)=int(sum(tri(2,:,q))/n1/side)
        count_cell(ix(q),iy(q))=count_cell(ix(q),iy(q))+1
      end do
      do jc=0,ncell-1
        do ic=0,ncell-1
          if (count_cell(ic,jc)/=2) cycle
          do j=1,gl
            do i=1,gl
              row=row+1
              mid_uv(:,row)=[ic+u01(i),jc+u01(j)]*side
              ref%mid_w(row)=w01(i)*w01(j)*side*side*fac
            end do
          end do
          region=region+1
          ref%types(region)=1
          ref%offsets(region+1)=row
        end do
      end do

      do q=1,ntri
        if (count_cell(ix(q),iy(q))/=1) cycle
        mid_uv(:,row+1:row+n1)=tri(:,:,q)
        ref%mid_w(row+1:row+n1)=side**2*wt
        row=row+n1
        region=region+1
        ref%types(region)=0
        ref%offsets(region+1)=row
      end do
      if (l==4) then
        do q=1,4
          mid_uv(:,row+1:row+n1)=(tri2(:,:,q)-0.5_r64)*0.625_r64+0.4375_r64
          ref%mid_w(row+1:row+n1)=0.625_r64**2*0.25_r64*wt
          row=row+n1
          region=region+1
          ref%types(region)=0
          ref%offsets(region+1)=row
        end do
      end if
      if (row/=ref%mid(l).or.region/=ref%levels(l)) then
        info=-1
        return
      end if

      a=ref%mid(l-1)
      nlevel=row-a
      allocate(basis(nlevel,nv),stat=info)
      if (info/=0) return
      call koorn_pols_batch_r64(nlevel,mid_uv(:,a+1:row),degree,nv,basis)
      call dgemm('N','N',int(nlevel),int(nv),int(nv),1._r64,basis,int(nlevel),u,int(nv), &
                 0._r64,ref%mid_p(a+1,1),size(ref%mid_p,1))
      deallocate(basis)
    end do

    allocate(ref%mid_p_even(307,72,2),ref%mid_p_odd(291,64,2),stat=info)
    if (info/=0) return
    info=-1
    do lev=0,2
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
      if (nn-kpair>size(ref%pair_a,1)) return
      do ii=1,nn
        if (mirror(ii)/=ii) cycle
        kpair=kpair+1
        ref%pair_a(kpair,lev)=ii
        ref%pair_b(kpair,lev)=ii
      end do
      ref%neven(lev)=kpair
    end do
    if (any(ref%neven/=[72,90,307]).or.any(ref%nodd/=[64,81,291])) return

    do lev=1,2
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
    end do
    info=0
    deallocate(tri,mid_uv)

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

    ref%nq=gl*segments
    a=0
    do l=1,4
      s=segments(l)
      do k=0,s-1
        t(a+1:a+gl)=(ref%tgl+(2*k+1-s))/s
        ref%wparam(a+1:a+gl)=ref%wgl/s
        a=a+gl
      end do
    end do
    call bary_rows_r64(gl,ref%tgl,bary,ne,t,bt)
    ref%refine=transpose(bt)

    call rsqrt_pow_integrals_prepare_gl_transform_r64(gl,ref%tgl,ref%transform_hi,ref%transform_lo)
    call lp16_vr16_reference_r64(ref%uv,ref%refxy,ref%zref_inv,ref%dxi,ref%deta,ref%poly2,info)
    if (info/=0) return

    allocate(u20(m,m),v20(m,m),bt24(g,ne24),ref%transfer(n,n,2), &
             ref%har_cycle(m,m),ref%har_restrict(m,m,2),ref%har_fit(m,ndata),stat=info)
    if (info/=0) return
    call simplex_precomp_r64(gl24,har_degree,n20,ref%tgl24,ref%wgl24,d24,bary24,ref%legmat24,u20,v20)
    call rsqrt_pow_integrals_prepare_gl_transform_r64(gl24,ref%tgl24,ref%transform_hi24,ref%transform_lo24)
    ref%nq24=gl24*segments
    a=0
    do l=1,4
      s=segments(l)
      do k=0,s-1
        t24(a+1:a+g)=(ref%tgl24+(2*k+1-s))/s
        ref%wparam24(a+1:a+g)=ref%wgl24/s
        a=a+g
      end do
    end do
    call bary_rows_r64(gl24,ref%tgl24,bary24,ne24,t24,bt24)
    ref%refine24=transpose(bt24)
    deallocate(bt24)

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

    call get_vioreanu_nodes(har_degree,n20,uv20)
    mapped(1,:)=1-uv20(1,:)-uv20(2,:)
    mapped(2,:)=uv20(1,:)
    call koorn_pols_batch_r64(n20,mapped,har_degree,n20,v20)
    call dgemm('N','N',m,m,m,1._r64,u20,m,v20,m,0._r64,ref%har_cycle,m)

    do branch=1,2
      ref%child_uv(:,:,branch)=pg16_child_r64(vertex,int(branch,c_int))
      associate(child=>ref%child_uv(:,:,branch),jac=>ref%child_jac(:,:,branch))
        jac(:,1)=child(:,2)-child(:,1)
        jac(:,2)=child(:,3)-child(:,1)
        do i=1,n
          mapped(:,i)=child(:,1)+ref%uv(1,i)*jac(:,1)+ref%uv(2,i)*jac(:,2)
        end do
        call koorn_pols_batch_r64(nv,mapped(:,:n),degree,nv,v)
        call dgemm('N','N',n,n,n,1._r64,v,n,u,n,0._r64,ref%transfer(1,1,branch),n)
        do i=1,m
          mapped(:,i)=child(:,1)+uv20(1,i)*jac(:,1)+uv20(2,i)*jac(:,2)
        end do
        call koorn_pols_batch_r64(n20,mapped,har_degree,n20,v20)
        call dgemm('N','N',m,m,m,1._r64,u20,m,v20,m,0._r64,ref%har_restrict(1,1,branch),m)
      end associate
    end do
    deallocate(u20,v20)

    do e=1,3
      first=mod(e+1,3)+1
      do j=1,g
        edge_uv(:,(e-1)*g+j)=vertex(:,first)+(1+ref%tgl24(j))/2*(vertex(:,e)-vertex(:,first))
      end do
    end do
    edge_uv(:,3*g+1:)=vertex
    call koorn_pols_batch_r64(3*gl24+3,edge_uv,har_degree,n20,ref%har_edge_p)
    call dgemm('N','N',3*g,n,n,1._r64,ref%har_edge_p,nr,u,n,0._r64,ref%edge_p24,3*g)
    do e=1,3
      a=(e-1)*g+1
      call dgemm('N','N',g,m,g,1._r64,d24,g,ref%har_edge_p(a,1),nr, &
                 0._r64,ref%har_edge_dp(a,1),3*g)
      call dgemm('N','N',g,n,g,1._r64,d24,g,ref%edge_p24(a,1),3*g, &
                 0._r64,ref%edge_dp24(a,1),3*g)
    end do

    allocate(vals(n,m),grad(nd,m),project(n,nh),design(nd,nh),rhs(nd,ndata),work(32768),stat=info)
    if (info/=0) return
    call koorn_pols_batch_r64(nv,ref%uv,har_degree,n20,vals)
    do axis=1,2
      do i=1,n
        span=1-ref%uv(3-axis,i)
        xi((axis-1)*n+i)=2*ref%uv(axis,i)/span-1
      end do
    end do
    call bary_rows_r64(gl24,ref%tgl24,bary24,2*nv,xi,weights)
    call dgemm('T','N',g,nd,g,1._r64,d24,g,weights,g,0._r64,dweights,g)
    do axis=1,2
      do r=1,n
        span=1-ref%uv(3-axis,r)
        line_uv(3-axis,:)=ref%uv(3-axis,r)
        line_uv(axis,:)=span*(1+ref%tgl24)/2
        call koorn_pols_batch_r64(gl24,line_uv,har_degree,n20,line)
        k=(axis-1)*n+r
        call dgemv('T',g,m,2/span,line,g,dweights(1,k),1,0._r64,grad(k,1),nd)
      end do
    end do

    call dgemm('N','N',n,nh,n,1._r64,u,n,vals(1,n+1),n,0._r64,project,n)
    design=grad(:,n+1:)
    call dgemm('N','N',nd,nh,n,-1._r64,grad,nd,project,n,1._r64,design,nd)
    call dgemm('N','N',nd,n,n,-1._r64,grad,nd,u,n,0._r64,rhs,nd)
    rhs(:,n+1:)=0
    do r=1,nd
      rhs(r,n+r)=1
    end do
    call dgels('N',nd,nh,ndata,design,nd,rhs,nd,work,size(work),info)
    if (info/=0) return
    ref%har_fit(n+1:,:)=rhs(:nh,:)
    call dgemm('N','N',n,ndata,nh,-1._r64,project,n,rhs,nd,0._r64,ref%har_fit,m)
    ref%har_fit(:n,:n)=ref%har_fit(:n,:n)+u
    deallocate(vals,grad,project,design,rhs,work)

    ref%koorn_pair_a=ref%cycle_vr(ref%pair_a(1:72,0),3)
    ref%koorn_pair_b=ref%cycle_vr(ref%pair_b(1:72,0),3)
    mode=0
    do parity=0,1
      do q=0,int(degree)
        do order=parity,q,2
          mode=mode+1
          ref%koorn_order(mode)=q*(q+1)/2+order+1
        end do
      end do
    end do

    do col=1,72
      ia=ref%koorn_pair_a(col)
      ib=ref%koorn_pair_b(col)
      ref%koorn_u_even(:,col)=0.5_r64*(ref%koorn_u(ref%koorn_order(:72),ia)+ &
                                       ref%koorn_u(ref%koorn_order(:72),ib))
    end do
    do col=1,64
      ia=ref%koorn_pair_a(col)
      ib=ref%koorn_pair_b(col)
      ref%koorn_u_odd(:,col)=0.5_r64*(ref%koorn_u(ref%koorn_order(73:),ia)- &
                                      ref%koorn_u(ref%koorn_order(73:),ib))
    end do
  end subroutine rrq16_reference_r64

  subroutine rrq16_apply_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                             nin, nout, ref, work, timeinfo, info, &
                             sigma, pot, zsigma, zpot, rpars, zpars, tnx, &
                             r_vert, sxbd, sxbd_deriv)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    use lp16_lap3d_mod, only: lp16_lap3ddlp_direct_r64, lp16_lap3dslpn_direct_r64, lp16_lap3dslp_direct_r64, &
         lp16_lap3ddlpn_direct_r64, lp16_lap3ddlpnn_direct_r64
    use lp16_lap3d_close_mod, only: lp16_build_closepanel_precomp_r64, lp16_lap3ddlp_closepanel_r64
    use lp16_sto3d_mod, only: lp16_sto3ddlp_direct_r64, lp16_sto3dslp_direct_r64, lp16_sto3dslpn_direct_r64, &
         lp16_sto3ddlpn_direct_r64
    use lp16_sto3d_close_mod, only: lp16_sto3ddlp_closepanel_r64, lp16_sto3dslp_closepanel_r64, &
         lp16_sto3dslpn_closepanel_r64, lp16_sto3ddlpn_closepanel_r64
    use lp16_helm3d_mod, only: lp16_helm3ddlp_direct_r64, lp16_helm3dslp_direct_r64, &
         lp16_helm3dslpn_direct_r64, lp16_helm3ddlpn_direct_r64
    use lp16_helm3d_close_mod, only: lp16_helm3dsdlp_closepanel_r64, lp16_helm3ddlp_rmax_r64, &
         lp16_helm3ddlp_split_apply_r64, lp16_helm3dslp_split_apply_r64, &
         lp16_helm3dslpn_split_apply_r64, lp16_helm3dslpn_split_r64, &
         lp16_helm3ddlpn_split_apply_r64, lp16_helm3ddlpn_split_r64
#if !defined(RRQ16_APPLY_ONLY) && !defined(RRQ16_LINUX_X86)
    use qa16_arm_mod, only: qa16_arm_sme_available
#endif
    use qa16_lap3d_mod, only: qa16_lap3ddlp_edge_translate_r64, qa16_lap3dslp_edge_translate_r64, qa16_lap3ddlpn_edge_translate_r64
    use qa16_lap3d_mod, only: qa16_lap3ddlp_build_matrix_r64, qa16_solid_harmonics_r64, &
         qa16_lap3ddlp_build_edge_gradients_r64, qa16_lap3ddlp_pack_edge_basis_r64, qa16_lap3ddlp_fit_r64, &
         qa16_lap3ddlp_translate_edge_integrand_r64, qa16_lap3dslp_translate_edge_integrand_r64, &
         qa16_lap3dslpn_translate_edge_integrand_r64, qa16_lap3ddlpn_translate_edge_integrand_r64, &
         qa16_lap3ddlpnn_translate_edge_integrand_r64
    use quaternion_gmres_mod, only: quaternion_gmres_quadratic, quaternion_gmres_quadratic_slpn
    use quaternion_lu_mod, only: quaternion_factor, quaternion_solve
    use linepot16_line_weights_mod, only: linepot16_build_ssq_weights_r64, &
         linepot16_line3weights_uniform_refinement_r64
    use solidangle16_mod, only: solidangle16_evaluate_solid_angle_integral_fast_r64
    integer, intent(in) :: ikernel, nin, nout
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(r64), intent(in), target :: sx(3,136), snx(3,136), sw(136)
    real(r64), intent(in), target :: rts(3,136), rps(3,136)
    type(rrq16_reference), intent(in) :: ref
    type(rrq16_workspace), intent(inout), target :: work
    real(r64), intent(inout) :: timeinfo(10)
    integer, intent(out) :: info

    real(r64), intent(in), optional, target :: sigma(nin,136)
    real(r64), intent(out), optional :: pot(nout,m)
    complex(r64), intent(in), optional :: zsigma(nin,136)
    complex(r64), intent(out), optional :: zpot(nout,m)

    real(r64), intent(in), optional :: rpars(:)
    complex(r64), intent(in), optional :: zpars(:)
    real(r64), intent(in), optional :: tnx(3,m)
    real(r64), intent(in), optional :: r_vert(3,3), sxbd(:,:,:), sxbd_deriv(:,:,:)

    integer, parameter :: n=int(nv), g=int(gl), nr=int(ne), nbd=3*g
    integer, parameter :: ncoeff=(degree+2)*(degree+3)/2, nterms=int(degree)+1
    logical, parameter :: if_lu=.false.
    real(r64), parameter :: offset_factor=1.25_r64, pi=acos(-1._r64)
    real(r64), parameter :: eps_max=0.15_r64, tail_max=0.010_r64, tol=1.e-14_r64
    integer, parameter :: cap=32
    integer(int64), parameter :: batch=256
    integer, parameter :: qr_width=32, qr_modes=qr_width-1, dlpn_samples=256
    integer, parameter :: l3_near=128
    real(r64), parameter :: qr_cutoff=1.25_r64
    external :: dgemm, dgemv, zgemv, dgeqp3, dorgqr

    integer :: i, idx, k, l, p, e, b, h
    integer(int64) :: j, id, capacity, nclose, close_batch
    logical :: slpn, slp, dlpn, dlpnn, helm, helm_slp, helm_slpn, helm_dlpn, stokes, sto_slp, sto_slpn
    logical :: sto_dlpn, traction, second_order
    complex(r64) :: zk, zsigma_leaf(n)
    complex(r64), pointer, contiguous :: zrows(:,:), zgrad(:,:)
    real(r64), allocatable :: f0_weights(:,:,:), moments(:,:,:), chi(:,:,:), rows(:,:)
    real(r64), pointer, contiguous :: packed(:,:), cm(:,:,:), wp(:,:,:), p7(:,:,:), modal(:,:,:)
    real(r64) :: factor, normal(3,n), s45, s67, d45, d67
    integer :: nrow, fit_cols, fit_start, nb

    logical :: use_qr
    integer :: nfit, npart, nphase, nc, phase_rows, qr_samples, qr_pivots(dlpn_samples)
    real(r64) :: qr_tau(n), diameter
    real(r64), pointer, contiguous :: fit(:,:,:)
    real(r64), allocatable :: close_tx(:,:), phase(:,:), qr_basis(:,:), qr_left(:,:), qr_work(:)
    complex(r64), allocatable :: smooth(:)
    complex(r64) :: qr_weight(batch), qr_grad(batch,3)
    complex(r64) :: dl_scalar(batch), dl_weight(batch), dl_grad(batch,3)

    integer :: npanel, ipanel, level, depth(maxpanel)
    integer :: cut_edge(maxpanel-1,maxpanel), branch(maxpanel-1,maxpanel)
    integer :: longest(maxpanel)
    real(r64), target :: centered(3,n)
    real(r64) :: du(3,3), dv(3,3), corner(3,3), corner_normal(3,3), chord2(3), gap2(3)
    real(r64) :: normal_ratio(maxpanel), eta(maxpanel), height, center(3), r2
    real(r64) :: samples(n,9), child_jac(2,2), u(3), v(3), cross(3), area, orient
    real(r64), pointer, contiguous :: px(:,:), pnx(:,:), pw(:)
    real(r64), pointer, contiguous :: pts(:,:), pps(:,:), psigma(:,:)
    real(r64), target :: sigma_leaf(nv,2)
    real(r64) :: sigma_tmp(nv)
    real(r64), target :: sigma3_leaf(3,n)
    real(r64), pointer, contiguous :: rho3(:,:)

    integer :: nmid, first_node, last_node
    real(r64) :: rt(3), rp(3), jac, d(3)
    integer(int64) :: it, ib, counts(0:4), cursor(0:4)
    integer(int64) :: nl3
    integer :: pass, nlevel, first_row
    integer(int64) :: first, nt, lo, hi, ns

    logical :: have_edge, have_deriv
    integer :: nodes, add_from, pivots(n), lu_info
    real(r64) :: vertex(3,3), base(3,g,3), tangent(3,g,3)
    real(r64) :: qhat(3), frame(13), orientation
    real(r64) :: R(3,3), c(3), alpha, c0(3), e1(3), e3(3), lowest, sxt(3,n)
    real(r64) :: bx(3,nbd), dbx(3,nbd)
    complex(r64), allocatable :: fbd(:,:,:), f(:,:)

    real(r64) :: rot(3,3), origin(3), a(4,n), endpoints(3,2,3)
    real(r64) :: density(n,4), d_slp(4,n), single(1,n,4)
    real(r64) :: disp(3,n), delta2(3,n), ainv(2,2), aff(2,2), proj(3,6)
    real(r64) :: smin, smax, eps, tail, damping, relres, x, y, z
    integer :: ncorr, steps, fit_info, rhs
    logical :: try_gmres, lu_ready

    logical :: need_f0
    integer :: max_power
    integer(int64), allocatable :: rfc(:,:), ssq_id(:,:)
    complex(r64), allocatable :: troot(:,:), correction(:,:,:)
    logical, allocatable :: swap(:,:)
    real(r64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(r64), allocatable :: omega(:), txt(:,:), g1(:,:), g3(:,:), gas(:), f0(:,:,:)
    real(r64), allocatable :: ssq_weights(:,:,:,:), ssq_linear(:,:,:), ssq_sum(:,:)
    real(r64), allocatable :: vg1(:,:,:), vg3(:,:,:), vg5(:,:,:), vgas(:,:), gradomega(:,:)
    real(r64), allocatable :: w7(:,:,:), weff7(:,:,:), hessomega(:,:,:), la(:,:,:), mu(:,:,:,:), hline(:,:)

    integer :: row, col, component
    real(r64) :: lambda(g), s1, s3, v1(3), v3(3), dr(3), q
    real(r64) :: local_grad(3), local_hess(3,3), physical(3,3)
    complex(r64) :: zroot, delta, ell(g), scale, rz(3), tz(3), hz, moment, projection(3), fz(4)

    sto_slp=ikernel==RRQ16_STO3DSLP
    sto_slpn=ikernel==RRQ16_STO3DSLPN
    sto_dlpn=ikernel==RRQ16_STO3DDLPN
    traction=sto_slpn.or.sto_dlpn
    stokes=ikernel==RRQ16_STO3DDLP.or.sto_slp.or.traction
    second_order=ikernel==RRQ16_LAP3DDLPNN
    slpn=ikernel==RRQ16_LAP3DSLPN
    slp=ikernel==RRQ16_LAP3DSLP
    helm_dlpn=ikernel==RRQ16_HELM3DDLPN
    dlpn=ikernel==RRQ16_LAP3DDLPN.or.helm_dlpn
    dlpnn=ikernel==RRQ16_LAP3DDLPNN
    helm_slp=ikernel==RRQ16_HELM3DSLP
    helm_slpn=ikernel==RRQ16_HELM3DSLPN
    helm=ikernel==RRQ16_HELM3DDLP.or.helm_slp.or.helm_slpn.or.helm_dlpn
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
#if !defined(RRQ16_APPLY_ONLY) && !defined(RRQ16_LINUX_X86)
      if (sto_slp.or.traction) then
        if (qa16_arm_sme_available()/=0) return
      end if
#endif
    else
      if (ikernel/=RRQ16_LAP3DDLP.and..not.slpn.and..not.slp.and..not.dlpn.and..not.dlpnn) return
      if (nin/=1.or.nout/=merge(6,merge(3,1,slpn.or.dlpn),dlpnn).or..not.present(sigma).or..not.present(pot)) return
    end if
    info=0

    npanel=1
    depth(1)=0
    centered=sx-spread(sx(:,1),2,n)
    px=>centered
    pts=>rts
    pps=>rps
    info=-1
    i=1
    do while (npanel<maxpanel)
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

      do idx=1,n
        k=ref%cycle_vr(idx,e)
        samples(idx,1:3)=px(:,k)
        samples(idx,4:6)=pts(:,k)
        samples(idx,7:9)=pps(:,k)
      end do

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

    if (helm) then
      zpot=0
    else
      pot=0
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

      if (.not.allocated(work%geo)) then
        allocate(work%geo(ref%mid(3),9),work%mid_sx(3,ref%mid(3)),work%mid_snx(3,ref%mid(3)), &
                 work%mid_sw(ref%mid(3)),stat=info)
        if (info/=0) then
          if (allocated(work%geo)) deallocate(work%geo)
          if (allocated(work%mid_sx)) deallocate(work%mid_sx)
          if (allocated(work%mid_snx)) deallocate(work%mid_snx)
          if (allocated(work%mid_sw)) deallocate(work%mid_sw)
          return
        end if
      end if

      orient=0
      do idx=1,int(nv)
        rt=rts(:,idx)
        rp=rps(:,idx)
        work%src(idx,1:3)=sx(:,idx)-sx(:,1)
        work%src(idx,4:6)=rt
        work%src(idx,7:9)=rp
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      info=-1
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      nlevel=2
      counts=0
      mid_passes: do pass=1,2
      if (pass==2) then
        if (.not.stokes.or.sto_dlpn.or.counts(3)<l3_near) exit
        nlevel=3
      end if
      info=-1
      first_row=merge(1,int(ref%mid(2))+1,pass==1)
      nmid=int(ref%mid(nlevel))
      call dgemm('N','N',nmid-first_row+1,9,int(nv),1._r64,ref%mid_p(first_row,1),size(ref%mid_p,1), &
                 work%src,int(nv),0._r64,work%geo(first_row,1),size(work%geo,1))
      do i=first_row,nmid
        work%mid_sx(:,i)=sx(:,1)+work%geo(i,1:3)
        rt=work%geo(i,4:6)
        rp=work%geo(i,7:9)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        jac=norm2(cross)
        if (jac<=0.or..not.ieee_is_finite(jac)) return
        work%mid_snx(:,i)=cross*(orient/jac)
        work%mid_sw(i)=ref%mid_w(i)*jac
      end do

      info=-2
      do k=merge(1,int(ref%levels(2))+1,pass==1),int(ref%levels(nlevel))
        first_node=int(ref%offsets(k))+1
        last_node=int(ref%offsets(k+1))
        area=0
        center=0
        do i=first_node,last_node
          area=area+work%mid_sw(i)
          center=center+work%mid_sw(i)*work%mid_sx(:,i)
        end do
        if (area<=0.or..not.ieee_is_finite(area)) return
        center=center/area
        if (.not.all(ieee_is_finite(center))) return
        work%centers(:,k)=center
        r2=0
        do i=first_node,last_node
          d=work%mid_sx(:,i)-center
          r2=max(r2,dot_product(d,d))
        end do
        if (ref%types(k)==1) area=0.5_r64*area
        work%radii2(k)=1.4_r64**2*max(r2,area)
        if (.not.ieee_is_finite(work%radii2(k))) return
      end do
      info=0

      if (pass==2) then
        near: do it=1,m
          if (work%group(it)/=3) cycle
          do ib=ref%levels(2)+1,ref%levels(3)
            d=tx(:,it)-work%centers(:,ib)
            if (dot_product(d,d)<work%radii2(ib)) cycle near
          end do
          work%group(it)=0
          counts(0)=counts(0)+1
        end do near
        exit
      end if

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

      do it=1,m
        if (npanel==1.and.self(it)) then
          l=4
        else
          levels: do l=1,2
            do ib=ref%levels(l-1)+1,ref%levels(l)
              d=tx(:,it)-work%centers(:,ib)
              if (dot_product(d,d)<work%radii2(ib)) cycle levels
            end do
            exit levels
          end do levels
        end if
        work%group(it)=l
        counts(l)=counts(l)+1
      end do
      end do mid_passes

      work%ptr(0)=0
      do l=1,4
        work%ptr(l)=work%ptr(l-1)+counts(l)
      end do
      nl3=counts(0)
      cursor=[work%ptr(2),work%ptr(0:1),work%ptr(2)+nl3,work%ptr(3)]
      do it=1,m
        l=work%group(it)
        cursor(l)=cursor(l)+1
        work%ids(cursor(l))=it
        if (l==0) work%group(it)=3
      end do

      nclose=work%ptr(4)-work%ptr(2)-nl3
      close_batch=nclose
      if (helm) close_batch=min(batch,nclose)
      capacity=max(maxval(work%ptr(1:2)-work%ptr(0:1)),nl3,close_batch)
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

      if (work%ptr(2)+nl3/=0) then
        ns=maxval(ref%mid(1:nlevel)-ref%mid(0:nlevel-1))
        if (helm.and..not.allocated(work%zrho)) then
          allocate(work%zrho(ns),stat=info)
          if (info/=0) return
        end if
        if (helm) ns=2*ns
        if (stokes) ns=3*ns
        if (allocated(work%rho)) then
          if (size(work%rho,kind=int64)<ns) deallocate(work%rho)
        end if
        if (.not.allocated(work%rho)) then
          allocate(work%rho(ns),stat=info)
          if (info/=0) return
        end if

        do l=1,nlevel
          first=work%ptr(l-1)+1
          nt=work%ptr(l)-work%ptr(l-1)
          if (l==3) nt=nl3
          if (nt==0) cycle

          lo=ref%mid(l-1)+1
          hi=ref%mid(l)
          ns=hi-lo+1
          do j=1,nt
            work%txbuf(:,j)=tx(:,work%ids(first+j-1))
          end do
          if (stokes) then
            rho3(1:3,1:ns)=>work%rho
            call dgemm('N','T',3,int(ns),n,1._r64,sigma,3,ref%mid_p(lo,1),size(ref%mid_p,1), &
                       0._r64,rho3,3)
            if (traction) then
              do j=1,nt
                work%tnxbuf(:,j)=tnx(:,work%ids(first+j-1))
              end do
            end if
            if (sto_dlpn) then
              call lp16_sto3ddlpn_direct_r64(nt,work%txbuf(:,:nt),work%tnxbuf(:,:nt),ns, &
                   work%mid_sx(:,lo:hi),work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),rho3,work%gradbuf(:,:nt))
            else if (sto_slpn) then
              call lp16_sto3dslpn_direct_r64(nt,work%txbuf(:,:nt),work%tnxbuf(:,:nt),ns, &
                   work%mid_sx(:,lo:hi),work%mid_sw(lo:hi),rho3,work%gradbuf(:,:nt))
            else if (sto_slp) then
              call lp16_sto3dslp_direct_r64(nt,work%txbuf(:,:nt),ns,work%mid_sx(:,lo:hi), &
                   work%mid_sw(lo:hi),rho3,work%gradbuf(:,:nt))
            else
              call lp16_sto3ddlp_direct_r64(nt,work%txbuf(:,:nt),ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),rho3,work%gradbuf(:,:nt))
            end if
            do j=1,nt
              id=work%ids(first+j-1)
              pot(:,id)=pot(:,id)+work%gradbuf(:,j)
            end do
            cycle
          end if
          if (helm) then
            call dgemm('N','N',int(ns),2,n,1._r64,ref%mid_p(lo,1),size(ref%mid_p,1), &
                       sigma_leaf,n,0._r64,work%rho,int(ns))
            work%zrho(:ns)=cmplx(work%rho(:ns),work%rho(ns+1:2*ns),r64)
            if (helm_slpn.or.helm_dlpn) then
              if (helm_dlpn) then
                call lp16_helm3ddlpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                     work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),zk,work%zrho(:ns),zgrad(:,:nt))
              else
                call lp16_helm3dslpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                     work%mid_sw(lo:hi),zk,work%zrho(:ns),zgrad(:,:nt))
              end if
              do j=1,nt
                id=work%ids(first+j-1)
                zpot(:,id)=zpot(:,id)+zgrad(:,j)
              end do
              cycle
            end if
            if (helm_slp) then
              call lp16_helm3dslp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                   work%mid_sw(lo:hi),zk,work%zrho(:ns),work%zpotbuf(:nt))
            else
              call lp16_helm3ddlp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),zk,work%zrho(:ns),work%zpotbuf(:nt))
            end if
            do j=1,nt
              id=work%ids(first+j-1)
              zpot(1,id)=zpot(1,id)+work%zpotbuf(j)
            end do
            cycle
          end if
          call dgemv('N',int(ns),int(nv),1._r64,ref%mid_p(lo,1),size(ref%mid_p,1), &
                     sigma(1,1),1,0._r64,work%rho,1)
          if (dlpnn) then
            call lp16_lap3ddlpnn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),work%rho(1:ns),work%hessbuf(:,:nt))
            do j=1,nt
              pot(:,work%ids(first+j-1))=pot(:,work%ids(first+j-1))+work%hessbuf(:,j)
            end do
            cycle
          end if
          if (slpn.or.dlpn) then
            if (dlpn) then
              call lp16_lap3ddlpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),work%rho(1:ns),work%gradbuf(:,:nt))
            else
              call lp16_lap3dslpn_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                   work%mid_sw(lo:hi),work%rho(1:ns),work%gradbuf(:,:nt))
            end if
            do j=1,nt
              pot(:,work%ids(first+j-1))=pot(:,work%ids(first+j-1))+work%gradbuf(:,j)
            end do
            cycle
          end if
          if (slp) then
            call lp16_lap3dslp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                 work%mid_sw(lo:hi),work%rho(1:ns),work%potbuf(1:nt))
          else
            call lp16_lap3ddlp_direct_r64(nt,work%txbuf(:,1:nt),ns,work%mid_sx(:,lo:hi), &
                 work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),work%rho(1:ns),work%potbuf(1:nt))
          end if
          do j=1,nt
            pot(1,work%ids(first+j-1))=pot(1,work%ids(first+j-1))+work%potbuf(j)
          end do
        end do
      end if

      if (nclose==0) cycle panels

      have_edge=npanel==1.and.present(sxbd)
      have_deriv=npanel==1.and.present(sxbd_deriv)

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
        allocate(work%edge(3,nr,3),work%deriv(3,nr,3),work%md(4*n,4*n),work%lu(n,n,4),work%fm(n,n), &
                 work%local_edge(3,nbd),work%local_deriv(3,nbd),work%edge_basis(nbd,6*(ncoeff-3)), &
                 work%edge_values(nbd,2*(ncoeff-1)),stat=info)
        if (info/=0) then
          if (allocated(work%edge)) deallocate(work%edge)
          if (allocated(work%deriv)) deallocate(work%deriv)
          if (allocated(work%md)) deallocate(work%md)
          if (allocated(work%lu)) deallocate(work%lu)
          if (allocated(work%fm)) deallocate(work%fm)
          if (allocated(work%local_edge)) deallocate(work%local_edge)
          if (allocated(work%local_deriv)) deallocate(work%local_deriv)
          if (allocated(work%edge_basis)) deallocate(work%edge_basis)
          if (allocated(work%edge_values)) deallocate(work%edge_values)
          return
        end if
      end if
      if (allocated(work%selfbuf)) then
        if (size(work%selfbuf,kind=int64)<close_batch) deallocate(work%selfbuf)
      end if
      if (.not.allocated(work%selfbuf)) then
        allocate(work%selfbuf(close_batch),stat=info)
        if (info/=0) return
      end if
      if (helm) then
        if (.not.allocated(work%fit_rhs)) then
          allocate(work%fit_rhs(n,n,4),stat=info)
          if (info/=0) return
        end if
        fit_cols=merge(2*n,n,helm_slp)
        if (helm_slpn) fit_cols=3*n
        if (allocated(work%fit_map)) then
          if (size(work%fit_map,2)<fit_cols) deallocate(work%fit_map)
        end if
        if (.not.allocated(work%fit_map)) then
          allocate(work%fit_map(4*n,fit_cols),stat=info)
          if (info/=0) return
        end if
        if (helm_slpn.and..not.allocated(work%slpn_work)) then
          allocate(work%slpn_work(batch,n,9),stat=info)
          if (info/=0) return
        end if
        nrow=merge(4,nout,helm_dlpn)*int(batch)
        if (allocated(work%modal_rows)) then
          if (size(work%modal_rows,1)<nrow) deallocate(work%modal_rows)
        end if
        if (.not.allocated(work%modal_rows)) then
          allocate(work%modal_rows(nrow,n),stat=info)
          if (info/=0) return
        end if
        if (allocated(work%helm_rows)) then
          if (size(work%helm_rows,kind=int64)<nout*batch*nv) deallocate(work%helm_rows)
        end if
        if (.not.allocated(work%helm_rows)) then
          allocate(work%helm_rows(nout*batch*nv),stat=info)
          if (info/=0) return
        end if
      else if (.not.stokes) then
        if (allocated(work%at)) then
          if (size(work%at,3,kind=int64)<nclose) deallocate(work%at)
        end if
        if (.not.allocated(work%at)) then
          allocate(work%at(4,ncoeff,nclose),stat=info)
          if (info/=0) return
        end if
      end if

      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
        call dgemm('T','T',3,3,n,1._r64,work%src,n,ref%corners,3,0._r64,vertex,3)
        do i=1,3
          vertex(:,i)=vertex(:,i)+sx(:,1)
        end do
      end if

      if (nodes==nr) then
        work%edge(:,:,:)=sxbd
        work%deriv(:,:,:)=sxbd_deriv
      else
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

      qhat=sum(snx,dim=2)
      qhat=qhat/norm2(qhat)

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

      sxt=alpha*matmul(R,sx-spread(c,2,n))
      call qa16_lap3ddlp_build_matrix_r64(sxt,work%md)

      allocate(f((nterms+1)**2,n))
      call qa16_solid_harmonics_r64(nv,sxt,f)
      do l=1,nterms
        do p=1,l
          work%fm(:,l*(l-1)/2+p)=aimag(f(l*l+l+p+1,:))
        end do
      end do
      deallocate(f)

      if (if_lu) then
        work%lu(:,:,1)=0
        do k=1,3
          work%lu(:,:,k+1)=-transpose(work%md(k*n+1:(k+1)*n,:n))
        end do
        call quaternion_factor(n,work%lu,pivots,lu_info)
        if (lu_info/=0) error stop 'quatapprox16: DLP factorization failed'
      end if

      bx=reshape(work%edge(:,:g,:),[3,nbd])
      dbx=reshape(work%deriv(:,:g,:),[3,nbd])
      work%local_edge=alpha*matmul(R,bx-spread(c,2,nbd))
      work%local_deriv=alpha*matmul(R,dbx)

      allocate(fbd(3,ncoeff,nbd))
      call qa16_lap3ddlp_build_edge_gradients_r64(3*gl,work%local_edge,fbd)
      call qa16_lap3ddlp_pack_edge_basis_r64(3*gl,fbd,work%edge_basis)

      allocate(f((nterms+1)**2,nbd))
      call qa16_solid_harmonics_r64(3*gl,work%local_edge,f)
      do l=1,nterms
        k=l*(l+1)/2
        work%edge_values(:,k:k+l)=transpose(real(f(l*l+1:l*l+l+1,:),r64))
        work%edge_values(:,ncoeff-1+k:ncoeff-1+k+l)=transpose(aimag(f(l*l+1:l*l+l+1,:)))
      end do
      deallocate(f,fbd)

      orientation=sign(1._r64,dot_product(frame(3:9:3),qhat))
      qhat=orientation*qhat

      rot=reshape(frame(:9),[3,3])
      origin=frame(10:12)
      alpha=frame(13)

      if (slpn.or.slp) then
        density(:,1)=0
        call dgemm('T','T',n,3,3,orientation,snx,3,rot,3,0._r64,density(1,2),n)
        do i=2,4
          density(:,i)=density(:,i)*sigma(1,:)
        end do
      end if

      if (helm.or.stokes.or.npanel>1) then
        work%lu(:,:,1)=0
        do i=1,3
          work%lu(:,:,i+1)=work%md(i*n+1:(i+1)*n,:n)
        end do
        call quaternion_factor(n,work%lu,pivots,info)
        if (info/=0) return
      end if
      if (stokes) then
        first=work%ptr(2)+nl3+1
        do j=1,nclose
          id=work%ids(first+j-1)
          work%txbuf(:,j)=tx(:,id)
          work%selfbuf(j)=self(id)
          if (traction) work%tnxbuf(:,j)=tnx(:,id)
        end do
        if (sto_slpn) then
          call lp16_sto3dslpn_closepanel_r64(nclose,work%txbuf(:,:nclose),work%tnxbuf(:,:nclose), &
               work%selfbuf(:nclose),sx,orientation*snx,sw,vertex,gl,ref%nq,work%edge,work%deriv, &
               qhat,frame,work%md,.true.,work%lu,pivots,work%fm,work%local_edge,work%local_deriv, &
               work%edge_basis,work%edge_values,ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo, &
               ref%wparam,ref%refine,work%gradbuf(:,:nclose),sigma,forward_lu=.true.,har_leaf=npanel>1)
        else if (sto_slp) then
          call lp16_sto3dslp_closepanel_r64(nclose,work%txbuf(:,:nclose),work%selfbuf(:nclose), &
               sx,orientation*snx,sw,vertex,gl,ref%nq,work%edge,work%deriv,qhat,frame,work%md,.true.,work%lu,pivots, &
               work%fm,work%local_edge,work%local_deriv,work%edge_basis,work%edge_values, &
               ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,ref%wparam,ref%refine, &
               work%gradbuf(:,:nclose),sigma,forward_lu=.true.,har_leaf=npanel>1)
        else if (sto_dlpn) then
          call lp16_sto3ddlpn_closepanel_r64(nclose,work%txbuf(:,:nclose),work%tnxbuf(:,:nclose), &
               work%selfbuf(:nclose),sx,orientation*snx,sw,vertex,gl,ref%nq,work%edge,work%deriv, &
               qhat,frame,work%md,.true.,work%lu,pivots,work%fm,work%local_edge,work%local_deriv, &
               work%edge_basis,work%edge_values,ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo, &
               ref%wparam,ref%refine,work%gradbuf(:,:nclose),sigma,forward_lu=.true.,har_leaf=npanel>1)
        end if
        if (sto_slp.or.traction) then
          factor=merge(orientation,1._r64,sto_dlpn)
          do j=1,nclose
            id=work%ids(first+j-1)
            pot(:,id)=pot(:,id)+factor*work%gradbuf(:,j)
          end do
          cycle panels
        end if
        call lp16_sto3ddlp_closepanel_r64(nclose,work%txbuf(:,:nclose),work%selfbuf(:nclose), &
             sx,snx,sw,vertex,gl,ref%nq,work%edge,work%deriv,qhat,frame,work%md,.true.,work%lu,pivots, &
             work%fm,work%local_edge,work%local_deriv,work%edge_basis,work%edge_values, &
             ref%tgl,ref%wgl,ref%legmat,ref%transform_hi,ref%transform_lo,ref%wparam,ref%refine, &
             work%gradbuf(:,:nclose),sigma,forward_lu=.true.,har_leaf=npanel>1)
        do j=1,nclose
          id=work%ids(first+j-1)
          pot(:,id)=pot(:,id)+orientation*work%gradbuf(:,j)
        end do
        cycle panels
      end if
      if (helm) then
#if defined(RRQ16_APPLY_ONLY) || defined(RRQ16_LINUX_X86)
        use_qr=.true.
#else
        use_qr=qa16_arm_sme_available()==0
#endif
        if (use_qr) then
          allocate(close_tx(3,nclose),stat=info)
          if (info/=0) return
          do j=1,nclose
            close_tx(:,j)=tx(:,work%ids(work%ptr(2)+j))
          end do
          use_qr=abs(zk)*lp16_helm3ddlp_rmax_r64(nclose,close_tx,sx)<=qr_cutoff
          if (.not.use_qr) deallocate(close_tx)
        end if

        if (use_qr) then
          nc=int(nclose)
          phase_rows=merge(4*nc,nc,helm_dlpn)
          nphase=merge(phase_rows,2*phase_rows,aimag(zk)==0._r64)
          qr_samples=merge(dlpn_samples,64,helm_dlpn)
          allocate(phase(nphase,n),smooth(nout*nc),qr_basis(n,qr_samples),qr_left(nphase,qr_modes), &
                   qr_work(n*qr_samples),stat=info)
          if (info/=0) return
          if (helm_dlpn) then
            call lp16_helm3ddlpn_split_apply_r64(nclose,close_tx,sx,snx,sw,zk,zsigma_leaf,phase,smooth)
          else if (helm_slpn) then
            call lp16_helm3dslpn_split_apply_r64(nclose,close_tx,sx,sw,zk,zsigma_leaf,phase,smooth)
          else if (helm_slp) then
            call lp16_helm3dslp_split_apply_r64(nclose,close_tx,sx,sw,zk,zsigma_leaf,phase,smooth)
          else
            call lp16_helm3ddlp_split_apply_r64(nclose,close_tx,sx,snx,sw,zk,zsigma_leaf,phase,smooth)
          end if
          deallocate(close_tx)
          if (helm_dlpn) then
            diameter=maxval(norm2(vertex-cshift(vertex,1,dim=2),dim=1))
            do i=1,qr_samples
              idx=1+mod(i-1,nphase/nc)*nc+int((i-0.5_r64)*nc/qr_samples)
              qr_basis(:,i)=phase(idx,:)
              if (mod(i-1,4)/=0) qr_basis(:,i)=(diameter/256._r64)*qr_basis(:,i)
            end do
          else
            do i=1,qr_samples
              idx=1+int((i-0.5_r64)*nphase/qr_samples)
              qr_basis(:,i)=phase(idx,:)
            end do
          end if
          qr_pivots=0
          call dgeqp3(n,qr_samples,qr_basis,n,qr_pivots,qr_tau,qr_work,size(qr_work),info)
          if (info/=0) return
          call dorgqr(n,qr_modes,qr_modes,qr_basis,n,qr_tau,qr_work,size(qr_work),info)
          if (info/=0) return
          call dgemm('N','N',nphase,qr_modes,n,1._r64,phase,nphase,qr_basis,n,0._r64,qr_left,nphase)
          deallocate(phase,qr_work)

          npart=merge(2,1,any(sigma_leaf(:,2)/=0._r64))
          nfit=qr_width*npart
          fit(1:nfit,1:n,1:4)=>work%fit_rhs
          fit=0
          do component=1,npart
            idx=1+(component-1)*qr_width
            fit(idx,:,1)=sigma_leaf(:,component)
            do i=1,n
              fit(idx+1:idx+qr_modes,i,1)=sigma_leaf(i,component)*qr_basis(i,:qr_modes)
            end do
          end do
          deallocate(qr_basis)
        else
          nfit=n
          fit=>work%fit_rhs
          fit(:,:,1)=transpose(ref%koorn_v)
          fit(:,:,2:4)=0
        end if
        if (helm_slp.or.helm_slpn) then
          call dgemm('N','N',3,n,3,orientation,rot,3,snx,3,0._r64,normal,3)
          do i=1,3
            do k=1,n
              fit(:,k,i+1)=normal(i,k)*fit(:,k,1)
            end do
          end do
          fit(:,:,1)=0
        end if
        call quaternion_solve(n,nfit,work%lu,pivots,fit)
        if (helm_slpn) then
          cm(1:n,1:nfit,1:7)=>work%fit_map
          do i=1,nfit
            idx=i
            if (.not.use_qr) idx=ref%koorn_order(i)
            associate(coef=>fit(idx,:,:))
              cm(:,i,1)=coef(:,1)+coef(:,2)
              cm(:,i,2)=coef(:,3)+coef(:,4)
              cm(:,i,3)=coef(:,2)-coef(:,1)
              cm(:,i,4)=coef(:,2)+coef(:,3)
              cm(:,i,5)=coef(:,2)-coef(:,3)
              cm(:,i,6)=coef(:,1)-coef(:,4)
              cm(:,i,7)=coef(:,1)+coef(:,4)
            end associate
          end do
        else
          do i=1,4
            if ((helm_slp.or.helm_dlpn).and..not.use_qr) then
              fit_start=(i-1)*n+1
              do k=1,n
                work%fit_map(fit_start:fit_start+n-1,k)=fit(ref%koorn_order(k),:,i)
              end do
            else
              work%fit_map((i-1)*n+1:i*n,:nfit)=transpose(fit(:,:,i))
            end if
          end do
        end if
        if (helm_slp) then
          do i=1,4
            fit_start=(i-1)*n+1
            call dgemm('T','T',nfit,n,n,-1._r64,work%fit_map(fit_start,1),4*n,work%fm,n, &
                       0._r64,fit(:,:,i),nfit)
          end do
          call quaternion_solve(n,nfit,work%lu,pivots,fit)
          do i=1,4
            work%fit_map((i-1)*n+1:i*n,nfit+1:2*nfit)=transpose(fit(:,:,i))
          end do
        end if
      else if (npanel>1) then
        if (slpn.or.slp) then
          single(1,:,:)=density
        else
          single=0
          single(1,:,1)=sigma(1,:)
        end if
        call quaternion_solve(n,1,work%lu,pivots,single)
        if (slp) then
          d_slp=transpose(single(1,:,:))
          call dgemm('N','T',n,4,n,-1._r64,work%fm,n,d_slp,4,0._r64,single(1,1,1),n)
          call quaternion_solve(n,1,work%lu,pivots,single)
        end if
        a=transpose(single(1,:,:))
      else
        try_gmres=.false.
        corner=alpha*matmul(rot,vertex-spread(origin,2,3))
        x=(2*corner(1,1)-corner(1,2)-corner(1,3))/3
        y=(corner(1,2)-corner(1,3))/sqrt(3._r64)
        z=(corner(2,2)-corner(2,3))/sqrt(3._r64)
        smax=(hypot(x+z,y)+hypot(x-z,y))/2
        if (x>0.and.z>0.and.smax>0) then
          smin=x*z/smax
          aff=reshape([x,0._r64,y,z],[2,2])
          disp=alpha*matmul(rot,sx-spread(origin,2,n))
          disp(:2,:)=disp(:2,:)-matmul(aff,ref%refxy)
          eps=sqrt(maxval(sum(disp**2,dim=1)))/smin
          if (eps<=eps_max) then
            proj=matmul(disp,ref%poly2)
            delta2=matmul(proj,transpose(ref%poly2))
            tail=sqrt(maxval(sum((disp-delta2)**2,dim=1)))/smin
            if (tail<=tail_max) then
              ainv=reshape([1/x,0._r64,-y/(x*z),1/z],[2,2])
              if (eps<0.078_r64) then
                ncorr=merge(0,1,eps<1.e-13_r64)
                damping=1/(1+49*eps**2)
              else
                ncorr=2
                damping=0.5_r64/(1+16*eps**2)
              end if
              try_gmres=.true.
            end if
          end if
        end if

        lu_ready=.false.
        do rhs=1,merge(2,1,slp)
          if (rhs==2) then
            d_slp=a
            call dgemm('N','T',n,4,n,-1._r64,work%fm,n,d_slp,4,0._r64,density,n)
          end if
          if (try_gmres) then
            if (slpn.or.slp) then
              call quaternion_gmres_quadratic_slpn(work%md,density,a,ref%zref_inv,ref%dxi,ref%deta, &
                   ainv,delta2,damping,ncorr,tol,cap,steps,relres,fit_info)
            else
              call quaternion_gmres_quadratic(work%md,sigma(1,:),a,ref%zref_inv,ref%dxi,ref%deta, &
                   ainv,delta2,damping,ncorr,tol,cap,steps,relres,fit_info)
            end if
            if (fit_info==0) cycle
            try_gmres=.false.
          end if
          if (.not.lu_ready) then
            work%lu(:,:,1)=0
            do i=1,3
              work%lu(:,:,i+1)=-transpose(work%md(i*n+1:(i+1)*n,:n))
            end do
            call quaternion_factor(n,work%lu,pivots,lu_info)
            if (lu_info/=0) error stop 'layerpot16: DLP factorization failed'
            lu_ready=.true.
          end if
          if (slpn.or.slp) then
            call qa16_lap3ddlp_fit_r64(work%md,density,a,work%lu,pivots)
          else
            call qa16_lap3ddlp_fit_r64(work%md,sigma(1,:),a,work%lu,pivots)
          end if
        end do
      end if

    close_batches: do first=work%ptr(2)+1,work%ptr(4),close_batch
      nclose=min(close_batch,work%ptr(4)-first+1)
      do j=1,nclose
        id=work%ids(first+j-1)
        work%txbuf(:,j)=tx(:,id)
        work%selfbuf(j)=self(id)
      end do

      allocate(rfc(3,nclose),troot(3,nclose),swap(3,nclose), &
               w1(g,3,nclose),w3(g,3,nclose),w5(g,3,nclose),weff1(g,3,nclose), &
               weff3(g,3,nclose),weff5(g,3,nclose),omega(nclose),txt(3,nclose),stat=info)
      if (info/=0) return
      max_power=merge(7,merge(5,3,dlpn),second_order)
      if (second_order) then
        allocate(w7(g,3,nclose),weff7(g,3,nclose),stat=info)
        if (info/=0) return
      end if
      allocate(correction((max_power-1)/2,3,nclose),stat=info)
      if (info/=0) return
      call linepot16_build_ssq_weights_r64(nclose,work%txbuf(:,:nclose),gl,3_int64,ref%nq, &
           work%edge(:,:g,:),ref%tgl,ref%legmat,ref%transform_hi,ref%transform_lo, &
           rfc,troot,w1,w3,w5,weff1,weff3,weff5,max_power=max_power,w7=w7,weff7=weff7,correction=correction, &
           real_limit_tol=merge(1.e-12_r64,0._r64,second_order))

      call linepot16_line3weights_uniform_refinement_r64(nclose,work%txbuf(:,:nclose),gl,3_int64, &
           rfc,ref%nq,work%edge(:,:g,:),work%edge,ref%wparam,ref%refine,w1,w3,w5,weff1,weff3,weff5, &
           max_power=max_power,w7=w7,weff7=weff7)

      endpoints(:,1,:)=vertex(:,[3,1,2])
      endpoints(:,2,:)=vertex
      omega=0
      call solidangle16_evaluate_solid_angle_integral_fast_r64(nclose,work%txbuf(:,:nclose),gl,3_int64, &
           ref%nq,work%edge,work%deriv,ref%wparam,endpoints,qhat,ref%tgl,ref%wgl,ref%legmat, &
           ref%transform_hi,ref%transform_lo,rfc,troot,omega,ssq_w1=w1)
      where (work%selfbuf(:nclose).and.(npanel==1.or.omega < -pi)) omega=omega+2*pi

      swap=rfc==4 .and. aimag(troot)/=0
      need_f0=any(swap)
      if (need_f0.or.dlpn.or.second_order) lambda=sqrt((1-ref%tgl**2)*ref%wgl)*[((-1)**k,k=1,g)]
      if (second_order) then
        call linepot16_lap3ddlpnn_edge_weights_r64(nclose,work%txbuf(:,:nclose), &
             work%edge,work%local_deriv,rot,alpha,ref%tgl,ref%dgl,lambda, &
             rfc,troot,correction,w1,w3,w5,w7,la,mu,gradomega,hessomega,info)
        if (info/=0) return
      else if (dlpn) then
        call linepot16_lap3ddlpn_edge_weights_r64(nclose,work%txbuf(:,:nclose), &
             work%edge,work%deriv,rot,alpha,ref%tgl,lambda, &
             swap,troot,correction,w1,w3,w5,gradomega,ssq_id,ssq_weights,ssq_linear,info)
        if (info/=0) return
      end if
      txt=alpha*matmul(rot,work%txbuf(:,:nclose)-spread(origin,2,nclose))

      if (helm) then
        nt=nclose
        nrow=merge(4,1,helm_dlpn)*int(nt)
        allocate(moments(nrow,n,4),stat=info)
        if (info/=0) return
        if (need_f0.and..not.helm_dlpn) then
          allocate(f0_weights(nbd,3,nt),stat=info)
          if (info/=0) return
          f0_weights=0
          do j=1,nt
            do e=1,3
              if (.not.swap(e,j)) cycle
              h=(e-1)*g
              w3(:,e,j)=w1(:,e,j)
              zroot=troot(e,j)
              rz=0
              tz=0
              moment=0
              do k=1,g
                dr=work%local_edge(:,h+k)-txt(:,j)
                r2=sum(dr*dr)
                delta=zroot-ref%tgl(k)
                q=real(delta,r64)**2+aimag(zroot)**2
                ell(k)=lambda(k)*conjg(delta)/q
                rz=rz+ell(k)*dr
                tz=tz+ell(k)*work%local_deriv(:,h+k)
                moment=moment+ell(k)*(r2/q)
              end do
              scale=1/sum(ell)
              ell=ell*scale
              rz=rz*scale
              tz=tz*scale
              hz=moment*scale
              moment=correction(1,e,j)/(hz*sqrt(hz))
              projection=rz*(sum(rz*tz)*moment/aimag(zroot))

              do component=1,3
                f0_weights(h+1:h+g,component,j)=aimag(ell*projection(component))
              end do
            end do
          end do
        end if
        if (helm_dlpn) then
          call qa16_lap3ddlpn_edge_translate_r64(nt,txt,3*gl,work%local_edge,work%local_deriv, &
               work%edge_basis,reshape(w1,[nbd,int(nt)]),reshape(w3,[nbd,int(nt)]), &
               reshape(w5,[nbd,int(nt)]),omega,matmul(rot,gradomega)/alpha,moments(:3*nt,:,:), &
               ssq_id=ssq_id,ssq_weights=ssq_weights,ssq_linear=ssq_linear,scalar_moments=moments(3*nt+1:,:,:) QA16_APPLY)
          deallocate(gradomega,ssq_id,ssq_weights,ssq_linear)
        else if (helm_slp) then
          allocate(chi(nt,n,4),stat=info)
          if (info/=0) return
          call qa16_lap3dslp_edge_translate_r64(nt,txt,3*gl,work%local_edge,work%local_deriv, &
               work%edge_basis,work%edge_values,reshape(w1,[nbd,int(nt)]),reshape(w3,[nbd,int(nt)]), &
               omega,moments,chi,f0_weights QA16_APPLY)
        else
          call qa16_lap3ddlp_edge_translate_r64(nt,txt,3*gl,work%local_edge,work%local_deriv,work%edge_basis, &
               reshape(w1,[nbd,int(nt)]),reshape(w3,[nbd,int(nt)]),omega,moments,f0_weights QA16_APPLY)
        end if
        if (allocated(f0_weights)) deallocate(f0_weights)

        if (helm_dlpn) then
          factor=-orientation*alpha/(4*pi)
          call dgemm('N','N',nrow,nfit,4*n,factor,moments,nrow,work%fit_map,4*n,0._r64,work%modal_rows,nrow)
          modal(1:nt,1:4,1:nfit)=>work%modal_rows
          modal(:,4,:)=modal(:,4,:)/alpha
        else if (helm_slpn) then
          factor=1._r64/(4*pi)
          nrow=3*int(nt)
          nb=int(nt)
          wp(1:nb,1:n,1:2)=>work%slpn_work(:,:,1:2)
          p7(1:nb,1:nfit,1:7)=>work%slpn_work(:,:,3:9)
          modal(1:nb,1:3,1:nfit)=>work%modal_rows

          wp(:,:,1)=moments(:,:,1)-moments(:,:,2)
          wp(:,:,2)=moments(:,:,1)+moments(:,:,2)
          call dgemm('N','N',nb,nfit,n,factor,wp(:,:,1),nb,cm(:,:,1),n,0._r64,p7(:,:,1),nb)
          call dgemm('N','N',nb,nfit,n,factor,wp(:,:,2),nb,cm(:,:,2),n,0._r64,p7(:,:,2),nb)
          wp(:,:,1)=moments(:,:,3)+moments(:,:,4)
          call dgemm('N','N',nb,nfit,n,factor,wp(:,:,1),nb,cm(:,:,3),n,0._r64,p7(:,:,3),nb)

          wp(:,:,1)=moments(:,:,2)+moments(:,:,4)
          wp(:,:,2)=moments(:,:,2)-moments(:,:,4)
          call dgemm('N','N',nb,nfit,n,-0.5_r64*factor,wp(:,:,1),nb,cm(:,:,4),n,0._r64,p7(:,:,4),nb)
          call dgemm('N','N',nb,nfit,n,-0.5_r64*factor,wp(:,:,2),nb,cm(:,:,5),n,0._r64,p7(:,:,5),nb)
          wp(:,:,1)=moments(:,:,1)-moments(:,:,3)
          wp(:,:,2)=moments(:,:,1)+moments(:,:,3)
          call dgemm('N','N',nb,nfit,n,0.5_r64*factor,wp(:,:,1),nb,cm(:,:,6),n,0._r64,p7(:,:,6),nb)
          call dgemm('N','N',nb,nfit,n,0.5_r64*factor,wp(:,:,2),nb,cm(:,:,7),n,0._r64,p7(:,:,7),nb)

          do i=1,nfit
            do j=1,nt
              s45=p7(j,i,4)+p7(j,i,5)
              s67=p7(j,i,6)+p7(j,i,7)
              d45=p7(j,i,4)-p7(j,i,5)
              d67=p7(j,i,6)-p7(j,i,7)
              modal(j,1,i)=p7(j,i,1)-(s45+s67)
              modal(j,2,i)=p7(j,i,2)+(d45+d67)
              modal(j,3,i)=p7(j,i,3)+(d45-d67)
            end do
          end do
        else if (helm_slp) then
          factor=1._r64/(4*pi*alpha)
          call dgemm('N','N',nrow,nfit,4*n,factor,chi,nrow,work%fit_map,4*n,0._r64, &
                     work%modal_rows,size(work%modal_rows,1))
          call dgemm('N','N',nrow,nfit,4*n,factor,moments,nrow,work%fit_map(1,nfit+1),4*n,1._r64, &
                     work%modal_rows,size(work%modal_rows,1))
          deallocate(chi)
        else
          factor=-1._r64/(4*pi)
          if (use_qr) factor=factor*orientation
          call dgemm('N','N',nrow,nfit,4*n,factor,moments,nrow,work%fit_map,4*n,0._r64, &
                     work%modal_rows,size(work%modal_rows,1))
        end if
        deallocate(moments)

        if (use_qr.and.(helm_slpn.or.helm_dlpn)) then
          lo=first-work%ptr(2)
          hi=lo+nt-1
          if (npart==1) then
            qr_grad(:nt,:)=modal(:,1:3,1)
          else
            qr_grad(:nt,:)=cmplx(modal(:,1:3,1),modal(:,1:3,qr_width+1),r64)
          end if
          if (helm_dlpn) dl_grad(:nt,:)=0
          do i=1,qr_modes
            if (nphase==phase_rows) then
              qr_weight(:nt)=qr_left(lo:hi,i)
            else
              qr_weight(:nt)=cmplx(qr_left(lo:hi,i),qr_left(phase_rows+lo:phase_rows+hi,i),r64)
            end if
            if (helm_dlpn) then
              if (npart==1) then
                dl_scalar(:nt)=modal(:,4,i+1)
              else
                dl_scalar(:nt)=cmplx(modal(:,4,i+1),modal(:,4,qr_width+i+1),r64)
              end if
              do component=1,3
                idx=component*nc
                if (nphase==phase_rows) then
                  dl_weight(:nt)=qr_left(idx+lo:idx+hi,i)
                else
                  dl_weight(:nt)=cmplx(qr_left(idx+lo:idx+hi,i), &
                                      qr_left(phase_rows+idx+lo:phase_rows+idx+hi,i),r64)
                end if
                dl_grad(:nt,component)=dl_grad(:nt,component)+dl_weight(:nt)*dl_scalar(:nt)
              end do
            end if
            do component=1,3
              if (npart==1) then
                qr_grad(:nt,component)=qr_grad(:nt,component)+qr_weight(:nt)*modal(:,component,i+1)
              else
                qr_grad(:nt,component)=qr_grad(:nt,component)+qr_weight(:nt)* &
                     cmplx(modal(:,component,i+1),modal(:,component,qr_width+i+1),r64)
              end if
            end do
          end do
          do component=1,3
            idx=(component-1)*nc
            zgrad(component,:nt)=rot(1,component)*qr_grad(:nt,1)+rot(2,component)*qr_grad(:nt,2)+ &
                                 rot(3,component)*qr_grad(:nt,3)
            if (helm_dlpn) zgrad(component,:nt)=zgrad(component,:nt)+dl_grad(:nt,component)
            zgrad(component,:nt)=zgrad(component,:nt)+smooth(idx+lo:idx+hi)
          end do
        else if (use_qr) then
          lo=first-work%ptr(2)
          hi=lo+nt-1
          work%zpotbuf(:nt)=smooth(lo:hi)+work%modal_rows(:nt,1)
          if (npart==2) work%zpotbuf(:nt)=work%zpotbuf(:nt)+cmplx(0._r64,work%modal_rows(:nt,qr_width+1),r64)
          do i=1,qr_modes
            if (nphase==nc) then
              qr_weight(:nt)=qr_left(lo:hi,i)
            else
              qr_weight(:nt)=cmplx(qr_left(lo:hi,i),qr_left(nc+lo:nc+hi,i),r64)
            end if
            if (npart==1) then
              work%zpotbuf(:nt)=work%zpotbuf(:nt)+qr_weight(:nt)*work%modal_rows(:nt,i+1)
            else
              work%zpotbuf(:nt)=work%zpotbuf(:nt)+qr_weight(:nt)* &
                   cmplx(work%modal_rows(:nt,i+1),work%modal_rows(:nt,qr_width+i+1),r64)
            end if
          end do
        else
          allocate(rows(nrow,n),stat=info)
          if (info/=0) return
          zrows(1:nout*nt,1:n)=>work%helm_rows
          if (helm_slp.or.helm_slpn.or.helm_dlpn) then
            if (helm_slpn.or.helm_dlpn) then
              packed(1:nrow,1:n)=>work%modal_rows
              call dgemm('N','N',nrow,72,72,1._r64,packed,nrow,ref%koorn_u_even,72,0._r64,rows,nrow)
              call dgemm('N','N',nrow,64,64,1._r64,packed(:,73:n),nrow,ref%koorn_u_odd,64,0._r64,rows(1,73),nrow)
            else
              call dgemm('N','N',nrow,72,72,1._r64,work%modal_rows,size(work%modal_rows,1), &
                         ref%koorn_u_even,72,0._r64,rows,nrow)
              call dgemm('N','N',nrow,64,64,1._r64,work%modal_rows(1,73),size(work%modal_rows,1), &
                         ref%koorn_u_odd,64,0._r64,rows(1,73),nrow)
              packed(1:nrow,1:n)=>work%modal_rows
            end if
            do col=1,64
              packed(:,ref%koorn_pair_a(col))=rows(:,col)+rows(:,72+col)
              packed(:,ref%koorn_pair_b(col))=rows(:,col)-rows(:,72+col)
            end do
            do col=65,72
              packed(:,ref%koorn_pair_a(col))=rows(:,col)
            end do
            if (helm_dlpn) then
              nrow=nout*int(nt)
              call lp16_helm3ddlpn_split_r64(nt,work%txbuf(:,:nt),sx,snx,sw,zk,rot,packed,zrows)
            else if (helm_slpn) then
              call lp16_helm3dslpn_split_r64(nt,work%txbuf(:,:nt),sx,sw,zk,rot,packed,zrows)
            else
              call lp16_helm3dsdlp_closepanel_r64(nt,work%txbuf(:,:nt),sx,snx,sw,zk,alaps=packed,as=zrows)
            end if
          else
            call dgemm('N','N',nrow,n,n,1._r64,work%modal_rows,size(work%modal_rows,1),ref%koorn_u,n,0._r64,rows,nrow)
            if (orientation<0) rows=-rows
            call lp16_helm3dsdlp_closepanel_r64(nt,work%txbuf(:,:nt),sx,snx,sw,zk,alapd=rows,ad=zrows)
          end if
          call zgemv('N',nrow,n,(1._r64,0._r64),zrows,nrow,zsigma_leaf,1,(0._r64,0._r64),work%zpotbuf,1)
          deallocate(rows)
        end if

        do j=1,nt
          id=work%ids(first+j-1)
          if (helm_slpn.or.helm_dlpn) then
            zpot(:,id)=zpot(:,id)+zgrad(:,j)
          else
            zpot(1,id)=zpot(1,id)+work%zpotbuf(j)
          end if
        end do
        deallocate(rfc,troot,swap,w1,w3,w5,weff1,weff3,weff5,omega,txt,correction)
        cycle close_batches
      end if

      if (need_f0.and..not.(dlpn.or.dlpnn)) then
        allocate(f0(nbd,merge(4,3,slpn),nclose),stat=info)
        if (info/=0) return
      end if
      if (dlpnn) then
        allocate(hline(6,nclose),vgas(0:9,nclose),stat=info)
      else if (dlpn) then
        allocate(vg1(nbd,3,nclose),vg3(nbd,3,nclose),vg5(nbd,3,nclose),vgas(0:3,nclose), &
             ssq_sum(3,nclose),stat=info)
      else if (slpn) then
        allocate(vg1(nbd,0:3,nclose),vg3(nbd,0:3,nclose),vgas(0:3,nclose),stat=info)
      else
        allocate(g1(nbd,nclose),g3(nbd,nclose),gas(nclose),stat=info)
      end if
      if (info/=0) return

      if (dlpnn) then
        call qa16_lap3ddlpnn_translate_edge_integrand_r64(nclose,txt,3*gl,work%edge_basis,a,la,mu,hline,vgas)
      else if (dlpn) then
        call qa16_lap3ddlpn_translate_edge_integrand_r64(nclose,txt,3*gl,work%local_edge,work%local_deriv, &
             work%edge_basis,a,vg1,vg3,vg5,vgas,work%at(:,:,:nclose),ssq_id=ssq_id, &
             ssq_weights=ssq_weights,ssq_linear=ssq_linear,ssq_sum=ssq_sum)
      else if (slpn) then
        call qa16_lap3dslpn_translate_edge_integrand_r64(nclose,txt,3*gl,work%local_edge,work%local_deriv, &
             work%edge_basis,a,vg1,vg3,vgas,work%at(:,:,:nclose),f0)
      else if (slp) then
        call qa16_lap3dslp_translate_edge_integrand_r64(nclose,txt,3*gl,work%local_edge,work%local_deriv, &
             work%edge_basis,work%edge_values,d_slp,a,g1,g3,gas,work%at(:,:,:nclose),f0)
      else
        call qa16_lap3ddlp_translate_edge_integrand_r64(nclose,txt,3*gl,work%local_edge,work%local_deriv, &
             work%edge_basis,a,g1,g3,gas,work%at(:,:,:nclose),f0)
      end if

      do j=1,nclose
        if (dlpnn) then
          do l=1,6
            row=hrow(l)
            col=hcol(l)
            local_hess(row,col)=hline(l,j)+vgas(3+l,j)*omega(j) &
                 +vgas(row,j)*gradomega(col,j)+vgas(col,j)*gradomega(row,j) &
                 +vgas(0,j)*(hessomega(row,col,j)+hessomega(col,row,j))/2
            local_hess(col,row)=local_hess(row,col)
          end do
          physical=-(alpha**2/(4*pi))*matmul(transpose(rot),matmul(local_hess,rot))
          do l=1,6
            work%hessbuf(l,j)=physical(hrow(l),hcol(l))
          end do
          cycle
        else if (dlpn) then
          local_grad=vgas(1:3,j)*omega(j)+ssq_sum(:,j)
          do e=1,3
            h=(e-1)*g
            do component=1,3
              do k=1,g
                i=h+k
                local_grad(component)=local_grad(component)+vg1(i,component,j)*w1(k,e,j)+vg3(i,component,j)*w3(k,e,j) &
                         +vg5(i,component,j)*w5(k,e,j)
              end do
            end do
          end do
          work%gradbuf(:,j)=-(alpha*matmul(local_grad,rot)+vgas(0,j)*gradomega(:,j))/(4*pi)
          cycle
        end if
        s1=0
        s3=0
        v1=0
        v3=0
        do e=1,3
          h=(e-1)*g
          if (slpn) then
            do i=1,3
              do k=1,g
                v1(i)=v1(i)+vg1(h+k,i,j)*w1(k,e,j)
                v3(i)=v3(i)+vg3(h+k,i,j)*merge(w1(k,e,j),w3(k,e,j),swap(e,j))
              end do
            end do
          else
            do k=1,g
              s1=s1+g1(h+k,j)*w1(k,e,j)
              s3=s3+g3(h+k,j)*merge(w1(k,e,j),w3(k,e,j),swap(e,j))
            end do
          end if
          if (.not.swap(e,j)) cycle

          zroot=troot(e,j)
          rz=0
          tz=0
          moment=0
          do k=1,g
            dr=work%local_edge(:,h+k)-txt(:,j)
            r2=sum(dr*dr)
            delta=zroot-ref%tgl(k)
            q=real(delta,r64)**2+aimag(zroot)**2
            ell(k)=lambda(k)*conjg(delta)/q
            rz=rz+ell(k)*dr
            tz=tz+ell(k)*work%local_deriv(:,h+k)
            moment=moment+ell(k)*(r2/q)
          end do
          scale=1/sum(ell)
          ell=ell*scale
          rz=rz*scale
          tz=tz*scale
          hz=moment*scale
          moment=correction(1,e,j)/(hz*sqrt(hz))
          projection=rz*(sum(rz*tz)*moment/aimag(zroot))

          fz=0
          if (slpn) then
            do k=1,g
              fz=fz+ell(k)*f0(h+k,:,j)
            end do
            v3=v3+aimag([projection(1)*fz(4)-projection(2)*fz(3)+projection(3)*fz(2), &
                         projection(1)*fz(3)+projection(2)*fz(4)-projection(3)*fz(1), &
                        -projection(1)*fz(2)+projection(2)*fz(1)+projection(3)*fz(4)])
          else
            do k=1,g
              fz(1:3)=fz(1:3)+ell(k)*f0(h+k,:,j)
            end do
            s3=s3+aimag(sum(projection*fz(1:3)))
          end if
        end do
        if (slpn) then
          work%gradbuf(:,j)=matmul(v1+v3+vgas(1:3,j)*omega(j),rot)/(4*pi)
        else if (slp) then
          work%potbuf(j)=(s1+s3+gas(j)*omega(j))/(4*pi*alpha)
        else
          work%potbuf(j)=-(s1+s3+gas(j)*omega(j))/(4*pi)
        end if
      end do

      deallocate(rfc,troot,swap,w1,w3,w5,weff1,weff3,weff5,omega,txt,correction)
      if (allocated(f0)) deallocate(f0)
      if (dlpnn) then
        deallocate(w7,weff7,la,mu,gradomega,hessomega,hline,vgas)
      else if (dlpn) then
        deallocate(gradomega,ssq_id,ssq_weights,ssq_linear,vg1,vg3,vg5,vgas,ssq_sum)
      else if (slpn) then
        deallocate(vg1,vg3,vgas)
      else
        deallocate(g1,g3,gas)
      end if

      do j=1,nclose
        id=work%ids(first+j-1)
        if (dlpnn) then
          pot(:,id)=pot(:,id)+orientation*work%hessbuf(:,j)
        else if (dlpn) then
          pot(:,id)=pot(:,id)+orientation*work%gradbuf(:,j)
        else if (slpn) then
          pot(:,id)=pot(:,id)+work%gradbuf(:,j)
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
  end subroutine rrq16_apply_r64

  subroutine rrq16_matrix_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                              nin, nout, ref, work, timeinfo, info, &
                              A, zA, rpars, zpars, tnx, &
                              r_vert, sxbd, sxbd_deriv)
#ifndef RRQ16_APPLY_ONLY
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
#ifdef RRQ16_LINUX_X86
    use qa16_x86_mod, only: pack_pair => qa16_x86_pack_pair, fit_trace3 => qa16_x86_fit_trace3, &
         sto_slpn_traces => qa16_x86_sto_slpn_traces
#else
    use qa16_arm_mod, only: pack_pair => qa16_arm_pack_pair, fit_trace3 => qa16_arm_fit_trace3, &
         sto_slpn_traces => qa16_arm_sto_slpn_traces, qa16_arm_sme_available
#endif
    use lp16_sto3d_mod, only: lp16_sto3ddlp_paired_matrix_r64, lp16_sto3dslp_paired_matrix_r64, &
         lp16_sto3dslpn_paired_matrix_r64, lp16_sto3ddlpn_paired_matrix_r64
    use lp16_helm3d_mod, only: lp16_helm3ddlp_paired_matrix_r64, lp16_helm3dslp_paired_matrix_r64, &
         lp16_helm3dslpn_paired_matrix_r64, lp16_helm3ddlpn_paired_matrix_r64
    use lp16_lap3d_mod, only: lp16_lap3ddlp_paired_matrix_r64, lp16_lap3dslpn_paired_matrix_r64, &
         lp16_lap3dslp_paired_matrix_r64, lp16_lap3ddlpn_paired_matrix_r64, &
         lp16_lap3ddlpnn_paired_matrix_r64
    use lp16_lap3d_close_mod, only: lp16_build_closepanel_precomp_r64
    use lp16_helm3d_close_mod, only: lp16_helm3dsdlp_closepanel_r64, lp16_helm3dslpn_split_r64, &
         lp16_helm3ddlpn_split_r64
    use qa16_lap3d_mod, only: qa16_lap3ddlp_edge_translate_r64, qa16_lap3dslp_edge_translate_r64, &
         qa16_lap3ddlpn_edge_translate_r64, qa16_lap3ddlpnn_edge_translate_r64
    use quaternion_lu_mod, only: quaternion_factor, quaternion_solve
    use linepot16_line_weights_mod, only: linepot16_build_ssq_weights_r64, &
         linepot16_line3weights_uniform_refinement_r64
    use solidangle16_mod, only: solidangle16_evaluate_solid_angle_integral_fast_r64
#endif
    integer, intent(in) :: ikernel, nin, nout
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(r64), intent(in), target :: sx(3,136), snx(3,136), sw(136)
    real(r64), intent(in), target :: rts(3,136), rps(3,136)
    type(rrq16_reference), intent(in) :: ref
    type(rrq16_workspace), intent(inout), target :: work
    real(r64), intent(inout) :: timeinfo(10)
    integer, intent(out) :: info

    real(r64), intent(out), optional :: A(nout*m,nin*136)
    complex(r64), intent(out), optional :: zA(nout*m,nin*136)
    real(r64), intent(in), optional :: rpars(:)
    complex(r64), intent(in), optional :: zpars(:)
    real(r64), intent(in), optional :: tnx(3,m)
    real(r64), intent(in), optional :: r_vert(3,3), sxbd(:,:,:), sxbd_deriv(:,:,:)

#ifdef RRQ16_APPLY_ONLY
    info=-3
#else
    integer(int64), parameter :: batch=256, sto_slp_batch=120
    integer, parameter :: n=int(nv), g=int(gl), nr=int(ne), nbd=3*g
    integer, parameter :: ncoeff=(degree+2)*(degree+3)/2
    logical, parameter :: if_lu=.false.
    real(r64), parameter :: pi=acos(-1._r64)
    external :: dgemm

    integer :: i, idx, k, l, p, e, b, h
    integer(int64) :: j, id, nclose, close_batch
    logical :: slpn, slp, dlpn, dlpnn, helm, helm_dlpn, sto_dlp, sto_slp, sto_slpn, stokes
    logical :: sto_dlpn, traction, second_order
    complex(r64) :: zk
    complex(r64), pointer, contiguous :: zrows(:,:)

    integer :: npanel, ipanel, level, depth(maxpanel)
    integer :: cut_edge(maxpanel-1,maxpanel), branch(maxpanel-1,maxpanel)
    integer :: longest(maxpanel)
    real(r64), target :: centered(3,n)
    real(r64) :: du(3,3), dv(3,3), corner(3,3), corner_normal(3,3), chord2(3), gap2(3)
    real(r64) :: normal_ratio(maxpanel), eta(maxpanel), height, center(3), r2
    real(r64) :: samples(n,9), child_jac(2,2), u(3), v(3), cross(3), area, orient
    real(r64), pointer, contiguous :: px(:,:), pnx(:,:), pw(:)
    real(r64), pointer, contiguous :: pts(:,:), pps(:,:)

    integer :: nmid, first_node, last_node
    real(r64) :: rt(3), rp(3), jac, d(3)
    integer(int64) :: it, ib, counts(4), cursor(4)
    integer(int64) :: first, nt, lo, hi, ns, icol
    integer :: odd_start, nrow, row, mid_components

    logical :: have_edge, have_deriv
    integer :: nodes, add_from, pivots(n), fit_cols, fit_start
    real(r64) :: vertex(3,3), base(3,g,3), tangent(3,g,3)
    real(r64) :: qhat(3), frame(13), orientation, normal(3,n)
    real(r64), pointer, contiguous :: cm(:,:,:)

    real(r64) :: rot(3,3), origin(3), alpha, endpoints(3,2,3), lambda(g)
    real(r64) :: txc(3,batch)
    logical :: selfc(batch), need_f0
    integer :: max_power
    integer(int64), allocatable :: rfc(:,:), ssq_id(:,:)
    complex(r64), allocatable :: troot(:,:), correction(:,:,:)
    logical, allocatable :: swap(:,:)
    real(r64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(r64), allocatable :: omega(:), gradomega(:,:), txt(:,:)
    real(r64), allocatable :: w7(:,:,:), weff7(:,:,:), hessomega(:,:,:), la(:,:,:), mu(:,:,:,:)
    real(r64), allocatable :: ssq_weights(:,:,:,:), ssq_linear(:,:,:)

    integer :: component, nb
    real(r64) :: r(3), q, factor, s45, s67, d45, d67
    complex(r64) :: z, delta, ell(g), scale, rz(3), tz(3), hz, moment, projection(3)
    real(r64), allocatable :: f0_weights(:,:,:), moments(:,:,:), chi(:,:,:), rows(:,:)
    real(r64), pointer, contiguous :: wp(:,:,:), p7(:,:,:), modal(:,:,:), packed(:,:)

    integer :: col, col_a, col_b
    real(r64) :: local(3,3), physical(3,3), values(6), vector(3), even(3), odd(3)

    integer, parameter :: ntrace=nbd
    real(r64) :: trace_x(3,n+ntrace), trace_a(4,n,3), trace_grad(n,3,3), trace_val(ntrace,3)
    real(r64), allocatable :: modal_fit(:,:,:), modal_grad(:,:,:), modal_val(:,:)
    real(r64), allocatable :: sto_grad(:,:,:), sto_edge(:,:), fields(:,:,:), edge_op(:,:)
    real(r64), pointer, contiguous :: sto_map(:,:,:)
    integer :: s
    real(r64), allocatable :: knodal(:,:,:), wk(:,:)
    real(r64) :: kn(3), ka(3), av(3), pv(3), sc, dan, kaa, hmat(3,3), normal_modes(n,3)
    real(r64), pointer, contiguous :: coupling(:,:,:)
    real(r64), pointer, contiguous :: ql(:,:,:), qr(:,:,:), qp(:,:,:)
    real(r64) :: trace_rhs(n,4), grad_n(3,3,n), edge_n(3,ntrace), kappa(n)
    real(r64) :: grad_v(3,3), grad_s(3), source_normal(3), edge_cross_n(3,ntrace), phi
    real(r64), allocatable :: maue_w(:,:,:,:)
    integer :: ip, im, edge_col
    real(r64), pointer, contiguous :: fit_g(:,:)
    real(r64), allocatable :: edge_g(:,:), edge_f(:,:,:), hgrad(:,:), wg(:,:)
    real(r64) :: ra, s3, s5, rxd(3), an(3)
    complex(r64), allocatable :: root_ell(:,:,:), root_edge(:,:,:)
    real(r64), allocatable :: dgrad(:,:), dedge(:,:), maue_g(:,:,:,:), grad_g(:,:,:,:), w3_edge(:,:,:)
    complex(r64), allocatable :: root_de(:,:,:), root_f(:,:,:,:), root_fp(:,:,:,:)
    complex(r64) :: de(g), iz(g), rzp(3), tzp(3), cz(3), cp(3), hp, eta_z, raz, m5

    sto_dlp=ikernel==RRQ16_STO3DDLP
    sto_slp=ikernel==RRQ16_STO3DSLP
    sto_slpn=ikernel==RRQ16_STO3DSLPN
    sto_dlpn=ikernel==RRQ16_STO3DDLPN
    traction=sto_slpn.or.sto_dlpn
    stokes=sto_dlp.or.sto_slp.or.traction
    second_order=ikernel==RRQ16_LAP3DDLPNN
    close_batch=merge(sto_slp_batch,batch,sto_slp)
    slpn=ikernel==RRQ16_LAP3DSLPN.or.ikernel==RRQ16_HELM3DSLPN
    slp=ikernel==RRQ16_LAP3DSLP.or.ikernel==RRQ16_HELM3DSLP
    helm_dlpn=ikernel==RRQ16_HELM3DDLPN
    dlpn=ikernel==RRQ16_LAP3DDLPN.or.helm_dlpn
    dlpnn=ikernel==RRQ16_LAP3DDLPNN
    helm=ikernel==RRQ16_HELM3DDLP.or.ikernel==RRQ16_HELM3DSLP.or.ikernel==RRQ16_HELM3DSLPN.or.helm_dlpn
    info=-3
    if (helm) then
      if (nin/=1.or.nout/=merge(3,1,slpn.or.dlpn).or.present(A).or..not.present(zA).or..not.present(zpars)) return
      if (size(zpars)==0) return
      zk=zpars(1)
      if (.not.ieee_is_finite(real(zk,r64)).or..not.ieee_is_finite(aimag(zk))) return
    else if (stokes) then
      if (nin/=3.or.nout/=3.or..not.present(A).or.present(zA)) return
      if (traction.and..not.present(tnx)) return
#ifndef RRQ16_LINUX_X86
      if (sto_slp.or.traction) then
        if (qa16_arm_sme_available()/=0) return
      end if
#endif
    else
      if (ikernel/=RRQ16_LAP3DDLP.and..not.slpn.and..not.slp.and..not.dlpn.and..not.dlpnn) return
      if (nin/=1.or.nout/=merge(6,merge(3,1,slpn.or.dlpn),dlpnn).or..not.present(A).or.present(zA)) return
    end if
    info=0
    mid_components=merge(2*nout,nout,helm)
    if (stokes) mid_components=merge(9,6,sto_dlpn)

    npanel=1
    depth(1)=0
    centered=sx-spread(sx(:,1),2,n)
    px=>centered
    pts=>rts
    pps=>rps
    info=-1
    i=1
    do while (npanel<maxpanel)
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

      do idx=1,n
        k=ref%cycle_vr(idx,e)
        samples(idx,1:3)=px(:,k)
        samples(idx,4:6)=pts(:,k)
        samples(idx,7:9)=pps(:,k)
      end do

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

    nrow=mid_components*int(batch)
    if (sto_slp.and.npanel>1) nrow=max(nrow,9*int(close_batch))
    if (traction) then
      nrow=9*int(batch)
      if (allocated(work%tnxbuf)) then
        if (size(work%tnxbuf,2,kind=int64)<batch) deallocate(work%tnxbuf)
      end if
      if (.not.allocated(work%tnxbuf)) then
        allocate(work%tnxbuf(3,batch),stat=info)
        if (info/=0) return
      end if
    end if
    if (allocated(work%modal_rows)) then
      if (size(work%modal_rows,1)<nrow) deallocate(work%modal_rows)
    end if
    if (.not.allocated(work%modal_rows)) then
      allocate(work%modal_rows(nrow,nv),stat=info)
      if (info/=0) return
    end if
    if (npanel>1) then
      if (helm) then
        zA=0
      else
        A=0
      end if
      if (.not.allocated(work%har_P)) then
        allocate(work%har_P(nv,nv),stat=info)
        if (info/=0) return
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

      nmid=int(ref%mid(2))
      if (.not.allocated(work%geo)) then
        allocate(work%geo(ref%mid(3),9),work%mid_sx(3,ref%mid(3)),work%mid_snx(3,ref%mid(3)), &
                 work%mid_sw(ref%mid(3)),stat=info)
        if (info/=0) then
          if (allocated(work%geo)) deallocate(work%geo)
          if (allocated(work%mid_sx)) deallocate(work%mid_sx)
          if (allocated(work%mid_snx)) deallocate(work%mid_snx)
          if (allocated(work%mid_sw)) deallocate(work%mid_sw)
          return
        end if
      end if

      orient=0
      do idx=1,int(nv)
        rt=rts(:,idx)
        rp=rps(:,idx)
        work%src(idx,1:3)=sx(:,idx)-sx(:,1)
        work%src(idx,4:6)=rt
        work%src(idx,7:9)=rp
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      info=-1
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      call dgemm('N','N',nmid,9,int(nv),1._r64,ref%mid_p,size(ref%mid_p,1),work%src,int(nv), &
                 0._r64,work%geo,size(work%geo,1))
      do i=1,nmid
        work%mid_sx(:,i)=sx(:,1)+work%geo(i,1:3)
        rt=work%geo(i,4:6)
        rp=work%geo(i,7:9)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        jac=norm2(cross)
        if (jac<=0.or..not.ieee_is_finite(jac)) return
        work%mid_snx(:,i)=cross*(orient/jac)
        work%mid_sw(i)=ref%mid_w(i)*jac
      end do

      info=-2
      do k=1,int(ref%levels(2))
        first_node=int(ref%offsets(k))+1
        last_node=int(ref%offsets(k+1))
        area=0
        center=0
        do i=first_node,last_node
          area=area+work%mid_sw(i)
          center=center+work%mid_sw(i)*work%mid_sx(:,i)
        end do
        if (area<=0.or..not.ieee_is_finite(area)) return
        center=center/area
        if (.not.all(ieee_is_finite(center))) return
        work%centers(:,k)=center
        r2=0
        do i=first_node,last_node
          d=work%mid_sx(:,i)-center
          r2=max(r2,dot_product(d,d))
        end do
        if (ref%types(k)==1) area=0.5_r64*area
        work%radii2(k)=1.4_r64**2*max(r2,area)
        if (.not.ieee_is_finite(work%radii2(k))) return
      end do
      info=0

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

      counts=0
      do it=1,m
        if (npanel==1.and.self(it)) then
          l=4
        else
          levels: do l=1,2
            do ib=ref%levels(l-1)+1,ref%levels(l)
              d=tx(:,it)-work%centers(:,ib)
              if (dot_product(d,d)<work%radii2(ib)) cycle levels
            end do
            exit levels
          end do levels
        end if
        work%group(it)=l
        counts(l)=counts(l)+1
      end do

      work%ptr(0)=0
      do l=1,4
        work%ptr(l)=work%ptr(l-1)+counts(l)
      end do
      cursor=work%ptr(0:3)
      do it=1,m
        l=work%group(it)
        cursor(l)=cursor(l)+1
        work%ids(cursor(l))=it
      end do

      if (work%ptr(2)/=0) then
        odd_start=ref%neven(0)+1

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
          if (size(work%Abuf,1)<mid_components*batch) deallocate(work%Kbuf,work%Abuf)
        end if
        if (.not.allocated(work%Kbuf)) then
          allocate(work%Kbuf(mid_components*batch*maxval(ref%mid(1:2)-ref%mid(0:1))), &
                   work%Abuf(mid_components*batch,nv),stat=info)
          if (info/=0) then
            if (allocated(work%Kbuf)) deallocate(work%Kbuf)
            if (allocated(work%Abuf)) deallocate(work%Abuf)
            return
          end if
        end if

        do l=1,2
          lo=ref%mid(l-1)+1
          hi=ref%mid(l)
          ns=hi-lo+1
          do first=work%ptr(l-1)+1,work%ptr(l),batch
            nt=min(batch,work%ptr(l)-first+1)
            do j=1,nt
              work%txbuf(:,j)=tx(:,work%ids(first+j-1))
              if (traction) work%tnxbuf(:,j)=tnx(:,work%ids(first+j-1))
            end do

            nrow=mid_components*int(nt)
            if (sto_dlp) then
              call lp16_sto3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                   ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (sto_slp) then
              call lp16_sto3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_sw(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (sto_slpn) then
              call lp16_sto3dslpn_paired_matrix_r64(nt,work%txbuf,work%tnxbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_sw(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (sto_dlpn) then
              call lp16_sto3ddlpn_paired_matrix_r64(nt,work%txbuf,work%tnxbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                   ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (helm_dlpn) then
              call lp16_helm3ddlpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l), &
                   ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (helm.and.slpn) then
              call lp16_helm3dslpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_sw(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (helm.and.slp) then
              call lp16_helm3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_sw(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (helm) then
              call lp16_helm3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),zk,ref%pair_a(:,l),ref%pair_b(:,l), &
                   ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (dlpnn) then
              call lp16_lap3ddlpnn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                   ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (dlpn) then
              call lp16_lap3ddlpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                   ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (slpn) then
              call lp16_lap3dslpn_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi),work%mid_sw(lo:hi), &
                   ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
            else if (slp) then
              call lp16_lap3dslp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi),work%mid_sw(lo:hi), &
                   ref%pair_a(:,l),ref%pair_b(:,l),ref%neven(l),ref%nodd(l),work%Kbuf)
            else
              call lp16_lap3ddlp_paired_matrix_r64(nt,work%txbuf,ns,work%mid_sx(:,lo:hi), &
                   work%mid_snx(:,lo:hi),work%mid_sw(lo:hi),ref%pair_a(:,l),ref%pair_b(:,l), &
                   ref%neven(l),ref%nodd(l),work%Kbuf)
            end if
            call dgemm('N','N',nrow,ref%neven(0),ref%neven(l),1._r64,work%Kbuf,nrow, &
                       ref%mid_p_even(1,1,l),size(ref%mid_p_even,1),0._r64,work%Abuf,size(work%Abuf,1))
            call dgemm('N','N',nrow,ref%nodd(0),ref%nodd(l),1._r64,work%Kbuf(1+nrow*ref%neven(l)),nrow, &
                       ref%mid_p_odd(1,1,l),size(ref%mid_p_odd,1),0._r64,work%Abuf(1,odd_start),size(work%Abuf,1))

            if (npanel>1.or.helm.or.stokes) then
              do icol=1,ref%nodd(0)
                work%modal_rows(:nrow,ref%pair_a(icol,0))=work%Abuf(:nrow,icol)+work%Abuf(:nrow,odd_start+icol-1)
                work%modal_rows(:nrow,ref%pair_b(icol,0))=work%Abuf(:nrow,icol)-work%Abuf(:nrow,odd_start+icol-1)
              end do
              do icol=ref%nodd(0)+1,ref%neven(0)
                work%modal_rows(:nrow,ref%pair_a(icol,0))=work%Abuf(:nrow,icol)
              end do
              if (npanel>1) then
                call dgemm('N','N',nrow,int(nv),int(nv),1._r64,work%modal_rows,size(work%modal_rows,1), &
                           work%har_P,int(nv),0._r64,work%Abuf,size(work%Abuf,1))
              end if
              if (sto_dlpn) then
                do icol=1,nv
                  col=3*(int(icol)-1)
                  do j=1,nt
                    id=3*(work%ids(first+j-1)-1)
                    row=9*(int(j)-1)
                    if (npanel>1) then
                      physical=reshape(work%Abuf(row+1:row+9,icol),[3,3])+A(id+1:id+3,col+1:col+3)
                    else
                      physical=reshape(work%modal_rows(row+1:row+9,icol),[3,3])
                    end if
                    A(id+1:id+3,col+1:col+3)=physical
                  end do
                end do
                cycle
              else if (stokes) then
                do icol=1,nv
                  col=3*(int(icol)-1)
                  do j=1,nt
                    id=3*(work%ids(first+j-1)-1)
                    row=6*(int(j)-1)
                    if (npanel>1) then
                      values=work%Abuf(row+1:row+6,icol)
                    else
                      values=work%modal_rows(row+1:row+6,icol)
                    end if
                    physical(:,1)=values([1,2,3])
                    physical(:,2)=values([2,4,5])
                    physical(:,3)=values([3,5,6])
                    if (npanel>1) physical=physical+A(id+1:id+3,col+1:col+3)
                    A(id+1:id+3,col+1:col+3)=physical
                  end do
                end do
                cycle
              else if (helm.and.(slpn.or.dlpn)) then
                do icol=1,nv
                  do j=1,nt
                    id=3*(work%ids(first+j-1)-1)
                    row=6*(int(j)-1)
                    if (npanel>1) then
                      zA(id+1:id+3,icol)=zA(id+1:id+3,icol)+cmplx(work%Abuf(row+1:row+5:2,icol), &
                           work%Abuf(row+2:row+6:2,icol),r64)
                    else
                      zA(id+1:id+3,icol)=cmplx(work%modal_rows(row+1:row+5:2,icol), &
                           work%modal_rows(row+2:row+6:2,icol),r64)
                    end if
                  end do
                end do
                cycle
              else if (helm) then
                do icol=1,nv
                  do j=1,nt
                    id=work%ids(first+j-1)
                    if (npanel>1) then
                      zA(id,icol)=zA(id,icol)+cmplx(work%Abuf(2*j-1,icol),work%Abuf(2*j,icol),r64)
                    else
                      zA(id,icol)=cmplx(work%modal_rows(2*j-1,icol),work%modal_rows(2*j,icol),r64)
                    end if
                  end do
                end do
                cycle
              end if
              do icol=1,nv
                do j=1,nt
                  id=nout*(work%ids(first+j-1)-1)
                  row=nout*(int(j)-1)
                  A(id+1:id+nout,icol)=A(id+1:id+nout,icol)+work%Abuf(row+1:row+nout,icol)
                end do
              end do
              cycle
            end if

            do icol=1,ref%nodd(0)
              do j=1,nt
                id=nout*(work%ids(first+j-1)-1)
                row=nout*(int(j)-1)
                A(id+1:id+nout,ref%pair_a(icol,0))=work%Abuf(row+1:row+nout,icol)+work%Abuf(row+1:row+nout,odd_start+icol-1)
                A(id+1:id+nout,ref%pair_b(icol,0))=work%Abuf(row+1:row+nout,icol)-work%Abuf(row+1:row+nout,odd_start+icol-1)
              end do
            end do
            do icol=ref%nodd(0)+1,ref%neven(0)
              do j=1,nt
                id=nout*(work%ids(first+j-1)-1)
                row=nout*(int(j)-1)
                A(id+1:id+nout,ref%pair_a(icol,0))=work%Abuf(row+1:row+nout,icol)
              end do
            end do
          end do
        end do
      end if

      nclose=work%ptr(4)-work%ptr(2)
      if (nclose==0) cycle panels

      have_edge=npanel==1.and.present(sxbd)
      have_deriv=npanel==1.and.present(sxbd_deriv)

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
        allocate(work%edge(3,nr,3),work%deriv(3,nr,3),work%md(4*n,4*n),work%lu(n,n,4),work%fm(n,n), &
                 work%local_edge(3,nbd),work%local_deriv(3,nbd),work%edge_basis(nbd,6*(ncoeff-3)), &
                 work%edge_values(nbd,2*(ncoeff-1)),stat=info)
        if (info/=0) then
          if (allocated(work%edge)) deallocate(work%edge)
          if (allocated(work%deriv)) deallocate(work%deriv)
          if (allocated(work%md)) deallocate(work%md)
          if (allocated(work%lu)) deallocate(work%lu)
          if (allocated(work%fm)) deallocate(work%fm)
          if (allocated(work%local_edge)) deallocate(work%local_edge)
          if (allocated(work%local_deriv)) deallocate(work%local_deriv)
          if (allocated(work%edge_basis)) deallocate(work%edge_basis)
          if (allocated(work%edge_values)) deallocate(work%edge_values)
          return
        end if
      end if
      if (.not.allocated(work%fit_rhs)) then
        allocate(work%fit_rhs(n,n,4),stat=info)
        if (info/=0) return
      end if
      fit_cols=n
      if (slp) fit_cols=2*n
      if (slpn) fit_cols=3*n
      if (stokes) fit_cols=4*n
      if (allocated(work%fit_map)) then
        if (size(work%fit_map,2)<fit_cols) deallocate(work%fit_map)
      end if
      if (.not.allocated(work%fit_map)) then
        allocate(work%fit_map(4*n,fit_cols),stat=info)
        if (info/=0) return
      end if
      if ((slpn.or.sto_slp).and..not.allocated(work%slpn_work)) then
        allocate(work%slpn_work(batch,n,9),stat=info)
        if (info/=0) return
      end if

      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
        call dgemm('T','T',3,3,n,1._r64,work%src,n,ref%corners,3,0._r64,vertex,3)
        do i=1,3
          vertex(:,i)=vertex(:,i)+sx(:,1)
        end do
      end if

      if (nodes==nr) then
        work%edge(:,:,:)=sxbd
        work%deriv(:,:,:)=sxbd_deriv
      else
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

      call lp16_build_closepanel_precomp_r64(sx,snx,sw,vertex,gl,ref%nq,work%edge,work%deriv, &
           qhat,frame,work%md,if_lu,work%lu,pivots,work%fm,work%local_edge,work%local_deriv, &
           work%edge_basis,work%edge_values)

      orientation=sign(1._r64,dot_product(frame(3:9:3),qhat))
      qhat=orientation*qhat
      rot=reshape(frame(:9),[3,3])
      origin=frame(10:12)
      alpha=frame(13)

      work%lu(:,:,1)=0
      do i=1,3
        work%lu(:,:,i+1)=work%md(i*n+1:(i+1)*n,:n)
      end do
      call quaternion_factor(n,work%lu,pivots,info)
      if (info/=0) return

      if (slpn.or.slp.or.sto_slp) then
        call dgemm('N','N',3,n,3,orientation,frame,3,snx,3,0._r64,normal,3)
        work%fit_rhs(:,:,1)=0
        do i=1,3
          do k=1,n
            work%fit_rhs(:,k,i+1)=normal(i,k)*ref%koorn_v(k,:)
          end do
        end do
      else
        work%fit_rhs(:,:,1)=transpose(ref%koorn_v)
        work%fit_rhs(:,:,2:4)=0
      end if
      call quaternion_solve(n,n,work%lu,pivots,work%fit_rhs)
      if (sto_dlp.or.traction) then
        sto_map(1:n,1:4,1:fit_cols)=>work%fit_map
        do col=1,n
          associate(fit=>work%fit_rhs(col,:,:))
            sto_map(:,:,col)=fit
            do i=1,3
              h=i*n+col
              sto_map(:,1,h)= rot(1,i)*fit(:,2)+rot(2,i)*fit(:,3)+rot(3,i)*fit(:,4)
              sto_map(:,2,h)=-rot(1,i)*fit(:,1)+rot(2,i)*fit(:,4)-rot(3,i)*fit(:,3)
              sto_map(:,3,h)=-rot(1,i)*fit(:,4)-rot(2,i)*fit(:,1)+rot(3,i)*fit(:,2)
              sto_map(:,4,h)= rot(1,i)*fit(:,3)-rot(2,i)*fit(:,2)-rot(3,i)*fit(:,1)
            end do
          end associate
        end do
      end if
      if (sto_dlp.or.traction) then
        trace_x(:,:n)=sx
        do e=1,3
          h=n+(e-1)*g
          trace_x(:,h+1:h+g)=work%edge(:,:g,e)
        end do
        trace_x=alpha*matmul(rot,trace_x-spread(origin,2,n+ntrace))
        if (.not.allocated(sto_edge)) then
          if (.not.sto_slpn) then
            allocate(sto_grad(3,n,n),sto_edge(ntrace,n),stat=info)
            if (info/=0) return
            if (sto_dlpn) allocate(dgrad(3*n,n),dedge(ntrace,n),maue_g(3,n,3,n),maue_w(3,n,3,n), &
                 grad_g(3,n,3,n),modal_val(2*ntrace,3*n),edge_g(ntrace,3*n),stat=info)
          else
            allocate(modal_fit(4,n,4*n),modal_grad(n,3,4*n),modal_val(ntrace,4*n), &
                     sto_edge(2*ntrace,3*n),maue_w(3,n,3,n),stat=info)
          end if
          if (info/=0) return
        end if
        normal=orientation*snx
      end if
      if (sto_dlp.or.sto_dlpn) then
        do idx=1,n,3
          trace_a=0
          do b=1,min(3,n-idx+1)
            trace_a(:,:,b)=transpose(sto_map(:,:,ref%koorn_order(idx+b-1)))
          end do
          call fit_trace3(int(n+ntrace,int64),trace_x,trace_a,trace_grad,trace_val)
          do b=1,min(3,n-idx+1)
            col=idx+b-1
            sto_edge(:,col)=trace_val(:,b)
            do k=1,n
              vector=alpha*matmul(trace_grad(k,:,b),rot)
              sto_grad(:,k,col)=vector-dot_product(normal(:,k),vector)*normal(:,k)
            end do
          end do
        end do
      end if
      if (sto_slpn) then
        do col=1,n
          modal_fit(:,:,col)=transpose(sto_map(:,:,ref%koorn_order(col)))
          do i=1,3
            modal_fit(:,:,n+3*(col-1)+i)=transpose(sto_map(:,:,i*n+ref%koorn_order(col)))
          end do
        end do
        info=sto_slpn_traces(ntrace,trace_x,modal_fit,modal_grad,modal_val)
        if (info/=0) return
      end if
      if (traction) then
        call dgemm('N','T',n,3,n,1._r64,ref%koorn_u,n,normal,3,0._r64,normal_modes,n)
        call dgemm('N','N',4*n,1,3*n,-1._r64,work%fit_map(1,n+1),4*n,normal_modes,3*n,0._r64,trace_rhs,4*n)
        do idx=1,merge(n+1,1,sto_slpn)
          col=idx-1
          if (col==0) then
            associate(fit=>trace_rhs)
              do i=1,3
                trace_a(1,:,i)= rot(1,i)*fit(:,2)+rot(2,i)*fit(:,3)+rot(3,i)*fit(:,4)
                trace_a(2,:,i)=-rot(1,i)*fit(:,1)+rot(2,i)*fit(:,4)-rot(3,i)*fit(:,3)
                trace_a(3,:,i)=-rot(1,i)*fit(:,4)-rot(2,i)*fit(:,1)+rot(3,i)*fit(:,2)
                trace_a(4,:,i)= rot(1,i)*fit(:,3)-rot(2,i)*fit(:,2)-rot(3,i)*fit(:,1)
              end do
            end associate
            call fit_trace3(int(n+ntrace,int64),trace_x,trace_a,trace_grad,trace_val)
            do e=1,3
              do k=1,g
                h=(e-1)*g+k
                source_normal=trace_val(h,:)/norm2(trace_val(h,:))
                edge_n(:,h)=source_normal
                d=work%deriv(:,k,e)
                edge_cross_n(:,h)=[d(2)*source_normal(3)-d(3)*source_normal(2), &
                                   d(3)*source_normal(1)-d(1)*source_normal(3), &
                                   d(1)*source_normal(2)-d(2)*source_normal(1)]
              end do
            end do
          else
            h=n+3*(col-1)
            trace_grad=modal_grad(:,:,h+1:h+3)
            do b=1,3
              ip=mod(b,3)+1
              im=mod(b+1,3)+1
              do k=1,ntrace
                vector(b)=modal_val(k,col)
                vector(ip)=modal_val(k,h+im)
                vector(im)=-modal_val(k,h+ip)
                sto_edge(2*k-1,3*(col-1)+b)=dot_product(edge_n(:,k),vector)
                sto_edge(2*k,3*(col-1)+b)=dot_product(edge_cross_n(:,k),vector)
              end do
            end do
          end if
          do k=1,n
            source_normal=normal(:,k)
            do i=1,3
              vector=alpha*matmul(trace_grad(k,:,i),rot)
              grad_v(:,i)=vector-dot_product(source_normal,vector)*source_normal
            end do
            if (col==0) then
              grad_n(:,:,k)=grad_v
              kappa(k)=grad_v(1,1)+grad_v(2,2)+grad_v(3,3)
              cycle
            end if
            phi=ref%koorn_v(k,ref%koorn_order(col))
            vector=alpha*matmul(modal_grad(k,:,col),rot)
            grad_s=vector-dot_product(source_normal,vector)*source_normal
            do b=1,3
              ip=mod(b,3)+1
              im=mod(b+1,3)+1
              maue_w(:,k,b,col)=source_normal(b)*grad_s+source_normal(ip)*grad_v(:,im)-source_normal(im)*grad_v(:,ip) &
                   +phi*grad_n(:,b,k) &
                   +(grad_s(b)+grad_v(ip,im)-grad_v(im,ip)-kappa(k)*phi*source_normal(b))*source_normal
            end do
          end do
        end do
        if (sto_dlpn) then
          do col=1,n
            work%fit_rhs(col,:,1)=ref%koorn_u(ref%koorn_order(col),:)
          end do
          call dgemm('N','N',3*n,n,n,1._r64,sto_grad,3*n,work%fit_rhs(1,1,1),n,0._r64,dgrad,3*n)
          call dgemm('N','N',ntrace,n,n,1._r64,sto_edge,ntrace,work%fit_rhs(1,1,1),n,0._r64,dedge,ntrace)
          do col=1,n
            do k=1,n
              grad_s=dgrad(3*k-2:3*k,col)
              do b=1,3
                maue_g(:,k,b,col)=normal(b,k)*grad_s-grad_s(b)*normal(:,k)
              end do
            end do
          end do
          maue_w=0
          modal_val=0
          do i=1,3
            fit_g(1:n,1:3*n)=>work%md(:,1:n)
            do col=1,n
              do b=1,3
                fit_g(:,3*(col-1)+b)=maue_g(i,:,b,col)
              end do
            end do
            call dgemm('N','N',3*n,3*n,n,1._r64,dgrad,3*n,fit_g,n,0._r64,grad_g,3*n)
            do col=1,n
              do b=1,3
                do k=1,n
                  q=maue_g(i,k,b,col)
                  sc=grad_g(i,k,b,col)-kappa(k)*normal(i,k)*q
                  maue_w(:,k,b,col)=maue_w(:,k,b,col)+normal(i,k)*grad_g(:,k,b,col)+q*grad_n(:,i,k)+sc*normal(:,k)
                end do
              end do
            end do
            call dgemm('N','N',ntrace,3*n,n,1._r64,dedge,ntrace,fit_g,n,0._r64,edge_g,ntrace)
            do col=1,3*n
              do k=1,ntrace
                modal_val(2*k-1,col)=modal_val(2*k-1,col)+edge_n(i,k)*edge_g(k,col)
                modal_val(2*k,col)=modal_val(2*k,col)+edge_cross_n(i,k)*edge_g(k,col)
              end do
            end do
          end do
        end if
      else if (slp.or.sto_slp.or.dlpn.or.dlpnn) then
        do i=1,4
          fit_start=(i-1)*n+1
          do k=1,n
            work%fit_map(fit_start:fit_start+n-1,k)=work%fit_rhs(ref%koorn_order(k),:,i)
          end do
        end do
      else if (.not.slpn.and..not.sto_dlp.and..not.sto_dlpn) then
        do i=1,4
          work%fit_map((i-1)*n+1:i*n,:n)=transpose(work%fit_rhs(:,:,i))
        end do
      end if
      if (slpn.or.sto_slp) then
        if (sto_slp) then
          cm(1:n,1:n,1:7)=>work%fit_map(:,2*n+1:)
        else
          cm(1:n,1:n,1:7)=>work%fit_map
        end if
        do i=1,n
          associate(c=>work%fit_rhs(ref%koorn_order(i),:,:))
            cm(:,i,1)=c(:,1)+c(:,2)
            cm(:,i,2)=c(:,3)+c(:,4)
            cm(:,i,3)=c(:,2)-c(:,1)
            cm(:,i,4)=c(:,2)+c(:,3)
            cm(:,i,5)=c(:,2)-c(:,3)
            cm(:,i,6)=c(:,1)-c(:,4)
            cm(:,i,7)=c(:,1)+c(:,4)
          end associate
        end do
      end if
      if (slp.or.sto_slp) then
        coupling(1:n,1:n,1:4)=>work%md(:,1:n)
        do i=1,4
          call dgemm('T','T',n,n,n,1._r64,work%fit_map((i-1)*n+1,1),4*n,work%fm,n, &
                     0._r64,coupling(:,:,i),n)
        end do
        do k=1,n
          r2=dot_product(normal(:,k),normal(:,k))
          if (r2<=0._r64) then
            info=-1
            return
          end if
          d=normal(:,k)/r2
          do col=1,n
            sc=coupling(col,k,1)
            vector=coupling(col,k,2:4)
            coupling(col,k,1)=-dot_product(d,vector)
            coupling(col,k,2)=sc*d(1)+d(2)*vector(3)-d(3)*vector(2)
            coupling(col,k,3)=sc*d(2)+d(3)*vector(1)-d(1)*vector(3)
            coupling(col,k,4)=sc*d(3)+d(1)*vector(2)-d(2)*vector(1)
          end do
        end do
        do i=1,4
          call dgemm('N','T',n,n,n,1._r64,ref%koorn_u,n,coupling(:,:,i),n,0._r64,work%lu(1,1,i),n)
        end do
        qp(1:n,1:n,1:8)=>work%md(:,1:2*n)
        ql(1:n,1:n,1:4)=>work%md(:,2*n+1:3*n)
        qr(1:n,1:n,1:4)=>work%md(:,3*n+1:4*n)
        associate(left=>work%fit_rhs,right=>work%lu)
          call pack_pair(n,n,n,n,left(:,:,4),left(:,:,3),ql(:,:,4),ql(:,:,1))
          call pack_pair(n,n,n,n,left(:,:,1),left(:,:,2),ql(:,:,2),ql(:,:,3))
          call pack_pair(n,n,n,n,right(:,:,3),right(:,:,4),qr(:,:,3),qr(:,:,1))
          call pack_pair(n,n,n,n,right(:,:,1),right(:,:,2),qr(:,:,2),qr(:,:,4))
          do i=1,4
            call dgemm('T','N',n,n,n,1._r64,ql(:,:,i),n,qr(:,:,i),n,0._r64,qp(:,:,i),n)
          end do
          call pack_pair(n,n,n,n,left(:,:,2),left(:,:,4),ql(:,:,1),ql(:,:,2))
          call pack_pair(n,n,n,n,left(:,:,1),left(:,:,3),ql(:,:,3),ql(:,:,4))
          call pack_pair(n,n,n,n,right(:,:,2),right(:,:,3),qr(:,:,1),qr(:,:,2))
          call pack_pair(n,n,n,n,right(:,:,1),right(:,:,4),qr(:,:,4),qr(:,:,3))
          do i=1,4
            call dgemm('T','N',n,n,n,0.5_r64,ql(:,:,i),n,qr(:,:,i),n,0._r64,qp(:,:,i+4),n)
          end do
        end associate
        do col=1,n
          do k=1,n
            s45=qp(k,col,5)+qp(k,col,6)
            d45=qp(k,col,5)-qp(k,col,6)
            s67=qp(k,col,7)+qp(k,col,8)
            d67=qp(k,col,7)-qp(k,col,8)
            work%fit_map(k,n+col)=qp(k,col,1)-(s45-s67)
            work%fit_map(k+n,n+col)=qp(k,col,2)-(s45+s67)
            work%fit_map(k+2*n,n+col)=qp(k,col,3)+(d45+d67)
            work%fit_map(k+3*n,n+col)=qp(k,col,4)+(d45-d67)
          end do
        end do
      end if

      if (helm.and.allocated(work%helm_rows)) then
        if (size(work%helm_rows,kind=int64)<nout*batch*nv) deallocate(work%helm_rows)
      end if
      if (helm.and..not.allocated(work%helm_rows)) then
        allocate(work%helm_rows(nout*batch*nv),stat=info)
        if (info/=0) return
      end if

      do first=work%ptr(2)+1,work%ptr(4),close_batch
        nt=min(close_batch,work%ptr(4)-first+1)

        do j=1,nt
          id=work%ids(first+j-1)
          txc(:,j)=tx(:,id)
          selfc(j)=self(id)
          if (traction) work%tnxbuf(:,j)=tnx(:,id)
        end do

        allocate(rfc(3,nt),troot(3,nt),swap(3,nt), &
                 w1(g,3,nt),w3(g,3,nt),w5(g,3,nt),weff1(g,3,nt), &
                 weff3(g,3,nt),weff5(g,3,nt),omega(nt),txt(3,nt),stat=info)
        if (info/=0) return
        max_power=merge(7,merge(5,3,dlpn.or.sto_dlpn),second_order)
        if (second_order) then
          allocate(w7(g,3,nt),weff7(g,3,nt),stat=info)
          if (info/=0) return
        end if
        allocate(correction((max_power-1)/2,3,nt),stat=info)
        if (info/=0) return
        call linepot16_build_ssq_weights_r64(nt,txc(:,:nt),gl,3_int64,ref%nq, &
             work%edge(:,:g,:),ref%tgl,ref%legmat,ref%transform_hi,ref%transform_lo, &
             rfc,troot,w1,w3,w5,weff1,weff3,weff5,max_power=max_power,w7=w7,weff7=weff7,correction=correction, &
             real_limit_tol=merge(1.e-12_r64,0._r64,second_order))

        call linepot16_line3weights_uniform_refinement_r64(nt,txc(:,:nt),gl,3_int64, &
             rfc,ref%nq,work%edge(:,:g,:),work%edge,ref%wparam,ref%refine,w1,w3,w5,weff1,weff3,weff5, &
             max_power=max_power,w7=w7,weff7=weff7)

        endpoints(:,1,:)=vertex(:,[3,1,2])
        endpoints(:,2,:)=vertex
        omega=0
        call solidangle16_evaluate_solid_angle_integral_fast_r64(nt,txc(:,:nt),gl,3_int64, &
             ref%nq,work%edge,work%deriv,ref%wparam,endpoints,qhat,ref%tgl,ref%wgl,ref%legmat, &
             ref%transform_hi,ref%transform_lo,rfc,troot,omega,ssq_w1=w1)
        where (selfc(:nt).and.(npanel==1.or.omega < -pi)) omega=omega+2*pi

        swap=rfc==4 .and. aimag(troot)/=0
        need_f0=any(swap)
        if (sto_dlpn) w3_edge=w3
        if (stokes) then
          where (spread(rfc==4.and..not.swap.and.abs(real(troot,r64))>1,1,g)) w3=w1
        end if
        if (need_f0.or.dlpn.or.second_order) lambda=sqrt((1-ref%tgl**2)*ref%wgl)*[((-1)**k,k=1,g)]
        if (second_order) then
          call linepot16_lap3ddlpnn_edge_weights_r64(nt,txc(:,:nt), &
               work%edge,work%local_deriv,rot,alpha,ref%tgl,ref%dgl,lambda, &
               rfc,troot,correction,w1,w3,w5,w7,la,mu,gradomega,hessomega,info)
          if (info/=0) return
        else if (dlpn) then
          call linepot16_lap3ddlpn_edge_weights_r64(nt,txc(:,:nt), &
               work%edge,work%deriv,rot,alpha,ref%tgl,lambda, &
               swap,troot,correction,w1,w3,w5,gradomega,ssq_id,ssq_weights,ssq_linear,info)
          if (info/=0) return
        end if
        txt=alpha*matmul(rot,txc(:,:nt)-spread(origin,2,nt))

        nrow=nout*int(nt)
        if (helm_dlpn.or.sto_slp) nrow=4*int(nt)
        if (sto_dlp) nrow=6*int(nt)
        if (traction) nrow=9*int(nt)
        allocate(moments(merge(6*int(nt),merge(nrow,int(nt),dlpn),second_order),n,4),rows(nrow,n),stat=info)
        if (info/=0) return

        if (need_f0.and..not.(dlpn.or.dlpnn)) then
          allocate(f0_weights(nbd,3,nt),stat=info)
          if (info/=0) return
          f0_weights=0
          if (sto_dlp.or.traction) then
            allocate(root_ell(g,3,nt),root_edge(6,3,nt),stat=info)
            if (info/=0) return
          end if
          if (sto_dlpn) then
            allocate(root_de(g,3,nt),root_f(3,3,3,nt),root_fp(3,3,3,nt),stat=info)
            if (info/=0) return
          end if
          do j=1,nt
            do e=1,3
              if (.not.swap(e,j)) cycle
              h=(e-1)*g
              w3(:,e,j)=w1(:,e,j)
              z=troot(e,j)
              rz=0
              tz=0
              moment=0
              do k=1,g
                r=work%local_edge(:,h+k)-txt(:,j)
                r2=sum(r*r)
                delta=z-ref%tgl(k)
                q=real(delta,r64)**2+aimag(z)**2
                ell(k)=lambda(k)*conjg(delta)/q
                rz=rz+ell(k)*r
                tz=tz+ell(k)*work%local_deriv(:,h+k)
                moment=moment+ell(k)*(r2/q)
              end do
              scale=1/sum(ell)
              ell=ell*scale
              rz=rz*scale
              tz=tz*scale
              hz=moment*scale
              moment=correction(1,e,j)/(hz*sqrt(hz))
              projection=rz*(sum(rz*tz)*moment/aimag(z))

              do component=1,3
                f0_weights(h+1:h+g,component,j)=aimag(ell*projection(component))
              end do
              if (sto_dlp.or.traction) then
                rz=matmul(rz,rot)/alpha
                tz=matmul(tz,rot)/alpha
                moment=moment*alpha**3/aimag(z)
                projection=[rz(2)*tz(3)-rz(3)*tz(2),rz(3)*tz(1)-rz(1)*tz(3),rz(1)*tz(2)-rz(2)*tz(1)]*moment
                if (sto_dlp) then
                  root_edge(:,e,j)=[rz(1)*projection(1),0.5_r64*(rz(1)*projection(2)+rz(2)*projection(1)), &
                       0.5_r64*(rz(1)*projection(3)+rz(3)*projection(1)),rz(2)*projection(2), &
                       0.5_r64*(rz(2)*projection(3)+rz(3)*projection(2)),rz(3)*projection(3)]
                else
                  root_edge(:,e,j)=sum(rz*work%tnxbuf(:,j))*[projection,-moment*rz]
                end if
                root_ell(:,e,j)=ell
              end if
              if (sto_dlpn) then
                an=work%tnxbuf(:,j)
                iz=1/(z-ref%tgl)
                k=maxloc(abs(ell),dim=1)
                de=ell*(sum(ell*iz)-iz)
                de(k)=0
                de(k)=-sum(de)
                rzp=matmul(work%edge(:,:g,e)-spread(work%edge(:,k,e),2,g),de)
                tzp=matmul(work%deriv(:,:g,e)-spread(work%deriv(:,k,e),2,g),de)
                hz=0
                hp=0
                do k=1,g
                  r=work%edge(:,k,e)-txc(:,j)
                  delta=z-ref%tgl(k)
                  q=sum(r*r)/(real(delta,r64)**2+aimag(z)**2)
                  hz=hz+ell(k)*q
                  hp=hp+de(k)*q
                end do
                cz=[rz(2)*tz(3)-rz(3)*tz(2),rz(3)*tz(1)-rz(1)*tz(3),rz(1)*tz(2)-rz(2)*tz(1)]
                cp=[rzp(2)*tz(3)-rzp(3)*tz(2),rzp(3)*tz(1)-rzp(1)*tz(3),rzp(1)*tz(2)-rzp(2)*tz(1)] &
                  +[rz(2)*tzp(3)-rz(3)*tzp(2),rz(3)*tzp(1)-rz(1)*tzp(3),rz(1)*tzp(2)-rz(2)*tzp(1)]
                raz=sum(rz*an)
                moment=correction(1,e,j)/(hz*sqrt(hz)*aimag(z))
                m5=-6/(hz*hz*sqrt(hz)*aimag(z))
                eta_z=correction(1,e,j)/cmplx(0,2*aimag(z),r64)
                projection=m5*((((correction(2,e,j)-aimag(eta_z)/aimag(z))-2.5_r64*eta_z*hp/hz)*raz+eta_z*sum(rzp*an))*rz &
                     +eta_z*raz*rzp)
                do b=1,3
                  ip=mod(b,3)+1
                  im=mod(b+1,3)+1
                  root_f(:,b,e,j)=projection*cz(b)+m5*eta_z*raz*cp(b)*rz &
                       +moment*((an(ip)*tz(im)-an(im)*tz(ip))*rz-an(b)*cz)
                  root_f(ip,b,e,j)=root_f(ip,b,e,j)+moment*raz*tz(im)
                  root_f(im,b,e,j)=root_f(im,b,e,j)-moment*raz*tz(ip)
                  root_f(b,b,e,j)=root_f(b,b,e,j)-moment*sum(an*cz)
                  root_fp(:,b,e,j)=m5*eta_z*raz*cz(b)*rz
                end do
                root_de(:,e,j)=de
              end if
            end do
          end do
        end if
        if (dlpnn) then
          call qa16_lap3ddlpnn_edge_translate_r64(nt,txt,3*gl,work%edge_basis,la,mu, &
               omega,gradomega,hessomega,moments)
        else if (helm_dlpn) then
          call qa16_lap3ddlpn_edge_translate_r64(nt,txt,3*gl,work%local_edge,work%local_deriv, &
               work%edge_basis,reshape(w1,[nbd,int(nt)]),reshape(w3,[nbd,int(nt)]), &
               reshape(w5,[nbd,int(nt)]),omega,matmul(rot,gradomega)/alpha,moments(:3*nt,:,:), &
               ssq_id=ssq_id,ssq_weights=ssq_weights,ssq_linear=ssq_linear,scalar_moments=moments(3*nt+1:,:,:))
        else if (dlpn) then
          call qa16_lap3ddlpn_edge_translate_r64(nt,txt,3*gl,work%local_edge,work%local_deriv, &
               work%edge_basis,reshape(w1,[nbd,int(nt)]),reshape(w3,[nbd,int(nt)]), &
               reshape(w5,[nbd,int(nt)]),omega,matmul(rot,gradomega)/alpha,moments, &
               ssq_id=ssq_id,ssq_weights=ssq_weights,ssq_linear=ssq_linear)
        else if (slp.or.sto_slp) then
          allocate(chi(nt,n,4),stat=info)
          if (info/=0) return
          call qa16_lap3dslp_edge_translate_r64(nt,txt,3*gl,work%local_edge,work%local_deriv, &
               work%edge_basis,work%edge_values,reshape(w1,[nbd,int(nt)]),reshape(w3,[nbd,int(nt)]), &
               omega,moments,chi,f0_weights)
        else
          call qa16_lap3ddlp_edge_translate_r64(nt,txt,3*gl,work%local_edge,work%local_deriv,work%edge_basis, &
               reshape(w1,[nbd,int(nt)]),reshape(w3,[nbd,int(nt)]),omega,moments,f0_weights)
        end if

        factor=-1._r64/(4*pi)
        if (sto_dlp.or.traction) then
          nb=int(nt)
          allocate(fields(nb,n,4),knodal(nb,n,4),wk(merge(nrow,3*nb,sto_dlp),3*n),stat=info)
          if (info/=0) return
          call dgemm('N','N',nb,4*n,4*n,1._r64,moments,nb,work%fit_map,4*n,0._r64,fields,nb)
          do i=1,4
            call dgemm('N','N',nb,n,n,1._r64,fields(1,1,i),nb,ref%koorn_u,n,0._r64,knodal(1,1,i),nb)
          end do
          deallocate(fields)
          packed(1:nrow,1:n)=>work%modal_rows
        end if
        if (sto_slpn) then
          allocate(edge_op(3*nb,2*g),stat=info)
          if (info/=0) return
          do k=1,n
            idx=3*k-3
            do j=1,nt
              row=3*int(j)-3
              q=dot_product(work%tnxbuf(:,j),sx(:,k)-txc(:,j))
              sc=q*knodal(j,k,1)
              pv=q*knodal(j,k,2:4)
              wk(row+1:row+3,idx+1)=[sc,pv(3),-pv(2)]
              wk(row+1:row+3,idx+2)=[-pv(3),sc,pv(1)]
              wk(row+1:row+3,idx+3)=[pv(2),-pv(1),sc]
            end do
          end do
          call dgemm('N','N',3*nb,3*n,3*n,1._r64,wk,3*nb,maue_w,3*n,0._r64,packed,3*nb)
        else if (sto_dlpn) then
          allocate(edge_op(3*nb,2*g),hgrad(3*nb,n),stat=info)
          if (info/=0) return
          do k=1,n
            idx=3*k-3
            do j=1,nt
              row=3*int(j)-3
              sc=knodal(j,k,1)
              pv=knodal(j,k,2:4)
              wk(row+1:row+3,idx+1)=[sc,pv(3),-pv(2)]
              wk(row+1:row+3,idx+2)=[-pv(3),sc,pv(1)]
              wk(row+1:row+3,idx+3)=[pv(2),-pv(1),sc]
            end do
          end do
          call dgemm('N','N',3*nb,n,3*n,1._r64,wk,3*nb,dgrad,3*n,0._r64,hgrad,3*nb)
          allocate(wg(3*nb,3*n),stat=info)
          if (info/=0) return
          do k=1,n
            idx=3*k-3
            source_normal=normal(:,k)
            do j=1,nt
              row=3*int(j)-3
              av=work%tnxbuf(:,j)
              hmat=wk(row+1:row+3,idx+1:idx+3)
              kn=matmul(hmat,source_normal)
              ka=2*matmul(hmat,av)
              dan=4*dot_product(av,source_normal)
              kaa=dot_product(av,kn)
              do b=1,3
                wg(row+1:row+3,idx+b)=kn*(av(b)-dan*source_normal(b))+ka*source_normal(b)
                wg(row+b,idx+b)=wg(row+b,idx+b)+kaa
              end do
              wk(row+1:row+3,idx+1:idx+3)=2*dot_product(av,sx(:,k)-txc(:,j))*hmat
            end do
          end do
          call dgemm('N','N',3*nb,3*n,3*n,1._r64,wk,3*nb,maue_w,3*n,0._r64,packed,3*nb)
          call dgemm('N','N',3*nb,3*n,3*n,1._r64,wg,3*nb,maue_g,3*n,1._r64,packed,3*nb)
          do col=1,n
            do j=1,nt
              av=work%tnxbuf(:,j)
              vector=hgrad(3*j-2:3*j,col)
              q=dot_product(av,vector)
              do b=1,3
                row=3*((b-1)*nb+int(j)-1)
                packed(row+1:row+3,col)=packed(row+1:row+3,col)-av(b)*vector
                packed(row+b,col)=packed(row+b,col)-q
              end do
            end do
          end do
          deallocate(wg,hgrad)
        else if (sto_dlp) then
          allocate(edge_op(nrow,g),stat=info)
          if (info/=0) return
          do k=1,n
            do j=1,nt
              row=6*(int(j)-1)
              d=sx(:,k)-txc(:,j)
              sc=knodal(j,k,1)
              pv=knodal(j,k,2:4)
              hmat(:,1)=[sc,pv(3),-pv(2)]
              hmat(:,2)=[-pv(3),sc,pv(1)]
              hmat(:,3)=[pv(2),-pv(1),sc]
              do b=1,3
                idx=3*(k-1)+b
                vector=hmat(:,b)
                wk(row+1,idx)=vector(1)*d(1)
                wk(row+2,idx)=0.5_r64*(vector(1)*d(2)+vector(2)*d(1))
                wk(row+3,idx)=0.5_r64*(vector(1)*d(3)+vector(3)*d(1))
                wk(row+4,idx)=vector(2)*d(2)
                wk(row+5,idx)=0.5_r64*(vector(2)*d(3)+vector(3)*d(2))
                wk(row+6,idx)=vector(3)*d(3)
              end do
            end do
          end do
          call dgemm('N','N',nrow,n,3*n,1._r64,wk,nrow,sto_grad,3*n,0._r64,packed,nrow)
        end if

        if (sto_dlp.or.traction) then
          deallocate(wk)
          do e=1,3
            h=(e-1)*g
            if (sto_dlp) then
              do j=1,nt
                row=6*(int(j)-1)
                do k=1,g
                  r=work%edge(:,k,e)-txc(:,j)
                  d=work%deriv(:,k,e)
                  cross=[r(2)*d(3)-r(3)*d(2),r(3)*d(1)-r(1)*d(3),r(1)*d(2)-r(2)*d(1)]
                  cross=cross*(w3(k,e,j)/norm2(r)**3)
                  edge_op(row+1,k)=r(1)*cross(1)
                  edge_op(row+2,k)=0.5_r64*(r(1)*cross(2)+r(2)*cross(1))
                  edge_op(row+3,k)=0.5_r64*(r(1)*cross(3)+r(3)*cross(1))
                  edge_op(row+4,k)=r(2)*cross(2)
                  edge_op(row+5,k)=0.5_r64*(r(2)*cross(3)+r(3)*cross(2))
                  edge_op(row+6,k)=r(3)*cross(3)
                end do
                if (.not.swap(e,j)) cycle
                do k=1,g
                  edge_op(row+1:row+6,k)=edge_op(row+1:row+6,k)+aimag(root_ell(k,e,j)*root_edge(:,e,j))
                end do
              end do
              call dgemm('N','N',nrow,n,g,1._r64,edge_op,nrow,sto_edge(h+1,1),ntrace,1._r64,packed,nrow)
            else if (sto_dlpn) then
              allocate(edge_f(3*nb,g,3),stat=info)
              if (info/=0) return
              do k=1,g
                edge_col=2*(k-1)
                d=work%deriv(:,k,e)
                do j=1,nt
                  row=3*(int(j)-1)
                  an=work%tnxbuf(:,j)
                  r=work%edge(:,k,e)-txc(:,j)
                  r2=sum(r*r)
                  s3=merge(w1(k,e,j),w3_edge(k,e,j),swap(e,j))/(r2*sqrt(r2))
                  s5=-6*merge(w1(k,e,j),w5(k,e,j),swap(e,j))/(r2*r2*sqrt(r2))
                  ra=dot_product(r,an)
                  rxd=[r(2)*d(3)-r(3)*d(2),r(3)*d(1)-r(1)*d(3),r(1)*d(2)-r(2)*d(1)]
                  q=dot_product(an,rxd)
                  do b=1,3
                    ip=mod(b,3)+1
                    im=mod(b+1,3)+1
                    vector=(s3*(an(ip)*d(im)-an(im)*d(ip))+s5*ra*rxd(b))*r-s3*an(b)*rxd
                    vector(ip)=vector(ip)+s3*ra*d(im)
                    vector(im)=vector(im)-s3*ra*d(ip)
                    vector(b)=vector(b)-s3*q
                    if (swap(e,j)) vector=vector+aimag(root_ell(k,e,j)*root_f(:,b,e,j)+root_de(k,e,j)*root_fp(:,b,e,j))
                    edge_f(row+1:row+3,k,b)=vector
                  end do
                  factor=2*ra*s3
                  edge_op(row+1:row+3,edge_col+1)=factor*rxd
                  edge_op(row+1:row+3,edge_col+2)=-factor*r
                  if (.not.swap(e,j)) cycle
                  edge_op(row+1:row+3,edge_col+1)=edge_op(row+1:row+3,edge_col+1)+2*aimag(root_ell(k,e,j)*root_edge(1:3,e,j))
                  edge_op(row+1:row+3,edge_col+2)=edge_op(row+1:row+3,edge_col+2)+2*aimag(root_ell(k,e,j)*root_edge(4:6,e,j))
                end do
              end do
              do b=1,3
                call dgemm('N','N',3*nb,n,g,1._r64,edge_f(1,1,b),3*nb,dedge(h+1,1),ntrace,1._r64, &
                     work%modal_rows(3*nb*(b-1)+1,1),nrow)
              end do
              call dgemm('N','N',3*nb,3*n,2*g,1._r64,edge_op,3*nb,modal_val(2*h+1,1),2*ntrace,1._r64,packed,3*nb)
              deallocate(edge_f)
            else
              do k=1,g
                edge_col=2*(k-1)
                d=work%deriv(:,k,e)
                do j=1,nt
                  row=3*(int(j)-1)
                  r=work%edge(:,k,e)-txc(:,j)
                  factor=w3(k,e,j)*dot_product(r,work%tnxbuf(:,j))/norm2(r)**3
                  cross=[r(2)*d(3)-r(3)*d(2),r(3)*d(1)-r(1)*d(3),r(1)*d(2)-r(2)*d(1)]
                  edge_op(row+1:row+3,edge_col+1)=factor*cross
                  edge_op(row+1:row+3,edge_col+2)=-factor*r
                  if (.not.swap(e,j)) cycle
                  edge_op(row+1:row+3,edge_col+1)=edge_op(row+1:row+3,edge_col+1)+aimag(root_ell(k,e,j)*root_edge(1:3,e,j))
                  edge_op(row+1:row+3,edge_col+2)=edge_op(row+1:row+3,edge_col+2)+aimag(root_ell(k,e,j)*root_edge(4:6,e,j))
                end do
              end do
              call dgemm('N','N',3*nb,3*n,2*g,1._r64,edge_op,3*nb,sto_edge(2*h+1,1),2*ntrace,1._r64,packed,3*nb)
            end if
          end do
          if (allocated(root_ell)) deallocate(root_ell,root_edge)
          if (allocated(root_f)) deallocate(root_de,root_f,root_fp)
          deallocate(edge_op)
        else if (dlpn.or.dlpnn) then
          factor=-orientation*alpha/(4*pi)
          if (dlpnn) factor=-orientation*alpha**2/(4*pi)
          call dgemm('N','N',nrow,n,4*n,factor,moments,nrow,work%fit_map,4*n, &
                     0._r64,work%modal_rows,nrow)
        else if (slp.or.sto_slp) then
          nb=int(nt)
          row=nrow-nb+1
          factor=1._r64/(4*pi*alpha)
          call dgemm('N','N',nb,n,4*n,factor,chi,nb,work%fit_map,4*n, &
                     0._r64,work%modal_rows(row,1),nrow)
          call dgemm('N','N',nb,n,4*n,factor,moments,nb,work%fit_map(1,n+1),4*n, &
                     1._r64,work%modal_rows(row,1),nrow)
        end if
        if (slpn.or.sto_slp) then
          factor=1._r64/(4*pi)
          nb=int(nt)
          wp(1:nb,1:n,1:2)=>work%slpn_work(:,:,1:2)
          p7(1:nb,1:n,1:7)=>work%slpn_work(:,:,3:9)
          modal(1:nb,1:nrow/nb,1:n)=>work%modal_rows

          wp(:,:,1)=moments(:,:,1)-moments(:,:,2)
          wp(:,:,2)=moments(:,:,1)+moments(:,:,2)
          call dgemm('N','N',nb,n,n,factor,wp(:,:,1),nb,cm(:,:,1),n,0._r64,p7(:,:,1),nb)
          call dgemm('N','N',nb,n,n,factor,wp(:,:,2),nb,cm(:,:,2),n,0._r64,p7(:,:,2),nb)
          wp(:,:,1)=moments(:,:,3)+moments(:,:,4)
          call dgemm('N','N',nb,n,n,factor,wp(:,:,1),nb,cm(:,:,3),n,0._r64,p7(:,:,3),nb)

          wp(:,:,1)=moments(:,:,2)+moments(:,:,4)
          wp(:,:,2)=moments(:,:,2)-moments(:,:,4)
          call dgemm('N','N',nb,n,n,-0.5_r64*factor,wp(:,:,1),nb,cm(:,:,4),n,0._r64,p7(:,:,4),nb)
          call dgemm('N','N',nb,n,n,-0.5_r64*factor,wp(:,:,2),nb,cm(:,:,5),n,0._r64,p7(:,:,5),nb)
          wp(:,:,1)=moments(:,:,1)-moments(:,:,3)
          wp(:,:,2)=moments(:,:,1)+moments(:,:,3)
          call dgemm('N','N',nb,n,n,0.5_r64*factor,wp(:,:,1),nb,cm(:,:,6),n,0._r64,p7(:,:,6),nb)
          call dgemm('N','N',nb,n,n,0.5_r64*factor,wp(:,:,2),nb,cm(:,:,7),n,0._r64,p7(:,:,7),nb)

          do i=1,n
            do j=1,nt
              s45=p7(j,i,4)+p7(j,i,5)
              s67=p7(j,i,6)+p7(j,i,7)
              d45=p7(j,i,4)-p7(j,i,5)
              d67=p7(j,i,6)-p7(j,i,7)
              modal(j,1,i)=p7(j,i,1)-(s45+s67)
              modal(j,2,i)=p7(j,i,2)+(d45+d67)
              modal(j,3,i)=p7(j,i,3)+(d45-d67)
            end do
          end do
        end if

        if (sto_dlpn) then
        else if (slp.or.slpn.or.dlpn.or.dlpnn.or.stokes) then
          packed(1:nrow,1:n)=>work%modal_rows
          if (helm_dlpn) packed(3*nt+1:,:)=packed(3*nt+1:,:)/alpha
          call dgemm('N','N',nrow,72,72,1._r64,packed,nrow,ref%koorn_u_even,72,0._r64,rows,nrow)
          call dgemm('N','N',nrow,64,64,1._r64,packed(:,73:n),nrow,ref%koorn_u_odd,64,0._r64,rows(1,73),nrow)
          if (helm.or.npanel>1.or.dlpnn.or.stokes) then
            do col=1,64
              packed(:,ref%koorn_pair_a(col))=rows(:,col)+rows(:,72+col)
              packed(:,ref%koorn_pair_b(col))=rows(:,col)-rows(:,72+col)
            end do
            do col=65,72
              packed(:,ref%koorn_pair_a(col))=rows(:,col)
            end do
          end if
        else
          call dgemm('N','N',int(nt),nout*n,4*n,factor,moments,int(nt), &
                     work%fit_map,4*n,0._r64,work%modal_rows,int(nt))
          call dgemm('N','N',nrow,n,n,1._r64,work%modal_rows,nrow, &
                     ref%koorn_u,n,0._r64,rows,nrow)
        end if
        if (sto_slpn) then
          do k=1,n
            source_normal=normal(:,k)
            do j=1,nt
              av=work%tnxbuf(:,j)
              sc=knodal(j,k,1)
              pv=knodal(j,k,2:4)
              kn=sc*source_normal+[pv(2)*source_normal(3)-pv(3)*source_normal(2), &
                   pv(3)*source_normal(1)-pv(1)*source_normal(3),pv(1)*source_normal(2)-pv(2)*source_normal(1)]
              ka=sc*av+[pv(2)*av(3)-pv(3)*av(2),pv(3)*av(1)-pv(1)*av(3),pv(1)*av(2)-pv(2)*av(1)]
              dan=2*dot_product(av,source_normal)
              kaa=dot_product(av,kn)
              do b=1,3
                row=3*((b-1)*nb+int(j)-1)
                vector=kn*(av(b)-dan*source_normal(b))+ka*source_normal(b)
                vector(b)=vector(b)+kaa
                packed(row+1:row+3,k)=packed(row+1:row+3,k)+vector
              end do
            end do
          end do
        else if (sto_dlp) then
          do col=1,n
            do j=1,nt
              row=6*(int(j)-1)
              packed(row+1,col)=packed(row+1,col)+knodal(j,col,1)
              packed(row+4,col)=packed(row+4,col)+knodal(j,col,1)
              packed(row+6,col)=packed(row+6,col)+knodal(j,col,1)
            end do
          end do
        end if
        if (sto_dlp.or.traction) deallocate(knodal)
        deallocate(moments)
        if (allocated(chi)) deallocate(chi)
        if (allocated(f0_weights)) deallocate(f0_weights)

        if (helm_dlpn) then
          nrow=nout*int(nt)
          zrows(1:nrow,1:n)=>work%helm_rows
          call lp16_helm3ddlpn_split_r64(nt,txc(:,:nt),sx,snx,sw,zk,rot,packed,zrows)
        else if (helm.and.slpn) then
          zrows(1:nrow,1:n)=>work%helm_rows
          call lp16_helm3dslpn_split_r64(nt,txc(:,:nt),sx,sw,zk,rot,packed,zrows)
        else if (helm.and.slp) then
          zrows(1:nrow,1:n)=>work%helm_rows
          call lp16_helm3dsdlp_closepanel_r64(nt,txc(:,:nt),sx,snx,sw,zk,alaps=packed,as=zrows)
        else if (helm) then
          if (orientation<0) rows=-rows
          zrows(1:nrow,1:n)=>work%helm_rows
          call lp16_helm3dsdlp_closepanel_r64(nt,txc(:,:nt),sx,snx,sw,zk,alapd=rows,ad=zrows)
        end if

        if (helm) then
          if (npanel>1) then
            rows(:nrow,:)=real(zrows,r64)
            call dgemm('N','N',nrow,n,n,1._r64,rows,size(rows,1),work%har_P,n, &
                       0._r64,work%modal_rows,size(work%modal_rows,1))
            rows(:nrow,:)=aimag(zrows)
            call dgemm('N','N',nrow,n,n,1._r64,rows,size(rows,1),work%har_P,n, &
                       0._r64,work%modal_rows(nrow+1,1),size(work%modal_rows,1))
          end if
        else if (sto_dlp.or.traction.or.dlpnn.or.((slp.or.slpn.or.dlpn).and.npanel>1)) then
          if (npanel>1) then
            call dgemm('N','N',nrow,n,n,1._r64,packed,nrow,work%har_P,n,0._r64,rows,nrow)
          else
            rows=packed
          end if
        else if (npanel>1.and..not.sto_slp) then
          call dgemm('N','N',nrow,n,n,1._r64,rows,nrow,work%har_P,n, &
                     0._r64,work%modal_rows,size(work%modal_rows,1))
          rows=work%modal_rows(:nrow,:)
        end if
        if (sto_slp) then
          if (npanel>1) then
            allocate(fields(3,3*nb,n),stat=info)
            if (info/=0) return
          end if
          do col=1,n
            do j=1,nt
              vector=matmul(packed(j:j+2*nt:nt,col),rot)
              d=sx(:,col)-txc(:,j)
              do b=1,3
                physical(:,b)=vector*d(b)
                physical(b,b)=physical(b,b)+packed(3*nt+j,col)
              end do
              if (npanel>1) then
                fields(:,3*j-2:3*j,col)=0.5_r64*physical
              else
                id=3*(work%ids(first+j-1)-1)
                A(id+1:id+3,3*col-2:3*col)=0.5_r64*physical
              end if
            end do
          end do
          if (npanel>1) then
            sto_map(1:3,1:3*nb,1:n)=>work%modal_rows
            call dgemm('N','N',9*nb,n,n,1._r64,fields,9*nb,work%har_P,n,0._r64,sto_map,9*nb)
            do col=1,n
              do j=1,nt
                id=3*(work%ids(first+j-1)-1)
                A(id+1:id+3,3*col-2:3*col)=A(id+1:id+3,3*col-2:3*col)+sto_map(:,3*j-2:3*j,col)
              end do
            end do
            deallocate(fields)
          end if
        else if (traction) then
          factor=1._r64/(4*pi)
          if (sto_dlpn) factor=factor*orientation
          do col=1,n
            do j=1,nt
              id=3*(work%ids(first+j-1)-1)
              do b=1,3
                row=3*((b-1)*nb+int(j)-1)
                physical(:,b)=factor*rows(row+1:row+3,col)
              end do
              if (npanel>1) physical=physical+A(id+1:id+3,3*col-2:3*col)
              A(id+1:id+3,3*col-2:3*col)=physical
            end do
          end do
        else if (sto_dlp) then
          factor=-orientation/(4*pi)
          do col=1,n
            do j=1,nt
              id=3*(work%ids(first+j-1)-1)
              row=6*(int(j)-1)
              values=factor*rows(row+1:row+6,col)
              physical(:,1)=values([1,2,3])
              physical(:,2)=values([2,4,5])
              physical(:,3)=values([3,5,6])
              if (npanel>1) physical=physical+A(id+1:id+3,3*col-2:3*col)
              A(id+1:id+3,3*col-2:3*col)=physical
            end do
          end do
        else if (helm.and.(slpn.or.dlpn)) then
          do col=1,n
            do j=1,nt
              id=3*(work%ids(first+j-1)-1)
              row=3*(int(j)-1)
              if (npanel>1) then
                zA(id+1:id+3,col)=zA(id+1:id+3,col)+cmplx(work%modal_rows(row+1:row+3,col), &
                     work%modal_rows(nrow+row+1:nrow+row+3,col),r64)
              else
                zA(id+1:id+3,col)=zrows(row+1:row+3,col)
              end if
            end do
          end do
        else if (helm) then
          do col=1,n
            do j=1,nt
              id=work%ids(first+j-1)
              if (npanel>1) then
                zA(id,col)=zA(id,col)+cmplx(work%modal_rows(j,col),work%modal_rows(nrow+j,col),r64)
              else
                zA(id,col)=zrows(j,col)
              end if
            end do
          end do
        else if (dlpnn) then
          do col=1,n
            do j=1,nt
              id=6*(work%ids(first+j-1)-1)
              do l=1,6
                local(hrow(l),hcol(l))=rows((l-1)*nt+j,col)
                local(hcol(l),hrow(l))=local(hrow(l),hcol(l))
              end do
              physical=matmul(transpose(rot),matmul(local,rot))
              do l=1,6
                values(l)=physical(hrow(l),hcol(l))
              end do
              if (npanel>1) then
                A(id+1:id+6,col)=A(id+1:id+6,col)+values
              else
                A(id+1:id+6,col)=values
              end if
            end do
          end do
        else if (slp.and.npanel==1) then
          do col=1,64
            do j=1,nt
              id=work%ids(first+j-1)
              A(id,ref%koorn_pair_a(col))=rows(j,col)+rows(j,72+col)
              A(id,ref%koorn_pair_b(col))=rows(j,col)-rows(j,72+col)
            end do
          end do
          do col=65,72
            do j=1,nt
              id=work%ids(first+j-1)
              A(id,ref%koorn_pair_a(col))=rows(j,col)
            end do
          end do
        else if (slp) then
          do col=1,n
            do j=1,nt
              id=work%ids(first+j-1)
              A(id,col)=A(id,col)+rows(j,col)
            end do
          end do
        else if ((slpn.or.dlpn).and.npanel==1) then
          do col=1,64
            col_a=ref%koorn_pair_a(col)
            col_b=ref%koorn_pair_b(col)
            do j=1,nt
              id=3*(work%ids(first+j-1)-1)
              even=[rows(j,col),rows(nt+j,col),rows(2*nt+j,col)]
              odd=[rows(j,72+col),rows(nt+j,72+col),rows(2*nt+j,72+col)]
              A(id+1:id+3,col_a)=matmul(even+odd,rot)
              A(id+1:id+3,col_b)=matmul(even-odd,rot)
            end do
          end do
          do col=65,72
            col_a=ref%koorn_pair_a(col)
            do j=1,nt
              id=3*(work%ids(first+j-1)-1)
              even=[rows(j,col),rows(nt+j,col),rows(2*nt+j,col)]
              A(id+1:id+3,col_a)=matmul(even,rot)
            end do
          end do
        else if (slpn.or.dlpn) then
          do col=1,n
            do j=1,nt
              id=3*(work%ids(first+j-1)-1)
              vector=matmul(rows(j:nrow:nt,col),rot)
              A(id+1:id+3,col)=vector+A(id+1:id+3,col)
            end do
          end do
        else
          do col=1,n
            do j=1,nt
              id=work%ids(first+j-1)
              if (npanel>1) then
                A(id,col)=A(id,col)+orientation*rows(j,col)
              else
                A(id,col)=orientation*rows(j,col)
              end if
            end do
          end do
        end if

        deallocate(rows,rfc,troot,swap,w1,w3,w5,weff1,weff3,weff5,omega,txt)
        if (allocated(correction)) deallocate(correction)
        if (second_order) then
          deallocate(w7,weff7,la,mu,gradomega,hessomega)
        else if (dlpn) then
          deallocate(gradomega,ssq_id,ssq_weights,ssq_linear)
        end if
      end do

    end associate
    end do panels
#endif
  end subroutine rrq16_matrix_r64

end module rrq16_mod
