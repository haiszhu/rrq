module rrq16_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use patchgeom, only: cuts=>pg_cuts
  implicit none
  private
  public :: rrq16_reference_r64, nearest_cut

  integer, parameter, public :: RRQ16_LAP3DDLP = 1, RRQ16_LAP3DSLPN = 2, RRQ16_LAP3DSLP = 3, RRQ16_LAP3DDLPN = 4
  integer, parameter, public :: RRQ16_LAP3DDLPNN = 5, RRQ16_HELM3DDLP = 6, RRQ16_HELM3DSLP = 7
  integer, parameter, public :: RRQ16_HELM3DSLPN = 8, RRQ16_HELM3DDLPN = 9
  integer, parameter, public :: RRQ16_STO3DDLP = 10, RRQ16_STO3DSLP = 11, RRQ16_STO3DSLPN = 12
  integer, parameter, public :: RRQ16_STO3DDLPN = 13

  integer(int64), parameter :: degree=15, nv=136, gl=16
  integer(int64), parameter :: segments(4)=[1,4,8,16], ne=gl*sum(segments)
  integer(int64), parameter :: gl24=24
  integer(int64), parameter :: har_degree=20, n20=(har_degree+1)*(har_degree+2)/2
  integer, parameter :: maxpair=1126

  type, public :: rrq16_reference
    real(r64) :: uv(2,nv), vr_w(nv)
    integer(int64) :: mid(0:6), levels(0:4), offsets(45), types(44)
    real(r64), allocatable :: mid_p(:,:), mid_w(:)
    real(r64) :: half(gl24,gl)
    integer(c_int) :: neven(0:6), nodd(0:6), pair_a(maxpair,0:5), pair_b(maxpair,0:5)
    real(r64), allocatable :: mid_p_even(:,:,:), mid_p_odd(:,:,:)
    integer(int64) :: nq(4)
    real(r64) :: tgl(gl), wgl(gl), dgl(gl,gl), legmat(gl,gl)
    real(r64) :: corners(3,nv), edge_mid(3,nv), edge_p(3*gl,nv), edge_dp(3*gl,nv)
    real(r64) :: wparam(ne), refine(ne,gl)
    real(r64) :: transform_hi(gl,gl), transform_lo(gl,gl)
    real(r64) :: koorn_u(nv,nv), koorn_v(nv,nv)
    real(r64) :: koorn_u_even(72,72), koorn_u_odd(64,64)
    integer :: koorn_order(nv), koorn_pair_a(72), koorn_pair_b(72)
    real(r64) :: refxy(2,nv), zref_inv(nv,nv), dxi(nv,nv), deta(nv,nv), poly2(nv,6)
    real(r64) :: tgl24(gl24), wgl24(gl24), legmat24(gl24,gl24)
    integer :: cycle_vertex(3,3), cycle_vr(nv,3)
    real(r64) :: cycle_jac(2,2,3), child_uv(2,3,2*size(cuts)), child_jac(2,2,2*size(cuts))
    real(r64), allocatable :: transfer(:,:,:)
  end type rrq16_reference

contains

  subroutine rrq16_reference_r64(ref, info)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
    use lq_kernel_mod, only: bary_rows_r64
    use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
    use lp_vr_reference_mod, only: lp_vr_reference_r64
    use patchgeom, only: pg16_nodes_autogen
    type(rrq16_reference), intent(out) :: ref
    integer, intent(out) :: info

    real(r64), parameter :: vertex(2,3)=reshape([0,0,1,0,0,1],[2,3])
    integer, parameter :: rows=3+3*gl
    integer(int64), parameter :: n1=171, n5=210
    integer, parameter :: g=int(gl24), n=int(nv), m=int(n20)
    external :: dgemm

    real(r64) :: bary(gl), u(nv,nv), v(nv,nv)
    real(r64) :: uv(2), pols(nv,rows), maps(rows,nv), t(ne), bt(gl,ne)
    integer(int64) :: npols,a,i,j,k,s
    integer :: e,first,l

    real(r64), allocatable :: tri(:,:,:), mid_uv(:,:), basis(:,:)
    real(r64) :: wt(n1), w5(n5), u01(gl), w01(gl), side, fac, z(2)
    integer :: ncell, ntri, parent, q, ic, jc, ix(64), iy(64), count_cell(0:7,0:7)
    integer, parameter :: l4_keep(39)=[1,2,3,4,7,8,9,10,11,13,14,16,17,27,32,33,34,35,37,40, &
         41,42,43,44,46,47,48,49,50,52,53,55,58,59,60,61,62,63,64]
    real(r64) :: tri2(2,n1,4)
    integer(int64) :: row, region, nlevel
    integer :: lev, nn, offset, ii, jj, kpair, i1, i2, j1, j2, mirror(2220)
    real(r64) :: xy(2,2220), same, swapped

    integer :: branch,r
    real(r64) :: d24(g,g), bary24(g)
    real(r64) :: mapped(2,m), cut
    real(r64), allocatable :: u20(:,:),v20(:,:)

    integer :: parity, order, mode, col, ia, ib

    call get_vioreanu_nodes(degree,nv,ref%uv)
    call get_vioreanu_wts(degree,nv,ref%vr_w)
    call simplex_precomp_r64(gl,degree,nv,ref%tgl,ref%wgl,ref%dgl,bary,ref%legmat,u,v)
    ref%koorn_u=u
    ref%koorn_v=v
    allocate(u20(m,m),v20(m,m),ref%transfer(n,n,2*size(cuts)),stat=info)
    if (info/=0) return
    call simplex_precomp_r64(gl24,har_degree,n20,ref%tgl24,ref%wgl24,d24,bary24,ref%legmat24,u20,v20)

    ref%mid=[0,171,939,3159,9394,9604,11332]
    ref%levels=[0,1,4,14,44]
    allocate(ref%mid_p(ref%mid(6),nv),ref%mid_w(ref%mid(6)), &
             tri(2,n1,64),mid_uv(2,ref%mid(6)),stat=info)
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
      if (l==2) then
        count_cell=0
        call pg16_nodes_autogen(int(gl),u01,w01,mid_uv(1,row+1),ref%mid_w(row+1))
        ref%mid_w(row+1:row+3*gl*gl)=ref%mid_w(row+1:row+3*gl*gl)*fac
        do q=1,3
          row=row+gl*gl
          region=region+1
          ref%types(region)=1
          ref%offsets(region+1)=row
        end do
      end if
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

    end do

    call get_vioreanu_nodes(19_int64,n5,xy)
    call get_vioreanu_wts(19_int64,n5,w5)
    do ii=1,int(n5)
      jj=minloc((xy(1,:n5)-xy(2,ii))**2+(xy(2,:n5)-xy(1,ii))**2,dim=1)
      mid_uv(:,ref%mid(4)+ii)=(xy(:,ii)+xy(2:1:-1,jj))/2
      ref%mid_w(ref%mid(4)+ii)=(w5(ii)+w5(jj))/2
    end do
    call pg16_nodes_autogen(g,(ref%tgl24+1)/2,ref%wgl24/2,mid_uv(1,ref%mid(5)+1),ref%mid_w(ref%mid(5)+1))
    call bary_rows_r64(gl,ref%tgl,bary,gl24,ref%tgl24,bt)
    ref%half=transpose(bt(:,:g))

    do l=1,6
      a=ref%mid(l-1)
      nlevel=ref%mid(l)-a
      allocate(basis(nlevel,nv),stat=info)
      if (info/=0) return
      call koorn_pols_batch_r64(nlevel,mid_uv(:,a+1:ref%mid(l)),degree,nv,basis)
      call dgemm('N','N',int(nlevel),int(nv),int(nv),1._r64,basis,int(nlevel),u,int(nv), &
                 0._r64,ref%mid_p(a+1,1),size(ref%mid_p,1))
      deallocate(basis)
    end do

    allocate(ref%mid_p_even(maxpair,72,5),ref%mid_p_odd(maxpair,64,5),stat=info)
    if (info/=0) return
    info=-1
    ref%neven=0; ref%nodd=0
    do lev=0,5
      if (lev==4) cycle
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
    if (any(ref%neven/=[72,90,392,1126,0,110,0]).or.any(ref%nodd/=[64,81,376,1094,0,100,0])) return

    do lev=1,5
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
      call koorn_pols((vertex(:,mod(e+1,3)+1)+vertex(:,e))/2,degree,npols,pols(:,e))
      ref%edge_mid(e,:)=matmul(pols(:,e),u)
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
    call lp_vr_reference_r64(ref%uv,ref%refxy,ref%zref_inv,ref%dxi,ref%deta,ref%poly2,info)
    if (info/=0) return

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

    do branch=1,2*size(cuts)
      cut=cuts((branch+1)/2)
      ref%child_uv(:,:,branch)=vertex
      ref%child_uv(:,merge(3,1,mod(branch,2)==1),branch)=(1-cut)*vertex(:,3)+cut*vertex(:,1)
      associate(child=>ref%child_uv(:,:,branch),jac=>ref%child_jac(:,:,branch))
        jac(:,1)=child(:,2)-child(:,1)
        jac(:,2)=child(:,3)-child(:,1)
        do i=1,n
          mapped(:,i)=child(:,1)+ref%uv(1,i)*jac(:,1)+ref%uv(2,i)*jac(:,2)
        end do
        call koorn_pols_batch_r64(nv,mapped(:,:n),degree,nv,v)
        call dgemm('N','N',n,n,n,1._r64,v,n,u,n,0._r64,ref%transfer(1,1,branch),n)
      end associate
    end do
    deallocate(u20,v20)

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

  pure integer function nearest_cut(n,uv,tri)
    integer, intent(in) :: n
    real(r64), intent(in) :: uv(2,n), tri(2,3)
    real(r64) :: a(2),b(2),d(2),l(3),gap(size(cuts))
    integer :: i
    a=tri(:,2)-tri(:,1)
    b=tri(:,3)-tri(:,1)
    gap=0.005_r64
    do i=1,n
      d=uv(:,i)-tri(:,1)
      l(2:3)=[d(1)*b(2)-d(2)*b(1),a(1)*d(2)-a(2)*d(1)]/(a(1)*b(2)-a(2)*b(1))
      l(1)=1-l(2)-l(3)
      if (minval(l)>=0) gap=min(gap,abs(l(1)-cuts*(l(1)+l(3))))
    end do
    nearest_cut=maxloc(gap,dim=1)
  end function
end module rrq16_mod
