module rrq8_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use patchgeom, only: pg_cuts
  implicit none
  private
  public :: rrq8_reference_r64

  integer(int64), parameter :: degree=7, nv=36, gl=8
  integer(int64), parameter :: segments(4)=[1,2,3,4], ne=gl*sum(segments)
  integer(int64), parameter :: order(2)=[12,18], nmid=249, nmax=171

  type, public :: rrq8_reference
    real(r64) :: uv(2,nv), vr_w(nv)
    integer(int64) :: mid(0:2)
    real(r64) :: mid_w(nmid)
    real(r64), allocatable :: mid_p(:,:)
    integer(c_int) :: neven(0:2), nodd(0:2), pair_a(nmax,0:2), pair_b(nmax,0:2)
    real(r64), allocatable :: mid_p_even(:,:,:), mid_p_odd(:,:,:)
    real(r64), allocatable :: mid_q_even(:,:,:), mid_q_odd(:,:,:)
    real(r64) :: margin=1.5_r64
    integer(int64) :: nq(4)
    real(r64) :: tgl(gl), wgl(gl), dgl(gl,gl), legmat(gl,gl)
    real(r64) :: wparam(ne), refine(ne,gl)
    real(r64) :: corners(3,nv), edge_mid(3,nv), edge_p(3*gl,nv), edge_dp(3*gl,nv)
    real(r64) :: transform_hi(gl,gl), transform_lo(gl,gl)
    real(r64) :: koorn_u(nv,nv), koorn_v(nv,nv)
    real(r64) :: koorn_u_even(20,20), koorn_u_odd(16,16)
    integer :: koorn_order(nv), koorn_pair_a(20), koorn_pair_b(20)
    real(r64) :: fit_order(56,nv,2)
    integer :: cycle_vertex(3,3), cycle_vr(nv,3)
    real(r64) :: cycle_jac(2,2,3), child_uv(2,3,2*size(pg_cuts)), child_jac(2,2,2*size(pg_cuts))
    real(r64) :: transfer(nv,nv,2*size(pg_cuts))
  end type rrq8_reference

contains

  subroutine rrq8_reference_r64(ref, info)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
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
    real(r64) :: mid_uv(2,nmid), wt(nmid), basis(nmid,nv), refx(3,nv), radius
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

    ref%mid(0)=0
    do l=1,2
      nn=order(l)*(order(l)+1)/2
      a=ref%mid(l-1)
      ref%mid(l)=a+nn
      call get_vioreanu_nodes(order(l)-1,nn,mid_uv(:,a+1:a+nn))
      call get_vioreanu_wts(order(l)-1,nn,wt(a+1:a+nn))
    end do
    allocate(ref%mid_p(nmid,nv))
    call koorn_pols_batch_r64(nmid,mid_uv,degree,nv,basis)
    call dgemm('N','N',int(nmid),n,n,1._r64,basis,int(nmid),u,n,0._r64,ref%mid_p,int(nmid))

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
          same=0.25_r64*(ref%mid_p(i1,j1)+ref%mid_p(i2,j2))
          swapped=0.25_r64*(ref%mid_p(i1,j2)+ref%mid_p(i2,j1))
          ref%mid_p_even(ii,jj,lev)=same+swapped
          if (ii<=ref%nodd(lev).and.jj<=ref%nodd(0)) ref%mid_p_odd(ii,jj,lev)=same-swapped
        end do
        ref%mid_p_even(ref%neven(lev)+1:,jj,lev)=ref%mid_p_even(ref%neven(lev),jj,lev)
      end do
      ref%mid_p(offset+1:ref%mid(lev),:)=ref%mid_p(offset+[ref%pair_a(:ref%neven(lev),lev),ref%pair_b(:ref%nodd(lev),lev)],:)
      do ii=1,ref%neven(lev)
        ref%mid_w(offset+ii)=wt(offset+ref%pair_a(ii,lev))
        if (ii<=ref%nodd(lev)) ref%mid_w(offset+ref%neven(lev)+ii)=wt(offset+ref%pair_b(ii,lev))
        ref%pair_a(ii,lev)=ii
        ref%pair_b(ii,lev)=ii+merge(ref%neven(lev),0,ii<=ref%nodd(lev))
      end do
    end do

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
      edge_uv(:,e)=(vertex(:,mod(e+1,3)+1)+vertex(:,e))/2
    end do
    call koorn_pols_batch_r64(3_int64,edge_uv,degree,nv,pols(:3,:))
    ref%edge_mid=matmul(pols(:3,:),u)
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

    radius=1.25_r64/sqrt(1.5_r64*sqrt(3._r64))
    refx(1,:)=radius*(1-1.5_r64*(ref%uv(1,:)+ref%uv(2,:)))
    refx(2,:)=radius*sqrt(0.75_r64)*(ref%uv(1,:)-ref%uv(2,:))
    refx(3,:)=0
    call get_vioreanu_nodes(9_int64,55_int64,fit_uv)
    fit_uv(:,56)=fit_uv(:,55)
    call koorn_pols_batch_r64(56_int64,fit_uv,degree,nv,fit_pols)
    call dgemm('N','N',56,n,n,1._r64,fit_pols,56,u,n,0._r64,ref%fit_order,56)
    call qa_lap3ddlp_fit_order_r64(refx,ref%fit_order)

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

    do branch=1,2*size(pg_cuts)
      ref%child_uv(:,:,branch)=vertex
      ref%child_uv(:,merge(3,1,mod(branch,2)==1),branch)=(1-pg_cuts((branch+1)/2))*vertex(:,3)+pg_cuts((branch+1)/2)*vertex(:,1)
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
end module rrq8_mod
