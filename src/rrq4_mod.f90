module rrq4_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int
  use patchgeom, only: pg_cuts
  implicit none
  private
  public :: rrq4_reference_r64, mid_rule

  integer(int64), parameter :: degree=3, nv=10, gl=4
  integer(int64), parameter :: nbubble=5, nh=nv+nbubble
  integer(int64), parameter :: nve=6, nvo=4, nbe=3, nbo=2, nhe=nve+nbe, nho=nvo+nbo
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
  integer, parameter :: mid_first(nrule-nvr+1)=[1,5,8,21]
  integer(int64), parameter :: gl8=8, segments(4)=[1,2,3,4]
  integer, parameter :: mid_rule(nlevel,13)=reshape([ &
       2,2,2,2,5,6, 8,8,7,2,4,6, 1,1,1,1,3,6, 7,7,2,3,9,6, 8,7,2,3,9,6, &
       2,2,2,2,5,6, 1,1,1,1,3,6, 8,8,7,2,4,6, 7,7,2,3,9,6, 1,1,1,1,3,6, &
       1,1,1,1,3,6, 1,1,1,1,3,6, 7,7,2,3,9,6],[nlevel,13])
  type, public :: rrq4_reference
    real(r64) :: uv(2,nv), vr_w(nv)
    integer(int64) :: mid(0:nrule)
    real(r64), allocatable :: mid_p(:,:), mid_w(:)
    real(r64) :: mid_hermite_even(nhe+1,nve+nv), mid_hermite_odd(nho,nvo+nv)
    integer(c_int) :: neven(0:nrule), nodd(0:nrule)
    integer(c_int), allocatable :: pair_a(:,:), pair_b(:,:)
    real(r64), allocatable :: mid_p_even(:,:,:), mid_p_odd(:,:,:)
    real(r64) :: tgl(gl), wgl(gl), dgl(gl,gl), legmat(gl,gl)
    real(r64) :: corners(3,nv), edge_p(3*gl,nv), edge_dp(3*gl,nv)
    real(r64) :: tgl8(gl8), wgl8(gl8), legmat8(gl8,gl8)
    real(r64) :: transform_hi8(gl8,gl8), transform_lo8(gl8,gl8)
    real(r64) :: hermite8(gl8,2*gl), dhermite8(gl8,2*gl)
    integer(int64) :: nq(4)
    real(r64) :: uniform(2,9,gl8*sum(segments)/4)
    real(r64) :: wparam(gl8*sum(segments)), refine(gl8*sum(segments),gl8)
    real(r64) :: koorn_u(nv,nv), koorn_v(nv,nv)
    real(r64) :: du(nv,nv), dv(nv,nv)
    real(r64) :: curvature(nv,3), cubic
    integer :: cycle_vr(nv,3)
    real(r64) :: cycle_jac(2,2,3), child_jac(2,2,2*size(pg_cuts)), transfer(nv,nv,2*size(pg_cuts)), edge_mid(3,nv)
    real(r64), allocatable :: mid_hermite(:,:)
  end type rrq4_reference

contains

  subroutine rrq4_reference_r64(ref, info)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
    use quatapproximation_mod, only: gauss_r64
    use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
    type(rrq4_reference), intent(out) :: ref
    integer, intent(out) :: info
    real(r64) :: bary(gl), u(nv,nv), v(nv,nv)
    real(r64), parameter :: vertex(2,3)=reshape([0,0,1,0,0,1],[2,3])
    integer, parameter :: rows=3+3*gl
    real(r64) :: uv(2), pols(nv,rows), maps(rows,nv)
    real(r64) :: d8(gl8,gl8), bary8(gl8), slope(gl), lk
    integer(int64) :: npols,a,i,j,k
    integer :: e,first,l
    external :: dgemm

    call get_vioreanu_nodes(degree,nv,ref%uv)
    call get_vioreanu_wts(degree,nv,ref%vr_w)
    call simplex_precomp_r64(gl,degree,nv,ref%tgl,ref%wgl,ref%dgl,bary,ref%legmat,u,v)
    ref%koorn_u=u
    ref%koorn_v=v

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

    block
      real(r64), allocatable :: mid_uv(:,:), basis(:,:), bubble(:,:)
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

        allocate(basis(n,nv),stat=info)
        if (info/=0) return
        call koorn_pols_batch_r64(n,mid_uv(:,a+1:a+n),degree,nv,basis)
        call dgemm('N','N',int(n),int(nv),int(nv),1._r64,basis,int(n),u,int(nv), &
                   0._r64,ref%mid_p(a+1,1),int(ref%mid(nrule)))
        deallocate(basis)
      end do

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
        ref%mid_hermite=matmul(ref%mid_p,mid_hermite(1:nv,:))+matmul(bubble,mid_hermite(nv+1:nh,:))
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
    do l=1,2*size(pg_cuts)
      block
        real(r64) :: child(2,3), at(nv,nv)

        child=vertex; child(:,merge(3,1,mod(l,2)==1))=(1-pg_cuts((l+1)/2))*vertex(:,3)+pg_cuts((l+1)/2)*vertex(:,1)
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

    call simplex_precomp_r64(gl8,degree,nv,ref%tgl8,ref%wgl8,d8,bary8,ref%legmat8,u,v)
    call rsqrt_pow_integrals_prepare_gl_transform_r64(gl8,ref%tgl8,ref%transform_hi8,ref%transform_lo8)
    ref%nq=gl8*segments
    k=0
    block
      real(r64) :: node
      integer(int64) :: p

      do l=1,4
        do j=1,segments(l)
          do i=1,gl8
            node=(ref%tgl8(i)+2*j-1-segments(l))/segments(l)
            p=i+gl8*(j-1+sum(segments(:l-1)))
            ref%wparam(p)=ref%wgl8(i)/segments(l)
            ref%refine(p,:)=[(product((node-ref%tgl8)/(ref%tgl8(e)-ref%tgl8),mask=ref%tgl8/=ref%tgl8(e)),e=1,gl8)]
            if (node<0) cycle
            k=k+1
            ref%uniform(2-mod(k,2),:,(k+1)/2)=[node,ref%wparam(p)*node**[0,1,2,3,4,5,6,7]]
          end do
        end do
      end do
    end block
    do k=1,gl
      slope(k)=0
      do j=1,gl
        if (j/=k) slope(k)=slope(k)+1/(ref%tgl(k)-ref%tgl(j))
      end do
    end do
    do i=1,gl8
      do k=1,gl
        lk=product((ref%tgl8(i)-ref%tgl)/(ref%tgl(k)-ref%tgl),mask=ref%tgl/=ref%tgl(k))
        ref%hermite8(i,k)=(1-2*slope(k)*(ref%tgl8(i)-ref%tgl(k)))*lk**2
        ref%hermite8(i,gl+k)=(ref%tgl8(i)-ref%tgl(k))*lk**2
      end do
    end do
    ref%dhermite8=matmul(d8,ref%hermite8)
    info=0
  end subroutine rrq4_reference_r64
end module rrq4_mod
