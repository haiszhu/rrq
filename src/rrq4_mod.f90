module rrq4_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int, c_loc, c_ptr, c_null_ptr, c_f_pointer
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_fma
  use lp_helm3d_mod, only: lp_helm3d_nfactors => lp4_helm3d_nfactors
  implicit none
  private
  public :: rrq4_reference_r64, mid_rule

  integer, parameter, public :: RRQ4_LAP3DDLP = 1
  integer, parameter, public :: RRQ4_LAP3DSLPN=2, RRQ4_LAP3DSLP=3, RRQ4_LAP3DDLPN=4, RRQ4_LAP3DDLPNN=5
  integer, parameter, public :: RRQ4_HELM3DDLP=6, RRQ4_HELM3DSLP=7, RRQ4_HELM3DSLPN=8, RRQ4_HELM3DDLPN=9
  integer, parameter, public :: RRQ4_STO3DDLP=10, RRQ4_STO3DSLP=11, RRQ4_STO3DSLPN=12, RRQ4_STO3DDLPN=13

  integer(int64), parameter :: degree=3, nv=10, gl=4
  integer(int64), parameter :: gl5=5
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
  real(r64), parameter :: off_height=0.0003_r64, off_tilt=0.01_r64

  integer, parameter :: maxpanel=8
  real(r64), parameter :: har_angle=40, har_eta=0.20_r64
  real(r64), parameter :: har_normal_gap=2*sin(har_angle*acos(-1._r64)/360)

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
    real(r64) :: tgl5(gl5), wgl5(gl5), legmat5(gl5,gl5)
    real(r64) :: transform_hi5(gl5,gl5), transform_lo5(gl5,gl5)
    real(r64) :: hermite5(gl5,2*gl), dhermite5(gl5,2*gl)
    integer(int64) :: nq(4)
    real(r64) :: uniform(2,9,gl8*sum(segments)/4)
    real(r64) :: wparam(gl8*sum(segments)), refine(gl8*sum(segments),gl5), powers(gl8*sum(segments),0:7)
    real(r64) :: koorn_u(nv,nv), koorn_v(nv,nv)
    real(r64) :: du(nv,nv), dv(nv,nv)
    real(r64) :: curvature(nv,3), cubic
    integer :: cycle_vr(nv,3)
    real(r64) :: cycle_jac(2,2,3), child_jac(2,2,2), transfer(nv,nv,2), edge_mid(3,nv)
  end type rrq4_reference

#ifndef RRQ_TABLES_ONLY
  public :: rrq4_apply_r64, rrq4_matrix_r64
  type, public :: rrq4_workspace
    real(r64) :: src(nv,10)
    real(r64), allocatable :: mid_sx(:,:), mid_snx(:,:), mid_sw(:), mid_one(:)
    real(r64), allocatable :: mid_pack(:,:)
    integer, allocatable :: group(:)
    integer(int64), allocatable :: ids(:)
    integer(int64) :: ptr(0:nlevel+2)
    real(r64), allocatable :: mid_rho(:,:)
    real(r64), allocatable :: txbuf(:,:), potbuf(:)
    real(r64), allocatable :: tnxbuf(:,:)
    real(r64), allocatable :: Kbuf(:), Abuf(:,:)
    real(r64) :: edge(3,gl,3), deriv(3,gl,3)
    real(r64) :: edge5(3,gl5,3), deriv5(3,gl5,3)
    real(r64) :: local_edge(3,3*gl), local_deriv(3,3*gl)
    real(r64) :: fit_map(4,nv,nv)
    real(r64), allocatable :: txt(:,:)
    integer(int64), allocatable :: rfc(:,:)
    complex(r64), allocatable :: troot(:,:), correction(:,:,:)
    real(r64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), moments(:,:,:), omega(:)
    real(r64) :: factors(lp_helm3d_nfactors,nlevel+1,0:maxpanel)=0
    complex(r64), allocatable :: mid_zrho(:), zpotbuf(:)
    real(r64), allocatable :: har_sum(:)
    complex(r64), allocatable :: har_zsum(:)
  end type rrq4_workspace
#endif

contains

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

    call simplex_precomp_r64(gl5,degree,nv,ref%tgl5,ref%wgl5,d5,bary5,ref%legmat5,u,v)
    call rsqrt_pow_integrals_prepare_gl_transform_r64(gl5,ref%tgl5,ref%transform_hi5,ref%transform_lo5)
    ref%nq=gl8*segments
    k=0
    block
      real(r64) :: t(gl8), w(gl8), d(gl8,gl8), b(gl8,3), leg(gl8,gl8), node
      integer(int64) :: p

      call simplex_precomp_r64(gl8,degree,nv,t,w,d,b,leg,u,v)
      do l=1,4
        do j=1,segments(l)
          do i=1,gl8
            node=(t(i)+2*j-1-segments(l))/segments(l)
            p=i+gl8*(j-1+sum(segments(:l-1)))
            ref%wparam(p)=w(i)/segments(l)
            ref%powers(p,0:3)=node**[0,2,4,6]*(1+node)
            ref%powers(p,7:4:-1)=node**[0,2,4,6]*(1-node)
            ref%refine(p,:)=matmul([1._r64,node,(3*node**2-1)/2,(5*node**3-3*node)/2,(35*node**4-30*node**2+3)/8],ref%legmat5)
            if (node<0) cycle
            k=k+1
            ref%uniform(2-mod(k,2),:,(k+1)/2)=[node,w(i)/segments(l)*node**[0,1,2,3,4,5,6,7]]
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

#ifndef RRQ_TABLES_ONLY
  subroutine rrq4_apply_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                            nin, nout, ref, work, timeinfo, info, &
                            sigma, pot, zsigma, zpot, rpars, zpars, tnx, &
                            r_vert, sxbd, sxbd_deriv)
    use lp_lap3d_mod, only: lp_lap3ddlp_direct_r64 => lp4_lap3ddlp_direct_r64, &
         lp_lap3dslp_direct_r64 => lp4_lap3dslp_direct_r64, lp_lap3dslpn_direct_r64 => lp4_lap3dslpn_direct_r64, &
         lp_lap3ddlpn_direct_r64 => lp4_lap3ddlpn_direct_r64, lp_lap3ddlpnn_direct_r64 => lp4_lap3ddlpnn_direct_r64
    use lp_sto3d_mod, only: lp_sto3dslp_direct_r64 => lp4_sto3dslp_direct_r64, &
         lp_sto3ddlp_direct_r64 => lp4_sto3ddlp_direct_r64, lp_sto3dslpn_direct_r64 => lp4_sto3dslpn_direct_r64, &
         lp_sto3ddlpn_direct_r64 => lp4_sto3ddlpn_direct_r64
    use lp_helm3d_mod, only: lp_helm3dslp_direct_r64 => lp4_helm3dslp_direct_r64, &
         lp_helm3ddlp_direct_r64 => lp4_helm3ddlp_direct_r64, lp_helm3dslpn_direct_r64 => lp4_helm3dslpn_direct_r64, &
         lp_helm3ddlpn_direct_r64 => lp4_helm3ddlpn_direct_r64
    use lp_helm3d_close_mod, only: lp_helm3dslp_split_apply_r64 => lp4_helm3dslp_split_apply_r64, &
         lp_helm3ddlp_split_apply_r64 => lp4_helm3ddlp_split_apply_r64, &
         lp_helm3dslpn_split_apply_r64 => lp4_helm3dslpn_split_apply_r64, &
         lp_helm3ddlpn_split_apply_r64 => lp4_helm3ddlpn_split_apply_r64
    use patchgeom, only: pg_route_r64=>pg4_route_r64, pg_interpolate_r64=>pg4_interpolate_r64, &
         pg_density_r64=>pg4_density_r64, bernstein_rho, bernstein_rho_off
    use quatapprox, only: qa_lap3ddlp_build_fit_r64, qa_lap3dslpn_build_fit_r64, qa_lap3d_build_fit_r64, &
         qa_lap3d_fit_nodes, qa_sto3d_build_fit_r64, &
         qa_lap3ddlp_translate_edge_integrand_r64 => qa4_lap3ddlp_translate_edge_integrand_r64, &
         qa_lap3dslp_translate_edge_integrand_r64 => qa4_lap3dslp_translate_edge_integrand_r64, &
         qa_lap3dslpn_translate_edge_integrand_r64 => qa4_lap3dslpn_translate_edge_integrand_r64, &
         qa_lap3ddlpn_translate_edge_integrand_r64 => qa4_lap3ddlpn_translate_edge_integrand_r64, &
         qa_lap3ddlpnn_translate_edge_integrand_r64 => qa4_lap3ddlpnn_translate_edge_integrand_r64, &
         qa_sto3d_translate_edge_integrand_r64 => qa4_sto3d_translate_edge_integrand_r64
    use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64
    use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64 => &
         solidangle4_evaluate_solid_angle_integral_fast_r64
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

    real(r64), intent(in), optional :: rpars(:)
    complex(r64), intent(in), optional :: zpars(:)
    real(r64), intent(in), optional :: tnx(3,m)
    real(r64), intent(in), optional :: r_vert(3,3), sxbd(:,:,:), sxbd_deriv(:,:,:)
    integer(int64) :: nclose
    logical :: helm
    logical :: dlp, slp, slpn, dlpn, dlpnn, stokes, sto_dlp, sto_slp, sto_slpn, sto_dlpn, traction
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
    real(r64) :: se(8,nhe), so(8,nho), de(3,nve), dod(3,nvo), mid_orient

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

        u=corner(:,2)-corner(:,1)
        v=corner(:,3)-corner(:,1)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=cross(1)**2+cross(2)**2+cross(3)**2
        if (.not.ieee_is_finite(area).or.area<=0) return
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

      i=maxloc(normal_ratio(:npanel),dim=1)
      if (normal_ratio(i)<=1._r64) then
        i=maxloc(eta(:npanel),dim=1)
        if (eta(i)<=har_eta**2) exit
      end if
      e=longest(i)

      samples=geo(:,ref%cycle_vr(:,e),i)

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
      do idx=1,int(nv)
        u=rts(:,idx)
        v=rps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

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

    do j=1,int(nv)
      work%src(j,1:3)=sx(:,j)-sx(:,1)
      work%src(j,4:6)=rts(:,j)
      work%src(j,7:9)=rps(:,j)
      if (.not.helm) work%src(j,10)=sigma(1,j)
    end do
    block
      integer :: j, k, c, ja, jb
      real(r64) :: rt(3), rp(3), cross(3)
      real(r64) :: src(4:7,nv), he(3,nve+nv), ho(3,nvo+nv), even(nhe+1,3), odd(nho,3)

      if (.not.allocated(work%mid_sx)) then
        allocate(work%mid_sx(3,ref%mid(nrule)),work%mid_snx(3,ref%mid(nrule)), &
                 work%mid_sw(ref%mid(nrule)),work%mid_one(ref%mid(nrule)),work%mid_rho(3,ref%mid(nrule)), &
                 work%mid_pack(8,ref%mid(nrule)),stat=info)
        if (info/=0) return
        work%mid_one=1
      end if

      mid_orient=0
      do j=1,int(nv)
        rt=rts(:,j)
        rp=rps(:,j)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        mid_orient=mid_orient+dot_product(cross,snx(:,j))
        src(4:6,j)=cross
        src(7,j)=1
        if (.not.(stokes.or.helm)) src(7,j)=sigma(1,j)
      end do
      info=-1
      if (.not.ieee_is_finite(mid_orient).or.abs(mid_orient)<=0) return
      mid_orient=sign(1._r64,mid_orient)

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
      info=0
      if (stokes.or.helm) then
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
      end if
    end block

    block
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

    block
      real(r64), parameter :: pi4=1/(16*atan(1._r64))
      integer :: l, q, k
      integer(int64) :: first, nt, lo, ns, ldp, ne, no
      real(r64) :: scale

      ldp=size(ref%mid_p_even,1,int64)
      scale=pi4
      if (sto_slp) scale=pi4/2
      if (sto_slpn) scale=-3*pi4
      do l=1,nlevel
        first=work%ptr(l-1)+1
        nt=work%ptr(l)-work%ptr(l-1)
        if (nt==0) cycle

        q=rule(l)
        lo=ref%mid(q-1)+1
        ns=ref%mid(q)-lo+1
        ne=ref%neven(q)
        no=ref%nodd(q)
        info=-2
        if (slp.and..not.helm) then
          call pg_interpolate_r64(ne,no,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),se,so, &
               ref%pair_a(:,q),ref%pair_b(:,q),ref%mid_w(lo:),pi4,monopole=work%mid_pack(:,lo:),info=k)
        else if (dlp.and..not.helm) then
          call pg_interpolate_r64(ne,no,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),se,so, &
               ref%pair_a(:,q),ref%pair_b(:,q),ref%mid_w(lo:),pi4*mid_orient,dipole=work%mid_pack(:,lo:),info=k)
        else if (slp.or.slpn.or.sto_slp.or.sto_slpn) then
          call pg_interpolate_r64(ne,no,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),se,so, &
               ref%pair_a(:,q),ref%pair_b(:,q),ref%mid_w(lo:),merge(1._r64,pi4,stokes.or.helm), &
               x=work%mid_sx(:,lo:),q=work%mid_sw(lo:),info=k)
        else
          call pg_interpolate_r64(ne,no,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),se,so, &
               ref%pair_a(:,q),ref%pair_b(:,q),ref%mid_w(lo:),merge(3*pi4*mid_orient,pi4*mid_orient,stokes), &
               x=work%mid_sx(:,lo:),nw=work%mid_snx(:,lo:),info=k)
        end if
        if (k/=0) return
        info=0
        if (helm.and.(slp.or.slpn)) then
          call pg_density_r64(2_int64,ne,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),de,dod, &
               ref%pair_a(:,q),ref%pair_b(:,q),work%mid_sw(lo:),scale,work%mid_zrho(lo:))
        else if (helm) then
          call pg_density_r64(2_int64,ne,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),de,dod, &
               ref%pair_a(:,q),ref%pair_b(:,q),work%mid_one(lo:),1._r64,work%mid_zrho(lo:))
        else if (sto_slp.or.sto_slpn) then
          call pg_density_r64(3_int64,ne,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),de,dod, &
               ref%pair_a(:,q),ref%pair_b(:,q),work%mid_sw(lo:),scale,work%mid_rho(:,lo:))
        else if (stokes) then
          call pg_density_r64(3_int64,ne,ldp,ref%mid_p_even(:,:,q),ref%mid_p_odd(:,:,q),de,dod, &
               ref%pair_a(:,q),ref%pair_b(:,q),work%mid_one(lo:),1._r64,work%mid_rho(:,lo:))
        end if

        if (helm) then
          if (slp) then
            call lp_helm3dslp_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_zrho(lo), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          else if (dlp) then
            call lp_helm3ddlp_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_zrho(lo), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          else if (slpn) then
            call lp_helm3dslpn_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_zrho(lo), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          else
            call lp_helm3ddlpn_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_zrho(lo), &
                 zpars(1),work%factors(1,l,leaf),zpot)
          end if
        else if (sto_slp) then
          call lp_sto3dslp_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_rho(1,lo),pot)
        else if (sto_dlp) then
          call lp_sto3ddlp_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo),work%mid_rho(1,lo),pot)
        else if (sto_slpn) then
          call lp_sto3dslpn_direct_r64(nt,work%ids(first),tx,tnx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_rho(1,lo),pot)
        else if (sto_dlpn) then
          call lp_sto3ddlpn_direct_r64(nt,work%ids(first),tx,tnx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo), &
               work%mid_rho(1,lo),pot)
        else if (dlp) then
          call lp_lap3ddlp_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_pack(1,lo),pot)
        else if (slp) then
          call lp_lap3dslp_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_pack(1,lo),pot)
        else if (slpn) then
          call lp_lap3dslpn_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_sw(lo),pot)
        else if (dlpn) then
          call lp_lap3ddlpn_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo),pot)
        else
          call lp_lap3ddlpnn_direct_r64(nt,work%ids(first),tx,sx(:,1),ns,work%mid_sx(1,lo),work%mid_snx(1,lo),pot)
        end if
      end do
    end block

    near: block
      integer, parameter :: n=int(nv), g=int(gl), nbd=3*g
      real(r64), parameter :: offset_factor=1.25_r64, pi=acos(-1._r64)
      integer, parameter :: hrow(6)=[1,1,1,2,2,3], hcol(6)=[1,2,3,2,3,3]
      logical :: have_edge, have_deriv, harmonic
      integer :: e, i, k, c, nc, depth, nmoment
      integer(int64) :: j, id, at
      real(r64) :: vertex(3,3), endpoints(3,2,3), bt(3*g,3), dt(3*g,3), c5(3,g)
      real(r64) :: qhat(3), orientation, rot(3,3), hr(3,3), origin(3), alpha, factor, u(3), v(3), e1(3), e3(3)
      real(r64) :: sxt(3,n), snxt(3,n), f(3,n,1), a(4,n,1), rhs(25,n), phi(25,n), h(6), back(6,6)
      complex(r64) :: zu(3)
      real(r64) :: ru(3,n), rv(3,n), cf(3,0:3,25,1), ef(3,0:3,nbd,1), vf(5,nbd,1)

      nclose=work%ptr(nlevel+2)-work%ptr(nlevel)
      if (nclose==0) exit near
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

      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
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
        do e=1,3
          do i=1,g
            work%deriv(:,i,e)=0
            do k=1,g
              work%deriv(:,i,e)=work%deriv(:,i,e)+(sxbd(:,k,e)-sx(:,1))*ref%dgl(i,k)
            end do
          end do
        end do
      end if

      do e=1,3
        do k=1,g
          c5(:,k)=work%edge(:,k,e)-sx(:,1)
        end do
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

      qhat=sum(snx,dim=2)
      qhat=qhat/sqrt(sum(qhat**2))
      u=vertex(:,2)-vertex(:,1)
      v=vertex(:,3)-vertex(:,1)
      orientation=sign(1._r64,qhat(1)*(u(2)*v(3)-u(3)*v(2))+qhat(2)*(u(3)*v(1)-u(1)*v(3))+qhat(3)*(u(1)*v(2)-u(2)*v(1)))
      qhat=orientation*qhat

      harmonic=helm.or..not.(dlp.or.slpn)
      origin=(vertex(:,1)+vertex(:,2)+vertex(:,3))/3
      e1=vertex(:,1)-origin
      if (harmonic) then
        e3=qhat
        e1=e1-(e1(1)*e3(1)+e1(2)*e3(2)+e1(3)*e3(3))*e3
      else
        e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        e3=e3/sqrt(sum(e3**2))
      end if
      e1=e1/sqrt(sum(e1**2))
      rot(1,:)=e1
      rot(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
      rot(3,:)=e3
      alpha=offset_factor/sqrt(2*sum(sw))
      if (harmonic) then
        factor=0
        do i=1,n
          u=sx(:,i)-origin
          factor=factor+(u(1)*e3(1)+u(2)*e3(2)+u(3)*e3(3))
        end do
        origin=origin+factor/n*e3
      else
        factor=huge(1._r64)
        do i=1,n
          u=sx(:,i)-origin
          factor=min(factor,e3(1)*u(1)+e3(2)*u(2)+e3(3)*u(3))
        end do
        origin=origin-offset_factor*max(0._r64,-factor)*e3
      end if

      do i=1,n
        u=sx(:,i)-origin
        sxt(:,i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
      end do
      if (harmonic) then
        do i=1,n
          v=snx(:,i)
          snxt(:,i)=orientation*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
        end do
      end if

      do e=1,3
        do i=1,g
          u=work%edge(:,i,e)-origin
          v=work%deriv(:,i,e)
          work%local_edge(:,(e-1)*g+i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
          work%local_deriv(:,(e-1)*g+i)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
        end do
      end do

      if (stokes) then
        do i=1,n
          u=alpha*rts(:,i)
          v=alpha*rps(:,i)
          ru(:,i)=rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3)
          rv(:,i)=rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3)
          f(:,i,1)=rot(:,1)*sigma(1,i)+rot(:,2)*sigma(2,i)+rot(:,3)*sigma(3,i)
        end do
        call qa_sto3d_build_fit_r64(ikernel,sxt,snxt,ru,rv,work%local_edge,work%local_deriv,ref%du,ref%dv, &
             ref%edge_p,1,f,cf,ef,vf)
      else if (harmonic) then
        nc=merge(n,1,helm)
        rhs(:,:nc)=0
        if (helm.and.(slp.or.slpn)) then
          do i=1,n
            rhs(n+i,i)=-1
          end do
        else if (helm) then
          do i=1,n
            rhs(i,i)=1
          end do
          rhs(2*n+1:,:)=ref%edge_p(qa_lap3d_fit_nodes,:)
        else if (slp) then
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
        call qa_lap3d_build_fit_r64(sxt,snxt,work%local_edge,nc,rhs,phi)
      else if (slpn) then
        do i=1,n
          v=-orientation*sigma(1,i)*snx(:,i)
          f(:,i,1)=rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3)
        end do
        call qa_lap3dslpn_build_fit_r64(sxt,1,f,a)
      else
        call qa_lap3ddlp_build_fit_r64(sxt,work%src(:,10),a(:,:,1))
      end if

      at=work%ptr(nlevel)
      associate(txc=>work%txbuf(:,:nclose), rfc=>work%rfc(:,:nclose), troot=>work%troot(:,:nclose), &
           correction=>work%correction(:,:,:nclose), &
           w1=>work%w1(:,:,:nclose), w3=>work%w3(:,:,:nclose), w5=>work%w5(:,:,:nclose), moments=>work%moments(:,:,:nclose), &
           omega=>work%omega(:nclose))
      associate(ids=>work%ids)
      do j=1,nclose
        id=ids(at+j)
        txc(1,j)=tx(1,id)
        txc(2,j)=tx(2,id)
        txc(3,j)=tx(3,id)
      end do
      end associate

      call linepot_build_ssq_weights_r64(nclose,txc,3_int64,work%edge,ref%legmat,1.e-9_r64, &
           gl5,ref%tgl5,ref%wgl5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,w3,w5,correction,ref%nq)

      endpoints(:,1,:)=vertex(:,[3,1,2])
      endpoints(:,2,:)=vertex
      omega=0
      call solidangle_evaluate_solid_angle_integral_fast_r64(nclose,txc,3_int64,work%edge5,work%deriv5,endpoints, &
           qhat,ref%tgl5,ref%wgl5,ref%legmat5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,omega, &
           ref%nq,ref%uniform,moments,alpha)
      do j=1,nclose
        if (self(work%ids(at+j)).and.(npanel==1.or.omega(j)<-pi)) omega(j)=omega(j)+2*pi
      end do
      end associate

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
        associate(ids=>work%ids, s=>work%tnxbuf)
        do j=1,nclose
          id=ids(at+j)
          s(1,j)=rot(1,1)*tnx(1,id)+rot(1,2)*tnx(2,id)+rot(1,3)*tnx(3,id)
          s(2,j)=rot(2,1)*tnx(1,id)+rot(2,2)*tnx(2,id)+rot(2,3)*tnx(3,id)
          s(3,j)=rot(3,1)*tnx(1,id)+rot(3,2)*tnx(2,id)+rot(3,3)*tnx(3,id)
        end do
        end associate
      end if

      if (stokes) then
        call qa_sto3d_translate_edge_integrand_r64(ikernel,nclose,work%txt,work%tnxbuf,work%local_edge,work%local_deriv,1, &
             cf,ef,vf,ref%tgl5,work%rfc,work%troot,depth,work%correction,work%w1,work%omega,work%potbuf, &
             work%moments)
      else if (helm) then
        block
          real(r64) :: rows(nout,n,nclose), rowsd(n,merge(nclose,1_int64,dlpn)), swt(n)
          complex(r64) :: zk

          if (slp.or.dlp) then
            call qa_lap3dslp_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                 work%w1,work%omega,rows,work%moments)
          else if (slpn) then
            call qa_lap3ddlpn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                 w1=work%w1,omega=work%omega,grad=rows,moments=work%moments)
          else
            call qa_lap3ddlpn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
                 work%rfc,work%troot,work%correction,work%w1,work%omega,rows,work%moments)
            call qa_lap3dslp_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi, &
                 ref%tgl5,work%w1,work%omega,rowsd,work%moments)
          end if

          zk=zpars(1)/alpha
          swt=alpha**2*sw
          if (slp) then
            call lp_helm3dslp_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                 rows,rowsd,zsigma,work%zpotbuf)
          else if (dlp) then
            call lp_helm3ddlp_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                 rows,rowsd,zsigma,work%zpotbuf)
          else if (slpn) then
            call lp_helm3dslpn_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                 rows,rowsd,zsigma,work%zpotbuf)
          else
            call lp_helm3ddlpn_split_apply_r64(nclose,work%txt,nv,sxt,snxt,swt,zk,work%factors(1,nlevel+1,leaf), &
                 rows,rowsd,zsigma,work%zpotbuf)
          end if
        end block
      else if (dlpnn) then
        call qa_lap3ddlpnn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,phi,ref%tgl5, &
             work%rfc,work%troot,work%correction,work%w1,work%omega,work%potbuf,work%moments)
      else if (dlpn) then
        call qa_lap3ddlpn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,phi,ref%tgl5, &
             work%rfc,work%troot,work%correction,work%w1,work%omega,work%potbuf,work%moments)
      else if (slpn) then
        call qa_lap3dslpn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,a,ref%tgl5, &
             work%w1,work%omega,work%potbuf,work%moments)
      else if (slp) then
        call qa_lap3dslp_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,phi,ref%tgl5, &
             work%w1,work%omega,work%potbuf,work%moments)
      else
        call qa_lap3ddlp_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,1,a,ref%tgl5, &
             work%w1,work%omega,work%potbuf,work%moments)
      end if

      if (slp) then
        factor=1/(4*pi*alpha)
      else if (sto_slp) then
        factor=1/(8*pi*alpha)
      else if (slpn.or.sto_slpn) then
        factor=1/(4*pi)
      else if (dlpn.or.sto_dlpn) then
        factor=orientation*alpha/(4*pi)
      else if (dlpnn) then
        factor=orientation*alpha**2/(4*pi)
      else
        factor=orientation/(4*pi)
      end if
      if (.not.harmonic) factor=-factor
      hr=factor*rot
      if (helm) then
        associate(ids=>work%ids, buf=>work%zpotbuf)
        if (nout==1) then
          do j=1,nclose
            zpot(1,ids(at+j))=factor*buf(j)
          end do
        else
          do j=1,nclose
            id=ids(at+j)
            zu=buf(3*j-2:3*j)
            zpot(1,id)=hr(1,1)*zu(1)+hr(2,1)*zu(2)+hr(3,1)*zu(3)
            zpot(2,id)=hr(1,2)*zu(1)+hr(2,2)*zu(2)+hr(3,2)*zu(3)
            zpot(3,id)=hr(1,3)*zu(1)+hr(2,3)*zu(2)+hr(3,3)*zu(3)
          end do
        end if
        end associate
      else if (dlpnn) then
        do k=1,6
          do i=1,6
            back(i,k)=rot(hrow(k),hrow(i))*rot(hcol(k),hcol(i))
            if (hrow(k)/=hcol(k)) back(i,k)=back(i,k)+rot(hcol(k),hrow(i))*rot(hrow(k),hcol(i))
          end do
        end do
        back=factor*back
        associate(ids=>work%ids, buf=>work%potbuf)
        do j=1,nclose
          h=back(:,1)*buf(6*j-5)
          do i=2,6
            h=ieee_fma(back(:,i),buf(6*j-6+i),h)
          end do
          pot(:,ids(at+j))=h
        end do
        end associate
      else if (nout==3) then
        associate(ids=>work%ids, buf=>work%potbuf)
        do j=1,nclose
          id=ids(at+j)
          u=buf(3*j-2:3*j)
          pot(1,id)=hr(1,1)*u(1)+hr(2,1)*u(2)+hr(3,1)*u(3)
          pot(2,id)=hr(1,2)*u(1)+hr(2,2)*u(2)+hr(3,2)*u(3)
          pot(3,id)=hr(1,3)*u(1)+hr(2,3)*u(2)+hr(3,3)*u(3)
        end do
        end associate
      else
        associate(ids=>work%ids, buf=>work%potbuf)
        do j=1,nclose
          pot(1,ids(at+j))=factor*buf(j)
        end do
        end associate
      end if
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

  subroutine rrq4_matrix_r64(ikernel, m, tx, self, sx, snx, sw, rts, rps, &
                             nin, nout, ref, work, timeinfo, info, &
                             A, zA, rpars, zpars, tnx, &
                             r_vert, sxbd, sxbd_deriv)
    use lp_lap3d_mod, only: lp_lap3ddlp_paired_matrix_r64, lp_lap3dslp_paired_matrix_r64, lp_lap3dslpn_paired_matrix_r64, &
         lp_lap3ddlpn_paired_matrix_r64, lp_lap3ddlpnn_paired_matrix_r64
    use lp_sto3d_mod, only: lp_sto3ddlp_paired_matrix_r64, lp_sto3dslp_paired_matrix_r64, lp_sto3dslpn_paired_matrix_r64, &
         lp_sto3ddlpn_paired_matrix_r64
    use lp_helm3d_mod, only: lp_helm3ddlp_paired_matrix_r64 => lp4_helm3ddlp_paired_matrix_r64, &
         lp_helm3dslp_paired_matrix_r64 => lp4_helm3dslp_paired_matrix_r64, &
         lp_helm3dslpn_paired_matrix_r64 => lp4_helm3dslpn_paired_matrix_r64, &
         lp_helm3ddlpn_paired_matrix_r64 => lp4_helm3ddlpn_paired_matrix_r64
    use lp_helm3d_close_mod, only: lp_helm3dslp_split_r64 => lp4_helm3dslp_split_r64, &
         lp_helm3ddlp_split_r64 => lp4_helm3ddlp_split_r64, lp_helm3dslpn_split_r64 => lp4_helm3dslpn_split_r64, &
         lp_helm3ddlpn_split_r64 => lp4_helm3ddlpn_split_r64
    use patchgeom, only: pg_route_r64=>pg4_route_r64, pg_interpolate_r64=>pg4_interpolate_r64, bernstein_rho, bernstein_rho_off
    use quatapprox, only: qa_gemm, qa_lap3ddlp_build_fit_map_r64, qa_lap3d_build_fit_r64, qa_lap3d_fit_nodes, &
         qa_sto3d_edge_translate_r64, &
         qa_lap3ddlp_translate_edge_integrand_r64 => qa4_lap3ddlp_translate_edge_integrand_r64, &
         qa_lap3dslp_translate_edge_integrand_r64 => qa4_lap3dslp_translate_edge_integrand_r64, &
         qa_lap3dslpn_translate_edge_integrand_r64 => qa4_lap3dslpn_translate_edge_integrand_r64, &
         qa_lap3ddlpn_translate_edge_integrand_r64 => qa4_lap3ddlpn_translate_edge_integrand_r64, &
         qa_lap3ddlpnn_translate_edge_integrand_r64 => qa4_lap3ddlpnn_translate_edge_integrand_r64
    use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64
    use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64 => &
         solidangle4_evaluate_solid_angle_integral_fast_r64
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
    real(r64) :: se(8,nhe), so(8,nho), mid_orient
    external :: dgemm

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

        u=corner(:,2)-corner(:,1)
        v=corner(:,3)-corner(:,1)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        area=cross(1)**2+cross(2)**2+cross(3)**2
        if (.not.ieee_is_finite(area).or.area<=0) return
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

      i=maxloc(normal_ratio(:npanel),dim=1)
      if (normal_ratio(i)<=1._r64) then
        i=maxloc(eta(:npanel),dim=1)
        if (eta(i)<=har_eta**2) exit
      end if
      e=longest(i)

      samples=geo(:,ref%cycle_vr(:,e),i)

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
      do idx=1,int(nv)
        u=rts(:,idx)
        v=rps(:,idx)
        cross=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        orient=orient+dot_product(cross,snx(:,idx))
      end do
      if (.not.ieee_is_finite(orient).or.abs(orient)<=0) return
      orient=sign(1._r64,orient)

      allocate(leaf_self(m),stat=info)
      if (info/=0) return
      leaf_self=.false.
      pself=c_loc(leaf_self)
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

      har_P(:,ref%cycle_vr(:,cut_edge(1,ipanel)))=ref%transfer(:,:,branch(1,ipanel))
      do level=2,depth(ipanel)
        har_P=matmul(ref%transfer(:,:,branch(level,ipanel)),har_P(ref%cycle_vr(:,cut_edge(level,ipanel)),:))
      end do
    end if

    associate(sx=>px, snx=>pnx, sw=>pw, rts=>pts, rps=>pps)

    do j=1,int(nv)
      work%src(j,1:3)=sx(:,j)-sx(:,1)
      work%src(j,4:6)=rts(:,j)
      work%src(j,7:9)=rps(:,j)
    end do
    block
      integer :: j, k, c, ja, jb
      real(r64) :: rt(3), rp(3), cross(3)
      real(r64) :: src(4:7,nv), he(3,nve+nv), ho(3,nvo+nv), even(nhe+1,3), odd(nho,3)

      if (.not.allocated(work%mid_sx)) then
        allocate(work%mid_sx(3,ref%mid(nrule)),work%mid_snx(3,ref%mid(nrule)), &
                 work%mid_sw(ref%mid(nrule)),work%mid_one(ref%mid(nrule)),work%mid_rho(3,ref%mid(nrule)), &
                 work%mid_pack(8,ref%mid(nrule)),stat=info)
        if (info/=0) return
        work%mid_one=1
      end if

      mid_orient=0
      do j=1,int(nv)
        rt=rts(:,j)
        rp=rps(:,j)
        cross=[rt(2)*rp(3)-rt(3)*rp(2),rt(3)*rp(1)-rt(1)*rp(3),rt(1)*rp(2)-rt(2)*rp(1)]
        mid_orient=mid_orient+dot_product(cross,snx(:,j))
        src(4:6,j)=cross
        src(7,j)=1
      end do
      info=-1
      if (.not.ieee_is_finite(mid_orient).or.abs(mid_orient)<=0) return
      mid_orient=sign(1._r64,mid_orient)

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
      info=0
    end block

    block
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

    direct: block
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
      comp=merge(merge(9,6,sto_dlpn),merge(2,1,helm)*nout,stokes)
      if (allocated(work%Abuf)) then
        if (size(work%Abuf,1)<comp*batch) deallocate(work%Kbuf,work%Abuf)
      end if
      if (.not.allocated(work%Kbuf)) then
        allocate(work%Kbuf(comp*batch*maxval(ref%mid(1:nrule)-ref%mid(0:nrule-1))),work%Abuf(comp*batch,nv),stat=info)
        if (info/=0) return
      end if

      do lev=1,nlevel
        if (work%ptr(lev)==work%ptr(lev-1)) cycle

        l=rule(lev)
        lo=ref%mid(l-1)+1
        info=-2
        if (slp.or.slpn.or.sto_slp.or.sto_slpn) then
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(lo:),1._r64, &
               x=work%mid_sx(:,lo:),q=work%mid_sw(lo:),info=k)
        else
          call pg_interpolate_r64(int(ref%neven(l),int64),int(ref%nodd(l),int64), &
               size(ref%mid_p_even,1,int64),ref%mid_p_even(:,:,l),ref%mid_p_odd(:,:,l),se,so, &
               ref%pair_a(:,l),ref%pair_b(:,l),ref%mid_w(lo:),mid_orient, &
               x=work%mid_sx(:,lo:),nw=work%mid_snx(:,lo:),info=k)
        end if
        if (k/=0) return
        info=0
      end do

      do lev=1,nlevel
        l=rule(lev)
        lo=ref%mid(l-1)+1
        ns=ref%mid(l)-ref%mid(l-1)
        do first=work%ptr(lev-1)+1,work%ptr(lev),batch
          nt=min(batch,work%ptr(lev)-first+1)
          do j=1,nt
            work%txbuf(:,j)=tx(:,work%ids(first+j-1))-sx(:,1)
          end do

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

          do col=1,ref%nodd(0)
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              do c=1,nout
                A(id+c,ref%pair_a(col,0))=work%Abuf(nout*(j-1)+c,col)+work%Abuf(nout*(j-1)+c,odd_start+col-1)
                A(id+c,ref%pair_b(col,0))=work%Abuf(nout*(j-1)+c,col)-work%Abuf(nout*(j-1)+c,odd_start+col-1)
              end do
            end do
          end do
          do col=ref%nodd(0)+1,ref%neven(0)
            do j=1,nt
              id=nout*(work%ids(first+j-1)-1)
              A(id+1:id+nout,ref%pair_a(col,0))=work%Abuf(nout*(j-1)+1:nout*j,col)
            end do
          end do
        end do
      end do
    end block direct

    nclose=work%ptr(nlevel+2)-work%ptr(nlevel)
    near: block
      integer, parameter :: n=int(nv), g=int(gl), nbd=3*g
      real(r64), parameter :: offset_factor=1.25_r64, pi=acos(-1._r64)
      integer, parameter :: hrow(6)=[1,1,1,2,2,3], hcol(6)=[1,2,3,2,3,3]
      logical :: have_edge, have_deriv, harmonic
      integer :: e, i, k, c, depth, nmoment
      integer(int64) :: j, id, at, first, nt
      real(r64) :: vertex(3,3), endpoints(3,2,3), bt(3*g,3), dt(3*g,3), c5(3,g)
      real(r64) :: qhat(3), orientation, rot(3,3), hr(3,3), origin(3), alpha, factor, u(3), v(3), e1(3), e3(3)
      real(r64) :: sxt(3,n), snxt(3,n), ru(3,n), rv(3,n), coeff(4,n,n), q(4), rhs(25,n), phi(25,n), h(6), back(6,6)
      real(r64), allocatable :: rows(:,:,:), rowsd(:,:)
      real(r64) :: tnt(3,nclose)

      if (nclose==0) exit near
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
      if (allocated(work%txt)) then
        if (size(work%txt,2,int64)<nclose) deallocate(work%txt)
      end if
      if (.not.allocated(work%txt)) then
        allocate(work%txt(3,nclose),stat=info)
        if (info/=0) return
      end if
      if (.not.allocated(work%omega)) then
        allocate(work%rfc(3,nclose),work%troot(3,nclose),work%correction(depth,3,nclose), &
             work%w1(gl5,3,nclose),work%w3(gl5,3,nclose),work%w5(gl5,3,nclose),work%moments(nmoment,3,nclose), &
             work%omega(nclose),stat=info)
        if (info/=0) return
      end if

      if (npanel==1.and.present(r_vert)) then
        vertex=r_vert
      else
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
        do e=1,3
          do i=1,g
            work%deriv(:,i,e)=0
            do k=1,g
              work%deriv(:,i,e)=work%deriv(:,i,e)+(sxbd(:,k,e)-sx(:,1))*ref%dgl(i,k)
            end do
          end do
        end do
      end if

      do e=1,3
        do k=1,g
          c5(:,k)=work%edge(:,k,e)-sx(:,1)
        end do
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

      qhat=sum(snx,dim=2)
      qhat=qhat/sqrt(sum(qhat**2))
      u=vertex(:,2)-vertex(:,1)
      v=vertex(:,3)-vertex(:,1)
      orientation=sign(1._r64,qhat(1)*(u(2)*v(3)-u(3)*v(2))+qhat(2)*(u(3)*v(1)-u(1)*v(3))+qhat(3)*(u(1)*v(2)-u(2)*v(1)))
      qhat=orientation*qhat

      harmonic=helm.or..not.(dlp.or.slpn)
      origin=(vertex(:,1)+vertex(:,2)+vertex(:,3))/3
      e1=vertex(:,1)-origin
      if (harmonic) then
        e3=qhat
        e1=e1-(e1(1)*e3(1)+e1(2)*e3(2)+e1(3)*e3(3))*e3
      else
        e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
        e3=e3/sqrt(sum(e3**2))
      end if
      e1=e1/sqrt(sum(e1**2))
      rot(1,:)=e1
      rot(2,:)=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
      rot(3,:)=e3
      alpha=offset_factor/sqrt(2*sum(sw))
      if (harmonic) then
        factor=0
        do i=1,n
          u=sx(:,i)-origin
          factor=factor+(u(1)*e3(1)+u(2)*e3(2)+u(3)*e3(3))
        end do
        origin=origin+factor/n*e3
      else
        factor=huge(1._r64)
        do i=1,n
          u=sx(:,i)-origin
          factor=min(factor,e3(1)*u(1)+e3(2)*u(2)+e3(3)*u(3))
        end do
        origin=origin-offset_factor*max(0._r64,-factor)*e3
      end if

      do i=1,n
        u=sx(:,i)-origin
        sxt(:,i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
      end do
      if (harmonic) then
        do i=1,n
          v=snx(:,i)
          snxt(:,i)=orientation*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
        end do
      end if

      do e=1,3
        do i=1,g
          u=work%edge(:,i,e)-origin
          v=work%deriv(:,i,e)
          work%local_edge(:,(e-1)*g+i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
          work%local_deriv(:,(e-1)*g+i)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
        end do
      end do

      if (stokes) then
        do i=1,n
          u=rts(:,i)
          v=rps(:,i)
          ru(:,i)=alpha*(rot(:,1)*u(1)+rot(:,2)*u(2)+rot(:,3)*u(3))
          rv(:,i)=alpha*(rot(:,1)*v(1)+rot(:,2)*v(2)+rot(:,3)*v(3))
        end do
      else if (harmonic) then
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
      else
        call qa_lap3ddlp_build_fit_map_r64(sxt,work%fit_map)
        if (slpn) then
          do i=1,n
            v=-orientation*(rot(:,1)*snx(1,i)+rot(:,2)*snx(2,i)+rot(:,3)*snx(3,i))
            do k=1,n
              q=work%fit_map(:,k,i)
              coeff(1,k,i)=-sum(q(2:)*v)
              coeff(2:,k,i)=q(1)*v+[q(3)*v(3)-q(4)*v(2),q(4)*v(1)-q(2)*v(3),q(2)*v(2)-q(3)*v(1)]
            end do
          end do
        end if
      end if

      at=work%ptr(nlevel)
      associate(txc=>work%txbuf(:,:nclose), rfc=>work%rfc(:,:nclose), troot=>work%troot(:,:nclose), &
           correction=>work%correction(:,:,:nclose), &
           w1=>work%w1(:,:,:nclose), w3=>work%w3(:,:,:nclose), w5=>work%w5(:,:,:nclose), moments=>work%moments(:,:,:nclose), &
           omega=>work%omega(:nclose))
      do j=1,nclose
        txc(:,j)=tx(:,work%ids(at+j))
      end do

      call linepot_build_ssq_weights_r64(nclose,txc,3_int64,work%edge,ref%legmat,1.e-9_r64, &
           gl5,ref%tgl5,ref%wgl5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,w3,w5,correction,ref%nq)

      endpoints(:,1,:)=vertex(:,[3,1,2])
      endpoints(:,2,:)=vertex
      omega=0
      call solidangle_evaluate_solid_angle_integral_fast_r64(nclose,txc,3_int64,work%edge5,work%deriv5,endpoints, &
           qhat,ref%tgl5,ref%wgl5,ref%legmat5,ref%transform_hi5,ref%transform_lo5,rfc,troot,w1,omega, &
           ref%nq,ref%uniform,moments,alpha)
      do j=1,nclose
        if (self(work%ids(at+j)).and.(npanel==1.or.omega(j)<-pi)) omega(j)=omega(j)+2*pi
      end do
      end associate

      allocate(rows(merge(9,nout,stokes),n,nclose),stat=info)
      if (info/=0) return
      hr=alpha*rot
      do j=1,nclose
        u=work%txbuf(:,j)-origin
        work%txt(:,j)=hr(:,1)*u(1)+hr(:,2)*u(2)+hr(:,3)*u(3)
      end do
      if (traction) then
        do j=1,nclose
          id=work%ids(at+j)
          tnt(:,j)=rot(:,1)*tnx(1,id)+rot(:,2)*tnx(2,id)+rot(:,3)*tnx(3,id)
        end do
      end if

      if (stokes) then
        call qa_sto3d_edge_translate_r64(ikernel,nclose,work%txt,tnt,sxt,snxt,ru,rv,work%local_edge,work%local_deriv, &
             ref%du,ref%dv,ref%edge_p,ref%tgl5,work%rfc,work%troot,depth,work%correction,work%w1,work%omega,rows, &
             work%moments)
      else if (slp.or.(dlp.and.helm)) then
        call qa_lap3dslp_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
             work%w1,work%omega,rows,work%moments)
      else if (slpn.and.helm) then
        call qa_lap3ddlpn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
             w1=work%w1,omega=work%omega,grad=rows,moments=work%moments)
      else if (dlpnn) then
        call qa_lap3ddlpnn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
             work%rfc,work%troot,work%correction,work%w1,work%omega,rows,work%moments)
      else if (dlpn) then
        call qa_lap3ddlpn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
             work%rfc,work%troot,work%correction,work%w1,work%omega,rows,work%moments)
        if (helm) then
          allocate(rowsd(n,nclose),stat=info)
          if (info/=0) return
          call qa_lap3dslp_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,phi,ref%tgl5, &
               work%w1,work%omega,rowsd,work%moments)
        end if
      else if (slpn) then
        call qa_lap3dslpn_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,coeff,ref%tgl5, &
             work%w1,work%omega,rows,work%moments)
      else
        call qa_lap3ddlp_translate_edge_integrand_r64(nclose,work%txt,work%local_edge,work%local_deriv,n,work%fit_map, &
             ref%tgl5,work%w1,work%omega,rows,work%moments)
      end if

      if (slp) then
        factor=1/(4*pi*alpha)
      else if (sto_slp) then
        factor=1/(8*pi*alpha)
      else if (slpn.or.sto_slpn) then
        factor=1/(4*pi)
      else if (dlpn.or.sto_dlpn) then
        factor=orientation*alpha/(4*pi)
      else if (dlpnn) then
        factor=orientation*alpha**2/(4*pi)
      else
        factor=orientation/(4*pi)
      end if
      if (.not.harmonic) factor=-factor
      hr=factor*rot
      if (slpn.and..not.harmonic) then
        rows=factor*rows
        hr=rot
      end if
      if (stokes) then
        do j=1,nclose
          id=3*(work%ids(at+j)-1)
          do i=1,n
            do k=1,3
              u=rows(1:3,i,j)*rot(1,k)+rows(4:6,i,j)*rot(2,k)+rows(7:9,i,j)*rot(3,k)
              A(id+1:id+3,3*(i-1)+k)=u(1)*hr(1,:)+u(2)*hr(2,:)+u(3)*hr(3,:)
            end do
          end do
        end do
      else if (helm) then
        block
          real(r64) :: packed(4*batch*nv)
          complex(r64) :: zrows(nout*batch*nv)
          integer :: nlap

          nlap=merge(4,nout,dlpn)
          do first=1,nclose,batch
            nt=min(batch,nclose-first+1)
            do i=1,n
              do j=1,nt
                id=nlap*(j-1+nt*(i-1))
                if (nout==1) then
                  packed(id+1)=factor*rows(1,i,first+j-1)
                else
                  u=rows(:,i,first+j-1)
                  packed(id+1:id+3)=u(1)*hr(1,:)+u(2)*hr(2,:)+u(3)*hr(3,:)
                  if (dlpn) packed(id+4)=orientation/(4*pi)*rowsd(i,first+j-1)
                end if
              end do
            end do
            if (slp) then
              call lp_helm3dslp_split_r64(nt,work%txbuf(:,first:),nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),packed,zrows)
            else if (dlp) then
              call lp_helm3ddlp_split_r64(nt,work%txbuf(:,first:),nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),packed,zrows)
            else if (slpn) then
              call lp_helm3dslpn_split_r64(nt,work%txbuf(:,first:),nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),packed,zrows)
            else
              call lp_helm3ddlpn_split_r64(nt,work%txbuf(:,first:),nv,sx,snx,sw,zpars(1),work%factors(1,nlevel+1,leaf),packed,zrows)
            end if
            do i=1,n
              do j=1,nt
                id=nout*(work%ids(at+first+j-1)-1)
                zA(id+1:id+nout,i)=zrows(nout*(j-1+nt*(i-1))+1:nout*(j+nt*(i-1)))
              end do
            end do
          end do
        end block
      else if (dlpnn) then
        do k=1,6
          do i=1,6
            back(i,k)=rot(hrow(k),hrow(i))*rot(hcol(k),hcol(i))
            if (hrow(k)/=hcol(k)) back(i,k)=back(i,k)+rot(hcol(k),hrow(i))*rot(hrow(k),hcol(i))
          end do
        end do
        back=factor*back
        do j=1,nclose
          id=6*(work%ids(at+j)-1)
          do i=1,n
            h=back(:,1)*rows(1,i,j)
            do k=2,6
              h=ieee_fma(back(:,k),rows(k,i,j),h)
            end do
            A(id+1:id+6,i)=h
          end do
        end do
      else if (nout==3) then
        do j=1,nclose
          id=3*(work%ids(at+j)-1)
          do i=1,n
            u=rows(:,i,j)
            A(id+1:id+3,i)=u(1)*hr(1,:)+u(2)*hr(2,:)+u(3)*hr(3,:)
          end do
        end do
      else
        do i=1,n
          do j=1,nclose
            A(work%ids(at+j),i)=factor*rows(1,i,j)
          end do
        end do
      end if
    end block near
    end associate

    if (npanel>1.and.m>0) call dgemm('N','N',nrow,int(nv),int(nv),1._r64,leaf_rows,nrow,har_P,int(nv), &
                                     1._r64,work%har_sum,nrow)
    end do panels

    if (npanel>1) leaf_rows=reshape(work%har_sum(:nrow*nv),[nrow,int(nv)])
  end subroutine rrq4_matrix_r64
#endif

end module rrq4_mod
