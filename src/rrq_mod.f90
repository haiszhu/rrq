module rrq_mod
  use iso_fortran_env, only: r64=>real64, int64
  use, intrinsic :: iso_c_binding, only: c_ptr, c_f_pointer
  use patchgeom, only: pg_tables, pg_cuts, pg_interpolate_r64, pg_route_r64
  use layerpot, only: lp_work, lp_direct_r64, lp_paired_matrix_r64
  use quatapprox, only: qa_tables, qa_build_fit_r64, qa_build_fit_map_r64, qa_translate_edge_integrand_r64, qa_edge_translate_r64
  use linepot_line_weights_mod, only: linepot_tables, linepot_build_ssq_weights_r64, &
      linepot_line3weights_uniform_refinement_r64
  use solidangle, only: solidangle_tables, solidangle_evaluate_solid_angle_integral_fast_r64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use lp_helm3d_close_mod, only: lp_helm3d_density_r64, lp_helm3dsdlp_closepanel_r64, lp_helm3dslpn_split_r64, &
      lp_helm3ddlpn_split_r64, lp8_helm3ddlp_split_r64, lp8_helm3dslp_split_r64, lp8_helm3dslpn_split_r64, lp8_helm3ddlpn_split_r64, &
      lp4_helm3ddlp_split_r64, lp4_helm3dslp_split_r64, lp4_helm3dslpn_split_r64, lp4_helm3ddlpn_split_r64
  use rrq_device, only: rrq_helm, rrq_gpu_tables, rrq_gpu_reserve, rrq_gpu_density_r64, rrq_gpu_close_r64
  use rrq16_mod, only: rrq16_reference, rrq16_reference_r64, nearest_cut
  use rrq8_mod, only: rrq8_reference, rrq8_reference_r64
#ifdef RRQ_ORDER4
  use rrq4_mod, only: rrq4_reference, rrq4_reference_r64
#endif
  implicit none
  private
  public :: rrq_reference_r64, rrq_apply_r64, rrq_matrix_r64
  public :: rrq_har_r64, rrq_reserve_r64, rrq_density_r64, rrq_frame_r64, rrq_edge_r64, rrq_close_r64, rrq_close_matrix_r64
  type, public :: rrq_tables
    type(pg_tables) :: pg
    type(qa_tables) :: qa
    type(linepot_tables) :: linepot
    type(solidangle_tables) :: solidangle
    integer :: nmoment(13)=0
    integer :: nback(13)=0
    logical :: inplace(13)=.false.
    logical :: mean(13)=.false.
    real(r64), pointer, contiguous :: corners(:,:)=>null(),vr_w(:)=>null()
    real(r64), pointer, contiguous :: transfer(:,:,:)=>null(),cycle_jac(:,:,:)=>null(),child_jac(:,:,:)=>null()
    integer, pointer, contiguous :: cycle_vr(:,:)=>null()
    real(r64), pointer, contiguous :: edge_mid(:,:)=>null()
    real(r64), pointer, contiguous :: koorn_u(:,:)=>null(),koorn_v(:,:)=>null()
    real(r64), pointer, contiguous :: edge_p(:,:)=>null(),edge_dp(:,:)=>null()
    real(r64), pointer, contiguous :: dgl(:,:)=>null(),refine(:,:)=>null()
    type(rrq16_reference), pointer :: r16=>null()
    type(rrq8_reference), pointer :: r8=>null()
#ifdef RRQ_ORDER4
    type(rrq4_reference), pointer :: r4=>null()
#endif
  end type
  type, public :: rrq_work
    integer(int64), pointer, contiguous :: start(:)=>null()
    integer, pointer, contiguous :: ids(:)=>null()
    logical, pointer, contiguous :: self(:,:)=>null()
    real(r64), pointer, contiguous :: hx(:,:,:)=>null(),hnx(:,:,:)=>null(),hw(:,:)=>null()
    real(r64), pointer, contiguous :: hts(:,:,:)=>null(),hps(:,:,:)=>null(),hvert(:,:,:)=>null()
    real(r64), pointer, contiguous :: hxbd(:,:,:,:)=>null(),hxbd_deriv(:,:,:,:)=>null(),hsigma(:,:,:)=>null()
    real(r64), pointer, contiguous :: x(:,:,:)=>null(),nx(:,:,:)=>null(),w(:,:)=>null()
    real(r64), pointer, contiguous :: rho(:,:,:)=>null()
    integer, pointer, contiguous :: group(:)=>null()
    real(r64), pointer, contiguous :: frame(:,:)=>null(),qhat(:,:)=>null()
    real(r64), pointer, contiguous :: edge(:,:,:,:)=>null(),deriv(:,:,:,:)=>null()
    real(r64), pointer, contiguous :: f(:,:,:,:)=>null(),back(:,:)=>null()
    real(r64), pointer, contiguous :: fit(:,:)=>null()
    integer(int64), pointer, contiguous :: rfc(:,:)=>null()
    complex(r64), pointer, contiguous :: troot(:,:)=>null(),correction(:,:,:)=>null()
    real(r64), pointer, contiguous :: weff1(:,:,:)=>null(),weff3(:,:,:)=>null(),weff5(:,:,:)=>null()
    real(r64), pointer, contiguous :: moments(:,:,:)=>null()
    real(r64), pointer, contiguous :: omega(:)=>null()
    real(r64), pointer, contiguous :: uc(:,:,:)=>null(),u(:,:)=>null()
    real(r64), pointer, contiguous :: far(:,:)=>null(),near(:,:)=>null(),A(:,:)=>null()
    integer(int64), allocatable :: mid_ptr(:,:),mid_ids(:)
    real(r64), allocatable :: mid_pack(:,:,:)
    integer(int64), allocatable :: nclose(:),near_ids(:)
    complex(r64), allocatable :: tswap(:,:)
    real(r64), allocatable :: wswap(:,:,:)
    integer(int64) :: most(15)=0
    type(lp_work) :: lp
  end type
contains
  subroutine rrq_reference_r64(nv,ref,info)
    integer, intent(in) :: nv
    type(rrq_tables), intent(out) :: ref
    integer, intent(out) :: info
    integer :: k,l,r,one,two,slpn,sto(4),map(4)
    info=-2
    associate(pg=>ref%pg)
    pg%nv=nv
    select case(nv)
    case(136)
      allocate(ref%r16); call rrq16_reference_r64(ref%r16,info)
      pg%nlevel=3; pg%nlist=6
      pg%rule=spread([5,2,6,0,0,0],2,13)
      pg%mid=>ref%r16%mid; pg%neven=>ref%r16%neven; pg%nodd=>ref%r16%nodd; pg%pair_a=>ref%r16%pair_a; pg%pair_b=>ref%r16%pair_b
      pg%p_even=>ref%r16%mid_p_even; pg%p_odd=>ref%r16%mid_p_odd; pg%weight=>ref%r16%mid_w
      pg%p=>ref%r16%mid_p; pg%half=>ref%r16%half; pg%uv=>ref%r16%uv; pg%edge_mid=>ref%r16%edge_mid
      ref%transfer=>ref%r16%transfer; ref%cycle_vr=>ref%r16%cycle_vr; ref%cycle_jac=>ref%r16%cycle_jac
      ref%child_jac=>ref%r16%child_jac
      ref%corners=>ref%r16%corners; ref%vr_w=>ref%r16%vr_w; ref%koorn_u=>ref%r16%koorn_u; ref%koorn_v=>ref%r16%koorn_v
      ref%edge_p=>ref%r16%edge_p; ref%edge_dp=>ref%r16%edge_dp; ref%dgl=>ref%r16%dgl; ref%refine=>ref%r16%refine
      associate(l=>ref%linepot)
      l%nr=int(sum(ref%r16%nq)); l%ng=size(ref%r16%tgl); l%nroot=l%ng; l%nq=ref%r16%nq
      l%tgl=>ref%r16%tgl; l%wgl=>ref%r16%wgl; l%legmat=>ref%r16%legmat; l%wparam=>ref%r16%wparam; l%refine=>ref%r16%refine
      l%transform_hi=>ref%r16%transform_hi; l%transform_lo=>ref%r16%transform_lo
      l%power=[1,1,1,3,5, 1,1,1,3, 3,3,3,5]
      end associate
      associate(a=>ref%qa,b=>ref%r16)
      a%refxy=>b%refxy; a%poly2=>b%poly2; a%zref_inv=>b%zref_inv; a%dxi=>b%dxi; a%deta=>b%deta
      a%koorn_u_even=>b%koorn_u_even; a%koorn_u_odd=>b%koorn_u_odd; a%koorn_order=>b%koorn_order
      a%koorn_pair_a=>b%koorn_pair_a; a%koorn_pair_b=>b%koorn_pair_b
      end associate
      one=4*nv; two=4*nv; slpn=7*nv
      sto=[15*one+3*48,18*one,12*one+6*48,12*one+9*48]+3
      map=[11*nv+48,16*nv,17*nv+288,29*nv+336]+6
    case(36)
      allocate(ref%r8); call rrq8_reference_r64(ref%r8,info)
      pg%nlevel=2
      pg%rule=spread([1,2,0,0,0,0],2,13)
      pg%mid=>ref%r8%mid; pg%neven=>ref%r8%neven; pg%nodd=>ref%r8%nodd; pg%pair_a=>ref%r8%pair_a; pg%pair_b=>ref%r8%pair_b
      pg%p_even=>ref%r8%mid_p_even; pg%p_odd=>ref%r8%mid_p_odd; pg%weight=>ref%r8%mid_w
      pg%p=>ref%r8%mid_p; pg%q_even=>ref%r8%mid_q_even; pg%q_odd=>ref%r8%mid_q_odd
      pg%margin=ref%r8%margin; pg%uv=>ref%r8%uv; pg%edge_mid=>ref%r8%edge_mid
      ref%transfer=>ref%r8%transfer; ref%cycle_vr=>ref%r8%cycle_vr; ref%cycle_jac=>ref%r8%cycle_jac
      ref%child_jac=>ref%r8%child_jac
      ref%corners=>ref%r8%corners; ref%vr_w=>ref%r8%vr_w; ref%koorn_u=>ref%r8%koorn_u; ref%koorn_v=>ref%r8%koorn_v
      ref%edge_p=>ref%r8%edge_p; ref%edge_dp=>ref%r8%edge_dp; ref%dgl=>ref%r8%dgl; ref%refine=>ref%r8%refine
      associate(l=>ref%linepot)
      l%nr=int(sum(ref%r8%nq)); l%ng=size(ref%r8%tgl); l%nroot=l%ng; l%nq=ref%r8%nq
      l%tgl=>ref%r8%tgl; l%wgl=>ref%r8%wgl; l%legmat=>ref%r8%legmat; l%wparam=>ref%r8%wparam; l%refine=>ref%r8%refine
      l%transform_hi=>ref%r8%transform_hi; l%transform_lo=>ref%r8%transform_lo
      l%power=[1,1,1,3,5, 1,1,1,3, 3,1,3,5]
      end associate
      associate(a=>ref%qa,b=>ref%r8)
      a%fit_order=>b%fit_order
      a%koorn_u_even=>b%koorn_u_even; a%koorn_u_odd=>b%koorn_u_odd; a%koorn_order=>b%koorn_order
      a%koorn_pair_a=>b%koorn_pair_a; a%koorn_pair_b=>b%koorn_pair_b
      end associate
      one=4*100; two=4*121; slpn=one; sto=12*157+36*8
      map=785+6
#ifdef RRQ_ORDER4
    case(10)
      allocate(ref%r4); call rrq4_reference_r64(ref%r4,info)
      pg%nlevel=2
      pg%rule=spread([1,4,0,0,0,0],2,13)
      pg%mid=>ref%r4%mid; pg%neven=>ref%r4%neven; pg%nodd=>ref%r4%nodd; pg%pair_a=>ref%r4%pair_a; pg%pair_b=>ref%r4%pair_b
      pg%p_even=>ref%r4%mid_p_even; pg%p_odd=>ref%r4%mid_p_odd; pg%weight=>ref%r4%mid_w
      pg%p=>ref%r4%mid_p; pg%hermite=>ref%r4%mid_hermite; pg%hermite_even=>ref%r4%mid_hermite_even; pg%hermite_odd=>ref%r4%mid_hermite_odd
      pg%uv=>ref%r4%uv; pg%edge_mid=>ref%r4%edge_mid
      ref%transfer=>ref%r4%transfer; ref%cycle_vr=>ref%r4%cycle_vr; ref%cycle_jac=>ref%r4%cycle_jac
      ref%child_jac=>ref%r4%child_jac; ref%edge_mid=>ref%r4%edge_mid
      ref%corners=>ref%r4%corners; ref%vr_w=>ref%r4%vr_w; ref%koorn_u=>ref%r4%koorn_u; ref%koorn_v=>ref%r4%koorn_v
      ref%edge_p=>ref%r4%edge_p; ref%edge_dp=>ref%r4%edge_dp; ref%dgl=>ref%r4%dgl; ref%refine=>ref%r4%refine
      ref%mean(3:)=.true.
      ref%inplace(1)=.true.
      ref%nmoment=[4,4,4,10,16, 4,4,4,10, 10,4,10,20]
      associate(l=>ref%linepot)
      l%nroot=size(ref%r4%tgl); l%swap=l%nroot; l%level=l%swap+size(ref%r4%tgl8); l%nr=l%level
      l%ng=size(ref%r4%tgl8); l%nq=ref%r4%nq
      l%tgl=>ref%r4%tgl8; l%wgl=>ref%r4%wgl8; l%legmat=>ref%r4%legmat8; l%wparam=>ref%r4%wparam
      l%transform_hi=>ref%r4%transform_hi8; l%transform_lo=>ref%r4%transform_lo8
      l%power=[1,1,1,3,5, 1,1,1,3, 3,1,3,5]
      end associate
      ref%solidangle%uniform=>ref%r4%uniform
      ref%qa%edge_p=>ref%r4%edge_p; ref%qa%du=>ref%r4%du; ref%qa%dv=>ref%r4%dv
      one=4*nv; two=4*nv; slpn=one; sto=12*25+12*12+5*12; map=12
#endif
    end select
    if(info/=0)return
    do k=1,13
      do l=1,pg%nlevel(k)
        r=pg%rule(l,k)
        pg%first(l,k)=pg%n(k)
        pg%n(k)=pg%n(k)+int(pg%mid(r)-pg%mid(r-1))
        pg%last(l,k)=pg%n(k)
      end do
    end do
    pg%nlist=max(pg%nlist,pg%nlevel)
    pg%nptr=pg%nlist+3
    do k=1,13
      do l=1,pg%nlevel(k)
        pg%part(:,1,l,k)=[l,pg%first(l,k),pg%last(l,k)]
      end do
      if(pg%nlist(k)==pg%nlevel(k))cycle
      pg%part(:,1,6,k)=pg%part(:,1,3,k)
      associate(a=>pg%first(2,k),b=>pg%first(3,k),na=>(pg%last(2,k)-pg%first(2,k))/3,nb=>(pg%last(3,k)-pg%first(3,k))/3)
      do l=1,3
        pg%part(:,:,2+l,k)=reshape([3,b+nb*(l-1),b+nb*l, 2,a,a+na*(l-1), 2,a+na*l,a+3*na],[3,3])
      end do
      end associate
    end do
    pg%ngpu=pg%n
    call rrq_gpu_tables(nv,pg%gpu,pg%ngpu,ref%qa%ngpu)
    ref%qa%gpu=pg%gpu; ref%linepot%gpu=pg%gpu; ref%solidangle%gpu=pg%gpu
    end associate
    ref%linepot%nv=nv; ref%linepot%ncorr=2
    associate(l=>ref%linepot,a=>ref%solidangle)
    a%nv=nv; a%nr=l%nr; a%ng=l%ng; a%swap=l%swap; a%nq=l%nq; a%tgl=>l%tgl; a%wgl=>l%wgl; a%wparam=>l%wparam; a%legmat=>l%legmat
    a%transform_hi=>l%transform_hi; a%transform_lo=>l%transform_lo
    end associate
    associate(qa=>ref%qa)
    qa%nv=nv; qa%nr=ref%linepot%nr; qa%ng=ref%linepot%ng; qa%ncorr=ref%linepot%ncorr
    qa%nd=[1,1,1,1,1, 1,1,1,1, 3,3,3,3]
    qa%nf=merge(nv,1,rrq_helm)
    qa%nc=[1,3,1,3,6, 1,1,3,4, 3,3,3,3]
    qa%nbd=3*ref%linepot%nroot; qa%nroot=ref%linepot%nroot; qa%swap=ref%linepot%swap; qa%tgl=>ref%linepot%tgl; qa%wgl=>ref%linepot%wgl
    qa%nfit=[one,one,one+two,one,one, one,one+two,slpn,one, sto]*qa%nf
    qa%nmap=[one,slpn,one+two,one,one, one,one+two,slpn,one, map]*nv
    qa%koorn_u=>ref%koorn_u; qa%koorn_v=>ref%koorn_v
    ref%nback=[0,0,0,0,0, 2+2*nv,2+2*nv,6+2*nv,6+8*nv, 0,0,0,0]
    end associate
  end subroutine

  subroutine rrq_apply_r64(ikernel,zk,ref,m,tx,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,work,nout,pot, &
      info,tnx)
    integer, intent(in) :: ikernel
    complex(r64), intent(in) :: zk
    type(rrq_tables), intent(in) :: ref
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in), target :: self(m)
    integer, intent(in) :: nv
    real(r64), intent(in), target :: sx(3,nv),snx(3,nv),sw(nv),rts(3,nv),rps(3,nv),r_vert(3,3)
    integer, intent(in) :: ne
    real(r64), intent(in), target :: sxbd(3,ne,3),sxbd_deriv(3,ne,3)
    integer, intent(in) :: nin
    real(r64), intent(in), target :: sigma(nin,nv)
    type(rrq_work), intent(inout) :: work
    integer, intent(in) :: nout
    real(r64), intent(out), target :: pot(nout,m)
    integer, intent(out) :: info
    real(r64), intent(in), optional :: tnx(3,m)
    integer(int64), pointer, contiguous :: start(:)
    integer, pointer, contiguous :: hids(:)
    logical, pointer, contiguous :: pself(:),hself(:)
    real(r64), pointer, contiguous :: hx(:,:,:),hnx(:,:,:),hw(:,:),hts(:,:,:),hps(:,:,:),hvert(:,:,:)
    real(r64), pointer, contiguous :: hxbd(:,:,:,:),hxbd_deriv(:,:,:,:),hsigma(:,:,:)
    real(r64), pointer, contiguous :: u(:,:)
    integer(int64), target :: one(2)
    integer, target :: list(m)
    integer(int64) :: hm
    integer :: h,hne,i,n,nc,nd,nf,nh,nr

    one=[1_int64,m+1]; list=[(i,i=1,int(m))]
    call rrq_har_r64(ref,1,one,m,list,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,work, &
        nh,start,hm,hids,pself,hself,hx,hnx,hw,hts,hps,hvert,hne,hxbd,hxbd_deriv,hsigma,info)
    if(info/=0)return
    call rrq_reserve_r64(ikernel,ref,0,1,m,nin,nout,0,work,info)
    if(info/=0)return
    n=ref%pg%n(ikernel); nr=ref%linepot%nr; nd=ref%qa%nd(ikernel); nc=ref%qa%nc(ikernel)

    u=>pot
    associate(x=>work%x,nx=>work%nx,w=>work%w,rho=>work%rho,group=>work%group,f=>work%f,back=>work%back, &
        frame=>work%frame,qhat=>work%qhat,edge=>work%edge,deriv=>work%deriv,fit=>work%fit,rfc=>work%rfc,troot=>work%troot, &
        weff1=>work%weff1,weff3=>work%weff3,weff5=>work%weff5,correction=>work%correction, &
        nmoment=>ref%nmoment(ikernel),moments=>work%moments,omega=>work%omega,uc=>work%uc)
    do h=1,nh
      if(h==2)u(1:nout,1:m)=>work%u
      call pg_route_r64(ikernel,ref%pg,0,1,one,m,tx,self,hself(start(h):start(h+1)-1), &
          nv,hx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h),0,x,w,group,info,tnx, &
          work%mid_ptr,work%mid_ids)
      if(info/=0)return
      call pg_interpolate_r64(ikernel,ref%pg,0,1,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),nin,hsigma(:,:,h), &
          n,x,nx,w,rho,info,work%mid_ptr,work%mid_pack)
      if(info/=0)return

      call lp_direct_r64(ikernel,zk,ref%pg,0,1,one,m,tx,group,n,x,nx,w,nin,rho,work%lp,nout,u,info,tnx, &
          work%mid_ptr,work%mid_ids,work%mid_pack)
      if(info/=0)return
      if(h>1)pot=pot+u

      nf=ref%qa%nf(ikernel)
      call rrq_density_r64(ikernel,zk,ref,0,1,one,m,tx,group,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),nin,hsigma(:,:,h), &
          work%lp,nd,nf,f,back,info)
      if(info/=0)return
      call rrq_frame_r64(ikernel,ref,0,1,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),hvert(:,:,h),frame,qhat,info)
      if(info/=0)return
      call rrq_edge_r64(ref,0,1,nv,hx(:,:,h),hne,hxbd(:,:,:,h),hxbd_deriv(:,:,:,h),nr,edge,deriv,info)
      if(info/=0)return
      call qa_build_fit_r64(ikernel,ref%qa,0,1,frame,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h), &
          nr,edge,deriv,nd,nf,f,fit,info)
      if(info/=0)return

      call linepot_build_ssq_weights_r64(ikernel,ref%linepot,0,1,one,m,tx,group,nr,edge, &
          rfc,troot,weff1,weff3,weff5,correction,info, &
          work%tswap,work%wswap)
      if(info/=0)return
      call linepot_line3weights_uniform_refinement_r64(ikernel,ref%linepot,0,1,one,m,tx,group,nr,edge,rfc, &
          weff1,weff3,weff5,info)
      if(info/=0)return

      call solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref%solidangle,0,1,one,m,tx,self, &
          hself(start(h):start(h+1)-1),group,qhat,nr,edge,deriv,hvert(:,:,h:h),rfc,troot,weff1,weff3,weff5,nmoment,moments,omega,info, &
          work%tswap,work%wswap)
      if(info/=0)return

      call qa_translate_edge_integrand_r64(ikernel,ref%qa,0,1,one,m,tx,group,frame,qhat,nr,edge,deriv,nd,nf,fit, &
          rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,nc,uc,info,tnx, &
          nclose=work%nclose,near_ids=work%near_ids,tswap=work%tswap,wswap=work%wswap)
      if(info/=0)return

      call rrq_close_r64(ikernel,ref,0,1,one,m,group,frame,qhat,nc,nf,uc,back,nout,pot,info,work%nclose,work%near_ids)
      if(info/=0)return
    end do
    end associate
  end subroutine

  subroutine rrq_matrix_r64(ikernel,zk,ref,m,tx,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,work,nout,A,info,tnx)
    integer, intent(in) :: ikernel
    complex(r64), intent(in) :: zk
    type(rrq_tables), intent(in) :: ref
    integer(int64), intent(in) :: m
    real(r64), intent(in) :: tx(3,m)
    logical, intent(in), target :: self(m)
    integer, intent(in) :: nv
    real(r64), intent(in), target :: sx(3,nv),snx(3,nv),sw(nv),rts(3,nv),rps(3,nv),r_vert(3,3)
    integer, intent(in) :: ne
    real(r64), intent(in), target :: sxbd(3,ne,3),sxbd_deriv(3,ne,3)
    integer, intent(in) :: nin
    type(rrq_work), intent(inout) :: work
    integer, intent(in) :: nout
    real(r64), target, intent(inout) :: A(nout*m,nin*nv/merge(2,1,rrq_helm(ikernel)))
    integer, intent(out) :: info
    real(r64), intent(in), optional :: tnx(3,m)
    integer(int64), pointer, contiguous :: start(:)
    integer, pointer, contiguous :: hids(:)
    logical, pointer, contiguous :: pself(:),hself(:)
    real(r64), pointer, contiguous :: hx(:,:,:),hnx(:,:,:),hw(:,:),hts(:,:,:),hps(:,:,:),hvert(:,:,:)
    real(r64), pointer, contiguous :: hxbd(:,:,:,:),hxbd_deriv(:,:,:,:),hP(:,:,:)
    real(r64), target :: eye(nv,nv)
    real(r64), pointer, contiguous :: rows(:,:)
    logical :: inplace
    real(r64) :: none(0,nv),rho(0,nv)
    integer(int64), target :: one(2)
    integer, target :: list(m)
    integer(int64) :: hm
    integer :: h,hne,i,n,nc,nh,nr

    eye=0; do i=1,nv; eye(i,i)=1; end do
    one=[1_int64,m+1]; list=[(i,i=1,int(m))]
    call rrq_har_r64(ref,1,one,m,list,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nv,eye,work, &
        nh,start,hm,hids,pself,hself,hx,hnx,hw,hts,hps,hvert,hne,hxbd,hxbd_deriv,hP,info)
    if(info/=0)return
    call rrq_reserve_r64(ikernel,ref,0,1,m,nin,nout,nout*size(A,2),work,info)
    if(info/=0)return
    n=ref%pg%n(ikernel); nr=ref%linepot%nr; nc=ref%qa%nc(ikernel)

    inplace=nh==1.and.ref%inplace(ikernel)
    if(inplace)then
      rows=>A
    else
      rows=>work%far
      A=0
    end if
    associate(x=>work%x,nx=>work%nx,w=>work%w,group=>work%group, &
        frame=>work%frame,qhat=>work%qhat,edge=>work%edge,deriv=>work%deriv,fit=>work%fit,rfc=>work%rfc,troot=>work%troot, &
        weff1=>work%weff1,weff3=>work%weff3,weff5=>work%weff5,correction=>work%correction, &
        nmoment=>ref%nmoment(ikernel),moments=>work%moments,omega=>work%omega,near=>work%near)
    do h=1,nh
      call pg_route_r64(ikernel,ref%pg,0,1,one,m,tx,self,hself(start(h):start(h+1)-1), &
          nv,hx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h),0,x,w,group,info,tnx, &
          work%mid_ptr,work%mid_ids)
      if(info/=0)return
      call pg_interpolate_r64(ikernel,ref%pg,0,1,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),0,none,n,x,nx,w,rho,info, &
          work%mid_ptr,work%mid_pack)
      if(info/=0)return

      call lp_paired_matrix_r64(ikernel,zk,ref%pg,0,1,one,m,tx,group,n,x,nx,w,nin,work%lp,nout,rows,info,tnx, &
          work%mid_ptr,work%mid_ids,work%mid_pack)
      if(info/=0)return

      call rrq_frame_r64(ikernel,ref,0,1,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),hvert(:,:,h),frame,qhat,info)
      if(info/=0)return
      call rrq_edge_r64(ref,0,1,nv,hx(:,:,h),hne,hxbd(:,:,:,h),hxbd_deriv(:,:,:,h),nr,edge,deriv,info)
      if(info/=0)return
      call qa_build_fit_map_r64(ikernel,ref%qa,0,1,frame,nv,hx(:,:,h),hnx(:,:,h),hts(:,:,h),hps(:,:,h),hvert(:,:,h), &
          nr,edge,deriv,nin,fit,info)
      if(info/=0)return

      call linepot_build_ssq_weights_r64(ikernel,ref%linepot,0,1,one,m,tx,group,nr,edge, &
          rfc,troot,weff1,weff3,weff5,correction,info, &
          work%tswap,work%wswap)
      if(info/=0)return
      call linepot_line3weights_uniform_refinement_r64(ikernel,ref%linepot,0,1,one,m,tx,group,nr,edge,rfc, &
          weff1,weff3,weff5,info)
      if(info/=0)return

      call solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref%solidangle,0,1,one,m,tx,self, &
          hself(start(h):start(h+1)-1),group,qhat,nr,edge,deriv,hvert(:,:,h:h),rfc,troot,weff1,weff3,weff5,nmoment,moments,omega,info, &
          work%tswap,work%wswap)
      if(info/=0)return

      call qa_edge_translate_r64(ikernel,ref%qa,0,1,one,m,tx,group,frame,qhat,nr,edge,deriv,nin,fit, &
          rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,nc,near,info,tnx,work%nclose,work%near_ids, &
          work%tswap,work%wswap)
      if(info/=0)return

      call rrq_close_matrix_r64(ikernel,zk,ref,0,1,one,m,tx,group,frame,qhat,nv,hx(:,:,h),hnx(:,:,h),hw(:,h),hP(:,:,h), &
          nin,work%lp,work%far,nc,near,nout,A,info,work%nclose,work%near_ids,inplace)
      if(info/=0)return
    end do
    end associate
  end subroutine

  subroutine rrq_har_r64(ref,npatches,local_start,m,ids,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,work, &
      nh,start,hm,hids,pself,hself,hx,hnx,hw,hts,hps,hvert,hne,hxbd,hxbd_deriv,hsigma,info)
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: npatches
    integer(int64), intent(in), target :: local_start(npatches+1)
    integer(int64), intent(in) :: m
    integer, intent(in), target :: ids(m)
    logical, intent(in), target :: self(m)
    integer, intent(in) :: nv
    real(r64), intent(in), target :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
    real(r64), intent(in), target :: rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
    integer, intent(in) :: ne
    real(r64), intent(in), target :: sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches)
    integer, intent(in) :: nin
    real(r64), intent(in), target :: sigma(nin,nv,npatches)
    type(rrq_work), intent(inout) :: work
    integer, intent(out) :: nh
    integer(int64), pointer, contiguous, intent(out) :: start(:)
    integer(int64), intent(out) :: hm
    integer, pointer, contiguous, intent(out) :: hids(:)
    logical, pointer, contiguous, intent(out) :: pself(:),hself(:)
    real(r64), pointer, contiguous, intent(out) :: hx(:,:,:),hnx(:,:,:),hw(:,:),hts(:,:,:),hps(:,:,:),hvert(:,:,:)
    integer, intent(out) :: hne
    real(r64), pointer, contiguous, intent(out) :: hxbd(:,:,:,:),hxbd_deriv(:,:,:,:),hsigma(:,:,:)
    integer, intent(out) :: info
    integer, parameter :: maxpanel=16
    real(r64), parameter :: har_angle=40._r64,har_eta=0.20_r64,har_normal_gap=2*sin(har_angle*acos(-1._r64)/360)
    real(r64) :: geo(9+nin,nv,maxpanel)
    real(r64), allocatable :: pieces(:,:,:),more(:,:,:)
    real(r64) :: u(3),v(3),n(3),area,at(9,3),normal(3,3),gap2(3),chord2(3),ratio(maxpanel),eta(maxpanel),height(136)
    real(r64) :: jac(2,2),leaf_uv(2,3,maxpanel),tri(2,3),orient
    integer :: npanel(npatches),longest(maxpanel),b,cuts,e,first,h,i,j,k,p,q
    cuts=0
    do p=1,npatches
      npanel(p)=1; info=-1
      do i=1,nv
        geo(1:3,i,1)=sx(:,i,p)-sx(:,1,p); geo(4:6,i,1)=rts(:,i,p); geo(7:9,i,1)=rps(:,i,p)
      end do
      i=1
      leaf_uv(:,:,1)=reshape([0,0,1,0,0,1],[2,3])
      do while(npanel(p)<maxpanel)
        do b=1,min(npanel(p),2)
          q=merge(i,npanel(p),b==1)
          at=0
          do k=1,3
            do j=1,nv
              at(:,k)=at(:,k)+ref%corners(k,j)*geo(:9,j,q)
            end do
          end do
          do k=1,3
            u=at(4:6,k); v=at(7:9,k)
            n=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]; area=norm2(n)
            if(.not.ieee_is_finite(area).or.area<=0)return
            normal(:,k)=n/area
          end do
          do k=1,3
            j=mod(k+1,3)+1
            gap2(k)=sum((normal(:,k)-normal(:,j))**2)
            chord2(k)=sum((at(1:3,k)-at(1:3,j))**2)
          end do
          if(.not.all(ieee_is_finite(chord2)).or.minval(chord2)<=0)return
          longest(q)=maxloc(chord2,dim=1)
          ratio(q)=sqrt(maxval(gap2))/har_normal_gap
          u=at(1:3,2)-at(1:3,1); v=at(1:3,3)-at(1:3,1)
          n=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]; area=norm2(n)
          if(.not.ieee_is_finite(area).or.area<=0)return
          n=n/area
          do j=1,nv
            height(j)=dot_product(n,geo(1:3,j,q)-at(1:3,1))
          end do
          eta(q)=maxval(abs(height(:nv)))
          if(associated(ref%edge_mid))then
            u=0
            do j=1,nv
              u=u+ref%edge_mid(:,j)*height(j)
            end do
            eta(q)=max(eta(q),maxval(abs(u)))
          end if
          eta(q)=eta(q)*sqrt(chord2(longest(q)))/area
          if(.not.ieee_is_finite(eta(q)))return
        end do

        i=maxloc(ratio(:npanel(p)),dim=1)
        if(ratio(i)<=1)then
          i=maxloc(eta(:npanel(p)),dim=1)
          if(eta(i)<=har_eta)exit
        end if
        if(npanel(p)==1)geo(10:,:,1)=sigma(:,:,p)

        halves: block
        real(r64) :: samples(9+nin,nv),t(3,nv)
        e=longest(i); samples=geo(:,ref%cycle_vr(:,e),i); tri=leaf_uv(:,cshift([1,2,3],e-1),i)
        first=2*nearest_cut(nv,ref%pg%uv,tri)-1
        npanel(p)=npanel(p)+1
        do b=first,first+1
          q=merge(i,npanel(p),b==first)
          leaf_uv(:,:,q)=tri; leaf_uv(:,merge(3,1,b==first),q)=(1-pg_cuts((b+1)/2))*tri(:,3)+pg_cuts((b+1)/2)*tri(:,1)
          geo(:,:,q)=matmul(samples,transpose(ref%transfer(:,:,b)))
          jac=matmul(ref%cycle_jac(:,:,e),ref%child_jac(:,:,b))
          t=geo(4:6,:,q)
          geo(4:6,:,q)=jac(1,1)*t+jac(2,1)*geo(7:9,:,q)
          geo(7:9,:,q)=jac(1,2)*t+jac(2,2)*geo(7:9,:,q)
        end do
        end block halves
      end do
      info=0
      if(npanel(p)==1)cycle
      if(cuts==0)allocate(pieces(9+nin,nv,0))
      if(cuts+npanel(p)>size(pieces,3))then
        allocate(more(9+nin,nv,2*(cuts+npanel(p)))); more(:,:,:cuts)=pieces(:,:,:cuts)
        call move_alloc(more,pieces)
      end if
      pieces(:,:,cuts+1:cuts+npanel(p))=geo(:,:,:npanel(p)); cuts=cuts+npanel(p)
    end do

    nh=sum(npanel); hne=ne
    hm=sum(npanel*(local_start(2:)-local_start(:npatches)))
    if(cuts==0)then
      start=>local_start; hids=>ids; pself=>self; hself=>self
      hx=>sx; hnx=>snx; hw=>sw; hts=>rts; hps=>rps; hvert=>r_vert; hxbd=>sxbd; hxbd_deriv=>sxbd_deriv; hsigma=>sigma
      return
    end if
    if(associated(work%start))then
      if(size(work%start)<=nh.or.size(work%ids,kind=int64)<hm)deallocate(work%start,work%ids)
    end if
    if(.not.associated(work%start))allocate(work%start(nh+1),work%ids(hm))
    start=>work%start(:nh+1); hids=>work%ids(:hm)
    if(associated(work%hx))deallocate(work%self,work%hx,work%hnx,work%hw,work%hts,work%hps,work%hvert,work%hxbd,work%hxbd_deriv, &
        work%hsigma)
    allocate(work%self(hm,2),work%hx(3,nv,nh),work%hnx(3,nv,nh),work%hw(nv,nh),work%hts(3,nv,nh),work%hps(3,nv,nh), &
        work%hvert(3,3,nh),work%hxbd(3,ne,3,nh),work%hxbd_deriv(3,ne,3,nh),work%hsigma(nin,nv,nh))
    pself=>work%self(:,1); hself=>work%self(:,2); hx=>work%hx; hnx=>work%hnx; hw=>work%hw; hts=>work%hts; hps=>work%hps
    hvert=>work%hvert; hxbd=>work%hxbd; hxbd_deriv=>work%hxbd_deriv; hsigma=>work%hsigma
    h=0; cuts=0; start(1)=1
    do p=1,npatches
      orient=0
      if(npanel(p)>1)then
        do i=1,nv
          u=rts(:,i,p); v=rps(:,i,p)
          orient=orient+dot_product([u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)],snx(:,i,p))
        end do
        if(.not.ieee_is_finite(orient).or.abs(orient)<=0)info=-1
        if(info/=0)return
        orient=sign(1._r64,orient)
      end if
      do k=1,npanel(p)
        h=h+1
        start(h+1)=start(h)+local_start(p+1)-local_start(p)
        associate(a=>start(h),b=>start(h+1)-1,c=>local_start(p),d=>local_start(p+1)-1)
        hids(a:b)=ids(c:d); pself(a:b)=self(c:d)
        hself(a:b)=self(c:d).and.npanel(p)==1
        end associate
        if(npanel(p)==1)then
          hx(:,:,h)=sx(:,:,p); hnx(:,:,h)=snx(:,:,p); hw(:,h)=sw(:,p); hts(:,:,h)=rts(:,:,p); hps(:,:,h)=rps(:,:,p)
          hvert(:,:,h)=r_vert(:,:,p); hxbd(:,:,:,h)=sxbd(:,:,:,p); hxbd_deriv(:,:,:,h)=sxbd_deriv(:,:,:,p)
          hsigma(:,:,h)=sigma(:,:,p)
          cycle
        end if
        cuts=cuts+1
        hts(:,:,h)=pieces(4:6,:,cuts); hps(:,:,h)=pieces(7:9,:,cuts); hsigma(:,:,h)=pieces(10:,:,cuts)
        do i=1,nv
          u=hts(:,i,h); v=hps(:,i,h)
          n=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
          if(.not.ieee_is_finite(norm2(n)).or.norm2(n)<=0)info=-1
          if(info/=0)return
          hx(:,i,h)=pieces(1:3,i,cuts)+sx(:,1,p); hnx(:,i,h)=n*(orient/norm2(n)); hw(i,h)=norm2(n)
        end do
        hw(:,h)=hw(:,h)*ref%vr_w
        hvert(:,:,h)=matmul(pieces(1:3,:,cuts),transpose(ref%corners))+spread(sx(:,1,p),2,3)
        if(ne==0)cycle
        block
          real(r64) :: edge(3,ref%linepot%nr,3),deriv(3,ref%linepot%nr,3),none(3,0,3)
          call rrq_edge_r64(ref,0,1,nv,hx(:,:,h),0,none,none,ref%linepot%nr,edge,deriv,info)
          if(info/=0)return
          hxbd(:,:,:,h)=edge(:,:ne,:); hxbd_deriv(:,:,:,h)=deriv(:,:ne,:)
        end block
      end do
    end do
  end subroutine

  subroutine rrq_reserve_r64(ikernel,ref,device,npatches,m,nin,nout,na,work,info)
    integer, intent(in) :: ikernel
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: m
    integer, intent(in) :: nin,nout,na
    type(rrq_work), intent(inout) :: work
    integer, intent(out) :: info
    integer(int64) :: need(15)
    type(c_ptr) :: p(13)
    info=0
    associate(qa=>ref%qa,k=>ikernel,most=>work%most)
    need=[int(npatches,int64),m,int(ref%pg%n(k),int64),int(nin,int64),int(nout,int64), &
        int(qa%nd(k),int64)*qa%nv*qa%nf(k),int(ref%nback(k),int64),int(merge(qa%nmap(k),qa%nfit(k),na>0),int64), &
        int(qa%nc(k),int64)*qa%nf(k),int(na,int64),merge(int(qa%nc(k),int64)*qa%nd(k)*qa%nv,0_int64,na>0), &
        int(qa%ng,int64),int(ref%nmoment(k),int64),int(ref%pg%nptr(k),int64),0_int64]
    if(qa%nv==10.and.k==1)need(15)=1+merge(ref%pg%n(k),0,na==0)
    if(all(need<=most).and.associated(work%x))return
    if(associated(work%x).and.all(most>=0))deallocate(work%x,work%nx,work%w,work%rho,work%group,work%frame,work%qhat, &
        work%edge,work%deriv,work%f,work%back,work%fit,work%rfc,work%troot,work%correction,work%weff1,work%weff3,work%weff5, &
        work%moments,work%omega,work%uc,work%u,work%far,work%near,work%A)
    if(allocated(work%nclose))deallocate(work%nclose,work%near_ids)
    if(allocated(work%tswap))deallocate(work%tswap,work%wswap)
    if(allocated(work%mid_ptr))deallocate(work%mid_ptr,work%mid_ids,work%mid_pack)
    if(device/=0)then
      most=-1; nullify(work%x); info=-3
      if(na==0)call rrq_gpu_reserve(k,qa%nv,npatches,m,nin,nout,ref%pg%ngpu(k),ref%nback(k),int(need(9)),qa%ngpu(k),p,info)
      if(info/=0)return
      associate(np=>need(1),n=>need(3),nr=>int(qa%nr,int64),ng=>need(12))
      call c_f_pointer(p(1),work%x,[3_int64,n,np]); call c_f_pointer(p(1),work%w,[n,np])
      call c_f_pointer(p(1),work%rho,[need(4),n,np])
      call c_f_pointer(p(2),work%nx,[3_int64,n,np]); call c_f_pointer(p(2),work%frame,[13_int64,np])
      call c_f_pointer(p(2),work%qhat,[3_int64,np]); call c_f_pointer(p(2),work%edge,[3_int64,nr,3_int64,np])
      call c_f_pointer(p(2),work%deriv,[3_int64,nr,3_int64,np])
      call c_f_pointer(p(3),work%group,[m]); call c_f_pointer(p(4),work%u,[need(5),m])
      call c_f_pointer(p(5),work%f,[need(6),1_int64,1_int64,np]); call c_f_pointer(p(6),work%back,[need(7),m])
      call c_f_pointer(p(7),work%fit,[need(8),np])
      call c_f_pointer(p(8),work%rfc,[3_int64,m]); call c_f_pointer(p(11),work%troot,[3_int64,m])
      call c_f_pointer(p(8),work%correction,[int(qa%ncorr,int64),3_int64,m])
      call c_f_pointer(p(12),work%weff1,[ng,3_int64,m]); call c_f_pointer(p(13),work%weff3,[ng,3_int64,m])
      call c_f_pointer(p(8),work%weff5,[ng,3_int64,m])
      call c_f_pointer(p(9),work%moments,[0_int64,3_int64,m])
      call c_f_pointer(p(9),work%omega,[m]); call c_f_pointer(p(10),work%uc,[need(9),1_int64,m])
      end associate
      return
    end if
    most=max(most,need)
    associate(np=>most(1),mt=>most(2),n=>most(3),nr=>int(qa%nr,int64),ng=>most(12))
    if(qa%nv==10)allocate(work%tswap(3,mt),work%wswap(ng,3,mt),stat=info)
    if(info/=0)return
    if(most(14)>0)then
      allocate(work%mid_ptr(0:most(14)-1,np),work%mid_ids(mt),work%mid_pack(8,0:most(15)-1,np),stat=info)
      if(info/=0)return
    end if
    allocate(work%x(3,n,np),work%nx(3,n,np),work%w(n,np),work%rho(most(4),n,np),work%group(mt),work%frame(13,np),work%qhat(3,np), &
        work%nclose(np),work%near_ids(mt),work%edge(3,nr,3,np),work%deriv(3,nr,3,np),work%f(most(6),1,1,np),work%back(most(7),mt),work%fit(most(8),np), &
        work%rfc(3,mt),work%troot(3,mt),work%correction(qa%ncorr,3,mt),work%weff1(ng,3,mt),work%weff3(ng,3,mt),work%weff5(ng,3,mt), &
        work%omega(mt),work%uc(most(9),1,mt),work%u(most(5),mt),work%far(most(10),mt),work%near(most(11),mt),work%A(most(10),mt), &
        work%moments(most(13),3,mt),stat=info)
    end associate
    end associate
  end subroutine

  subroutine rrq_density_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,nv,sx,snx,sw,nin,sigma,work,nd,nf,f,back, &
      info)
    integer, intent(in) :: ikernel
    complex(r64), intent(in) :: zk
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m
    real(r64), intent(in) :: tx(3,m)
    integer, intent(in) :: group(m),nv
    real(r64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
    integer, intent(in) :: nin
    real(r64), intent(in) :: sigma(nin,nv,npatches)
    type(lp_work), intent(inout) :: work
    integer, intent(in) :: nd
    integer, intent(inout) :: nf
    real(r64), intent(inout) :: f(nd,nv,nf,npatches),back(ref%nback(ikernel),m)
    integer, intent(out) :: info
    if(device/=0)then
      call rrq_gpu_density_r64(ikernel,zk,nv,npatches,local_start,m,tx,group,sx,sigma,f,back,info)
      return
    end if
    if(rrq_helm(ikernel))then
      call lp_helm3d_density_r64(ikernel,zk,ref%corners,ref%koorn_u,ref%koorn_v,device,npatches,local_start,m,tx,group,nv, &
          sx,snx,sw,cmplx(sigma(1,:,:),sigma(2,:,:),r64),work%factors(:,7),nf,f,ref%nback(ikernel),back,info)
      return
    end if
    info=0
    f(:,:,1,:)=sigma
  end subroutine

  subroutine rrq_frame_r64(ikernel,ref,device,npatches,nv,sx,snx,sw,r_vert,frame,qhat,info)
    integer, intent(in) :: ikernel
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches,nv
    real(r64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches),r_vert(3,3,npatches)
    real(r64), intent(out) :: frame(13,npatches),qhat(3,npatches)
    integer, intent(out) :: info
    real(r64), parameter :: offset_factor=1.25_r64
    real(r64) :: c(3),u(3),v(3),e1(3),e2(3),e3(3),lowest,mean,height
    integer :: i,p
    info=0
    if(device/=0)return
    do p=1,npatches
      qhat(:,p)=sum(snx(:,:,p),dim=2)
      qhat(:,p)=qhat(:,p)/norm2(qhat(:,p))
      c=sum(r_vert(:,:,p),dim=2)/3
      u=r_vert(:,2,p)-r_vert(:,1,p)
      v=r_vert(:,3,p)-r_vert(:,1,p)
      e3=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
      e3=e3/norm2(e3)
      e1=r_vert(:,1,p)-c
      if(ref%mean(ikernel))then
        e3=sign(1._r64,dot_product(qhat(:,p),e3))*qhat(:,p)
        e1=e1-dot_product(e1,e3)*e3
      end if
      e1=e1/norm2(e1)
      e2=[e3(2)*e1(3)-e3(3)*e1(2),e3(3)*e1(1)-e3(1)*e1(3),e3(1)*e1(2)-e3(2)*e1(1)]
      lowest=huge(1._r64); mean=0
      do i=1,nv
        height=dot_product(e3,sx(:,i,p)-c)
        lowest=min(lowest,height)
        mean=mean+height/nv
      end do
      if(ref%mean(ikernel))then
        c=c+mean*e3
      else
        c=c-offset_factor*max(0._r64,-lowest)*e3
      end if
      frame(:,p)=[e1(1),e2(1),e3(1),e1(2),e2(2),e3(2),e1(3),e2(3),e3(3),c,offset_factor/sqrt(2*sum(sw(:,p)))]
    end do
  end subroutine

  subroutine rrq_edge_r64(ref,device,npatches,nv,sx,ne,sxbd,sxbd_deriv,nr,edge,deriv,info)
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches,nv
    real(r64), intent(in) :: sx(3,nv,npatches)
    integer, intent(in) :: ne
    real(r64), intent(in) :: sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches)
    integer, intent(in) :: nr
    real(r64), intent(out) :: edge(3,nr,3,npatches),deriv(3,nr,3,npatches)
    integer, intent(out) :: info
    external :: dgemm
    real(r64) :: src(3,136),base(3,48),tangent(3,48),u(3),v(3)
    real(r64), allocatable :: levels(:,:)
    integer :: e,g,i,k,n,first,last,p
    info=0
    if(device/=0)return
    associate(l=>ref%linepot)
    g=l%nroot
    if(ne/=0.and.ne/=g.and.ne/=nr)info=-2
    if(info/=0)return
    n=nr-merge(g,l%level,l%level==0)
    if(n>0)levels=ref%refine(size(ref%refine,1)-n+1:,:)
    do p=1,npatches
      if(ne==nr)then
        edge(:,:,:,p)=sxbd(:,:,:,p); deriv(:,:,:,p)=sxbd_deriv(:,:,:,p)
        cycle
      end if
      if(ne==g)then
        do e=1,3
          do i=1,g
            base(:,(e-1)*g+i)=sxbd(:,i,e,p)-sx(:,1,p); tangent(:,(e-1)*g+i)=sxbd_deriv(:,i,e,p)
          end do
        end do
      else
        do i=1,nv
          src(:,i)=sx(:,i,p)-sx(:,1,p)
        end do
        call dgemm('N','T',3,3*g,nv,1._r64,src,3,ref%edge_p,3*g,0._r64,base,3)
        call dgemm('N','T',3,3*g,nv,1._r64,src,3,ref%edge_dp,3*g,0._r64,tangent,3)
      end if
      do e=1,3
        first=(e-1)*g+1; last=e*g
        edge(:,:g,e,p)=base(:,first:last); deriv(:,:g,e,p)=tangent(:,first:last)
#ifdef RRQ_ORDER4
        if(l%swap>0)then
          do i=1,8
            u=0; v=0
            do k=1,4
              u=u+ref%r4%hermite8(i,k)*base(:,first+k-1)+ref%r4%hermite8(i,4+k)*tangent(:,first+k-1)
              v=v+ref%r4%dhermite8(i,k)*base(:,first+k-1)+ref%r4%dhermite8(i,4+k)*tangent(:,first+k-1)
            end do
            edge(:,g+i,e,p)=u; deriv(:,g+i,e,p)=v
          end do
        end if
#endif
        if(n>0)then
          call dgemm('N','T',3,n,size(l%tgl),1._r64,edge(1,l%swap+1,e,p),3,levels,n,0._r64,edge(1,nr-n+1,e,p),3)
          call dgemm('N','T',3,n,size(l%tgl),1._r64,deriv(1,l%swap+1,e,p),3,levels,n,0._r64,deriv(1,nr-n+1,e,p),3)
        end if
        do i=1,nr
          edge(:,i,e,p)=edge(:,i,e,p)+sx(:,1,p)
        end do
        if(ne==g)edge(:,:g,e,p)=sxbd(:,:,e,p)
      end do
    end do
    end associate
  end subroutine

  subroutine rrq_close_r64(ikernel,ref,device,npatches,local_start,m,group,frame,qhat,nc,nf,uc,back,nout,pot,info, &
      nclose,near_ids)
    integer, intent(in) :: ikernel
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m
    integer, intent(in) :: group(m)
    real(r64), intent(in) :: frame(13,npatches),qhat(3,npatches)
    integer, intent(in) :: nc,nf
    real(r64), intent(in) :: uc(nc,nf,m),back(ref%nback(ikernel),m)
    integer, intent(in) :: nout
    real(r64), intent(inout) :: pot(nout,m)
    integer, intent(inout) :: info
    integer(int64), optional, intent(in) :: nclose(npatches),near_ids(m)
    integer, parameter :: hrow(6)=[1,1,1,2,2,3],hcol(6)=[1,2,3,2,3,3]
    integer, parameter :: scale(13)=[0,0,-1,1,2, 0,-1,0,1, 0,-1,0,1]
    real(r64) :: rot(3,3),h(3,3),z(3,2),dz(3,2),factor
    integer(int64) :: j,k
    integer :: b,i,l,p
    if(device/=0)then
      call rrq_gpu_close_r64(ikernel,ref%qa%nv,npatches,local_start,m,group,frame,uc,back,pot,info)
      return
    end if
    info=0
    do p=1,npatches
      rot(:,1)=frame(1:3,p); rot(:,2)=frame(4:6,p); rot(:,3)=frame(7:9,p)
      factor=frame(13,p)**scale(ikernel)
      j=local_start(p)-1
      do k=local_start(p),local_start(p+1)-1
        if(present(near_ids))then
          if(k==local_start(p)+nclose(p))exit
          j=near_ids(k)
        else
          i=findloc(group(j+1:local_start(p+1)-1)>=3,.true.,dim=1)
          if(i==0)exit
          j=j+i
        end if
        if(rrq_helm(ikernel))then
          z=0; dz=0; b=nout
          if(nc==4)then
            do i=1,nf
              do l=1,2
                z(:,l)=z(:,l)+back(b+l,k)*uc(:3,i,k)
                dz(:,l)=dz(:,l)+back(b+2+l:b+6+l:2,k)*uc(4,i,k)
              end do
              b=b+8
            end do
          else
            do i=1,nf
              do l=1,2
                z(:nc,l)=z(:nc,l)+back(b+l,k)*uc(:,i,k)
              end do
              b=b+2
            end do
          end if
          do l=1,2
            if(nc>1)z(:,l)=z(1,l)*rot(1,:)+z(2,l)*rot(2,:)+z(3,l)*rot(3,:)
            pot(l::2,j)=pot(l::2,j)+back(l:nout:2,k)+factor*z(:nout/2,l)+dz(:nout/2,l)
          end do
          cycle
        end if
        select case(nc)
        case(1)
          pot(1,j)=pot(1,j)+factor*uc(1,1,k)
        case(3)
          pot(:,j)=pot(:,j)+factor*(uc(1,1,k)*rot(1,:)+uc(2,1,k)*rot(2,:)+uc(3,1,k)*rot(3,:))
        case(6)
          do l=1,6
            h(hrow(l),hcol(l))=uc(l,1,k); h(hcol(l),hrow(l))=uc(l,1,k)
          end do
          h=matmul(transpose(rot),matmul(h,rot))
          do l=1,6
            pot(l,j)=pot(l,j)+factor*h(hrow(l),hcol(l))
          end do
        end select
      end do
    end do
  end subroutine

  subroutine rrq_close_matrix_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,frame,qhat,nv,sx,snx,sw,P,nin, &
      work,far,nc,near,nout,A,info,nclose,near_ids,inplace)
    integer, intent(in) :: ikernel
    complex(r64), intent(in) :: zk
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m
    real(r64), intent(in) :: tx(3,m)
    integer, intent(in) :: group(m)
    real(r64), intent(in) :: frame(13,npatches),qhat(3,npatches)
    integer, intent(in) :: nv
    real(r64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
    real(r64), intent(in) :: P(nv,nv,npatches)
    integer, intent(in) :: nin
    type(lp_work), intent(inout) :: work
    real(r64), intent(in) :: far(nout*nin*nv/merge(2,1,rrq_helm(ikernel))*m)
    integer, intent(in) :: nc
    real(r64), intent(in) :: near(nc,ref%qa%nd(ikernel),nv,m)
    integer, intent(in) :: nout
    real(r64), intent(inout) :: A(nout*nin*nv/merge(2,1,rrq_helm(ikernel))*m)
    integer, intent(inout) :: info
    integer(int64), optional, intent(in) :: nclose(npatches),near_ids(m)
    logical, optional, intent(in) :: inplace
    integer, parameter :: batch=128
    integer, parameter :: hrow(6)=[1,1,1,2,2,3],hcol(6)=[1,2,3,2,3,3]
    integer, parameter :: scale(13)=[0,0,-1,1,2, 0,-1,0,1, 0,-1,0,1]
    real(r64), allocatable :: rows(:),turned(:),lap(:)
    complex(r64), allocatable :: z(:)
    real(r64) :: rot(3,3),turn(6,6),factor,b(3,3),v(4),txc(3,batch)
    integer(int64) :: at,first,i,j,k,ld,mt,row
    integer :: c,d,l,nd,nt,q,s,ids(batch)
    logical :: cut,started
    real(r64), parameter :: eye(3,3)=reshape([1,0,0, 0,1,0, 0,0,1],[3,3])
    external :: dgemm
    info=-3
    if(device/=0)return
    info=0
    started=.false.
    if(present(inplace))started=inplace
    if(started)then
      info=-1
      if(.not.ref%inplace(ikernel).or..not.present(nclose).or..not.present(near_ids))return
      info=0
      do q=1,npatches
        first=local_start(q); mt=local_start(q+1)-first
        do l=1,nv
          at=(nv-1)*(first-1)+mt*(l-1)
          do k=first,first+nclose(q)-1
            A(at+near_ids(k))=near(1,1,l,k)
          end do
        end do
      end do
      return
    end if
    nd=ref%qa%nd(ikernel); s=nout*nd*nv
    allocate(rows(s*batch),turned(s*batch))
    if(rrq_helm(ikernel))allocate(lap(nc*nv*batch),z(nout/2*nv*batch))
    do q=1,npatches
      first=local_start(q); mt=local_start(q+1)-first; at=s*(first-1); ld=nout*nd*mt
      if(mt==0)cycle
      k=first-1
      cut=sum(abs(P(:,:,q)))/=nv.or.any([(P(l,l,q)/=1,l=1,nv)])
      if(cut)then
        call dgemm('N','T',int(ld),nv,nv,1._r64,far(at+1),int(ld),P(1,1,q),nv,1._r64,A(at+1),int(ld))
      else
        A(at+1:at+ld*nv)=A(at+1:at+ld*nv)+far(at+1:at+ld*nv)
      end if

      rot(:,1)=frame(1:3,q); rot(:,2)=frame(4:6,q); rot(:,3)=frame(7:9,q)
      factor=frame(13,q)**scale(ikernel)
      if(nc==6)then
        do l=1,6
          do c=1,6
            turn(c,l)=rot(hrow(l),hrow(c))*rot(hcol(l),hcol(c))
            if(hrow(l)/=hcol(l))turn(c,l)=turn(c,l)+rot(hcol(l),hrow(c))*rot(hrow(l),hcol(c))
          end do
        end do
        turn=factor*turn
      end if
      j=first
      do
        nt=0
        do while(j<first+mt.and.nt<batch)
          if(group(j)>=3)then
            nt=nt+1; ids(nt)=int(j-first)+1; txc(:,nt)=tx(:,j)
          end if
          j=j+1
        end do
        if(nt==0)exit
        if(nv==10.and.ikernel==1.and..not.cut)then
          do l=1,nv
            do i=1,nt
              row=at+mt*(l-1)+ids(i)
              A(row)=A(row)+near(1,1,l,k+i)
            end do
          end do
          k=k+nt
          cycle
        end if
        if(rrq_helm(ikernel))then
          do l=1,nv
            do i=1,nt
              v(:nc)=near(:,1,l,k+i)
              if(nc>1)v(:3)=v(1)*rot(1,:)+v(2)*rot(2,:)+v(3)*rot(3,:)
              v(:min(nc,3))=factor*v(:min(nc,3))
              select case(nv)
              case(136)
                lap(i+nt*nc*(l-1):i+nt*(nc*l-1):nt)=v(:nc)
              case(36)
                c=min(nc,3); row=c*(i-1+nt*(l-1))
                lap(row+1:row+c)=v(:c)
                if(nc==4)lap(3*nt*nv+i+nt*(l-1))=v(4)
              case default
                row=nc*(i-1+nt*(l-1))
                lap(row+1:row+nc)=v(:nc)
              end select
            end do
          end do
          select case(nv)
          case(136)
            if(ikernel==6)call lp_helm3dsdlp_closepanel_r64(int(nt,int64),txc,sx(:,:,q),snx(:,:,q),sw(:,q),zk,alapd=lap,ad=z)
            if(ikernel==7)call lp_helm3dsdlp_closepanel_r64(int(nt,int64),txc,sx(:,:,q),snx(:,:,q),sw(:,q),zk,alaps=lap,as=z)
            if(ikernel==8)call lp_helm3dslpn_split_r64(int(nt,int64),txc,sx(:,:,q),sw(:,q),zk,eye,lap,z)
            if(ikernel==9)call lp_helm3ddlpn_split_r64(int(nt,int64),txc,sx(:,:,q),snx(:,:,q),sw(:,q),zk,eye,lap,z)
          case(36)
            if(ikernel==6)call lp8_helm3ddlp_split_r64(int(nt,int64),txc,sx(:,:,q),snx(:,:,q),sw(:,q),zk,lap,z)
            if(ikernel==7)call lp8_helm3dslp_split_r64(int(nt,int64),txc,sx(:,:,q),sw(:,q),zk,lap,z)
            if(ikernel==8)call lp8_helm3dslpn_split_r64(int(nt,int64),txc,sx(:,:,q),sw(:,q),zk,lap,z)
            if(ikernel==9)call lp8_helm3ddlpn_split_r64(int(nt,int64),txc,sx(:,:,q),snx(:,:,q),sw(:,q),zk,lap,lap(3*nt*nv+1:),z)
          case default
            associate(polys=>work%factors(:,7),n=>int(nv,int64),x=>sx(:,:,q),nx=>snx(:,:,q),w=>sw(:,q))
            if(ikernel==6)call lp4_helm3ddlp_split_r64(int(nt,int64),txc,n,x,nx,w,zk,polys,lap,z)
            if(ikernel==7)call lp4_helm3dslp_split_r64(int(nt,int64),txc,n,x,nx,w,zk,polys,lap,z)
            if(ikernel==8)call lp4_helm3dslpn_split_r64(int(nt,int64),txc,n,x,nx,w,zk,polys,lap,z)
            if(ikernel==9)call lp4_helm3ddlpn_split_r64(int(nt,int64),txc,n,x,nx,w,zk,polys,lap,z)
            end associate
          end select
          do i=1,nout/2*nt*nv
            rows(2*i-1)=real(z(i)); rows(2*i)=aimag(z(i))
          end do
        else
          do i=1,nt
            do l=1,nv
              row=nout*(i-1+nt*nd*(l-1))
              select case(nc*nd)
              case(1)
                rows(row+1)=factor*near(1,1,l,k+i)
              case(3)
                b(:,1)=factor*near(:,1,l,k+i)
                rows(row+1:row+3)=b(1,1)*rot(1,:)+b(2,1)*rot(2,:)+b(3,1)*rot(3,:)
              case(6)
                rows(row+1:row+6)=0
                do c=1,6
                  rows(row+1:row+6)=rows(row+1:row+6)+turn(:,c)*near(c,1,l,k+i)
                end do
              case(9)
                do d=1,3
                  b(:,d)=factor*(near(1,d,l,k+i)*rot(1,:)+near(2,d,l,k+i)*rot(2,:)+near(3,d,l,k+i)*rot(3,:))
                end do
                do d=1,3
                  rows(row+3*nt*(d-1)+1:row+3*nt*(d-1)+3)=b(:,1)*rot(1,d)+b(:,2)*rot(2,d)+b(:,3)*rot(3,d)
                end do
              end select
            end do
          end do
        end if
        if(cut)then
          call dgemm('N','T',nout*nd*nt,nv,nv,1._r64,rows,nout*nd*nt,P(1,1,q),nv,0._r64,turned,nout*nd*nt)
          rows(:s*nt)=turned(:s*nt)
        end if
        do l=1,nd*nv
          do i=1,nt
            row=at+nout*(mt*(l-1)+ids(i)-1)
            A(row+1:row+nout)=A(row+1:row+nout)+rows(nout*(i-1+nt*(l-1))+1:nout*(i+nt*(l-1)))
          end do
        end do
        k=k+nt
      end do
    end do
  end subroutine
end module
