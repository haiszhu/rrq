! Metal: one GPU for one rank, on the plans of rrq16_metal, or of rrq8_metal for patches of 36 nodes.
module rrq_metal
  use iso_fortran_env, only: r32=>real32
  use iso_c_binding, only: c_int, c_long_long, c_ptr, c_null_ptr, c_loc, c_associated, c_f_pointer
  use rrq_device
  use rrq16_mod
  use rrq16_metal
  use rrq8_metal
  use rrq8_tables_mod
  implicit none
  private
  public :: rrq_metal_create_r64, rrq_metal_apply_r64, rrq_metal_destroy
  type, public :: rrq_metal_plan
    private
    type(rrq_layer), allocatable :: layers(:)
    type(c_ptr), allocatable :: plan(:)                      ! one per layer, or one for all Stokes layers of order 16
    integer, allocatable :: field(:)                         ! where a Stokes layer is in that plan's result
    logical :: order8=.false.
  end type
  type(rrq8_reference_tables), save, target :: ref8          ! built once per run
  type(rrq8_metal_tables), save :: tables8
  ! No Laplace DLPnn.
  integer, parameter :: kernels(12)=[RRQ16_LAP3DDLP,RRQ16_LAP3DSLP,RRQ16_LAP3DSLPN,RRQ16_LAP3DDLPN, &
      RRQ16_HELM3DDLP,RRQ16_HELM3DSLP,RRQ16_HELM3DSLPN,RRQ16_HELM3DDLPN,RRQ16_STO3DDLP,RRQ16_STO3DSLP,RRQ16_STO3DSLPN,RRQ16_STO3DDLPN]
  ! The sum of these chooses the layers of a Stokes plan.
  integer(c_int), parameter :: stokes(RRQ16_STO3DDLP:RRQ16_STO3DDLPN)= &
      [RRQ16_STOKES_DLP,RRQ16_STOKES_SLP,RRQ16_STOKES_SLPN,RRQ16_STOKES_DLPN]
  integer(c_int), parameter :: helmholtz(RRQ16_HELM3DDLP:RRQ16_HELM3DDLPN)= &
      [RRQ16_HELMHOLTZ_DLP,RRQ16_HELMHOLTZ_SLP,RRQ16_HELMHOLTZ_SLPN,RRQ16_HELMHOLTZ_DLPN]
  integer(c_int), parameter :: layer8(13)=[RRQ8_DLP,RRQ8_SLPN,RRQ8_SLP,RRQ8_DLPN,-1, &
      RRQ8_HELM_DLP,RRQ8_HELM_SLP,RRQ8_HELM_SLPN,RRQ8_HELM_DLPN,RRQ8_STO_DLP,RRQ8_STO_SLP,RRQ8_STO_SLPN,RRQ8_STO_DLPN]
contains
  subroutine rrq_metal_create_r64(d,number,layers,rank_data,info,message)
    type(rrq_metal_plan), intent(inout) :: d
    integer, intent(in) :: number                            ! which GPU
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_rank_data), intent(inout), target :: rank_data
    integer, intent(out) :: info
    character(:), allocatable, intent(inout) :: message      ! why order 8 refused
    type(rrq16_metal_vr_sources) :: a
    type(rrq16_metal_targets) :: b
    type(c_ptr) :: tnx
    integer(c_int) :: mask
    integer :: l
    info=-4; if(number/=0)return                             ! the Metal plans always open the default GPU
    info=-5; do l=1,size(layers); if(all(layers(l)%kernel/=kernels))return; end do
    if(size(rank_data%patches%sx,2)==36)then; call create8(d,layers,rank_data,info,message); return; end if
    info=-2; if(all(size(rank_data%patches%sxbd,2)/=[size(ref16%tgl),size(ref16%refine,1)]))return
    if(size(gpu_mid%nodes)/=size(a%base%mid_nodes))return    ! the plans have a fixed number of mid levels
    info=0
    tnx=c_null_ptr; if(allocated(rank_data%tnx))tnx=c_loc(rank_data%tnx)
    associate(m=>rank_data%patches,mid=>gpu_mid,s=>a%base)
      s%patches=m%np; s%order=size(ref16%tgl); s%mid_nodes=mid%nodes; s%mid_groups=mid%groups
      s%mid_offsets=c_loc(mid%offsets); s%mid_types=c_loc(mid%types)
      s%mid_interp=c_loc(mid%interp); a%mid_weights=c_loc(ref16%mid_w)
      s%sx=c_loc(m%sx); s%snx=c_loc(m%snx); s%sw=c_loc(m%sw); a%du=c_loc(m%rts); a%dv=c_loc(m%rps)
      s%ball=c_loc(rank_data%ball)
      s%vertices=c_loc(m%r_vert); s%sxbd=c_loc(m%sxbd); s%dsxbd=c_loc(m%sxbd_deriv)
      s%edge_nodes=size(m%sxbd,2)
      s%wparam=c_loc(ref16%wparam); s%interp=c_loc(ref16%refine); s%gl=c_loc(ref16%tgl); s%wgl=c_loc(ref16%wgl)
      s%leg=c_loc(ref16%legmat); s%hi=c_loc(ref16%transform_hi); s%lo=c_loc(ref16%transform_lo)
    end associate
    b%targets=rank_data%nt; b%xyz=c_loc(rank_data%tx); b%self0=c_loc(rank_data%self_offset)
    b%nself=c_loc(rank_data%self_count)
    d%layers=layers
    if(rrq_nin(layers(1)%kernel)==3)then                     ! one plan returns all Stokes layers, in bit order
      mask=iany(stokes(layers%kernel)); d%field=1+popcnt(iand(mask,stokes(layers%kernel)-1))
      d%plan=[c_null_ptr]; info=rrq16_metal_create_vr_stokes_r64(d%plan(1),a,b,tnx,mask)
    else
      d%field=[(1,l=1,size(layers))]; d%plan=[(c_null_ptr,l=1,size(layers))]
      do l=1,size(layers)
        select case(layers(l)%kernel)
        case(RRQ16_LAP3DDLP); info=rrq16_metal_create_vr_r64(d%plan(l),a,b)
        case(RRQ16_LAP3DSLP); info=rrq16_metal_create_vr_slp_r64(d%plan(l),a,b)
        case(RRQ16_LAP3DSLPN); info=rrq16_metal_create_vr_slpn_r64(d%plan(l),a,b)
        case(RRQ16_LAP3DDLPN); info=rrq16_metal_create_vr_dlpn_r64(d%plan(l),a,b)
        case default
          info=rrq16_metal_create_vr_helmholtz_r64(d%plan(l),a,b,helmholtz(layers(l)%kernel),layers(l)%zk, &
               ref16%koorn_v,ref16%koorn_u)
        end select
        if(info/=0)exit
      end do
    end if
    if(info/=0)info=-100-abs(info)
  end subroutine

  ! One plan per layer, in FP32. It finds the pairs of a patch and a target and interpolates to the mid nodes itself, so
  ! it takes no list of pairs. It copies the geometry it needs, and the host's copy is dropped.
  subroutine create8(d,layers,rank_data,info,message)
    type(rrq_metal_plan), intent(inout) :: d
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_rank_data), intent(inout), target :: rank_data
    integer, intent(out) :: info
    character(:), allocatable, intent(inout) :: message
    real(r64), parameter :: along(2,3)=reshape([0._r64,-.5_r64,.5_r64,0._r64,-.5_r64,.5_r64],[2,3]) ! half of each edge
    type(rrq8_metal_sources) :: a
    type(rrq8_metal_targets) :: b
    integer(c_long_long) :: pairs(8)
    integer :: e,l,p
    if(.not.c_associated(tables8%gl))call rrq8_metal_reference_r64(ref8,tables8)
    associate(m=>rank_data%patches)
      if(size(m%sxbd)==0)then                                ! the edges 3->1, 1->2, 2->3 from the nodes
        deallocate(m%sxbd,m%sxbd_deriv); allocate(m%sxbd(3,8,3,m%np),m%sxbd_deriv(3,8,3,m%np))
        !$omp parallel do private(e)
        do p=1,m%np; do e=1,3
          associate(interp=>ref8%edge_interp(8*e-7:8*e,:))
            m%sxbd(:,:,e,p)=matmul(m%sx(:,:,p),transpose(interp))
            m%sxbd_deriv(:,:,e,p)=matmul(along(1,e)*m%rts(:,:,p)+along(2,e)*m%rps(:,:,p),transpose(interp))
          end associate
        end do; end do
      end if
      a%patches=m%np; a%sx=c_loc(m%sx); a%snx=c_loc(m%snx); a%sw=c_loc(m%sw)
      a%vertices=c_loc(m%r_vert); a%sxbd=c_loc(m%sxbd); a%dsxbd=c_loc(m%sxbd_deriv); a%ball=c_loc(rank_data%ball)
    end associate
    b%targets=rank_data%nt; b%xyz=c_loc(rank_data%tx); b%self0=c_loc(rank_data%self_offset)
    b%nself=c_loc(rank_data%self_count); if(allocated(rank_data%tnx))b%normals=c_loc(rank_data%tnx)
    info=0; d%layers=layers; d%order8=.true.; d%field=[(1,l=1,size(layers))]; d%plan=[(c_null_ptr,l=1,size(layers))]
    do l=1,size(layers)
      a%zk=layers(l)%zk; info=rrq8_metal_create_r32(d%plan(l),a,tables8,b,layer8(layers(l)%kernel)); if(info/=0)exit
    end do
    if(info==0)then                                          ! only their number, as there is no matrix
      call rrq8_metal_pairs(d%plan(1),pairs); rank_data%local_start(rank_data%patches%np+1)=1+sum(pairs)
    else
      info=-100-abs(info); message=rrq8_metal_error()
    end if
    associate(m=>rank_data%patches)
      deallocate(m%sx,m%snx,m%sw,m%rts,m%rps,m%r_vert,m%sxbd,m%sxbd_deriv,rank_data%tx)
      if(allocated(rank_data%tnx))deallocate(rank_data%tnx)
    end associate
  end subroutine

  subroutine rrq_metal_apply_r64(d,rank_data,sigma,pot,info)
    type(rrq_metal_plan), intent(inout) :: d
    type(rrq_rank_data), intent(in), target :: rank_data
    real(r64), intent(in), contiguous :: sigma(:,:,:)        ! (nin,nv,np), a complex density as pairs of reals
    real(r64), intent(out), contiguous :: pot(:,:)           ! (nout,nt), the same
    integer, intent(out) :: info
    real(r64), allocatable :: pot1(:,:,:)                    ! one layer, or all Stokes layers of order 16
    real(r32), allocatable, target :: sigma4(:,:,:),pot4(:,:)
    complex(r32), pointer :: zsigma(:),zpot(:)
    integer :: l,p,t
    info=0; pot=0; allocate(pot1(size(pot,1),rank_data%nt,maxval(d%field)))
    if(d%order8)then
      allocate(sigma4(size(sigma,1),size(sigma,2),size(sigma,3)),pot4(size(pot,1),rank_data%nt))
      !$omp parallel do
      do p=1,size(sigma,3); sigma4(:,:,p)=real(sigma(:,:,p),r32); end do
      call c_f_pointer(c_loc(sigma4),zsigma,[size(sigma4)/2]); call c_f_pointer(c_loc(pot4),zpot,[size(pot4)/2])
    end if
    do l=1,size(d%layers)
      if(d%order8)then
        if(rrq_helm(d%layers(l)%kernel))then; info=rrq8_metal_apply_c32(d%plan(l),zsigma,zpot)
        else; info=rrq8_metal_apply_r32(d%plan(l),sigma4,pot4); end if
        !$omp parallel do
        do t=1,rank_data%nt; pot1(:,t,1)=pot4(:,t); end do
      else if(l<=size(d%plan))then
        info=rrq16_metal_apply_r64(d%plan(l),sigma,pot1)
      end if
      if(info/=0)then; info=-100-abs(info); return; end if
      !$omp parallel do
      do t=1,rank_data%nt; pot(:,t)=pot(:,t)+d%layers(l)%coef%re*pot1(:,t,d%field(l)); end do
      if(d%layers(l)%coef%im==0)cycle                        ! else Helmholtz
      !$omp parallel do
      do t=1,rank_data%nt
        pot(1::2,t)=pot(1::2,t)-d%layers(l)%coef%im*pot1(2::2,t,d%field(l))
        pot(2::2,t)=pot(2::2,t)+d%layers(l)%coef%im*pot1(1::2,t,d%field(l))
      end do
    end do
  end subroutine

  subroutine rrq_metal_destroy(d)
    type(rrq_metal_plan), intent(inout) :: d
    integer :: i
    if(.not.allocated(d%plan))return
    do i=1,size(d%plan)
      if(.not.c_associated(d%plan(i)))cycle
      if(d%order8)then; call rrq8_metal_destroy(d%plan(i)); else; call rrq16_metal_destroy(d%plan(i)); end if
    end do
    deallocate(d%plan)
  end subroutine
end module
