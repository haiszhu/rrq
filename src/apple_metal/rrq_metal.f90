! Metal: one GPU for one rank, on the existing plans of rrq16_metal.
module rrq_metal
  use iso_c_binding, only: c_int, c_ptr, c_null_ptr, c_loc, c_associated
  use rrq_device
  use rrq16_mod
  use rrq16_metal
  implicit none
  private
  public :: rrq_metal_create_r64, rrq_metal_apply_r64, rrq_metal_destroy
  type, public :: rrq_metal_plan
    private
    type(rrq_layer), allocatable :: layers(:)
    type(c_ptr), allocatable :: plan(:)                      ! one per scalar layer, or one for all Stokes layers
    integer, allocatable :: field(:)                         ! where a Stokes layer is in that plan's result
  end type
  ! No Laplace DLPnn.
  integer, parameter :: kernels(12)=[RRQ16_LAP3DDLP,RRQ16_LAP3DSLP,RRQ16_LAP3DSLPN,RRQ16_LAP3DDLPN, &
      RRQ16_HELM3DDLP,RRQ16_HELM3DSLP,RRQ16_HELM3DSLPN,RRQ16_HELM3DDLPN,RRQ16_STO3DDLP,RRQ16_STO3DSLP,RRQ16_STO3DSLPN,RRQ16_STO3DDLPN]
  ! The sum of these chooses the layers of a Stokes plan.
  integer(c_int), parameter :: stokes(RRQ16_STO3DDLP:RRQ16_STO3DDLPN)= &
      [RRQ16_STOKES_DLP,RRQ16_STOKES_SLP,RRQ16_STOKES_SLPN,RRQ16_STOKES_DLPN]
  integer(c_int), parameter :: helmholtz(RRQ16_HELM3DDLP:RRQ16_HELM3DDLPN)= &
      [RRQ16_HELMHOLTZ_DLP,RRQ16_HELMHOLTZ_SLP,RRQ16_HELMHOLTZ_SLPN,RRQ16_HELMHOLTZ_DLPN]
contains
  subroutine rrq_metal_create_r64(d,number,layers,rank_data,info)
    type(rrq_metal_plan), intent(inout) :: d
    integer, intent(in) :: number                            ! which GPU
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_rank_data), intent(in), target :: rank_data
    integer, intent(out) :: info
    type(rrq16_metal_vr_sources) :: a
    type(rrq16_metal_targets) :: b
    type(c_ptr) :: tnx
    integer(c_int) :: mask
    integer :: l
    info=-4; if(number/=0)return                             ! the Metal plans always open the default GPU
    info=-5; do l=1,size(layers); if(all(layers(l)%kernel/=kernels))return; end do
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

  subroutine rrq_metal_apply_r64(d,rank_data,sigma,pot,info)
    type(rrq_metal_plan), intent(inout) :: d
    type(rrq_rank_data), intent(in), target :: rank_data
    real(r64), intent(in), contiguous :: sigma(:,:,:)        ! (nin,nv,np), a complex density as pairs of reals
    real(r64), intent(out), contiguous :: pot(:,:)           ! (nout,nt), the same
    integer, intent(out) :: info
    real(r64), allocatable :: pot1(:,:,:)                    ! one scalar layer, or all Stokes layers
    integer :: l,t
    info=0; pot=0; allocate(pot1(size(pot,1),rank_data%nt,maxval(d%field)))
    do l=1,size(d%layers)
      if(l<=size(d%plan))info=rrq16_metal_apply_r64(d%plan(l),sigma,pot1)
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
    do i=1,size(d%plan); if(c_associated(d%plan(i)))call rrq16_metal_destroy(d%plan(i)); end do
    deallocate(d%plan)
  end subroutine
end module
