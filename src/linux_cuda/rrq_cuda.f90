! CUDA: one GPU for one rank, on the plans of rrq16_cuda, or of rrq8_cuda for patches of 36 nodes.
module rrq_cuda
  use iso_fortran_env, only: r32=>real32
  use iso_c_binding, only: c_int, c_ptr, c_null_ptr, c_loc, c_associated
  use rrq_device
  use rrq16_mod
  use rrq16_cuda
  use rrq8_cuda
  implicit none
  private
  public :: rrq_cuda_create_r64, rrq_cuda_apply_r64, rrq_cuda_matrix_r64, rrq_cuda_destroy
  type, public :: rrq_cuda_plan
    private
    type(rrq_layer), allocatable :: layers(:)
    type(c_ptr), allocatable :: plan(:)                      ! one per layer, or one for all Stokes layers of order 16
    integer, allocatable :: field(:)                         ! where a Stokes layer is in that plan's result
    integer :: bits=0                                        ! order 8: precision of the sums, 32 or 64
  end type
  type(rrq8_tables), save :: tables8                         ! built once per run
  logical, save :: ready8=.false.
  interface
    integer(c_int) function cudaSetDevice(device) bind(C,name='cudaSetDevice')
      import
      integer(c_int), value :: device
    end function
  end interface
  ! All but Laplace DLPnn.
  integer, parameter :: kernels(12)=[RRQ16_LAP3DDLP,RRQ16_LAP3DSLP,RRQ16_LAP3DSLPN,RRQ16_LAP3DDLPN, &
      RRQ16_HELM3DDLP,RRQ16_HELM3DSLP,RRQ16_HELM3DSLPN,RRQ16_HELM3DDLPN, &
      RRQ16_STO3DDLP,RRQ16_STO3DSLP,RRQ16_STO3DSLPN,RRQ16_STO3DDLPN]
  ! The sum of these chooses the layers of a Stokes plan.
  integer(c_int), parameter :: stokes(RRQ16_STO3DDLP:RRQ16_STO3DDLPN)= &
      [RRQ16_STOKES_DLP,RRQ16_STOKES_SLP,RRQ16_STOKES_SLPN,RRQ16_STOKES_DLPN]
  integer(c_int), parameter :: helmholtz(RRQ16_HELM3DDLP:RRQ16_HELM3DDLPN)= &
      [RRQ16_HELMHOLTZ_DLP,RRQ16_HELMHOLTZ_SLP,RRQ16_HELMHOLTZ_SLPN,RRQ16_HELMHOLTZ_DLPN]
contains
  subroutine rrq_cuda_create_r64(d,number,bits,layers,rank_data,info,message)
    type(rrq_cuda_plan), intent(inout) :: d
    integer, intent(in) :: number,bits                       ! which GPU, and the precision for order 8
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_rank_data), intent(inout), target :: rank_data
    integer, intent(out) :: info
    character(:), allocatable, intent(inout) :: message      ! why order 8 refused
    type(rrq16_cuda_vr_sources) :: a
    type(rrq16_cuda_targets) :: b
    type(c_ptr) :: tnx
    integer(c_int) :: mask
    integer :: l
    info=-4; if(cudaSetDevice(number)/=0)return              ! the plan uses the current GPU of this rank
    info=-5; do l=1,size(layers); if(all(layers(l)%kernel/=kernels))return; end do
    if(size(rank_data%patches%sx,2)==36)then; call create8(d,bits,layers,rank_data,info,message); return; end if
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
      s%edge_nodes=size(m%sxbd,2)
      s%vertices=c_loc(m%r_vert); s%sxbd=c_loc(m%sxbd); s%dsxbd=c_loc(m%sxbd_deriv)
      s%wparam=c_loc(ref16%wparam); s%interp=c_loc(ref16%refine); s%gl=c_loc(ref16%tgl); s%wgl=c_loc(ref16%wgl)
      s%leg=c_loc(ref16%legmat); s%hi=c_loc(ref16%transform_hi); s%lo=c_loc(ref16%transform_lo)
    end associate
    b%targets=rank_data%nt; b%xyz=c_loc(rank_data%tx); b%self0=c_loc(rank_data%self_offset)
    b%nself=c_loc(rank_data%self_count)
    d%layers=layers
    if(rrq_nin(layers(1)%kernel)==3)then                     ! one plan returns all Stokes layers, in bit order
      mask=iany(stokes(layers%kernel)); d%field=1+popcnt(iand(mask,stokes(layers%kernel)-1))
      d%plan=[c_null_ptr]; info=rrq16_cuda_create_vr_stokes_r64(d%plan(1),a,b,tnx,mask)
    else
      d%field=[(1,l=1,size(layers))]; d%plan=[(c_null_ptr,l=1,size(layers))]
      do l=1,size(layers)
        select case(layers(l)%kernel)
        case(RRQ16_LAP3DDLP); info=rrq16_cuda_create_vr_r64(d%plan(l),a,b)
        case(RRQ16_LAP3DSLP); info=rrq16_cuda_create_vr_slp_r64(d%plan(l),a,b)
        case(RRQ16_LAP3DSLPN); info=rrq16_cuda_create_vr_slpn_r64(d%plan(l),a,b)
        case(RRQ16_LAP3DDLPN); info=rrq16_cuda_create_vr_dlpn_r64(d%plan(l),a,b)
        case(RRQ16_HELM3DDLP:RRQ16_HELM3DDLPN)
          info=rrq16_cuda_create_vr_helmholtz_r64(d%plan(l),a,b,helmholtz(layers(l)%kernel),layers(l)%zk, &
              ref16%koorn_v,ref16%koorn_u)
        end select
        if(info/=0)exit
      end do
    end if
    if(info/=0)info=-100-abs(info)
  end subroutine

  ! One plan per layer. It finds the pairs of a patch and a target in every apply and interpolates to the mid nodes as
  ! it goes, so it takes no list of pairs. It copies the geometry it needs, and the host's copy is dropped.
  subroutine create8(d,bits,layers,rank_data,info,message)
    type(rrq_cuda_plan), intent(inout) :: d
    integer, intent(in) :: bits
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_rank_data), intent(inout), target :: rank_data
    integer, intent(out) :: info
    character(:), allocatable, intent(inout) :: message
    type(rrq8_sources) :: a
    type(rrq8_targets) :: b
    real(r64) :: uv(2,36),w(36)
    integer :: l,p,same
    info=0; if(.not.ready8)call rrq8_cuda_tables_r64(tables8,uv,w,info)
    ready8=info==0; if(.not.ready8)return
    associate(m=>rank_data%patches,nt=>rank_data%nt)
      a%patches=m%np; a%sx=c_loc(m%sx); a%snx=c_loc(m%snx); a%du=c_loc(m%rts); a%dv=c_loc(m%rps)
      a%vertices=c_loc(m%r_vert); a%ball=c_loc(rank_data%ball)
      if(size(m%sxbd)>0)then; a%edge=c_loc(m%sxbd); a%deriv=c_loc(m%sxbd_deriv); end if
      b%targets=nt; b%xyz=c_loc(rank_data%tx); b%self0=c_loc(rank_data%self_offset); b%nself=c_loc(rank_data%self_count)
      if(allocated(rank_data%tnx))b%normals=c_loc(rank_data%tnx)
      if(nt==36*m%np)then                                    ! if the targets are the nodes, the plan keeps them once
        same=1
        !$omp parallel do reduction(min:same)
        do p=1,m%np; if(any(rank_data%tx(:,36*p-35:36*p)/=m%sx(:,:,p)))same=0; end do
        if(same==1)b%xyz=a%sx
      end if
    end associate
    d%layers=layers; d%bits=bits; d%field=[(1,l=1,size(layers))]; d%plan=[(c_null_ptr,l=1,size(layers))]
    do l=1,size(layers)
      info=rrq8_cuda_create(d%plan(l),tables8,a,b,int(layers(l)%kernel,c_int),[layers(l)%zk%re,layers(l)%zk%im],64,int(bits,c_int))
      if(info/=0)exit
    end do
    if(info==0)then                                          ! where the pairs of each patch start in the matrix
      if(bits==32)info=rrq8_cuda_matrix_r32(d%plan(1),rank_data%local_start)
      if(bits==64)info=rrq8_cuda_matrix_r64(d%plan(1),rank_data%local_start)
      rank_data%local_start=rank_data%local_start+1
    end if
    if(info/=0)then; info=-100-abs(info); message=rrq8_cuda_error(); end if
    associate(m=>rank_data%patches)
      deallocate(m%sx,m%snx,m%sw,m%rts,m%rps,m%r_vert,m%sxbd,m%sxbd_deriv,rank_data%tx)
      if(allocated(rank_data%tnx))deallocate(rank_data%tnx)
    end associate
  end subroutine

  subroutine rrq_cuda_apply_r64(d,rank_data,sigma,pot,info)
    type(rrq_cuda_plan), intent(inout) :: d
    type(rrq_rank_data), intent(in), target :: rank_data
    real(r64), intent(in), contiguous :: sigma(:,:,:)        ! (nin,nv,np)
    real(r64), intent(out), contiguous :: pot(:,:)           ! (nout,nt)
    integer, intent(out) :: info
    real(r64), allocatable :: pot1(:,:,:)                    ! one layer, or all Stokes layers of order 16
    real(r32), allocatable :: sigma4(:,:,:),pot4(:,:)
    complex(r64) :: z
    integer :: i,l,p,t
    info=0; pot=0; allocate(pot1(size(pot,1),rank_data%nt,maxval(d%field)))
    if(d%bits==32)then
      allocate(sigma4(size(sigma,1),size(sigma,2),size(sigma,3)),pot4(size(pot,1),rank_data%nt))
      !$omp parallel do
      do p=1,size(sigma,3); sigma4(:,:,p)=real(sigma(:,:,p),r32); end do
    end if
    do l=1,size(d%layers)
      if(l<=size(d%plan))then
        select case(d%bits)
        case(32)
          info=rrq8_cuda_apply_r32(d%plan(l),sigma4,pot4)
          !$omp parallel do
          do t=1,rank_data%nt; pot1(:,t,1)=pot4(:,t); end do
        case(64); info=rrq8_cuda_apply_r64(d%plan(l),sigma,pot1)
        case default; info=rrq16_cuda_apply_r64(d%plan(l),sigma,pot1)
        end select
      end if
      if(info/=0)then; info=-100-abs(info); return; end if
      if(rrq_helm(d%layers(l)%kernel))then                    ! complex numbers in pairs of reals
        !$omp parallel do private(i,z)
        do t=1,rank_data%nt; do i=1,size(pot,1),2
          z=d%layers(l)%coef*cmplx(pot1(i,t,1),pot1(i+1,t,1),r64); pot(i:i+1,t)=pot(i:i+1,t)+[z%re,z%im]
        end do; end do
      else
        !$omp parallel do
        do t=1,rank_data%nt; pot(:,t)=pot(:,t)+d%layers(l)%coef%re*pot1(:,t,d%field(l)); end do
      end if
    end do
  end subroutine

  ! Order 8 only. The combined matrix in A, as rrq_cpu_matrix_r64, and the targets of each patch in rank_data. Without A,
  ! each layer keeps its near and self weights on the GPU, and mid stays direct sums.
  subroutine rrq_cuda_matrix_r64(d,rank_data,info,A)
    type(rrq_cuda_plan), intent(inout) :: d
    type(rrq_rank_data), intent(inout) :: rank_data
    integer, intent(out) :: info
    real(r64), intent(out), contiguous, optional :: A(:)
    integer, allocatable :: targets(:)
    integer(int64), allocatable :: start(:)
    real(r64), allocatable :: A8(:),v(:)                     ! one layer, in the precision of the plan
    real(r32), allocatable :: A4(:)
    integer(int64) :: i,j,n
    integer :: l
    info=-6; if(d%bits==0)return
    if(.not.present(A))then
      do l=1,size(d%layers); info=rrq8_cuda_store_matrix(d%plan(l)); if(info/=0)exit; end do
      if(info/=0)info=-100-abs(info)
      return
    end if
    n=size(A,kind=int64); A=0; start=rank_data%local_start; allocate(targets(start(size(start))-1))
    if(d%bits==32)then; allocate(A4(n)); else; allocate(A8(n)); end if
    do l=1,size(d%layers)
      if(d%bits==32)info=rrq8_cuda_matrix_r32(d%plan(l),start,targets,A4)
      if(d%bits==64)info=rrq8_cuda_matrix_r64(d%plan(l),start,targets,A8)
      if(info/=0)then; info=-100-abs(info); return; end if
      !$omp parallel do private(j,v)
      do i=1,n,1024
        j=min(i+1023,n); if(d%bits==32)then; v=A4(i:j); else; v=A8(i:j); end if
        associate(c=>d%layers(l)%coef)
          A(i:j)=A(i:j)+c%re*v
          if(c%im/=0)then                                    ! complex numbers in pairs of reals
            A(i:j:2)=A(i:j:2)-c%im*v(2::2); A(i+1:j:2)=A(i+1:j:2)+c%im*v(1::2)
          end if
        end associate
      end do
    end do
    rank_data%local_targets=targets+1
  end subroutine

  subroutine rrq_cuda_destroy(d)
    type(rrq_cuda_plan), intent(inout) :: d
    integer :: i
    if(.not.allocated(d%plan))return
    do i=1,size(d%plan)
      if(.not.c_associated(d%plan(i)))cycle
      if(d%bits==0)call rrq16_cuda_destroy(d%plan(i)); if(d%bits/=0)call rrq8_cuda_destroy(d%plan(i))
    end do
    deallocate(d%plan)
  end subroutine
end module
