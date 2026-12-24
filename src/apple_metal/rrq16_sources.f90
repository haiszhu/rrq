! The local plans of src/linux_cuda/rrq16_sources.cu, on the host. Each
! target is classified against each source by patchgeom16's reference
! routines, and the plan is created on those lists. A VR source's L1..L4
! rules are generated first. The CUDA plan does both on the device.
!
! Zero on success, positive when the plan's creation fails (its diagnostic
! is set), negative when patchgeom16 rejects the geometry. single selects the
! FP32 plan and slp the layer: 0 the DLP, 1 the SLP, 2 SLPn, 3 DLPn and 4
! Stokes, which takes the targets' normals tnx and its mask of fields. wave,
! if not null, is what makes one of the first four Helmholtz's.
integer(c_int) function rrq16_local_plan(plan,a,du,dv,mid_weights,b,single,slp,tnx,mask,wave) result(info) bind(C)
  use iso_fortran_env, only: int64
  use iso_c_binding
  use patchgeom16
  use rrq16_metal
  implicit none
  type(c_ptr), intent(out) :: plan
  type(rrq16_metal_sources), intent(in) :: a
  type(c_ptr), value :: du,dv,mid_weights,tnx,wave
  type(rrq16_metal_targets), intent(in) :: b
  integer(c_int), value :: single,slp,mask

  real(c_double), pointer :: sx(:,:,:),u(:,:,:),v(:,:,:),weight(:),interp(:),table(:,:),tx(:,:)
  real(c_double), pointer :: mid_sx(:,:,:),mid_snx(:,:,:),mid_sw(:,:),ball(:,:)
  integer(c_int), pointer :: offsets(:),types(:),first(:),count(:)
  real(c_double), allocatable :: c(:,:),r2(:),centers(:,:,:),radii2(:,:),balls(:,:)
  integer(c_int), allocatable :: self0(:),nself(:)
  type(pg16_batch) :: batch

  ! The plan's lists: the mid rules of the levels a patch uses, one after
  ! another, and zero-based counts, offsets and target ids.
  type(rrq16_geometry) :: geometry
  integer(c_int), allocatable, target :: counts(:,:),mid_ids(:),close_ptr(:),close_ids(:),self(:)
  real(c_double), allocatable, target :: rule_sx(:,:),rule_snx(:,:),rule_sw(:)

  integer(c_int) :: mid(5),levels(5)
  integer(int64) :: rows
  integer :: npatch,ntarget,level,patch,k,i,z
  interface
    integer(c_int) function rrq16_create_packed(plan,geometry,single,slp,tnx,mask,wave) bind(C)
      import
      type(c_ptr), intent(out) :: plan
      type(rrq16_geometry), intent(in) :: geometry
      type(c_ptr), value :: tnx,wave
      integer(c_int), value :: single,slp,mask
    end function
  end interface

  plan=c_null_ptr
  info=-1
  npatch=a%patches
  ntarget=b%targets
  mid(1)=0
  levels(1)=0
  do level=1,4
    mid(level+1)=mid(level)+a%mid_nodes(level)
    levels(level+1)=levels(level)+a%mid_groups(level)
  end do
  call c_f_pointer(a%sx,sx,[3,136,npatch])
  call c_f_pointer(a%mid_offsets,offsets,[levels(5)+1])
  call c_f_pointer(a%mid_types,types,[levels(5)])
  call c_f_pointer(b%xyz,tx,[3,ntarget])

  if(c_associated(du))then
    call c_f_pointer(du,u,[3,136,npatch])
    call c_f_pointer(dv,v,[3,136,npatch])
    call c_f_pointer(mid_weights,weight,[mid(5)])
    call c_f_pointer(a%mid_interp,interp,[136*mid(5)])
    allocate(mid_sx(3,mid(5),npatch),mid_snx(3,mid(5),npatch),mid_sw(mid(5),npatch))
    do patch=1,npatch
      do level=1,4
        i=mid(level)+1
        z=mid(level+1)
        table(1:z-i+1,1:136)=>interp(136*mid(level)+1:136*mid(level+1))
        call pg16_upsample_r64(sx(:,:,patch),u(:,:,patch),v(:,:,patch),table,weight(i:z),mid_sx(:,i:z,patch), &
             mid_snx(:,i:z,patch),mid_sw(i:z,patch),k)
        if(k/=0)goto 1
      end do
    end do
  else
    call c_f_pointer(a%mid_sx,mid_sx,[3,mid(5),npatch])
    call c_f_pointer(a%mid_snx,mid_snx,[3,mid(5),npatch])
    call c_f_pointer(a%mid_sw,mid_sw,[mid(5),npatch])
  end if

  allocate(c(3,npatch),r2(npatch),centers(3,levels(5),npatch),radii2(levels(5),npatch),self0(npatch),nself(npatch))
  ball=>null()
  if(c_associated(a%ball))call c_f_pointer(a%ball,ball,[4,npatch])
  self0=0
  nself=0
  if(c_associated(b%self0))then
    call c_f_pointer(b%self0,first,[npatch])
    call c_f_pointer(b%nself,count,[npatch])
    self0=first
    nself=count
  end if
  do patch=1,npatch
    call pg16_candidate_r64(sx(:,:,patch),mid_sw(:mid(2),patch),c(:,patch),r2(patch),k)
    if(k/=0)goto 1
    if(associated(ball))then
      c(:,patch)=ball(:3,patch)
      r2(patch)=ball(4,patch)
    end if
    call pg16_bounds_r64(mid_sx(:,:,patch),mid_sw(:,patch),offsets,types,centers(:,:,patch),radii2(:,patch),k)
    if(k/=0)goto 1
  end do
  ! The Stokes and Helmholtz DLPn take L1 and L2 only, as on the CPU: beside a coarse patch's corner the L3 and L4 sums
  ! are less accurate than the close evaluation. No target is outside these balls, so theirs are near.
  if(iand(mask,int(RRQ16_STOKES_DLPN,c_int))/=0.or.(c_associated(wave).and.slp==RRQ16_HELMHOLTZ_DLPN))radii2(levels(3)+1:,:)=huge(radii2)
  ! Groups of 136 consecutive targets:
  ! a group outside a source's candidate sphere is skipped whole.
  allocate(balls(4,ntarget/136+min(1,mod(ntarget,136))))
  call pg16_target_balls_r64(tx,136,balls,k)
  if(k/=0)goto 1
  call pg16_build_batch_r64(tx,self0,nself,c,r2,levels,centers,radii2,batch,k,136,balls)
  if(k/=0)goto 1

  allocate(counts(4,npatch),close_ptr(0:npatch))
  rows=0
  do patch=1,npatch
    do level=1,4
      k=4*(patch-1)+level
      counts(level,patch)=int(batch%mid_ptr(k)-batch%mid_ptr(k-1))
      if(counts(level,patch)>0)rows=rows+mid(level+1)-mid(level)
    end do
  end do
  allocate(rule_sx(3,rows),rule_snx(3,rows),rule_sw(rows))
  rows=0
  do patch=1,npatch
    do level=1,4
      if(counts(level,patch)==0)cycle
      i=mid(level)+1
      z=mid(level+1)
      rule_sx(:,rows+1:rows+z-i+1)=mid_sx(:,i:z,patch)
      rule_snx(:,rows+1:rows+z-i+1)=mid_snx(:,i:z,patch)
      rule_sw(rows+1:rows+z-i+1)=mid_sw(i:z,patch)
      rows=rows+z-i+1
    end do
  end do
  mid_ids=batch%mid_ids(:batch%mid_ptr(4*npatch))
  close_ptr=int(batch%close_ptr(0:npatch))
  close_ids=batch%close_ids(:close_ptr(npatch))
  self=merge(1,0,batch%self(:close_ptr(npatch)))

  geometry%patches=npatch
  geometry%targets=ntarget
  geometry%order=a%order
  geometry%mid_nodes=a%mid_nodes
  geometry%mid_counts=c_loc(counts)
  geometry%mid_ids=c_loc(mid_ids)
  geometry%offsets=c_loc(close_ptr)
  geometry%close_ids=c_loc(close_ids)
  geometry%self=c_loc(self)
  geometry%targets_xyz=b%xyz
  geometry%mid_sx=c_loc(rule_sx)
  geometry%mid_snx=c_loc(rule_snx)
  geometry%mid_sw=c_loc(rule_sw)
  geometry%mid_interp=a%mid_interp
  geometry%sx=a%sx
  geometry%snx=a%snx
  geometry%sw=a%sw
  geometry%vertices=a%vertices
  geometry%sxbd=a%sxbd
  geometry%dsxbd=a%dsxbd
  geometry%edge_nodes=a%edge_nodes
  geometry%wparam=a%wparam
  geometry%interp=a%interp
  geometry%gl=a%gl
  geometry%wgl=a%wgl
  geometry%leg=a%leg

  info=rrq16_create_packed(plan,geometry,single,slp,tnx,mask,wave)
1 if(c_associated(du))deallocate(mid_sx,mid_snx,mid_sw)
end function
