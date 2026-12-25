! RRQ on one device: the CPUs of all MPI ranks, or one GPU. Computes the local part only: mid, near and self.
! Patches, targets, sigma and pot cover the calling rank only, in any order and split. create fixes which rank
! evaluates each patch. Without RRQ_MPI, or without comm, one rank does everything.
module rrq
  use rrq_device
  use rrq_cpu
#ifdef RRQ_METAL
  use rrq_metal
#endif
#ifdef RRQ_CUDA
  use rrq_cuda
#endif
#ifdef RRQ_MPI
  use mpi_f08, only: MPI_Comm, MPI_Datatype, MPI_DOUBLE_PRECISION, MPI_INTEGER, MPI_MAX, MPI_MIN, MPI_IN_PLACE, &
      MPI_Comm_rank, MPI_Comm_size, MPI_Type_contiguous, MPI_Type_commit, MPI_Type_free, &
      MPI_Allgather, MPI_Allgatherv, MPI_Allreduce, MPI_Alltoall, MPI_Alltoallv
#endif
  use iso_c_binding, only: c_loc, c_f_pointer
  use omp_lib, only: omp_get_wtime
  implicit none
  private
  public :: rrq_patches, rrq_targets, rrq_layer, rrq_plan
  public :: rrq_create, rrq_matrix_r64, rrq_store_matrix_r64, rrq_apply_r64, rrq_destroy

  type comm_t
#ifdef RRQ_MPI
    type(MPI_Comm) :: id
#endif
    integer :: rank=0,n=1
  end type
  type route_t                                       ! what this rank sends to and receives from every rank
    integer, allocatable :: item(:)                  ! the items to send: rank 0's, then rank 1's, ...
    integer, allocatable :: slot(:)                  ! where each received item goes, in the same order
    integer, allocatable :: send_count(:),recv_count(:)      ! items for and from each rank
  end type
  type rrq_plan
    real(r64) :: device_seconds=0                    ! last apply: the device's part
    ! (4,np) center and radius squared of the local ball of the caller's patches. The far sum covers a patch's targets
    ! outside |x-center|^2 < r2, except those that lie on the patch.
    real(r64), allocatable :: ball(:,:)
    integer(int64) :: npair=0                        ! patch-target pairs this rank evaluates, for the matrix's size
    character(:), allocatable :: message             ! why there is no plan, if known. From a GPU, on its rank only
    integer, private :: np=0,nt=0,nv=0,nin=0,nout=0  ! the caller's patches and targets, the sizes of sigma and pot
    logical, private :: helm=.false.                 ! complex sigma, pot and A
    type(comm_t), private :: comm
    character(8), private :: device=''               ! 'cpu', 'metal' or 'cuda', with its own part of the plan
    type(rrq_cpu_plan), private :: cpu
#ifdef RRQ_METAL
    type(rrq_metal_plan), private :: metal
#endif
#ifdef RRQ_CUDA
    type(rrq_cuda_plan), private :: cuda
#endif
    type(rrq_rank_data), private :: rank_data        ! what this rank evaluates
    integer, allocatable, private :: patch_number(:),target_number(:)        ! and its numbers in the whole problem
    type(route_t), private :: sigma_route,pot_route  ! to the ranks that evaluate, and back
  end type
contains

  ! Collective. info is the same on every rank. The caller chooses
  !   order      by the nodes per patch: 136 is order 16, 36 is order 8, 10 is order 4
  !   device     'cpu:12', 'metal:0' or 'cuda:0'
  !   precision  bits=64 or 32
  !   layers     any sum of kernels from one family: Laplace, Helmholtz or Stokes
  ! rrq_table in rrq_device.f90 lists the combinations that run. All others return info=-2 or -5, and never run as
  ! something else. Edges have 16 samples at order 16, or all 464 with the refined panels, 8 at order 8 and 4 at order 4.
  ! They may have none on the CPU and at order 8, and then follow from the nodes.
  subroutine rrq_create(plan,layers,patches,targets,info,comm,device,bits)
    type(rrq_plan), intent(inout), target :: plan
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_patches), intent(in) :: patches
    type(rrq_targets), intent(in) :: targets
    integer, intent(out) :: info
    integer, intent(in), optional :: comm            ! an MPI communicator, comm%mpi_val with mpi_f08
    character(*), intent(in), optional :: device     ! 'cpu:12', 'metal:0' or 'cuda:0', the same kind on every rank
    integer, intent(in), optional :: bits            ! precision of the sums, 64 unless given
    character(64) :: text
    character(8) :: name
    integer, allocatable :: ranks(:,:),owner(:),here(:),on(:),last(:),at(:),ids(:)
    integer(int64), allocatable :: ptr(:)
    integer(int64) :: c
    real(r64), allocatable :: all_balls(:,:),x(:,:),xs(:,:),xr(:,:)
    real(r64) :: factor,farthest,small
    logical :: listed
    type(route_t) :: tr
    integer :: b,first,i,k,me,mine(7),n,ne,np,nt,number,nv,p,ptot,r,t,w
    call rrq_destroy(plan)
#ifdef RRQ_MPI
    if(present(comm))then
      plan%comm%id=MPI_Comm(comm)
      call MPI_Comm_rank(plan%comm%id,plan%comm%rank); call MPI_Comm_size(plan%comm%id,plan%comm%n)
    end if
#endif
    n=plan%comm%n; me=plan%comm%rank+1; plan%np=patches%np; plan%nt=targets%nt

    ! Check the input. When one rank finds an error, all return it, so that none waits for another.
    info=-1; k=0
    if(size(layers)>0)then; if(all(layers%kernel>=1.and.layers%kernel<=13))info=0; end if
    if(info==0)then
      k=layers(1)%kernel
      if(any(rrq_group(layers%kernel)/=rrq_group(k)))info=-1
      if(.not.rrq_helm(k).and.any(layers%coef%im/=0.or.layers%zk/=0))info=-1               ! Laplace and Stokes are real
      if(rrq_group(k)==7.and.targets%nt>0.and..not.allocated(targets%tnx))info=-1          ! Stokes traction
    end if
    ! 'cpu:12' is a name and a number: threads per rank, or which GPU. All ranks must give the same name.
    text=default_device; if(present(device))text=device
    i=index(text,':'); name=text(:8); number=0
    if(i>0)then; name=text(:i-1); read(text(i+1:),*,iostat=r)number; if(r/=0)info=-1; end if
    ! info, name, patches, targets, nodes and edge samples of every rank
    mine=[info,transfer(name,[0,0]),plan%np,plan%nt,0,0]
    if(plan%np>0)mine(6)=size(patches%sx,2)
    if(plan%np>0.and.allocated(patches%sxbd))mine(7)=size(patches%sxbd,2)
    allocate(ranks(7,n)); ranks(:,1)=mine
#ifdef RRQ_MPI
    if(n>1)call MPI_Allgather(mine,7,MPI_INTEGER,ranks,7,MPI_INTEGER,plan%comm%id)
#endif
    info=minval(ranks(1,:)); if(any(ranks(2,:)/=mine(2).or.ranks(3,:)/=mine(3)))info=-1
    if(info/=0)return
    info=-3; plan%device=name                        ! not built in: never a silent switch to the CPU
    if(name=='cpu')info=0
#ifdef RRQ_METAL
    if(name=='metal')info=0
#endif
#ifdef RRQ_CUDA
    if(name=='cuda')info=0
#endif
    nv=maxval(ranks(6,:)); ne=maxval(ranks(7,:)); ptot=sum(ranks(4,:)); b=64; if(present(bits))b=bits
    if(info==0)then
      if(any(ranks(4,:)>0.and.(ranks(6,:)/=nv.or.ranks(7,:)/=ne)))info=-2
      if(info==0)then
        info=rrq_supported(nv,name,b,layers%kernel); if(info/=0)plan%message=rrq_refusal(nv,name,b,info)
      end if
      if(info==0)then                                ! samples per edge
        select case(nv)
        case(136); if(all(ne/=[16,464]).and..not.(ne==0.and.name=='cpu'))info=-2
        case(36); if(all(ne/=[0,8]))info=-2
        case(10); if(all(ne/=[0,4]))info=-2
        end select
        if(info/=0)plan%message='samples per edge: 16 or 464 at order 16, 8 at order 8, 4 at order 4'
      end if
    end if
    if(info==0.and.nv==136)call rrq_reference(name,info)
    if(info==0.and.plan%nt>0)then; if(any(targets%patch<0.or.targets%patch>ptot))info=-1; end if

    ! The local ball of each patch, by one rule for all devices. Targets inside it are mid, near or self. The far sum
    ! takes the others.
    !   center   the mean of the patch's nodes
    !   radius   rrq_radius times sqrt(area), the largest of the layers. On a thin patch, at least 1.4 times the distance
    !            to its farthest vertex.
    allocate(plan%ball(4,plan%np))
    if(info==0)then
      factor=maxval(rrq_radius(nv,layers%kernel,.false.))
      !$omp parallel do private(i,farthest) reduction(min:info)
      do p=1,plan%np
        plan%ball(:3,p)=sum(patches%sx(:,:,p),2)/nv
        farthest=maxval([(norm2(patches%r_vert(:,i,p)-plan%ball(:3,p)),i=1,3)])
        plan%ball(4,p)=max(factor*sqrt(sum(patches%sw(:,p))),1.4_r64*farthest)**2
        if(.not.(plan%ball(4,p)>0.and.plan%ball(4,p)<huge(factor)))info=-1             ! refuses bad input, NaN too
      end do
    end if
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
    if(info/=0)return
    plan%nv=nv; plan%nin=rrq_nin(k); plan%nout=rrq_nout(k); plan%helm=rrq_helm(k)
    allocate(x(3,plan%nt),on(plan%nt)); if(plan%nt>0)then; x=targets%tx; on=targets%patch; end if
    allocate(all_balls(4,ptot)); if(n==1)all_balls=plan%ball
#ifdef RRQ_MPI
    if(n>1)call MPI_Allgatherv(plan%ball,4*plan%np,MPI_DOUBLE_PRECISION,all_balls,4*ranks(4,:), &
        [(4*sum(ranks(4,:r-1)),r=1,n)],MPI_DOUBLE_PRECISION,plan%comm%id)
#endif

    ! Order 4: that radius is for targets off the surface. A patch keeps it as far as such targets reach, and takes a
    ! smaller one if all are on the surface.
    small=maxval(rrq_radius(nv,layers%kernel,.true.)); first=sum(ranks(4,:me-1))
    if(small<factor)then
      call rrq_surface_balls_r64(plan%comm,ranks(4,:),first,small,patches,x,on,rrq_group(k)==7,targets%tnx,all_balls)
      plan%ball(4,:)=all_balls(4,first+1:first+plan%np)
    end if

    ! Which rank, from 1 to n, evaluates each patch. Fixed before the run. A hard-coded split over several devices goes here.
    owner=[(1,p=1,ptot)]                             ! one GPU: the whole mesh on rank 0
    if(name=='cpu')owner=[(1+int((p-1)*int(n,int64)/ptot),p=1,ptot)]         ! equal blocks, in the given order
    plan%patch_number=pack([(p,p=1,ptot)],owner==me); np=size(plan%patch_number)
    allocate(here(0:ptot)); here=0; here(plan%patch_number)=[(p,p=1,np)]     ! where each patch is on this rank, or 0

    associate(d=>plan%rank_data,m=>plan%rank_data%patches,s=>plan%sigma_route)
      ! Move the patches. They are numbered over the ranks, rank 0's first, and arrive in that order.
      first=sum(ranks(4,:me-1)); allocate(s%item(0),s%send_count(n),s%recv_count(n)); k=0
      do r=1,n
        s%item=[s%item,pack([(i,i=1,plan%np)],owner(first+1:first+plan%np)==r)]
        s%send_count(r)=count(owner(first+1:first+plan%np)==r)
        s%recv_count(r)=count(owner(k+1:k+ranks(4,r))==me); k=k+ranks(4,r)
      end do
      s%slot=[(p,p=1,np)]; m%np=np
      allocate(m%sx(3,nv,np),m%snx(3,nv,np),m%sw(nv,np),m%rts(3,nv,np),m%rps(3,nv,np))
      allocate(m%r_vert(3,3,np),m%sxbd(3,ne,3,np),m%sxbd_deriv(3,ne,3,np),d%ball(4,np))
      call send(plan%comm,s,3*nv,patches%sx,m%sx,np); call send(plan%comm,s,3*nv,patches%snx,m%snx,np)
      call send(plan%comm,s,nv,patches%sw,m%sw,np)
      call send(plan%comm,s,3*nv,patches%rts,m%rts,np); call send(plan%comm,s,3*nv,patches%rps,m%rps,np)
      call send(plan%comm,s,9,patches%r_vert,m%r_vert,np); call send(plan%comm,s,4,plan%ball,d%ball,np)
      if(ne>0)then
        call send(plan%comm,s,9*ne,patches%sxbd,m%sxbd,np); call send(plan%comm,s,9*ne,patches%sxbd_deriv,m%sxbd_deriv,np)
      end if

      ! Send each target once to every rank with a patch it is local to. For this, every rank gets all balls. At order 8
      ! on a GPU, send all targets, and the GPU finds the pairs itself.
      listed=name=='cpu'.or.nv==136
      if(listed)then; call local(x,on,all_balls,ptr,ids)
      else; ids=[(t,t=1,plan%nt)]; ptr=[1_int64,(1_int64+plan%nt,p=1,ptot)]; end if      ! all of them under patch 1
      allocate(tr%item(size(ids)),tr%send_count(n)); last=[(0,t=1,plan%nt)]; k=0
      do r=1,n
        tr%send_count(r)=-k
        do p=1,ptot
          if(owner(p)/=r)cycle
          do c=ptr(p),ptr(p+1)-1
            t=ids(c); if(last(t)==r)cycle
            last(t)=r; k=k+1; tr%item(k)=t
          end do
        end do
        tr%send_count(r)=tr%send_count(r)+k
      end do
      tr%item=tr%item(:k); tr%recv_count=tr%send_count
#ifdef RRQ_MPI
      if(n>1)call MPI_Alltoall(tr%send_count,1,MPI_INTEGER,tr%recv_count,1,MPI_INTEGER,plan%comm%id)
#endif
      nt=sum(tr%recv_count); d%nt=nt; tr%slot=[(t,t=1,nt)]
      first=sum(ranks(5,:me-1)); w=merge(8,5,rrq_group(layers(1)%kernel)==7)
      allocate(xs(w,plan%nt),xr(w,nt))               ! point, the patch it lies on, its number, normal for Stokes traction
      if(plan%nt>0)then
        xs(:3,:)=x; xs(4,:)=on; xs(5,:)=[(first+t,t=1,plan%nt)]; if(w==8)xs(6:,:)=targets%tnx
      end if
      call send(plan%comm,tr,w,xs,xr,nt)

      ! The targets that lie on a patch held here come first, patch by patch, as the GPU plans want.
      on=here(nint(xr(4,:)))
      allocate(d%self_offset(np),d%self_count(np)); d%self_count=0
      do t=1,nt; if(on(t)>0)d%self_count(on(t))=d%self_count(on(t))+1; end do
      k=0; do p=1,np; d%self_offset(p)=k; k=k+d%self_count(p); end do
      at=d%self_offset
      do t=1,nt
        if(on(t)>0)then; at(on(t))=at(on(t))+1; tr%slot(t)=at(on(t))
        else; k=k+1; tr%slot(t)=k; end if
      end do
      allocate(d%tx(3,nt),plan%target_number(nt)); d%tx(:,tr%slot)=xr(:3,:); plan%target_number(tr%slot)=nint(xr(5,:))
      if(w==8)then; allocate(d%tnx(3,nt)); d%tnx(:,tr%slot)=xr(6:,:); end if
      on(tr%slot)=on
      plan%pot_route=route_t(tr%slot,tr%item,tr%recv_count,tr%send_count)
      if(listed)then; call local(d%tx,on,d%ball,d%local_start,d%local_targets)
      else; d%local_start=[(1_int64,p=1,np+1)]; allocate(d%local_targets(0)); end if     ! the GPU counts, below
    end associate
    if(nt>0)then
      select case(name)
      case('cpu'); call rrq_cpu_create_r64(plan%cpu,number,layers,plan%rank_data,info)
#ifdef RRQ_METAL
      case('metal'); call rrq_metal_create_r64(plan%metal,number,layers,plan%rank_data,info,plan%message)
#endif
#ifdef RRQ_CUDA
      case('cuda'); call rrq_cuda_create_r64(plan%cuda,number,b,layers,plan%rank_data,info,plan%message)
#endif
      end select
    end if
    plan%npair=plan%rank_data%local_start(np+1)-1
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
  end subroutine

  ! Collective, on the CPU, and on CUDA for order 8. The combined matrix of the patches this rank evaluates, whether it is
  ! stored or not.
  ! create may have moved patches between ranks, so patches and targets come back as global numbers, counted over the
  ! ranks, rank 0's first. The matrix is one block per patch. Block p belongs to
  !   patch    patch_number(p)
  !   targets  target_number(local_start(p):local_start(p+1)-1), m of them
  ! It has nout*m rows and nin*nv columns, with components first, and starts at A(1+(local_start(p)-1)*nout*nin*nv).
  ! A is real. Helmholtz takes the complex zA instead, as in rrq16_matrix_r64.
  subroutine rrq_matrix_r64(plan,patch_number,local_start,target_number,info,A,zA)
    type(rrq_plan), intent(inout), target :: plan
    integer, allocatable, intent(out) :: patch_number(:),target_number(:)
    integer(int64), allocatable, intent(out) :: local_start(:)
    integer, intent(out) :: info
    real(r64), allocatable, intent(out), target, optional :: A(:)
    complex(r64), allocatable, intent(out), target, optional :: zA(:)
    real(r64), pointer, contiguous :: B(:)
    integer(int64) :: n
    info=-1; if(merge(present(zA),present(A),plan%helm).and.allocated(plan%target_number))info=0
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
    if(info/=0)return
    n=plan%npair*plan%nout*plan%nin*plan%nv
    if(plan%helm)then; allocate(zA(n)); call c_f_pointer(c_loc(zA),B,[2*n])
    else; allocate(A(n)); B=>A; end if
    if(plan%rank_data%nt>0)then
      info=-6                                        ! no matrix on this device
      if(plan%device=='cpu')call rrq_cpu_matrix_r64(plan%cpu,plan%rank_data,info,B)
#ifdef RRQ_CUDA
      if(plan%device=='cuda')call rrq_cuda_matrix_r64(plan%cuda,plan%rank_data,info,B)
#endif
    end if
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
    if(info/=0)return
    patch_number=plan%patch_number; local_start=plan%rank_data%local_start
    target_number=plan%target_number(plan%rank_data%local_targets)
  end subroutine

  ! Collective, optional, on the devices of rrq_matrix_r64. Keeps the matrix in the plan. Every later apply uses it. CUDA
  ! keeps the near and self weights of each layer on the GPU, and still sums mid directly.
  subroutine rrq_store_matrix_r64(plan,info)
    type(rrq_plan), intent(inout), target :: plan
    integer, intent(out) :: info
    info=0
    if(plan%rank_data%nt>0)then
      info=-6                                        ! no matrix on this device
      if(plan%device=='cpu')call rrq_cpu_matrix_r64(plan%cpu,plan%rank_data,info)
#ifdef RRQ_CUDA
      if(plan%device=='cuda')call rrq_cuda_matrix_r64(plan%cuda,plan%rank_data,info)
#endif
    end if
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
  end subroutine

  ! Collective. sigma(nin,nv,np) and pot(nout,nt) are real. Helmholtz takes the complex zsigma and zpot instead, as in
  ! rrq16_apply_r64.
  subroutine rrq_apply_r64(plan,info,sigma,pot,zsigma,zpot)
    type(rrq_plan), intent(inout), target :: plan
    integer, intent(out) :: info
    real(r64), intent(in), contiguous, target, optional :: sigma(:,:,:)
    real(r64), intent(out), contiguous, target, optional :: pot(:,:)
    complex(r64), intent(in), contiguous, target, optional :: zsigma(:,:,:)
    complex(r64), intent(out), contiguous, target, optional :: zpot(:,:)
    real(r64), pointer, contiguous :: sigma0(:,:,:),pot0(:,:)
    real(r64), allocatable :: rank_sigma(:,:,:),rank_pot(:,:)
    real(r64) :: t0
    integer :: nin,nout                              ! in reals
    info=-1; nin=plan%nin; nout=plan%nout
    if(plan%helm.and.present(zsigma).and.present(zpot))then
      if(all(shape(zsigma)==[nin,plan%nv,plan%np]).and.all(shape(zpot)==[nout,plan%nt]))info=0
      nin=2*nin; nout=2*nout
      if(info==0)call c_f_pointer(c_loc(zsigma),sigma0,[nin,plan%nv,plan%np])
      if(info==0)call c_f_pointer(c_loc(zpot),pot0,[nout,plan%nt])
    else if(.not.plan%helm.and.present(sigma).and.present(pot))then
      if(all(shape(sigma)==[nin,plan%nv,plan%np]).and.all(shape(pot)==[nout,plan%nt]))info=0
      sigma0=>sigma; pot0=>pot
    end if
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
    if(info/=0)return
    allocate(rank_sigma(nin,plan%nv,plan%rank_data%patches%np),rank_pot(nout,plan%rank_data%nt))
    call send(plan%comm,plan%sigma_route,nin*plan%nv,sigma0,rank_sigma,plan%rank_data%patches%np)
    t0=omp_get_wtime()
    if(plan%rank_data%nt>0)then
      select case(plan%device)
      case('cpu'); call rrq_cpu_apply_r64(plan%cpu,plan%rank_data,rank_sigma,rank_pot,info)
#ifdef RRQ_METAL
      case('metal'); call rrq_metal_apply_r64(plan%metal,plan%rank_data,rank_sigma,rank_pot,info)
#endif
#ifdef RRQ_CUDA
      case('cuda'); call rrq_cuda_apply_r64(plan%cuda,plan%rank_data,rank_sigma,rank_pot,info)
#endif
      end select
    end if
    plan%device_seconds=omp_get_wtime()-t0
    call send(plan%comm,plan%pot_route,nout,rank_pot,pot0,plan%nt)
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
  end subroutine

  subroutine rrq_destroy(plan)
    type(rrq_plan), intent(inout) :: plan
    type(rrq_plan) :: blank
#ifdef RRQ_METAL
    call rrq_metal_destroy(plan%metal)
#endif
#ifdef RRQ_CUDA
    call rrq_cuda_destroy(plan%cuda)
#endif
    plan=blank                                       ! frees everything else
  end subroutine

  ! Shrinks the balls of all patches, given for targets off the surface, to those for targets on it, where a patch has no
  ! others. For order 4, use the smaller ball:
  !   radius   small times sqrt(area), and at least the Bernstein ellipses of the edges at 2.15
  ! A target y inside the old ball and outside the small one is on the surface for this patch if on(t)>0 and it lies on
  ! the patch continued as a quadric. With d=y-x0 from the centroid node, n the normal there and Q fitted to the nodes:
  !   |n.d-d.Q.d| <= 0.0003 sqrt(area)+e,     e = 8 K |d|^3 + 2 |d.Q.d|^3/|d|^2
  ! K |d|^3 is the rms misfit at the nodes continued as a cubic. 8 times that holds the targets of 1:1:3 ellipsoids. The
  ! last term is twice what a sphere adds to its quadric. So a target on another sheet nearby is off. For Stokes traction, the target's normal must also be the quadric's, up to
  ! an angle of 0.01+4e/|d|. If any target is off, the ball reaches the farthest of those. The caller's far sum uses
  ! the same ball.
  subroutine rrq_surface_balls_r64(c,count,first,small,patches,x,on,traction,tnx,ball)
    type(comm_t), intent(in) :: c
    integer, intent(in) :: count(:),first,on(:)      ! patches of each rank and before this one, the patch under each target
    real(r64), intent(in) :: small,x(:,:)
    type(rrq_patches), intent(in) :: patches         ! this rank's
    logical, intent(in) :: traction
    real(r64), intent(in), allocatable :: tnx(:,:)
    real(r64), intent(inout) :: ball(:,:)            ! (4, all patches), the same on every rank
    real(r64), allocatable :: mine(:,:),all(:,:),r2(:)       ! radius squared, x0, n, Q, K and 0.0003 sqrt(area)
    integer(int64), allocatable :: ptr(:)
    integer, allocatable :: ids(:)
    real(r64) :: a,d(3),e(3,2),g(3),q,s,b(3),m(3,3),h(size(patches%sx,2)),uv(2,size(patches%sx,2)),v(3)
    integer(int64) :: j
    integer :: i,np,p,t
    np=size(ball,2); allocate(mine(18,count(c%rank+1)),all(18,np))
    !$omp parallel do private(a,b,d,e,g,h,i,m,q,uv,v)
    do p=1,size(mine,2)
      associate(sx=>patches%sx(:,:,p),n=>patches%snx(:,1,p),vert=>patches%r_vert(:,:,p),c0=>ball(:3,first+p))
        a=sum(patches%sw(:,p)); q=small*sqrt(a)
        do i=1,3
          g=vert(:,mod(i,3)+1)-vert(:,i); q=max(q,0.25_r64*(2.15_r64+1/2.15_r64)*norm2(g)+norm2(vert(:,i)+g/2-c0))
        end do
        ! Heights h=n.d over the tangent plane and coordinates uv in it, then the least squares for h=b.(u^2,uv,v^2).
        g=patches%rts(:,1,p); e(:,1)=g-n*dot_product(n,g); e(:,1)=e(:,1)/norm2(e(:,1)); e(:,2)=cross(n,e(:,1)); m=0; b=0
        do i=1,size(h)
          d=(sx(:,i)-sx(:,1))/sqrt(a); h(i)=dot_product(n,d); uv(:,i)=matmul(d,e)
          v=[uv(1,i)**2,uv(1,i)*uv(2,i),uv(2,i)**2]; b=b+h(i)*v; m=m+spread(v,2,3)*spread(v,1,3)
        end do
        g=cross(m(:,2),m(:,3))
        b=[dot_product(b,g),dot_product(b,cross(m(:,3),m(:,1))),dot_product(b,cross(m(:,1),m(:,2)))]/dot_product(m(:,1),g)
        h=h-b(1)*uv(1,:)**2-b(2)*uv(1,:)*uv(2,:)-b(3)*uv(2,:)**2
        m=matmul(matmul(e,reshape([b(1),b(2)/2,b(2)/2,b(3)],[2,2])),transpose(e))/sqrt(a)
        mine(:,p)=[q**2,sx(:,1),n,m,sqrt(sum(h**2)/sum(sum(uv**2,1)**3))/a,0.0003_r64*sqrt(a)]
      end associate
    end do
    all=0; if(c%n==1)all=mine
#ifdef RRQ_MPI
    if(c%n>1)call MPI_Allgatherv(mine,size(mine),MPI_DOUBLE_PRECISION,all,18*count,[(18*sum(count(:i-1)),i=1,c%n)], &
        MPI_DOUBLE_PRECISION,c%id)
#endif
    r2=min(ball(4,:),all(1,:)); call local(x,on,ball,ptr,ids)
    !$omp parallel do schedule(dynamic,16) private(a,d,g,j,q,s,t)
    do p=1,np
      associate(y=>all(:,p))
        do j=ptr(p),ptr(p+1)-1
          t=ids(j); a=sum((x(:,t)-ball(:3,p))**2); if(a<r2(p).or.on(t)==p)cycle
          if(on(t)>0)then
            d=x(:,t)-y(2:4); g=matmul(reshape(y(8:16),[3,3]),d); q=dot_product(d,g); s=norm2(d)
            q=8*y(17)*s**3+2*abs(q)**3/s**2-abs(dot_product(y(5:7),d)-q)       ! e less the height over the quadric
            if(q+y(18)>=0)then
              if(.not.traction)cycle
              s=0.01_r64+4*(q+abs(dot_product(y(5:7),d)-dot_product(d,g)))/s; g=y(5:7)-2*g
              if(norm2(cross(g,tnx(:,t)))<=s*norm2(g))cycle
            end if
          end if
          r2(p)=a*(1+1e-8_r64)                       ! clear of rounding in the caller's far sum
        end do
      end associate
    end do
#ifdef RRQ_MPI
    if(c%n>1)call MPI_Allreduce(MPI_IN_PLACE,r2,np,MPI_DOUBLE_PRECISION,MPI_MAX,c%id)
#endif
    ball(4,:)=min(ball(4,:),r2)
  contains
    pure function cross(a,b) result(w)
      real(r64), intent(in) :: a(3),b(3)
      real(r64) :: w(3)
      w=[a(2)*b(3)-a(3)*b(2),a(3)*b(1)-a(1)*b(3),a(1)*b(2)-a(2)*b(1)]
    end function
  end subroutine

  ! The targets local to each ball: |x-c|^2 < r2, plus those with on(t)=p, which lie on patch p. Those of ball p are
  ! ids(ptr(p):ptr(p+1)-1), box by box. The boxes are about one ball radius wide, and each ball looks only in the boxes
  ! it can touch. first(b) is a target in box b and next(t) the one after t, or 0. The same for the targets on a patch.
  subroutine local(x,on,ball,ptr,ids)
    real(r64), intent(in) :: x(:,:),ball(:,:)
    integer, intent(in) :: on(:)
    integer(int64), allocatable, intent(out) :: ptr(:)
    integer, allocatable, intent(out) :: ids(:)
    integer, allocatable :: first(:),next(:),first_on(:),next_on(:)
    real(r64) :: lo(3),width(3),h,r
    integer(int64) :: c
    integer :: n(3),i(3),a(3),z(3),b,j,k,l,np,nt,p,pass,t
    np=size(ball,2); nt=size(x,2); allocate(ptr(np+1)); ptr=1
    if(np==0.or.nt==0)then; allocate(ids(0)); return; end if
    lo=minval(x,2); width=maxval(x,2)-lo; h=sum(sqrt(ball(4,:)))/np
    do while(product(aint(width/h)+1)>4._r64*nt+64); h=1.3_r64*h; end do     ! at most about four boxes per target
    n=int(width/h)+1
    allocate(first(product(n)),next(nt),first_on(np),next_on(nt)); first=0; first_on=0
    do t=nt,1,-1
      i=max(0,min(n-1,int((x(:,t)-lo)/h))); b=1+i(1)+n(1)*(i(2)+n(2)*i(3))
      next(t)=first(b); first(b)=t
      if(on(t)>0)then; next_on(t)=first_on(on(t)); first_on(on(t))=t; end if
    end do
    do pass=1,2                                      ! count, then list
      !$omp parallel do schedule(dynamic,16) private(a,c,j,k,l,r,t,z)
      do p=1,np
        c=0; if(pass==2)c=ptr(p)-1
        r=sqrt(ball(4,p))                            ! one box to spare, for rounding
        a=int(max(0._r64,min(n-1._r64,(ball(:3,p)-r-lo)/h-1)))
        z=int(max(0._r64,min(n-1._r64,(ball(:3,p)+r-lo)/h+1)))
        do l=a(3),z(3); do k=a(2),z(2); do j=a(1),z(1)
          t=first(1+j+n(1)*(k+n(2)*l))
          do while(t>0)
            if(on(t)/=p.and.(x(1,t)-ball(1,p))**2+(x(2,t)-ball(2,p))**2+(x(3,t)-ball(3,p))**2<ball(4,p))then
              c=c+1; if(pass==2)ids(c)=t
            end if
            t=next(t)
          end do
        end do; end do; end do
        t=first_on(p)                                ! on the patch, inside the ball or not
        do while(t>0)
          c=c+1; if(pass==2)ids(c)=t
          t=next_on(t)
        end do
        if(pass==1)ptr(p+1)=c
      end do
      if(pass==2)exit
      do p=1,np; ptr(p+1)=ptr(p+1)+ptr(p); end do
      allocate(ids(ptr(np+1)-1))
    end do
  end subroutine

  ! Sends columns of x, n reals each, along a route to columns of y. Those that arrive for the same place are added.
  subroutine send(c,r,n,x,y,ny)
    type(comm_t), intent(in) :: c
    type(route_t), intent(in) :: r
    integer, intent(in) :: n,ny
    real(r64), intent(in) :: x(n,*)
    real(r64), intent(out) :: y(n,ny)
    real(r64), allocatable :: a(:,:),b(:,:)
    integer :: k
#ifdef RRQ_MPI
    type(MPI_Datatype) :: ty
#endif
    allocate(a(n,size(r%item)),b(n,size(r%slot)))
    do k=1,size(r%item); a(:,k)=x(:,r%item(k)); end do
    if(c%n==1)b=a
#ifdef RRQ_MPI
    if(c%n>1)then
      call MPI_Type_contiguous(n,MPI_DOUBLE_PRECISION,ty); call MPI_Type_commit(ty)
      call MPI_Alltoallv(a,r%send_count,[(sum(r%send_count(:k-1)),k=1,c%n)],ty, &
          b,r%recv_count,[(sum(r%recv_count(:k-1)),k=1,c%n)],ty,c%id); call MPI_Type_free(ty)
    end if
#endif
    y=0; do k=1,size(r%slot); y(:,r%slot(k))=y(:,r%slot(k))+b(:,k); end do
  end subroutine
end module
