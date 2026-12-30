module rrq
  use rrq_device
  use patchgeom, only: pg_interpolate_r64, pg_route_r64
  use layerpot, only: lp_direct_r64, lp_paired_matrix_r64
  use quatapprox, only: qa_build_fit_r64, qa_build_fit_map_r64, qa_translate_edge_integrand_r64, qa_edge_translate_r64, &
      order4_tables
  use linepot_line_weights_mod, only: linepot_build_ssq_weights_r64, linepot_line3weights_uniform_refinement_r64
  use solidangle, only: solidangle_evaluate_solid_angle_integral_fast_r64
  use rrq_mod, only: rrq_tables, rrq_work, rrq_apply_r64, rrq_matrix_r64, rrq_har_r64, rrq_reserve_r64, rrq_density_r64, &
      rrq_frame_r64, rrq_edge_r64, rrq_close_r64, rrq_close_matrix_r64
#ifdef RRQ_CUDA
  use rrq_cuda
#endif
#ifdef RRQ_MPI
  use mpi_f08, only: MPI_Comm, MPI_Datatype, MPI_DOUBLE_PRECISION, MPI_INTEGER, MPI_MAX, MPI_MIN, MPI_IN_PLACE, &
      MPI_Comm_rank, MPI_Comm_size, MPI_Type_contiguous, MPI_Type_commit, MPI_Type_free, &
      MPI_Allgather, MPI_Allgatherv, MPI_Allreduce, MPI_Alltoall, MPI_Alltoallv
#endif
  use omp_lib, only: omp_get_wtime, omp_get_max_threads, omp_get_thread_num
  implicit none
  private
  public :: rrq_patches, rrq_targets, rrq_layer, rrq_plan
  public :: rrq_create, rrq_matrix_mesh_r64, rrq_store_matrix_r64, rrq_apply_mesh_r64, rrq_destroy

  type comm_t
#ifdef RRQ_MPI
    type(MPI_Comm) :: id
#endif
    integer :: rank=0,n=1
  end type
  type route_t
    integer, allocatable :: item(:)
    integer, allocatable :: slot(:)
    integer, allocatable :: send_count(:),recv_count(:)
  end type
  type rrq_plan
    real(r64) :: device_seconds=0
    real(r64), allocatable :: ball(:,:)
    integer(int64) :: npair=0
    character(:), allocatable :: message
    integer, private :: npatches=0,nt=0,nv=0,nin=0,nout=0
    type(comm_t), private :: comm
    character(8), private :: device=''
    integer, private :: threads=1
    type(rrq_work), allocatable, private :: work(:)
#ifdef RRQ_CUDA
    type(rrq_cuda_plan), private :: cuda
#endif
    type(rrq_rank_data) :: rank_data
    integer, allocatable :: patch_number(:),target_number(:)
    type(route_t), private :: sigma_route,pot_route
  end type
contains

  subroutine rrq_create(plan,layers,patches,targets,info,comm,device,bits)
    type(rrq_plan), intent(inout), target :: plan
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_patches), intent(in) :: patches
    type(rrq_targets), intent(in) :: targets
    integer, intent(out) :: info
    integer, intent(in), optional :: comm
    character(*), intent(in), optional :: device
    integer, intent(in), optional :: bits
    character(64) :: text
    character(8) :: name
    integer, allocatable :: ranks(:,:),owner(:),here(:),on(:),last(:),at(:),ids(:)
    integer(int64), allocatable :: ptr(:)
    integer(int64) :: c,npair
    real(r64), allocatable :: all_balls(:,:),x(:,:),xs(:,:),xr(:,:)
    real(r64) :: factor,farthest,small
    type(route_t) :: tr
    integer :: b,first,i,k,me,mine(7),n,ne,npatches,nt,number,nv,p,ptot,r,t,w
    call rrq_destroy(plan)
#ifdef RRQ_MPI
    if(present(comm))then
      plan%comm%id=MPI_Comm(comm)
      call MPI_Comm_rank(plan%comm%id,plan%comm%rank); call MPI_Comm_size(plan%comm%id,plan%comm%n)
    end if
#endif
    n=plan%comm%n; me=plan%comm%rank+1; plan%npatches=patches%npatches; plan%nt=targets%nt

    info=-1; k=0
    if(size(layers)>0)then; if(all(layers%kernel>=1.and.layers%kernel<=13))info=0; end if
    if(info==0)then
      k=layers(1)%kernel
      if(any(rrq_group(layers%kernel)/=rrq_group(k)))info=-1
      if(.not.rrq_helm(k).and.any(layers%coef%im/=0.or.layers%zk/=0))info=-1
      if(rrq_group(k)==7.and.targets%nt>0.and..not.allocated(targets%tnx))info=-1
    end if
    text=default_device; if(present(device))text=device
    i=index(text,':'); name=text(:8); number=0
    if(i>0)then; name=text(:i-1); read(text(i+1:),*,iostat=r)number; if(r/=0)info=-1; end if
    mine=[info,transfer(name,[0,0]),plan%npatches,plan%nt,0,0]
    if(plan%npatches>0)mine(6)=size(patches%sx,2)
    if(plan%npatches>0.and.allocated(patches%sxbd))mine(7)=size(patches%sxbd,2)
    allocate(ranks(7,n)); ranks(:,1)=mine
#ifdef RRQ_MPI
    if(n>1)call MPI_Allgather(mine,7,MPI_INTEGER,ranks,7,MPI_INTEGER,plan%comm%id)
#endif
    info=minval(ranks(1,:)); if(any(ranks(2,:)/=mine(2).or.ranks(3,:)/=mine(3)))info=-1
    if(info/=0)return
    plan%threads=omp_get_max_threads(); if(name=='cpu'.and.number>0)plan%threads=number
    allocate(plan%work(plan%threads))
    info=-3; plan%device=name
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
      if(info==0)then
        select case(nv)
        case(136); if(all(ne/=[16,464]).and..not.(ne==0.and.name=='cpu'))info=-2
        case(36); if(all(ne/=[0,8]))info=-2
        case(10); if(all(ne/=[0,4]))info=-2
        end select
        if(info/=0)plan%message='samples per edge: 16 or 464 at order 16, 8 at order 8, 4 at order 4'
      end if
    end if
    if(info==0.and.nv==136.and.name/='cpu')call rrq_reference(info)
    if(info==0.and.plan%nt>0)then; if(any(targets%patch<0.or.targets%patch>ptot))info=-1; end if

    allocate(plan%ball(4,plan%npatches))
    if(info==0)then
      factor=maxval(rrq_radius(nv,layers%kernel,.false.))
      !$omp parallel do private(i,farthest) reduction(min:info)
      do p=1,plan%npatches
        plan%ball(:3,p)=sum(patches%sx(:,:,p),2)/nv
        farthest=maxval([(norm2(patches%r_vert(:,i,p)-plan%ball(:3,p)),i=1,3)])
        plan%ball(4,p)=max(factor*sqrt(sum(patches%sw(:,p))),1.4_r64*farthest)**2
        if(.not.(plan%ball(4,p)>0.and.plan%ball(4,p)<huge(factor)))info=-1
      end do
    end if
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
    if(info/=0)return
    plan%nv=nv; plan%nin=rrq_nin(k); plan%nout=rrq_nout(k)
    allocate(x(3,plan%nt),on(plan%nt)); if(plan%nt>0)then; x=targets%tx; on=targets%patch; end if
    allocate(all_balls(4,ptot)); if(n==1)all_balls=plan%ball
#ifdef RRQ_MPI
    if(n>1)call MPI_Allgatherv(plan%ball,4*plan%npatches,MPI_DOUBLE_PRECISION,all_balls,4*ranks(4,:), &
        [(4*sum(ranks(4,:r-1)),r=1,n)],MPI_DOUBLE_PRECISION,plan%comm%id)
#endif

    small=maxval(rrq_radius(nv,layers%kernel,.true.)); first=sum(ranks(4,:me-1))
    if(small<factor)then
      call rrq_surface_balls_r64(plan%comm,ranks(4,:),first,small,patches,x,on,rrq_group(k)==7,targets%tnx,all_balls)
      plan%ball(4,:)=all_balls(4,first+1:first+plan%npatches)
    end if

    owner=[(1,p=1,ptot)]
    if(name=='cpu')owner=[(1+int((p-1)*int(n,int64)/ptot),p=1,ptot)]
    plan%patch_number=pack([(p,p=1,ptot)],owner==me); npatches=size(plan%patch_number)
    allocate(here(0:ptot)); here=0; here(plan%patch_number)=[(p,p=1,npatches)]

    associate(d=>plan%rank_data,m=>plan%rank_data%patches,s=>plan%sigma_route)
      first=sum(ranks(4,:me-1)); allocate(s%item(0),s%send_count(n),s%recv_count(n)); k=0
      do r=1,n
        s%item=[s%item,pack([(i,i=1,plan%npatches)],owner(first+1:first+plan%npatches)==r)]
        s%send_count(r)=count(owner(first+1:first+plan%npatches)==r)
        s%recv_count(r)=count(owner(k+1:k+ranks(4,r))==me); k=k+ranks(4,r)
      end do
      s%slot=[(p,p=1,npatches)]; m%npatches=npatches
      allocate(m%sx(3,nv,npatches),m%snx(3,nv,npatches),m%sw(nv,npatches),m%rts(3,nv,npatches),m%rps(3,nv,npatches))
      allocate(m%r_vert(3,3,npatches),m%sxbd(3,ne,3,npatches),m%sxbd_deriv(3,ne,3,npatches),d%ball(4,npatches))
      call send(plan%comm,s,3*nv,patches%sx,m%sx,npatches); call send(plan%comm,s,3*nv,patches%snx,m%snx,npatches)
      call send(plan%comm,s,nv,patches%sw,m%sw,npatches)
      call send(plan%comm,s,3*nv,patches%rts,m%rts,npatches); call send(plan%comm,s,3*nv,patches%rps,m%rps,npatches)
      call send(plan%comm,s,9,patches%r_vert,m%r_vert,npatches); call send(plan%comm,s,4,plan%ball,d%ball,npatches)
      if(ne>0)then
        call send(plan%comm,s,9*ne,patches%sxbd,m%sxbd,npatches); call send(plan%comm,s,9*ne,patches%sxbd_deriv,m%sxbd_deriv,npatches)
      end if

      allocate(ptr(ptot+1)); call rrq_local_targets_r64(plan%nt,x,on,ptot,all_balls,ptr,npair,ids)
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
      allocate(xs(w,plan%nt),xr(w,nt))
      if(plan%nt>0)then
        xs(:3,:)=x; xs(4,:)=on; xs(5,:)=[(first+t,t=1,plan%nt)]; if(w==8)xs(6:,:)=targets%tnx
      end if
      call send(plan%comm,tr,w,xs,xr,nt)

      on=here(nint(xr(4,:)))
      allocate(d%self_offset(npatches),d%self_count(npatches)); d%self_count=0
      do t=1,nt; if(on(t)>0)d%self_count(on(t))=d%self_count(on(t))+1; end do
      k=0; do p=1,npatches; d%self_offset(p)=k; k=k+d%self_count(p); end do
      at=d%self_offset
      do t=1,nt
        if(on(t)>0)then; at(on(t))=at(on(t))+1; tr%slot(t)=at(on(t))
        else; k=k+1; tr%slot(t)=k; end if
      end do
      allocate(d%tx(3,nt),plan%target_number(nt)); d%tx(:,tr%slot)=xr(:3,:); plan%target_number(tr%slot)=nint(xr(5,:))
      if(w==8)then; allocate(d%tnx(3,nt)); d%tnx(:,tr%slot)=xr(6:,:); end if
      on(tr%slot)=on
      plan%pot_route=route_t(tr%slot,tr%item,tr%recv_count,tr%send_count)
      allocate(d%local_start(npatches+1))
      call rrq_local_targets_r64(nt,d%tx,on,npatches,d%ball,d%local_start,npair,d%local_targets)
    end associate
    if(nt>0)then
      select case(name)
      case('cpu'); if(nv==10)call order4_tables()
      case('metal'); if(number/=0)info=-4
#ifdef RRQ_CUDA
      case('cuda'); call rrq_cuda_create_r64(number,info)
#endif
      end select
    end if
    plan%npair=plan%rank_data%local_start(npatches+1)-1
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
  end subroutine

  recursive subroutine rrq_matrix_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow, &
      nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,nout,A,info,tnx)
    integer, intent(in) :: ikernel
    complex(r64), intent(in) :: zk
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: nt
    real(r64), intent(in) :: tx(3,nt)
    integer, intent(in) :: self_patch(nt),npatches
    integer(int64), intent(in) :: npair
    integer(int64), intent(in), target :: local_start(npatches+1)
    integer, intent(in), target :: local_targets(npair)
    type(rrq_plan), pointer, intent(in) :: plan
    integer, intent(in) :: flow
    integer, intent(in) :: nv
    real(r64), intent(in), target :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
    real(r64), intent(in), target :: rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
    integer, intent(in) :: ne
    real(r64), intent(in), target :: sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches)
    integer, intent(in) :: nin
    integer, intent(in) :: nout
    real(r64), intent(out) :: A((nout*nin*nv/merge(2,1,rrq_helm(ikernel)))*npair)
    integer, intent(out) :: info
    real(r64), intent(in), optional :: tnx(3,nt)
    integer, allocatable :: ids(:)
    logical, allocatable, target :: self(:)
    real(r64), allocatable, target :: ptx(:,:),ptnx(:,:)
    integer(int64), pointer, contiguous :: start(:)
    integer, pointer, contiguous :: hids(:)
    integer, allocatable, target :: list(:)
    logical, pointer, contiguous :: pself(:),hself(:)
    real(r64), pointer, contiguous :: htx(:,:),htnx(:,:),hx(:,:,:),hnx(:,:,:),hw(:,:),hts(:,:,:),hps(:,:,:),hvert(:,:,:)
    real(r64), pointer, contiguous :: hxbd(:,:,:,:),hxbd_deriv(:,:,:,:),hP(:,:,:)
    real(r64), allocatable, target :: eye(:,:,:)
    real(r64), pointer, contiguous :: rows(:,:)
    logical :: inplace
    real(r64) :: none(0,nv,npatches),rho(0,nv,npatches)
    integer(int64) :: i,j,k,m
    integer :: device,err,hne,n,na,nc,nh,nr,p
#ifdef RRQ_MPI
    type(comm_t) :: comm
    integer, allocatable :: rank_self(:)
#endif
#ifdef RRQ_MPI
    if(plan%comm%n>1)then
      info=-1; if(all([nv,npatches,nt]==[plan%nv,plan%npatches,plan%nt]).and.npair==plan%npair)info=0
      call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
      if(info/=0)return
      comm=plan%comm; plan%comm%n=1
      associate(d=>plan%rank_data,g=>plan%rank_data%patches)
        allocate(rank_self(d%nt)); rank_self=0
        do p=1,g%npatches; rank_self(d%self_offset(p)+1:d%self_offset(p)+d%self_count(p))=p; end do
        call rrq_matrix_mesh_r64(ikernel,zk,ref,d%nt,d%tx,rank_self,g%npatches,d%local_start,plan%npair,d%local_targets, &
            plan,flow,nv,g%sx,g%snx,g%sw,g%rts,g%rps,g%r_vert,ne,g%sxbd,g%sxbd_deriv,nin,nout,A,info,d%tnx)
      end associate
      plan%comm=comm
      call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
      return
    end if
#endif
    info=0
    na=nout*nin*nv/merge(2,1,rrq_helm(ikernel))
    select case(flow)
    case(1)
      !$omp parallel do schedule(dynamic,1) num_threads(plan%threads) private(err,i,ids,j,m,ptnx,ptx,self) reduction(min:info)
      do p=1,npatches
        i=local_start(p); j=local_start(p+1)-1; m=j-i+1
        ids=local_targets(i:j); ptx=tx(:,ids); if(present(tnx))ptnx=tnx(:,ids)
        self=self_patch(ids)==p
        call rrq_matrix_r64(ikernel,zk,ref,m,ptx,self,nv,sx(:,:,p),snx(:,:,p),sw(:,p),rts(:,:,p),rps(:,:,p),r_vert(:,:,p), &
            ne,sxbd(:,:,:,p),sxbd_deriv(:,:,:,p),nin,plan%work(omp_get_thread_num()+1),nout,A(na*(i-1)+1:na*j),err,ptnx)
        info=min(info,err)
      end do

    case(2)
      device=merge(0,1,plan%device=='cpu')

      allocate(self(npair),eye(nv,nv,npatches)); eye=0; do n=1,nv; eye(n,n,:)=1; end do
      do p=1,npatches
        self(local_start(p):local_start(p+1)-1)=self_patch(local_targets(local_start(p):local_start(p+1)-1))==p
      end do
      list=[(int(k),k=1,npair)]
      call rrq_har_r64(ref,npatches,local_start,npair,list,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv, &
          nv,eye,plan%work(1),nh,start,m,hids,pself,hself,hx,hnx,hw,hts,hps,hvert,hne,hxbd,hxbd_deriv,hP,info)
      if(info/=0)return
      call rrq_reserve_r64(ikernel,ref,device,nh,m,nin,nout,na,plan%work(1),info)
      if(info/=0)return
      inplace=nh==npatches.and.ref%inplace(ikernel)
      if(inplace)then
        rows=>plan%work(1)%A
      else
        rows=>plan%work(1)%far
        plan%work(1)%A(:,:m)=0
      end if
      n=ref%pg%n(ikernel); nr=ref%linepot%nr; nc=ref%qa%nc(ikernel)
      ids=local_targets(hids); ptx=tx(:,ids); allocate(ptnx(3,m)); ptnx=0; if(present(tnx))ptnx=tnx(:,ids)

      call rrq_copy_in_r64(device,nh,start,m,ptx,ptnx,pself,hself,nv,hx,hnx,hw,hts,hps,hvert,hne,hxbd,hxbd_deriv,nv,hP, &
          htx,htnx,info)
      if(info/=0)return

      associate(work=>plan%work(1))
      associate(x=>work%x,nx=>work%nx,w=>work%w,group=>work%group,hA=>work%A, &
          frame=>work%frame,qhat=>work%qhat,edge=>work%edge,deriv=>work%deriv,fit=>work%fit,rfc=>work%rfc,troot=>work%troot, &
          weff1=>work%weff1,weff3=>work%weff3,weff5=>work%weff5,correction=>work%correction, &
          nmoment=>ref%nmoment(ikernel),moments=>work%moments,omega=>work%omega,near=>work%near)
      call pg_route_r64(ikernel,ref%pg,device,nh,start,m,htx,pself,hself,nv,hx,hts,hps,hvert,0,x,w,group,info,htnx, &
          work%mid_ptr,work%mid_ids)
      if(info/=0)return
      call pg_interpolate_r64(ikernel,ref%pg,device,nh,nv,hx,hnx,hts,hps,0,none, &
          n,x,nx,w,rho,info,work%mid_ptr,work%mid_pack)
      if(info/=0)return

      call lp_paired_matrix_r64(ikernel,zk,ref%pg,device,nh,start,m,htx,group,n,x,nx,w,nin,work%lp,nout,rows,info,htnx, &
          work%mid_ptr,work%mid_ids,work%mid_pack)
      if(info/=0)return

      call rrq_frame_r64(ikernel,ref,device,nh,nv,hx,hnx,hw,hvert,frame,qhat,info)
      if(info/=0)return
      call rrq_edge_r64(ref,device,nh,nv,hx,hne,hxbd,hxbd_deriv,nr,edge,deriv,info)
      if(info/=0)return
      call qa_build_fit_map_r64(ikernel,ref%qa,device,nh,frame,nv,hx,hnx,hts,hps,hvert,nr,edge,deriv,nin,fit,info)
      if(info/=0)return

      call linepot_build_ssq_weights_r64(ikernel,ref%linepot,device,nh,start,m,htx,group,nr,edge, &
          rfc,troot,weff1,weff3,weff5,correction,info, &
          work%tswap,work%wswap)
      if(info/=0)return
      call linepot_line3weights_uniform_refinement_r64(ikernel,ref%linepot,device,nh,start,m,htx,group,nr,edge,rfc, &
          weff1,weff3,weff5,info)
      if(info/=0)return

      call solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref%solidangle,device,nh,start,m,htx,pself,hself,group,qhat, &
          nr,edge,deriv,hvert,rfc,troot,weff1,weff3,weff5,nmoment,moments,omega,info, &
          work%tswap,work%wswap)
      if(info/=0)return

      call qa_edge_translate_r64(ikernel,ref%qa,device,nh,start,m,htx,group,frame,qhat,nr,edge,deriv,nin,fit, &
          rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,nc,near,info,htnx,work%nclose,work%near_ids, &
          work%tswap,work%wswap)
      if(info/=0)return

      call rrq_close_matrix_r64(ikernel,zk,ref,device,nh,start,m,htx,group,frame,qhat,nv,hx,hnx,hw,hP, &
          nin,work%lp,work%far,nc,near,nout,hA,info,work%nclose,work%near_ids,inplace)
      if(info/=0)return

      call rrq_copy_out_r64(device,int(npair),m,hids,na,hA,A,info)
      end associate
      end associate

    case default
      info=-1
    end select
  end subroutine

  subroutine rrq_store_matrix_r64(plan,info)
    type(rrq_plan), intent(inout), target :: plan
    integer, intent(out) :: info
    info=0
    if(plan%rank_data%nt>0)then
      info=-6
#ifdef RRQ_CUDA
      if(plan%device=='cuda')call rrq_cuda_matrix_r64(plan%cuda,plan%rank_data,info)
#endif
    end if
#ifdef RRQ_MPI
    if(plan%comm%n>1)call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
#endif
  end subroutine

  recursive subroutine rrq_apply_mesh_r64(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow, &
      nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,nout,pot,info,tnx)
    integer, intent(in) :: ikernel
    complex(r64), intent(in) :: zk
    type(rrq_tables), intent(in) :: ref
    integer, intent(in) :: nt
    real(r64), intent(in) :: tx(3,nt)
    integer, intent(in) :: self_patch(nt),npatches
    integer(int64), intent(in) :: npair
    integer(int64), intent(in), target :: local_start(npatches+1)
    integer, intent(in), target :: local_targets(npair)
    type(rrq_plan), pointer, intent(in) :: plan
    integer, intent(in) :: flow
    integer, intent(in) :: nv
    real(r64), intent(in), target :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
    real(r64), intent(in), target :: rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
    integer, intent(in) :: ne
    real(r64), intent(in), target :: sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches)
    integer, intent(in) :: nin
    real(r64), intent(in), target :: sigma(nin,nv,npatches)
    integer, intent(in) :: nout
    real(r64), intent(out) :: pot(nout,nt)
    integer, intent(out) :: info
    real(r64), intent(in), optional :: tnx(3,nt)
    logical, allocatable, target :: self(:)
    real(r64), allocatable, target :: ptx(:,:),ptnx(:,:)
    real(r64), pointer, contiguous :: normals(:,:)
    integer(int64), pointer, contiguous :: start(:)
    integer, pointer, contiguous :: hids(:)
    logical, pointer, contiguous :: pself(:),hself(:)
    real(r64), pointer, contiguous :: htx(:,:),htnx(:,:),hx(:,:,:),hnx(:,:,:),hw(:,:),hts(:,:,:),hps(:,:,:),hvert(:,:,:)
    real(r64), pointer, contiguous :: hxbd(:,:,:,:),hxbd_deriv(:,:,:,:),hsigma(:,:,:)
    real(r64), allocatable :: pu(:,:)
    integer(int64) :: i,j,m,most
    integer :: device,err,hne,n,nc,nd,nf,nh,nr,p
    real(r64) :: t0
#ifdef RRQ_MPI
    type(comm_t) :: comm
    integer, allocatable :: rank_self(:)
    real(r64), allocatable :: rank_sigma(:,:,:),rank_pot(:,:)
#endif
#ifdef RRQ_MPI
    if(plan%comm%n>1)then
      info=-1; if(all([nv,npatches,nt]==[plan%nv,plan%npatches,plan%nt]))info=0
      call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
      if(info/=0)return
      comm=plan%comm; plan%comm%n=1
      associate(d=>plan%rank_data,g=>plan%rank_data%patches)
        allocate(rank_self(d%nt),rank_sigma(nin,nv,g%npatches),rank_pot(nout,d%nt)); rank_self=0
        do p=1,g%npatches; rank_self(d%self_offset(p)+1:d%self_offset(p)+d%self_count(p))=p; end do
        call send(comm,plan%sigma_route,nin*nv,sigma,rank_sigma,g%npatches)
        rank_pot=0
        if(g%npatches>0)call rrq_apply_mesh_r64(ikernel,zk,ref,d%nt,d%tx,rank_self,g%npatches,d%local_start,plan%npair, &
            d%local_targets,plan,flow,nv,g%sx,g%snx,g%sw,g%rts,g%rps,g%r_vert,ne,g%sxbd,g%sxbd_deriv,nin,rank_sigma, &
            nout,rank_pot,info,d%tnx)
        call send(comm,plan%pot_route,nout,rank_pot,pot,nt)
      end associate
      plan%comm=comm
      call MPI_Allreduce(MPI_IN_PLACE,info,1,MPI_INTEGER,MPI_MIN,plan%comm%id)
      return
    end if
#endif
    t0=omp_get_wtime(); info=0
    select case(flow)
    case(1)
      allocate(pu(nout,npair))
      most=max(0_int64,maxval(local_start(2:npatches+1)-local_start(:npatches)))
      !$omp parallel num_threads(plan%threads) private(err,i,j,m,normals,ptnx,ptx,self) reduction(min:info)
      allocate(ptx(3,most),self(most)); normals=>null()
      if(present(tnx))allocate(ptnx(3,most))
      !$omp do schedule(dynamic,1)
      do p=1,npatches
        i=local_start(p); j=local_start(p+1)-1; m=j-i+1
        associate(ids=>local_targets(i:j))
          ptx(:,:m)=tx(:,ids); self(:m)=self_patch(ids)==p
          if(present(tnx))then
            ptnx(:,:m)=tnx(:,ids); normals=>ptnx(:,:m)
          end if
        end associate
        call rrq_apply_r64(ikernel,zk,ref,m,ptx,self,nv,sx(:,:,p),snx(:,:,p),sw(:,p),rts(:,:,p),rps(:,:,p),r_vert(:,:,p), &
            ne,sxbd(:,:,:,p),sxbd_deriv(:,:,:,p),nin,sigma(:,:,p),plan%work(omp_get_thread_num()+1),nout,pu(:,i:j),err,normals)
        info=min(info,err)
      end do
      !$omp end do
      !$omp end parallel
      if(info/=0)return
      call rrq_copy_out_r64(0,nt,npair,local_targets,nout,pu,pot,info)

    case(2)
      device=merge(0,1,plan%device=='cpu')

      allocate(self(npair))
      do p=1,npatches
        self(local_start(p):local_start(p+1)-1)=self_patch(local_targets(local_start(p):local_start(p+1)-1))==p
      end do
      call rrq_har_r64(ref,npatches,local_start,npair,local_targets,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv, &
          nin,sigma,plan%work(1),nh,start,m,hids,pself,hself,hx,hnx,hw,hts,hps,hvert,hne,hxbd,hxbd_deriv,hsigma,info)
      if(info/=0)return
      call rrq_reserve_r64(ikernel,ref,device,nh,m,nin,nout,0,plan%work(1),info)
      if(info/=0)return
      n=ref%pg%n(ikernel); nr=ref%linepot%nr; nd=ref%qa%nd(ikernel); nc=ref%qa%nc(ikernel)
      allocate(ptx(3,m),ptnx(3,m))
      !$omp parallel do num_threads(plan%threads)
      do i=1,m
        ptx(:,i)=tx(:,hids(i)); ptnx(:,i)=0
        if(present(tnx))ptnx(:,i)=tnx(:,hids(i))
      end do

      call rrq_copy_in_r64(device,nh,start,m,ptx,ptnx,pself,hself,nv,hx,hnx,hw,hts,hps,hvert,hne,hxbd,hxbd_deriv,nin,hsigma, &
          htx,htnx,info)
      if(info/=0)return

      associate(work=>plan%work(1))
      associate(x=>work%x,nx=>work%nx,w=>work%w,rho=>work%rho,group=>work%group,u=>work%u,f=>work%f,back=>work%back, &
          frame=>work%frame,qhat=>work%qhat,edge=>work%edge,deriv=>work%deriv,fit=>work%fit,rfc=>work%rfc,troot=>work%troot, &
          weff1=>work%weff1,weff3=>work%weff3,weff5=>work%weff5,correction=>work%correction, &
          nmoment=>ref%nmoment(ikernel),moments=>work%moments,omega=>work%omega,uc=>work%uc)
      call pg_route_r64(ikernel,ref%pg,device,nh,start,m,htx,pself,hself,nv,hx,hts,hps,hvert,0,x,w,group,info,htnx, &
          work%mid_ptr,work%mid_ids)
      if(info/=0)return
      call pg_interpolate_r64(ikernel,ref%pg,device,nh,nv,hx,hnx,hts,hps,nin,hsigma, &
          n,x,nx,w,rho,info,work%mid_ptr,work%mid_pack)
      if(info/=0)return

      call lp_direct_r64(ikernel,zk,ref%pg,device,nh,start,m,htx,group,n,x,nx,w,nin,rho,work%lp,nout,u,info,htnx, &
          work%mid_ptr,work%mid_ids,work%mid_pack)
      if(info/=0)return

      nf=ref%qa%nf(ikernel)
      call rrq_density_r64(ikernel,zk,ref,device,nh,start,m,htx,group,nv,hx,hnx,hw,nin,hsigma,work%lp,nd,nf,f,back,info)
      if(info/=0)return
      call rrq_frame_r64(ikernel,ref,device,nh,nv,hx,hnx,hw,hvert,frame,qhat,info)
      if(info/=0)return
      call rrq_edge_r64(ref,device,nh,nv,hx,hne,hxbd,hxbd_deriv,nr,edge,deriv,info)
      if(info/=0)return
      call qa_build_fit_r64(ikernel,ref%qa,device,nh,frame,nv,hx,hnx,hts,hps,hvert,nr,edge,deriv,nd,nf,f,fit,info)
      if(info/=0)return

      call linepot_build_ssq_weights_r64(ikernel,ref%linepot,device,nh,start,m,htx,group,nr,edge, &
          rfc,troot,weff1,weff3,weff5,correction,info, &
          work%tswap,work%wswap)
      if(info/=0)return
      call linepot_line3weights_uniform_refinement_r64(ikernel,ref%linepot,device,nh,start,m,htx,group,nr,edge,rfc, &
          weff1,weff3,weff5,info)
      if(info/=0)return

      call solidangle_evaluate_solid_angle_integral_fast_r64(ikernel,ref%solidangle,device,nh,start,m,htx,pself,hself,group,qhat, &
          nr,edge,deriv,hvert,rfc,troot,weff1,weff3,weff5,nmoment,moments,omega,info, &
          work%tswap,work%wswap)
      if(info/=0)return

      call qa_translate_edge_integrand_r64(ikernel,ref%qa,device,nh,start,m,htx,group,frame,qhat,nr,edge,deriv,nd,nf,fit, &
          rfc,troot,weff1,weff3,weff5,correction,nmoment,moments,omega,nc,uc,info,htnx, &
          nclose=work%nclose,near_ids=work%near_ids,tswap=work%tswap,wswap=work%wswap)
      if(info/=0)return

      call rrq_close_r64(ikernel,ref,device,nh,start,m,group,frame,qhat,nc,nf,uc,back,nout,u,info,work%nclose,work%near_ids)
      if(info/=0)return

      call rrq_copy_out_r64(device,nt,m,hids,nout,u,pot,info)
      end associate
      end associate

    case default
      info=-1
    end select
    plan%device_seconds=omp_get_wtime()-t0
  end subroutine

  subroutine rrq_destroy(plan)
    type(rrq_plan), intent(inout) :: plan
    type(rrq_plan) :: blank
    integer :: i,k
#ifdef RRQ_CUDA
    call rrq_cuda_destroy(plan%cuda)
#endif
    if(allocated(plan%work))then
      do i=1,size(plan%work)
        associate(w=>plan%work(i))
        if(associated(w%start))deallocate(w%start,w%ids)
        if(associated(w%hx))deallocate(w%self,w%hx,w%hnx,w%hw,w%hts,w%hps,w%hvert,w%hxbd,w%hxbd_deriv,w%hsigma)
        if(associated(w%x).and.all(w%most>=0))deallocate(w%x,w%nx,w%w,w%rho,w%group,w%frame,w%qhat,w%edge,w%deriv,w%f,w%back, &
            w%fit,w%rfc,w%troot,w%correction,w%weff1,w%weff3,w%weff5,w%moments,w%omega,w%uc,w%u,w%far,w%near,w%A,stat=k)
        end associate
      end do
    end if
    plan=blank
  end subroutine

  subroutine rrq_surface_balls_r64(c,count,first,small,patches,x,on,traction,tnx,ball)
    type(comm_t), intent(in) :: c
    integer, intent(in) :: count(:),first,on(:)
    real(r64), intent(in) :: small,x(:,:)
    type(rrq_patches), intent(in) :: patches
    logical, intent(in) :: traction
    real(r64), intent(in), allocatable :: tnx(:,:)
    real(r64), intent(inout) :: ball(:,:)
    real(r64), allocatable :: mine(:,:),all(:,:),r2(:)
    integer(int64), allocatable :: ptr(:)
    integer, allocatable :: ids(:)
    real(r64) :: a,d(3),e(3,2),g(3),q,s,b(3),m(3,3),h(size(patches%sx,2)),uv(2,size(patches%sx,2)),v(3)
    integer(int64) :: j,npair
    integer :: i,npatches,p,t
    npatches=size(ball,2); allocate(mine(18,count(c%rank+1)),all(18,npatches))
    !$omp parallel do private(a,b,d,e,g,h,i,m,q,uv,v)
    do p=1,size(mine,2)
      associate(sx=>patches%sx(:,:,p),n=>patches%snx(:,1,p),vert=>patches%r_vert(:,:,p),c0=>ball(:3,first+p))
        a=sum(patches%sw(:,p)); q=small*sqrt(a)
        do i=1,3
          g=vert(:,mod(i,3)+1)-vert(:,i); q=max(q,0.25_r64*(2.15_r64+1/2.15_r64)*norm2(g)+norm2(vert(:,i)+g/2-c0))
        end do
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
    r2=min(ball(4,:),all(1,:)); allocate(ptr(npatches+1)); call rrq_local_targets_r64(size(x,2),x,on,npatches,ball,ptr,npair,ids)
    !$omp parallel do schedule(dynamic,16) private(a,d,g,j,q,s,t)
    do p=1,npatches
      associate(y=>all(:,p))
        do j=ptr(p),ptr(p+1)-1
          t=ids(j); a=sum((x(:,t)-ball(:3,p))**2); if(a<r2(p).or.on(t)==p)cycle
          if(on(t)>0)then
            d=x(:,t)-y(2:4); g=matmul(reshape(y(8:16),[3,3]),d); q=dot_product(d,g); s=norm2(d)
            q=8*y(17)*s**3+2*abs(q)**3/s**2-abs(dot_product(y(5:7),d)-q)
            if(q+y(18)>=0)then
              if(.not.traction)cycle
              s=0.01_r64+4*(q+abs(dot_product(y(5:7),d)-dot_product(d,g)))/s; g=y(5:7)-2*g
              if(norm2(cross(g,tnx(:,t)))<=s*norm2(g))cycle
            end if
          end if
          r2(p)=a*(1+1e-8_r64)
        end do
      end associate
    end do
#ifdef RRQ_MPI
    if(c%n>1)call MPI_Allreduce(MPI_IN_PLACE,r2,npatches,MPI_DOUBLE_PRECISION,MPI_MAX,c%id)
#endif
    ball(4,:)=min(ball(4,:),r2)
  contains
    pure function cross(a,b) result(w)
      real(r64), intent(in) :: a(3),b(3)
      real(r64) :: w(3)
      w=[a(2)*b(3)-a(3)*b(2),a(3)*b(1)-a(1)*b(3),a(1)*b(2)-a(2)*b(1)]
    end function
  end subroutine

  subroutine rrq_local_targets_r64(nt,tx,self_patch,npatches,ball,local_start,npair,local_targets)
    integer, intent(in) :: nt,self_patch(nt),npatches
    real(r64), intent(in) :: tx(3,nt),ball(4,npatches)
    integer(int64), intent(out) :: local_start(npatches+1),npair
    integer, allocatable, intent(out) :: local_targets(:)
    integer, allocatable :: first(:),next(:),first_on(:),next_on(:)
    real(r64) :: lo(3),width(3),h,r
    integer(int64) :: c
    integer :: n(3),i(3),a(3),z(3),b,j,k,l,p,pass,t
    local_start=1; npair=0
    if(npatches==0.or.nt==0)then; allocate(local_targets(0)); return; end if
    lo=minval(tx,2); width=maxval(tx,2)-lo; h=sum(sqrt(ball(4,:)))/npatches
    do while(product(aint(width/h)+1)>4._r64*nt+64); h=1.3_r64*h; end do
    n=int(width/h)+1
    allocate(first(product(n)),next(nt),first_on(npatches),next_on(nt)); first=0; first_on=0
    do t=nt,1,-1
      i=max(0,min(n-1,int((tx(:,t)-lo)/h))); b=1+i(1)+n(1)*(i(2)+n(2)*i(3))
      next(t)=first(b); first(b)=t
      if(self_patch(t)>0)then; next_on(t)=first_on(self_patch(t)); first_on(self_patch(t))=t; end if
    end do
    do pass=1,2
      !$omp parallel do schedule(dynamic,16) private(a,c,j,k,l,r,t,z)
      do p=1,npatches
        c=0; if(pass==2)c=local_start(p)-1
        r=sqrt(ball(4,p))
        a=int(max(0._r64,min(n-1._r64,(ball(:3,p)-r-lo)/h-1)))
        z=int(max(0._r64,min(n-1._r64,(ball(:3,p)+r-lo)/h+1)))
        do l=a(3),z(3); do k=a(2),z(2); do j=a(1),z(1)
          t=first(1+j+n(1)*(k+n(2)*l))
          do while(t>0)
            if(self_patch(t)/=p.and.(tx(1,t)-ball(1,p))**2+(tx(2,t)-ball(2,p))**2+(tx(3,t)-ball(3,p))**2<ball(4,p))then
              c=c+1; if(pass==2)local_targets(c)=t
            end if
            t=next(t)
          end do
        end do; end do; end do
        t=first_on(p)
        do while(t>0)
          c=c+1; if(pass==2)local_targets(c)=t
          t=next_on(t)
        end do
        if(pass==1)local_start(p+1)=c
      end do
      if(pass==2)exit
      do p=1,npatches; local_start(p+1)=local_start(p+1)+local_start(p); end do
      npair=local_start(npatches+1)-1; allocate(local_targets(npair))
    end do
  end subroutine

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
