! CPU: the patches one rank holds, on 1 to N threads. One thread works on one patch at a time.
module rrq_cpu
  use iso_c_binding, only: c_loc, c_f_pointer
  use omp_lib, only: omp_get_thread_num, omp_get_max_threads
  use rrq_device
  use rrq16_mod
  implicit none
  private
  public :: rrq_cpu_create_r64, rrq_cpu_apply_r64, rrq_cpu_matrix_r64
  type, public :: rrq_cpu_plan
    private
    integer :: threads=1
    type(rrq_layer), allocatable :: layers(:)
    integer(int64), allocatable :: tptr(:),tpair(:)          ! the patch-target pairs of each target
    type(rrq16_workspace), allocatable :: work(:)            ! one per thread
    integer(int64) :: block=0                                ! reals in the matrix for one patch-target pair
    real(r64), allocatable :: A(:)                           ! all matrices, once rrq_store_matrix_r64 has run
  end type
contains
  subroutine rrq_cpu_create_r64(d,number,layers,rank_data,info)
    type(rrq_cpu_plan), intent(inout), target :: d
    integer, intent(in) :: number                            ! threads, or 0 for OMP_NUM_THREADS
    type(rrq_layer), intent(in) :: layers(:)
    type(rrq_rank_data), intent(in), target :: rank_data
    integer, intent(out) :: info
    integer(int64), allocatable :: at(:)
    integer(int64) :: c,pairs
    integer :: k,t
    info=0; k=layers(1)%kernel; d%layers=layers
    d%threads=number; if(number<1)d%threads=omp_get_max_threads()
    d%block=int(rrq_nout(k),int64)*rrq_nin(k)*size(rank_data%patches%sx,2)*merge(2,1,rrq_helm(k))
    pairs=size(rank_data%local_targets,kind=int64)
    allocate(d%work(d%threads),d%tptr(rank_data%nt+1),d%tpair(pairs)); d%tptr=0; d%tptr(1)=1
    do c=1,pairs; t=rank_data%local_targets(c); d%tptr(t+1)=d%tptr(t+1)+1; end do
    do t=1,rank_data%nt; d%tptr(t+1)=d%tptr(t+1)+d%tptr(t); end do
    at=d%tptr(:rank_data%nt)
    do c=1,pairs; t=rank_data%local_targets(c); d%tpair(at(t))=c; at(t)=at(t)+1; end do
  end subroutine

  subroutine rrq_cpu_apply_r64(d,rank_data,sigma,pot,info)
    type(rrq_cpu_plan), intent(inout), target :: d
    type(rrq_rank_data), intent(in), target :: rank_data
    real(r64), intent(in), contiguous, target :: sigma(:,:,:)          ! (nin,nv,np), 2*nin for Helmholtz
    real(r64), intent(out), contiguous, target :: pot(:,:)   ! (nout,nt), 2*nout for Helmholtz
    integer, intent(out) :: info
    real(r64), allocatable, target :: pair_pot(:,:)          ! one column per patch-target pair, patch by patch
    complex(r64), pointer, contiguous :: zpair_pot(:,:)      ! the same numbers, for Helmholtz
    ! For one patch. The kernels take real or complex arguments. Those left null or unallocated count as absent.
    integer, allocatable :: ids(:)
    logical, allocatable :: self(:)
    real(r64), allocatable :: tx(:,:),tnx(:,:),pot1(:,:)     ! pot1 and zpot1: one layer
    complex(r64), allocatable :: zpot1(:,:)
    real(r64), pointer, contiguous :: rsigma(:,:)
    complex(r64), pointer, contiguous :: zsigma(:,:)
    real(r64) :: tim(10)
    integer(int64) :: c,i,j,k,m,most
    integer :: err,l,n,nin,nout,np,nv,p,rows,t
    logical :: helm
    external :: dgemv,zgemv
    l=d%layers(1)%kernel; nin=rrq_nin(l); nout=rrq_nout(l); helm=rrq_helm(l); info=0
    np=rank_data%patches%np; nv=size(sigma,2); n=nin*nv
    most=maxval(rank_data%local_start(2:np+1)-rank_data%local_start(:np))
    allocate(pair_pot(size(pot,1),size(rank_data%local_targets,kind=int64)))
    if(helm)call c_f_pointer(c_loc(pair_pot),zpair_pot,shape(pair_pot,kind=int64)/[2,1])
    !$omp parallel num_threads(d%threads) private(c,err,i,ids,j,k,l,m,pot1,rows,rsigma,self,tim,tnx,tx,zpot1,zsigma)
    if(helm)then; allocate(zpot1(nout,most)); else; allocate(pot1(nout,most)); end if
    !$omp do schedule(dynamic,1) reduction(min:info)
    do p=1,np
      i=rank_data%local_start(p); j=rank_data%local_start(p+1)-1; m=j-i+1; if(m==0)cycle
      if(allocated(d%A))then                                 ! the stored matrix is rows by n
        k=(i-1)*d%block+1; rows=nout*int(m)
        if(helm)then                                         ! zgemv reads pairs of reals as complex numbers
          call zgemv('N',rows,n,(1._r64,0._r64),d%A(k),rows,sigma(1,1,p),1,(0._r64,0._r64),pair_pot(1,i),1)
        else
          call dgemv('N',rows,n,1._r64,d%A(k),rows,sigma(1,1,p),1,0._r64,pair_pot(1,i),1)
        end if
        cycle
      end if
      ids=rank_data%local_targets(i:j); tx=rank_data%tx(:,ids); if(allocated(rank_data%tnx))tnx=rank_data%tnx(:,ids)
      self=ids>rank_data%self_offset(p).and.ids<=rank_data%self_offset(p)+rank_data%self_count(p)
      rsigma=>null(); zsigma=>null()
      if(helm)then; call c_f_pointer(c_loc(sigma(1,1,p)),zsigma,[nin,nv]); else; rsigma=>sigma(:,:,p); end if
      pair_pot(:,i:j)=0; tim=0
      do l=1,size(d%layers)
        associate(y=>d%layers(l),g=>rank_data%patches,w=>d%work(omp_get_thread_num()+1))
          call rrq16_apply_r64(y%kernel,m,tx,self,g%sx(:,:,p),g%snx(:,:,p),g%sw(:,p),g%rts(:,:,p),g%rps(:,:,p), &
              nin,nout,ref16,w,tim,err,sigma=rsigma,pot=pot1,zsigma=zsigma,zpot=zpot1,zpars=[y%zk],tnx=tnx, &
              r_vert=g%r_vert(:,:,p),sxbd=g%sxbd(:,:,:,p),sxbd_deriv=g%sxbd_deriv(:,:,:,p))
          if(err/=0)then; info=min(info,-100-abs(err)); exit; end if
          if(helm)then; zpair_pot(:,i:j)=zpair_pot(:,i:j)+y%coef*zpot1(:,:m)
          else; pair_pot(:,i:j)=pair_pot(:,i:j)+y%coef%re*pot1(:,:m); end if
        end associate
      end do
    end do
    ! Add in a fixed order, so the result does not depend on the threads.
    !$omp do schedule(static)
    do t=1,rank_data%nt
      pot(:,t)=0
      do c=d%tptr(t),d%tptr(t+1)-1; pot(:,t)=pot(:,t)+pair_pot(:,d%tpair(c)); end do
    end do
    !$omp end parallel
  end subroutine

  ! Each patch's matrix, into A. Without A, it stays in d%A for every later apply.
  subroutine rrq_cpu_matrix_r64(d,rank_data,info,A)
    type(rrq_cpu_plan), intent(inout), target :: d
    type(rrq_rank_data), intent(in), target :: rank_data
    integer, intent(out) :: info
    real(r64), intent(out), contiguous, target, optional :: A(:)
    real(r64), allocatable, target :: kept(:)
    real(r64), pointer, contiguous :: B(:)                   ! A or kept
    complex(r64), pointer, contiguous :: zB(:)               ! the same numbers, for Helmholtz
    ! For one patch, as in apply
    integer, allocatable :: ids(:)
    logical, allocatable :: self(:)
    real(r64), allocatable :: tx(:,:),tnx(:,:),A1(:)         ! A1 and zA1: one layer
    complex(r64), allocatable :: zA1(:)
    real(r64) :: tim(10)
    integer(int64) :: i,j,k,m,most,n
    integer :: err,l,nin,nout,np,p
    logical :: helm
    info=0
    if(allocated(d%A))then; if(present(A))A=d%A; return; end if
    l=d%layers(1)%kernel; nin=rrq_nin(l); nout=rrq_nout(l); helm=rrq_helm(l); np=rank_data%patches%np
    most=maxval(rank_data%local_start(2:np+1)-rank_data%local_start(:np))
    if(present(A))then; B=>A
    else; allocate(kept(size(rank_data%local_targets,kind=int64)*d%block)); B=>kept; end if
    if(helm)call c_f_pointer(c_loc(B),zB,[size(B,kind=int64)/2])
    !$omp parallel num_threads(d%threads) private(A1,err,i,ids,j,k,l,m,n,self,tim,tnx,tx,zA1)
    if(helm)then; allocate(zA1(most*d%block/2)); else; allocate(A1(most*d%block)); end if
    !$omp do schedule(dynamic,1) reduction(min:info)
    do p=1,np
      i=rank_data%local_start(p); j=rank_data%local_start(p+1)-1; m=j-i+1; if(m==0)cycle
      ids=rank_data%local_targets(i:j); tx=rank_data%tx(:,ids); if(allocated(rank_data%tnx))tnx=rank_data%tnx(:,ids)
      self=ids>rank_data%self_offset(p).and.ids<=rank_data%self_offset(p)+rank_data%self_count(p)
      k=(i-1)*d%block; n=m*d%block; B(k+1:k+n)=0; tim=0      ! this patch's matrix is n reals, after the first k
      do l=1,size(d%layers)
        associate(y=>d%layers(l),g=>rank_data%patches,w=>d%work(omp_get_thread_num()+1))
          call rrq16_matrix_r64(y%kernel,m,tx,self,g%sx(:,:,p),g%snx(:,:,p),g%sw(:,p),g%rts(:,:,p),g%rps(:,:,p), &
              nin,nout,ref16,w,tim,err,A=A1,zA=zA1,zpars=[y%zk],tnx=tnx, &
              r_vert=g%r_vert(:,:,p),sxbd=g%sxbd(:,:,:,p),sxbd_deriv=g%sxbd_deriv(:,:,:,p))
          if(err/=0)then; info=min(info,-100-abs(err)); exit; end if
          if(helm)then; zB(k/2+1:(k+n)/2)=zB(k/2+1:(k+n)/2)+y%coef*zA1(:n/2)
          else; B(k+1:k+n)=B(k+1:k+n)+y%coef%re*A1(:n); end if
        end associate
      end do
    end do
    !$omp end parallel
    if(info==0.and..not.present(A))call move_alloc(kept,d%A)
  end subroutine
end module
