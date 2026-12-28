! CUDA: one GPU for one rank. The applies are in rrq.f90, step by step. What is left here is the matrix of order 8, from the plans of
! rrq8_cuda, which nothing creates yet: it returns -6.
module rrq_cuda
  use iso_fortran_env, only: r32=>real32
  use iso_c_binding, only: c_int, c_ptr, c_associated
  use rrq_device
  use rrq8_cuda
  implicit none
  private
  public :: rrq_cuda_create_r64, rrq_cuda_matrix_r64, rrq_cuda_destroy
  type, public :: rrq_cuda_plan
    private
    type(rrq_layer), allocatable :: layers(:)
    type(c_ptr), allocatable :: plan(:)                      ! one per layer
    integer :: bits=0                                        ! precision of the sums, 32 or 64
  end type
  interface
    integer(c_int) function cudaSetDevice(device) bind(C,name='cudaSetDevice')
      import
      integer(c_int), value :: device
    end function
  end interface
contains
  ! Orders 16 and 8 have no plan: rrq.f90 runs their steps on the current GPU of this rank.
  subroutine rrq_cuda_create_r64(number,info)
    integer, intent(in) :: number                            ! which GPU
    integer, intent(out) :: info
    info=0; if(cudaSetDevice(number)/=0)info=-4
  end subroutine

  ! Order 8 only. The combined matrix in A, one block per patch, and the targets of each patch in rank_data. Without A,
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
      call rrq8_cuda_destroy(d%plan(i))
    end do
    deallocate(d%plan)
  end subroutine
end module
