! What rrq.f90 and the CPU, Metal and CUDA files share: the default device, the data types, the kernel table and the
! reference tables. No MPI here.
module rrq_device
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_int
  use rrq16_mod
  implicit none
  private
  public :: r64, int64, rrq_reference

  ! The device for the whole mesh, unless the caller names one in create. One per run for now.
  character(8), parameter, public :: default_device='cpu'            ! all ranks, OMP_NUM_THREADS threads each
  ! character(8), parameter, public :: default_device='cpu:24'       ! all ranks, 24 threads each
  ! character(8), parameter, public :: default_device='metal:0'      ! Apple GPU 0, driven by rank 0
  ! character(8), parameter, public :: default_device='cuda:0'       ! NVIDIA GPU 0, driven by rank 0

  type, public :: rrq_patches
    integer :: np=0
    real(r64), allocatable :: sx(:,:,:),snx(:,:,:),sw(:,:)   ! (3,nv,np), (3,nv,np), (nv,np)
    real(r64), allocatable :: rts(:,:,:),rps(:,:,:)          ! (3,nv,np), reference derivatives
    real(r64), allocatable :: r_vert(:,:,:)                  ! (3,3,np)
    real(r64), allocatable :: sxbd(:,:,:,:),sxbd_deriv(:,:,:,:)        ! (3,ne,3,np)
  end type
  type, public :: rrq_targets
    integer :: nt=0
    real(r64), allocatable :: tx(:,:),tnx(:,:)               ! (3,nt), normals for Stokes traction only
    integer, allocatable :: patch(:)                         ! global number of the patch it lies on, or 0
  end type
  type, public :: rrq_layer
    integer :: kernel=0
    complex(r64) :: coef=1
    complex(r64) :: zk=0                                     ! wavenumber, Helmholtz only
  end type

  ! Everything one MPI rank works on. The CPU, Metal and CUDA files see only this.
  type, public :: rrq_rank_data
    type(rrq_patches) :: patches                             ! the np patches this rank evaluates
    integer :: nt=0                                          ! number of targets near them
    real(r64), allocatable :: tx(:,:)                        ! (3,nt) targets
    real(r64), allocatable :: tnx(:,:)                       ! (3,nt) target normals, Stokes traction only
    ! The local ball of each patch. Targets inside it are mid, near or self. The far sum takes the others.
    real(r64), allocatable :: ball(:,:)                      ! (4,np) center and radius squared
    ! The targets inside the ball of patch p are local_targets(local_start(p):local_start(p+1)-1).
    integer(int64), allocatable :: local_start(:)            ! (np+1)
    integer, allocatable :: local_targets(:)
    ! The targets on patch p itself are numbers self_offset(p)+1 to self_offset(p)+self_count(p).
    integer, allocatable :: self_offset(:),self_count(:)     ! (np)
  end type

  ! The mid levels of ref16 in the form the GPU plans take: 32-bit integers, and one matrix after another in interp.
  type, public :: rrq_gpu_mid
    integer(c_int), allocatable :: nodes(:),groups(:)        ! of each level
    integer(c_int), allocatable :: offsets(:),types(:)       ! of each group
    real(r64), allocatable :: interp(:)                      ! nodes(l) x 136 for each level l
  end type

  ! Kernels 1 to 13 of rrq16_mod, with its nin and nout. Layers of one plan share a group. Helmholtz is complex.
  integer, parameter, public :: rrq_group(13)=[1,2,1,2,3,4,4,5,5,6,6,7,7]
  integer, parameter, public :: rrq_nin(13)=[1,1,1,1,1,1,1,1,1,3,3,3,3],rrq_nout(13)=[1,3,1,3,6,1,1,3,3,3,3,3,3]
  logical, parameter, public :: rrq_helm(13)=rrq_group==4.or.rrq_group==5
  type(rrq16_reference), public, protected, save, target :: ref16
  type(rrq_gpu_mid), public, protected, save, target :: gpu_mid       ! built for GPU runs only
  logical, save :: ready=.false.

  ! info, the same on every rank:  -1 layers or input  -2 order, edge samples, mid levels or precision on this device
  ! -3 device not built in  -4 no such device  -5 kernel not on this device  -6 no matrix on this device
  ! -100 and below: the kernel's or GPU plan's own code
contains
  ! The tables of order 16 on the reference triangle: nodes, weights, interpolation, edge rules. Built once per run and
  ! shared by all plans. Order 8 has its own in rrq_cuda and rrq_metal.
  subroutine rrq_reference(device,info)
    character(*), intent(in) :: device
    integer, intent(out) :: info
    integer :: l,n,a,b
    info=0
    if(.not.ready)call rrq16_reference_r64(ref16,info)
    ready=info==0
    if(.not.ready.or.device=='cpu'.or.allocated(gpu_mid%nodes))return
    n=size(ref16%mid)-1                                      ! the same mid levels for the GPU, any number of them
    gpu_mid%nodes=int(ref16%mid(1:n)-ref16%mid(0:n-1)); gpu_mid%groups=int(ref16%levels(1:n)-ref16%levels(0:n-1))
    gpu_mid%offsets=int(ref16%offsets); gpu_mid%types=int(ref16%types)
    allocate(gpu_mid%interp(0))
    do l=1,n
      a=int(ref16%mid(l-1))+1; b=int(ref16%mid(l))
      gpu_mid%interp=[gpu_mid%interp,reshape(ref16%mid_p(a:b,:),[(b-a+1)*136])]
    end do
  end subroutine
end module
