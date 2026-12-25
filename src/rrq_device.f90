! What rrq.f90 and the CPU, Metal and CUDA files share: the default device, the data types, the kernel table and the
! reference tables. No MPI here.
module rrq_device
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_int
  use rrq16_mod
  implicit none
  private
  public :: r64, int64, rrq_reference, rrq_supported, rrq_radius, rrq_refusal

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

  ! What runs today: one row for each order, device and precision. rrq_create returns info=-2 for a combination without a
  ! row, and -5 for a kernel without an x. To add one, write its kernels, its row and its call in the device's file.
  !   nv       nodes per patch: 136 is order 16, 36 is order 8 and 10 is order 4
  !   bits     precision of the sums. On Metal, 64 is pairs of FP32 numbers and 32 is FP32 throughout. On CUDA, 32 keeps near
  !            and self in FP64
  !   kernels  1 to 13 of rrq16_mod: Laplace DLP SLPn SLP DLPn DLPnn, Helmholtz DLP SLP SLPn DLPn, Stokes DLP SLP SLPn DLPn
  ! No row yet: FP16, FP32 on the CPU, and order 4 on a GPU. No row by choice: order 16 in FP32. Its GPU plans exist, but
  ! on Metal their errors are 3e-3 for Laplace DLP and of order 1 for DLPn and Stokes. Order 8 in FP32 is better and faster.
  type, public :: rrq_row
    integer :: nv
    character(5) :: device
    integer :: bits
    character(15) :: kernels
  end type
  type(rrq_row), parameter, public :: rrq_table(*)=[ &
      !       nv  device   bits  Lapla Helm Stok
      rrq_row(136,'cpu  ', 64, 'xxxxx xxxx xxxx'), &
      rrq_row(136,'metal', 64, 'xxxx- xxxx xxxx'), &
      rrq_row(136,'cuda ', 64, 'xxxx- xxxx xxxx'), &
      rrq_row( 36,'cpu  ', 64, 'xxxxx xxxx xxxx'), &
      rrq_row( 36,'metal', 32, 'xxxx- xxxx xxxx'), &
      rrq_row( 36,'cuda ', 64, 'xxxx- xxxx xxxx'), &
#ifdef RRQ_ORDER4
      rrq_row( 10,'cpu  ', 64, 'xxxxx xxxx xxxx'), &
#endif
      rrq_row( 36,'cuda ', 32, 'xxxx- xxxx xxxx')]

  type(rrq16_reference), public, protected, save, target :: ref16
  type(rrq_gpu_mid), public, protected, save, target :: gpu_mid       ! built for GPU runs only
  logical, save :: ready=.false.

  ! info, the same on every rank:  -1 layers or input  -2 order, edge samples, mid levels or precision on this device
  ! -3 device not built in  -4 no such device  -5 kernel not on this device  -6 no matrix on this device
  ! -100 and below: the kernel's or GPU plan's own code
contains
  ! 0 if rrq_table has the order, device and precision with all these kernels, else -2 or -5.
  pure integer function rrq_supported(nv,device,bits,kernels) result(info)
    integer, intent(in) :: nv,bits,kernels(:)
    character(*), intent(in) :: device
    type(rrq_row) :: r
    integer :: i,k,l
    info=-2
    do i=1,size(rrq_table)
      r=rrq_table(i); if(r%nv/=nv.or.r%device/=device.or.r%bits/=bits)cycle
      info=0
      do l=1,size(kernels)
        k=kernels(l); k=k+merge(1,0,k>5)+merge(1,0,k>9)      ! past the blanks between the families
        if(r%kernels(k:k)/='x')info=-5
      end do
    end do
  end function

  ! Why rrq_supported said no, with what the order and device do have.
  function rrq_refusal(nv,device,bits,info) result(text)
    integer, intent(in) :: nv,bits,info
    character(*), intent(in) :: device
    character(:), allocatable :: text,rows
    character(64) :: b
    integer :: i
    rows=''
    do i=1,size(rrq_table)
      if(rrq_table(i)%nv/=nv.or.rrq_table(i)%device/=device)cycle
      write(b,'(i0)')rrq_table(i)%bits; if(rows/='')rows=rows//' or'; rows=rows//' bits='//trim(b)
    end do
    write(b,'(i0,a,i0)')nv,' nodes per patch, bits=',bits
    text='no '//trim(b)//' on '//trim(device)
    if(info==-5)text='a kernel is missing with '//trim(b)//' on '//trim(device)
    if(info/=-5.and.rows/='')text=text//', only'//rows
    text=text//'. See rrq_table in src/rrq_device.f90'
  end function

  ! The radius of a patch's local ball over sqrt(area). Beyond it the plain sum over the patch's nodes is accurate enough,
  ! which takes a longer distance with fewer nodes. At order 4 the double layers and the Stokes SLPn almost vanish along
  ! the surface, so targets on it take a smaller radius than targets off it. rrq_create chooses by patch.
  elemental real(r64) function rrq_radius(nv,kernel,surface) result(r)
    integer, intent(in) :: nv,kernel
    logical, intent(in) :: surface                           ! for targets on the surface only
    real(r64), parameter :: order4(13)=[3._r64,3._r64,3.2_r64,3.6_r64,3.2_r64, 3._r64,3.2_r64,3._r64,3.6_r64, &
        3.4_r64,2.6_r64,3.4_r64,3._r64]
    real(r64), parameter :: order4_surface(13)=[1.75_r64,3._r64,3.2_r64,3.6_r64,3.2_r64, 1.75_r64,3.2_r64,3._r64,3.6_r64, &
        2.05_r64,2.6_r64,2.05_r64,3._r64]
    r=1.75_r64; if(any(kernel==[RRQ16_LAP3DDLPN,RRQ16_LAP3DDLPNN,RRQ16_HELM3DDLPN]))r=2
    if(nv==36)r=2.5_r64
    if(nv==10)r=merge(order4_surface(kernel),order4(kernel),surface)
  end function

  ! The tables of order 16 on the reference triangle: nodes, weights, interpolation, edge rules. Built once per run and
  ! shared by all plans. Orders 8 and 4 have theirs in rrq_cpu, rrq_cuda and rrq_metal.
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
