module rrq_device
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_int, c_ptr, c_null_ptr, c_loc, c_f_pointer, c_associated
  use rrq16_mod
#ifdef RRQ_METAL
  use rrq16_metal, only: rrq16_metal_tables, rrq16_metal_copy_in_r64, rrq16_metal_density_r64, rrq16_metal_close_r64
  use rrq8_metal, only: rrq8_metal_sources, rrq8_metal_tables, rrq8_metal_copy_in_r32, rrq8_metal_copy_out_r32, rrq8_metal_close_r32
  use patchgeom, only: pg_gpu_reserve, pg_gpu_copy, pg_gpu_free
  use lp8_kernels_mod, only: lp8_gpu_helm3d_density_r32
  use rrq8_tables_mod, only: rrq8_reference_tables, rrq8_metal_reference_r64
#elif defined(RRQ_CUDA)
  use rrq8_cuda, only: cuda8_tables=>rrq8_tables, rrq4_tables, rrq8_sources, rrq8_cuda_tables_r64, rrq8_cuda_reserve_r32, &
      rrq8_cuda_copy_in_r32, rrq8_cuda_copy_out_r32, rrq8_gpu_density_r32, rrq8_gpu_close_r32
  use rrq16_cuda, only: rrq16_cuda_vr_sources, rrq16_cuda_reserve_r64, rrq16_cuda_copy_in_r64
#endif
#if defined(RRQ_ORDER4) && (defined(RRQ_METAL) || defined(RRQ_CUDA))
  use rrq4_tables_mod, only: rrq4_reference_tables, rrq4_gpu_reference_r64
#endif
  implicit none
  private
  public :: r64, int64, rrq_reference, rrq_supported, rrq_radius, rrq_refusal, rrq_copy_in_r64, rrq_copy_out_r64
  public :: rrq_gpu_tables, rrq_gpu_reserve, rrq_gpu_density_r64, rrq_gpu_close_r64

  character(8), parameter, public :: default_device='cpu'

  type, public :: rrq_patches
    integer :: npatches=0
    real(r64), allocatable :: sx(:,:,:),snx(:,:,:),sw(:,:)
    real(r64), allocatable :: rts(:,:,:),rps(:,:,:)
    real(r64), allocatable :: r_vert(:,:,:)
    real(r64), allocatable :: sxbd(:,:,:,:),sxbd_deriv(:,:,:,:)
  end type
  type, public :: rrq_targets
    integer :: nt=0
    real(r64), allocatable :: tx(:,:),tnx(:,:)
    integer, allocatable :: patch(:)
  end type
  type, public :: rrq_layer
    integer :: kernel=0
    complex(r64) :: coef=1
    complex(r64) :: zk=0
  end type

  type, public :: rrq_rank_data
    type(rrq_patches) :: patches
    integer :: nt=0
    real(r64), allocatable :: tx(:,:)
    real(r64), allocatable :: tnx(:,:)
    real(r64), allocatable :: ball(:,:)
    integer(int64), allocatable :: local_start(:)
    integer, allocatable :: local_targets(:)
    integer, allocatable :: self_offset(:),self_count(:)
  end type

  type, public :: rrq_gpu_mid
    integer(c_int), allocatable :: nodes(:),groups(:)
    integer(c_int), allocatable :: offsets(:),types(:)
    real(r64), allocatable :: interp(:)
  end type

  integer, parameter, public :: rrq_group(13)=[1,2,1,2,3,4,4,5,5,6,6,7,7]
  integer, parameter, public :: rrq_nin(13)=[1,1,1,1,1,1,1,1,1,3,3,3,3],rrq_nout(13)=[1,3,1,3,6,1,1,3,3,3,3,3,3]
  logical, parameter, public :: rrq_helm(13)=rrq_group==4.or.rrq_group==5

  type, public :: rrq_row
    integer :: nv
    character(5) :: device
    integer :: bits
    character(15) :: kernels
  end type
  type(rrq_row), parameter, public :: rrq_table(*)=[ &
      rrq_row(136,'cpu  ', 64, 'xxxxx xxxx xxxx'), &
      rrq_row(136,'metal', 64, 'xxxx- xxxx xxxx'), &
      rrq_row(136,'cuda ', 64, 'xxxx- xxxx xxxx'), &
      rrq_row( 36,'cpu  ', 64, 'xxxxx xxxx xxxx'), &
      rrq_row( 36,'metal', 32, 'xxxx- xxxx xxxx'), &
#ifdef RRQ_ORDER4
      rrq_row( 10,'cpu  ', 64, 'xxxxx xxxx xxxx'), &
      rrq_row( 10,'metal', 32, 'xxxx- xxxx xxxx'), &
      rrq_row( 10,'cuda ', 32, 'xxxx- xxxx xxxx'), &
#endif
      rrq_row( 36,'cuda ', 32, 'xxxx- xxxx xxxx')]

  type(rrq16_reference), public, save, target :: ref16
  type(rrq_gpu_mid), public, protected, save, target :: gpu_mid
  logical, save :: ready=.false.
#ifdef RRQ_METAL
  type(rrq8_reference_tables), public, protected, save, target :: ref8
  type(rrq8_metal_tables), public, protected, save, target :: tables8
  type(rrq16_metal_tables), save, target :: tables16
  type(rrq8_metal_tables), save, target :: tables4
#elif defined(RRQ_CUDA)
  type(cuda8_tables), save, target :: tables8
  type(rrq4_tables), save, target :: tables4
#endif
#if defined(RRQ_ORDER4) && (defined(RRQ_METAL) || defined(RRQ_CUDA))
  type(rrq4_reference_tables), save, target :: ref4
#endif

contains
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
        k=kernels(l); k=k+merge(1,0,k>5)+merge(1,0,k>9)
        if(r%kernels(k:k)/='x')info=-5
      end do
    end do
  end function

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

  elemental real(r64) function rrq_radius(nv,kernel,surface) result(r)
    integer, intent(in) :: nv,kernel
    logical, intent(in) :: surface
    real(r64), parameter :: order4(13)=[3._r64,3._r64,3.2_r64,3.6_r64,3.2_r64, 3._r64,3.2_r64,3._r64,3.6_r64, &
        3.4_r64,2.6_r64,3.4_r64,3._r64]
    real(r64), parameter :: order4_surface(13)=[1.75_r64,3._r64,3.2_r64,3.6_r64,3.2_r64, 1.75_r64,3.2_r64,3._r64,3.6_r64, &
        2.05_r64,2.6_r64,2.05_r64,3._r64]
    r=1.75_r64; if(any(kernel==[RRQ16_LAP3DDLPN,RRQ16_LAP3DDLPNN,RRQ16_HELM3DDLPN]))r=2
    if(nv==36)r=2.5_r64
    if(nv==10)r=merge(order4_surface(kernel),order4(kernel),surface)
  end function

  subroutine rrq_reference(info)
    integer, intent(out) :: info
    integer :: l,n,a,b
    info=0
    if(.not.ready)call rrq16_reference_r64(ref16,info)
    ready=info==0
    if(.not.ready.or.allocated(gpu_mid%nodes))return
    n=size(ref16%levels)-1
    gpu_mid%nodes=int(ref16%mid(1:n)-ref16%mid(0:n-1)); gpu_mid%groups=int(ref16%levels(1:n)-ref16%levels(0:n-1))
    gpu_mid%offsets=int(ref16%offsets); gpu_mid%types=int(ref16%types)
    allocate(gpu_mid%interp(0))
    do l=1,n
      a=int(ref16%mid(l-1))+1; b=int(ref16%mid(l))
      gpu_mid%interp=[gpu_mid%interp,reshape(ref16%mid_p(a:b,:),[(b-a+1)*136])]
    end do
  end subroutine

  subroutine rrq_gpu_tables(nv,tables,n,nfit)
    integer, intent(in) :: nv
    type(c_ptr), intent(inout) :: tables
    integer, intent(inout) :: n(13),nfit(13)
#ifdef RRQ_METAL
    integer :: info
    if(nv==136)then
      call rrq_reference(info); if(info/=0)return
      associate(a=>tables16,b=>gpu_mid,c=>ref16)
        a%nodes=b%nodes; a%groups=b%groups; a%offsets=c_loc(b%offsets); a%types=c_loc(b%types)
        a%interp=c_loc(b%interp); a%weights=c_loc(c%mid_w); a%gl=c_loc(c%tgl); a%wgl=c_loc(c%wgl); a%leg=c_loc(c%legmat)
        a%wparam=c_loc(c%wparam); a%refine=c_loc(c%refine); a%koorn_v=c_loc(c%koorn_v); a%koorn_u=c_loc(c%koorn_u)
      end associate
      tables=c_loc(tables16); n=sum(gpu_mid%nodes)
      nfit=[1,1,1,1,0, 1,1,1,1, 1,1,1,1]
    end if
#ifdef RRQ_ORDER4
    if(nv==10)then
      if(.not.c_associated(tables4%rho))call rrq4_gpu_reference_r64(ref4,tables4,info)
      if(c_associated(tables4%rho))tables=c_loc(tables4)
      n=maxval(ref4%last)
      nfit=[160,480,25,123,0, 250,250,1110,1480, 828,444,828,828]
    end if
#endif
    if(nv/=36)return
    if(.not.c_associated(tables8%gl))call rrq8_metal_reference_r64(ref8,tables8)
    tables=c_loc(tables8); n=size(ref8%mid_weights)
    nfit=[2776,2952,3564,2332,0, 5856,7236,12192,18816, 4128,4716,4128,4128]
#elif defined(RRQ_CUDA)
    real(r64) :: uv(2,36),w(36)
    integer :: info
#ifdef RRQ_ORDER4
    if(nv==10)then
      if(.not.c_associated(tables4%rho))call rrq4_gpu_reference_r64(ref4,tables4,info)
      tables4%edge_dp=c_loc(ref4%cpu%edge_dp); tables4%corners=c_loc(ref4%cpu%corners)
      if(c_associated(tables4%rho))tables=c_loc(tables4)
      n=maxval(ref4%last)
    end if
#endif
    if(nv/=36)return
    if(tables8%mid_nodes(1)/=36)call rrq8_cuda_tables_r64(tables8,uv,w,info)
    tables=c_loc(tables8); n=size(tables8%mid_w)
#endif
  end subroutine

  subroutine rrq_copy_in_r64(device,npatches,local_start,m,tx,tnx,self,hself,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv, &
      nin,sigma,htx,htnx,info)
    integer, intent(in) :: device,npatches
    integer(int64), pointer, contiguous, intent(inout) :: local_start(:)
    integer(int64), intent(in) :: m
    real(r64), pointer, contiguous, intent(in) :: tx(:,:),tnx(:,:)
    logical, pointer, contiguous, intent(inout) :: self(:),hself(:)
    integer, intent(in) :: nv
    real(r64), pointer, contiguous, intent(inout) :: sx(:,:,:),snx(:,:,:),sw(:,:),rts(:,:,:),rps(:,:,:),r_vert(:,:,:)
    integer, intent(in) :: ne
    real(r64), pointer, contiguous, intent(inout) :: sxbd(:,:,:,:),sxbd_deriv(:,:,:,:)
    integer, intent(in) :: nin
    real(r64), pointer, contiguous, intent(inout) :: sigma(:,:,:)
    real(r64), pointer, contiguous, intent(out) :: htx(:,:),htnx(:,:)
    integer, intent(out) :: info
#ifdef RRQ_METAL
    real(r64), parameter :: along(2,3)=reshape([0._r64,-.5_r64,.5_r64,0._r64,-.5_r64,.5_r64],[2,3])
    type(rrq8_metal_sources) :: a
    type(c_ptr) :: tables,p(7)
    real(r64), allocatable, target :: edge(:,:,:,:),deriv(:,:,:,:)
    integer(int64) :: address(7)
    integer :: e,i,n(13),nfit(13)
#elif defined(RRQ_CUDA)
    type(rrq8_sources) :: a
    type(rrq16_cuda_vr_sources) :: a16
    type(c_ptr) :: p(7)
    integer(int64) :: address(7)
    type(c_ptr) :: tables
    integer :: n(13),nfit(13)
#endif
    info=merge(0,-3,device==0)
    htx=>tx; htnx=>tnx
#ifdef RRQ_METAL
    if(device==0)return
    call rrq_gpu_tables(nv,tables,n,nfit)
    if(nv==136)info=rrq16_metal_copy_in_r64(tables16,npatches,ne,sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,local_start,m,tx,tnx, &
        self,hself,nin,sigma,address)
    a%patches=npatches; a%sx=c_loc(sx); a%snx=c_loc(snx); a%sw=c_loc(sw); a%vertices=c_loc(r_vert)
#ifdef RRQ_ORDER4
    if(nv==10.and.c_associated(tables4%rho).and.any(ne==[0,4]))then
      a%rts=c_loc(rts); a%rps=c_loc(rps); a%sxbd=c_loc(sxbd); a%dsxbd=c_loc(sxbd_deriv)
      if(ne==0)then
        allocate(edge(3,4,3,npatches),deriv(3,4,3,npatches)); a%sxbd=c_loc(edge); a%dsxbd=c_loc(deriv)
        do i=1,npatches
          associate(first=>spread(sx(:,1,i),2,12))
            edge(:,:,:,i)=reshape(matmul(sx(:,:,i)-first(:,:10),transpose(ref4%cpu%edge_p))+first,[3,4,3])
            deriv(:,:,:,i)=reshape(matmul(sx(:,:,i)-first(:,:10),transpose(ref4%cpu%edge_dp)),[3,4,3])
          end associate
        end do
      end if
      info=rrq8_metal_copy_in_r32(a,tables4,local_start,m,tx,tnx,self,hself,nin,sigma,address)
    end if
#endif
    if(nv==36.and.any(ne==[0,8]))then
      a%sxbd=c_loc(sxbd); a%dsxbd=c_loc(sxbd_deriv)
      if(ne==0)then
        allocate(edge(3,8,3,npatches),deriv(3,8,3,npatches)); a%sxbd=c_loc(edge); a%dsxbd=c_loc(deriv)
        !$omp parallel do private(e)
        do i=1,npatches; do e=1,3
          associate(interp=>ref8%edge_interp(8*e-7:8*e,:))
            edge(:,:,e,i)=matmul(sx(:,:,i),transpose(interp))
            deriv(:,:,e,i)=matmul(along(1,e)*rts(:,:,i)+along(2,e)*rps(:,:,i),transpose(interp))
          end associate
        end do; end do
      end if
      info=rrq8_metal_copy_in_r32(a,tables8,local_start,m,tx,tnx,self,hself,nin,sigma,address)
    end if
    if(info/=0)return
    p=transfer(address,p)
    call c_f_pointer(p(1),local_start,[npatches+1])
    call c_f_pointer(p(2),htx,[3_int64,m]); call c_f_pointer(p(3),htnx,[3_int64,m])
    call c_f_pointer(p(4),self,[m]); call c_f_pointer(p(5),hself,[m])
    call c_f_pointer(p(6),sx,[3,nv,npatches]); call c_f_pointer(p(6),snx,[3,nv,npatches]); call c_f_pointer(p(6),sw,[nv,npatches])
    call c_f_pointer(p(6),rts,[3,nv,npatches]); call c_f_pointer(p(6),rps,[3,nv,npatches])
    call c_f_pointer(p(6),r_vert,[3,3,npatches])
    call c_f_pointer(p(6),sxbd,[3,ne,3,npatches]); call c_f_pointer(p(6),sxbd_deriv,[3,ne,3,npatches])
    call c_f_pointer(p(7),sigma,[nin,nv,npatches])
#elif defined(RRQ_CUDA)
    if(device==0)return
    if((nv==36.and.any(ne==[0,8])).or.(nv==10.and.any(ne==[0,4])))then
      call rrq_gpu_tables(nv,tables,n,nfit)
      a%patches=npatches; a%sx=c_loc(sx); a%snx=c_loc(snx); a%du=c_loc(rts); a%dv=c_loc(rps); a%vertices=c_loc(r_vert)
      if(ne>0)then; a%edge=c_loc(sxbd); a%deriv=c_loc(sxbd_deriv); end if
      info=rrq8_cuda_copy_in_r32(tables,nv,a,local_start,m,tx,tnx,self,hself,nin,sigma,address)
    else if(nv==136.and.any(ne==[size(ref16%tgl),size(ref16%refine,1)]).and.size(gpu_mid%nodes)==size(a16%base%mid_nodes))then
      associate(s=>a16%base,mid=>gpu_mid)
      s%patches=npatches; s%order=size(ref16%tgl); s%mid_nodes=mid%nodes; s%mid_groups=mid%groups
      s%mid_offsets=c_loc(mid%offsets); s%mid_types=c_loc(mid%types)
      s%mid_interp=c_loc(mid%interp); a16%mid_weights=c_loc(ref16%mid_w)
      s%sx=c_loc(sx); s%snx=c_loc(snx); s%sw=c_loc(sw); a16%du=c_loc(rts); a16%dv=c_loc(rps)
      s%vertices=c_loc(r_vert); s%edge_nodes=ne; s%sxbd=c_loc(sxbd); s%dsxbd=c_loc(sxbd_deriv)
      s%wparam=c_loc(ref16%wparam); s%interp=c_loc(ref16%refine); s%gl=c_loc(ref16%tgl); s%wgl=c_loc(ref16%wgl)
      s%leg=c_loc(ref16%legmat); s%hi=c_loc(ref16%transform_hi); s%lo=c_loc(ref16%transform_lo)
      end associate
      info=rrq16_cuda_copy_in_r64(a16,local_start,tx,tnx,self,hself,nin,sigma,ref16%koorn_v,ref16%koorn_u,address)
    end if
    if(info/=0)return
    p=transfer(address,p)
    call c_f_pointer(p(1),local_start,[npatches+1])
    call c_f_pointer(p(2),htx,[3_int64,m]); call c_f_pointer(p(3),htnx,[3_int64,m])
    call c_f_pointer(p(4),self,[m]); call c_f_pointer(p(5),hself,[m])
    call c_f_pointer(p(6),sx,[3,nv,npatches]); call c_f_pointer(p(6),snx,[3,nv,npatches]); call c_f_pointer(p(6),sw,[nv,npatches])
    call c_f_pointer(p(6),rts,[3,nv,npatches]); call c_f_pointer(p(6),rps,[3,nv,npatches])
    call c_f_pointer(p(6),r_vert,[3,3,npatches])
    call c_f_pointer(p(6),sxbd,[3,ne,3,npatches]); call c_f_pointer(p(6),sxbd_deriv,[3,ne,3,npatches])
    call c_f_pointer(p(7),sigma,[nin,nv,npatches])
#endif
  end subroutine

  subroutine rrq_copy_out_r64(device,nt,m,ids,nout,u,pot,info)
    integer, intent(in) :: device,nt
    integer(int64), intent(in) :: m
    integer, intent(in) :: ids(m),nout
    real(r64), intent(in) :: u(nout,m)
    real(r64), intent(out) :: pot(nout,nt)
    integer, intent(out) :: info
    integer(int64) :: i
    info=-3
#ifdef RRQ_METAL
    if(device/=0)info=rrq8_metal_copy_out_r32(u,m,ids,nout,nt,pot)
#elif defined(RRQ_CUDA)
    if(device/=0)info=rrq8_cuda_copy_out_r32(u,m,ids,nout,nt,pot)
#endif
    if(device/=0)return
    do i=1,nout
      pot(i,:)=0
    end do
    do i=1,m
      pot(:,ids(i))=pot(:,ids(i))+u(:,i)
    end do
    info=0
  end subroutine

  subroutine rrq_gpu_reserve(ikernel,nv,npatches,m,nin,nout,n,nback,nc,nfit,p,info)
    integer, intent(in) :: ikernel,nv,npatches,nin,nout,n,nback,nc,nfit
    integer(int64), intent(in) :: m
    type(c_ptr), intent(out) :: p(13)
    integer, intent(out) :: info
#ifdef RRQ_METAL
    real(r64) :: bytes(13)
    integer :: i
#elif defined(RRQ_CUDA)
    integer(int64) :: address(13)
#endif
    info=-3; p=c_null_ptr
#ifdef RRQ_METAL
    if(nfit==0)return
    call pg_gpu_free()
    bytes=[48._r64*n*npatches,2708._r64*npatches,4._r64*m,4._r64*nout*m,merge(0._r64,4._r64*nin*nv*npatches,rrq_helm(ikernel)), &
        4._r64*nback*m,4._r64*nfit*npatches,12._r64*m,4._r64*m,4._r64*nc*m,36._r64*m,96._r64*m, &
        merge(288._r64*m,0._r64,ikernel==4.or.ikernel==9)]
    if(nv==10)bytes(13)=merge(144._r64*m,0._r64,any(ikernel==[4,9,10,12,13]))
    if(nv==136)bytes=[0._r64,0._r64,4._r64*m,8._r64*nout*m,8._r64*nin*nv*npatches,(0._r64,i=6,13)]
    do i=1,size(p)
      call pg_gpu_reserve(bytes(i),p(i))
    end do
    info=merge(0,-4,all([(c_associated(p(i)),i=1,size(p))]))
#elif defined(RRQ_CUDA)
    if(nv==136)info=rrq16_cuda_reserve_r64(ikernel,npatches,m,address)
    if(nv/=136)info=rrq8_cuda_reserve_r32(ikernel,nv,npatches,m,address(:10))
    if(nv/=136)address(11:)=address(8)
    if(info==0)p=transfer(address,p)
#endif
  end subroutine

  subroutine rrq_gpu_density_r64(ikernel,zk,nv,npatches,local_start,m,tx,group,sx,sigma,f,back,info)
    integer, intent(in) :: ikernel,nv,npatches,group(*)
    integer(int64), intent(in) :: local_start(*),m
    complex(r64), intent(in) :: zk
    real(r64), intent(in) :: tx(*),sx(*),sigma(*)
    real(r64), intent(inout) :: f(*),back(*)
    integer, intent(out) :: info
    info=-3
#ifdef RRQ_METAL
    if(rrq_helm(ikernel).and.nv==136)then
      info=rrq16_metal_density_r64(zk,sigma,back)
    else if(rrq_helm(ikernel))then
      info=lp8_gpu_helm3d_density_r32(ikernel,zk,merge(c_loc(tables4),c_loc(tables8),nv==10),nv,m,local_start,tx,group,sx,sigma,back)
    else
      info=pg_gpu_copy(sigma,f)
    end if
#elif defined(RRQ_CUDA)
    info=rrq8_gpu_density_r32(ikernel,zk,nv,npatches,sigma,f,back)
#endif
  end subroutine
  subroutine rrq_gpu_close_r64(ikernel,nv,npatches,local_start,m,group,frame,uc,back,pot,info)
    integer, intent(in) :: ikernel,nv,npatches,group(*)
    integer(int64), intent(in) :: local_start(*),m
    real(r64), intent(in) :: frame(*),uc(*),back(*)
    real(r64), intent(inout) :: pot(*)
    integer, intent(out) :: info
    info=-3
#ifdef RRQ_METAL
    if(nv==136)info=rrq16_metal_close_r64(ikernel,tables16,npatches,group,frame,uc,back,pot)
    if(nv==36)info=rrq8_metal_close_r32(ikernel,c_loc(tables8),nv,m,local_start,group,frame,uc,back,pot)
    if(nv==10)info=rrq8_metal_close_r32(ikernel,c_loc(tables4),nv,m,local_start,group,frame,uc,back,pot)
#elif defined(RRQ_CUDA)
    info=rrq8_gpu_close_r32(ikernel,nv,npatches,m,local_start,group,frame,uc,back,pot)
#endif
  end subroutine
end module
