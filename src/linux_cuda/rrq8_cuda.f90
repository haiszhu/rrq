! Fortran interface of rrq8_cuda.h and the reference tables of the order-8 plan.
! The tables and class limits are those of rrq8_reference_r64.
module rrq8_cuda
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int, c_long_long, c_double, c_float, c_ptr, c_char, c_null_ptr, &
       c_f_pointer, c_associated
  implicit none
  private
  public :: rrq8_cuda_tables_r64, rrq8_cuda_error, rrq8_cuda_destroy
  public :: rrq8_cuda_create, rrq8_cuda_query, rrq8_cuda_apply_r32, rrq8_cuda_apply_r64
  public :: rrq8_cuda_apply_device_r32, rrq8_cuda_apply_device_r64
  public :: rrq8_cuda_store_matrix, rrq8_cuda_matrix_r32, rrq8_cuda_matrix_r64
  public :: rrq8_cuda_reserve_r32, rrq8_cuda_copy_in_r32, rrq8_cuda_copy_out_r32, rrq8_gpu_density_r32, rrq8_gpu_close_r32

  integer, parameter, public :: RRQ8_LAP3DDLP = 1, RRQ8_LAP3DSLPN = 2, RRQ8_LAP3DSLP = 3, RRQ8_LAP3DDLPN = 4
  integer, parameter, public :: RRQ8_HELM3DDLP = 6, RRQ8_HELM3DSLP = 7, RRQ8_HELM3DSLPN = 8, RRQ8_HELM3DDLPN = 9
  integer, parameter, public :: RRQ8_STO3DDLP = 10, RRQ8_STO3DSLP = 11, RRQ8_STO3DSLPN = 12, RRQ8_STO3DDLPN = 13

  integer, parameter :: gl=8, nv=36, nf=55, nlev=6, nmid=654
  integer(int64), parameter :: order(nlev)=[8,9,11,14,18,21]
  real(r64), parameter :: margin=1.5_r64

  type, bind(C), public :: rrq8_tables
    real(c_double) :: tgl(gl), wgl(gl), bary(gl)
    real(c_double) :: legendre(gl,gl), swap(gl,gl)
    real(c_double) :: koorn_u(nv,nv), koorn_v(nv,nv)
    real(c_double) :: corners(3,nv), edge_p(3*gl,nv), edge_dp(3*gl,nv)
    real(c_double) :: fit_interp(nf,nv), fit_modes(nf,nv)
    real(c_double) :: mid_p(nmid,nv), mid_w(nmid)
    integer(c_int) :: mid_nodes(nlev)
    real(c_double) :: beside(nlev,9), over(nlev,9), surface(nlev,2), on_surface
  end type

  ! Order 4, see launch.h of patchgeom16. rrq4_gpu_reference_r64 points these to its tables, and rrq_device.f90 edge_dp and corners.
  type, bind(C), public :: rrq4_tables
    type(c_ptr) :: mid_interp=c_null_ptr, mid_weights=c_null_ptr, gl=c_null_ptr, wgl=c_null_ptr, leg=c_null_ptr
    type(c_ptr) :: first=c_null_ptr, last=c_null_ptr, shift=c_null_ptr, rho_off=c_null_ptr, rho=c_null_ptr
    type(c_ptr) :: hermite=c_null_ptr, foci=c_null_ptr, curvature=c_null_ptr, cubic=c_null_ptr, gl4=c_null_ptr, hermite8=c_null_ptr
    type(c_ptr) :: panel=c_null_ptr, wparam=c_null_ptr, harmonic_value=c_null_ptr, harmonic_index=c_null_ptr
    type(c_ptr) :: koorn_du=c_null_ptr, koorn_dv=c_null_ptr, edge_interp=c_null_ptr, weights=c_null_ptr, edge_dp=c_null_ptr, corners=c_null_ptr
    integer(c_int) :: rows=0
  end type

  type, bind(C), public :: rrq8_sources
    integer(c_int) :: patches=0
    type(c_ptr) :: sx=c_null_ptr, snx=c_null_ptr, du=c_null_ptr, dv=c_null_ptr
    type(c_ptr) :: vertices=c_null_ptr, edge=c_null_ptr, deriv=c_null_ptr, ball=c_null_ptr
  end type

  type, bind(C), public :: rrq8_targets
    integer(c_int) :: targets=0
    type(c_ptr) :: xyz=c_null_ptr, normals=c_null_ptr, self0=c_null_ptr, nself=c_null_ptr
  end type

  type, bind(C), public :: rrq8_info
    integer(c_long_long) :: pairs(8), root_failures, bytes
  end type

  interface
    function rrq8_cuda_create(plan,tables,sources,targets,kernel,zk,close_bits,apply_bits) bind(C) result(status)
      import :: c_int,c_ptr,c_double,rrq8_tables,rrq8_sources,rrq8_targets
      type(c_ptr), intent(out) :: plan
      type(rrq8_tables), intent(in) :: tables
      type(rrq8_sources), intent(in) :: sources
      type(rrq8_targets), intent(in) :: targets
      integer(c_int), value :: kernel,close_bits,apply_bits
      real(c_double), intent(in), optional :: zk(2)
      integer(c_int) :: status
    end function
    function rrq8_cuda_query(plan,info) bind(C) result(status)
      import :: c_int,c_ptr,rrq8_info
      type(c_ptr), value :: plan
      type(rrq8_info), intent(out) :: info
      integer(c_int) :: status
    end function
    function rrq8_cuda_store_matrix(plan) bind(C) result(status)
      import :: c_int,c_ptr
      type(c_ptr), value :: plan
      integer(c_int) :: status
    end function
    ! start(patches+1) and target are from 0. target and A are both present or both absent.
    function rrq8_cuda_matrix_r32(plan,start,target,A) bind(C) result(status)
      import :: c_int,c_ptr,c_long_long,c_float
      type(c_ptr), value :: plan
      integer(c_long_long), intent(out) :: start(*)
      integer(c_int), intent(out), optional :: target(*)
      real(c_float), intent(out), optional :: A(*)
      integer(c_int) :: status
    end function
    function rrq8_cuda_matrix_r64(plan,start,target,A) bind(C) result(status)
      import :: c_int,c_ptr,c_long_long,c_double
      type(c_ptr), value :: plan
      integer(c_long_long), intent(out) :: start(*)
      integer(c_int), intent(out), optional :: target(*)
      real(c_double), intent(out), optional :: A(*)
      integer(c_int) :: status
    end function
    function rrq8_cuda_apply_r32(plan,sigma,u) bind(C) result(status)
      import :: c_int,c_ptr,c_float
      type(c_ptr), value :: plan
      real(c_float), intent(in) :: sigma(*)
      real(c_float), intent(out) :: u(*)
      integer(c_int) :: status
    end function
    function rrq8_cuda_apply_r64(plan,sigma,u) bind(C) result(status)
      import :: c_int,c_ptr,c_double
      type(c_ptr), value :: plan
      real(c_double), intent(in) :: sigma(*)
      real(c_double), intent(out) :: u(*)
      integer(c_int) :: status
    end function
    ! sigma and u are device arrays, stream a cudaStream_t or null.
    function rrq8_cuda_apply_device_r32(plan,sigma,u,stream) bind(C) result(status)
      import :: c_int,c_ptr
      type(c_ptr), value :: plan,sigma,u,stream
      integer(c_int) :: status
    end function
    function rrq8_cuda_apply_device_r64(plan,sigma,u,stream) bind(C) result(status)
      import :: c_int,c_ptr
      type(c_ptr), value :: plan,sigma,u,stream
      integer(c_int) :: status
    end function
    subroutine rrq8_cuda_destroy(plan) bind(C)
      import :: c_ptr
      type(c_ptr), value :: plan
    end subroutine
    ! The step-by-step flow of orders 8 and 4, in FP32 with the fits in FP64: rrq8_steps.cu. Its arrays are addresses on the device.
    integer(c_int) function rrq8_cuda_reserve_r32(ikernel,nv,npatches,m,address) bind(C)
      import :: c_int,int64
      integer(c_int), intent(in) :: ikernel,nv,npatches
      integer(int64), intent(in) :: m
      integer(int64), intent(out) :: address(10)
    end function
    integer(c_int) function rrq8_cuda_copy_in_r32(tables,nv,sources,start,m,tx,tnx,self,hself,nin,sigma,address) bind(C)
      import :: c_int,c_double,int64,c_ptr,rrq8_sources
      type(c_ptr), value :: tables                           ! rrq8_tables or rrq4_tables
      integer(c_int), intent(in) :: nv
      type(rrq8_sources), intent(in) :: sources
      integer(int64), intent(in) :: start(*),m
      real(c_double), intent(in) :: tx(3,*),tnx(3,*),sigma(*)
      type(*), intent(in) :: self(*),hself(*)                ! default logicals
      integer(c_int), intent(in) :: nin
      integer(int64), intent(out) :: address(7)
    end function
    integer(c_int) function rrq8_cuda_copy_out_r32(u,m,ids,nout,nt,pot) bind(C)
      import :: c_int,c_double,int64
      real(c_double), intent(in) :: u(*)
      integer(int64), intent(in) :: m
      integer(c_int), intent(in) :: ids(*),nout,nt
      real(c_double), intent(out) :: pot(nout,nt)
    end function
    integer(c_int) function rrq8_gpu_density_r32(ikernel,zk,nv,npatches,sigma,f,back) bind(C)
      import :: c_int,c_double
      integer(c_int), intent(in) :: ikernel,nv,npatches
      complex(c_double), intent(in) :: zk
      real(c_double), intent(in) :: sigma(*)
      real(c_double), intent(inout) :: f(*),back(*)
    end function
    integer(c_int) function rrq8_gpu_close_r32(ikernel,nv,npatches,m,start,group,frame,uc,back,u) bind(C)
      import :: c_int,c_double,int64
      integer(c_int), intent(in) :: ikernel,nv,npatches,group(*)
      integer(int64), intent(in) :: m,start(*)
      real(c_double), intent(in) :: frame(*),uc(*),back(*)
      real(c_double), intent(inout) :: u(*)
    end function
    function last_error() bind(C,name='rrq8_cuda_last_error') result(text)
      import :: c_ptr
      type(c_ptr) :: text
    end function
  end interface

contains
  ! The message of the last failure on this thread.
  function rrq8_cuda_error() result(message)
    character(:), allocatable :: message
    character(kind=c_char), pointer :: text(:)
    type(c_ptr) :: p
    integer :: n
    message=''
    p=last_error()
    if(.not.c_associated(p))return
    call c_f_pointer(p,text,[4096])
    do n=1,4096
      if(text(n)==char(0))exit
      message=message//text(n)
    end do
  end function

  ! VR8 nodes and weights on the triangle (0,0), (1,0), (0,1) and the tables of all plans.
  subroutine rrq8_cuda_tables_r64(t,uv,w,info)
    use koorn_geom_mod, only: get_vioreanu_nodes, get_vioreanu_wts, koorn_pols_batch_r64
    use lap3d_close_mod, only: simplex_precomp_r64
    use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
    type(rrq8_tables), intent(out) :: t
    real(r64), intent(out) :: uv(2,nv),w(nv)
    integer, intent(out) :: info
    real(r64), parameter :: vertex(2,3)=reshape([0,0,1,0,0,1],[2,3])
    integer, parameter :: rows=3+3*gl
    integer(int64), parameter :: degree=7
    real(r64) :: dgl(gl,gl),low(gl,gl),mid_uv(2,nmid),edge_uv(2,rows),fit_uv(2,nf)
    real(r64) :: pols(rows,nv),maps(rows,nv)
    real(r64), allocatable :: basis(:,:)
    integer(int64) :: n
    integer :: a,l,e,first,j,i

    call get_vioreanu_nodes(degree,int(nv,int64),uv)
    call get_vioreanu_wts(degree,int(nv,int64),w)
    call simplex_precomp_r64(int(gl,int64),degree,int(nv,int64),t%tgl,t%wgl,dgl,t%bary,t%legendre,t%koorn_u,t%koorn_v)
    call rsqrt_pow_integrals_prepare_gl_transform_r64(int(gl,int64),t%tgl,t%swap,low)

    a=0
    do l=1,nlev
      n=order(l)*(order(l)+1)/2
      t%mid_nodes(l)=int(n,c_int)
      call get_vioreanu_nodes(order(l)-1,n,mid_uv(:,a+1:a+int(n)))
      call get_vioreanu_wts(order(l)-1,n,t%mid_w(a+1:a+int(n)))
      a=a+int(n)
    end do
    info=-1
    if(a/=nmid)return
    allocate(basis(nmid,nv))
    call koorn_pols_batch_r64(int(nmid,int64),mid_uv,degree,int(nv,int64),basis)
    t%mid_p=matmul(basis,t%koorn_u)
    t%mid_p(:nv,:)=0
    do i=1,nv
      t%mid_p(i,i)=1
    end do

    ! The edges 3->1, 1->2, 2->3 with t in [-1,1].
    edge_uv(:,:3)=vertex
    do e=1,3
      first=mod(e+1,3)+1
      do j=1,gl
        edge_uv(:,3+(e-1)*gl+j)=vertex(:,first)+(1+t%tgl(j))/2*(vertex(:,e)-vertex(:,first))
      end do
    end do
    call koorn_pols_batch_r64(int(rows,int64),edge_uv,degree,int(nv,int64),pols)
    maps=matmul(pols,t%koorn_u)
    t%corners=maps(:3,:)
    t%edge_p=maps(4:,:)
    do e=0,2
      t%edge_dp(e*gl+1:(e+1)*gl,:)=matmul(dgl,t%edge_p(e*gl+1:(e+1)*gl,:))
    end do

    call get_vioreanu_nodes(9_int64,int(nf,int64),fit_uv)
    call koorn_pols_batch_r64(int(nf,int64),fit_uv,degree,int(nv,int64),t%fit_modes)
    t%fit_interp=matmul(t%fit_modes,t%koorn_u)

    ! Ratios at the class limits beside and over the triangle, in columns for the Laplace and Helmholtz DLP,
    ! SLPn, SLP and DLPn, the Laplace DLPnn, and the Stokes DLP, SLP, SLPn and DLPn. Both DLPs have their own
    ! for targets on the surface beside the triangle.
    t%beside=reshape([ &
         2.22_r64,1.97_r64,1.69_r64,1.32_r64,1.22_r64,1.145_r64, 2.22_r64,1.97_r64,1.69_r64,1.32_r64,1.22_r64,1.145_r64, &
         2.05_r64,1.76_r64,1.57_r64,1.245_r64,1.14_r64,1.12_r64, 2.18_r64,1.97_r64,1.74_r64,1.355_r64,1.255_r64,1.20_r64, &
         2.70_r64,2.35_r64,2.00_r64,1.60_r64,1.40_r64,1.32_r64, &
         2.32_r64,1.99_r64,1.74_r64,1.39_r64,1.235_r64,1.17_r64, 1.93_r64,1.72_r64,1.49_r64,1.22_r64,1.14_r64,1.09_r64, &
         2.35_r64,2.03_r64,1.76_r64,1.39_r64,1.24_r64,1.17_r64, 2.62_r64,2.28_r64,1.92_r64,1.505_r64,1.325_r64,1.24_r64],[nlev,9])
    t%over=reshape([ &
         2.33_r64,2.00_r64,1.70_r64,1.43_r64,1.31_r64,1.26_r64, 2.33_r64,2.00_r64,1.70_r64,1.43_r64,1.31_r64,1.26_r64, &
         2.12_r64,1.80_r64,1.60_r64,1.36_r64,1.25_r64,1.20_r64, 2.30_r64,2.00_r64,1.74_r64,1.48_r64,1.34_r64,1.29_r64, &
         2.75_r64,2.40_r64,2.05_r64,1.70_r64,1.48_r64,1.40_r64, &
         2.33_r64,2.00_r64,1.76_r64,1.47_r64,1.33_r64,1.265_r64, 1.95_r64,1.74_r64,1.51_r64,1.35_r64,1.25_r64,1.20_r64, &
         2.38_r64,2.06_r64,1.79_r64,1.47_r64,1.33_r64,1.265_r64, 2.65_r64,2.28_r64,1.95_r64,1.60_r64,1.40_r64,1.33_r64],[nlev,9])
    t%surface=reshape([1.70_r64,1.57_r64,1.32_r64,1.14_r64,1.085_r64,1.07_r64, &
         1.70_r64,1.52_r64,1.33_r64,1.16_r64,1.095_r64,1.065_r64],[nlev,2])
    t%on_surface=0.1_r64
    ! The distance of all limits from 1 is multiplied by the margin of rrq8_mod.
    t%beside=1+margin*(t%beside-1)
    t%over=1+margin*(t%over-1)
    t%surface=1+margin*(t%surface-1)
    info=0
  end subroutine
end module
