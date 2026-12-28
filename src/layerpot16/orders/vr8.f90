! The tuned order-8 kernels, for the top files of src/, in the form of orders/vr16.f90: the same names and arguments in every
! platform folder, 0 when a kernel did the work, and otherwise the caller goes on with its own plain code. The platforms share
! one vector code, portable/layerpot_vr8.h and helm3d_close_vr8.h, and portable/layerpot_vr8.c declines.
module lp8_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex, c_f_pointer, c_loc, c_ptr
  use patchgeom, only: pg_tables
  implicit none
  public

  interface
    ! Step 3 on a GPU, in FP32, where each array is an address on the device: apple_metal/layerpot_vr8.m. -3 where there is no
    ! code yet, as at order 4, and -4 without a GPU. It passes order 16 on to
    ! linux_cuda/direct_vr16.cu, in FP64, and apple_metal/layerpot_vr16.m, in two FP32 numbers a value.
    integer(c_int) function lp8_gpu_direct_r32(ikernel,zk,tables,nv,m,local_start,tx,group,x,nx,pot,tnx) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, c_ptr
      integer(c_int), intent(in) :: ikernel,nv,group(*)
      complex(c_double_complex), intent(in) :: zk
      type(c_ptr), value :: tables
      integer(c_int64_t), intent(in) :: m,local_start(*)
      real(c_double), intent(in) :: tx(*),x(*),nx(*)
      real(c_double), intent(inout) :: pot(*)
      real(c_double), intent(in), optional :: tnx(*)
    end function
    ! Step 4 for Helmholtz, the same way. patch is the array of patches, as sx is after rrq_copy_in_r64.
    integer(c_int) function lp8_gpu_helm3d_density_r32(ikernel,zk,tables,nv,m,local_start,tx,group,patch,sigma,back) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, c_ptr
      integer(c_int), intent(in) :: ikernel,nv,group(*)
      complex(c_double_complex), intent(in) :: zk
      type(c_ptr), value :: tables
      integer(c_int64_t), intent(in) :: m,local_start(*)
      real(c_double), intent(in) :: tx(*),patch(*),sigma(*)
      real(c_double), intent(inout) :: back(*)
    end function
    integer(c_int) function lp8_lap3ddlp_direct(m,tx,n,sx,snx,sw,sigma,ud) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
      real(c_double), intent(out) :: ud(m)
    end function
    integer(c_int) function lp8_lap3dslp_direct(m,tx,n,sx,sw,sigma,us) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
      real(c_double), intent(out) :: us(m)
    end function
    integer(c_int) function lp8_lap3dslpn_direct(m,tx,n,sx,sw,sigma,gs) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
      real(c_double), intent(out) :: gs(3,m)
    end function
    integer(c_int) function lp8_lap3ddlpn_direct(m,tx,n,sx,snx,sw,sigma,gd) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
      real(c_double), intent(out) :: gd(3,m)
    end function
    integer(c_int) function lp8_lap3ddlpnn_direct(m,tx,n,sx,snx,sw,sigma,hd) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
      real(c_double), intent(out) :: hd(6,m)
    end function
    ! One-based source indices, as in lp_lap3ddlp_paired_matrix_r64: the first nodd pairs give
    ! sums and differences, the others are singletons. K has the neven sums
    ! first. Gradients pack three rows per target, the Hessian six in the order
    ! xx, xy, xz, yy, yz, zz.
    integer(c_int) function lp8_lap3ddlp_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(m*n)
    end function
    integer(c_int) function lp8_lap3dslp_paired_matrix(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(m*n)
    end function
    integer(c_int) function lp8_lap3dslpn_paired_matrix(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(3*m*n)
    end function
    integer(c_int) function lp8_lap3ddlpn_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(3*m*n)
    end function
    integer(c_int) function lp8_lap3ddlpnn_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end function

    integer(c_int) function lp8_sto3ddlp_direct(m,tx,n,sx,snx,sw,sigma,ud) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(3,n)
      real(c_double), intent(out) :: ud(3,m)
    end function
    integer(c_int) function lp8_sto3dslp_direct(m,tx,n,sx,sw,sigma,us) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(3,n)
      real(c_double), intent(out) :: us(3,m)
    end function
    integer(c_int) function lp8_sto3dslpn_direct(m,tx,tnx,n,sx,sw,sigma,usn) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n),sigma(3,n)
      real(c_double), intent(out) :: usn(3,m)
    end function
    integer(c_int) function lp8_sto3ddlpn_direct(m,tx,tnx,n,sx,snx,sw,sigma,udn) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),tnx(3,m),sx(3,n),snx(3,n),sw(n),sigma(3,n)
      real(c_double), intent(out) :: udn(3,m)
    end function
    ! Pairs as in lp_lap3ddlp_paired_matrix_r64. Six rows per target in the order xx, xy, xz,
    ! yy, yz, zz, and nine for the DLPn, its 3 by 3 block by columns.
    integer(c_int) function lp8_sto3ddlp_paired_matrix(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end function
    integer(c_int) function lp8_sto3dslp_paired_matrix(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end function
    integer(c_int) function lp8_sto3dslpn_paired_matrix(m,tx,tnx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end function
    integer(c_int) function lp8_sto3ddlpn_paired_matrix(m,tx,tnx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),tnx(3,m),sx(3,n),snx(3,n),sw(n)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(9*m*n)
    end function

    integer(c_int) function lp8_helm3ddlp_direct(m,tx,n,sx,snx,sw,zk,sigma,ud,info) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: ud(m)
      integer(c_int), intent(out) :: info
    end function
    integer(c_int) function lp8_helm3dslp_direct(m,tx,n,sx,sw,zk,sigma,us,info) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: us(m)
      integer(c_int), intent(out) :: info
    end function
    integer(c_int) function lp8_helm3dslpn_direct(m,tx,n,sx,sw,zk,sigma,gs,info) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: gs(3,m)
      integer(c_int), intent(out) :: info
    end function
    integer(c_int) function lp8_helm3ddlpn_direct(m,tx,n,sx,snx,sw,zk,sigma,gd,info) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: gd(3,m)
      integer(c_int), intent(out) :: info
    end function
    ! Pairs as in lp_lap3ddlp_paired_matrix_r64. K holds the real and imaginary rows in turn. With
    ! vr_sx to vr_K and a real zk, K holds the real rows alone and vr_K the imaginary
    ! rows of the 36 nodal unit densities.
    integer(c_int) function lp8_helm3ddlp_paired_matrix(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K,info,vr_sx, &
        vr_snx,vr_sw,vr_K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(2*m*n)
      integer(c_int), intent(out) :: info
      real(c_double), intent(in), optional :: vr_sx(3,36),vr_snx(3,36),vr_sw(36)
      real(c_double), intent(out), optional :: vr_K(m,36)
    end function
    integer(c_int) function lp8_helm3dslp_paired_matrix(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,info,vr_sx,vr_sw,vr_K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(2*m*n)
      integer(c_int), intent(out) :: info
      real(c_double), intent(in), optional :: vr_sx(3,36),vr_sw(36)
      real(c_double), intent(out), optional :: vr_K(m,36)
    end function
    integer(c_int) function lp8_helm3dslpn_paired_matrix(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K,info,vr_sx,vr_sw, &
        vr_K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
      integer(c_int), intent(out) :: info
      real(c_double), intent(in), optional :: vr_sx(3,36),vr_sw(36)
      real(c_double), intent(out), optional :: vr_K(3*m,36)
    end function
    integer(c_int) function lp8_helm3ddlpn_paired_matrix(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K,info,vr_sx, &
        vr_snx,vr_sw,vr_K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
      integer(c_int), intent(out) :: info
      real(c_double), intent(in), optional :: vr_sx(3,36),vr_snx(3,36),vr_sw(36)
      real(c_double), intent(out), optional :: vr_K(3*m,36)
    end function

    ! A bound on the distances of the targets from the nodes.
    real(c_double) function lp8_helm3ddlp_rmax(m,tx,sx) bind(C)
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36)
    end function
    ! An orthonormal basis(:,:nd) of the columns of h up to tol times the largest,
    ! nd even, or nd = 0 if it takes more than 24.
    integer(c_int) function lp8_helm3d_split_basis(m,h,tol,nd,basis) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m
      real(c_double), value :: tol
      real(c_double), intent(in) :: h(36,2,m)
      integer(c_int64_t), intent(out) :: nd
      real(c_double), intent(out) :: basis(36,24)
    end function
    ! The densities h of the Laplace part, real and imaginary, for each target
    ! and the smooth remainder.
    integer(c_int) function lp8_helm3ddlp_split_apply(m,tx,sx,snx,sw,zk,sigma,h,smooth) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36),snx(3,36),sw(36)
      complex(c_double_complex), intent(in) :: zk,sigma(36)
      real(c_double), intent(out) :: h(36,2,m)
      complex(c_double_complex), intent(out) :: smooth(m)
    end function
    integer(c_int) function lp8_helm3dslp_split_apply(m,tx,sx,sw,zk,sigma,h,smooth) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36),sw(36)
      complex(c_double_complex), intent(in) :: zk,sigma(36)
      real(c_double), intent(out) :: h(36,2,m)
      complex(c_double_complex), intent(out) :: smooth(m)
    end function
    integer(c_int) function lp8_helm3dslpn_split_apply(m,tx,sx,sw,zk,sigma,h,smooth) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36),sw(36)
      complex(c_double_complex), intent(in) :: zk,sigma(36)
      real(c_double), intent(out) :: h(36,2,m)
      complex(c_double_complex), intent(out) :: smooth(m,3)
    end function
    ! Rows from those of the Laplace kernels, xyz of one target after another.
    ! The DLPn also takes the rows of the Laplace DLP.
    integer(c_int) function lp8_helm3ddlp_split(m,tx,sx,snx,sw,zk,alapd,ad) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36),snx(3,36),sw(36),alapd(m,36)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: ad(m,36)
    end function
    integer(c_int) function lp8_helm3dslp_split(m,tx,sx,sw,zk,alaps,as) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36),sw(36),alaps(m,36)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: as(m,36)
    end function
    integer(c_int) function lp8_helm3dslpn_split(m,tx,sx,sw,zk,alapsn,asn) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36),sw(36),alapsn(3*m,36)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: asn(3*m,36)
    end function
    integer(c_int) function lp8_helm3ddlpn_split(m,tx,sx,snx,sw,zk,alapdn,alapd,adn) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,m),sx(3,36),snx(3,36),sw(36),alapdn(3*m,36),alapd(m,36)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: adn(3*m,36)
    end function
  end interface
contains
  ! One level's sum, as lp16_direct in orders/vr16.f90. info=-1 where the patch spans too many waves for its nodes.
  integer function lp8_direct(ikernel,zk,nv,nt,ids,tx,n,x,nx,w,nin,rho,nout,pot,info,tnx)
    integer, intent(in) :: ikernel,nv,nin,nout
    complex(c_double_complex), intent(in) :: zk
    integer(c_int64_t), intent(in) :: nt,ids(nt),n
    real(c_double), intent(in) :: tx(3,*),x(3,n),nx(3,n),w(n)
    real(c_double), intent(in), target :: rho(nin,n)
    real(c_double), intent(inout) :: pot(nout,*)
    integer(c_int), intent(out) :: info
    real(c_double), intent(in), optional :: tnx(3,*)
    complex(c_double_complex), pointer, contiguous :: zrho(:),zu(:)
    integer(c_int64_t) :: i
    integer :: k
    lp8_direct=1; info=0
    if(nv/=36)return
    block                                           ! arrays only for this order
      real(c_double) :: t(3,nt),a(3,nt)
      real(c_double), target :: u(nout,nt)
      do i=1,nt
        t(:,i)=tx(:,ids(i))
        if(present(tnx))a(:,i)=tnx(:,ids(i))
      end do
      call c_f_pointer(c_loc(rho),zrho,[n])
      call c_f_pointer(c_loc(u),zu,[nout/2*nt])
      select case(ikernel)
      case(1); lp8_direct=lp8_lap3ddlp_direct(nt,t,n,x,nx,w,rho,u)
      case(2); lp8_direct=lp8_lap3dslpn_direct(nt,t,n,x,w,rho,u)
      case(3); lp8_direct=lp8_lap3dslp_direct(nt,t,n,x,w,rho,u)
      case(4); lp8_direct=lp8_lap3ddlpn_direct(nt,t,n,x,nx,w,rho,u)
      case(5); lp8_direct=lp8_lap3ddlpnn_direct(nt,t,n,x,nx,w,rho,u)
      case(6); lp8_direct=lp8_helm3ddlp_direct(nt,t,n,x,nx,w,zk,zrho,zu,info)
      case(7); lp8_direct=lp8_helm3dslp_direct(nt,t,n,x,w,zk,zrho,zu,info)
      case(8); lp8_direct=lp8_helm3dslpn_direct(nt,t,n,x,w,zk,zrho,zu,info)
      case(9); lp8_direct=lp8_helm3ddlpn_direct(nt,t,n,x,nx,w,zk,zrho,zu,info)
      case(10); lp8_direct=lp8_sto3ddlp_direct(nt,t,n,x,nx,w,rho,u)
      case(11); lp8_direct=lp8_sto3dslp_direct(nt,t,n,x,w,rho,u)
      case(12); lp8_direct=lp8_sto3dslpn_direct(nt,t,a,n,x,w,rho,u)
      case(13); lp8_direct=lp8_sto3ddlpn_direct(nt,t,a,n,x,nx,w,rho,u)
      end select
      if(lp8_direct/=0)then
        if(ikernel>=6.and.ikernel<=9)info=too_many_waves(nt,t,n,x,zk)
        if(info/=0)lp8_direct=0
      end if
      if(lp8_direct/=0.or.info/=0)return
      do k=1,nout                                     ! by rows: a column alone is a call of memcpy
        pot(k,ids)=u(k,:)
      end do
    end block
  end function

  ! One batch of a level's rows, as lp16_paired_matrix in orders/vr16.f90. info=-1 where the patch spans too many waves.
  integer function lp8_paired_matrix(ikernel,zk,ref,r,nt,t,a,n,x,nx,w,nc,K,rows,info)
    use quatapprox, only: qa_paired_gemm
    integer, intent(in) :: ikernel,r,nc
    complex(c_double_complex), intent(in) :: zk
    type(pg_tables), intent(in) :: ref
    integer(c_int64_t), intent(in) :: nt,n
    real(c_double), intent(in) :: t(3,nt),a(3,nt),x(3,n),nx(3,n),w(n)
    real(c_double), intent(inout) :: K(nc*nt*n),rows(nc*nt,ref%nv)
    integer(c_int), intent(out) :: info
    lp8_paired_matrix=1; info=0
    if(ref%nv/=36)return
    associate(pa=>ref%pair_a(:,r),pb=>ref%pair_b(:,r),neven=>ref%neven(r),nodd=>ref%nodd(r))
    select case(ikernel)
    case(1); lp8_paired_matrix=lp8_lap3ddlp_paired_matrix(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(2); lp8_paired_matrix=lp8_lap3dslpn_paired_matrix(nt,t,n,x,w,pa,pb,neven,nodd,K)
    case(3); lp8_paired_matrix=lp8_lap3dslp_paired_matrix(nt,t,n,x,w,pa,pb,neven,nodd,K)
    case(4); lp8_paired_matrix=lp8_lap3ddlpn_paired_matrix(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(5); lp8_paired_matrix=lp8_lap3ddlpnn_paired_matrix(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(6); lp8_paired_matrix=lp8_helm3ddlp_paired_matrix(nt,t,n,x,nx,w,zk,pa,pb,neven,nodd,K,info)
    case(7); lp8_paired_matrix=lp8_helm3dslp_paired_matrix(nt,t,n,x,w,zk,pa,pb,neven,nodd,K,info)
    case(8); lp8_paired_matrix=lp8_helm3dslpn_paired_matrix(nt,t,n,x,w,zk,pa,pb,neven,nodd,K,info)
    case(9); lp8_paired_matrix=lp8_helm3ddlpn_paired_matrix(nt,t,n,x,nx,w,zk,pa,pb,neven,nodd,K,info)
    case(10); lp8_paired_matrix=lp8_sto3ddlp_paired_matrix(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(11); lp8_paired_matrix=lp8_sto3dslp_paired_matrix(nt,t,n,x,w,pa,pb,neven,nodd,K)
    case(12); lp8_paired_matrix=lp8_sto3dslpn_paired_matrix(nt,t,a,n,x,w,pa,pb,neven,nodd,K)
    case(13); lp8_paired_matrix=lp8_sto3ddlpn_paired_matrix(nt,t,a,n,x,nx,w,pa,pb,neven,nodd,K)
    end select
    if(lp8_paired_matrix/=0)then
      if(ikernel>=6.and.ikernel<=9)info=too_many_waves(nt,t,n,x,zk)
      if(info/=0)lp8_paired_matrix=0
    end if
    if(lp8_paired_matrix/=0.or.info/=0)return
    call qa_paired_gemm(int(nc*nt),neven,nodd,K,int(nc*nt),ref%q_even(:,:,r),ref%q_odd(:,:,r),size(ref%q_even,1), &
         ref%pair_a(:,0),ref%pair_b(:,0),rows,int(nc*nt))
    end associate
  end function

  ! -1 where a patch spans too many waves for the 36 nodes of order 8, else 0. With r the largest distance of a node from their
  ! center, |k| r is at most 6. For real k it may be more where |k| times the distance of all targets from all nodes is at most 12.
  function too_many_waves(m,tx,n,sx,zk) result(info)
    integer(c_int64_t),intent(in) :: m,n
    real(c_double),intent(in) :: tx(3,m),sx(3,n)
    complex(c_double),intent(in) :: zk
    integer(c_int) :: info
    real(c_double) :: radius,longest

    longest=distance_bound(m,tx,n,sx,radius)
    info=0
    if(aimag(zk)==0.and.abs(zk)*longest<=12)return
    if(.not.abs(zk)*radius<=6)info=-1
  end function

  ! A bound on the distances of m targets from n nodes: the largest distance of a target from the center of the nodes plus that of
  ! a node, radius. It is rounded up to a power of 2^(1/4), so that a patch and its neighbours have few of them.
  function distance_bound(m,tx,n,sx,radius) result(longest)
    integer(c_int64_t),intent(in) :: m,n
    real(c_double),intent(in) :: tx(3,m),sx(3,n)
    real(c_double),intent(out) :: radius
    real(c_double) :: longest,center(3)
    integer(c_int64_t) :: i

    center=sum(sx,2)/n
    radius=0
    do i=1,n
      radius=max(radius,norm2(sx(:,i)-center))
    end do
    longest=0
    do i=1,m
      longest=max(longest,norm2(tx(:,i)-center))
    end do
    longest=2**(ceiling(4*log(longest+radius)/log(2._c_double))/4._c_double)
  end function
end module
