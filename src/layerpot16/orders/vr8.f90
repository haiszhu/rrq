! The tuned order-8 kernels, for the top files of src/, in the form of orders/vr16.f90: the same names and arguments in every
! platform folder, 0 when a kernel did the work, and otherwise the caller goes on with its own plain code. The platforms share
! one vector code, portable/layerpot_vr8.h and helm3d_close_vr8.h, and portable/layerpot_vr8.c declines.
module lp8_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex
  implicit none
  public

  interface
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
end module
