! The tuned order-16 kernels, for the top files of src/. Each platform folder has all of them in C under these names:
! apple_arm64/ and linux_x86/ in *_layerpot_vr16.c and gemv136*.c, portable/ in layerpot_vr16.c. A kernel returns 0 when it did
! the work. Otherwise it declines, and the caller goes on with its own plain code. An absent argument arrives as a null pointer.
module lp16_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_size_t, c_double, c_double_complex
  implicit none
  public

  interface
    ! rho = P sigma for the 136 columns of P.
    integer(c_int) function lp16_interpolate136(n,P,sigma,rho) bind(C)
      import :: c_int, c_size_t, c_double
      integer(c_size_t), value :: n
      real(c_double), intent(in) :: P(*), sigma(*)
      real(c_double), intent(out) :: rho(*)
    end function

    ! Direct sums of the single and the double layer, either or both. The gradients and the tractions of the double layer
    ! alone take sigma_x, the density at each target, off the density there.
    integer(c_int) function lp16_lap3d_backend_r64(m,tx,n,sx,snx,sw,sigma,us,ud) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      real(c_double), intent(in), optional :: snx(3,*)
      real(c_double), intent(in) :: sigma(*)
      real(c_double), intent(out), optional :: us(*), ud(*)
    end function
    integer(c_int) function lp16_lap3dn_backend_r64(m,tx,n,sx,snx,sw,sigma,sigma_x,gs,gd) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      real(c_double), intent(in), optional :: snx(3,*)
      real(c_double), intent(in) :: sigma(*)
      real(c_double), intent(in), optional :: sigma_x(*)
      real(c_double), intent(out), optional :: gs(3,*), gd(3,*)
    end function
    integer(c_int) function lp16_lap3ddlpnn_backend_r64(m,tx,n,sx,snx,sw,sigma,hd) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*), sigma(*)
      real(c_double), intent(out) :: hd(6,*)
    end function
    integer(c_int) function lp16_sto3d_backend_r64(m,tx,n,sx,snx,sw,sigma,us,ud) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      real(c_double), intent(in), optional :: snx(3,*)
      real(c_double), intent(in) :: sigma(3,*)
      real(c_double), intent(out), optional :: us(3,*), ud(3,*)
    end function
    integer(c_int) function lp16_sto3dn_backend_r64(m,tx,tnx,n,sx,snx,sw,sigma,sigma_x,us,ud) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      real(c_double), intent(in) :: tx(3,*), tnx(3,*), sx(3,*), sw(*)
      real(c_double), intent(in), optional :: snx(3,*)
      real(c_double), intent(in) :: sigma(3,*)
      real(c_double), intent(in), optional :: sigma_x(3,*)
      real(c_double), intent(out), optional :: us(3,*), ud(3,*)
    end function
    integer(c_int) function lp16_helm3d_backend_r64(m,tx,n,sx,snx,sw,zk,sigma,us,ud) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, n
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      real(c_double), intent(in), optional :: snx(3,*)
      complex(c_double_complex), intent(in) :: zk, sigma(*)
      complex(c_double_complex), intent(out), optional :: us(*), ud(*)
    end function
    integer(c_int) function lp16_helm3dn_backend_r64(m,tx,n,sx,snx,sw,zk,sigma,sigma_x,gs,gd) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, n
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      real(c_double), intent(in), optional :: snx(3,*)
      complex(c_double_complex), intent(in) :: zk, sigma(*)
      complex(c_double_complex), intent(in), optional :: sigma_x(*)
      complex(c_double_complex), intent(out), optional :: gs(3,*), gd(3,*)
    end function

    ! Matrix columns of the sums and the differences of paired nodes.
    integer(c_int) function lp16_lap3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_lap3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_lap3dslpn_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_lap3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_lap3ddlpnn_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_sto3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_sto3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_sto3dslpn_paired_matrix_r64(m,tx,tnx,n,sx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), tnx(3,*), sx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    ! Adds one edge's part of the double layer's traction at a target to line.
    integer(c_int) function lp16_sto3ddlpn_edge_r64(n,tx,tnx,sigma_x,sxbd,sxbd_deriv,fe,w3,w5,line) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: n
      real(c_double), intent(in) :: tx(3), tnx(3), sigma_x(3), sxbd(3,*), sxbd_deriv(3,*), fe(9,*), w3(*), w5(*)
      real(c_double), intent(inout) :: line(3)
    end function
    integer(c_int) function lp16_sto3ddlpn_paired_matrix_r64(m,tx,tnx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), tnx(3,*), sx(3,*), snx(3,*), sw(*)
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_helm3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_helm3dslp_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_helm3dslpn_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function
    integer(c_int) function lp16_helm3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m, n
      integer(c_int), value :: neven, nodd
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(*), pair_b(*)
      real(c_double), intent(out) :: K(*)
    end function

    ! The Helmholtz splitting of helm3d_close.f90 at the 136 nodes. rmax is negative where the kernel declines.
    real(c_double) function lp16_helm3ddlp_rmax_r64(m,tx,sx) bind(C)
      import :: c_int64_t, c_double
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*)
    end function
    integer(c_int) function lp16_helm3ddlp_split_apply_r64(m,tx,sx,snx,sw,zk,sigma,h,smooth) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk, sigma(*)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(*)
    end function
    integer(c_int) function lp16_helm3dslp_split_apply_r64(m,tx,sx,sw,zk,sigma,h,smooth) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk, sigma(*)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(*)
    end function
    integer(c_int) function lp16_helm3dslpn_split_apply_r64(m,tx,sx,sw,zk,sigma,h,smooth) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk, sigma(*)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(*)
    end function
    integer(c_int) function lp16_helm3ddlpn_split_apply_r64(m,tx,sx,snx,sw,zk,sigma,h,smooth) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*)
      complex(c_double_complex), intent(in) :: zk, sigma(*)
      real(c_double), intent(out) :: h(*)
      complex(c_double_complex), intent(out) :: smooth(*)
    end function
    integer(c_int) function lp16_helm3ddlp_split_r64(m,tx,sx,snx,sw,zk,lap,rows) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*), lap(*)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: rows(*)
    end function
    integer(c_int) function lp16_helm3dslp_split_r64(m,tx,sx,sw,zk,lap,rows) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*), lap(*)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: rows(*)
    end function
    integer(c_int) function lp16_helm3dslpn_split_r64(m,tx,sx,sw,zk,rot,lap,rows) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), sw(*), rot(3,3), lap(*)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: rows(*)
    end function
    integer(c_int) function lp16_helm3ddlpn_split_r64(m,tx,sx,snx,sw,zk,rot,lap,rows) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m
      real(c_double), intent(in) :: tx(3,*), sx(3,*), snx(3,*), sw(*), rot(3,3), lap(*)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: rows(*)
    end function
  end interface
end module
