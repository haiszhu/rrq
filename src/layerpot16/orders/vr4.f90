! The tuned order-4 kernels, for the top files of src/, in the form of orders/vr16.f90: the same names and arguments in every
! platform folder, 0 when a kernel did the work, and otherwise the caller goes on with its own plain code. apple_arm64/ has
! them in *_layerpot_vr4.c, linux_x86/ has plain C for Laplace and Stokes in the same files, and all others decline.
module lp4_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex
  implicit none
  public
  ! The tuned Helmholtz kernels have the smooth factors as polynomials in the squared distance and keep them in the array
  ! factors from one call to the next: start from 0, one array for each kernel and each range of distances. For distances
  ! beyond 12/|zk| they evaluate the factors one by one, slowly.
  integer, parameter :: lp4_helm3d_nfactors=8+2*4*32

  interface
    ! Direct sums for one patch's mid levels, the DLP, the SLP, their
    ! gradients and the DLP's Hessian (xx,xy,xz,yy,yz,zz): sx holds the
    ! positions minus origin, snx the normals scaled by weight, density and
    ! 1/(4 pi), sq the weight times density over 4 pi. The targets are the
    ! columns ids of tx and of the results; the other columns stay as they are.
    ! No target may sit on a source. The potentials take the sources packed,
    ! dipole(:,j)=[s,|s|**2,-n/2,-s.n] with the scaled normal n, and
    ! monopole(:,j)=[s,|s|**2,q,unused].
    integer(c_int) function lp4_lap3dd(m,ids,tx,origin,n,dipole,ud) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),dipole(8,n)
      real(c_double), intent(inout) :: ud(*)
    end function
    integer(c_int) function lp4_lap3ds(m,ids,tx,origin,n,monopole,us) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),monopole(8,n)
      real(c_double), intent(inout) :: us(*)
    end function
    integer(c_int) function lp4_lap3dsn(m,ids,tx,origin,n,sx,sq,gs) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),sq(n)
      real(c_double), intent(inout) :: gs(3,*)
    end function
    integer(c_int) function lp4_lap3ddn(m,ids,tx,origin,n,sx,snx,gd) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: gd(3,*)
    end function
    integer(c_int) function lp4_lap3ddnn(m,ids,tx,origin,n,sx,snx,hd) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: hd(6,*)
    end function

    ! Direct sums for one patch's mid levels, the velocities of the SLP and
    ! the DLP and their tractions along tnx: sx holds the positions minus
    ! origin, f the density. The SLP's f includes the weight over 8 pi, its
    ! traction's the weight times -3/(4 pi), and the DLP's normals snx the
    ! weight times 3/(4 pi). The targets are the columns ids of tx, tnx and u;
    ! the other columns of u stay as they are. No target may sit on a source.
    integer(c_int) function lp4_sto3ds(m,ids,tx,origin,n,sx,f,u) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),f(3,n)
      real(c_double), intent(inout) :: u(3,*)
    end function
    integer(c_int) function lp4_sto3dd(m,ids,tx,origin,n,sx,snx,f,u) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n),f(3,n)
      real(c_double), intent(inout) :: u(3,*)
    end function
    integer(c_int) function lp4_sto3dsn(m,ids,tx,tnx,origin,n,sx,f,u) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),tnx(3,*),origin(3),sx(3,n),f(3,n)
      real(c_double), intent(inout) :: u(3,*)
    end function
    integer(c_int) function lp4_sto3ddn(m,ids,tx,tnx,origin,n,sx,snx,f,u) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),tnx(3,*),origin(3),sx(3,n),snx(3,n),f(3,n)
      real(c_double), intent(inout) :: u(3,*)
    end function

    ! Direct sums for one patch's mid levels: sx holds the positions minus
    ! origin, snx the normals scaled by weight and 1/(4 pi), rho the density,
    ! for the SLP and SLPn times weight and 1/(4 pi), which leave snx unread.
    ! The targets are the columns ids of tx and of the results; the other
    ! columns stay as they are. No target may sit on a source.
    integer(c_int) function lp4_helm3ds(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: rho(n),zk
      complex(c_double_complex), intent(inout) :: u(*)
    end function
    integer(c_int) function lp4_helm3dd(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: rho(n),zk
      complex(c_double_complex), intent(inout) :: u(*)
    end function
    integer(c_int) function lp4_helm3dsn(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: rho(n),zk
      complex(c_double_complex), intent(inout) :: g(3,*)
    end function
    integer(c_int) function lp4_helm3ddn(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: rho(n),zk
      complex(c_double_complex), intent(inout) :: g(3,*)
    end function

    ! The Helmholtz potentials times 4 pi, or their gradients, of sigma at m
    ! targets from the rows of Laplace weights times 4 pi, lap and for the DLPn
    ! also those of the DLP, lapd, by target: n nodes, an even number, sx with
    ! unit normals snx and weights sw.
    integer(c_int) function lp4_helm3dslp_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,u) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(n,m),lapd(n,*)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: u(m)
    end function
    integer(c_int) function lp4_helm3ddlp_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,u) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(n,m),lapd(n,*)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: u(m)
    end function
    integer(c_int) function lp4_helm3dslpn_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,g) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(3,n,m),lapd(n,*)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: g(3,m)
    end function
    integer(c_int) function lp4_helm3ddlpn_split_apply(m,tx,n,sx,snx,sw,zk,factors,lap,lapd,sigma,g) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(3,n,m),lapd(n,*)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk,sigma(n)
      complex(c_double_complex), intent(out) :: g(3,m)
    end function

    ! The Helmholtz matrix a of a patch from the Laplace matrix lap; the
    ! gradients have xyz rows per target, and the DLPn's lap the DLP as fourth.
    integer(c_int) function lp4_helm3dslp_split(m,tx,n,sx,snx,sw,zk,factors,lap,a) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(m,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: a(m,n)
    end function
    integer(c_int) function lp4_helm3ddlp_split(m,tx,n,sx,snx,sw,zk,factors,lap,a) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(m,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: a(m,n)
    end function
    integer(c_int) function lp4_helm3dslpn_split(m,tx,n,sx,snx,sw,zk,factors,lap,a) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(3*m,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: a(3*m,n)
    end function
    integer(c_int) function lp4_helm3ddlpn_split(m,tx,n,sx,snx,sw,zk,factors,lap,a) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      real(c_double), intent(in) :: lap(4*m,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: zk
      complex(c_double_complex), intent(out) :: a(3*m,n)
    end function

    ! The mid levels' matrix columns, real and imaginary parts in adjacent rows:
    ! lp_helm3d*_paired_matrix_r64 with the direct sums' factors. The DLP and
    ! DLPn take normals scaled by the weights and leave sw unread, the SLP and
    ! SLPn take sw and leave snx unread.
    integer(c_int) function lp4_helm3dslp_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(2*m*n)
    end function
    integer(c_int) function lp4_helm3ddlp_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(2*m*n)
    end function
    integer(c_int) function lp4_helm3dslpn_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end function
    integer(c_int) function lp4_helm3ddlpn_paired_matrix(m,tx,n,sx,snx,sw,zk,factors,pair_a,pair_b,neven,nodd,K) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end function
  end interface
end module
