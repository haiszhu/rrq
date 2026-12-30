! The tuned order-4 kernels, for the top files of src/, in the form of orders/vr16.f90: the same names and arguments in every
! platform folder, 0 when a kernel did the work, and otherwise the caller goes on with its own plain code. apple_arm64/ has
! them in *_layerpot_vr4.c, linux_x86/ has plain C for Laplace and Stokes in the same files, and all others decline.
module lp4_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex, c_f_pointer, c_loc
  use patchgeom, only: pg_tables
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
    integer(c_int) function lp4_lap3ddlp_direct(m,ids,tx,origin,n,dipole,ud) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),dipole(8,n)
      real(c_double), intent(inout) :: ud(*)
    end function
    integer(c_int) function lp4_lap3dslp_direct(m,ids,tx,origin,n,monopole,us) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),monopole(8,n)
      real(c_double), intent(inout) :: us(*)
    end function
    integer(c_int) function lp4_lap3dslpn_direct(m,ids,tx,origin,n,sx,sq,gs) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),sq(n)
      real(c_double), intent(inout) :: gs(3,*)
    end function
    integer(c_int) function lp4_lap3ddlpn_direct(m,ids,tx,origin,n,sx,snx,gd) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: gd(3,*)
    end function
    integer(c_int) function lp4_lap3ddlpnn_direct(m,ids,tx,origin,n,sx,snx,hd) bind(C)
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
    integer(c_int) function lp4_sto3dslp_direct(m,ids,tx,origin,n,sx,f,u) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),f(3,n)
      real(c_double), intent(inout) :: u(3,*)
    end function
    integer(c_int) function lp4_sto3ddlp_direct(m,ids,tx,origin,n,sx,snx,f,u) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n),f(3,n)
      real(c_double), intent(inout) :: u(3,*)
    end function
    integer(c_int) function lp4_sto3dslpn_direct(m,ids,tx,tnx,origin,n,sx,f,u) bind(C)
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),tnx(3,*),origin(3),sx(3,n),f(3,n)
      real(c_double), intent(inout) :: u(3,*)
    end function
    integer(c_int) function lp4_sto3ddlpn_direct(m,ids,tx,tnx,origin,n,sx,snx,f,u) bind(C)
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
    integer(c_int) function lp4_helm3dslp_direct(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: rho(n),zk
      complex(c_double_complex), intent(inout) :: u(*)
    end function
    integer(c_int) function lp4_helm3ddlp_direct(m,ids,tx,origin,n,sx,snx,rho,zk,factors,u) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: rho(n),zk
      complex(c_double_complex), intent(inout) :: u(*)
    end function
    integer(c_int) function lp4_helm3dslpn_direct(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g) bind(C)
      import :: c_int, c_int64_t, c_double, c_double_complex, lp4_helm3d_nfactors
      integer(c_int64_t), value :: m,n
      integer(c_int64_t), intent(in) :: ids(m)
      real(c_double), intent(in) :: tx(3,*),origin(3),sx(3,n),snx(3,n)
      real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
      complex(c_double_complex), intent(in) :: rho(n),zk
      complex(c_double_complex), intent(inout) :: g(3,*)
    end function
    integer(c_int) function lp4_helm3ddlpn_direct(m,ids,tx,origin,n,sx,snx,rho,zk,factors,g) bind(C)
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
contains
  ! One level's sum, as lp16_direct in orders/vr16.f90. The kernels take the targets in place, and the nodes from the first one
  ! with the weight and the kernel's constant c/(4 pi) already in the normals or in the density:
  !   s_j = x_j-x_1,  q_j = c/(4 pi) w_j,  sn_j = q_j nx_j for the double layers,  f_j = q_j rho_j for the single layers.
  ! factors belongs to the Helmholtz kernels and is kept from patch to patch.
  integer function lp4_direct(ikernel,zk,nv,nt,ids,tx,n,x,nx,w,nin,rho,factors,nout,pot,tnx)
    integer, intent(in) :: ikernel,nv,nin,nout
    complex(c_double_complex), intent(in) :: zk
    integer(c_int64_t), intent(in) :: nt,ids(nt),n
    real(c_double), intent(in) :: tx(3,*),x(3,n),nx(3,n),w(n)
    real(c_double), intent(in), target :: rho(nin,n)
    real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
    real(c_double), intent(inout), target :: pot(nout,*)
    real(c_double), intent(in), optional :: tnx(3,*)
    real(c_double), parameter :: c(13)=[-.5,1.,1.,1.,1.,1.,1.,1.,1.,3.,.5,-3.,3.]/(16*atan(1._c_double))
    integer, parameter :: most=105                   ! no rule has more nodes
    real(c_double) :: s(3,most),sn(3,most),pack(8,most),q
    real(c_double), target :: f(3*most)              ! f(nin,n)
    complex(c_double_complex), pointer, contiguous :: zf(:),zrho(:),zu(:)
    integer(c_int64_t) :: i,j
    lp4_direct=1
    if(nv/=10)return
    if(ikernel==1.or.ikernel==3)then                 ! the two potentials: s, |s|^2, and -n/2 and -s.n, or the charge
      do j=1,n
        pack(1:3,j)=x(:,j)-x(:,1)
        pack(4,j)=pack(1,j)**2+pack(2,j)**2+pack(3,j)**2
        q=c(ikernel)*w(j)*rho(1,j)
        if(ikernel==3)then
          pack(5:6,j)=q
        else
          pack(5:7,j)=q*nx(:,j)
          pack(8,j)=2*(pack(1,j)*pack(5,j)+pack(2,j)*pack(6,j)+pack(3,j)*pack(7,j))
        end if
      end do
      if(ikernel==1)lp4_direct=lp4_lap3ddlp_direct(nt,ids,tx,x,n,pack,pot)
      if(ikernel==3)lp4_direct=lp4_lap3dslp_direct(nt,ids,tx,x,n,pack,pot)
      return
    end if
    do j=1,n
      q=c(ikernel)*w(j)
      s(:,j)=x(:,j)-x(:,1)
      do i=1,nin
        f(nin*(j-1)+i)=q*rho(i,j)
      end do
      if(ikernel<=5)q=f(j)
      sn(:,j)=q*nx(:,j)
    end do
    call c_f_pointer(c_loc(f),zf,[n])
    call c_f_pointer(c_loc(rho),zrho,[n])
    call c_f_pointer(c_loc(pot),zu,[1])
    select case(ikernel)
    case(2); lp4_direct=lp4_lap3dslpn_direct(nt,ids,tx,x,n,s,f,pot)
    case(4); lp4_direct=lp4_lap3ddlpn_direct(nt,ids,tx,x,n,s,sn,pot)
    case(5); lp4_direct=lp4_lap3ddlpnn_direct(nt,ids,tx,x,n,s,sn,pot)
    case(6); lp4_direct=lp4_helm3ddlp_direct(nt,ids,tx,x,n,s,sn,zrho,zk,factors,zu)
    case(7); lp4_direct=lp4_helm3dslp_direct(nt,ids,tx,x,n,s,sn,zf,zk,factors,zu)
    case(8); lp4_direct=lp4_helm3dslpn_direct(nt,ids,tx,x,n,s,sn,zf,zk,factors,zu)
    case(9); lp4_direct=lp4_helm3ddlpn_direct(nt,ids,tx,x,n,s,sn,zrho,zk,factors,zu)
    case(10); lp4_direct=lp4_sto3ddlp_direct(nt,ids,tx,x,n,s,sn,rho,pot)
    case(11); lp4_direct=lp4_sto3dslp_direct(nt,ids,tx,x,n,s,f,pot)
    case(12); lp4_direct=lp4_sto3dslpn_direct(nt,ids,tx,tnx,x,n,s,f,pot)
    case(13); lp4_direct=lp4_sto3ddlpn_direct(nt,ids,tx,tnx,x,n,s,sn,rho,pot)
    end select
  end function

  ! One batch of a level's rows, as lp16_paired_matrix in orders/vr16.f90, with order 16's kernels but for Helmholtz.
  integer function lp4_paired_matrix(ikernel,zk,ref,r,nt,t,a,n,x,nx,w,factors,nc,K,half,rows,ids,start,far,scattered)
    use quatapprox, only: qa_gemm
    use lp16_kernels_mod
    integer, intent(in) :: ikernel,r,nc
    complex(c_double_complex), intent(in) :: zk
    type(pg_tables), intent(in) :: ref
    integer(c_int64_t), intent(in) :: nt,n
    real(c_double), intent(in) :: t(3,nt),a(3,nt),x(3,n),nx(3,n),w(n)
    real(c_double), intent(inout) :: factors(lp4_helm3d_nfactors)
    real(c_double), intent(inout) :: K(nc*nt*n),half(nc*nt,ref%nv),rows(nc*nt,ref%nv)
    integer :: j
    integer(c_int64_t), intent(in) :: ids(nt),start(2)
    real(c_double), intent(inout) :: far(*)
    logical, intent(out) :: scattered
    integer(c_int64_t) :: m,ldp,i,at,ld
    scattered=.false.
    lp4_paired_matrix=1
    if(ref%nv/=10)return
    associate(pa=>ref%pair_a(:,r),pb=>ref%pair_b(:,r),neven=>ref%neven(r),nodd=>ref%nodd(r),pa0=>ref%pair_a(:,0),pb0=>ref%pair_b(:,0))
    select case(ikernel)
    case(1); lp4_paired_matrix=lp16_lap3ddlp_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(2); lp4_paired_matrix=lp16_lap3dslpn_paired_matrix_r64(nt,t,n,x,w,pa,pb,neven,nodd,K)
    case(3); lp4_paired_matrix=lp16_lap3dslp_paired_matrix_r64(nt,t,n,x,w,pa,pb,neven,nodd,K)
    case(4); lp4_paired_matrix=lp16_lap3ddlpn_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(5); lp4_paired_matrix=lp16_lap3ddlpnn_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(6:9)
      block
        real(c_double) :: sn(3,n),s(3,n),d(3,nt)         ! for the Helmholtz kernels: weighted normals, and positions from the first node
        do j=1,int(n)
          sn(:,j)=w(j)*nx(:,j); s(:,j)=x(:,j)-x(:,1)
        end do
        do j=1,int(nt)
          d(:,j)=t(:,j)-x(:,1)
        end do
        select case(ikernel)
        case(6); lp4_paired_matrix=lp4_helm3ddlp_paired_matrix(nt,d,n,s,sn,w,zk,factors,pa,pb,neven,nodd,K)
        case(7); lp4_paired_matrix=lp4_helm3dslp_paired_matrix(nt,d,n,s,sn,w,zk,factors,pa,pb,neven,nodd,K)
        case(8); lp4_paired_matrix=lp4_helm3dslpn_paired_matrix(nt,d,n,s,sn,w,zk,factors,pa,pb,neven,nodd,K)
        case(9); lp4_paired_matrix=lp4_helm3ddlpn_paired_matrix(nt,d,n,s,sn,w,zk,factors,pa,pb,neven,nodd,K)
        end select
      end block
    case(10); lp4_paired_matrix=lp16_sto3ddlp_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,K)
    case(11); lp4_paired_matrix=lp16_sto3dslp_paired_matrix_r64(nt,t,n,x,w,pa,pb,neven,nodd,K)
    case(12); lp4_paired_matrix=lp16_sto3dslpn_paired_matrix_r64(nt,t,a,n,x,w,pa,pb,neven,nodd,K)
    case(13); lp4_paired_matrix=lp16_sto3ddlpn_paired_matrix_r64(nt,t,a,n,x,nx,w,pa,pb,neven,nodd,K)
    end select
    if(lp4_paired_matrix/=0)return
    m=nc*nt; ldp=size(ref%p_even,1)
    call qa_gemm(m,int(ref%neven(0),c_int64_t),int(neven,c_int64_t),K,m,ref%p_even(:,:,r),ldp,half,m)
    call qa_gemm(m,int(ref%nodd(0),c_int64_t),int(nodd,c_int64_t),K(1+m*neven:),m,ref%p_odd(:,:,r),ldp,half(:,ref%neven(0)+1:),m)
    ! Laplace DLP: reconstruct each pair directly in its target rows.
    if(ikernel==1)then
      ld=start(2)-start(1)
      at=(ref%nv-1)*(start(1)-1)
      do j=1,ref%nodd(0)
        do i=1,nt
          far(at+ids(i)+ld*(pa0(j)-1))=half(i,j)+half(i,ref%neven(0)+j)
          far(at+ids(i)+ld*(pb0(j)-1))=half(i,j)-half(i,ref%neven(0)+j)
        end do
      end do
      do j=ref%nodd(0)+1,ref%neven(0)
        do i=1,nt
          far(at+ids(i)+ld*(pa0(j)-1))=half(i,j)
        end do
      end do
      scattered=.true.
      return
    end if
    do j=1,ref%neven(0)
      rows(:,pa0(j))=half(:,j)
      if(j>ref%nodd(0))cycle
      rows(:,pa0(j))=half(:,j)+half(:,ref%neven(0)+j)
      rows(:,pb0(j))=half(:,j)-half(:,ref%neven(0)+j)
    end do
    end associate
  end function
end module
