! The tuned order-16 kernels, for the top files of src/. Each platform folder has all of them in C under these names:
! apple_arm64/ and linux_x86/ in *_layerpot_vr16.c and gemv136*.c, portable/ in layerpot_vr16.c. A kernel returns 0 when it did
! the work. Otherwise it declines, and the caller goes on with its own plain code. An absent argument arrives as a null pointer.
module lp16_kernels_mod
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_size_t, c_double, c_double_complex, c_f_pointer, c_loc
  use patchgeom, only: pg_tables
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
contains
  ! The sum over n nodes, pot(:,i) = pot(:,i) + sum_j K(tx(:,i)-x_j) w_j rho_j for the nt targets i of ids. The kernels take
  ! the targets and give the sums one after another.
  integer function lp16_direct(ikernel,zk,nv,nt,ids,tx,n,x,nx,w,nin,rho,nout,pot,tnx)
    integer, intent(in) :: ikernel,nv,nin,nout
    complex(c_double_complex), intent(in) :: zk
    integer(c_int64_t), intent(in) :: nt,ids(nt),n
    real(c_double), intent(in) :: tx(3,*),x(3,n),nx(3,n),w(n)
    real(c_double), intent(in), target :: rho(nin,n)
    real(c_double), intent(inout) :: pot(nout,*)
    real(c_double), intent(in), optional :: tnx(3,*)
    complex(c_double_complex), pointer, contiguous :: zrho(:),zu(:)
    integer(c_int64_t) :: i
    integer :: k
    lp16_direct=1
    if(nv/=136)return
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
      case(1); lp16_direct=lp16_lap3d_backend_r64(nt,t,n,x,nx,w,rho,ud=u)
      case(2); lp16_direct=lp16_lap3dn_backend_r64(nt,t,n,x,sw=w,sigma=rho,gs=u)
      case(3); lp16_direct=lp16_lap3d_backend_r64(nt,t,n,x,sw=w,sigma=rho,us=u)
      case(4); lp16_direct=lp16_lap3dn_backend_r64(nt,t,n,x,nx,w,rho,gd=u)
      case(5); lp16_direct=lp16_lap3ddlpnn_backend_r64(nt,t,n,x,nx,w,rho,u)
      case(6); lp16_direct=lp16_helm3d_backend_r64(nt,t,n,x,nx,w,zk,zrho,ud=zu)
      case(7); lp16_direct=lp16_helm3d_backend_r64(nt,t,n,x,sw=w,zk=zk,sigma=zrho,us=zu)
      case(8); lp16_direct=lp16_helm3dn_backend_r64(nt,t,n,x,sw=w,zk=zk,sigma=zrho,gs=zu)
      case(9); lp16_direct=lp16_helm3dn_backend_r64(nt,t,n,x,nx,w,zk,zrho,gd=zu)
      case(10); lp16_direct=lp16_sto3d_backend_r64(nt,t,n,x,nx,w,rho,ud=u)
      case(11); lp16_direct=lp16_sto3d_backend_r64(nt,t,n,x,sw=w,sigma=rho,us=u)
      case(12); lp16_direct=lp16_sto3dn_backend_r64(nt,t,a,n,x,sw=w,sigma=rho,us=u)
      case(13); lp16_direct=lp16_sto3dn_backend_r64(nt,t,a,n,x,nx,w,rho,ud=u)
      end select
      if(lp16_direct/=0)return
      do k=1,nout
        pot(k,ids)=pot(k,ids)+u(k,:)
      end do
    end block
  end function

  ! One batch of rows, for the matrix: K w at the nodes x of a rule times the interpolation P from the patch's own, by the even and odd
  ! halves of both. A part of the rectangles' rules, after its first at nodes, goes to their 3 x 256 GL16 nodes in half, from GL24 by
  ! ref%half in both directions as in step 1, and the product waits for the list's last part: done is .true. until then. nc is the
  ! number of values at a target, 6 for a symmetric Stokes block, and half is for the products.
  integer function lp16_paired_matrix(ikernel,zk,ref,rule,at,last,nt,t,a,n,x,nx,w,nc,K,half,rows,done)
    integer, intent(in) :: ikernel,rule,at,nc
    logical, intent(in) :: last
    complex(c_double_complex), intent(in) :: zk
    type(pg_tables), intent(in) :: ref
    integer(c_int64_t), intent(in) :: nt,n
    real(c_double), intent(in) :: t(3,nt),a(3,nt),x(3,n),nx(3,n),w(n)
    real(c_double), intent(inout), target :: K(nc*nt,*),half(nc*nt,*)
    real(c_double), intent(inout) :: rows(nc*nt,ref%nv)
    logical, intent(inout) :: done
    integer, parameter :: gl16=2                                    ! the rule of the 3 x 256 nodes
    integer(c_int), target :: single(n)
    integer(c_int), pointer, contiguous :: pa(:),pb(:)
    real(c_double), pointer, contiguous :: Kw(:,:)
    integer :: j,q,m,r,ldp,neven,nodd
    logical :: whole
    external :: dgemm
    lp16_paired_matrix=1
    done=.false.
    if(ref%nv/=136)return
    r=rule; neven=ref%neven(r); nodd=ref%nodd(r)
    whole=neven+nodd==n
    Kw=>K(:,:n)
    if(whole)then
      pa=>ref%pair_a(:,r); pb=>ref%pair_b(:,r)
    else
      single=[(j,j=1,int(n))]; pa=>single; pb=>single; neven=int(n); nodd=0
      if(r==gl16)Kw=>half(:,at+1:at+int(n))
    end if
    select case(ikernel)
    case(1); lp16_paired_matrix=lp16_lap3ddlp_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,Kw)
    case(2); lp16_paired_matrix=lp16_lap3dslpn_paired_matrix_r64(nt,t,n,x,w,pa,pb,neven,nodd,Kw)
    case(3); lp16_paired_matrix=lp16_lap3dslp_paired_matrix_r64(nt,t,n,x,w,pa,pb,neven,nodd,Kw)
    case(4); lp16_paired_matrix=lp16_lap3ddlpn_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,Kw)
    case(5); lp16_paired_matrix=lp16_lap3ddlpnn_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,Kw)
    case(6); lp16_paired_matrix=lp16_helm3ddlp_paired_matrix_r64(nt,t,n,x,nx,w,zk,pa,pb,neven,nodd,Kw)
    case(7); lp16_paired_matrix=lp16_helm3dslp_paired_matrix_r64(nt,t,n,x,w,zk,pa,pb,neven,nodd,Kw)
    case(8); lp16_paired_matrix=lp16_helm3dslpn_paired_matrix_r64(nt,t,n,x,w,zk,pa,pb,neven,nodd,Kw)
    case(9); lp16_paired_matrix=lp16_helm3ddlpn_paired_matrix_r64(nt,t,n,x,nx,w,zk,pa,pb,neven,nodd,Kw)
    case(10); lp16_paired_matrix=lp16_sto3ddlp_paired_matrix_r64(nt,t,n,x,nx,w,pa,pb,neven,nodd,Kw)
    case(11); lp16_paired_matrix=lp16_sto3dslp_paired_matrix_r64(nt,t,n,x,w,pa,pb,neven,nodd,Kw)
    case(12); lp16_paired_matrix=lp16_sto3dslpn_paired_matrix_r64(nt,t,a,n,x,w,pa,pb,neven,nodd,Kw)
    case(13); lp16_paired_matrix=lp16_sto3ddlpn_paired_matrix_r64(nt,t,a,n,x,nx,w,pa,pb,neven,nodd,Kw)
    end select
    if(lp16_paired_matrix/=0)return
    m=int(nc*nt)
    if(.not.whole)then
      if(r/=gl16)then
        do q=0,int(n)/576-1
          call dgemm('N','N',24*m,16,24,1._c_double,K(1,576*q+1),24*m,ref%half(1,1),24,0._c_double,half(1,769),24*m)
          do j=0,15
            call dgemm('N','N',m,16,24,1._c_double,half(1,769+24*j),m,ref%half(1,1),24,0._c_double,half(1,at/576*256+256*q+16*j+1),m)
          end do
        end do
      end if
      done=.not.last
      if(done)return
      r=gl16; neven=ref%neven(r); nodd=ref%nodd(r)
      pa=>ref%pair_a(:,r); pb=>ref%pair_b(:,r)
      do j=1,nodd
        K(:,j)=half(:,pa(j))+half(:,pb(j))
        K(:,neven+j)=half(:,pa(j))-half(:,pb(j))
      end do
      do j=nodd+1,neven
        K(:,j)=half(:,pa(j))
      end do
    end if
    ldp=size(ref%p_even,1)
    call dgemm('N','N',m,72,neven,1._c_double,K,m,ref%p_even(1,1,r),ldp,0._c_double,half,m)
    call dgemm('N','N',m,64,nodd,1._c_double,K(1,neven+1),m,ref%p_odd(1,1,r),ldp,0._c_double,half(1,73),m)
    associate(pa0=>ref%pair_a(:,0),pb0=>ref%pair_b(:,0))
    do j=1,64
      rows(:,pa0(j))=half(:,j)+half(:,72+j)
      rows(:,pb0(j))=half(:,j)-half(:,72+j)
    end do
    do j=65,72
      rows(:,pa0(j))=half(:,j)
    end do
    end associate
  end function
end module
