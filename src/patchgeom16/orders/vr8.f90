! Order 8: the loops in the platform's folder, vr8.c.
module pg_vr8
  use iso_c_binding, only: dp=>c_double, c_int32_t, c_int64_t, c_int, c_ptr
  use pg_tables_mod
  implicit none
  public
  interface
    ! Positions sx, density rho and normals snx at the nodes of a rule, in the
    ! order pair_a(:neven), pair_b(:nodd), from the fields src of the 36 nodes:
    ! the positions less x0, rho, snx, and a zero if nf would be odd. It returns 1 for nrho > 3.
    integer(c_int) function pg8_interpolate_r64(nf,nrho,vr_a,vr_b,neven,nodd,p_even,p_odd,ldp,src,x0,sx,rho,snx) bind(C)
      import :: dp,c_int,c_int32_t,c_int64_t
      integer(c_int64_t),value :: nf,nrho,neven,nodd,ldp
      integer(c_int32_t),intent(in) :: vr_a(20),vr_b(20)
      real(dp),intent(in) :: p_even(ldp,20),p_odd(ldp,16),src(*),x0(3)        ! src(nf,36)
      real(dp),intent(out) :: sx(3,*),rho(*)                  ! rho(nrho,nodes)
      real(dp),intent(out),optional :: snx(3,*)
    end function
    ! The groups 1 to 3 as in pg8_classify_autogen, or 1 where the platform has no loop of its own.
    integer(c_int) function pg8_classify_r64(uv,ikernel,m,edge_mid,sx,tx,v,group) bind(C)
      import :: dp,c_int,c_int32_t
      real(dp),intent(in) :: uv(2,36),edge_mid(3,36),sx(3,36),tx(3,*),v(3,3)
      integer(c_int),value :: ikernel,m
      integer(c_int32_t),intent(inout) :: group(*)
    end function
    ! For rrq8_mod only: the class group(j) of each target, 1 and 2 for the mid levels, 3 near and
    ! 4 self, and the class sizes. On entry group
    ! is nonzero for the self targets. cut and over are the ratios at the class
    ! limits, and surf those of the targets on the surface, whose bend is from
    ! pg_surface_bend_r64.
    subroutine pg8_route_r64(m,tx,vertex,cut,over,surf,bend,group,counts) bind(C)
      import :: dp,c_int32_t,c_int64_t
      integer(c_int64_t),value :: m
      real(dp),intent(in) :: tx(3,m),vertex(3,3),cut(2),over(2)
      real(dp),intent(in),optional :: surf(2),bend(7)
      integer(c_int32_t),intent(inout) :: group(m)
      integer(c_int64_t),intent(out) :: counts(4)
    end subroutine
    ! An array on the GPU, whose address stands for it, or null without a GPU. It stays until rrq copies the result out.
    subroutine pg_gpu_reserve(bytes,address) bind(C)
      import :: dp,c_ptr
      real(dp),value :: bytes
      type(c_ptr),intent(out) :: address
    end subroutine
    subroutine pg_gpu_free() bind(C)
    end subroutine
    ! Copy one that the host wrote to another. -3 without a GPU.
    integer(c_int) function pg_gpu_copy(from,to) bind(C)
      import :: c_int
      type(*),intent(in) :: from(*)
      type(*),intent(inout) :: to(*)
    end function
    ! Steps 1 and 2 on a GPU, in FP32, where each array is an address on the device: apple_metal/launch.m. They return -3 where
    ! there is no code yet, as for the Laplace DLPnn, and -4 without a GPU. They pass order 16 on to
    ! linux_cuda/steps_vr16.cu, in FP64, and apple_metal/launch_vr16.m, in two FP32 numbers a value.
    integer(c_int) function pg8_gpu_interpolate_r32(ikernel,tables,nv,npatches,sx,nin,sigma,x,nx) bind(C)
      import :: dp,c_int,c_ptr
      integer(c_int),intent(in) :: ikernel,nv,npatches,nin
      type(c_ptr),value :: tables
      real(dp),intent(in) :: sx(*),sigma(*)
      real(dp),intent(inout) :: x(*),nx(*)
    end function
    integer(c_int) function pg8_gpu_route_r32(ikernel,tables,margin,nv,m,local_start,tx,hself,sx,group,tnx) bind(C)
      import :: dp,c_int,c_int64_t,c_ptr
      integer(c_int),intent(in) :: ikernel,nv
      type(c_ptr),value :: tables
      real(dp),intent(in) :: margin,tx(*),sx(*)
      integer(c_int64_t),intent(in) :: m,local_start(*)
      type(*),intent(in) :: hself(*)                          ! default logicals
      integer(c_int),intent(inout) :: group(*)
      real(dp),intent(in),optional :: tnx(*)                  ! for the Stokes SLPn at order 4
    end function
  end interface
contains
  include 'vr8_autogen.f90'

  ! x, w_i N and rho at the finer nodes of levels first to last: L1 is VR12, L2 is VR18. The math is in python/pg_operators.py.
  integer function pg8_interpolate(ikernel,ref,sx,rts,rps,normal,nin,sigma,n,x,nx,rho,first,last)
    integer, intent(in) :: ikernel,nin,n,first,last
    type(pg_tables), intent(in) :: ref
    real(dp), intent(in) :: sx(3,ref%nv),rts(3,ref%nv),rps(3,ref%nv),normal(3,ref%nv),sigma(nin,ref%nv)
    real(dp), intent(inout) :: x(3,n),nx(3,n),rho(nin,n)
    integer :: j,l,r,a,row
    pg8_interpolate=1
    if(ref%nv/=36)return
    block                                           ! arrays only for this order
      real(dp) :: geo(6+nin+mod(nin,2),36)
      pg8_interpolate=0
      do j=1,36
        geo(1:3,j)=sx(:,j)-sx(:,1); geo(4:3+nin,j)=sigma(:,j); geo(4+nin:6+nin,j)=normal(:,j); geo(7+nin:,j)=0
      end do
      do l=first,last
        r=ref%rule(l,ikernel); a=ref%first(l,ikernel); row=int(ref%mid(r-1))
        if(pg8_interpolate_r64(size(geo,1,c_int64_t),int(nin,c_int64_t),ref%pair_a(:,0),ref%pair_b(:,0), &
             int(ref%neven(r),c_int64_t),int(ref%nodd(r),c_int64_t),ref%p_even(:,:,r),ref%p_odd(:,:,r), &
             size(ref%p_even,1,c_int64_t),geo,sx(:,1),x(:,a+1:),rho(:,a+1:),nx(:,a+1:))==0)then
          do j=1,ref%last(l,ikernel)-a
            nx(:,a+j)=ref%weight(row+j)*nx(:,a+j)
          end do
        else
          call pg8_interpolate_autogen(size(ref%p,1),row,ref%last(l,ikernel)-a,nin,ref%p,ref%weight,sx,rts,rps,sigma, &
               x(1,a+1),nx(1,a+1),rho(1,a+1))
        end if
      end do
    end block
  end function

  ! The group of each target, by its distance from the ellipsoids around the edges.
  integer function pg8_classify(ikernel,ref,m,tx,hself,sx,v,group)
    integer, intent(in) :: ikernel
    type(pg_tables), intent(in) :: ref
    integer(c_int64_t), intent(in) :: m
    real(dp), intent(in) :: tx(3,m),sx(3,ref%nv),v(3,3)
    logical, intent(in) :: hself(m)
    integer, intent(inout) :: group(m)
    pg8_classify=1
    if(ref%nv/=36)return
    if(pg8_classify_r64(ref%uv,ikernel,int(m),ref%edge_mid,sx,tx,v,group)/=0) &
      call pg8_classify_autogen(ref%uv,ikernel,int(m),ref%edge_mid,sx,tx,v,group)
    where(hself)group=4
    pg8_classify=0
  end function
end module
