! On-surface Laplace DLP. Time the local apply after constructing the mesh and plan.
program benchmark
  use iso_fortran_env, only: dp=>real64, real128, int64
  use ieee_arithmetic, only: ieee_is_finite
  use omp_lib, only: omp_get_wtime
  use rrq
  use rrq16_mod, only: RRQ16_LAP3DDLP
  use rrq_mod, only: rrq_tables, rrq_reference_r64
  implicit none
  integer, parameter :: reps=5
  type(rrq_tables) :: ref
  type(rrq_plan), pointer :: plan
  type(rrq_patches) :: patches
  type(rrq_targets) :: targets
  type(rrq_layer) :: layer
  integer :: order, grid, nv, np, nt, info, i, run
  integer(int64), allocatable :: local_start(:)
  integer, allocatable :: local_targets(:)
  real(dp), allocatable :: sigma(:,:,:), pot(:,:), tgl(:)
  complex(dp), allocatable :: result(:,:)
  real(dp) :: elapsed(reps), start, seconds
  character(8) :: arg

  call get_command_argument(1,arg)
  select case(arg)
  case('4')
    order=4
    grid=30
  case('8')
    order=8
    grid=16
  case('16')
    order=16
    grid=8
  case default
    error stop 'Expected order 4, 8 or 16'
  end select
  nv=order*(order+1)/2
  np=12*grid**2
  nt=np*nv
  call rrq_reference_r64(nv,ref,info)
  if (info/=0) error stop 'Reference construction failed'
  if (order==4) then
    tgl=ref%r4%tgl
  else
    tgl=ref%linepot%tgl
  end if
  allocate(sigma(1,nv,np),pot(1,nt),result(1,nt))
  call sphere()
  layer=rrq_layer(RRQ16_LAP3DDLP)
  allocate(plan)
  call rrq_create(plan,[layer],patches,targets,info,device='cpu:1',bits=64)
  if (info/=0) error stop 'Plan construction failed'
  local_start=plan%rank_data%local_start
  local_targets=plan%target_number(plan%rank_data%local_targets)

  do run=0,reps
    start=omp_get_wtime()
    result=0
    call rrq_apply_mesh_r64(layer%kernel,layer%zk,ref,nt,targets%tx,targets%patch,np,local_start, &
         size(local_targets,kind=int64),local_targets,plan,1,nv,patches%sx,patches%snx,patches%sw, &
         patches%rts,patches%rps,patches%r_vert,order,patches%sxbd,patches%sxbd_deriv,1,sigma,1,pot,info)
    if (info/=0) error stop 'Local apply failed'
    result=result+layer%coef*pot
    seconds=omp_get_wtime()-start
    if (.not.all(ieee_is_finite(result%re)).or..not.all(ieee_is_finite(result%im))) error stop 'Nonfinite potential'
    if (run==0) cycle
    i=1+count(elapsed(:run-1)<seconds)
    elapsed(i+1:run)=elapsed(i:run-1)
    elapsed(i)=seconds
  end do
  seconds=elapsed((reps+1)/2)
  print '(a,i0,3(a,i0),a,f10.6,a,i0,a)', 'RRQ',order,'  patches ',np,'  surface targets ',nt, &
      '  reps ',reps,'  median local apply ',seconds,' s  ',nint(nt/seconds),' points/s/core'
  call rrq_destroy(plan)
  deallocate(plan)

contains

  subroutine sphere()
    integer :: face, side, j, k, col, p, q, e, prev, h
    real(dp) :: st(2,3), v(3,3), a(3), b(3), y(3), x(3), dy(3), jac
    patches%npatches=np
    targets%nt=nt
    allocate(patches%sx(3,nv,np),patches%snx(3,nv,np),patches%sw(nv,np),patches%rts(3,nv,np),patches%rps(3,nv,np), &
         patches%r_vert(3,3,np),patches%sxbd(3,order,3,np),patches%sxbd_deriv(3,order,3,np))
    allocate(targets%tx(3,nt),targets%patch(nt))
    p=0
    do face=1,3
      do side=1,-1,-2
        do j=0,grid-1
          do col=0,grid-1
            do k=0,1
              p=p+1
              st=-1+(2._dp/grid)*reshape([col+k,j+k,col+1-k,j+k,col+k,j+1-k],[2,3])
              v(1,:)=side
              v(2,:)=st(1,:)
              v(3,:)=side*st(2,:)
              v=cshift(v,1-face,1)
              a=v(:,2)-v(:,1)
              b=v(:,3)-v(:,1)
              do e=1,3
                patches%r_vert(:,e,p)=v(:,e)/norm2(v(:,e))
                prev=mod(e+1,3)+1
                dy=(v(:,e)-v(:,prev))/2
                do h=1,order
                  y=(v(:,e)+v(:,prev))/2+tgl(h)*dy
                  x=y/norm2(y)
                  patches%sxbd(:,h,e,p)=x
                  patches%sxbd_deriv(:,h,e,p)=(dy-x*dot_product(x,dy))/norm2(y)
                end do
              end do
              do q=1,nv
                y=v(:,1)+ref%pg%uv(1,q)*a+ref%pg%uv(2,q)*b
                x=y/norm2(y)
                patches%sx(:,q,p)=x
                associate(u=>patches%rts(:,q,p),d=>patches%rps(:,q,p),normal=>patches%snx(:,q,p))
                  u=(a-x*dot_product(x,a))/norm2(y)
                  d=(b-x*dot_product(x,b))/norm2(y)
                  normal=[u(2)*d(3)-u(3)*d(2),u(3)*d(1)-u(1)*d(3),u(1)*d(2)-u(2)*d(1)]
                  jac=norm2(normal)
                  normal=normal/jac
                  patches%sw(q,p)=ref%vr_w(q)*jac
                end associate
                targets%tx(:,(p-1)*nv+q)=x
                targets%patch((p-1)*nv+q)=p
                sigma(1,q,p)=density(x)
              end do
            end do
          end do
        end do
      end do
    end do
  end subroutine

  pure real(dp) function density(x)
    real(dp), intent(in) :: x(3)
    real(dp), parameter :: axis(3)=real([1,2,3]/sqrt(14._real128),dp)
    real(dp), parameter :: coeff(0:8)=[1._dp,.7_dp,-.6_dp,.5_dp,-.45_dp,.4_dp,-.35_dp,.3_dp,-.25_dp]
    real(dp) :: pol(0:8), c
    integer :: l
    c=dot_product(axis,x)
    pol(0)=1
    pol(1)=c
    do l=1,7
      pol(l+1)=((2*l+1)*c*pol(l)-l*pol(l-1))/(l+1)
    end do
    density=sum(coeff*pol)
  end function
end program
