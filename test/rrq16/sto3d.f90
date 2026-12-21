! Unit sphere, VR16, analytic GL16 edges. Run with make -f Makefile.rrq16 sto3ddlp.
program sto3d
  use iso_fortran_env, only: dp => real64, int64, output_unit
  use ieee_arithmetic, only: ieee_is_finite
  use rrq16_mod, only: rrq16_reference, rrq16_workspace, rrq16_reference_r64, rrq16_apply_r64, rrq16_matrix_r64, &
       RRQ16_STO3DDLP, RRQ16_STO3DSLP, RRQ16_STO3DSLPN, RRQ16_STO3DDLPN
  use patchgeom16, only: pg16_upsample_r64, pg16_bounds_r64, pg16_candidate_r64
  use lp16_sto3d_mod, only: lp16_sto3ddlp_direct_r64, lp16_sto3dslp_direct_r64, &
       lp16_sto3dslpn_direct_r64, lp16_sto3ddlpn_direct_r64
  implicit none
  integer, parameter :: grid=8, nv=136, gl=16, np=12*grid**2, nt=nv*np
  type panel
    real(dp) :: x(3,nv), du(3,nv), dv(3,nv), sw(nv), sigma(3,nv)
    real(dp) :: vertex(3,3), edge(3,gl,3), tangent(3,gl,3)
  end type
  type(panel), allocatable :: src(:)
  type(rrq16_reference) :: ref
  type(rrq16_workspace) :: wa, wm
  character(32) :: op
  integer :: kernel, info, face, side, i, j, k, p, q, first, nrow
  integer(int64) :: m, start, finish, rate, shown, ta, tm
  integer :: all_ids(nt)
  integer, allocatable :: ids(:)
  logical :: inside(nt)
  logical, allocatable :: self(:)
  real(dp) :: tx(3,nt), chart(3,3), timeinfo(10), tol, agreement, err(3)
  real(dp), allocatable :: txc(:,:), exact(:,:), pot(:,:), product(:,:), far(:,:), val(:,:), a(:,:)
  external :: dgemv

  call get_command_argument(1,op)
  select case(op)
  case('sto3ddlp')
    kernel=RRQ16_STO3DDLP
    tol=5.e-10_dp
    agreement=2.e-10_dp
  case('sto3dslp')
    kernel=RRQ16_STO3DSLP
    tol=3.e-11_dp
    agreement=1.e-13_dp
  case('sto3dslpn')
    kernel=RRQ16_STO3DSLPN
    tol=5.e-10_dp
    agreement=1.e-12_dp
  case('sto3ddlpn')
    kernel=RRQ16_STO3DDLPN
    tol=3.e-6_dp
    agreement=5.e-8_dp
  case default
    error stop 'Expected sto3ddlp, sto3dslp, sto3dslpn or sto3ddlpn'
  end select
  print '(a,i0,a,i0,a)', trim(op)//'  VR16 GL16, ',np,' patches, ',nt,' targets'
  call rrq16_reference_r64(ref,info)
  if (info/=0) error stop 'RRQ16 reference construction failed'
  allocate(src(np),exact(3,nt),pot(3,nt),product(3,nt),far(3,nt),val(3,nt),txc(3,nt))
  p=0
  do face=1,3
    do side=1,-1,-2
      do j=0,grid-1
        do i=0,grid-1
          do k=0,1
            p=p+1
            chart(1,:)=side
            chart(2,:)=-1+(2._dp/grid)*[i+k,i+1-k,i+k]
            chart(3,:)=side*(-1+(2._dp/grid)*[j+k,j+k,j+1-k])
            call map_panel(cshift(chart,1-face,1),src(p))
            first=(p-1)*nv
            tx(:,first+1:first+nv)=src(p)%x
            do q=1,nv
              call density_and_exact(src(p)%x(:,q),src(p)%sigma(:,q),exact(:,first+q))
            end do
          end do
        end do
      end do
    end do
  end do

  all_ids=[(i,i=1,nt)]
  pot=0
  product=0
  far=0
  timeinfo=0
  ta=0
  tm=0
  call system_clock(shown,rate)
  do p=1,np
    associate(s=>src(p))
      call candidates(s,inside)
      inside((p-1)*nv+1:p*nv)=.true.
      ids=pack(all_ids,inside)
      self=(ids-1)/nv+1==p
      m=size(ids,kind=int64)
      txc(:,:m)=tx(:,ids)
      nrow=3*int(m)
      allocate(a(nrow,3*nv))

      ! Source and target positions are also the outward normals on the unit sphere.
      call system_clock(start)
      call rrq16_apply_r64(kernel,m,txc(:,:m),self,s%x,s%x,s%sw,s%du,s%dv,3,3,ref,wa,timeinfo,info, &
           sigma=s%sigma,pot=val(:,:m),tnx=txc(:,:m),r_vert=s%vertex,sxbd=s%edge,sxbd_deriv=s%tangent)
      call system_clock(finish)
      if (info/=0) error stop 'RRQ16 apply failed'
      ta=ta+finish-start
      pot(:,ids)=pot(:,ids)+val(:,:m)

      call system_clock(start)
      call rrq16_matrix_r64(kernel,m,txc(:,:m),self,s%x,s%x,s%sw,s%du,s%dv,3,3,ref,wm,timeinfo,info, &
           A=a,tnx=txc(:,:m),r_vert=s%vertex,sxbd=s%edge,sxbd_deriv=s%tangent)
      call system_clock(finish)
      if (info/=0) error stop 'RRQ16 matrix assembly failed'
      tm=tm+finish-start
      call dgemv('N',nrow,3*nv,1._dp,a,nrow,s%sigma,1,0._dp,val,1)
      product(:,ids)=product(:,ids)+val(:,:m)
      deallocate(a)

      ids=pack(all_ids,.not.inside)
      m=size(ids,kind=int64)
      txc(:,:m)=tx(:,ids)
      select case(kernel)
      case(RRQ16_STO3DDLP)
        call lp16_sto3ddlp_direct_r64(m,txc(:,:m),int(nv,int64),s%x,s%x,s%sw,s%sigma,val(:,:m))
      case(RRQ16_STO3DSLP)
        call lp16_sto3dslp_direct_r64(m,txc(:,:m),int(nv,int64),s%x,s%sw,s%sigma,val(:,:m))
      case(RRQ16_STO3DSLPN)
        call lp16_sto3dslpn_direct_r64(m,txc(:,:m),txc(:,:m),int(nv,int64),s%x,s%sw,s%sigma,val(:,:m))
      case(RRQ16_STO3DDLPN)
        call lp16_sto3ddlpn_direct_r64(m,txc(:,:m),txc(:,:m),int(nv,int64),s%x,s%x,s%sw,s%sigma,val(:,:m))
      end select
      far(:,ids)=far(:,ids)+val(:,:m)
    end associate
    call system_clock(finish)
    if (finish-shown>=rate.or.p==np) then
      write(output_unit,'(2a,i4,a,i0)',advance='no') achar(13),'Patches ',p,' / ',np
      flush(output_unit)
      shown=finish
    end if
  end do
  print *
  pot=pot+far
  product=product+far
  if (.not.all(ieee_is_finite(abs(pot))).or..not.all(ieee_is_finite(abs(product)))) error stop 'Nonfinite field'
  err=[maxval(abs(pot-exact)),maxval(abs(product-exact)),maxval(abs(pot-product))]
  print '(a,2f11.4)', 'Local apply and assembly (s) ', real([ta,tm],dp)/rate
  print '(a,2i11)', 'Local points/s/core         ', nint(real(nt,dp)*rate/[ta,tm])
  print '(a,3es13.5)', 'Max absolute error, apply / matrix / difference ', err
  if (any(err(:2)>tol).or.err(3)>agreement) error stop 'Stokes sphere error above tolerance'

contains

  subroutine map_panel(v,s)
    real(dp), intent(in) :: v(3,3)
    type(panel), intent(out) :: s
    real(dp) :: a(3), b(3), y(3), dy(3), r
    integer :: j, e, prev
    a=v(:,2)-v(:,1)
    b=v(:,3)-v(:,1)
    do j=1,nv
      y=v(:,1)+ref%uv(1,j)*a+ref%uv(2,j)*b
      r=norm2(y)
      s%x(:,j)=y/r
      s%du(:,j)=(a-s%x(:,j)*dot_product(s%x(:,j),a))/r
      s%dv(:,j)=(b-s%x(:,j)*dot_product(s%x(:,j),b))/r
      s%sw(j)=ref%vr_w(j)*(2._dp/grid)**2/r**3
    end do
    do e=1,3
      s%vertex(:,e)=v(:,e)/norm2(v(:,e))
      prev=mod(e+1,3)+1
      dy=(v(:,e)-v(:,prev))/2
      do j=1,gl
        y=v(:,prev)+(1+ref%tgl(j))*dy
        r=norm2(y)
        s%edge(:,j,e)=y/r
        s%tangent(:,j,e)=(dy-s%edge(:,j,e)*dot_product(s%edge(:,j,e),dy))/r
      end do
    end do
  end subroutine

  subroutine candidates(s,mask)
    type(panel), intent(in) :: s
    logical, intent(out) :: mask(nt)
    integer, parameter :: n1=171
    real(dp) :: x(3,n1), normal(3,n1), w(n1), c(3,1), rad(1), center(3), r2, d(3)
    integer :: j, status
    call pg16_upsample_r64(s%x,s%du,s%dv,ref%mid_p(:n1,:),ref%mid_w(:n1),x,normal,w,status)
    if (status/=0) error stop 'L1 geometry failed'
    call pg16_bounds_r64(x,w,[0,n1],[int(ref%types(1))],c,rad,status)
    if (status/=0) error stop 'L1 bounds failed'
    call pg16_candidate_r64(s%x,w,center,r2,status,c(:,1),rad(1))
    if (status/=0) error stop 'Candidate sphere failed'
    do j=1,nt
      d=tx(:,j)-center
      mask(j)=dot_product(d,d)<r2
    end do
  end subroutine

  subroutine density_and_exact(x,sigma,value)
    real(dp), intent(in) :: x(3)
    real(dp), intent(out) :: sigma(3), value(3)
    integer, parameter :: degree=8
    real(dp), parameter :: e(3)=[1._dp,2._dp,3._dp]/sqrt(14._dp)
    real(dp), parameter :: coeff(0:degree)=[1._dp,.7_dp,-.6_dp,.5_dp,-.45_dp,.4_dp,-.35_dp,.3_dp,-.25_dp]
    real(dp) :: z, pol(0:degree+1), deriv(0:degree+1), zonal(0:degree+1)
    real(dp) :: tangent(3), rot(3), grad(3), tor(3), s(3), st(3), grad_s(3), grad_zs(3)
    integer :: l

    z=dot_product(e,x)
    tangent=e-z*x
    rot=.8_dp*[x(2)*e(3)-x(3)*e(2),x(3)*e(1)-x(1)*e(3),x(1)*e(2)-x(2)*e(1)]
    pol(0)=1
    pol(1)=z
    deriv(0)=0
    deriv(1)=1
    do l=1,degree
      pol(l+1)=((2*l+1)*z*pol(l)-l*pol(l-1))/(l+1)
      deriv(l+1)=deriv(l-1)+(2*l+1)*pol(l)
    end do

    sigma=0
    value=0
    if (kernel==RRQ16_STO3DDLPN) then
      ! Interior harmonic gradients and toroidal modes have known DLP tractions.
      do l=1,degree
        grad=l*pol(l)*x+deriv(l)*tangent
        tor=deriv(l)*rot
        sigma=sigma+coeff(l)*(grad+tor)
        value=value-coeff(l)*(2*(l-1)*(2*l*l+1)*grad/((2*l-1)*(2*l+1))+(l-1)*(l+2)*tor/(2*l+1))
      end do
      return
    end if

    ! Expand z times the zonal density in Legendre polynomials.
    zonal=0
    do l=0,degree
      zonal(l+1)=zonal(l+1)+coeff(l)*(l+1)/(2*l+1)
      if (l>0) zonal(l-1)=zonal(l-1)+coeff(l)*l/(2*l+1)
    end do
    s=0
    st=0
    grad_s=0
    grad_zs=0
    do l=0,degree
      sigma=sigma+coeff(l)*(pol(l)*e+deriv(l)*rot)
      s=s+coeff(l)*pol(l)*e/(2*l+1)
      st=st+coeff(l)*deriv(l)*rot/(2*l+1)
      grad_s=grad_s+coeff(l)*(l*pol(l)*x+deriv(l)*tangent)/(2*l+1)
    end do
    do l=0,degree+1
      grad_zs=grad_zs+zonal(l)*(l*pol(l)*x+deriv(l)*tangent)/(2*l+1)
    end do
    value=(s+grad_zs-z*grad_s)/2+st
    ! On the unit sphere the mean SLP traction equals the mean DLP velocity.
    if (kernel/=RRQ16_STO3DSLP) value=1.5_dp*(s+st)-3*value
  end subroutine
end program sto3d
