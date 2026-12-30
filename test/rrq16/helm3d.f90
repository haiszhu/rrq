! Unit sphere, VR16, analytic GL16 edges. Run with make -f Makefile.rrq16 helm3ddlp.
program helm3d
  use iso_fortran_env, only: dp => real64, qp => real128, int64, output_unit
  use ieee_arithmetic, only: ieee_is_finite
  use rrq_mod, only: rrq_tables, rrq_work, rrq_reference_r64, rrq_apply_r64, rrq_matrix_r64
  use rrq16_mod, only: &
       RRQ16_HELM3DDLP, RRQ16_HELM3DSLP, RRQ16_HELM3DSLPN, RRQ16_HELM3DDLPN
  use patchgeom, only: pg_upsample_r64, pg_bounds_r64, pg_candidate_r64
  use lp_helm3d_mod, only: lp_helm3ddlp_direct_r64, lp_helm3dslp_direct_r64, &
       lp_helm3dslpn_direct_r64, lp_helm3ddlpn_direct_r64
  implicit none
  integer, parameter :: grid=8, nv=136, gl=16, np=12*grid**2, nt=nv*np
  complex(dp), parameter :: zk=(2._dp,3._dp), one=(1._dp,0._dp), zero=(0._dp,0._dp)
  type panel
    real(dp) :: x(3,nv), du(3,nv), dv(3,nv), sw(nv)
    real(dp) :: vertex(3,3), edge(3,gl,3), tangent(3,gl,3)
    complex(dp) :: sigma(1,nv)
  end type
  type(panel), allocatable :: src(:)
  type(rrq_tables) :: ref
  type(rrq_work) :: wa, wm
  character(32) :: op
  integer :: kernel, nout, info, face, side, i, j, k, p, q, first, nrow
  integer(int64) :: m, start, finish, rate, shown, ta, tm
  integer :: all_ids(nt)
  integer, allocatable :: ids(:)
  logical :: inside(nt)
  logical, allocatable :: self(:)
  real(dp) :: tx(3,nt), chart(3,3), tol, err(3)
  real(dp), allocatable :: txc(:,:)
  complex(dp), allocatable :: exact(:,:), pot(:,:), product(:,:), far(:,:), val(:,:), a(:,:)
  complex(dp) :: sl(0:8), dl(0:8), dn(0:8)
  real(dp), allocatable :: values(:,:), rows(:,:)
  real(dp) :: density(2,nv)
  external :: zgemv

  call get_command_argument(1,op)
  select case(op)
  case('helm3ddlp')
    kernel=RRQ16_HELM3DDLP
    tol=2.e-11_dp
  case('helm3dslp')
    kernel=RRQ16_HELM3DSLP
    tol=1.e-12_dp
  case('helm3dslpn')
    kernel=RRQ16_HELM3DSLPN
    tol=5.e-11_dp
  case('helm3ddlpn')
    kernel=RRQ16_HELM3DDLPN
    tol=3.e-9_dp
  case default
    error stop 'Expected helm3ddlp, helm3dslp, helm3dslpn or helm3ddlpn'
  end select
  nout=merge(3,1,kernel==RRQ16_HELM3DSLPN.or.kernel==RRQ16_HELM3DDLPN)
  print '(a,2f7.2,a,i0,a,i0,a)', trim(op)//'  k (real,imag)',zk,'  VR16 GL16, ',np,' patches, ',nt,' targets'
  call rrq_reference_r64(nv,ref,info)
  if (info/=0) error stop 'RRQ16 reference construction failed'
  allocate(src(np),exact(nout,nt),pot(nout,nt),product(nout,nt),far(nout,nt),val(nout,nt),txc(3,nt))
  call eigenvalues()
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
              call density_and_exact(src(p)%x(:,q),src(p)%sigma(1,q),exact(:,first+q))
            end do
          end do
        end do
      end do
    end do
  end do

  all_ids=[(i,i=1,nt)]
  pot=zero
  product=zero
  far=zero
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
      nrow=nout*int(m)
      allocate(a(nrow,nv),rows(2*nrow,nv),values(2*nout,m))
      density(1,:)=s%sigma(1,:)%re
      density(2,:)=s%sigma(1,:)%im

      ! The unit sphere has outward normal x at every source point x.
      call system_clock(start)
      call rrq_apply_r64(kernel,zk,ref,m,txc(:,:m),self,nv,s%x,s%x,s%sw,s%du,s%dv, &
           s%vertex,gl,s%edge,s%tangent,2,density,wa,2*nout,values,info)
      call system_clock(finish)
      if (info/=0) error stop 'RRQ16 apply failed'
      ta=ta+finish-start
      pot(:,ids)=pot(:,ids)+cmplx(values(1::2,:),values(2::2,:),dp)

      call system_clock(start)
      call rrq_matrix_r64(kernel,zk,ref,m,txc(:,:m),self,nv,s%x,s%x,s%sw,s%du,s%dv, &
           s%vertex,gl,s%edge,s%tangent,2,wm,2*nout,rows,info)
      call system_clock(finish)
      if (info/=0) error stop 'RRQ16 matrix assembly failed'
      tm=tm+finish-start
      a=cmplx(rows(1::2,:),rows(2::2,:),dp)
      call zgemv('N',nrow,nv,one,a,nrow,s%sigma,1,zero,val,1)
      product(:,ids)=product(:,ids)+val(:,:m)
      deallocate(a,rows,values)

      ids=pack(all_ids,.not.inside)
      m=size(ids,kind=int64)
      txc(:,:m)=tx(:,ids)
      select case(kernel)
      case(RRQ16_HELM3DDLP)
        call lp_helm3ddlp_direct_r64(m,txc(:,:m),int(nv,int64),s%x,s%x,s%sw,zk,s%sigma(1,:),val(1,:m))
      case(RRQ16_HELM3DSLP)
        call lp_helm3dslp_direct_r64(m,txc(:,:m),int(nv,int64),s%x,s%sw,zk,s%sigma(1,:),val(1,:m))
      case(RRQ16_HELM3DSLPN)
        call lp_helm3dslpn_direct_r64(m,txc(:,:m),int(nv,int64),s%x,s%sw,zk,s%sigma(1,:),val(:,:m))
      case(RRQ16_HELM3DDLPN)
        call lp_helm3ddlpn_direct_r64(m,txc(:,:m),int(nv,int64),s%x,s%x,s%sw,zk,s%sigma(1,:),val(:,:m))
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
  if (.not.all(err<=tol)) error stop 'Helmholtz sphere error above tolerance'

contains

  subroutine map_panel(v,s)
    real(dp), intent(in) :: v(3,3)
    type(panel), intent(out) :: s
    real(dp) :: a(3), b(3), y(3), dy(3), r
    integer :: j, e, prev
    a=v(:,2)-v(:,1)
    b=v(:,3)-v(:,1)
    do j=1,nv
      y=v(:,1)+ref%pg%uv(1,j)*a+ref%pg%uv(2,j)*b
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
        y=v(:,prev)+(1+ref%linepot%tgl(j))*dy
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
    call pg_upsample_r64(s%x,s%du,s%dv,ref%r16%mid_p(:n1,:),ref%r16%mid_w(:n1),x,normal,w,status)
    if (status/=0) error stop 'L1 geometry failed'
    call pg_bounds_r64(x,w,[0,n1],[int(ref%r16%types(1))],c,rad,status)
    if (status/=0) error stop 'L1 bounds failed'
    call pg_candidate_r64(s%x,w,center,r2,status,c(:,1),rad(1))
    if (status/=0) error stop 'Candidate sphere failed'
    if (kernel==RRQ16_HELM3DDLPN) r2=max(r2,2.00_dp**2*sum(w))
    do j=1,nt
      d=tx(:,j)-center
      mask(j)=dot_product(d,d)<r2
    end do
  end subroutine

  ! Single layer, mean double layer and radial derivative of the double layer.
  subroutine eigenvalues()
    complex(qp) :: z, iz, term, j(0:9), y(0:9), h(0:9), dj, dh
    integer :: l, k
    z=cmplx(zk,kind=qp)
    iz=(0._qp,1._qp)*z
    if (abs(z)==0) then
      do l=0,8
        sl(l)=1._dp/(2*l+1)
        dl(l)=-sl(l)/2
        dn(l)=-l*(l+1)*sl(l)
      end do
      return
    end if
    do l=0,9
      term=1
      do k=1,l
        term=term*z/(2*k+1)
      end do
      j(l)=term
      do k=1,200
        term=-term*z*z/(2*k*(2*l+2*k+1))
        j(l)=j(l)+term
        if (abs(term)<=epsilon(1._qp)*abs(j(l))) exit
      end do
    end do
    y(0)=-cos(z)/z
    y(1)=(y(0)-sin(z))/z
    do l=1,8
      y(l+1)=(2*l+1)*y(l)/z-y(l-1)
    end do
    h=j+(0._qp,1._qp)*y
    do l=0,8
      dj=l*j(l)/z-j(l+1)
      dh=l*h(l)/z-h(l+1)
      sl(l)=cmplx(iz*j(l)*h(l),kind=dp)
      dl(l)=cmplx(iz*z*(dj*h(l)+j(l)*dh)/2,kind=dp)
      dn(l)=cmplx(iz*z*z*dj*dh,kind=dp)
    end do
  end subroutine

  subroutine density_and_exact(x,sigma,value)
    real(dp), intent(in) :: x(3)
    complex(dp), intent(out) :: sigma,value(:)
    real(dp), parameter :: axis(3)=[1,2,3]/sqrt(14._dp)
    real(dp), parameter :: coeff(0:8)=[1._dp,.7_dp,-.6_dp,.5_dp,-.45_dp,.4_dp,-.35_dp,.3_dp,-.25_dp]
    real(dp) :: pol(0:8), deriv(0:8), t, tangent(3)
    integer :: l
    t=dot_product(axis,x)
    tangent=axis-t*x
    pol(0:1)=[1._dp,t]
    deriv(0:1)=[0._dp,1._dp]
    do l=1,7
      pol(l+1)=((2*l+1)*t*pol(l)-l*pol(l-1))/(l+1)
      deriv(l+1)=deriv(l-1)+(2*l+1)*pol(l)
    end do
    pol=coeff*pol
    deriv=coeff*deriv
    sigma=sum(pol)
    select case(kernel)
    case(RRQ16_HELM3DDLP)
      value=sum(dl*pol)
    case(RRQ16_HELM3DSLP)
      value=sum(sl*pol)
    case(RRQ16_HELM3DSLPN)
      value=x*sum(dl*pol)+tangent*sum(sl*deriv)
    case(RRQ16_HELM3DDLPN)
      value=x*sum(dn*pol)+tangent*sum(dl*deriv)
    end select
  end subroutine
end program helm3d
