! Separate archive member so callers using only LU keep their BLAS-only link.
module lp16_vr16_reference_mod
  use, intrinsic :: iso_fortran_env, only: real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_fma
  use qa16_lap3d_mod, only: qa16_lap3ddlp_build_matrix_r64
  implicit none
  private
  public :: lp16_vr16_reference_r64

contains

  ! Once per simplex rule, before the panel loop, for fit_method=2 only.
  ! Input (u,v) uses vertices (0,0), (1,0), (0,1) in the order of r_vert.
  ! Return the equilateral nodes, flat trace inverse, differentiation
  ! matrices and an orthonormal basis for the quadratic geometry fit.
  subroutine lp16_vr16_reference_r64(uv,refxy,zref_inv,dxi,deta,poly2,info)
    integer,parameter :: n=136, dp=real64
    real(dp),intent(in) :: uv(2,n)
    real(dp),intent(out) :: refxy(2,n),zref_inv(n,n),dxi(n,n),deta(n,n),poly2(n,6)
    integer,intent(out) :: info
    real(dp),parameter :: dt=1.e-25_dp
    complex(dp),parameter :: dz=cmplx(0._dp,dt,dp)
    complex(dp) :: u,v
    real(dp),allocatable :: vt(:,:),duv(:,:,:),flat(:,:),corr(:,:)
    real(dp) :: xyz(3,n),h,b,t,lo,hi,w
    integer :: piv(n),i,j,k

    info=-1
    if(.not.all(ieee_is_finite(uv)).or.any(uv(2,:)>=1._dp))return
    allocate(vt(n,n),duv(n,n,2),flat(4*n,4*n),corr(n,n))
    refxy(1,:)=1-1.5_dp*(uv(1,:)+uv(2,:))
    refxy(2,:)=sqrt(3._dp)*0.5_dp*(uv(1,:)-uv(2,:))
    do i=1,n
      u=uv(1,i)
      v=uv(2,i)
      vt(:,i)=real(values(u,v),dp)
      duv(:,i,1)=aimag(values(u+dz,v))/dt
      duv(:,i,2)=aimag(values(u,v+dz))/dt
    end do
    ! Solve once with all derivative right-hand sides, then change coordinates.
    call dgesv(n,2*n,vt,n,piv,duv,n,info)
    if(info/=0)return
    dxi=-transpose(duv(:,:,1)+duv(:,:,2))/3
    deta=transpose(duv(:,:,1)-duv(:,:,2))/sqrt(3._dp)
    poly2(:,1)=1
    poly2(:,2:3)=transpose(uv)
    poly2(:,4)=uv(1,:)**2
    poly2(:,5)=uv(1,:)*uv(2,:)
    poly2(:,6)=uv(2,:)**2
    do j=1,6
      do i=1,j-1
        poly2(:,j)=poly2(:,j)-dot_product(poly2(:,i),poly2(:,j))*poly2(:,i)
      end do
      h=norm2(poly2(:,j))
      if(.not.(h>0))then
        info=-1
        return
      end if
      poly2(:,j)=poly2(:,j)/h
    end do

    ! Q_ref = k Z_ref. Refine the inverse with a compensated residual.
    xyz(1:2,:)=refxy
    xyz(3,:)=0
    call qa16_lap3ddlp_build_matrix_r64(xyz,flat)
    vt=flat(3*n+1:,:n)
    zref_inv=0
    do i=1,n
      zref_inv(i,i)=1
    end do
    call dgesv(n,n,vt,n,piv,zref_inv,n,info)
    if(info/=0)return
    do j=1,n
      do i=1,n
        hi=merge(1._dp,0._dp,i==j)
        lo=0
        do k=1,n
          b=-flat(3*n+i,k)
          h=b*zref_inv(k,j)
          w=hi+h
          t=w-hi
          lo=lo+(((hi-(w-t))+(h-t))+ieee_fma(b,zref_inv(k,j),-h))
          hi=w
        end do
        corr(i,j)=hi+lo
      end do
    end do
    call dgetrs('N',n,n,vt,n,piv,corr,n,info)
    if(info==0)zref_inv=zref_inv+corr
  contains
    ! Jacobi P_j^(alpha,0). The complex argument is used for differentiation
    ! only when constructing the two reference differentiation tables.
    pure function jacobi(j,alpha,x) result(value)
      integer,intent(in) :: j,alpha
      complex(dp),intent(in) :: x
      complex(dp) :: value,prior,tmp
      integer :: k,b
      value=1
      if(j==0)return
      prior=value
      value=(alpha+(alpha+2)*x)/2
      do k=2,j
        b=2*k+alpha
        tmp=((b-1)*(b*(b-2)*x+alpha*alpha)*value-2*(k+alpha-1)*(k-1)*b*prior)/(2*k*(k+alpha)*(b-2))
        prior=value
        value=tmp
      end do
    end function

    pure function values(u,v) result(phi)
      complex(dp),intent(in) :: u,v
      complex(dp) :: phi(n),p(0:15)
      integer :: i,l,k
      do i=0,15
        p(i)=(1-v)**i*jacobi(i,0,2*u/(1-v)-1)
      end do
      k=0
      do l=0,15
        do i=0,l
          k=k+1
          phi(k)=sqrt(real(2*(2*i+1)*(l+1),dp))*p(i)*jacobi(l-i,2*i+1,2*v-1)
        end do
      end do
    end function
  end subroutine
end module
