module rrq16_mex_state
  use iso_fortran_env, only: real64, int64
  use rrq16_mod, only: rrq16_reference, rrq16_workspace
  implicit none
  type(rrq16_reference) :: ref
  type(rrq16_workspace) :: work_apply, work_matrix
  logical :: ready=.false.
end module

subroutine rrq16_apply_r64(ikernel,nin,nout,m,tx,self,sx,snx,sw,rts,rps,sigma,r_vert,sxbd,sxbd_deriv,pot,info)
  use rrq16_mex_state
  use rrq16_mod, only: apply => rrq16_apply_r64
  implicit none
  integer(int64), intent(in) :: m
  integer, intent(in) :: ikernel,nin,nout,self(m)
  real(real64), intent(in) :: tx(3,m),sx(3,136),snx(3,136),sw(136),rts(3,136),rps(3,136),sigma(nin,136)
  real(real64), intent(in) :: r_vert(3,3),sxbd(3,16,3),sxbd_deriv(3,16,3)
  real(real64), intent(out) :: pot(nout,m)
  integer, intent(out) :: info
  real(real64) :: timeinfo(10)

  info=-1
  if (.not.ready) return
  timeinfo=0
  call apply(ikernel,m,tx,self/=0,sx,snx,sw,rts,rps,nin,nout,ref,work_apply,timeinfo,info, &
       sigma=sigma,pot=pot,r_vert=r_vert,sxbd=sxbd,sxbd_deriv=sxbd_deriv)
end subroutine

subroutine rrq16_matrix_r64(ikernel,nin,nout,m,tx,self,sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,A,info)
  use rrq16_mex_state
  use rrq16_mod, only: matrix => rrq16_matrix_r64
  implicit none
  integer(int64), intent(in) :: m
  integer, intent(in) :: ikernel,nin,nout,self(m)
  real(real64), intent(in) :: tx(3,m),sx(3,136),snx(3,136),sw(136),rts(3,136),rps(3,136)
  real(real64), intent(in) :: r_vert(3,3),sxbd(3,16,3),sxbd_deriv(3,16,3)
  real(real64), intent(out) :: A(nout*m,nin*136)
  integer, intent(out) :: info
  real(real64) :: timeinfo(10)

  info=-1
  if (.not.ready) return
  timeinfo=0
  call matrix(ikernel,m,tx,self/=0,sx,snx,sw,rts,rps,nin,nout,ref,work_matrix,timeinfo,info, &
       A=A,r_vert=r_vert,sxbd=sxbd,sxbd_deriv=sxbd_deriv)
end subroutine

subroutine rrq16_traction_apply_r64(ikernel,m,tx,tnx,self,sx,snx,sw,rts,rps,sigma,r_vert,sxbd,sxbd_deriv,pot,info)
  use rrq16_mex_state
  use rrq16_mod, only: apply => rrq16_apply_r64
  implicit none
  integer(int64), intent(in) :: m
  integer, intent(in) :: ikernel,self(m)
  real(real64), intent(in) :: tx(3,m),tnx(3,m),sx(3,136),snx(3,136),sw(136),rts(3,136),rps(3,136),sigma(3,136)
  real(real64), intent(in) :: r_vert(3,3),sxbd(3,16,3),sxbd_deriv(3,16,3)
  real(real64), intent(out) :: pot(3,m)
  integer, intent(out) :: info
  real(real64) :: timeinfo(10)

  info=-1
  if (.not.ready) return
  timeinfo=0
  call apply(ikernel,m,tx,self/=0,sx,snx,sw,rts,rps,3,3,ref,work_apply,timeinfo,info, &
       sigma=sigma,pot=pot,tnx=tnx,r_vert=r_vert,sxbd=sxbd,sxbd_deriv=sxbd_deriv)
end subroutine

subroutine rrq16_traction_matrix_r64(ikernel,m,tx,tnx,self,sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,A,info)
  use rrq16_mex_state
  use rrq16_mod, only: matrix => rrq16_matrix_r64
  implicit none
  integer(int64), intent(in) :: m
  integer, intent(in) :: ikernel,self(m)
  real(real64), intent(in) :: tx(3,m),tnx(3,m),sx(3,136),snx(3,136),sw(136),rts(3,136),rps(3,136)
  real(real64), intent(in) :: r_vert(3,3),sxbd(3,16,3),sxbd_deriv(3,16,3)
  real(real64), intent(out) :: A(3*m,408)
  integer, intent(out) :: info
  real(real64) :: timeinfo(10)

  info=-1
  if (.not.ready) return
  timeinfo=0
  call matrix(ikernel,m,tx,self/=0,sx,snx,sw,rts,rps,3,3,ref,work_matrix,timeinfo,info, &
       A=A,tnx=tnx,r_vert=r_vert,sxbd=sxbd,sxbd_deriv=sxbd_deriv)
end subroutine

subroutine rrq16_helm_apply_r64(ikernel,nout,m,zk,tx,self,sx,snx,sw,rts,rps,sigma,r_vert,sxbd,sxbd_deriv,pot,info)
  use rrq16_mex_state
  use rrq16_mod, only: apply => rrq16_apply_r64
  implicit none
  integer(int64), intent(in) :: m
  integer, intent(in) :: ikernel,nout,self(m)
  real(real64), intent(in) :: tx(3,m),sx(3,136),snx(3,136),sw(136),rts(3,136),rps(3,136)
  real(real64), intent(in) :: r_vert(3,3),sxbd(3,16,3),sxbd_deriv(3,16,3)
  complex(real64), intent(in) :: zk,sigma(1,136)
  complex(real64), intent(out) :: pot(nout,m)
  integer, intent(out) :: info
  real(real64) :: timeinfo(10)

  info=-1
  if (.not.ready) return
  timeinfo=0
  call apply(ikernel,m,tx,self/=0,sx,snx,sw,rts,rps,1,nout,ref,work_apply,timeinfo,info, &
       zpars=[zk],zsigma=sigma,zpot=pot,r_vert=r_vert,sxbd=sxbd,sxbd_deriv=sxbd_deriv)
end subroutine

subroutine rrq16_helm_matrix_r64(ikernel,nout,m,zk,tx,self,sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,A,info)
  use rrq16_mex_state
  use rrq16_mod, only: matrix => rrq16_matrix_r64
  implicit none
  integer(int64), intent(in) :: m
  integer, intent(in) :: ikernel,nout,self(m)
  real(real64), intent(in) :: tx(3,m),sx(3,136),snx(3,136),sw(136),rts(3,136),rps(3,136)
  real(real64), intent(in) :: r_vert(3,3),sxbd(3,16,3),sxbd_deriv(3,16,3)
  complex(real64), intent(in) :: zk
  complex(real64), intent(out) :: A(nout*m,136)
  integer, intent(out) :: info
  real(real64) :: timeinfo(10)

  info=-1
  if (.not.ready) return
  timeinfo=0
  call matrix(ikernel,m,tx,self/=0,sx,snx,sw,rts,rps,1,nout,ref,work_matrix,timeinfo,info, &
       zpars=[zk],zA=A,r_vert=r_vert,sxbd=sxbd,sxbd_deriv=sxbd_deriv)
end subroutine

subroutine rrq16_reference_r64(uv,weight,tgl,info)
  use rrq16_mex_state
  use rrq16_mod, only: init => rrq16_reference_r64
  implicit none
  real(real64), intent(out) :: uv(2,136),weight(136),tgl(16)
  integer, intent(out) :: info

  info=0
  if (.not.ready) call init(ref,info)
  if (info/=0) return
  ready=.true.
  uv=ref%uv
  weight=ref%vr_w
  tgl=ref%tgl
end subroutine

subroutine rrq16_candidate_r64(ikernel,sx,rts,rps,center,r2,info)
  use rrq16_mex_state
  use rrq16_mod, only: RRQ16_LAP3DDLPN, RRQ16_LAP3DDLPNN, RRQ16_HELM3DDLPN
  use patchgeom16, only: pg16_bounds_r64, pg16_candidate_r64
  implicit none
  integer, intent(in) :: ikernel
  real(real64), intent(in) :: sx(3,136),rts(3,136),rps(3,136)
  real(real64), intent(out) :: center(3),r2
  integer, intent(out) :: info
  integer, parameter :: n1=171
  real(real64) :: src(136,9),geo(n1,9),x(3,n1),w(n1),c(3,1),rad(1),u(3),v(3)
  integer :: j
  external :: dgemm

  info=-1
  if (.not.ready) return
  do j=1,136
    src(j,1:3)=sx(:,j)-sx(:,1)
    src(j,4:6)=rts(:,j)
    src(j,7:9)=rps(:,j)
  end do
  call dgemm('N','N',n1,9,136,1._real64,ref%mid_p,size(ref%mid_p,1),src,136,0._real64,geo,n1)
  do j=1,n1
    x(:,j)=sx(:,1)+geo(j,1:3)
    u=geo(j,4:6)
    v=geo(j,7:9)
    w(j)=ref%mid_w(j)*norm2([u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)])
  end do
  call pg16_bounds_r64(x,w,[0,n1],[int(ref%types(1))],c,rad,info)
  if (info/=0) return
  call pg16_candidate_r64(sx,w,center,r2,info,c(:,1),rad(1))
  if (info/=0) return
  if (ikernel==RRQ16_LAP3DDLPN .or. ikernel==RRQ16_LAP3DDLPNN .or. ikernel==RRQ16_HELM3DDLPN) &
      r2=max(r2,2.00_real64**2*sum(w))
end subroutine

subroutine lp16_lap3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud)
  use iso_fortran_env, only: real64, int64
  use lp16_lap3d_mod, only: f => lp16_lap3ddlp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: ud(m)

  call f(m,tx,n,sx,snx,sw,sigma,ud)
end subroutine

subroutine lp16_helm3ddlp_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,ud)
  use iso_fortran_env, only: real64, int64
  use lp16_helm3d_mod, only: f => lp16_helm3ddlp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
  complex(real64), intent(in) :: zk,sigma(n)
  complex(real64), intent(out) :: ud(m)

  call f(m,tx,n,sx,snx,sw,zk,sigma,ud)
end subroutine

subroutine lp16_sto3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud)
  use iso_fortran_env, only: real64, int64
  use lp16_sto3d_mod, only: f => lp16_sto3ddlp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(3,n)
  real(real64), intent(out) :: ud(3,m)

  call f(m,tx,n,sx,snx,sw,sigma,ud)
end subroutine

subroutine lp16_sto3dslp_direct_r64(m,tx,n,sx,sw,sigma,us)
  use iso_fortran_env, only: real64, int64
  use lp16_sto3d_mod, only: f => lp16_sto3dslp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(3,n)
  real(real64), intent(out) :: us(3,m)

  call f(m,tx,n,sx,sw,sigma,us)
end subroutine

subroutine lp16_sto3dslpn_direct_r64(m,tx,tnx,n,sx,sw,sigma,usn)
  use iso_fortran_env, only: real64, int64
  use lp16_sto3d_mod, only: f => lp16_sto3dslpn_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n),sigma(3,n)
  real(real64), intent(out) :: usn(3,m)

  call f(m,tx,tnx,n,sx,sw,sigma,usn)
end subroutine

subroutine lp16_sto3ddlpn_direct_r64(m,tx,tnx,n,sx,snx,sw,sigma,udn)
  use iso_fortran_env, only: real64, int64
  use lp16_sto3d_mod, only: f => lp16_sto3ddlpn_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),tnx(3,m),sx(3,n),snx(3,n),sw(n),sigma(3,n)
  real(real64), intent(out) :: udn(3,m)

  call f(m,tx,tnx,n,sx,snx,sw,sigma,udn)
end subroutine

subroutine lp16_lap3dslp_direct_r64(m,tx,n,sx,sw,sigma,us)
  use iso_fortran_env, only: real64, int64
  use lp16_lap3d_mod, only: f => lp16_lap3dslp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: us(m)

  call f(m,tx,n,sx,sw,sigma,us)
end subroutine

subroutine lp16_helm3dslp_direct_r64(m,tx,n,sx,sw,zk,sigma,us)
  use iso_fortran_env, only: real64, int64
  use lp16_helm3d_mod, only: f => lp16_helm3dslp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),sw(n)
  complex(real64), intent(in) :: zk,sigma(n)
  complex(real64), intent(out) :: us(m)

  call f(m,tx,n,sx,sw,zk,sigma,us)
end subroutine

subroutine lp16_lap3dslpn_direct_r64(m,tx,n,sx,sw,sigma,gs)
  use iso_fortran_env, only: real64, int64
  use lp16_lap3d_mod, only: f => lp16_lap3dslpn_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: gs(3,m)

  call f(m,tx,n,sx,sw,sigma,gs)
end subroutine

subroutine lp16_helm3dslpn_direct_r64(m,tx,n,sx,sw,zk,sigma,gs)
  use iso_fortran_env, only: real64, int64
  use lp16_helm3d_mod, only: f => lp16_helm3dslpn_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),sw(n)
  complex(real64), intent(in) :: zk,sigma(n)
  complex(real64), intent(out) :: gs(3,m)

  call f(m,tx,n,sx,sw,zk,sigma,gs)
end subroutine

subroutine lp16_lap3ddlpn_direct_r64(m,tx,n,sx,snx,sw,sigma,gd)
  use iso_fortran_env, only: real64, int64
  use lp16_lap3d_mod, only: f => lp16_lap3ddlpn_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: gd(3,m)

  call f(m,tx,n,sx,snx,sw,sigma,gd)
end subroutine

subroutine lp16_helm3ddlpn_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,gd)
  use iso_fortran_env, only: real64, int64
  use lp16_helm3d_mod, only: f => lp16_helm3ddlpn_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
  complex(real64), intent(in) :: zk,sigma(n)
  complex(real64), intent(out) :: gd(3,m)

  call f(m,tx,n,sx,snx,sw,zk,sigma,gd)
end subroutine

subroutine lp16_lap3ddlpnn_direct_r64(m,tx,n,sx,snx,sw,sigma,hd)
  use iso_fortran_env, only: real64, int64
  use lp16_lap3d_mod, only: f => lp16_lap3ddlpnn_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: hd(6,m)

  call f(m,tx,n,sx,snx,sw,sigma,hd)
end subroutine
