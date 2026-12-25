! rrq16_mex.f90 for RRQ8. The Laplace apply of rrq8_mod and the far sums.
module rrq8_mex_state
  use iso_fortran_env, only: real64, int64
  use rrq8_mod, only: rrq8_reference, rrq8_workspace
  implicit none
  type(rrq8_reference) :: ref
  type(rrq8_workspace) :: work_apply
  logical :: ready=.false.
end module

subroutine rrq8_apply_r64(ikernel,nin,nout,m,tx,self,sx,snx,sw,rts,rps,sigma,r_vert,sxbd,sxbd_deriv,pot,info)
  use rrq8_mex_state
  use rrq8_mod, only: apply => rrq8_apply_r64
  implicit none
  integer(int64), intent(in) :: m
  integer, intent(in) :: ikernel,nin,nout,self(m)
  real(real64), intent(in) :: tx(3,m),sx(3,36),snx(3,36),sw(36),rts(3,36),rps(3,36),sigma(nin,36)
  real(real64), intent(in) :: r_vert(3,3),sxbd(3,8,3),sxbd_deriv(3,8,3)
  real(real64), intent(out) :: pot(nout,m)
  integer, intent(out) :: info
  real(real64) :: timeinfo(10)

  info=-1
  if (.not.ready) return
  timeinfo=0
  call apply(ikernel,m,tx,self/=0,sx,snx,sw,rts,rps,nin,nout,ref,work_apply,timeinfo,info, &
       sigma=sigma,pot=pot,r_vert=r_vert,sxbd=sxbd,sxbd_deriv=sxbd_deriv)
end subroutine

subroutine rrq8_reference_r64(margin,uv,weight,tgl,info)
  use rrq8_mex_state
  use rrq8_mod, only: init => rrq8_reference_r64
  implicit none
  real(real64), intent(in) :: margin
  real(real64), intent(out) :: uv(2,36),weight(36),tgl(8)
  integer, intent(out) :: info

  info=0
  if (.not.ready) call init(ref,info)
  if (info/=0) return
  ready=.true.
  ref%margin=margin
  uv=ref%uv
  weight=ref%vr_w
  tgl=ref%tgl
end subroutine

subroutine lp8_lap3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud) bind(C,name='lp8_lap3ddlp_direct_r64_')
  use iso_fortran_env, only: real64, int64
  use lp_lap3d_mod, only: f => lp8_lap3ddlp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: ud(m)

  call f(m,tx,n,sx,snx,sw,sigma,ud)
end subroutine

subroutine lp8_lap3dslp_direct_r64(m,tx,n,sx,sw,sigma,us) bind(C,name='lp8_lap3dslp_direct_r64_')
  use iso_fortran_env, only: real64, int64
  use lp_lap3d_mod, only: f => lp8_lap3dslp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: us(m)

  call f(m,tx,n,sx,sw,sigma,us)
end subroutine
