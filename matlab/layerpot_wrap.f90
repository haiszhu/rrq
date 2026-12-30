subroutine lp_direct_r64_wrap(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,nout,pot,info,tnx, &
      nptr,ptr,ids,pack)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use patchgeom, only: pg_tables
  use layerpot, only: lp_direct_r64, lp_work
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,n,nin,nout,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,m),x(3,n,npatches),nx(3,n,npatches),w(n,npatches),rho(nin,n,npatches),tnx(3,m)
  real(r64), intent(inout) :: pot(nout,m)
  integer, intent(out) :: info
  integer, intent(in) :: nptr
  integer(int64), intent(in) :: ptr(nptr,npatches),ids(*)
  real(r64), intent(in) :: pack(8,*)
  type(pg_tables), pointer :: tables
  type(lp_work), save :: work
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  if(nptr>0)then
    info=-1
    if(nptr/=tables%nptr(ikernel).or.device/=0)return
    call lp_direct_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,work,nout,pot,info,tnx, &
        ptr,ids,pack)
  else
    call lp_direct_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,work,nout,pot,info,tnx)
  end if
end subroutine

subroutine lp_paired_matrix_r64_wrap(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,nout,far,info, &
      tnx,nptr,ptr,ids,pack)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use patchgeom, only: pg_tables
  use layerpot, only: lp_paired_matrix_r64, lp_work
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,n,nin,nout,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,m),x(3,n,npatches),nx(3,n,npatches),w(n,npatches),tnx(3,m)
  real(r64), intent(inout) :: far(1,*)
  integer, intent(out) :: info
  integer, intent(in) :: nptr
  integer(int64), intent(in) :: ptr(nptr,npatches),ids(*)
  real(r64), intent(in) :: pack(8,*)
  type(pg_tables), pointer :: tables
  type(lp_work), save :: work
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  if(nptr>0)then
    info=-1
    if(nptr/=tables%nptr(ikernel).or.device/=0)return
    call lp_paired_matrix_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,work,nout,far,info,tnx, &
        ptr,ids,pack)
  else
    call lp_paired_matrix_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,work,nout,far,info,tnx)
  end if
end subroutine

subroutine lp_lap3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud)
  use iso_fortran_env, only: real64, int64
  use lp_lap3d_mod, only: f => lp_lap3ddlp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(n)
  real(real64), intent(out) :: ud(m)

  call f(m,tx,n,sx,snx,sw,sigma,ud)
end subroutine

subroutine lp_helm3ddlp_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,ud)
  use iso_fortran_env, only: real64, int64
  use lp_helm3d_mod, only: f => lp_helm3ddlp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
  complex(real64), intent(in) :: zk,sigma(n)
  complex(real64), intent(out) :: ud(m)

  call f(m,tx,n,sx,snx,sw,zk,sigma,ud)
end subroutine

subroutine lp_sto3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud)
  use iso_fortran_env, only: real64, int64
  use lp_sto3d_mod, only: f => lp_sto3ddlp_direct_r64
  implicit none
  integer(int64), intent(in) :: m,n
  real(real64), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n),sigma(3,n)
  real(real64), intent(out) :: ud(3,m)

  call f(m,tx,n,sx,snx,sw,sigma,ud)
end subroutine
