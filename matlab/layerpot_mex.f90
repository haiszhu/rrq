! What MATLAB calls: the steps of src/layerpot.f90, with no mathematics of its own. ref is an address in MATLAB. A size
! written as 1 or * is one that ref has: only the rank counts here.
subroutine lp_direct_r64_mex(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,nout,pot,info,tnx)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use patchgeom, only: pg_tables
  use layerpot, only: lp_direct_r64, lp_work
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,n,nin,nout,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,m),x(3,n,npatches),nx(3,n,npatches),w(n,npatches),rho(nin,n,npatches),tnx(3,m)
  real(r64), intent(inout) :: pot(nout,m)
  integer, intent(out) :: info
  type(pg_tables), pointer :: tables
  type(lp_work), save :: work
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call lp_direct_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,work,nout,pot,info,tnx)
end subroutine

subroutine lp_paired_matrix_r64_mex(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,nout,far,info, &
      tnx)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use patchgeom, only: pg_tables
  use layerpot, only: lp_paired_matrix_r64, lp_work
  implicit none
  integer(int64), intent(in) :: ref                          ! address
  integer, intent(in) :: ikernel,device,npatches,n,nin,nout,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,m),x(3,n,npatches),nx(3,n,npatches),w(n,npatches),tnx(3,m)
  real(r64), intent(inout) :: far(1,*)
  integer, intent(out) :: info
  type(pg_tables), pointer :: tables
  type(lp_work), save :: work
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call lp_paired_matrix_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,work,nout,far,info,tnx)
end subroutine
