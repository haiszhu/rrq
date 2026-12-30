subroutine pg_interpolate_r64_wrap(ikernel,ref,device,npatches,nv,sx,snx,rts,rps,nin,sigma,n,x,nx,w,rho,info, &
      nptr,ptr,pack)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use patchgeom, only: pg_tables, pg_interpolate_r64
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,nv,nin,n
  real(r64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),rts(3,nv,npatches),rps(3,nv,npatches), &
      sigma(nin,nv,npatches)
  real(r64), intent(inout) :: x(3,n,npatches),nx(3,n,npatches),w(n,npatches),rho(nin,n,npatches)
  integer, intent(out) :: info
  integer, intent(in) :: nptr
  integer(int64), intent(in) :: ptr(nptr,npatches)
  real(r64), intent(out) :: pack(8,*)
  type(pg_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  if(nptr>0)then
    info=-1
    if(nptr/=tables%nptr(ikernel).or.device/=0)return
    call pg_interpolate_r64(ikernel,tables,device,npatches,nv,sx,snx,rts,rps,nin,sigma,n,x,nx,w,rho,info, &
        ptr,pack)
  else
    call pg_interpolate_r64(ikernel,tables,device,npatches,nv,sx,snx,rts,rps,nin,sigma,n,x,nx,w,rho,info)
  end if
end subroutine

subroutine pg_route_r64_wrap(ikernel,ref,device,npatches,local_start,m,tx,self,hself,nv,sx,rts,rps,r_vert,n,x,w,group, &
      info,tnx,nptr,ptr,ids)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use patchgeom, only: pg_tables, pg_route_r64
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,nv,n
  integer(int64), intent(in) :: m,local_start(npatches+1)
  logical, intent(in) :: self(m),hself(m)
  real(r64), intent(in) :: tx(3,m),sx(3,nv,npatches),rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches), &
      x(3,n,npatches),w(n,npatches),tnx(3,m)
  integer, intent(inout) :: group(m)
  integer, intent(out) :: info
  integer, intent(in) :: nptr
  integer(int64), intent(out) :: ptr(nptr,npatches),ids(*)
  type(pg_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  if(nptr>0)then
    info=-1
    if(nptr/=tables%nptr(ikernel).or.device/=0)return
    call pg_route_r64(ikernel,tables,device,npatches,local_start,m,tx,self,hself,nv,sx,rts,rps,r_vert,n,x,w,group, &
        info,tnx,ptr,ids)
  else
    call pg_route_r64(ikernel,tables,device,npatches,local_start,m,tx,self,hself,nv,sx,rts,rps,r_vert,n,x,w,group, &
        info,tnx)
  end if
end subroutine
