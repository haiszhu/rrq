! The Fortran side of rrq.mw: keeps the plans of src/rrq.f90 and passes the arguments on. MATLAB holds a plan's number.
module rrq_mex_state
  use iso_fortran_env, only: r64=>real64, int64
  use rrq, only: rrq_plan
  implicit none
  type(rrq_plan), save, target :: plans(32)
  integer, save :: ids(32)=0,made=0          ! each plan's number, 0 if free. No number is used twice.
end module

subroutine rrq_create(nl,kernel,coef,zk,np,nv,ne,sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,nt,nn,tx,tnx,patch, &
    nd,device,bits,nm,id,ball,npair,info,message)
  use rrq_mex_state
  use rrq, only: create=>rrq_create, destroy=>rrq_destroy, rrq_patches, rrq_targets, rrq_layer
  implicit none
  integer, intent(in) :: nl,kernel(nl),np,nv,ne,nt,nn,patch(nt),nd,device(nd),bits,nm
  complex(r64), intent(in) :: coef(nl),zk(nl)
  real(r64), intent(in) :: sx(3,nv,np),snx(3,nv,np),sw(nv,np),rts(3,nv,np),rps(3,nv,np),r_vert(3,3,np)
  real(r64), intent(in) :: sxbd(3,ne,3,np),sxbd_deriv(3,ne,3,np),tx(3,nt),tnx(3,nn)
  integer, intent(out) :: id,info,message(nm)      ! message in ASCII codes, then zeros
  integer(int64), intent(out) :: npair
  real(r64), intent(out) :: ball(4,np)
  type(rrq_patches) :: patches
  type(rrq_targets) :: targets
  type(rrq_layer) :: layers(nl)
  character(nd) :: name
  integer :: i,p
  id=0; npair=0; ball=0; message=0; info=-1; p=findloc(ids,0,1); if(p==0)return
  do i=1,nd; name(i:i)=achar(device(i)); end do
  layers%kernel=kernel; layers%coef=coef; layers%zk=zk
  patches%np=np; patches%sx=sx; patches%snx=snx; patches%sw=sw; patches%rts=rts; patches%rps=rps
  patches%r_vert=r_vert; patches%sxbd=sxbd; patches%sxbd_deriv=sxbd_deriv
  targets%nt=nt; targets%tx=tx; targets%patch=patch; if(nn>0)targets%tnx=tnx
  call create(plans(p),layers,patches,targets,info,device=name,bits=bits)
  if(allocated(plans(p)%message))then
    do i=1,min(nm,len(plans(p)%message)); message(i)=iachar(plans(p)%message(i:i)); end do
  end if
  if(info/=0)then; call destroy(plans(p)); return; end if
  made=made+1; id=made; ids(p)=id; npair=plans(p)%npair; ball=plans(p)%ball
end subroutine

subroutine rrq_apply_r64(id,nin,nv,np,sigma,nout,nt,pot,info)
  use rrq_mex_state
  use rrq, only: apply=>rrq_apply_r64
  implicit none
  integer, intent(in) :: id,nin,nv,np,nout,nt
  real(r64), intent(in) :: sigma(nin,nv,np)
  real(r64), intent(out) :: pot(nout,nt)
  integer, intent(out) :: info
  integer :: p
  pot=0; info=-1; p=0; if(id>0)p=findloc(ids,id,1); if(p==0)return
  call apply(plans(p),info,sigma,pot)
end subroutine

subroutine rrq_helm_apply_r64(id,nin,nv,np,zsigma,nout,nt,zpot,info)
  use rrq_mex_state
  use rrq, only: apply=>rrq_apply_r64
  implicit none
  integer, intent(in) :: id,nin,nv,np,nout,nt
  complex(r64), intent(in) :: zsigma(nin,nv,np)
  complex(r64), intent(out) :: zpot(nout,nt)
  integer, intent(out) :: info
  integer :: p
  zpot=0; info=-1; p=0; if(id>0)p=findloc(ids,id,1); if(p==0)return
  call apply(plans(p),info,zsigma=zsigma,zpot=zpot)
end subroutine

! One process evaluates every patch, in the caller's order, so the patch numbers are 1 to np.
subroutine rrq_matrix_r64(id,np,npair,n,start,target,A,info)
  use rrq_mex_state
  use rrq, only: matrix=>rrq_matrix_r64
  implicit none
  integer, intent(in) :: id,np
  integer(int64), intent(in) :: npair,n
  integer(int64), intent(out) :: start(np+1)
  integer, intent(out) :: target(npair),info
  real(r64), intent(out) :: A(n)
  integer, allocatable :: patch_number(:),target_number(:)
  integer(int64), allocatable :: local_start(:)
  real(r64), allocatable :: A0(:)
  integer :: p
  info=-1; p=0; if(id>0)p=findloc(ids,id,1)
  if(p>0)call matrix(plans(p),patch_number,local_start,target_number,info,A0)
  if(info/=0)then; start=0; target=0; A=0; return; end if
  start=local_start; target=target_number; A=A0
end subroutine

subroutine rrq_helm_matrix_r64(id,np,npair,n,start,target,zA,info)
  use rrq_mex_state
  use rrq, only: matrix=>rrq_matrix_r64
  implicit none
  integer, intent(in) :: id,np
  integer(int64), intent(in) :: npair,n
  integer(int64), intent(out) :: start(np+1)
  integer, intent(out) :: target(npair),info
  complex(r64), intent(out) :: zA(n)
  integer, allocatable :: patch_number(:),target_number(:)
  integer(int64), allocatable :: local_start(:)
  complex(r64), allocatable :: zA0(:)
  integer :: p
  info=-1; p=0; if(id>0)p=findloc(ids,id,1)
  if(p>0)call matrix(plans(p),patch_number,local_start,target_number,info,zA=zA0)
  if(info/=0)then; start=0; target=0; zA=0; return; end if
  start=local_start; target=target_number; zA=zA0
end subroutine

subroutine rrq_store_matrix_r64(id,info)
  use rrq_mex_state
  use rrq, only: store=>rrq_store_matrix_r64
  implicit none
  integer, intent(in) :: id
  integer, intent(out) :: info
  integer :: p
  info=-1; p=0; if(id>0)p=findloc(ids,id,1); if(p==0)return
  call store(plans(p),info)
end subroutine

subroutine rrq_destroy(id)
  use rrq_mex_state
  use rrq, only: destroy=>rrq_destroy
  implicit none
  integer, intent(in) :: id
  integer :: p
  p=0; if(id>0)p=findloc(ids,id,1); if(p==0)return
  call destroy(plans(p)); ids(p)=0
end subroutine
