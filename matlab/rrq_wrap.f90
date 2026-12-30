module rrq_wrap_state
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_loc, c_f_pointer, c_null_ptr
  use rrq, only: rrq_plan
  use rrq_mod, only: rrq_tables
  implicit none
  type(rrq_plan), save, target :: plans(32)
  logical, save :: used(32)=.false.
end module

subroutine rrq_create(nl,kernel,coef,zk,npatches,nv,ne,sx,snx,sw,rts,rps,r_vert,sxbd,sxbd_deriv,nt,nn,tx,tnx,patch, &
    nd,device,bits,nm,plan,ball,npair,info,message)
  use rrq_wrap_state
  use rrq, only: create=>rrq_create, destroy=>rrq_destroy, rrq_patches, rrq_targets, rrq_layer
  implicit none
  integer, intent(in) :: nl,kernel(nl),npatches,nv,ne,nt,nn,patch(nt),nd,device(nd),bits,nm
  complex(r64), intent(in) :: coef(nl),zk(nl)
  real(r64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
  real(r64), intent(in) :: rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
  real(r64), intent(in) :: sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches),tx(3,nt),tnx(3,nn)
  integer(int64), intent(out) :: plan
  integer, intent(out) :: info,message(nm)
  integer(int64), intent(out) :: npair
  real(r64), intent(out) :: ball(4,npatches)
  type(rrq_patches) :: patches
  type(rrq_targets) :: targets
  type(rrq_layer) :: layers(nl)
  character(nd) :: name
  integer :: i,p
  plan=0; npair=0; ball=0; message=0; info=-1; p=findloc(used,.false.,1); if(p==0)return
  do i=1,nd; name(i:i)=achar(device(i)); end do
  layers%kernel=kernel; layers%coef=coef; layers%zk=zk
  patches%npatches=npatches; patches%sx=sx; patches%snx=snx; patches%sw=sw; patches%rts=rts; patches%rps=rps
  patches%r_vert=r_vert; patches%sxbd=sxbd; patches%sxbd_deriv=sxbd_deriv
  targets%nt=nt; targets%tx=tx; targets%patch=patch; if(nn>0)targets%tnx=tnx
  call create(plans(p),layers,patches,targets,info,device=name,bits=bits)
  if(allocated(plans(p)%message))then
    do i=1,min(nm,len(plans(p)%message)); message(i)=iachar(plans(p)%message(i:i)); end do
  end if
  if(info/=0)then; call destroy(plans(p)); return; end if
  used(p)=.true.; plan=transfer(c_loc(plans(p)),plan); npair=plans(p)%npair; ball=plans(p)%ball
end subroutine

subroutine rrq_apply_mesh_r64_wrap(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow, &
    nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,nout,pot,info,tnx)
  use rrq_wrap_state
  use rrq, only: rrq_apply_mesh_r64
  use rrq_device, only: rrq_gpu_tables
  implicit none
  integer(int64), intent(in) :: ref,plan
  integer(int64), intent(in) :: local_start(npatches+1),npair
  integer, intent(in) :: ikernel,nt,self_patch(nt),npatches,local_targets(npair),flow,nv,ne,nin,nout
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,nt),sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
  real(r64), intent(in) :: rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
  real(r64), intent(in) :: sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches),tnx(3,nt)
  real(r64), intent(in) :: sigma(nin,nv,npatches)
  real(r64), intent(out) :: pot(nout,nt)
  integer, intent(out) :: info
  type(rrq_tables), pointer :: tables
  type(rrq_tables) :: own
  type(rrq_plan), pointer :: p
  pot=0; info=-1; call c_f_pointer(transfer(ref,c_null_ptr),tables); call c_f_pointer(transfer(plan,c_null_ptr),p)
  if(.not.(associated(p).and.associated(tables)))return
  own=tables; call rrq_gpu_tables(nv,own%pg%gpu,own%pg%ngpu,own%qa%ngpu)
  own%qa%gpu=own%pg%gpu; own%linepot%gpu=own%pg%gpu; own%solidangle%gpu=own%pg%gpu
  call rrq_apply_mesh_r64(ikernel,zk,own,nt,tx,self_patch,npatches,local_start,npair,local_targets,p,flow, &
      nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,nout,pot,info,tnx)
end subroutine

subroutine rrq_matrix_mesh_r64_wrap(ikernel,zk,ref,nt,tx,self_patch,npatches,local_start,npair,local_targets,plan,flow, &
    nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,nout,A,info,tnx)
  use rrq_wrap_state
  use rrq, only: rrq_matrix_mesh_r64
  implicit none
  integer(int64), intent(in) :: ref,plan
  integer(int64), intent(in) :: local_start(npatches+1),npair
  integer, intent(in) :: ikernel,nt,self_patch(nt),npatches,local_targets(npair),flow,nv,ne,nin,nout
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,nt),sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches)
  real(r64), intent(in) :: rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
  real(r64), intent(in) :: sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches),tnx(3,nt)
  real(r64), intent(out) :: A((nout*nin*nv/merge(2,1,ikernel>=6.and.ikernel<=9))*npair)
  integer, intent(out) :: info
  type(rrq_tables), pointer :: tables
  type(rrq_plan), pointer :: p
  A=0; info=-1; call c_f_pointer(transfer(ref,c_null_ptr),tables); call c_f_pointer(transfer(plan,c_null_ptr),p)
  if(.not.(associated(p).and.associated(tables)))return
  call rrq_matrix_mesh_r64(ikernel,zk,tables,nt,tx,self_patch,npatches,local_start,npair,local_targets,p,flow, &
      nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,nout,A,info,tnx)
end subroutine

subroutine rrq_store_matrix_r64(plan,info)
  use rrq_wrap_state
  use rrq, only: store=>rrq_store_matrix_r64
  implicit none
  integer(int64), intent(in) :: plan
  integer, intent(out) :: info
  type(rrq_plan), pointer :: p
  info=-1; call c_f_pointer(transfer(plan,c_null_ptr),p); if(associated(p))call store(p,info)
end subroutine

subroutine rrq_destroy(plan)
  use rrq_wrap_state
  use rrq, only: destroy=>rrq_destroy
  implicit none
  integer(int64), intent(in) :: plan
  type(rrq_plan), pointer :: p
  integer :: k
  call c_f_pointer(transfer(plan,c_null_ptr),p); if(.not.associated(p))return
  call destroy(p)
  do k=1,size(plans); if(associated(p,plans(k)))used(k)=.false.; end do
end subroutine
