subroutine rrq_density_r64_wrap(ikernel,zk,ref,device,npatches,local_start,m,tx,group,nv,sx,snx,sw,nin,sigma,nd,nf,f, &
      back,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use rrq_mod, only: rrq_tables, rrq_density_r64
  use layerpot, only: lp_work
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,nv,nin,nd,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,m),sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches),sigma(nin,nv,npatches)
  integer, intent(inout) :: nf
  real(r64), intent(inout) :: f(nd,nv,nf,npatches),back(1,*)
  integer, intent(out) :: info
  type(rrq_tables), pointer :: tables
  type(lp_work), save :: work
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call rrq_density_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,nv,sx,snx,sw,nin,sigma,work,nd,nf,f, &
      back,info)
end subroutine

subroutine rrq_frame_r64_wrap(ikernel,ref,device,npatches,nv,sx,snx,sw,r_vert,frame,qhat,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use rrq_mod, only: rrq_tables, rrq_frame_r64
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,nv
  real(r64), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches),r_vert(3,3,npatches)
  real(r64), intent(inout) :: frame(13,npatches),qhat(3,npatches)
  integer, intent(out) :: info
  type(rrq_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call rrq_frame_r64(ikernel,tables,device,npatches,nv,sx,snx,sw,r_vert,frame,qhat,info)
end subroutine

subroutine rrq_edge_r64_wrap(ref,device,npatches,nv,sx,ne,sxbd,sxbd_deriv,nr,edge,deriv,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use rrq_mod, only: rrq_tables, rrq_edge_r64
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: device,npatches,nv,ne,nr
  real(r64), intent(in) :: sx(3,nv,npatches),sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches)
  real(r64), intent(inout) :: edge(3,nr,3,npatches),deriv(3,nr,3,npatches)
  integer, intent(out) :: info
  type(rrq_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  call rrq_edge_r64(tables,device,npatches,nv,sx,ne,sxbd,sxbd_deriv,nr,edge,deriv,info)
end subroutine

subroutine rrq_close_r64_wrap(ikernel,ref,device,npatches,local_start,m,group,frame,qhat,nc,nf,uc,back,nout,pot,info,nlist,nclose,near_ids)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use rrq_mod, only: rrq_tables, rrq_close_r64
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,nc,nf,nout,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  real(r64), intent(in) :: frame(13,npatches),qhat(3,npatches),uc(nc,nf,m),back(1,*)
  real(r64), intent(inout) :: pot(nout,m)
  integer, intent(inout) :: info
  integer :: ip
  integer(int64) :: j
  integer, intent(in) :: nlist
  integer(int64), intent(in) :: nclose(nlist),near_ids(*)
  type(rrq_tables), pointer :: tables
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  if(nlist==0)then
    call rrq_close_r64(ikernel,tables,device,npatches,local_start,m,group,frame,qhat,nc,nf,uc,back,nout,pot,info)
  else
    info=-1
    if(nlist/=npatches.or.device/=0)return
    do ip=1,npatches
      if(nclose(ip)<0.or.nclose(ip)>local_start(ip+1)-local_start(ip))return
      do j=local_start(ip),local_start(ip)+nclose(ip)-1
        if(near_ids(j)<local_start(ip).or.near_ids(j)>=local_start(ip+1))return
      end do
    end do
    call rrq_close_r64(ikernel,tables,device,npatches,local_start,m,group,frame,qhat,nc,nf,uc,back,nout,pot,info, &
        nclose,near_ids)
  end if
end subroutine

subroutine rrq_close_matrix_r64_wrap(ikernel,zk,ref,device,npatches,local_start,m,tx,group,frame,qhat,nv,sx,snx,sw,P, &
      nin,far,nc,near,nout,A,info,nlist,nclose,near_ids,inplace)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use layerpot, only: lp_work
  use rrq_mod, only: rrq_tables, rrq_close_matrix_r64
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: ikernel,device,npatches,nv,nin,nc,nout,group(m)
  integer(int64), intent(in) :: m,local_start(npatches+1)
  complex(r64), intent(in) :: zk
  real(r64), intent(in) :: tx(3,m),frame(13,npatches),qhat(3,npatches),sx(3,nv,npatches),snx(3,nv,npatches), &
      sw(nv,npatches),P(nv,nv,npatches),far(1,*),near(1,*)
  real(r64), intent(inout) :: A(1,*)
  integer, intent(inout) :: info
  integer :: ip
  integer(int64) :: j
  integer, intent(in) :: nlist
  integer(int64), intent(in) :: nclose(nlist),near_ids(*)
  integer, intent(in) :: inplace
  type(rrq_tables), pointer :: tables
  type(lp_work), save :: work
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  if(nlist==0.and.inplace==0)then
    call rrq_close_matrix_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,frame,qhat,nv,sx,snx,sw,P,nin, &
        work,far,nc,near,nout,A,info)
  else
    info=-1
    if(nlist/=npatches)return
    do ip=1,npatches
      if(nclose(ip)<0.or.nclose(ip)>local_start(ip+1)-local_start(ip))return
      do j=local_start(ip),local_start(ip)+nclose(ip)-1
        if(near_ids(j)<local_start(ip).or.near_ids(j)>=local_start(ip+1))return
      end do
    end do
    call rrq_close_matrix_r64(ikernel,zk,tables,device,npatches,local_start,m,tx,group,frame,qhat,nv,sx,snx,sw,P,nin, &
        work,far,nc,near,nout,A,info,nclose,near_ids,inplace=inplace/=0)
  end if
end subroutine

subroutine rrq_reference_r64_wrap(nv,ref,edge,sizes,part,uv,w,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_loc
  use rrq_mod, only: rrq_tables, rrq_reference_r64
  implicit none
  integer, intent(in) :: nv
  integer(int64), intent(inout) :: ref(5)
  integer, intent(inout) :: edge(3),sizes(13,12),info
  integer, intent(inout) :: part(3,3,6,13)
  real(r64), intent(inout) :: uv(2,nv),w(nv)
  type(rrq_tables), pointer :: tables
  allocate(tables)
  call rrq_reference_r64(nv,tables,info)
  ref=[transfer(c_loc(tables),0_int64),transfer(c_loc(tables%pg),0_int64),transfer(c_loc(tables%qa),0_int64), &
      transfer(c_loc(tables%linepot),0_int64),transfer(c_loc(tables%solidangle),0_int64)]
  edge=[tables%qa%nr,tables%qa%ng,tables%qa%ncorr]
  sizes=reshape([tables%pg%n,tables%qa%nd,tables%qa%nf,tables%qa%nc,tables%qa%nfit,tables%qa%nmap,tables%nback,tables%pg%ngpu, &
      tables%qa%ngpu,tables%nmoment,tables%pg%nptr,merge(1,0,tables%inplace)],[13,12])
  part=tables%pg%part
  uv=tables%pg%uv; w=tables%vr_w
end subroutine

subroutine rrq_har_r64_wrap(ref,npatches,local_start,m,ids,self,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,fetch, &
      nh,hm,start,hids,pself,hself,hx,hnx,hw,hts,hps,hvert,hxbd,hxbd_deriv,hsigma,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_f_pointer, c_null_ptr
  use rrq_mod, only: rrq_tables, rrq_work, rrq_har_r64
  implicit none
  integer(int64), intent(in) :: ref
  integer, intent(in) :: npatches,nv,ne,nin,fetch
  integer(int64), intent(in) :: local_start(npatches+1),m
  integer, intent(in) :: ids(m),self(m)
  real(r64), intent(in), target :: sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches),rts(3,nv,npatches),rps(3,nv,npatches)
  real(r64), intent(in), target :: r_vert(3,3,npatches),sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches),sigma(nin,nv,npatches)
  integer, intent(inout) :: nh
  integer(int64), intent(inout) :: hm
  integer(int64), intent(inout) :: start(nh+1)
  integer, intent(inout) :: hids(hm),pself(hm),hself(hm)
  real(r64), intent(inout) :: hx(3,nv,nh),hnx(3,nv,nh),hw(nv,nh),hts(3,nv,nh),hps(3,nv,nh),hvert(3,3,nh)
  real(r64), intent(inout) :: hxbd(3,ne,3,nh),hxbd_deriv(3,ne,3,nh),hsigma(nin,nv,nh)
  integer, intent(out) :: info
  type(rrq_tables), pointer :: tables
  type(rrq_work), save :: work
  logical, target :: on(m)
  integer(int64), pointer, contiguous :: a(:)
  integer, pointer, contiguous :: b(:)
  logical, pointer, contiguous :: c(:),d(:)
  real(r64), pointer, contiguous :: x(:,:,:),nx(:,:,:),w(:,:),ts(:,:,:),ps(:,:,:),v(:,:,:),xbd(:,:,:,:),xbd_deriv(:,:,:,:),s(:,:,:)
  integer :: hne
  info=0
  if(fetch/=0)then
    start=work%start(:nh+1); hids=work%ids(:hm); pself=merge(1,0,work%self(:,1)); hself=merge(1,0,work%self(:,2))
    hx=work%hx; hnx=work%hnx; hw=work%hw; hts=work%hts; hps=work%hps; hvert=work%hvert
    hxbd=work%hxbd; hxbd_deriv=work%hxbd_deriv; hsigma=work%hsigma
    return
  end if
  call c_f_pointer(transfer(ref,c_null_ptr),tables)
  on=self/=0
  call rrq_har_r64(tables,npatches,local_start,m,ids,on,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv,nin,sigma,work, &
      nh,a,hm,b,c,d,x,nx,w,ts,ps,v,hne,xbd,xbd_deriv,s,info)
end subroutine

subroutine rrq_copy_in_r64_wrap(device,npatches,local_start,m,tx,tnx,self,hself,nv,sx,snx,sw,rts,rps,r_vert,ne,sxbd,sxbd_deriv, &
      nin,sigma,address,info)
  use iso_fortran_env, only: r64=>real64, int64
  use iso_c_binding, only: c_loc
  use rrq_device, only: rrq_copy_in_r64
  implicit none
  integer, intent(in) :: device,npatches,nv,ne,nin
  integer(int64), intent(in) :: m
  integer(int64), intent(in), target :: local_start(npatches+1)
  integer, intent(in) :: self(m),hself(m)
  real(r64), intent(in), target :: tx(3,m),tnx(3,m),sx(3,nv,npatches),snx(3,nv,npatches),sw(nv,npatches),rts(3,nv,npatches)
  real(r64), intent(in), target :: rps(3,nv,npatches),r_vert(3,3,npatches),sxbd(3,ne,3,npatches),sxbd_deriv(3,ne,3,npatches)
  real(r64), intent(in), target :: sigma(nin,nv,npatches)
  integer(int64), intent(out) :: address(14)
  integer, intent(out) :: info
  logical, target :: on(m),hon(m)
  integer(int64), pointer, contiguous :: start(:)
  logical, pointer, contiguous :: pself(:),phself(:)
  real(r64), pointer, contiguous :: ptx(:,:),ptnx(:,:),hx(:,:,:),hnx(:,:,:),hw(:,:),hts(:,:,:),hps(:,:,:),hvert(:,:,:)
  real(r64), pointer, contiguous :: hxbd(:,:,:,:),hxbd_deriv(:,:,:,:),hsigma(:,:,:),htx(:,:),htnx(:,:)
  on=self/=0; hon=hself/=0; start=>local_start; pself=>on; phself=>hon; ptx=>tx; ptnx=>tnx
  hx=>sx; hnx=>snx; hw=>sw; hts=>rts; hps=>rps; hvert=>r_vert; hxbd=>sxbd; hxbd_deriv=>sxbd_deriv; hsigma=>sigma
  call rrq_copy_in_r64(device,npatches,start,m,ptx,ptnx,pself,phself,nv,hx,hnx,hw,hts,hps,hvert,ne,hxbd,hxbd_deriv,nin,hsigma, &
      htx,htnx,info)
  address=0
  if(device/=0)address=transfer([c_loc(start),c_loc(htx),c_loc(htnx),c_loc(pself),c_loc(phself),c_loc(hx),c_loc(hnx),c_loc(hw), &
      c_loc(hts),c_loc(hps),c_loc(hvert),c_loc(hxbd),c_loc(hxbd_deriv),c_loc(hsigma)],address)
end subroutine

subroutine rrq_copy_out_r64_wrap(device,nt,m,ids,nout,u,pot,info)
  use iso_fortran_env, only: r64=>real64, int64
  use rrq_device, only: rrq_copy_out_r64
  implicit none
  integer, intent(in) :: device,nt,nout
  integer(int64), intent(in) :: m
  integer, intent(in) :: ids(m)
  real(r64), intent(in) :: u(nout,m)
  real(r64), intent(inout) :: pot(nout,nt)
  integer, intent(out) :: info
  call rrq_copy_out_r64(device,nt,m,ids,nout,u,pot,info)
end subroutine
