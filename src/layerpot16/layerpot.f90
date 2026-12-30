! The layer potential of a patch at the targets that are far enough from it, for every integral operator.
! The kernels K are kernel_autogen in lap3d_layerpot.f90, helm3d_layerpot.f90 and
! sto3d_layerpot.f90, and the tuned sums of each order are in orders/.
module layerpot
    use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
    use patchgeom, only: pg_tables
    use lp_lap3d_mod, only: lap3d_kernel => kernel_autogen, lp4_lap3ddlp_direct_r64
    use lp_helm3d_mod, only: helm3d_kernel => kernel_autogen
    use lp_sto3d_mod, only: sto3d_kernel => kernel_autogen
    use lp16_kernels_mod, only: lp16_direct, lp16_paired_matrix
    use lp8_kernels_mod, only: lp8_direct, lp8_paired_matrix, lp8_gpu_direct_r32
    use lp4_kernels_mod, only: lp4_direct, lp4_paired_matrix, lp4_helm3d_nfactors
    implicit none
    private
    public :: lp_direct_r64, lp_paired_matrix_r64

    ! What the sums of steps 3 and 4 keep from patch to patch, one for each thread.
    type, public :: lp_work
        real(r64) :: factors(lp4_helm3d_nfactors,7)=0   ! polynomials of the Helmholtz kernels, for each level and the near targets
        real(r64), allocatable :: K(:),half(:),rows(:)  ! the matrix's kernel at the finer nodes and its products, for a batch of targets
    end type
contains
    ! Step 3 of the pipeline. A target i whose group is that of level l is far enough for the level's nodes x_j:
    !   pot(:,i) = sum_j K(tx(:,i)-x_j) w_j rho_j,  and 0 for the targets that are near or on the patch.
    ! ikernel is 1 to 5 for the Laplace DLP, SLPn, SLP, DLPn and DLPnn, 6 to 9 for the Helmholtz DLP, SLP, SLPn and DLPn, and 10 to
    ! 13 for the Stokes DLP, SLP, SLPn and DLPn. Helmholtz has two reals for each complex number.
    ! info=-1 where a patch spans too many waves for its nodes, -3 for a device that is not written yet.
    ! For order 4 Laplace DLP with target lists, use the centered dipoles from interpolation directly. pack(:,0,p) carries the patch origin.
    subroutine lp_direct_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,rho,work,nout,pot,info,tnx,ptr,mid_ids,pack)
        integer, intent(in) :: ikernel
        complex(r64), intent(in) :: zk
        type(pg_tables), intent(in) :: ref
        integer, intent(in) :: device,npatches
        integer(int64), intent(in) :: local_start(npatches+1),m       ! targets local_start(p) to local_start(p+1)-1 of patch p
        real(r64), intent(in) :: tx(3,m)
        integer, intent(in) :: group(m),n
        real(r64), intent(in) :: x(3,n,npatches),nx(3,n,npatches),w(n,npatches)
        integer, intent(in) :: nin
        real(r64), intent(in) :: rho(nin,n,npatches)
        type(lp_work), intent(inout) :: work
        integer, intent(in) :: nout
        real(r64), intent(out), target :: pot(nout,m)
        integer, intent(out) :: info
        real(r64), intent(in), optional :: tnx(3,m)                   ! target normals, Stokes traction only
        integer(int64), optional, intent(in) :: ptr(0:ref%nptr(ikernel)-1,npatches)
        integer(int64), optional, intent(in), target :: mid_ids(m)
        real(r64), optional, intent(in) :: pack(8,0:merge(n,-1,ref%nv==10.and.ikernel==1),npatches)
        integer(int64), allocatable, target :: scratch(:)
        integer(int64), pointer, contiguous :: ids(:)
        real(r64), pointer, contiguous :: flat(:)
        integer(int64) :: nt,i,t,ns
        logical :: listed,centered
        integer :: p,l,j,a,c
        real(r64) :: d(3),k(6)
        complex(r64) :: z(3)
        if(device/=0)then                                             ! the GPU. No code yet: Laplace DLPnn
            info=lp8_gpu_direct_r32(ikernel,zk,ref%gpu,ref%nv,m,local_start,tx,group,x,nx,pot,tnx)
            return
        end if
        info=0
        flat(1:size(pot,kind=int64))=>pot; flat=0                       ! in one go: a column alone is a call of memset
        listed=present(ptr).and.ref%nptr(ikernel)>0
        centered=listed.and.ref%nv==10.and.ikernel==1
        if(listed)then
            if((centered.and..not.present(pack)).or.(m>0.and..not.present(mid_ids)))then
                info=-1
                return
            end if
        end if
        do p=1,npatches
            do l=1,ref%nlist(ikernel)
                if(listed)then
                    nt=ptr(l,p)-ptr(l-1,p)
                    if(nt==0)cycle
                    ids=>mid_ids(ptr(l-1,p)+1:ptr(l,p))
                else
                    if(.not.allocated(scratch))allocate(scratch(m+1))
                    ids=>scratch
                    ! The targets of the list.
                    nt=0
                    do i=local_start(p),local_start(p+1)-1
                        ids(nt+1)=i
                        nt=nt+merge(1,0,group(i)==l+2-ref%nlist(ikernel))
                    end do
                    if(nt==0)cycle
                end if
                ! The sum over its ranges of nodes, tuned for the order and the platform.
                do c=1,3
                    a=ref%part(2,c,l,ikernel)+1; ns=ref%part(3,c,l,ikernel)-ref%part(2,c,l,ikernel)
                    if(ns==0)cycle
                    if(centered)then
                        call lp4_lap3ddlp_direct_r64(nt,ids,tx,pack(1,0,p),ns,pack(1,a,p),pot)
                        cycle
                    end if
                    if(lp16_direct(ikernel,zk,ref%nv,nt,ids,tx,ns,x(1,a,p),nx(1,a,p),w(a,p),nin,rho(1,a,p),nout,pot,tnx)==0)cycle
                    if(lp8_direct(ikernel,zk,ref%nv,nt,ids,tx,ns,x(1,a,p),nx(1,a,p),w(a,p),nin,rho(1,a,p),nout,pot,info,tnx)==0)then
                        if(info/=0)return
                        cycle
                    end if
                    if(lp4_direct(ikernel,zk,ref%nv,nt,ids,tx,ns,x(1,a,p),nx(1,a,p),w(a,p),nin,rho(1,a,p),work%factors(1,l),nout,pot,tnx)==0) &
                        cycle
                    ! The same for every order and platform.
                    do t=1,nt
                        i=ids(t)
                        do j=a,a+int(ns)-1
                            d=tx(:,i)-x(:,j,p)
                            select case(ikernel)
                              case(1:5)
                                k=lap3d_kernel(ikernel,d,nx(:,j,p))*(w(j,p)*rho(1,j,p))
                              case(6:9)
                                z=helm3d_kernel(ikernel,zk,d,nx(:,j,p),w(j,p)*cmplx(rho(1,j,p),rho(2,j,p),r64))
                                k=[real(z(1)),aimag(z(1)),real(z(2)),aimag(z(2)),real(z(3)),aimag(z(3))]
                              case(12:13)
                                k(:3)=w(j,p)*sto3d_kernel(ikernel,d,nx(:,j,p),tnx(:,i),rho(:,j,p))
                              case default
                                k(:3)=w(j,p)*sto3d_kernel(ikernel,d,nx(:,j,p),d,rho(:,j,p))
                            end select
                            pot(:,i)=pot(:,i)+k(:nout)
                        end do
                    end do
                end do
            end do
        end do
    end subroutine

    ! Step 3 of the matrix: the rows of lp_direct_r64 for the density at the patch's own nodes y_k. With P the interpolation from
    ! them to the level's nodes x_j,
    !   far(i,k) = sum_j K(tx(:,i)-x_j) w_j P_jk,  and 0 for the targets that are near or on the patch.
    ! Nodes swap in pairs under a reflection of the triangle. K gets the sums and the differences of a pair's columns, which the even
    ! and the odd half of P multiply: half the products. At order 16 the nodes of the last level first go back to those of the level
    ! before, as step 1 interpolates them.
    ! Patch p, with m_p targets, has a block of nout*m_p rows, the components first, and it starts where its first target does. Its
    ! columns are the densities of each node. A Helmholtz entry is two reals down the column.
    subroutine lp_paired_matrix_r64(ikernel,zk,ref,device,npatches,local_start,m,tx,group,n,x,nx,w,nin,work,nout,far,info,tnx,ptr,mid_ids,pack)
        integer, intent(in) :: ikernel
        complex(r64), intent(in) :: zk
        type(pg_tables), intent(in) :: ref
        integer, intent(in) :: device,npatches
        integer(int64), intent(in) :: local_start(npatches+1),m
        real(r64), intent(in) :: tx(3,m)
        integer, intent(in) :: group(m),n
        real(r64), intent(in) :: x(3,n,npatches),nx(3,n,npatches),w(n,npatches)
        integer, intent(in) :: nin
        type(lp_work), intent(inout) :: work
        integer, intent(in) :: nout
        real(r64), intent(out) :: far(nout*nin*ref%nv/merge(2,1,ikernel>=6.and.ikernel<=9)*m)
        integer, intent(out) :: info
        real(r64), intent(in), optional :: tnx(3,m)
        integer, parameter :: batch=256,ix(6)=[1,1,1,2,2,3],iy(6)=[1,2,3,2,3,3]
        integer(int64), optional, intent(in) :: ptr(0:ref%nptr(ikernel)-1,npatches)
        integer(int64), optional, intent(in), target :: mid_ids(m)
        real(r64), optional, intent(in) :: pack(8,0:merge(0,-1,ref%nv==10.and.ikernel==1),npatches)
        integer(int64), allocatable, target :: scratch(:)
        integer(int64), pointer, contiguous :: ids(:)
        integer(int64) :: nt,mt,i,first,ns,at,rows
        integer :: p,l,r,j,a,b,row,nd,nc,most,k,q,c,place(9)
        real(r64) :: t(3,batch),tn(3,batch),weight(n),v(9),e(3)
        complex(r64) :: z(3)
        logical :: scattered,listed,centered
        info=-3
        if(device/=0)return
        info=0
        far=0
        listed=present(ptr).and.ref%nptr(ikernel)>0
        centered=listed.and.ref%nv==10.and.ikernel==1
        if(listed)then
            if((centered.and..not.present(pack)).or.(m>0.and..not.present(mid_ids)))then
                info=-1
                return
            end if
            if(centered)weight=1                                      ! normals already carry the weights
        end if
        nd=max(1,nin/merge(2,1,ikernel>=6.and.ikernel<=9))            ! columns for each node
        nc=nout*nd; place=[1,2,3,4,5,6,7,8,9]
        if(ikernel>=10.and.ikernel<=12)then                           ! symmetric blocks: xx, xy, xz, yy, yz, zz
            nc=6; place=[1,2,3,2,4,5,3,5,6]
        end if
        most=batch; if(ref%nv==36)most=max(8,120/(4*nc)*4)            ! order 8 keeps K near the first cache
        j=0
        if(allocated(work%rows))j=size(work%rows)
        if(j<nc*most*n)then
            if(j>0)deallocate(work%K,work%half,work%rows)
            allocate(work%K(nc*most*max(n,ref%nv)),work%half(nc*most*max(n,ref%nv)),work%rows(nc*most*max(n,ref%nv)))
        end if
        do p=1,npatches
            do l=1,ref%nlist(ikernel)
                if(listed)then
                    nt=ptr(l,p)-ptr(l-1,p)
                    if(nt==0)cycle
                    ids=>mid_ids(ptr(l-1,p)+1:ptr(l,p))
                else
                    if(.not.allocated(scratch))allocate(scratch(m+1))
                    ids=>scratch
                    ! The targets of the list.
                    nt=0
                    do i=local_start(p),local_start(p+1)-1
                        ids(nt+1)=i
                        nt=nt+merge(1,0,group(i)==l+2-ref%nlist(ikernel))
                    end do
                end if
                do first=0,nt-1,most
                    mt=min(int(most,int64),nt-first)
                    if(centered)then
                        do i=1,mt
                            t(:,i)=tx(:,ids(first+i))-pack(:3,0,p)
                        end do
                    else
                        do i=1,mt
                            t(:,i)=tx(:,ids(first+i))
                            if(present(tnx))tn(:,i)=tnx(:,ids(first+i))
                        end do
                    end if
                    do b=1,3
                        a=ref%part(2,b,l,ikernel)+1; ns=ref%part(3,b,l,ikernel)-ref%part(2,b,l,ikernel)
                        if(ns==0)cycle
                        ! They have the rows of P after row, in rule r, and are its nodes after row-mid(r-1).
                        r=ref%rule(ref%part(1,b,l,ikernel),ikernel)
                        row=int(ref%mid(r-1))+a-1-ref%first(ref%part(1,b,l,ikernel),ikernel)
                        if(.not.centered)weight(:ns)=w(a:a+ns-1,p)
                        ! rows = K w P, tuned for the order and the platform.
                        if(lp16_paired_matrix(ikernel,zk,ref,r,row-int(ref%mid(r-1)),all(ref%part(3,b+1:,l,ikernel)==ref%part(2,b+1:,l,ikernel)), &
                            mt,t,tn,ns,x(1,a,p),nx(1,a,p),weight,nc,work%K,work%half,work%rows,scattered)/=0)then
                            if(lp8_paired_matrix(ikernel,zk,ref,r,mt,t,tn,ns,x(1,a,p),nx(1,a,p),weight,nc,work%K,work%rows,info)/=0)then
                                if(lp4_paired_matrix(ikernel,zk,ref,r,mt,t,tn,ns,x(1,a,p),nx(1,a,p),weight,work%factors(1,l),nc, &
                                    work%K,work%half,work%rows,ids(first+1:),local_start(p:p+1),far,scattered)/=0)then
                                    ! The same for every order and platform.
                                    work%rows(:nc*mt*ref%nv)=0
                                    do j=1,int(ns)
                                        do i=1,mt
                                            associate(d=>t(:,i)-x(:,a-1+j,p),normal=>nx(:,a-1+j,p))
                                                select case(ikernel)
                                                  case(1:5)
                                                    v(:6)=weight(j)*lap3d_kernel(ikernel,d,normal)
                                                  case(6:9)
                                                    z=helm3d_kernel(ikernel,zk,d,normal,cmplx(weight(j),kind=r64))
                                                    v(:6)=[real(z(1)),aimag(z(1)),real(z(2)),aimag(z(2)),real(z(3)),aimag(z(3))]
                                                  case default
                                                    do c=1,3
                                                        e=0; e(c)=1
                                                        v(3*c-2:3*c)=weight(j)*sto3d_kernel(ikernel,d,normal,merge(tn(:,i),d,ikernel>=12),e)
                                                    end do
                                                    if(nc==6)v(:6)=v(3*(iy-1)+ix)
                                                end select
                                            end associate
                                            do k=1,ref%nv
                                                at=nc*(i-1+mt*(k-1))
                                                work%rows(at+1:at+nc)=work%rows(at+1:at+nc)+ref%p(row+j,k)*v(:nc)
                                            end do
                                        end do
                                    end do
                                end if
                            end if
                        end if
                        if(info/=0)return
                        if(scattered)cycle                            ! order 4 has added them, order 16 waits for the last range
                        ! Added to the rows of the targets, for each range.
                        rows=nout*(local_start(p+1)-local_start(p))
                        do k=1,ref%nv
                            do q=1,nd
                                at=nout*nd*ref%nv*(local_start(p)-1)+rows*(nd*(k-1)+q-1)-nout*local_start(p)
                                do i=1,mt
                                    do c=1,nout
                                        far(at+nout*ids(first+i)+c)=far(at+nout*ids(first+i)+c)+ &
                                            work%rows(nc*(i-1+mt*(k-1))+place(nout*(q-1)+c))
                                    end do
                                end do
                            end do
                        end do
                    end do
                end do
            end do
        end do
    end subroutine
end module
