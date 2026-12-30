! The geometry of a patch: its halves when it is cut, its nodes at a finer rule, the balls and ellipsoids around them, and the level of
! each target. The body of each routine is here. Only
! its inner loops are in the platform's folder, with their arguments described in orders/.
module patchgeom
  use iso_fortran_env, only: int64
  use iso_c_binding, only: dp=>c_double, c_int
  use ieee_arithmetic, only: ieee_is_finite
  use pg_tables_mod
  use pg_vr16
  use pg_vr8
  use pg_vr4
  implicit none
  private
  real(dp), parameter, public :: pg_cuts(3)=[0.4614_dp,0.5459_dp,0.5792_dp]     ! where a cut can meet the longest edge of a bent patch
  public :: pg_child_r64, pg_surface_bend_r64, pg_upsample_r64, pg_interpolate_r64, pg_route_r64
  public :: bernstein_rho, bernstein_rho_off
  public :: pg_tables, pg_gpu_reserve, pg_gpu_copy, pg_gpu_free
  public :: pg_batch, pg_bounds_r64, pg_candidate_r64, pg_target_balls_r64, pg_level_r64
  public :: pg_route_grouped_r64, pg_build_batch_r64

  ! The loops of one order, in the platform's folder. Their interfaces and arguments are in orders/.
  public :: pg8_interpolate_r64,pg4_interpolate_r64,pg4_density_r64,pg16_route_r64,pg8_route_r64,pg4_route_r64,pg16_nodes_autogen

  type :: pg_batch
    integer(c_int) :: targets=0
    ! Offsets start at zero. mid_ptr has four segments per source.
    integer(int64), allocatable :: mid_ptr(:),close_ptr(:)
    integer(c_int), allocatable :: mid_ids(:),close_ids(:)
    logical, allocatable :: self(:)
  end type

contains
  ! Step 1 of the pipeline: the finer nodes x of all levels of ikernel, with their unit normals nx, weights w and the
  ! density rho. With the rule's nodes u_i and weights w_i, and P the interpolation from the patch's nodes u_j,
  !   x(u_i) = P x_j,  N = x_u x x_v at u_i,  w = w_i |N|,  nx = +-N/|N|,  rho = P sigma_j.
  ! With lists, only occupied levels are defined. For order 4 Laplace DLP the apply returns dipoles in pack, the matrix centered
  ! x and weighted nx. Both put the origin in pack(1:3,0,p). Without lists the separate outputs above are unchanged.
  ! info=-1 for an invalid orientation, -2 for invalid mid geometry on the listed path, -3 for an unsupported device.
  subroutine pg_interpolate_r64(ikernel,ref,device,npatches,nv,sx,snx,rts,rps,nin,sigma,n,x,nx,w,rho,info,ptr,pack)
    integer, intent(in) :: ikernel
    type(pg_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches,nv
    real(dp), intent(in) :: sx(3,nv,npatches),snx(3,nv,npatches),rts(3,nv,npatches),rps(3,nv,npatches)
    integer, intent(in) :: nin
    real(dp), intent(in) :: sigma(nin,nv,npatches)
    integer, intent(in) :: n                                      ! ref%n(ikernel)
    real(dp), intent(out) :: x(3,n,npatches),nx(3,n,npatches),w(n,npatches),rho(nin,n,npatches)
    integer, intent(out) :: info
    integer(int64), optional, target, intent(in) :: ptr(0:ref%nptr(ikernel)-1,npatches)
    real(dp), optional, intent(out) :: pack(8,0:merge(min(1,nin)*n,-1,nv==10.and.ikernel==1),npatches)
    real(dp) :: normal(3,136),orient,area                         ! as large as order 16 needs
    integer(int64) :: bad
    integer(int64), pointer :: offsets(:)
    integer(int64), target :: used(0:6)
    integer :: p,i,l,first,last
    if(device/=0)then                                             ! the GPU
      info=pg8_gpu_interpolate_r32(ikernel,ref%gpu,nv,npatches,sx,nin,sigma,x,nx)
      return
    end if
    info=-1
    nullify(offsets)
    do p=1,npatches
      first=1; last=ref%nlevel(ikernel)
      if(present(ptr).and.ref%nptr(ikernel)>0)then
        offsets(0:)=>ptr(:,p)
        if(ref%nlist(ikernel)>last)then                           ! lists that share a level: the targets of each level
          used=0
          do l=1,last
            used(l)=used(l-1)
            do i=1,ref%nlist(ikernel)
              if(any(ref%part(1,:,i,ikernel)==l))used(l)=used(l)+ptr(i,p)-ptr(i-1,p)
            end do
          end do
          offsets(0:)=>used
        end if
        if(offsets(0)==offsets(last))cycle
        if(last==2)then
          if(offsets(0)==offsets(1))first=2
          if(offsets(1)==offsets(2))last=1
        end if
      end if
      ! N at the patch's nodes, and the sign that turns it along snx for the whole patch.
      orient=0
      do i=1,nv
        normal(:,i)=cross(rts(:,i,p),rps(:,i,p))
        orient=orient+dot_product(normal(:,i),snx(:,i,p))
      end do
      info=-1
      if(.not.ieee_is_finite(orient).or.abs(orient)<=0)return
      orient=sign(1._dp,orient)
      if(nv==10.and.ikernel==1.and.associated(offsets))then
        if(.not.present(pack))return
        if(pg4_interpolate(ikernel,ref,sx(1,1,p),rts(1,1,p),rps(1,1,p),normal,nin,sigma(:,:,p),n, &
             x(:,:,p),nx(:,:,p),rho(:,:,p),info,orient,offsets,pack(:,:,p))/=0)return
        if(info/=0)then
          info=-2
          return
        end if
        cycle
      end if
      ! x, w_i N and rho at the finer nodes.
      if(pg16_interpolate(ikernel,ref,sx(1,1,p),rts(1,1,p),rps(1,1,p),normal,nin,sigma(1,1,p),n, &
           x(1,1,p),nx(1,1,p),rho(1,1,p),offsets)/=0)then
        if(pg8_interpolate(ikernel,ref,sx(1,1,p),rts(1,1,p),rps(1,1,p),normal,nin,sigma(1,1,p),n, &
             x(1,1,p),nx(1,1,p),rho(1,1,p),first,last)/=0)then
          if(pg4_interpolate(ikernel,ref,sx(1,1,p),rts(1,1,p),rps(1,1,p),normal,nin,sigma(1,1,p),n, &
               x(1,1,p),nx(1,1,p),rho(1,1,p),info,ptr=offsets)/=0)return
        end if
      end if
      bad=0
      do l=first,last
        if(associated(offsets))then
          if(offsets(l)==offsets(l-1))cycle
        end if
        do i=ref%first(l,ikernel)+1,ref%last(l,ikernel)
          area=sqrt(nx(1,i,p)**2+nx(2,i,p)**2+nx(3,i,p)**2)
          bad=bad+merge(0,1,area>0)+merge(0,1,area<=huge(area))    ! apart, so that the loop is vector code
          w(i,p)=area
          area=orient/area
          nx(1,i,p)=nx(1,i,p)*area
          nx(2,i,p)=nx(2,i,p)*area
          nx(3,i,p)=nx(3,i,p)*area
        end do
      end do
      if(bad>0)return
    end do
    info=0
  end subroutine

  ! Step 2 of the pipeline: the group of each target, by its distance from the patch. Up to 2 is far enough for a sum over
  ! finer nodes, the higher the finer: list l of ref is group l+2-nlist. 3 is near and 4 on the patch.
  ! hself is self, but false on the pieces of a cut patch, where a target can be far from one piece and near another.
  ! When requested, ids(ptr(l-1,p)+1:ptr(l,p)) indexes tx for list l of patch p. Near and self follow.
  subroutine pg_route_r64(ikernel,ref,device,npatches,local_start,m,tx,self,hself,nv,sx,rts,rps,r_vert,n,x,w,group,info,tnx,ptr,ids)
    integer, intent(in) :: ikernel
    type(pg_tables), intent(in) :: ref
    integer, intent(in) :: device,npatches
    integer(int64), intent(in) :: local_start(npatches+1),m       ! targets local_start(p) to local_start(p+1)-1 of patch p
    real(dp), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m),hself(m)
    integer, intent(in) :: nv
    real(dp), intent(in) :: sx(3,nv,npatches),rts(3,nv,npatches),rps(3,nv,npatches),r_vert(3,3,npatches)
    integer, intent(in) :: n
    real(dp), intent(in) :: x(3,n,npatches),w(n,npatches)
    integer, intent(out) :: group(m),info
    real(dp), intent(in), optional :: tnx(3,m)                    ! target normals, for the Stokes SLPn of order 4 on the GPU
    integer(int64), optional, intent(out) :: ptr(0:ref%nptr(ikernel)-1,npatches),ids(m)
    integer(int64) :: a,k,j,next(-3:4)
    integer :: p,l,status,first
    if(device/=0)then                                             ! the GPU
      info=pg8_gpu_route_r32(ikernel,ref%gpu,ref%margin,nv,m,local_start,tx,hself,sx,group,tnx)
      return
    end if
    info=-1
    if(present(ptr).and.m>0.and..not.present(ids))return
    info=0
    do p=1,npatches
      a=local_start(p); k=local_start(p+1)-a
      if(k==0)then
        if(present(ptr))ptr(:,p)=a-1
        cycle
      end if
      status=pg16_classify(ikernel,ref,k,tx(:,a:a+k-1),hself(a:a+k-1),sx(:,:,p),r_vert(:,:,p),group(a:a+k-1))
      if(status/=0)status=pg8_classify(ikernel,ref,k,tx(:,a:a+k-1),hself(a:a+k-1),sx(:,:,p),r_vert(:,:,p),group(a:a+k-1))
      if(status/=0)status=pg4_classify(ikernel,ref,k,tx(:,a:a+k-1),hself(a:a+k-1),sx(:,:,p),r_vert(:,:,p),group(a:a+k-1))
      if(status/=0)then
        info=-2                                                   ! no such order
        return
      end if
      if(.not.present(ptr).or.ref%nptr(ikernel)==0)cycle
      ptr(0,p)=a-1
      first=3-ref%nlist(ikernel)
      do l=first,4
        ptr(l-first+1,p)=ptr(l-first,p)+count(group(a:a+k-1)==l,kind=int64)
      end do
      next(first:4)=ptr(0:4-first,p)
      do j=a,a+k-1
        l=group(j); next(l)=next(l)+1
        ids(next(l))=j
      end do
    end do
  end subroutine

  ! One of the two halves of the triangle v, cut at its edge e=(branch+1)/2, which ends at vertex e. The first half
  ! keeps the end of the edge, the second its start. The cut is off the middle, so that no node of the patch is on it.
  pure function pg_child_r64(v,branch) result(child)
    real(dp), intent(in) :: v(2,3)
    integer(c_int), intent(in) :: branch
    real(dp) :: child(2,3)
    real(dp), parameter :: alpha=0.4563_dp
    integer :: a,b
    if(branch<1.or.branch>6)error stop "pg_child_r64: invalid branch"
    b=(branch+1)/2
    a=mod(b+1,3)+1
    child=v
    child(:,merge(a,b,mod(branch,2)==1))=(1-alpha)*v(:,a)+alpha*v(:,b)
  end function

  ! The unit normal of the vertex plane, the coefficients of the products l2*l3,
  ! l3*l1 and l1*l2 of barycentric coordinates that fit the heights of the nodes
  ! over it, a quadratic through the three vertices, and the tolerance: a target
  ! is on the surface if its height over it is below the part on_surface of the
  ! patch's rise over the target's distance.
  pure subroutine pg_surface_bend_r64(sx,vertex,on_surface,bend)
    real(dp), intent(in) :: sx(3,36),vertex(3,3),on_surface
    real(dp), intent(out) :: bend(7)
    real(dp) :: axis(3),inward(3,3),u(3),v(3),l(3),q(3),G(3,3),b(3),c(3,3)
    integer :: j,k
    u=vertex(:,2)-vertex(:,1)
    v=vertex(:,3)-vertex(:,1)
    axis=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    do j=1,3
      u=vertex(:,mod(j,3)+1)-vertex(:,j)
      inward(:,j)=[axis(2)*u(3)-axis(3)*u(2),axis(3)*u(1)-axis(1)*u(3),axis(1)*u(2)-axis(2)*u(1)]/dot_product(axis,axis)
    end do
    axis=axis/norm2(axis)
    G=0
    b=0
    do j=1,36
      do k=1,3
        l(k)=dot_product(inward(:,k),sx(:,j)-vertex(:,k))
      end do
      q=[l(2)*l(3),l(3)*l(1),l(1)*l(2)]
      b=b+dot_product(axis,sx(:,j)-vertex(:,1))*q
      do k=1,3
        G(:,k)=G(:,k)+q(k)*q
      end do
    end do
    do k=1,3
      u=G(:,mod(k,3)+1)
      v=G(:,mod(k+1,3)+1)
      c(:,k)=[u(2)*v(3)-u(3)*v(2),u(3)*v(1)-u(1)*v(3),u(1)*v(2)-u(2)*v(1)]
    end do
    bend(1:3)=axis
    bend(4:6)=matmul(b,c)/dot_product(G(:,1),c(:,1))
    bend(7)=on_surface*max(maxval(abs(bend(4:6))),1.e-9_dp*norm2(vertex(:,2)-vertex(:,1)))/4
  end subroutine

  ! One patch and one level. Each row of p uses the same reference
  ! node as weight and the density interpolation at this level.
  subroutine pg_upsample_r64(sx,du,dv,p,weight,x,normal,sw,info)
    real(dp), intent(in) :: sx(:,:),du(:,:),dv(:,:),weight(:)
    real(dp), intent(in), contiguous :: p(:,:)
    real(dp), intent(out) :: x(:,:),normal(:,:),sw(:)
    integer, intent(out) :: info
    real(dp) :: source(size(sx,2),9)
    real(dp), allocatable :: geo(:,:)
    integer :: m,j,nv
    info=1
    m=size(weight)
    nv=size(sx,2)
    if(m<1.or.any(shape(p)/=[m,nv]))return
    if(any(shape(sx)/=[3,nv]).or.any(shape(du)/=[3,nv]).or.any(shape(dv)/=[3,nv]))return
    if(any(shape(x)/=[3,m]).or.any(shape(normal)/=[3,m]).or.size(sw)/=m)return
    ! Rows reproduce constants up to roundoff. Interpolate displacements
    ! to avoid multiplying the global translation by that row-sum error.
    do j=1,nv
      source(j,1:3)=sx(:,j)-sx(:,1)
    end do
    source(:,4:6)=transpose(du)
    source(:,7:9)=transpose(dv)
    if(.not.all(ieee_is_finite(source)))return
    allocate(geo(m,9))
    ! geo = p source, the positions and the two tangents at the nodes of the level. In the platform's folder.
    call pg16_upsample_r64(m,nv,p,m,source,geo,m)
    if(.not.all(ieee_is_finite(geo)))return
    do j=1,m
      x(:,j)=sx(:,1)+geo(j,1:3)
      if(.not.all(ieee_is_finite(x(:,j))))return
      if(.not.surface_element(geo(j,4:6),geo(j,7:9),weight(j),normal(:,j),sw(j)))return
    end do
    info=0
  end subroutine

  subroutine upsample_c(nv,m,sx,du,dv,p,weight,x,normal,sw,info) bind(C,name='pg_upsample_r64')
    integer(c_int),value :: nv,m
    real(dp),intent(in) :: sx(3,nv),du(3,nv),dv(3,nv),p(m,nv),weight(m)
    real(dp),intent(out) :: x(3,m),normal(3,m),sw(m)
    integer(c_int),intent(out) :: info
    call pg_upsample_r64(sx,du,dv,p,weight,x,normal,sw,info)
  end subroutine

  logical function surface_element(a,b,weight,normal,sw) result(ok)
    real(dp),intent(in) :: a(3),b(3),weight
    real(dp),intent(out) :: normal(3),sw
    real(dp) :: cross(3),jac
    ok=.false.
    cross=[a(2)*b(3)-a(3)*b(2),a(3)*b(1)-a(1)*b(3),a(1)*b(2)-a(2)*b(1)]
    jac=norm2(cross)
    if(jac<=0.or..not.ieee_is_finite(jac))return
    normal=cross/jac
    sw=jac*weight
    ok=ieee_is_finite(sw)
  end function

  ! Offsets are zero based. Type 1 uses half the area for the radius floor.
  subroutine pg_bounds_r64(x,sw,offsets,types,centers,radii2,info)
    real(dp), intent(in) :: x(:,:),sw(:)
    integer(c_int), intent(in) :: offsets(:),types(:)
    real(dp), intent(out) :: centers(:,:),radii2(:)
    integer, intent(out) :: info
    real(dp) :: area,d(3),r
    integer :: a,b,k,j,m
    info=1
    m=size(types)
    if(size(offsets)/=m+1.or.m<1.or.size(radii2)/=m.or.any(shape(centers)/=[3,m]))return
    if(any(shape(x)/=[3,size(sw)]).or.offsets(1)/=0.or.offsets(m+1)/=size(sw))return
    if(any(offsets(2:)<=offsets(:m)))return
    do j=1,m
      a=offsets(j)+1
      b=offsets(j+1)
      area=sum(sw(a:b))
      if(area<=0.or..not.ieee_is_finite(area))return
      centers(:,j)=matmul(x(:,a:b),sw(a:b))/area
      if(.not.all(ieee_is_finite(centers(:,j))))return
      r=0
      do k=a,b
        d=x(:,k)-centers(:,j)
        r=max(r,dot_product(d,d))
      end do
      if(types(j)==1)area=area/2
      radii2(j)=1.4_dp**2*max(r,area)
      if(.not.ieee_is_finite(radii2(j)))return
    end do
    info=0
  end subroutine

  ! The first rule supplies the patch area. The center is the unweighted VR mean.
  subroutine pg_candidate_r64(vr,sw1,center,r2,info,l1_center,l1_r2)
    real(dp), intent(in) :: vr(:,:),sw1(:)
    real(dp), intent(in), optional :: l1_center(3),l1_r2
    real(dp), intent(out) :: center(3),r2
    integer, intent(out) :: info
    info=1
    if(size(vr,1)/=3.or.size(vr,2)<1)return
    center=sum(vr,dim=2)/size(vr,2)
    r2=1.75_dp**2*sum(sw1)
    if(.not.all(ieee_is_finite(center)).or..not.ieee_is_finite(r2).or.r2<=0)return
    ! Area alone can reject targets inside L1 on thin patches.
    if(present(l1_center).neqv.present(l1_r2))return
    if(present(l1_center))then
      if(.not.all(ieee_is_finite(l1_center)).or..not.ieee_is_finite(l1_r2).or.l1_r2<=0)return
      r2=max(r2,(norm2(center-l1_center)+sqrt(l1_r2))**2)
      if(.not.ieee_is_finite(r2))return
    end if
    info=0
  end subroutine

  ! First level for which the target is outside every ball. Level 5 means near.
  pure function pg_level_r64(tx,offsets,centers,radii2) result(level)
    real(dp), intent(in) :: tx(3),centers(:,:),radii2(:)
    integer(c_int), intent(in) :: offsets(5)
    integer :: level
    real(dp) :: d(3)
    integer :: k
    levels: do level=1,4
      do k=offsets(level)+1,offsets(level+1)
        d=tx-centers(:,k)
        if(dot_product(d,d)<radii2(k))cycle levels
      end do
      return
    end do levels
  end function

  ! Precompute once across all sources. Each consecutive group has width
  ! targets, except the last group which may be shorter. Store unsquared radii.
  subroutine pg_target_balls_r64(tx,width,balls,info)
    real(dp), intent(in) :: tx(:,:)
    integer, intent(in) :: width
    real(dp), intent(out) :: balls(:,:)
    integer, intent(out) :: info
    real(dp) :: c(3),r2,d(3)
    integer :: g,i,a,b,n
    info=1
    n=size(tx,2)
    if(width<=0.or.size(tx,1)/=3.or.size(balls,1)/=4)return
    if(size(balls,2)/=n/width+min(1,mod(n,width)))return
    if(.not.all(ieee_is_finite(tx)))return
    do g=1,size(balls,2)
      a=(g-1)*width+1
      b=a-1+min(width,n-(a-1))
      c=sum(tx(:,a:b),dim=2)/(b-a+1)
      r2=0
      do i=a,b
        d=tx(:,i)-c
        r2=max(r2,dot_product(d,d))
      end do
      if(.not.ieee_is_finite(r2).or..not.all(ieee_is_finite(c)))return
      balls(:,g)=[c,sqrt(r2)]
    end do
    info=0
  end subroutine

  ! One source. A pair outside the candidate sphere is far unless explicitly
  ! marked self. Two scans keep target IDs stable without an N-sized label array.
  subroutine pg16_route_r64(n,tx,self0,nself,c,r2,offsets,nb,centers,radii2,counts,ids,info) bind(C)
    integer(c_int), value :: n,self0,nself,nb
    real(dp), intent(in) :: tx(3,n),c(3),centers(3,nb),radii2(nb)
    real(dp), value :: r2
    integer(c_int), intent(in) :: offsets(5)
    integer(c_int), intent(out) :: counts(6),ids(n),info
    call pg_route_grouped_r64(n,tx,self0,nself,c,r2,offsets,nb,centers,radii2,counts,ids,info,max(n,1))
  end subroutine

  subroutine pg_route_grouped_r64(n,tx,self0,nself,c,r2,offsets,nb,centers,radii2,counts,ids,info,width,balls)
    integer(c_int), intent(in) :: n,self0,nself,nb,width
    real(dp), intent(in) :: tx(3,n),c(3),centers(3,nb),radii2(nb),r2
    integer(c_int), intent(in) :: offsets(5)
    integer(c_int), intent(out) :: counts(6),ids(n),info
    real(dp), intent(in), optional :: balls(:,:)
    integer :: ng
    info=1
    counts=0
    if(n<0.or.self0<0.or.nself<0.or.nself>n.or.nb<4)return
    if(self0>n-nself)return
    if(offsets(1)/=0.or.offsets(5)/=nb.or.any(offsets(2:)<=offsets(:4)))return
    if(.not.ieee_is_finite(r2).or.r2<=0.or..not.all(ieee_is_finite(c)))return
    if(.not.all(ieee_is_finite(centers)).or..not.all(ieee_is_finite(radii2)).or.any(radii2<0))return
    if(width<=0)return
    ng=n/width+min(1,mod(n,width))
    if(present(balls))then
      if(any(shape(balls)/=[4,ng]))return
      if(.not.all(ieee_is_finite(balls)).or.any(balls(4,:)<0))return
    end if
    ! For each target the first level whose balls all exclude it, by the loop in the platform's folder.
    call pg16_route_grouped_r64(n,tx,self0,nself,c,r2,offsets,centers,radii2,counts,ids,info,width,balls)
  end subroutine

  ! Build source-major lists for any subset of the sources. The target IDs
  ! and optional enclosing balls always refer to the full target array.
  ! Keep one dense scratch row, plus only the active IDs of each source.
  subroutine pg_build_batch_r64(tx,self0,nself,c,r2,levels,centers,radii2,b,info,width,balls)
    real(dp), intent(in) :: tx(:,:),c(:,:),r2(:),centers(:,:,:),radii2(:,:)
    integer(c_int), intent(in) :: self0(:),nself(:),levels(5)
    type(pg_batch), intent(out) :: b
    integer(c_int), intent(out) :: info
    integer(c_int), intent(in), optional :: width
    real(dp), intent(in), optional :: balls(:,:)
    type row
      integer(c_int),allocatable :: ids(:)
    end type
    type(row),allocatable :: rows(:)
    integer(c_int),allocatable :: ids(:)
    integer(c_int) :: count(6),p,n,nb,w,i,l,k
    integer(int64) :: a,z,m
    info=1
    n=size(tx,2)
    nb=size(radii2,1)
    p=size(r2)
    if(p<1.or.4_int64*p>huge(p).or.size(tx,1)/=3)return
    if(size(self0)/=p.or.size(nself)/=p.or.any(shape(c)/=[3,p]))return
    if(any(shape(centers)/=[3,nb,p]).or.size(radii2,2)/=p)return
    if(present(balls).and..not.present(width))return
    w=max(1,n)
    if(present(width))w=width
    b%targets=n
    allocate(rows(p),ids(n),b%mid_ptr(0:4*p),b%close_ptr(0:p))
    b%mid_ptr(0)=0
    b%close_ptr(0)=0
    do i=1,p
      call pg_route_grouped_r64(n,tx,self0(i),nself(i),c(:,i),r2(i),levels,nb,centers(:,:,i), &
           radii2(:,i),count,ids,info,w,balls)
      if(info/=0)return
      rows(i)%ids=ids(:sum(count))
      do l=1,4
        k=4*(i-1)+l
        b%mid_ptr(k)=b%mid_ptr(k-1)+count(l)
      end do
      b%close_ptr(i)=b%close_ptr(i-1)+count(5)+count(6)
    end do
    allocate(b%mid_ids(b%mid_ptr(4*p)),b%close_ids(b%close_ptr(p)),b%self(b%close_ptr(p)))
    b%self=.false.
    do i=1,p
      a=b%mid_ptr(4*i-4)
      z=b%mid_ptr(4*i)
      m=z-a
      b%mid_ids(a+1:z)=rows(i)%ids(:m)
      a=b%close_ptr(i-1)
      z=b%close_ptr(i)
      b%close_ids(a+1:z)=rows(i)%ids(m+1:)
      b%self(z-nself(i)+1:z)=.true.
    end do
  end subroutine
end module
