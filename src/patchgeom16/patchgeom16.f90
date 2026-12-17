! Operator-independent geometry and routing for oriented triangular patches.
! Extracted from rrq-v2 benchmarks/sphere_solid_angle at 2720f01.
module patchgeom16
  use iso_fortran_env, only: int64
  use iso_c_binding, only: dp=>c_double, c_int
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: pg16_upsample_r64, pg16_har_r64, pg16_subdivide_r64, pg16_child_r64
  public :: pg16_nodes_r64, pg16_edges_r64, pg16_bounds_r64, pg16_candidate_r64
  public :: pg16_target_balls_r64, pg16_route_grouped_r64
  public :: pg16_level_r64, pg16_route_r64, pg16_map

  public :: pg16_build_batch_r64
  type, public :: pg16_batch
    integer(c_int) :: targets=0
    ! Offsets start at zero. mid_ptr has four segments per source.
    integer(int64), allocatable :: mid_ptr(:),close_ptr(:)
    integer(c_int), allocatable :: mid_ids(:),close_ids(:)
    logical, allocatable :: self(:)
  end type

#ifdef PATCHGEOM16_LINUX_X86
  interface
    integer(c_int) function pg16_use_avx2() bind(C)
      import c_int
    end function
    subroutine pg16_interpolate_avx2(m,p,src,geo) bind(C)
      import c_int,dp
      integer(c_int),value :: m
      real(dp),intent(in) :: p(m,136),src(136,9)
      real(dp),intent(out) :: geo(m,9)
    end subroutine
    integer(c_int) function pg16_classify_avx2(n,tx,self0,nself,c,r2,offsets,centers,radii2,counts,ids,width,balls) bind(C)
      import c_int,dp
      integer(c_int),value :: n,self0,nself,width
      real(dp),value :: r2
      integer(c_int),intent(in) :: offsets(5)
      real(dp),intent(in) :: tx(3,*),c(3),centers(3,*),radii2(*)
      real(dp),intent(in),optional :: balls(4,*)
      integer(c_int),intent(out) :: counts(6),ids(*)
    end function
  end interface
#endif
  abstract interface
    pure subroutine pg16_map(u,v,x,du,dv,data)
      import dp
      real(dp), intent(in), optional :: data(:,:)
      real(dp), intent(in) :: u,v
      real(dp), intent(out) :: x(3),du(3),dv(3)
    end subroutine
  end interface
contains
  ! Screen the original source once. Children use the separate radius test.
  subroutine pg16_har_r64(map,flag,info,data,du,dv)
    procedure(pg16_map), optional :: map
    real(dp), intent(in), optional :: du(3,3),dv(3,3)
    logical, intent(out) :: flag
    integer, intent(out) :: info
    real(dp), intent(in), optional :: data(:,:)
    real(dp), parameter :: corners(2,3)=reshape([0,0,1,0,0,1],[2,3])
    real(dp), parameter :: limit=cos(55._dp*acos(-1._dp)/180)
    real(dp) :: x(3,3),n(3,3),sw(3)
    integer :: j
    flag=.false.
    info=1
    if(present(map))then
      call pg16_nodes_r64(map,corners,[1._dp,1._dp,1._dp],x,n,sw,info,data)
      if(info/=0)return
    else
      if(.not.present(du).or..not.present(dv))return
      do j=1,3
        if(.not.surface_element(du(:,j),dv(:,j),1._dp,n(:,j),sw(j)))return
      end do
      info=0
    end if
    flag=min(dot_product(n(:,1),n(:,2)),dot_product(n(:,2),n(:,3)),dot_product(n(:,3),n(:,1)))<=limit
  end subroutine

  ! The live geometry and the reference interpolation exporter share this
  ! exact split. Branches 2*e-1 and 2*e replace the start and end of edge e.
  pure function pg16_child_r64(v,branch) result(child)
    real(dp), intent(in) :: v(2,3)
    integer(c_int), intent(in) :: branch
    real(dp) :: child(2,3)
    real(dp), parameter :: alpha=0.4516_dp
    integer :: a,b
    if(branch<1.or.branch>6)error stop "pg16_child_r64: invalid branch"
    b=(branch+1)/2
    a=mod(b+1,3)+1
    child=v
    child(:,merge(a,b,mod(branch,2)==1))=(1-alpha)*v(:,a)+alpha*v(:,b)
  end function

  ! Subdivide one flagged source in the original reference triangle. A leaf
  ! replaces one endpoint of the directed longest chord, preserving orientation.
  ! path is a reusable interpolation table index, independent of the CAD map.
  subroutine pg16_subdivide_r64(map,uv,max_depth,nleaf,vertices,path,eta,info,data,self_uv,owner, &
       vr,transfer,corner_rows)
    procedure(pg16_map), optional :: map
    real(dp), intent(in), optional :: vr(:,:),transfer(:,:,:),corner_rows(:,:)
    real(dp), intent(in) :: uv(:,:)
    integer, intent(in) :: max_depth
    integer, intent(out) :: nleaf,path(4),info
    real(dp), intent(out) :: vertices(2,3,4),eta(4)
    real(dp), intent(in), optional :: data(:,:),self_uv(:,:)
    integer, intent(out), optional :: owner(:)
    real(dp) :: x(3,size(uv,2)),center(3),r2,r2_root,corner(3,3),length2(3)
    real(dp) :: du(3),dv(3),p(2),line(2),side
    integer :: i,j,k,e,c,depth(4),base
    info=1
    nleaf=0
    if(max_depth<0.or.max_depth>2.or.size(uv,1)/=2.or.size(uv,2)==0)return
    if(.not.all(ieee_is_finite(uv)))return
    if(.not.present(map))then
      if(.not.present(vr).or..not.present(transfer).or..not.present(corner_rows))return
      k=size(uv,2)
      if(any(shape(vr)/=[3,k]).or.any(shape(transfer)/=[k,k,42]).or.any(shape(corner_rows)/=[3,k]))return
    end if
    if(present(self_uv).neqv.present(owner))return
    if(present(self_uv))then
      if(size(self_uv,1)/=2.or.size(self_uv,2)/=size(owner))return
      if(.not.all(ieee_is_finite(self_uv)))return
      if(any(self_uv<0).or.any(sum(self_uv,dim=1)>1))return
      owner=1
    end if
    vertices=0
    vertices(:,:,1)=reshape([0,0,1,0,0,1],[2,3])
    path=0
    depth=0
    eta=0
    eta(1)=1
    nleaf=1
    if(max_depth==0)then
      info=0
      return
    end if

    r2_root=0
    i=1
    do while(i<=nleaf)
      associate(v=>vertices(:,:,i))
        if(present(map))then
          do j=1,size(uv,2)
            p=v(:,1)+uv(1,j)*(v(:,2)-v(:,1))+uv(2,j)*(v(:,3)-v(:,1))
            call map(p(1),p(2),x(:,j),du,dv,data)
          end do
        else
          ! Only differences enter the radius and chord tests.
          x=vr-spread(vr(:,1),2,size(uv,2))
          if(path(i)>0)x=matmul(x,transpose(transfer(:,:,path(i))))
        end if
        if(.not.all(ieee_is_finite(x)))return
        ! Center relative to a local origin for translated CAD models.
        center=x(:,1)
        x=x-spread(center,2,size(x,2))
        center=sum(x,dim=2)/size(x,2)
        r2=maxval(sum((x-spread(center,2,size(x,2)))**2,dim=1))
        if(.not.ieee_is_finite(r2).or.r2<=0)return
        if(depth(i)==0)r2_root=r2
        eta(i)=r2/r2_root
        ! A returned eta > 1/2 identifies a leaf stopped by the depth budget.
        if(eta(i)<=0.5_dp.or.depth(i)==max_depth)then
          i=i+1
          cycle
        end if

        if(present(map))then
          do j=1,3
            call map(v(1,j),v(2,j),corner(:,j),du,dv,data)
          end do
        else
          corner=matmul(x,transpose(corner_rows))
        end if
        do j=1,3
          k=mod(j+1,3)+1
          length2(j)=sum((corner(:,j)-corner(:,k))**2)
        end do
        if(.not.all(ieee_is_finite(length2)).or.minval(length2)<=0)return
        e=maxloc(length2,dim=1)
        c=mod(e,3)+1
        nleaf=nleaf+1
        vertices(:,:,nleaf)=pg16_child_r64(v,2*e)
        v=pg16_child_r64(v,2*e-1)
        if(present(self_uv))then
          line=vertices(:,e,nleaf)-v(:,c)
          do j=1,size(owner)
            if(owner(j)/=i)cycle
            p=self_uv(:,j)-v(:,c)
            side=line(1)*p(2)-line(2)*p(1)
            ! The interior self formula is undefined on a new shared edge.
            if(abs(side)<=16*epsilon(side))then
              info=2
              return
            end if
            if(side<0)owner(j)=nleaf
          end do
        end if
        depth(i)=depth(i)+1
        depth(nleaf)=depth(i)
        base=6*path(i)+2*(e-1)
        path(i)=base+1
        path(nleaf)=base+2
      end associate
    end do
    info=0
  end subroutine

  ! Both VR and mid rules use the reference triangle of area 1/2.
  subroutine pg16_nodes_r64(map,uv,weight,x,normal,sw,info,data,triangle)
    procedure(pg16_map) :: map
    real(dp), intent(in), optional :: data(:,:)
    real(dp), intent(in) :: uv(:,:),weight(:)
    real(dp), intent(out) :: x(:,:),normal(:,:),sw(:)
    integer, intent(out) :: info
    real(dp), intent(in), optional :: triangle(2,3)
    real(dp) :: a(3),b(3),u(2),v(2),p(2),du(3),dv(3)
    integer :: j,m
    info=1
    m=size(weight)
    if(m<1.or.any(shape(uv)/=[2,m]).or.any(shape(x)/=[3,m]))return
    if(any(shape(normal)/=[3,m]).or.size(sw)/=m)return
    if(present(triangle))then
      u=triangle(:,2)-triangle(:,1)
      v=triangle(:,3)-triangle(:,1)
    end if
    do j=1,m
      if(present(triangle))then
        p=triangle(:,1)+uv(1,j)*u+uv(2,j)*v
        call map(p(1),p(2),x(:,j),du,dv,data)
        a=u(1)*du+u(2)*dv
        b=v(1)*du+v(2)*dv
      else
        call map(uv(1,j),uv(2,j),x(:,j),a,b,data)
      end if
      if(.not.all(ieee_is_finite(x(:,j))))return
      if(.not.surface_element(a,b,weight(j),normal(:,j),sw(j)))return
    end do
    info=0
  end subroutine

  ! One VR16 patch and one level. Each row of p uses the same reference
  ! node as weight and the density interpolation at this level.
  subroutine pg16_upsample_r64(sx,du,dv,p,weight,x,normal,sw,info)
    real(dp), intent(in) :: sx(:,:),du(:,:),dv(:,:),p(:,:),weight(:)
    real(dp), intent(out) :: x(:,:),normal(:,:),sw(:)
    integer, intent(out) :: info
    real(dp) :: source(136,9)
    real(dp), allocatable :: geo(:,:)
    integer :: m,j
    info=1
    m=size(weight)
    if(m<1.or.any(shape(p)/=[m,136]))return
    if(any(shape(sx)/=[3,136]).or.any(shape(du)/=[3,136]).or.any(shape(dv)/=[3,136]))return
    if(any(shape(x)/=[3,m]).or.any(shape(normal)/=[3,m]).or.size(sw)/=m)return
    ! Rows reproduce constants up to roundoff. Interpolate displacements
    ! to avoid multiplying the global translation by that row-sum error.
    do j=1,136
      source(j,1:3)=sx(:,j)-sx(:,1)
    end do
    source(:,4:6)=transpose(du)
    source(:,7:9)=transpose(dv)
    if(.not.all(ieee_is_finite(source)))return
    allocate(geo(m,9))
#ifdef PATCHGEOM16_LINUX_X86
    if(pg16_use_avx2()/=0.and.is_contiguous(p))then
      call pg16_interpolate_avx2(m,p,source,geo)
    else
#endif
      geo=matmul(p,source)
#ifdef PATCHGEOM16_LINUX_X86
    end if
#endif
    if(.not.all(ieee_is_finite(geo)))return
    do j=1,m
      x(:,j)=sx(:,1)+geo(j,1:3)
      if(.not.all(ieee_is_finite(x(:,j))))return
      if(.not.surface_element(geo(j,4:6),geo(j,7:9),weight(j),normal(:,j),sw(j)))return
    end do
    info=0
  end subroutine

  subroutine upsample_c(m,sx,du,dv,p,weight,x,normal,sw,info) bind(C,name='pg16_upsample_r64')
    integer(c_int),value :: m
    real(dp),intent(in) :: sx(3,136),du(3,136),dv(3,136),p(m,136),weight(m)
    real(dp),intent(out) :: x(3,m),normal(3,m),sw(m)
    integer(c_int),intent(out) :: info
    call pg16_upsample_r64(sx,du,dv,p,weight,x,normal,sw,info)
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

  ! Edge e ends at vertex e. The parameter t runs from -1 to 1.
  subroutine pg16_edges_r64(map,t,x,dx,ends,info,data,triangle)
    procedure(pg16_map) :: map
    real(dp), intent(in), optional :: data(:,:)
    real(dp), intent(in) :: t(:)
    real(dp), intent(out) :: x(:,:,:),dx(:,:,:),ends(3,2,3)
    integer, intent(out) :: info
    real(dp), intent(in), optional :: triangle(2,3)
    real(dp) :: vertices(2,3)
    real(dp) :: a(3),b(3),half(2),uv(2)
    integer :: j,e,k
    info=1
    if(size(t)<1.or.any(shape(x)/=[3,size(t),3]).or.any(shape(dx)/=shape(x)))return
    if(.not.all(ieee_is_finite(t)).or.any(abs(t)>1))return
    vertices=reshape([0,0,1,0,0,1],[2,3])
    if(present(triangle))vertices=triangle
    do e=1,3
      k=mod(e+1,3)+1
      call map(vertices(1,k),vertices(2,k),ends(:,1,e),a,b,data)
      call map(vertices(1,e),vertices(2,e),ends(:,2,e),a,b,data)
      half=(vertices(:,e)-vertices(:,k))/2
      do j=1,size(t)
        uv=vertices(:,k)+(1+t(j))*half
        call map(uv(1),uv(2),x(:,j,e),a,b,data)
        dx(:,j,e)=half(1)*a+half(2)*b
      end do
    end do
    if(all(ieee_is_finite(x)).and.all(ieee_is_finite(dx)).and.all(ieee_is_finite(ends)))info=0
  end subroutine

  ! The first rule supplies the patch area. The center is the unweighted VR mean.
  subroutine pg16_candidate_r64(vr,sw1,center,r2,info,l1_center,l1_r2)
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

  ! Offsets are zero based. Type 1 uses half the area for the radius floor.
  subroutine pg16_bounds_r64(x,sw,offsets,types,centers,radii2,info)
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

  ! First level for which the target is outside every ball. Level 5 means near.
  pure integer function pg16_level_r64(tx,offsets,centers,radii2) result(level)
    real(dp), intent(in) :: tx(3),centers(:,:),radii2(:)
    integer(c_int), intent(in) :: offsets(5)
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

  ! One source. A pair outside the candidate sphere is far unless explicitly
  ! marked self. Two scans keep target IDs stable without an N-sized label array.
  subroutine pg16_route_r64(n,tx,self0,nself,c,r2,offsets,nb,centers,radii2,counts,ids,info) bind(C)
    integer(c_int), value :: n,self0,nself,nb
    real(dp), intent(in) :: tx(3,n),c(3),centers(3,nb),radii2(nb)
    real(dp), value :: r2
    integer(c_int), intent(in) :: offsets(5)
    integer(c_int), intent(out) :: counts(6),ids(n),info
    call pg16_route_grouped_r64(n,tx,self0,nself,c,r2,offsets,nb,centers,radii2,counts,ids,info,max(n,1))
  end subroutine

  ! Precompute once across all sources. Each consecutive group has width
  ! targets, except the last group which may be shorter. Store unsquared radii.
  subroutine pg16_target_balls_r64(tx,width,balls,info)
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

  subroutine pg16_route_grouped_r64(n,tx,self0,nself,c,r2,offsets,nb,centers,radii2,counts,ids,info,width,balls)
    integer(c_int), intent(in) :: n,self0,nself,nb,width
    real(dp), intent(in) :: tx(3,n),c(3),centers(3,nb),radii2(nb),r2
    integer(c_int), intent(in) :: offsets(5)
    integer(c_int), intent(out) :: counts(6),ids(n),info
    real(dp), intent(in), optional :: balls(:,:)
    integer :: g,ng,a,b
    integer :: i,l,pass,cursor(6)
    real(dp) :: d(3)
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
#ifdef PATCHGEOM16_LINUX_X86
    if(pg16_use_avx2()/=0.and.n>0)then
      info=pg16_classify_avx2(n,tx,self0,nself,c,r2,offsets,centers,radii2,counts,ids,width,balls)
      return
    end if
#endif
    do pass=1,2
      cursor(1)=0
      do l=2,6
        cursor(l)=cursor(l-1)+counts(l-1)
      end do
      do g=1,ng
        a=(g-1)*width+1
        b=a-1+min(width,n-(a-1))
        if(present(balls).and.(nself==0.or.b<=self0.or.a>self0+nself))then
          d=balls(:3,g)-c
          if(dot_product(d,d)>(sqrt(r2)+balls(4,g))**2*(1+1e-14_dp))cycle
        end if
        do i=a,b
          if(pass==1.and..not.all(ieee_is_finite(tx(:,i))))return
          if(i>self0.and.i<=self0+nself)then
            l=6
          else
            d=tx(:,i)-c
            if(dot_product(d,d)>=r2)cycle
            l=pg16_level_r64(tx(:,i),offsets,centers,radii2)
          end if
          if(pass==1)then
            counts(l)=counts(l)+1
          else
            cursor(l)=cursor(l)+1
            ids(cursor(l))=i-1
          end if
        end do
      end do
    end do
    info=0
  end subroutine

  ! Build source-major lists for any subset of the sources. The target IDs
  ! and optional enclosing balls always refer to the full target array.
  ! Keep one dense scratch row, plus only the active IDs of each source.
  subroutine pg16_build_batch_r64(tx,self0,nself,c,r2,levels,centers,radii2,b,info,width,balls)
    real(dp), intent(in) :: tx(:,:),c(:,:),r2(:),centers(:,:,:),radii2(:,:)
    integer(c_int), intent(in) :: self0(:),nself(:),levels(5)
    type(pg16_batch), intent(out) :: b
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
      call pg16_route_grouped_r64(n,tx,self0(i),nself(i),c(:,i),r2(i),levels,nb,centers(:,:,i), &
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
