! On-surface Laplace double layer on the unit sphere. Build and run from
! test/rrq16 with make -f Makefile.rrq16.
program lap3ddlp
  use iso_fortran_env, only: dp => real64, real128, int64, output_unit
  use ieee_arithmetic, only: ieee_is_finite
  use patchgeom16, only: pg16_batch, pg16_upsample_r64, pg16_bounds_r64, &
       pg16_candidate_r64, pg16_build_batch_r64
  use lp16_regions_mod, only: interpolate
  use lp16_lap3d_mod, only: lp16_lap3ddlp_direct_r64
  use lp16_lap3d_close_mod, only: lp16_vr16_reference_r64, lp16_build_closepanel_precomp_r64, &
       lp16_lap3ddlp_closepanel_r64
  use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
  implicit none

  integer, parameter :: grid=8, nv=136, np=12*grid**2, nt=nv*np
  integer(int64), parameter :: gl=RRQ_EDGE_ORDER, nq(4)=gl*[1,4,8,16], ne=sum(nq)
  integer, parameter :: mid(0:4)=[0,171,769,2989,9224], levels(0:4)=[0,1,4,14,44], nm=mid(4)
  real(dp), parameter :: tolerance=5.e-12_dp

  type panel
    real(dp) :: x(3,nv), normal(3,nv), weight(nv), sigma(nv)
    real(dp) :: mx(3,nm), mn(3,nm), mw(nm), rho(nm)
  end type
  type(panel), allocatable :: src(:)
  type(pg16_batch) :: batch
  real(dp) :: uv(2,nv), vr_w(nv), corners(3,nv), mid_w(nm), mid_p(nm,nv)
  integer(int64) :: offsets(45), types(44)
  real(dp) :: edge_p(3*gl,nv), edge_dp(3*gl,nv), t(gl), w(gl), leg(gl,gl), hi(gl,gl), lo(gl,gl)
  real(dp) :: wp(ne), refine(ne,gl)
  real(dp) :: tx(3,nt), exact(nt), pot(nt), contribution(nt)
  real(dp) :: refxy(2,nv), zref_inv(nv,nv), dxi(nv,nv), deta(nv,nv), poly2(nv,6)
  integer :: p, info
  integer(int64) :: rate, start, finish, prep_ticks, eval_ticks
  real(dp) :: max_abs, rms

  print '(a,i0,a,i0,a,i0,a,i0,a,i0,a)', 'Laplace DLP, sphere ',grid,'x',grid,', VR16, GL',gl, &
       ', FP64: ',np,' patches, ',nt,' targets'
  call system_clock(count_rate=rate)
  call show_progress('Loading quadrature rules...')
  call read_rules()
  allocate(src(np))
  call build_sphere()

  call show_progress('Mid, near and self',0)
  pot=0
  eval_ticks=0
  call system_clock(start)
  call lp16_vr16_reference_r64(uv,refxy,zref_inv,dxi,deta,poly2,info)
  if (info/=0) error stop 'VR16 reference construction failed'
  call system_clock(finish)
  prep_ticks=finish-start

  ! Only one density is applied. Reuse the fit workspace one patch at a time.
  do p=1,np
    call apply_panel(p,src(p))
    call show_progress('Mid, near and self',p)
  end do
  print '(2a,f10.4,a)', achar(13),'Mid, near and self   ', real(eval_ticks,dp)/rate, ' s'
  flush(output_unit)

  ! Preserve the reference accumulation order. Add far interactions last.
  call system_clock(start)
  call add_far_field(start)
  call system_clock(finish)
  print '(a,f10.4,a)', 'Far field            ', real(finish-start,dp)/rate, ' s'
  if (.not.all(ieee_is_finite(pot))) error stop 'Nonfinite potential'
  max_abs=maxval(abs(pot-exact))
  rms=norm2(pot-exact)/sqrt(real(nt,dp))
  print '(a,es17.10)', 'Max absolute error   ', max_abs
  print '(a,es17.10)', 'RMS error            ', rms
  if (.not.(max_abs<=tolerance)) error stop 'Sphere DLP error above tolerance'
  print '(a,es9.2)', 'PASS, max absolute error <= ', tolerance

contains

  ! Refresh a single terminal line at stage changes and about once a second.
  subroutine show_progress(label,done)
    character(*), intent(in) :: label
    integer, optional, intent(in) :: done
    integer(int64), save :: last_report=0
    integer(int64) :: now
    character(32) :: line

    call system_clock(now)
    line=label
    if (present(done)) then
      if (done>0 .and. done<np .and. now-last_report<rate) return
      write(line,'(a,1x,i4,a,i0)') label,done,' / ',np
    end if
    write(output_unit,'(2a)',advance='no') achar(13),line
    flush(output_unit)
    last_report=now
  end subroutine

  subroutine read_rules()
    integer :: u, i, j, l
    integer(int64) :: header(5), order, a, b
    real(dp) :: xyz(9), mid_uv(2,nm), param(maxval(nq)), skip(24*maxval(nq))
    character(32) :: path
    save :: mid_uv, skip

    open(newunit=u,file='linepot16/data/source_geometry.txt',status='old',action='read')
    read(u,*)
    do j=1,nv
      read(u,*) i,uv(:,j),xyz,vr_w(j)
      if (i/=j) error stop 'Unexpected VR16 node order'
    end do
    close(u)
    open(newunit=u,file='corners.bin',access='stream',form='unformatted',status='old',action='read')
    do i=1,3
      read(u) corners(i,:)
    end do
    close(u)

    open(newunit=u,file='surface_rules.bin',access='stream',form='unformatted',status='old',action='read')
    do l=1,4
      a=mid(l-1)+1
      b=mid(l)
      i=levels(l-1)+1
      j=levels(l)
      read(u) header(:2)
      if (header(1)/=b-a+1 .or. header(2)/=j-i+1) error stop 'Unexpected mid rule dimensions'
      read(u) mid_uv(:,a:b),mid_w(a:b),offsets(i:j+1),types(i:j),mid_p(a:b,:)
      offsets(i:j+1)=offsets(i:j+1)+mid(l-1)
    end do
    close(u)

    ! The exporter writes GL16 then GL24, each with a header and two matrices.
    open(newunit=u,file='edge_rules.bin',access='stream',form='unformatted',status='old',action='read')
    read(u) order
    if (order/=16) error stop 'Unexpected edge rule layout'
    if (gl==24) read(u,pos=1+8*(1+6*16*nv)) order
    if (order/=gl) error stop 'Missing requested edge rule'
    read(u) edge_p,edge_dp
    close(u)
    write(path,'(a,i0,a)') 'solidangle16/GL',gl,'_asvestas.bin'
    open(newunit=u,file=path,access='stream',form='unformatted',status='old',action='read')
    read(u) header(:4),skip(:3),t,w,leg
    if (header(2)/=gl) error stop 'Unexpected solid angle rule'
    close(u)
    call rsqrt_pow_integrals_prepare_gl_transform_r64(gl,t,hi,lo)

    do l=1,4
      a=sum(nq(:l-1))+1
      b=sum(nq(:l))
      write(path,'(a,i0,a,i0,a)') 'linepot16/data/GL',gl,'_L',l,'.bin'
      open(newunit=u,file=path,access='stream',form='unformatted',status='old',action='read')
      read(u) header
      if (header(2)/=gl.or.header(4)/=nq(l)) error stop 'Unexpected edge refinement rule'
      read(u) param(:nq(l)),wp(a:b),skip(:24*nq(l)),refine(a:b,:)
      close(u)
    end do
  end subroutine

  ! For the outward normal, the principal-value eigenvalue of D on a
  ! spherical harmonic of degree l is -1/(2*(2*l+1)).
  pure subroutine density_and_exact(x,sigma,value)
    real(dp), intent(in) :: x(3)
    real(dp), intent(out) :: sigma,value
    real(dp), parameter :: axis(3)=real([1,2,3]/sqrt(14._real128),dp)
    real(dp), parameter :: coeff(0:8)=[1._dp,.7_dp,-.6_dp,.5_dp,-.45_dp,.4_dp,-.35_dp,.3_dp,-.25_dp]
    real(dp) :: pol(0:8), c
    integer :: l

    c=dot_product(axis,x)
    pol(0)=1
    pol(1)=c
    do l=1,7
      pol(l+1)=((2*l+1)*c*pol(l)-l*pol(l-1))/(l+1)
    end do
    sigma=sum(coeff*pol)
    value=0
    do l=0,8
      value=value-coeff(l)*pol(l)/(2*(2*l+1))
    end do
  end subroutine

  subroutine build_sphere()
    integer :: face, side, i, j, k, q, node, first(np), width(np), status
    real(dp) :: st(2,3), vertices(3,3), centers(3,44,np), radii2(44,np), c(3,np), r2(np)
    save :: centers, radii2, c

    ! Each square on a cube face gives two outward-oriented triangles.
    q=0
    call show_progress('Preparing patches',q)
    do face=1,3
      do side=1,-1,-2
        do j=0,grid-1
          do i=0,grid-1
            do k=0,1
              q=q+1
              st=-1+(2._dp/grid)*reshape([i+k,j+k,i+1-k,j+k,i+k,j+1-k],[2,3])
              vertices(1,:)=side
              vertices(2,:)=st(1,:)
              vertices(3,:)=side*st(2,:)
              first(q)=(q-1)*nv
              call map_panel(cshift(vertices,1-face,1),src(q),centers(:,:,q),radii2(:,q),c(:,q),r2(q))
              tx(:,first(q)+1:first(q)+nv)=src(q)%x
              do node=1,nv
                call density_and_exact(src(q)%x(:,node),src(q)%sigma(node),exact(first(q)+node))
              end do
              call show_progress('Preparing patches',q)
            end do
          end do
        end do
      end do
    end do
    call show_progress('Routing targets...')
    width=nv
    call pg16_build_batch_r64(tx,first,width,c,r2,levels,centers,radii2,batch,status)
    if (status/=0) error stop 'Target classification failed'
    if (count(batch%self)/=nt) error stop 'Expected one self interaction per target'
  end subroutine

  subroutine map_panel(v,s,centers,radii2,c,r2)
    real(dp), intent(in) :: v(3,3)
    type(panel), intent(out) :: s
    real(dp), intent(out) :: centers(3,44),radii2(44),c(3),r2
    real(dp) :: a(3),b(3),y(3),du(3,nv),dv(3,nv),jac
    integer :: j,status

    a=v(:,2)-v(:,1)
    b=v(:,3)-v(:,1)
    do j=1,nv
      y=v(:,1)+uv(1,j)*a+uv(2,j)*b
      s%x(:,j)=y/norm2(y)
      associate(x=>s%x(:,j),u=>du(:,j),d=>dv(:,j),normal=>s%normal(:,j))
        u=(a-x*dot_product(x,a))/norm2(y)
        d=(b-x*dot_product(x,b))/norm2(y)
        normal=[u(2)*d(3)-u(3)*d(2),u(3)*d(1)-u(1)*d(3),u(1)*d(2)-u(2)*d(1)]
        jac=norm2(normal)
        if (.not.(jac>0)) error stop 'Degenerate sphere panel'
        normal=normal/jac
        s%weight(j)=vr_w(j)*jac
      end associate
    end do
    call pg16_upsample_r64(s%x,du,dv,mid_p,mid_w,s%mx,s%mn,s%mw,status)
    if (status/=0) error stop 'Mid geometry failed'
    call pg16_bounds_r64(s%mx,s%mw,int(offsets),int(types),centers,radii2,status)
    if (status/=0) error stop 'Subregion bounds failed'
    call pg16_candidate_r64(s%x,s%mw(:mid(1)),c,r2,status,centers(:,1),radii2(1))
    if (status/=0) error stop 'Candidate sphere failed'
  end subroutine

  subroutine apply_panel(q,s)
    integer, intent(in) :: q
    type(panel), intent(inout) :: s
    real(dp) :: dx(3,nv), vertex(3,3), edge(3,ne,3), deriv(3,ne,3)
    real(dp) :: qhat(3), frame(13), md(4*nv,4*nv), lu(nv,nv,4), fm(nv,nv)
    real(dp) :: local_edge(3,3*gl), local_deriv(3,3*gl), basis(3*gl,900), values(3*gl,304)
    integer :: pivots(nv), e, l, k
    integer(int64) :: a,b,t0,t1,t2
    integer, allocatable :: ids(:)
    logical, parameter :: if_lu=.false.
    save :: md, lu, fm, basis, values

    call system_clock(t0)
    ! Interpolate differences relative to a VR node to reduce cancellation.
    dx=s%x-spread(s%x(:,1),2,nv)
    vertex=spread(s%x(:,1),2,3)+matmul(dx,transpose(corners))
    do e=1,3
      a=(e-1)*gl+1
      b=e*gl
      edge(:,:gl,e)=matmul(dx,transpose(edge_p(a:b,:)))
      deriv(:,:gl,e)=matmul(dx,transpose(edge_dp(a:b,:)))
      edge(:,gl+1:,e)=matmul(edge(:,:gl,e),transpose(refine(gl+1:,:)))
      deriv(:,gl+1:,e)=matmul(deriv(:,:gl,e),transpose(refine(gl+1:,:)))
      edge(:,:,e)=edge(:,:,e)+spread(s%x(:,1),2,ne)
    end do
    call lp16_build_closepanel_precomp_r64(s%x,s%normal,s%weight,vertex,gl,nq,edge,deriv, &
         qhat,frame,md,if_lu,lu,pivots,fm,local_edge,local_deriv,basis,values)
    call system_clock(t1)

    s%rho=interpolate(mid_p,s%sigma,.false.)
    do l=1,4
      k=4*(q-1)+l
      a=batch%mid_ptr(k-1)+1
      b=batch%mid_ptr(k)
      if (b>=a) call add_direct(s,l,1+batch%mid_ids(a:b))
    end do
    a=batch%close_ptr(q-1)+1
    b=batch%close_ptr(q)
    ids=1+batch%close_ids(a:b)
    call lp16_lap3ddlp_closepanel_r64(size(ids,kind=int64),tx(:,ids),batch%self(a:b), &
         s%x,s%normal,s%weight,vertex,gl,nq,edge,deriv,qhat,frame,md,if_lu,lu,pivots,fm, &
         local_edge,local_deriv,basis,values,t,w,leg,hi,lo,wp,refine,contribution, &
         sigma=s%sigma,fit_method=2,refxy=refxy,zref_inv=zref_inv,dxi=dxi,deta=deta,poly2=poly2, &
         use_remainder=.true.)
    pot(ids)=pot(ids)+contribution(:size(ids))
    call system_clock(t2)
    prep_ticks=prep_ticks+t1-t0
    eval_ticks=eval_ticks+t2-t1
  end subroutine

  subroutine add_direct(s,l,ids)
    type(panel), intent(in) :: s
    integer, intent(in) :: l,ids(:)
    integer(int64) :: a,b

    if (size(ids)==0) return
    a=mid(l-1)+1
    b=mid(l)
    call lp16_lap3ddlp_direct_r64(size(ids,kind=int64),tx(:,ids),b-a+1,s%mx(:,a:b),s%mn(:,a:b), &
         s%mw(a:b),s%rho(a:b),contribution)
    pot(ids)=pot(ids)+contribution(:size(ids))
  end subroutine

  subroutine add_far_field(far_start)
    integer(int64), intent(in) :: far_start
    integer(int64) :: now,last_report
    logical :: far(nt)
    integer :: q,k,all_ids(nt)
    save :: all_ids, far

    last_report=far_start
    all_ids=[(k,k=1,nt)]
    do q=1,np
      far=.true.
      far(1+batch%mid_ids(batch%mid_ptr(4*q-4)+1:batch%mid_ptr(4*q)))=.false.
      far(1+batch%close_ids(batch%close_ptr(q-1)+1:batch%close_ptr(q)))=.false.
      call add_direct(src(q),1,pack(all_ids,far))
      call system_clock(now)
      if (now-last_report>=rate .or. q==np) then
        write(output_unit,'(2a,i5,a,i0,f8.1,a)',advance='no') achar(13),'Far field patches ',q,' / ',np, &
             real(now-far_start,dp)/rate,' s'
        flush(output_unit)
        last_report=now
      end if
    end do
    write(output_unit,'()')
  end subroutine
end program lap3ddlp
