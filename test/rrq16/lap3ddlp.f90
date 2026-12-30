! On-surface Laplace double layer on the unit sphere. Build and run from
! test/rrq16 with make -f Makefile.rrq16.
program lap3ddlp
  use iso_fortran_env, only: dp => real64, real128, int64, output_unit
  use ieee_arithmetic, only: ieee_is_finite
  use rrq_mod, only: rrq_tables, rrq_work, rrq_reference_r64, rrq_apply_r64
  use rrq16_mod, only: RRQ16_LAP3DDLP
  use patchgeom, only: pg_upsample_r64, pg_bounds_r64, pg_candidate_r64
  use lp_lap3d_mod, only: lp_lap3ddlp_direct_r64
#if RRQ_EDGE_ORDER == 24
  use quatapproximation_mod, only: bclaginterpweights_r64
  use lq_kernel_mod, only: bary_rows_r64
  use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
  use lp_lap3d_close_mod, only: lp_build_closepanel_precomp_r64, lp_lap3ddlp_closepanel_r64
#endif
  implicit none

  integer, parameter :: grid=8, nv=136, np=12*grid**2, nt=nv*np
  integer(int64), parameter :: gl=RRQ_EDGE_ORDER
  real(dp), parameter :: tolerance=5.e-12_dp

  type panel
    real(dp) :: x(3,nv), normal(3,nv), weight(nv), sigma(1,nv), du(3,nv), dv(3,nv)
    real(dp), allocatable :: mx(:,:), mn(:,:), mw(:), rho(:)
    real(dp) :: center(3), radius2, centers(3,4), radii2(4)
    integer, allocatable :: ids(:)
  end type
  type(panel), allocatable :: src(:)
  type(rrq_tables) :: ref
  type(rrq_work) :: work
  real(dp) :: tx(3,nt), exact(nt), pot(nt), contribution(1,nt)
  integer :: p, info
  integer(int64) :: rate, start, finish
  real(dp) :: max_abs, rms
#if RRQ_EDGE_ORDER == 24
  integer(int64), parameter :: segments(4)=[1,4,8,16], nq24(4)=gl*segments, ne=sum(nq24)
  real(dp) :: wparam24(ne), refine24(ne,gl), transform_hi24(gl,gl), transform_lo24(gl,gl)
  real(dp) :: edge_p24(3*gl,nv), edge_dp24(3*gl,nv)
#endif

  print '(a,i0,a,i0,a,i0,a,i0,a,i0,a)', 'Laplace DLP, sphere ',grid,'x',grid,', VR16, GL',gl, &
       ', FP64: ',np,' patches, ',nt,' targets'
  call system_clock(count_rate=rate)
  call show_progress('Generating quadrature rules...')
  call rrq_reference_r64(nv,ref,info)
  if (info/=0) error stop 'RRQ16 reference construction failed'
#if RRQ_EDGE_ORDER == 24
  call prepare_gl24()
#endif
  allocate(src(np))
  call build_sphere()

  call show_progress('Mid, near and self',0)
  pot=0
  call system_clock(start)
  do p=1,np
    call apply_panel(p,src(p))
    call show_progress('Mid, near and self',p)
  end do
  call system_clock(finish)
  print '(2a,f10.4,a)', achar(13),'Mid, near and self   ', real(finish-start,dp)/rate, ' s'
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
    integer :: face, side, i, j, k, q, node, first, ids(nt), nm
    real(dp) :: st(2,3), vertices(3,3), d(3)
    logical :: candidate(nt)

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
              first=(q-1)*nv
              call map_panel(cshift(vertices,1-face,1),src(q))
              tx(:,first+1:first+nv)=src(q)%x
              do node=1,nv
                call density_and_exact(src(q)%x(:,node),src(q)%sigma(1,node),exact(first+node))
              end do
              nm=size(src(q)%mw)
              call dgemv('N',nm,nv,1._dp,ref%r16%mid_p,size(ref%r16%mid_p,1),src(q)%sigma,1,0._dp,src(q)%rho,1)
              call show_progress('Preparing patches',q)
            end do
          end do
        end do
      end do
    end do
    call show_progress('Routing targets...')
    ids=[(i,i=1,nt)]
    do q=1,np
      do i=1,nt
        d=tx(:,i)-src(q)%center
        candidate(i)=dot_product(d,d)<src(q)%radius2
      end do
      candidate((q-1)*nv+1:q*nv)=.true.
      src(q)%ids=pack(ids,candidate)
    end do
  end subroutine

  subroutine map_panel(v,s)
    real(dp), intent(in) :: v(3,3)
    type(panel), intent(out) :: s
    real(dp) :: a(3),b(3),y(3),jac
    integer, parameter :: direct_levels=merge(1,2,gl==16)
    integer :: j,status,nm,nb

    a=v(:,2)-v(:,1)
    b=v(:,3)-v(:,1)
    do j=1,nv
      y=v(:,1)+ref%pg%uv(1,j)*a+ref%pg%uv(2,j)*b
      s%x(:,j)=y/norm2(y)
      associate(x=>s%x(:,j),u=>s%du(:,j),d=>s%dv(:,j),normal=>s%normal(:,j))
        u=(a-x*dot_product(x,a))/norm2(y)
        d=(b-x*dot_product(x,b))/norm2(y)
        normal=[u(2)*d(3)-u(3)*d(2),u(3)*d(1)-u(1)*d(3),u(1)*d(2)-u(2)*d(1)]
        jac=norm2(normal)
        if (.not.(jac>0)) error stop 'Degenerate sphere panel'
        normal=normal/jac
        s%weight(j)=ref%vr_w(j)*jac
      end associate
    end do
    ! The far field uses L1. The GL24 test also needs L2 for the direct pass.
    nm=int(ref%r16%mid(direct_levels))
    nb=int(ref%r16%levels(direct_levels))
    allocate(s%mx(3,nm),s%mn(3,nm),s%mw(nm),s%rho(nm))
    call pg_upsample_r64(s%x,s%du,s%dv,ref%r16%mid_p(:nm,:),ref%r16%mid_w(:nm),s%mx,s%mn,s%mw,status)
    if (status/=0) error stop 'Mid geometry failed'
    call pg_bounds_r64(s%mx,s%mw,int(ref%r16%offsets(:nb+1)),int(ref%r16%types(:nb)),s%centers(:,:nb),s%radii2(:nb),status)
    if (status/=0) error stop 'Subregion bounds failed'
    call pg_candidate_r64(s%x,s%mw(:ref%r16%mid(1)),s%center,s%radius2,status,s%centers(:,1),s%radii2(1))
    if (status/=0) error stop 'Candidate sphere failed'
  end subroutine

#if RRQ_EDGE_ORDER == 24
  subroutine prepare_gl24()
    real(dp) :: bary(gl), t(ne), bt(gl,ne)
    integer :: l, j, a, b, e, n
    associate(r=>ref%r16)
      call bclaginterpweights_r64(gl,r%tgl24,bary)
      call rsqrt_pow_integrals_prepare_gl_transform_r64(gl,r%tgl24,transform_hi24,transform_lo24)
      a=0
      do l=1,size(segments)
        n=int(segments(l))
        do j=0,n-1
          t(a+1:a+gl)=(r%tgl24+(2*j+1-n))/n
          wparam24(a+1:a+gl)=r%wgl24/n
          a=a+gl
        end do
      end do
      call bary_rows_r64(gl,r%tgl24,bary,ne,t,bt)
      refine24=transpose(bt)
      do e=1,3
        a=(e-1)*gl
        b=(e-1)*16
        edge_p24(a+1:a+gl,:)=matmul(r%half,r%edge_p(b+1:b+16,:))
        edge_dp24(a+1:a+gl,:)=matmul(r%half,r%edge_dp(b+1:b+16,:))
      end do
    end associate
  end subroutine
#endif

  subroutine apply_panel(q,s)
    integer, intent(in) :: q
    type(panel), intent(in) :: s
    logical :: self(size(s%ids))
#if RRQ_EDGE_ORDER == 16
    real(dp) :: vertex(3,3), empty(3,0,3)
    self=(s%ids-1)/nv+1==q
    vertex=spread(s%x(:,1),2,3)+matmul(s%x-spread(s%x(:,1),2,nv),transpose(ref%corners))
    call rrq_apply_r64(RRQ16_LAP3DDLP,(0._dp,0._dp),ref,size(s%ids,kind=int64),tx(:,s%ids),self, &
         nv,s%x,s%normal,s%weight,s%du,s%dv,vertex,0,empty,empty,1,s%sigma,work,1,contribution,info)
    if (info/=0) error stop 'RRQ16 apply failed'
    pot(s%ids)=pot(s%ids)+contribution(1,:size(s%ids))
#else
    ! The regular RRQ16 apply path uses GL16. Keep the explicit GL24 comparison.
    real(dp) :: dx(3,nv), vertex(3,3), edge(3,sum(nq24),3), deriv(3,sum(nq24),3)
    real(dp) :: qhat(3), frame(13), md(4*nv,4*nv), lu(nv,nv,4), fm(nv,nv)
    real(dp) :: local_edge(3,3*gl), local_deriv(3,3*gl), basis(3*gl,900), values(3*gl,304)
    integer :: pivots(nv), e, l, k, j, a, b, level(size(s%ids))
    integer, allocatable :: ids(:)
    real(dp) :: d(3)
    logical, parameter :: if_lu=.false.
    save :: md, lu, fm, basis, values

    self=(s%ids-1)/nv+1==q
    level=3
    do j=1,size(s%ids)
      if (self(j)) cycle
      levels: do l=1,2
        do k=ref%r16%levels(l-1)+1,ref%r16%levels(l)
          d=tx(:,s%ids(j))-s%centers(:,k)
          if (dot_product(d,d)<s%radii2(k)) cycle levels
        end do
        level(j)=l
        exit
      end do levels
    end do
    do l=1,2
      call add_direct(s,l,pack(s%ids,level==l))
    end do
    ids=pack(s%ids,level==3)
    ! Interpolate differences relative to a VR node to reduce cancellation.
    dx=s%x-spread(s%x(:,1),2,nv)
    vertex=spread(s%x(:,1),2,3)+matmul(dx,transpose(ref%corners))
    do e=1,3
      a=(e-1)*gl+1
      b=e*gl
      edge(:,:gl,e)=matmul(dx,transpose(edge_p24(a:b,:)))
      deriv(:,:gl,e)=matmul(dx,transpose(edge_dp24(a:b,:)))
      edge(:,gl+1:,e)=matmul(edge(:,:gl,e),transpose(refine24(gl+1:,:)))
      deriv(:,gl+1:,e)=matmul(deriv(:,:gl,e),transpose(refine24(gl+1:,:)))
      edge(:,:,e)=edge(:,:,e)+spread(s%x(:,1),2,size(edge,2))
    end do
    call lp_build_closepanel_precomp_r64(s%x,s%normal,s%weight,vertex,gl,nq24,edge,deriv, &
         qhat,frame,md,if_lu,lu,pivots,fm,local_edge,local_deriv,basis,values)
    call lp_lap3ddlp_closepanel_r64(size(ids,kind=int64),tx(:,ids),pack(self,level==3), &
         s%x,s%normal,s%weight,vertex,gl,nq24,edge,deriv,qhat,frame,md,if_lu,lu,pivots,fm, &
         local_edge,local_deriv,basis,values,ref%r16%tgl24,ref%r16%wgl24,ref%r16%legmat24,transform_hi24, &
         transform_lo24,wparam24,refine24,contribution(1,:),sigma=s%sigma(1,:), &
         fit_method=2,refxy=ref%r16%refxy,zref_inv=ref%r16%zref_inv,dxi=ref%r16%dxi,deta=ref%r16%deta,poly2=ref%r16%poly2, &
         use_remainder=.true.)
    pot(ids)=pot(ids)+contribution(1,:size(ids))
#endif
  end subroutine

  subroutine add_direct(s,l,ids)
    type(panel), intent(in) :: s
    integer, intent(in) :: l,ids(:)
    integer(int64) :: a,b

    if (size(ids)==0) return
    a=ref%r16%mid(l-1)+1
    b=ref%r16%mid(l)
    call lp_lap3ddlp_direct_r64(size(ids,kind=int64),tx(:,ids),b-a+1,s%mx(:,a:b),s%mn(:,a:b), &
         s%mw(a:b),s%rho(a:b),contribution(1,:))
    pot(ids)=pot(ids)+contribution(1,:size(ids))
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
      far(src(q)%ids)=.false.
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
