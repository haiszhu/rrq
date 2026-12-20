module lp16_lap3d_close_mod
  ! RRQ's close-panel evaluation (lap3d_close_mod): the Laplace DLP, SLP and
  ! their gradients of one source patch at its near and self targets,
  !   u = -(sum g1*w1 + sum g3*w3 + gas*Omega)/(4 pi)   (DLP),
  ! for the SLP the same sums over two coefficient sets, divided by
  ! 4 pi alpha (lp16_lap3dslp_closepanel_r64), for its gradient the sums
  ! of the three vector quaternion components (lp16_lap3dslpn_closepanel_r64),
  ! and for the DLP's gradient the target derivative of u, with 1/R^5 terms
  ! (lp16_lap3ddlpn_closepanel_r64).
  ! linepot16 picks each target-edge pair's level (rfc) and root and gives the
  ! 1/R, 1/R^3 and 1/R^5 line weights w1, w3 and w5; solidangle16 gives the
  ! solid angle Omega from the same levels and roots; quatapprox16 fits the
  ! density and gives g1, g3 and gas.
  ! With ad, as, asn or adn each routine returns its rows instead, RRQ's
  ! correction matrices Ad, As, ASn and ADn: the weights of the VR-node density
  ! at each target. As in RRQ's rrq_r64, quatapprox16 takes each target's
  ! moments of its translated coefficients on the same line weights and solid
  ! angle (build_tc_chialpha), translates them back to moments of the 4*136 fit
  ! coefficients (qao_omegasdlp) and solves md^T*x=moments for all targets
  ! (MD'\Oadd). The rows' rounding is then a backward error in md, so they keep
  ! the forward evaluation's accuracy for a smooth density. Helmholtz's near and
  ! self evaluation applies the rows (lp16_helm3d_close_mod).
  use, intrinsic :: iso_fortran_env, only: int32, int64, real64
  use qa16_lap3d_mod, only: qa16_build_closepanel_precomp_r64, qa16_lap3ddlp_fit_r64, &
       qa16_lap3ddlp_translate_r64, qa16_lap3ddlp_edge_integrand_r64, qa16_lap3dslp_translate_r64, &
       qa16_lap3dslp_edge_integrand_r64, qa16_lap3ddlpn_translate_r64, qa16_lap3ddlpn_edge_integrand_r64, &
       qa16_build_tc_chialpha_r64, qa16_omegasdlp_r64, qa16_lap3ddlp_build_matrix_r64
  use quaternion_lu_mod, only: quaternion_factor
  use quaternion_gmres_mod, only: quaternion_gmres_quadratic
  use lp16_vr16_reference_mod, only: lp16_vr16_reference_r64
  use linepot16_line_weights_mod, only: linepot16_build_ssq_weights_r64, linepot16_line3weights_uniform_refinement_r64
  use solidangle16_mod, only: solidangle16_evaluate_solid_angle_integral_fast_r64
#ifdef LP16_APPLE_ARM64
  use qa16_arm_mod, only: qa16_arm_sme_available, qa16_arm_gemm
  use qa16_lap3d_mod, only: qa16_lap3ddlp_translate_edge_integrand_r64
#endif
  implicit none
  private
  public :: lp16_build_closepanel_precomp_r64, lp16_lap3ddlp_closepanel_r64
  public :: lp16_vr16_reference_r64
  public :: lp16_lap3dslp_closepanel_r64, lp16_lap3dslpn_closepanel_r64, lp16_lap3ddlpn_closepanel_r64

  integer(int64), parameter :: nsource=136, ncoeff=153
  real(real64), parameter :: pi=acos(-1.0_real64)

contains

  ! After RRQ's build_closepanel_precomp_r64, once per source patch, with the
  ! precomputation as plain arrays; the evaluations take the same arguments.
  ! In: sx, snx and sw, the 136 VR nodes, unit normals and area weights, and
  ! r_vert, the corners; as in RRQ, edge 1 runs from r_vert(:,3) to r_vert(:,1),
  ! edge 2 from r_vert(:,1) to r_vert(:,2) and edge 3 from r_vert(:,2) to
  ! r_vert(:,3). sxbd and sxbd_deriv are the three edges at the base Gauss nodes
  ! and the refined levels L2-L4 (nquad*[1,4,8,16] nodes per edge) and d(node)/dt
  ! for the edge parameter t in [-1,1].
  ! Out: qhat, the gauge direction of the solid angle, and quatapprox16's fit
  ! precomputation: frame, the patch frame (the rotation, column-major, then the
  ! origin, then the scale alpha, as the CUDA precompute packs it), md, the fit
  ! matrix, lu and pivots, its factor, fm, the basis at the VR nodes,
  ! local_edge and local_deriv, the base edge nodes and d(node)/dt in the frame,
  ! and edge_basis and edge_values, the basis on them.
  ! if_lu says where md is factored. With it the factor is made here, once per
  ! patch, and the evaluations only solve. Otherwise lu and pivots are
  ! scratch for on-demand LU, including a possible retry after GMRES.
  ! Give preparation and evaluation the same if_lu.
  ! density=.false. skips the fit precomputation, for density 1; then only qhat
  ! is set.
  subroutine lp16_build_closepanel_precomp_r64(sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, density)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3)
    real(real64), intent(out) :: qhat(3), frame(13)
    real(real64), intent(out) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(out) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(out) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    logical, intent(in), optional :: density

    ! As RRQ, the gauge direction is the mean normal of the patch.
    qhat=sum(snx,dim=2)
    qhat=qhat/norm2(qhat)
    if (present(density)) then
      if (.not.density) return
    end if
    call qa16_build_closepanel_precomp_r64(sx,sw,r_vert,3*nquad,reshape(sxbd(:,:nquad,:),[3_int64,3*nquad]), &
         reshape(sxbd_deriv(:,:nquad,:),[3_int64,3*nquad]),frame,md,if_lu,lu,pivots,fm,local_edge,local_deriv, &
         edge_basis,edge_values)
  end subroutine

  ! After RRQ's Lap3dDLP_closepanel_r64: the DLP of the patch at m near or self
  ! targets tx; self flags the targets on the patch, whose solid angle takes 2 pi
  ! (the exterior limit of the outward gauge). sigma is the density at the VR
  ! nodes; without it the density is 1 and u = -Omega/(4 pi). tgl, wgl, legmat,
  ! transform_hi and transform_lo are the base Gauss rule, its Legendre and
  ! moment transforms, wparam and p the refined edge weights and the base-to-
  ! refined interpolation, as linepot16 and solidangle16 take them. rfc returns
  ! each target-edge pair's level. With ad, ad(j,:) is target j's row (RRQ's
  ! Ad), and ud is ad*sigma, or -Omega/(4 pi) without sigma.
  ! With no fit_method the existing if_lu contract is unchanged. 0 factors
  ! on demand, 1 uses the prepared factor, 2 screens the scalar forward
  ! fit and tries preconditioned GMRES. Transposed rows still require LU.
  ! gmres_steps=-1 means no attempt. gmres_residual is before any retry.
  ! use_remainder selects shared I1 + K3 for forward density evaluation.
  ! Matrix rows and the constant-density shortcut keep their existing rules.
  ! Optional VR16 subdivision. Zero or absent nchild keeps the ordinary
  ! one-panel calculation. For a split, pass the original targets and density.
  recursive subroutine lp16_lap3ddlp_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, ud, sigma, rfc, ad, translation_work, &
       fit_method, refxy, zref_inv, dxi, deta, poly2, gmres_steps, gmres_retry, gmres_residual, fit_ticks, use_remainder, &
       nchild, child_path, owner, transfer, du, dv, vr_w, corner_p, edge_p, edge_dp, mid_p, mid_w, offsets, types)
    use ieee_arithmetic, only: ieee_is_finite
    use lp16_lap3d_mod, only: lp16_lap3ddlp_direct_r64
    use lp16_regions_mod, only: interpolate
    use patchgeom16, only: pg16_child_r64, pg16_upsample_r64, pg16_bounds_r64, pg16_level_r64
    integer, optional, intent(in) :: nchild,child_path(:),owner(:),offsets(:),types(:)
    real(real64), optional, intent(in) :: transfer(:,:,:),du(:,:),dv(:,:),vr_w(:),corner_p(:,:), &
         edge_p(:,:),edge_dp(:,:),mid_p(:,:),mid_w(:)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: ud(m)
    real(real64), intent(in), optional :: sigma(nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    real(real64), intent(out), optional :: ad(m,nsource)
    ! Optional scratch for repeated applications. Only the first m slices are used.
    complex(real64), contiguous, optional, target, intent(out) :: translation_work(:,:,:)
    integer, intent(in), optional :: fit_method
    real(real64), intent(in), optional :: refxy(2,nsource),zref_inv(nsource,nsource),dxi(nsource,nsource), &
                                         deta(nsource,nsource),poly2(nsource,6)
    integer, intent(out), optional :: gmres_steps
    logical, intent(out), optional :: gmres_retry
    real(real64), intent(out), optional :: gmres_residual
    integer(int64), intent(out), optional :: fit_ticks
    logical, intent(in), optional :: use_remainder
    complex(real64), allocatable :: correction(:,:,:)
    integer(int64) :: started,finished
    integer :: method
    logical :: fitted,need_factor,split,hermite
    integer(int64) :: n, nbd, levels(3,m), j, e, k
    real(real64) :: omega(m), a(4,nsource), s1, s3
    real(real64) :: lambda(nquad)
    complex(real64) :: ell(nquad), proj(3), fz(3)
    logical :: swap(3,m)
    integer(int64) :: h
    complex(real64), allocatable :: ialpha(:,:,:)
    real(real64), allocatable :: moments(:,:,:), rows(:,:,:)
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(real64), allocatable :: txt(:,:), g1(:,:), g3(:,:), gas(:), f0(:,:,:)
    complex(real64), allocatable :: troot(:,:)
    complex(real64), allocatable, target :: local_at(:,:,:)
    complex(real64), contiguous, pointer :: at(:,:,:)
    integer :: info

    if (present(gmres_steps)) gmres_steps=-1
    if (present(gmres_retry)) gmres_retry=.false.
    if (present(gmres_residual)) gmres_residual=0
    if (present(fit_ticks)) fit_ticks=0
    if (m == 0) return
    method=merge(1,0,if_lu)
    if (present(fit_method)) method=fit_method
    if (method<0.or.method>2.or.(if_lu.neqv.(method==1))) error stop "layerpot16: inconsistent fit_method and if_lu"
    ! Test presence before inspecting any optional array. A zero count
    ! permits the same call with placeholder arrays on regular sources.
    split=.false.
    if(present(nchild))split=nchild>=2.and.nchild<=4
    if(split)split=present(child_path).and.present(owner).and.present(transfer).and.present(du).and.present(dv).and. &
         present(vr_w).and.present(corner_p).and.present(edge_p).and.present(edge_dp).and.present(mid_p).and. &
         present(mid_w).and.present(offsets).and.present(types)
    ! Original tables act on child positions. Degree-20 tables act on the
    ! parent positions and both parent tangents, in blocks of 408 columns.
    if(split)then
      hermite=nquad==24.and.all(shape(edge_p)==[75,408*42]).and.all(shape(edge_dp)==[72,408*42])
      split=hermite.or.(all(shape(edge_p)==[3*nquad,nsource]).and.all(shape(edge_dp)==shape(edge_p)))
    end if
    if(split)split=size(child_path)>=nchild.and.size(owner)==m.and.size(transfer,1)==136.and.size(transfer,2)==136.and. &
         all(shape(du)==[3,136]).and.all(shape(dv)==[3,136]).and.size(vr_w)==136.and.all(shape(corner_p)==[3,136]).and. &
         all(shape(mid_p)==[size(mid_w),136]).and.size(offsets)==45.and.size(types)==44
    if(split)split=all(child_path(:nchild)>0).and.all(child_path(:nchild)<=min(42,size(transfer,3)))
    if(split)split=all(.not.self.or.(owner>=1.and.owner<=nchild)).and.offsets(1)==0.and. &
         offsets(45)==size(mid_w).and.all(offsets(2:)>offsets(:44))
    if(split)then
      do j=1,nchild
        associate(t=>transfer(:,:,child_path(j)))
          if(.not.all(ieee_is_finite(t)).or.any(all(t==0,dim=2)))split=.false.
        end associate
      end do
    end if
    if(split)then
      block
        integer, parameter :: lev(5)=[0,1,4,14,44]
        integer :: child,id,l,lo,hi,steps,ipiv(136)
        integer, allocatable :: group(:),ids(:)
        integer(int64) :: ticks
        real(real64) :: v(2,3),a1(2),a2(2),x(3,136),u(3,136),w(3,136),normal(3,136),wt(136),vert(3,3)
        real(real64) :: centers(3,44),r2(44),q(3),f(13),resid,jac
        real(real64), allocatable :: den(:),mx(:,:),mn(:,:),mw(:),rho(:),val(:),bx(:,:,:),bd(:,:,:)
        real(real64), allocatable :: mat(:,:),fac(:,:,:),basis(:,:),le(:,:),ld(:,:),eb(:,:),ev(:,:)
        real(real64) :: parent(3,3*nsource),edge_x(3,75),edge_dt(3,72)
        logical :: retry
        if(present(ad).or.present(rfc))error stop 'subdivision requires forward DLP values'
        allocate(group(m),val(m),mx(3,size(mid_w)),mn(3,size(mid_w)),mw(size(mid_w)))
        allocate(bx(3,sum(nq),3),bd(3,sum(nq),3),mat(544,544),fac(136,136,4),basis(136,136), &
             le(3,3*nquad),ld(3,3*nquad),eb(3*nquad,900),ev(3*nquad,304))
        if(hermite)then
          parent(:,:nsource)=sx-spread(sx(:,1),2,nsource)
          parent(:,nsource+1:2*nsource)=du
          parent(:,2*nsource+1:)=dv
        end if
        ud=0
        do child=1,nchild
          id=child_path(child)
          ! The transfer maps the original 136 samples directly to this
          ! leaf. Its affine parameter map also changes the two tangents.
          v=reshape([0,0,1,0,0,1],[2,3])
          if(id>6)v=pg16_child_r64(v,(id-1)/6)
          v=pg16_child_r64(v,mod(id-1,6)+1)
          a1=v(:,2)-v(:,1)
          a2=v(:,3)-v(:,1)
          associate(t=>transfer(:,:,id))
            x=matmul(sx-spread(sx(:,1),2,136),transpose(t))
            u=matmul(a1(1)*du+a1(2)*dv,transpose(t))
            w=matmul(a2(1)*du+a2(2)*dv,transpose(t))
            if(present(sigma))den=interpolate(t,sigma,.false.)
          end associate
          if(hermite)then
            lo=(id-1)*3*nsource+1
            hi=id*3*nsource
            edge_x=matmul(parent,transpose(edge_p(:,lo:hi)))
            edge_dt=matmul(parent,transpose(edge_dp(:,lo:hi)))
            ! Fit the frame and evaluate solid angles with the same endpoints.
            vert=spread(sx(:,1),2,3)+edge_x(:,73:75)
          else
            vert=spread(sx(:,1),2,3)+matmul(x,transpose(corner_p))
          end if
          do e=1,3
            lo=(e-1)*nquad+1
            hi=e*nquad
            if(hermite)then
              bx(:,:nquad,e)=edge_x(:,lo:hi)
              bd(:,:nquad,e)=edge_dt(:,lo:hi)
            else
              bx(:,:nquad,e)=matmul(x,transpose(edge_p(lo:hi,:)))
              bd(:,:nquad,e)=matmul(x,transpose(edge_dp(lo:hi,:)))
            end if
            bx(:,nquad+1:,e)=matmul(bx(:,:nquad,e),transpose(p(nquad+1:,:)))
            bd(:,nquad+1:,e)=matmul(bd(:,:nquad,e),transpose(p(nquad+1:,:)))
            bx(:,:,e)=bx(:,:,e)+spread(sx(:,1),2,sum(nq))
          end do
          x=x+spread(sx(:,1),2,136)
          do j=1,136
            normal(:,j)=[u(2,j)*w(3,j)-u(3,j)*w(2,j),u(3,j)*w(1,j)-u(1,j)*w(3,j),u(1,j)*w(2,j)-u(2,j)*w(1,j)]
            jac=norm2(normal(:,j))
            if(.not.(jac>0))error stop 'degenerate child'
            normal(:,j)=normal(:,j)/jac
            wt(j)=vr_w(j)*jac
          end do
          call pg16_upsample_r64(x,u,w,mid_p,mid_w,mx,mn,mw,info)
          if(info/=0)error stop 'child mid geometry'
          call pg16_bounds_r64(mx,mw,offsets,types,centers,r2,info)
          if(info/=0)error stop 'child bounds'
          ! Outside L1 also uses the L1 direct rule. Exactly one child owns each self target.
          do j=1,m
            group(j)=pg16_level_r64(tx(:,j),lev,centers,r2)
            if(self(j).and.owner(j)==child)group(j)=5
          end do
          if(present(sigma))then
            rho=interpolate(mid_p,den,.false.)
          else
            rho=spread(1._real64,1,size(mid_w))
          end if
          do l=1,4
            ids=pack([(j,j=1,m)],group==l)
            if(size(ids)==0)cycle
            lo=offsets(lev(l)+1)+1
            hi=offsets(lev(l+1)+1)
            call lp16_lap3ddlp_direct_r64(size(ids,kind=int64),tx(:,ids),int(hi-lo+1,int64),mx(:,lo:hi), &
                 mn(:,lo:hi),mw(lo:hi),rho(lo:hi),val)
            ud(ids)=ud(ids)+val(:size(ids))
          end do
          ids=pack([(j,j=1,m)],group==5)
          if(size(ids)==0)cycle
          call lp16_build_closepanel_precomp_r64(x,normal,wt,vert,nquad,nq,bx,bd,q,f,mat,if_lu,fac,ipiv, &
               basis,le,ld,eb,ev)
          call lp16_lap3ddlp_closepanel_r64(size(ids,kind=int64),tx(:,ids),self(ids).and.owner(ids)==child, &
               x,normal,wt,vert,nquad,nq,bx,bd,q,f,mat,if_lu,fac,ipiv,basis,le,ld,eb,ev, &
               tgl,wgl,legmat,transform_hi,transform_lo,wparam,p,val,sigma=den,fit_method=method,refxy=refxy, &
               zref_inv=zref_inv,dxi=dxi,deta=deta,poly2=poly2,gmres_steps=steps,gmres_retry=retry, &
               gmres_residual=resid,fit_ticks=ticks,use_remainder=use_remainder)
          ud(ids)=ud(ids)+val(:size(ids))
          if(present(fit_ticks))fit_ticks=fit_ticks+ticks
          if(present(gmres_steps))gmres_steps=max(gmres_steps,steps)
          if(present(gmres_retry))gmres_retry=gmres_retry.or.retry
          if(present(gmres_residual))gmres_residual=max(gmres_residual,resid)
        end do
        return
      end block
    end if
    fitted=.false.
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    if (present(sigma) .or. present(ad)) then
      rot=reshape(frame(:9),[3,3])
      origin=frame(10:12)
      alpha=frame(13)
      if (present(fit_ticks)) call system_clock(started)
      select case(method)
      case(0)
        need_factor=.true.
      case(1)
        need_factor=.false.
      case(2)
        ! Only this branch touches the reference and the quadratic geometry.
        if (present(sigma).and..not.present(ad)) then
          if (.not.(present(refxy).and.present(zref_inv).and.present(dxi).and.present(deta).and.present(poly2))) &
               error stop "layerpot16: method 2 requires VR16 reference tables"
          block
            real(real64),parameter :: eps_max=0.15_real64, tail_max=0.010_real64, tol=1.e-14_real64
            integer,parameter :: cap=32
            real(real64) :: corner(3,3),disp(3,nsource),delta2(3,nsource),ainv(2,2),aff(2,2),proj(3,6)
            real(real64) :: smin,smax,eps,tail,damping,relres,x,y,z
            integer :: ncorr,steps
            ! The RRQ frame makes the map from the equilateral simplex
            ! upper triangular. Keep its actual normal offset in disp.
            corner=alpha*matmul(rot,r_vert-spread(origin,2,3))
            x=(2*corner(1,1)-corner(1,2)-corner(1,3))/3
            y=(corner(1,2)-corner(1,3))/sqrt(3._real64)
            z=(corner(2,2)-corner(2,3))/sqrt(3._real64)
            smax=(hypot(x+z,y)+hypot(x-z,y))/2
            if (x>0.and.z>0.and.smax>0) then
              smin=x*z/smax
              aff=reshape([x,0._real64,y,z],[2,2])
              disp=alpha*matmul(rot,sx-spread(origin,2,nsource))
              disp(:2,:)=disp(:2,:)-matmul(aff,refxy)
              eps=sqrt(maxval(sum(disp**2,dim=1)))/smin
              if (eps<=eps_max) then
                proj=matmul(disp,poly2)
                delta2=matmul(proj,transpose(poly2))
                tail=sqrt(maxval(sum((disp-delta2)**2,dim=1)))/smin
                if (tail<=tail_max) then
                  ainv=reshape([1/x,0._real64,-y/(x*z),1/z],[2,2])
                  if (eps<0.078_real64) then
                    ncorr=merge(0,1,eps<1.e-13_real64)
                    damping=1/(1+49*eps**2)
                  else
                    ncorr=2
                    damping=0.5_real64/(1+16*eps**2)
                  end if
                  call quaternion_gmres_quadratic(md,sigma,a,zref_inv,dxi,deta,ainv,delta2, &
                       damping,ncorr,tol,cap,steps,relres,info)
                  fitted=info==0
                  if (present(gmres_steps)) gmres_steps=steps
                  if (present(gmres_retry)) gmres_retry=.not.fitted
                  if (present(gmres_residual)) gmres_residual=relres
                end if
              end if
            end if
          end block
        end if
        need_factor=.not.fitted
      end select
      if (need_factor) then
        ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
        lu(:,:,1)=0
        lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
        lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
        lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
        call quaternion_factor(int(nsource),lu,pivots,info)
        if (info /= 0) error stop 'layerpot16: DLP factorization failed'
      end if
      if (present(sigma).and..not.present(ad).and..not.fitted) call qa16_lap3ddlp_fit_r64(md,sigma,a,lu,pivots)
      if (present(fit_ticks)) then
        call system_clock(finished)
        fit_ticks=finished-started
      end if
    end if
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    omega=0
    if (present(sigma) .or. present(ad)) then
      ! An unallocated correction is absent in the optional argument below.
      if (present(use_remainder)) then
        if (use_remainder.and.present(sigma).and..not.present(ad)) allocate(correction(1,3,m))
      end if
      call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
           transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3,correction=correction)
      call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
           sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
      ! Uniform refinement leaves the rfc=4 SSQ weights intact.
      call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
           sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
           levels,troot,omega,ssq_w1=w1)
    else
      ! Levels and roots only.
      call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
           transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=0)
      call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
           sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
           levels,troot,omega)
    end if
    where (self) omega=omega+2*pi
    if (present(rfc)) rfc=levels
    if (.not.present(sigma) .and. .not.present(ad)) then
      ud=-omega/(4*pi)
      return
    end if

    call cubic_swaps(n,m,levels,troot,tgl,wgl,swap,lambda)
    allocate(txt(3,m),g1(nbd,m),g3(nbd,m),gas(m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    if (present(ad)) then
      ! The scalar density is the fit's first component.
      allocate(ialpha(4,ncoeff,m),moments(m,nsource,4),rows(m,nsource,4))
      call cubic_moments(n,m,local_edge,local_deriv,edge_basis,txt,troot,w1,w3,tgl,lambda,swap,omega,ialpha)
      call qa16_omegasdlp_r64(m,txt,ialpha,moments)
      call qa16_lap3ddlp_fit_r64(md,-moments/(4*pi),rows,lu,pivots,transposed=.true.)
      ad=rows(:,:,1)
      if (present(sigma)) then
        ud=matmul(ad,sigma)
      else
        ud=-omega/(4*pi)
      end if
      return
    end if
    if (present(translation_work)) then
      if (size(translation_work,1)/=4.or.size(translation_work,2)/=ncoeff.or.size(translation_work,3,kind=int64)<m) &
        error stop 'layerpot16: invalid translation workspace'
      at=>translation_work(:,:,:m)
    else
      allocate(local_at(4,ncoeff,m))
      at=>local_at
    end if
    if (any(swap)) allocate(f0(nbd,3,m))
#ifdef LP16_APPLE_ARM64
    call qa16_lap3ddlp_translate_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         a,g1,g3,gas,at,f0)
#else
    call qa16_lap3ddlp_translate_r64(m,txt,a,at)
    call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis,at,g1,g3,gas,f0=f0)
#endif
    ! The dot products of the edge integrands with the line weights, summed in
    ! dot_product's order without flattening the weights.
    do j=1,m
      s1=0
      s3=0
      do e=1,3
        h=(e-1)*n
        do k=1,n
          s1=s1+g1(h+k,j)*w1(k,e,j)
          s3=s3+g3(h+k,j)*merge(w1(k,e,j),w3(k,e,j),swap(e,j))
        end do
        if (.not.swap(e,j)) cycle
        call swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,j,e,ell,proj,correction)
        fz=0
        do k=1,n
          fz=fz+ell(k)*f0(h+k,:,j)
        end do
        s3=s3+aimag(sum(proj*fz))
      end do
      ud(j)=-(s1+s3+gas(j)*omega(j))/(4*pi)
    end do
  end subroutine

  ! Only rfc=4 edges with a nonreal root take the cubic remainder rule.
  subroutine cubic_swaps(n,m,levels,troot,tgl,wgl,swap,lambda)
    integer(int64), intent(in) :: n,m,levels(3,m)
    complex(real64), intent(in) :: troot(3,m)
    real(real64), intent(in) :: tgl(n),wgl(n)
    logical, intent(out) :: swap(3,m)
    real(real64), intent(out) :: lambda(n)
    integer(int64) :: k

    swap=levels==4 .and. aimag(troot)/=0
    ! Barycentric weights of the Gauss-Legendre nodes, up to a common factor.
    if (any(swap)) lambda=sqrt((1-tgl**2)*wgl)*[((-1)**k,k=1,n)]
  end subroutine

  ! M = (r (r.dy) - R^2 dy).F = A + |t-z|^2 B, with A the line through
  ! M(z) and its conjugate. At z, r.r=0, so M(z)=(r.dy)(r.F). Interpolate
  ! each factor separately to keep the two small factors of r. Using w1 on
  ! M/R^3 leaves just sum (w3-w1) A/R^3 = Im(projection.F(z)).
  ! The transpose puts Im(projection*cardinal(k)) on each real field node.
  subroutine swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,target,edge,cardinal,projection,correction)
    integer(int64), intent(in) :: n,m
    real(real64), intent(in) :: local_edge(3,3*n),local_deriv(3,3*n),txt(3,m),w1(n,3,m),w3(n,3,m)
    complex(real64), intent(in) :: troot(3,m)
    real(real64), intent(in) :: tgl(n),lambda(n)
    integer(int64), intent(in) :: target,edge
    complex(real64), intent(out) :: cardinal(n),projection(3)
    complex(real64), optional, intent(in) :: correction(1,3,m)
    complex(real64) :: z,delta,scale,rz(3),tz(3),moment,hz
    real(real64) :: r(3),r2,q
    integer(int64) :: i,l

    z=troot(edge,target)
    rz=0
    tz=0
    moment=0
    do l=1,n
      i=(edge-1)*n+l
      r=local_edge(:,i)-txt(:,target)
      r2=sum(r*r)
      delta=z-tgl(l)
      q=real(delta,real64)**2+aimag(z)**2
      cardinal(l)=lambda(l)*conjg(delta)/q
      rz=rz+cardinal(l)*r
      tz=tz+cardinal(l)*local_deriv(:,i)
      if (present(correction)) then
        ! Interpolate H=R^2/q separately. Both R^2 and q vanish at z.
        moment=moment+cardinal(l)*(r2/q)
      else
        moment=moment-conjg(delta)*(w3(l,edge,target)-w1(l,edge,target))/(r2*sqrt(r2))
      end if
    end do
    scale=1/sum(cardinal)
    cardinal=cardinal*scale
    rz=rz*scale
    tz=tz*scale
    if (present(correction)) then
      hz=moment*scale
      moment=correction(1,edge,target)/(hz*sqrt(hz))
    end if
    projection=rz*(sum(rz*tz)*moment/aimag(z))
  end subroutine

  ! DLP and SLPn share the same transposed edge moments.
  subroutine cubic_moments(n,m,local_edge,local_deriv,edge_basis,txt,troot,w1,w3,tgl,lambda,swap,omega,ialpha)
    integer(int64), intent(in) :: n,m
    real(real64), intent(in) :: local_edge(3,3*n),local_deriv(3,3*n),edge_basis(3*n,6*(ncoeff-3))
    real(real64), intent(in) :: txt(3,m),w1(n,3,m),w3(n,3,m)
    complex(real64), intent(in) :: troot(3,m)
    real(real64), intent(in) :: tgl(n),lambda(n),omega(m)
    logical, intent(in) :: swap(3,m)
    complex(real64), intent(out) :: ialpha(4,ncoeff,m)
    real(real64), allocatable :: w3_swap(:,:),f0_weights(:,:,:)
    complex(real64) :: ell(n),proj(3)
    integer(int64) :: nbd,j,e,h
    integer :: c

    nbd=3*n
    if (.not.any(swap)) then
      call qa16_build_tc_chialpha_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
           reshape(w1,[nbd,m]),reshape(w3,[nbd,m]),omega,ialpha)
      return
    end if
    allocate(w3_swap(nbd,m),f0_weights(nbd,3,m))
    f0_weights=0
    do j=1,m
      do e=1,3
        h=(e-1)*n
        w3_swap(h+1:h+n,j)=merge(w1(:,e,j),w3(:,e,j),swap(e,j))
        if (.not.swap(e,j)) cycle
        call swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,j,e,ell,proj)
        do c=1,3
          f0_weights(h+1:h+n,c,j)=aimag(ell*proj(c))
        end do
      end do
    end do
    call qa16_build_tc_chialpha_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         reshape(w1,[nbd,m]),w3_swap,omega,ialpha,f0_weights=f0_weights)
  end subroutine

  ! After rrq-master's Lap3dSLP_closepanelslmssqv3: the SLP of the patch at m
  ! near or self targets, from Green's third identity on quatapprox16's fit.
  ! With one factor, d fits [0; sigma*n] (RRQ's ASmu_c) and g fits -fm*d, the
  ! D part of the identity. d's SLP moments (Ichi) and g's DLP moments (Ialpha)
  ! use the same line weights and solid angle,
  !   us = sum over d and g of (sum g1*w1 + sum g3*w3 + gas*Omega)/(4 pi alpha),
  ! alpha the frame's scale. The arguments are those of
  ! lp16_lap3ddlp_closepanel_r64. Give sigma,
  ! the density at the VR nodes, or as for the rows (RRQ's As); with as, us is
  ! as*sigma, or as times density 1 without sigma.
  subroutine lp16_lap3dslp_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, us, sigma, rfc, as)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: us(m)
    real(real64), intent(in), optional :: sigma(nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    real(real64), intent(out), optional :: as(m,nsource)
    integer(int64) :: n, nbd, levels(3,m), j, e, k
    real(real64) :: omega(m), d(4,nsource), g(4,nsource), density(nsource,4), normal(3,nsource), s1, s3
    complex(real64), allocatable :: ialpha(:,:,:), ichi(:,:,:)
    real(real64), allocatable :: moments(:,:,:), chi(:,:,:), rows(:,:,:), fmt(:,:)
    integer :: c, part
    external :: dgemm
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(real64), allocatable :: txt(:,:), g1(:,:), g3(:,:), gas(:)
    complex(real64), allocatable :: troot(:,:), at(:,:,:)
    integer :: info

    if (m == 0) return
    if (.not. if_lu) then
      ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
      lu(:,:,1)=0
      lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
      lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
      lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
      call quaternion_factor(int(nsource),lu,pivots,info)
      if (info /= 0) error stop 'layerpot16: DLP factorization failed'
    end if
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    if (.not.present(sigma) .and. .not.present(as)) error stop 'layerpot16: give sigma or as'
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega)
    where (self) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    normal=matmul(rot,snx)
    allocate(txt(3,m),g1(nbd,m),g3(nbd,m),gas(m),at(4,ncoeff,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    if (present(as)) then
      ! us = (chi.d + alpha.g)/(4 pi alpha) with g = -md^-1 F d, F = fm on each
      ! component, and d = md^-1 [0; sigma*n]: two transposed solves.
      allocate(ialpha(4,ncoeff,m),ichi(4,ncoeff,m),moments(m,nsource,4),chi(m,nsource,4),rows(m,nsource,4))
      call qa16_build_tc_chialpha_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
           reshape(w1,[nbd,m]),reshape(w3,[nbd,m]),omega,ialpha,edge_values=edge_values,ichi=ichi)
      call qa16_omegasdlp_r64(m,txt,ialpha,moments)
      call qa16_omegasdlp_r64(m,txt,ichi,chi,slp=.true.)
      call qa16_lap3ddlp_fit_r64(md,moments,rows,lu,pivots,transposed=.true.)
#ifdef LP16_APPLE_ARM64
      if (qa16_arm_sme_available() /= 0) then
        ! qa16_arm_gemm takes its right factor row-major: fm's transpose.
        fmt=transpose(fm)
        do c=1,4
          call qa16_arm_gemm(m,nsource,nsource,rows(:,:,c),m,fmt,nsource,chi(:,:,c),m,-1)
        end do
      else
#endif
        do c=1,4
          call dgemm('N','N',int(m,int32),int(nsource,int32),int(nsource,int32),-1.0_real64,rows(:,:,c),int(m,int32), &
                     fm,int(nsource,int32),1.0_real64,chi(:,:,c),int(m,int32))
        end do
#ifdef LP16_APPLE_ARM64
      end if
#endif
      call qa16_lap3ddlp_fit_r64(md,chi,rows,lu,pivots,transposed=.true.)
      do k=1,nsource
        as(:,k)=(rows(:,k,2)*normal(1,k)+rows(:,k,3)*normal(2,k)+rows(:,k,4)*normal(3,k))/(4*pi*alpha)
      end do
      if (present(sigma)) then
        us=matmul(as,sigma)
      else
        us=sum(as,dim=2)
      end if
      return
    end if
    density(:,1)=0
    do c=1,3
      density(:,c+1)=sigma*normal(c,:)
    end do
    call qa16_lap3ddlp_fit_r64(md,density,d,lu,pivots)
    do c=1,4
      density(:,c)=-matmul(fm,d(c,:))
    end do
    call qa16_lap3ddlp_fit_r64(md,density,g,lu,pivots)
    us=0
    do part=1,2
      if (part == 1) then
        call qa16_lap3dslp_translate_r64(m,txt,d,at)
        call qa16_lap3dslp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
             edge_values,at,g1,g3,gas)
      else
        call qa16_lap3ddlp_translate_r64(m,txt,g,at)
        call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
             at,g1,g3,gas)
      end if
      do j=1,m
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+g1(k+(e-1)*n,j)*w1(k,e,j)
            s3=s3+g3(k+(e-1)*n,j)*w3(k,e,j)
          end do
        end do
        us(j)=us(j)+(s1+s3+gas(j)*omega(j))
      end do
    end do
    us=us/(4*pi*alpha)
  end subroutine

  ! After rrq-master's Lap3dSLPn_closepanelslmssqv3: the target gradient gs of
  ! the SLP of the patch at m near or self targets. As for the SLP, d fits
  ! [0; sigma*n] (RRQ's ASmu_c). quatapprox16 gives the four quaternion
  ! components of d's DLP moments (Ialpha0..3), which take the line weights and
  ! the solid angle as the DLP's scalar component does; the vector components
  ! are the gradient in the close-panel frame, rotated back as RRQ's nXYZaxis,
  !   gs = R^T (sum g1*w1 + sum g3*w3 + gas*Omega)_{i,j,k}/(4 pi),
  ! with no alpha: the kernel is scale free. On self targets the solid angle
  ! takes 2 pi as for the DLP, and the normal component is the principal value.
  ! The arguments are those of lp16_lap3dslp_closepanel_r64, with asn(:,:,c)
  ! the rows of gs(c,:) (rrq-master's ASnx, ASny, ASnz).
  subroutine lp16_lap3dslpn_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, gs, sigma, rfc, asn)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: gs(3,m)
    real(real64), intent(in), optional :: sigma(nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    real(real64), intent(out), optional :: asn(m,nsource,3)
    integer(int64) :: n, nbd, levels(3,m), j, e, k
    real(real64) :: omega(m), d(4,nsource), density(nsource,4), normal(3,nsource), s1, s3, local(3)
    complex(real64), allocatable :: ialpha(:,:,:)
    real(real64), allocatable :: moments(:,:,:), rows(:,:,:), local_rows(:,:)
    real(real64) :: lambda(nquad)
    complex(real64) :: ell(nquad), proj(3), fz(4)
    logical :: swap(3,m)
    integer(int64) :: h
    integer :: c
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(real64), allocatable :: txt(:,:), g1(:,:,:), g3(:,:,:), gas(:,:), field_0123(:,:,:)
    complex(real64), allocatable :: troot(:,:), at(:,:,:)
    integer :: info

    if (m == 0) return
    if (.not. if_lu) then
      ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
      lu(:,:,1)=0
      lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
      lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
      lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
      call quaternion_factor(int(nsource),lu,pivots,info)
      if (info /= 0) error stop 'layerpot16: DLP factorization failed'
    end if
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    rot=reshape(frame(:9),[3,3])
    origin=frame(10:12)
    alpha=frame(13)
    if (.not.present(sigma) .and. .not.present(asn)) error stop 'layerpot16: give sigma or asn'
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
    omega=0
    call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
         sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
         levels,troot,omega)
    where (self) omega=omega+2*pi
    if (present(rfc)) rfc=levels

    normal=matmul(rot,snx)
    call cubic_swaps(n,m,levels,troot,tgl,wgl,swap,lambda)
    allocate(txt(3,m),at(4,ncoeff,m),g1(nbd,0:3,m),g3(nbd,0:3,m),gas(0:3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    if (present(asn)) then
      ! Local component p is the DLP's integrand of e_p*at, whose moments are
      ! omega*e_p, multiplied on the right. That commutes with md, so its rows
      ! are y*e_p for y=md^-T omega, and with d the fit of [0; sigma*n] the
      ! row of local component p is
      !   sum_c (y*e_p)_{c+1} n_c = y_1 n_p + (n x v)_p,  v = (y_2, y_3, y_4).
      allocate(ialpha(4,ncoeff,m),moments(m,nsource,4),rows(m,nsource,4),local_rows(m,3))
      call cubic_moments(n,m,local_edge,local_deriv,edge_basis,txt,troot,w1,w3,tgl,lambda,swap,omega,ialpha)
      call qa16_omegasdlp_r64(m,txt,ialpha,moments)
      call qa16_lap3ddlp_fit_r64(md,moments/(4*pi),rows,lu,pivots, &
           transposed=.true.)
      do k=1,nsource
        local_rows(:,1)=rows(:,k,1)*normal(1,k)+normal(2,k)*rows(:,k,4)-normal(3,k)*rows(:,k,3)
        local_rows(:,2)=rows(:,k,1)*normal(2,k)+normal(3,k)*rows(:,k,2)-normal(1,k)*rows(:,k,4)
        local_rows(:,3)=rows(:,k,1)*normal(3,k)+normal(1,k)*rows(:,k,3)-normal(2,k)*rows(:,k,2)
        do c=1,3
          asn(:,k,c)=matmul(local_rows,rot(:,c))
        end do
      end do
      do c=1,3
        if (present(sigma)) then
          gs(c,:)=matmul(asn(:,:,c),sigma)
        else
          gs(c,:)=sum(asn(:,:,c),dim=2)
        end if
      end do
      return
    end if
    density(:,1)=0
    do c=1,3
      density(:,c+1)=sigma*normal(c,:)
    end do
    call qa16_lap3ddlp_fit_r64(md,density,d,lu,pivots)
    call qa16_lap3ddlp_translate_r64(m,txt,d,at)
    if (any(swap)) then
      allocate(field_0123(nbd,4,m))
      call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
           at,g1,g3,gas,f0=field_0123)
    else
      call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
           at,g1,g3,gas)
    end if
    ! Components i, j, k are 1:3 of g1(:,0:3,:).
    do j=1,m
      do c=1,3
        s1=0
        s3=0
        do e=1,3
          do k=1,n
            s1=s1+g1(k+(e-1)*n,c,j)*w1(k,e,j)
            s3=s3+g3(k+(e-1)*n,c,j)*merge(w1(k,e,j),w3(k,e,j),swap(e,j))
          end do
        end do
        local(c)=s1+s3+gas(c,j)*omega(j)
      end do
      do e=1,3
        if (.not.swap(e,j)) cycle
        call swap_projection(n,m,local_edge,local_deriv,txt,troot,w1,w3,tgl,lambda,j,e,ell,proj)
        h=(e-1)*n
        fz=0
        do k=1,n
          fz=fz+ell(k)*field_0123(h+k,:,j)
        end do
        ! The three left quaternion products of the four independent fields.
        local=local+aimag([proj(1)*fz(4)-proj(2)*fz(3)+proj(3)*fz(2), &
                          proj(1)*fz(3)+proj(2)*fz(4)-proj(3)*fz(1), &
                         -proj(1)*fz(2)+proj(2)*fz(1)+proj(3)*fz(4)])
      end do
      gs(:,j)=matmul(local,rot)/(4*pi)
    end do
  end subroutine

  ! After rrq-master's Lap3dDLPn_closepanelslmssqv2new: the target gradient gd
  ! of the DLP of the patch at m near or self targets. quatapprox16 translates
  ! the DLP's fit together with its target gradient and differentiates the edge
  ! integrands, which gives 1/R^5 terms for linepot16's w5. The solid angle's
  ! gradient is the line integral of linequad's line3_solidangle_patch,
  !   grad Omega = sum over the edges of int (y-x) x dy/R^3,
  ! with the 1/R^3 weights, in place of rrq-master's gradient of the Asvestas
  ! integrand. With the sums in the close-panel frame, of scale alpha,
  !   gd = -(alpha R^T (sum g1*w1 + sum g3*w3 + sum g5*w5 + gas_xyz*Omega)
  !          + gas*grad Omega)/(4 pi).
  ! Without sigma the density is 1 and gd = -grad Omega/(4 pi). On self targets
  ! the solid angle takes 2 pi as for the DLP, so gd is the mean of the two
  ! one-sided gradients: its normal part is the finite part of the
  ! hypersingular integral, continuous across the patch. The arguments are
  ! those of lp16_lap3ddlp_closepanel_r64, with adn(:,:,c) the rows of gd(c,:)
  ! (rrq-master's ADnx, ADny, ADnz); with adn, gd is the rows times sigma, or
  ! -grad Omega/(4 pi) without sigma.
  !
  ! On an edge that takes the singularity swap (rfc 4) the 1/R^5 numerator
  ! 3 r_c b.F = -3 (r x dy).W, W = r_c (r x F), is of size |r|^3 at the closest
  ! point but |r|^2 at the far nodes, and the swap's interpolant carries the
  ! far nodes' rounding back to the closest point, against 1/R^5. As in
  ! linequad's test_numeratorcancel, the factor the kernel shares with the
  ! numerator is divided out: with z the swap's root, W = A + |t-z|^2 B for the
  ! linear remainder A(t) = Im(W(z) (t-conj z))/Im z, so B takes the 1/R^3
  ! weights and only A the 1/R^5 ones,
  !   sum g5*w5 = sum g5*w3 - 3 Im(r_c(z) V.K)/Im z,
  !   V = r(z) x F(z),  K = sum (w5-w3) (t-conj z) (r x dy)/R^5,
  ! with r(z) and F(z) from the barycentric interpolants of the edge nodes.
  subroutine lp16_lap3ddlpn_closepanel_r64(m, tx, self, sx, snx, sw, r_vert, nquad, nq, sxbd, sxbd_deriv, &
       qhat, frame, md, if_lu, lu, pivots, fm, local_edge, local_deriv, edge_basis, edge_values, &
       tgl, wgl, legmat, transform_hi, transform_lo, wparam, p, gd, sigma, rfc, adn, sigma_x, extension)
    integer(int64), intent(in) :: m
    real(real64), intent(in) :: tx(3,m)
    logical, intent(in) :: self(m)
    real(real64), intent(in) :: sx(3,nsource), snx(3,nsource), sw(nsource), r_vert(3,3)
    integer(int64), intent(in) :: nquad, nq(4)
    real(real64), intent(in) :: sxbd(3,sum(nq),3), sxbd_deriv(3,sum(nq),3), qhat(3), frame(13)
    real(real64), intent(in) :: md(4*nsource,4*nsource), fm(nsource,nsource)
    logical, intent(in) :: if_lu
    real(real64), intent(inout) :: lu(nsource,nsource,4)
    integer, intent(inout) :: pivots(nsource)
    real(real64), intent(in) :: local_edge(3,3*nquad), local_deriv(3,3*nquad)
    real(real64), intent(in) :: edge_basis(3*nquad,6*(ncoeff-3)), edge_values(3*nquad,2*(ncoeff-1))
    real(real64), intent(in) :: tgl(nquad), wgl(nquad), legmat(nquad,nquad)
    real(real64), intent(in) :: transform_hi(nquad,nquad), transform_lo(nquad,nquad)
    real(real64), intent(in) :: wparam(sum(nq)), p(sum(nq),nquad)
    real(real64), intent(out) :: gd(3,m)
    real(real64), intent(in), optional :: sigma(nsource)
    integer(int64), intent(out), optional :: rfc(3,m)
    real(real64), intent(out), optional :: adn(m,nsource,3)
    real(real64), intent(inout), optional :: sigma_x(m)
    logical, intent(in), optional :: extension
    integer(int64) :: n, nbd, levels(3,m), i, j, e, k
    real(real64) :: omega(m), gradomega(3,m), txt(3,m), a(4,nsource), local(3), r(3), dy(3), scaled
    real(real64) :: lambda(nquad)
    complex(real64) :: z, q, s0, rz(3), fz(3), v(3), kz(3)
    complex(real64), allocatable :: ialpha(:,:,:,:)
    real(real64), allocatable :: w5_swap(:,:), f0_weights(:,:,:,:), moments(:,:,:), rows(:,:,:)
    real(real64), allocatable :: local_moments(:,:,:,:)
    integer :: c, power
    logical :: swap
    real(real64) :: sxbd_end(3,2,3), rot(3,3), origin(3), alpha
    real(real64), allocatable :: w1(:,:,:), w3(:,:,:), w5(:,:,:), weff1(:,:,:), weff3(:,:,:), weff5(:,:,:)
    real(real64), allocatable :: g1(:,:,:), g3(:,:,:), g5(:,:,:), gas_xyz(:,:), f0(:,:,:)
    complex(real64), allocatable :: troot(:,:), at(:,:,:,:)
    integer :: info

    if (m == 0) return
    n=nquad
    nbd=3*n
    sxbd_end(:,1,:)=r_vert(:,[3,1,2])
    sxbd_end(:,2,:)=r_vert
    if (present(sigma) .or. present(adn)) then
      rot=reshape(frame(:9),[3,3])
      origin=frame(10:12)
      alpha=frame(13)
      if (.not. if_lu) then
        ! The factor of md^H, as qa16_build_closepanel_precomp_r64 makes it with if_lu.
        lu(:,:,1)=0
        lu(:,:,2)=-transpose(md(nsource+1:2*nsource,:nsource))
        lu(:,:,3)=-transpose(md(2*nsource+1:3*nsource,:nsource))
        lu(:,:,4)=-transpose(md(3*nsource+1:4*nsource,:nsource))
        call quaternion_factor(int(nsource),lu,pivots,info)
        if (info /= 0) error stop 'layerpot16: DLP factorization failed'
      end if
    end if
    allocate(w1(n,3,m),w3(n,3,m),w5(n,3,m),weff1(n,3,m),weff3(n,3,m),weff5(n,3,m),troot(3,m))
    ! With sigma_x, the option of lp16_sto3ddlp_closepanel_r64's form (Maue's
    ! identity, Stokes' theorem on the patch) for sigma - sigma_x(j):
    !   gd = -vec C[[0; grad_s sigma]] + (1/(4 pi)) int_edges (sigma - sigma_x) r x dl/r^3,
    ! r = x-y, with C the quaternion integral of the edge integrands. Its
    ! densities need no 1/R^5 line weights, and the edge density vanishes at
    ! the target. On a closed surface grad D[1] = 0, so the sum over all
    ! patches of grad D[sigma - sigma_x(j)] is grad D[sigma] for any sigma_x(j)
    ! that every patch of target j takes, the far and mid sums included
    ! (lp16_lap3ddlpn_direct_r64's sigma_x); the density at the target, or
    ! close to it off the surface, keeps the edge density small. The edge term
    ! of an rfc = 4 pair runs on the edge's four level-2 panels.
    !
    ! With extension true, sigma_x is not read but filled: the scalar part of
    ! sigma's fit, the patch's quaternion extension, at each target
    ! (qa16_lap3ddlp_build_matrix_r64 at the targets), and the sigma_x path
    ! follows. The extension holds only for targets over the patch and close to
    ! it; farther away the extrapolation causes error. Every patch of target j,
    ! and the far and mid sums, must take the same sigma_x(j), so call it on the
    ! target's home patch and pass the returned sigma_x to the others.
    !
    ! With adn as well, adn are the rows of that form for densities that
    ! vanish at the target: gd(:,j) = sum_k adn(j,k,:) (sigma_k - sigma_x(j)),
    ! sigma 1 when absent. Applied to sigma itself they would need sigma_x(j)
    ! times minus their row sum, and the two large terms cancel near an edge.
    ! The edge term weighs the fit's scalar part at the edge nodes,
    ! qa16_lap3ddlp_build_matrix_r64 at those points. The surface term's
    ! density v is the tangential part of the fit's gradient at the VR nodes,
    ! whose moments are those of qa16_omegasdlp_r64's gradient for omega 1 and
    ! no edges; as for the SLP gradient's rows, component p of C[[0; v]] is
    ! sum_k y1 v_p + (v x yv)_p with y=md^-T of the DLP's moments. Neither v
    ! nor the edge values depend on the targets, so one transposed solve gives
    ! their weights of the VR-node density, and adn are products.
    if (present(extension)) then
      if (extension) then
        if (.not.(present(sigma) .and. present(sigma_x))) error stop 'layerpot16: extension needs sigma and sigma_x'
        block
          real(real64), allocatable :: be(:,:)
          call qa16_lap3ddlp_fit_r64(md,sigma,a,lu,pivots)
          allocate(be(4*m,4*nsource))
          call qa16_lap3ddlp_build_matrix_r64(m,alpha*matmul(rot,tx-spread(origin,2,m)),be)
          sigma_x=matmul(be(:m,:),reshape(transpose(a),[4*nsource]))
        end block
      end if
    end if
    if (present(sigma_x) .and. present(adn)) then
      block
        real(real64) :: sxt(3,nsource), normal(3,nsource), tk(3,3), wm(3,3), zm(3,3), g, cross(3)
        real(real64) :: none(0,nsource), ones(nsource), zeros(3,nsource)
        real(real64), allocatable :: y(:,:,:), mom(:,:,:), gmom(:,:,:,:), gmat(:,:), zg(:,:), moments(:,:,:)
        real(real64), allocatable :: rows(:,:,:), ty(:,:), be(:,:), cw(:,:)
        complex(real64), allocatable :: ialpha3(:,:,:), ialpha4(:,:,:,:)
        integer(int64) :: my, lo, hi, level, s, me, offset(3)
        logical :: quarter(3)
        integer(int64), allocatable :: je(:), lq(:,:)
        complex(real64), allocatable :: tq(:,:)
        real(real64), allocatable :: sq(:,:,:), sqall(:,:,:)
        real(real64), allocatable :: wq1(:,:,:), wq3(:,:,:), wq5(:,:,:), wqf1(:,:,:), wqf3(:,:,:), wqf5(:,:,:)
        call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
             transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3)
        call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
             sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
        omega=0
        call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
             sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
             levels,troot,omega)
        where (self) omega=omega+2*pi
        if (present(rfc)) rfc=levels
        txt=alpha*matmul(rot,tx-spread(origin,2,m))

        ! y=md^-T of the DLP's moments.
        allocate(ialpha3(4,ncoeff,m),mom(m,nsource,4),y(m,nsource,4))
        call qa16_build_tc_chialpha_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
             reshape(w1,[nbd,m]),reshape(w3,[nbd,m]),omega,ialpha3)
        call qa16_omegasdlp_r64(m,txt,ialpha3,mom)
        call qa16_lap3ddlp_fit_r64(md,mom,y,lu,pivots,transposed=.true.)
        deallocate(ialpha3,mom)

        ! gmom(k,:,:,c): the moments of the frame gradient's component c of the
        ! fit's scalar part at VR node k.
        sxt=alpha*matmul(rot,sx-spread(origin,2,nsource))
        ones=1
        zeros=0
        allocate(ialpha4(4,ncoeff,0:3,nsource),gmom(nsource,nsource,4,3))
        call qa16_build_tc_chialpha_r64(nsource,sxt,0_int64,local_edge,local_deriv,edge_basis, &
             none,none,none,ones,zeros,ialpha4)
        call qa16_omegasdlp_r64(nsource,sxt,ialpha4,gmom,gradient=.true.)
        deallocate(ialpha4)
        allocate(gmat(3*nsource,4*nsource))
        do c=1,3
          do k=1,nsource
            gmat((c-1)*nsource+k,:)=reshape(gmom(k,:,:,c),[4*nsource])
          end do
        end do
        deallocate(gmom)

        ! The surface term: zg((c-1)*m+j,(c'-1)*nsource+k) weighs the frame
        ! gradient's component c' at node k for gd(c,j):
        ! -alpha/(4 pi) (R^T W T_k)(c,c'), W=y1 I+[yv]x, T_k=I-n n^T.
        allocate(zg(3*m,3*nsource))
        normal=matmul(rot,snx)
        do k=1,nsource
          do i=1,3
            tk(:,i)=-normal(:,k)*normal(i,k)
            tk(i,i)=tk(i,i)+1
          end do
          do j=1,m
            wm(1,:)=[y(j,k,1),y(j,k,4),-y(j,k,3)]
            wm(2,:)=[-y(j,k,4),y(j,k,1),y(j,k,2)]
            wm(3,:)=[y(j,k,3),-y(j,k,2),y(j,k,1)]
            zm=-alpha/(4*pi)*matmul(transpose(rot),matmul(wm,tk))
            do c=1,3
              zg((c-1)*m+j,k:2*nsource+k:nsource)=zm(c,:)
            end do
          end do
        end do
        deallocate(y)

        ! The edge term: -(1/(4 pi)) int (fit - sigma_x) r x dl/r^3, r=y-x, on
        ! the edge nodes, and an rfc = 4 pair's on the edge's quarters.
        quarter=[(any(levels(e,:)==4),e=1,3)]
        my=nbd+4*n*count(quarter)
        allocate(ty(3,my),be(4*my,4*nsource),cw(3*m,my))
        lo=nbd
        do e=1,3
          ty(:,(e-1)*n+1:e*n)=sxbd(:,:n,e)
          offset(e)=lo
          if (.not.quarter(e)) cycle
          ty(:,lo+1:lo+4*n)=sxbd(:,n+1:5*n,e)
          lo=lo+4*n
        end do
        call qa16_lap3ddlp_build_matrix_r64(my,alpha*matmul(rot,ty-spread(origin,2,my)),be)

        ! Neither the frame gradients at the VR nodes nor the values at the edge
        ! nodes depend on the targets: one transposed solve of their 3*136+my
        ! rows of coefficient weights gives their weights of the VR-node density.
        allocate(moments(3*nsource+my,nsource,4),rows(3*nsource+my,nsource,4))
        moments(:3*nsource,:,:)=reshape(gmat,[3*nsource,nsource,4_int64])
        moments(3*nsource+1:,:,:)=reshape(be(:my,:),[my,nsource,4_int64])
        deallocate(gmat)
        call qa16_lap3ddlp_fit_r64(md,moments,rows,lu,pivots,transposed=.true.)
        deallocate(moments)
        cw=0
        do j=1,m
          do e=1,3
            if (levels(e,j)==4) cycle
            do k=1,n
              r=sxbd(:,k,e)-tx(:,j)
              dy=sxbd_deriv(:,k,e)
              g=-w3(k,e,j)/(4*pi*norm2(r)**3)
              cross=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
              do c=1,3
                cw((c-1)*m+j,(e-1)*n+k)=g*cross(c)
              end do
            end do
          end do
        end do
        do e=1,3
          if (.not.quarter(e)) cycle
          je=pack([(j,j=1,m)],levels(e,:)==4)
          me=size(je)
          allocate(sq(3,n,4),sqall(3,sum(nq),4),lq(4,me),tq(4,me),wq1(n,4,me),wq3(n,4,me),wq5(n,4,me), &
               wqf1(n,4,me),wqf3(n,4,me),wqf5(n,4,me))
          do s=1,4
            sq(:,:,s)=sxbd(:,s*n+1:(s+1)*n,e)
            sqall(:,:n,s)=sq(:,:,s)
            lo=nq(1)+1
            do level=2,4
              hi=lo+nq(level)-1
              sqall(:,lo:hi,s)=matmul(sq(:,:,s),transpose(p(lo:hi,:)))
              lo=hi+1
            end do
          end do
          call linepot16_build_ssq_weights_r64(me,tx(:,je),n,4_int64,nq,sq,tgl,legmat, &
               transform_hi,transform_lo,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
          call linepot16_line3weights_uniform_refinement_r64(me,tx(:,je),n,4_int64,lq,nq,sq, &
               sqall,wparam,p,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
          do i=1,me
            j=je(i)
            do s=1,4
              do k=1,n
                r=sq(:,k,s)-tx(:,j)
                dy=sxbd_deriv(:,s*n+k,e)
                g=-wq3(k,s,i)/(16*pi*norm2(r)**3)
                cross=[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
                do c=1,3
                  cw((c-1)*m+j,offset(e)+(s-1)*n+k)=g*cross(c)
                end do
              end do
            end do
          end do
          deallocate(sq,sqall,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5)
        end do
        block
          real(real64), allocatable :: rows_dn(:,:), rowst(:,:)
          allocate(rows_dn(3*m,nsource))
#ifdef LP16_APPLE_ARM64
          if (qa16_arm_sme_available() /= 0) then
            ! qa16_arm_gemm takes its right factor row-major: the rows' transpose.
            rowst=transpose(rows(:,:,1))
            call qa16_arm_gemm(3*m,nsource,3*nsource,zg,3*m,rowst,nsource,rows_dn,3*m,0)
            call qa16_arm_gemm(3*m,nsource,my,cw,3*m,rowst(1,3*nsource+1),nsource,rows_dn,3*m,1)
          else
#endif
            call dgemm('N','N',int(3*m,int32),int(nsource,int32),int(3*nsource,int32),1.0_real64,zg,int(3*m,int32), &
                 rows(:,:,1),int(3*nsource+my,int32),0.0_real64,rows_dn,int(3*m,int32))
            call dgemm('N','N',int(3*m,int32),int(nsource,int32),int(my,int32),1.0_real64,cw,int(3*m,int32), &
                 rows(3*nsource+1,1,1),int(3*nsource+my,int32),1.0_real64,rows_dn,int(3*m,int32))
#ifdef LP16_APPLE_ARM64
          end if
#endif
          do c=1,3
            adn(:,:,c)=rows_dn((c-1)*m+1:c*m,:)
          end do
        end block
        deallocate(ty,be,cw,zg,rows)
        do c=1,3
          do j=1,m
            if (present(sigma)) then
              gd(c,j)=sum(adn(j,:,c)*(sigma-sigma_x(j)))
            else
              gd(c,j)=sum(adn(j,:,c))*(1-sigma_x(j))
            end if
          end do
        end do
      end block
      return
    end if
    if (present(sigma_x)) then
      if (.not.present(sigma)) error stop 'layerpot16: sigma_x needs sigma or adn'
      block
        real(real64) :: grads(3,nsource), fe(3*nquad), fq(4*nquad,3), density(nsource,4)
        real(real64) :: d(4,nsource), nk(3), g, s1, s3, line(3)
        complex(real64), allocatable :: at_y(:,:,:,:), at(:,:,:)
        real(real64), allocatable :: ty(:,:), g_y(:,:), none1(:,:,:), none3(:,:,:), none5(:,:,:), nonef(:,:,:)
        real(real64), allocatable :: g1(:,:,:), g3(:,:,:), gas(:,:), qline(:,:)
        integer(int64) :: my, lo, hi, level, s, me, offset(3)
        logical :: quarter(3)
        integer(int64), allocatable :: je(:), lq(:,:)
        complex(real64), allocatable :: tq(:,:)
        real(real64), allocatable :: sq(:,:,:), sqall(:,:,:)
        real(real64), allocatable :: wq1(:,:,:), wq3(:,:,:), wq5(:,:,:), wqf1(:,:,:), wqf3(:,:,:), wqf5(:,:,:)
        integer :: comp
        call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
             transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=3)
        call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
             sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=3)
        omega=0
        call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
             sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
             levels,troot,omega)
        where (self) omega=omega+2*pi
        if (present(rfc)) rfc=levels

        ! sigma's fit: its surface gradient at the VR nodes and its value at the
        ! edge nodes and at the level-2 nodes of the edges with an rfc = 4 pair.
        quarter=[(any(levels(e,:)==4),e=1,3)]
        my=nsource+nbd+4*n*count(quarter)
        allocate(ty(3,my),at_y(4,ncoeff,0:3,my),g_y(0:3,my),none1(0,3,my),none3(0,3,my),none5(0,3,my), &
             nonef(0,3,my))
        ty(:,:nsource)=sx
        lo=nsource+nbd
        do e=1,3
          ty(:,nsource+(e-1)*n+1:nsource+e*n)=sxbd(:,:n,e)
          offset(e)=lo
          if (.not.quarter(e)) cycle
          ty(:,lo+1:lo+4*n)=sxbd(:,n+1:5*n,e)
          lo=lo+4*n
        end do
        ty=alpha*matmul(rot,ty-spread(origin,2,my))
        call qa16_lap3ddlp_fit_r64(md,sigma,a,lu,pivots)
        call qa16_lap3ddlpn_translate_r64(my,ty,a,at_y)
        call qa16_lap3ddlpn_edge_integrand_r64(my,ty,0_int64,local_edge,local_deriv, &
             edge_basis,at_y,none1,none3,none5,g_y,nonef)
        do k=1,nsource
          nk=snx(:,k)
          grads(:,k)=alpha*matmul(g_y(1:3,k),rot)
          grads(:,k)=grads(:,k)-dot_product(nk,grads(:,k))*nk
        end do
        fe=g_y(0,nsource+1:nsource+nbd)
        do e=1,3
          if (quarter(e)) fq(:,e)=g_y(0,offset(e)+1:offset(e)+4*n)
        end do
        deallocate(at_y,g_y,none1,none3,none5,nonef,ty)

        ! -vec C[[0; grad_s sigma]]; components i, j, k are 1:3 of g1(:,0:3,:).
        allocate(at(4,ncoeff,m),g1(nbd,0:3,m),g3(nbd,0:3,m),gas(0:3,m))
        txt=alpha*matmul(rot,tx-spread(origin,2,m))
        density(:,1)=0
        density(:,2:4)=transpose(matmul(rot,grads))
        call qa16_lap3ddlp_fit_r64(md,density,d,lu,pivots)
        call qa16_lap3ddlp_translate_r64(m,txt,d,at)
        call qa16_lap3ddlp_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
             at,g1,g3,gas)
        do j=1,m
          do comp=1,3
            s1=0
            s3=0
            do e=1,3
              do k=1,n
                s1=s1+g1(k+(e-1)*n,comp,j)*w1(k,e,j)
                s3=s3+g3(k+(e-1)*n,comp,j)*w3(k,e,j)
              end do
            end do
            local(comp)=s1+s3+gas(comp,j)*omega(j)
          end do
          gd(:,j)=-matmul(local,rot)/(4*pi)
        end do
        deallocate(at,g1,g3,gas)

        ! The edges' (sigma - sigma_x) r x dl/r^3 on the 1/R^3 weights (r here
        ! is y-x); an rfc = 4 pair takes it on the edge's quarters, dtau = dt/4.
        allocate(qline(3,m))
        qline=0
        do e=1,3
          if (.not.quarter(e)) cycle
          je=pack([(j,j=1,m)],levels(e,:)==4)
          me=size(je)
          allocate(sq(3,n,4),sqall(3,sum(nq),4),lq(4,me),tq(4,me),wq1(n,4,me),wq3(n,4,me),wq5(n,4,me), &
               wqf1(n,4,me),wqf3(n,4,me),wqf5(n,4,me))
          do s=1,4
            sq(:,:,s)=sxbd(:,s*n+1:(s+1)*n,e)
            sqall(:,:n,s)=sq(:,:,s)
            lo=nq(1)+1
            do level=2,4
              hi=lo+nq(level)-1
              sqall(:,lo:hi,s)=matmul(sq(:,:,s),transpose(p(lo:hi,:)))
              lo=hi+1
            end do
          end do
          call linepot16_build_ssq_weights_r64(me,tx(:,je),n,4_int64,nq,sq,tgl,legmat, &
               transform_hi,transform_lo,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
          call linepot16_line3weights_uniform_refinement_r64(me,tx(:,je),n,4_int64,lq,nq,sq, &
               sqall,wparam,p,wq1,wq3,wq5,wqf1,wqf3,wqf5,max_power=3)
          do i=1,me
            j=je(i)
            do s=1,4
              do k=1,n
                r=sq(:,k,s)-tx(:,j)
                dy=sxbd_deriv(:,s*n+k,e)
                g=(fq((s-1)*n+k,e)-sigma_x(j))*wq3(k,s,i)/(4*norm2(r)**3)
                qline(:,j)=qline(:,j)+g*[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
              end do
            end do
          end do
          deallocate(sq,sqall,lq,tq,wq1,wq3,wq5,wqf1,wqf3,wqf5)
        end do
        do j=1,m
          line=qline(:,j)
          do e=1,3
            if (levels(e,j)==4) cycle
            do k=1,n
              r=sxbd(:,k,e)-tx(:,j)
              dy=sxbd_deriv(:,k,e)
              g=(fe((e-1)*n+k)-sigma_x(j))*w3(k,e,j)/norm2(r)**3
              line=line+g*[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
            end do
          end do
          gd(:,j)=gd(:,j)-line/(4*pi)
        end do
      end block
      return
    end if
    ! Density 1 takes only the solid angle's gradient, on the 1/R^3 weights.
    power=merge(5,3,present(sigma) .or. present(adn))
    call linepot16_build_ssq_weights_r64(m,tx,n,3_int64,nq,sxbd(:,:n,:),tgl,legmat, &
         transform_hi,transform_lo,levels,troot,w1,w3,w5,weff1,weff3,weff5,max_power=power)
    call linepot16_line3weights_uniform_refinement_r64(m,tx,n,3_int64,levels,nq,sxbd(:,:n,:), &
         sxbd,wparam,p,w1,w3,w5,weff1,weff3,weff5,max_power=power)
    do j=1,m
      gradomega(:,j)=0
      do e=1,3
        do k=1,n
          r=sxbd(:,k,e)-tx(:,j)
          dy=sxbd_deriv(:,k,e)
          scaled=w3(k,e,j)/norm2(r)**3
          gradomega(1,j)=gradomega(1,j)+(r(2)*dy(3)-r(3)*dy(2))*scaled
          gradomega(2,j)=gradomega(2,j)+(r(3)*dy(1)-r(1)*dy(3))*scaled
          gradomega(3,j)=gradomega(3,j)+(r(1)*dy(2)-r(2)*dy(1))*scaled
        end do
      end do
    end do
    if (present(rfc)) rfc=levels
    if (present(sigma) .or. present(adn)) then
      omega=0
      call solidangle16_evaluate_solid_angle_integral_fast_r64(m,tx,n,3_int64,nq,sxbd, &
           sxbd_deriv,wparam,sxbd_end,qhat,tgl,wgl,legmat,transform_hi,transform_lo, &
           levels,troot,omega)
    end if
    if (.not.present(sigma) .and. .not.present(adn)) then
      gd=-gradomega/(4*pi)
      return
    end if
    where (self) omega=omega+2*pi

    allocate(at(4,ncoeff,0:3,m),g1(nbd,3,m),g3(nbd,3,m),g5(nbd,3,m),gas_xyz(0:3,m),f0(nbd,3,m))
    txt=alpha*matmul(rot,tx-spread(origin,2,m))
    ! Barycentric weights of the Gauss nodes.
    do k=1,n
      lambda(k)=1
      do i=1,n
        if (i /= k) lambda(k)=lambda(k)*(tgl(k)-tgl(i))
      end do
      lambda(k)=1/lambda(k)
    end do
    if (present(adn)) then
      ! On a swap edge g5 takes w3, and the remainder's term in F(z) weighs the
      ! edge nodes' F: -3 Im(r_c(z) q_k/s0 (K x r(z)))/Im z at node k.
      allocate(ialpha(4,ncoeff,0:3,m),w5_swap(nbd,m),f0_weights(nbd,3,3,m), &
           moments(3*m,nsource,4),rows(3*m,nsource,4))
      f0_weights=0
      do j=1,m
        do e=1,3
          z=troot(e,j)
          swap=levels(e,j) == 4 .and. aimag(z) /= 0
          w5_swap((e-1)*n+1:e*n,j)=merge(w3(:,e,j),w5(:,e,j),swap)
          if (.not.swap) cycle
          s0=0
          rz=0
          kz=0
          do k=1,n
            i=k+(e-1)*n
            r=local_edge(:,i)-txt(:,j)
            dy=local_deriv(:,i)
            q=lambda(k)/(z-tgl(k))
            s0=s0+q
            rz=rz+q*r
            scaled=(w5(k,e,j)-w3(k,e,j))/norm2(r)**5
            kz=kz+scaled*(tgl(k)-conjg(z))*[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
          end do
          rz=rz/s0
          v=[kz(2)*rz(3)-kz(3)*rz(2),kz(3)*rz(1)-kz(1)*rz(3),kz(1)*rz(2)-kz(2)*rz(1)]
          do k=1,n
            q=lambda(k)/(z-tgl(k))/s0
            do c=1,3
              f0_weights(k+(e-1)*n,:,c,j)=-3*aimag(rz(c)*q*v)/aimag(z)
            end do
          end do
        end do
      end do
      ! The solid angle's gradient in the frame's coordinates; gd takes
      ! -alpha R^T/(4 pi) of the frame's components.
      call qa16_build_tc_chialpha_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
           reshape(w1,[nbd,m]),reshape(w3,[nbd,m]),w5_swap,omega,matmul(rot,gradomega)/alpha, &
           ialpha,f0_weights)
      ! Frame component c takes the moments of set 0's gradient part c and of
      ! set c, the DLP's moments; gd(c,:) rotates them back.
      allocate(local_moments(m,nsource,4,3))
      call qa16_omegasdlp_r64(m,txt,ialpha,local_moments,gradient=.true.)
      ! The three components' rows in one transposed solve.
      do c=1,3
        moments((c-1)*m+1:c*m,:,:)=-alpha*(rot(1,c)*local_moments(:,:,:,1) &
             +rot(2,c)*local_moments(:,:,:,2)+rot(3,c)*local_moments(:,:,:,3))/(4*pi)
      end do
      call qa16_lap3ddlp_fit_r64(md,moments,rows,lu,pivots,transposed=.true.)
      do c=1,3
        adn(:,:,c)=rows((c-1)*m+1:c*m,:,1)
        if (present(sigma)) then
          gd(c,:)=matmul(adn(:,:,c),sigma)
        else
          gd(c,:)=-gradomega(c,:)/(4*pi)
        end if
      end do
      return
    end if
    call qa16_lap3ddlp_fit_r64(md,sigma,a,lu,pivots)
    call qa16_lap3ddlpn_translate_r64(m,txt,a,at)
    call qa16_lap3ddlpn_edge_integrand_r64(m,txt,nbd,local_edge,local_deriv,edge_basis, &
         at,g1,g3,g5,gas_xyz,f0)
    do j=1,m
      local=gas_xyz(1:3,j)*omega(j)
      do e=1,3
        z=troot(e,j)
        swap=levels(e,j) == 4 .and. aimag(z) /= 0
        if (swap) then
          s0=0
          rz=0
          fz=0
          kz=0
          do k=1,n
            i=k+(e-1)*n
            r=local_edge(:,i)-txt(:,j)
            dy=local_deriv(:,i)
            q=lambda(k)/(z-tgl(k))
            s0=s0+q
            rz=rz+q*r
            fz=fz+q*f0(i,:,j)
            scaled=(w5(k,e,j)-w3(k,e,j))/norm2(r)**5
            kz=kz+scaled*(tgl(k)-conjg(z))*[r(2)*dy(3)-r(3)*dy(2),r(3)*dy(1)-r(1)*dy(3),r(1)*dy(2)-r(2)*dy(1)]
          end do
          rz=rz/s0
          fz=fz/s0
          v=[rz(2)*fz(3)-rz(3)*fz(2),rz(3)*fz(1)-rz(1)*fz(3),rz(1)*fz(2)-rz(2)*fz(1)]
          local=local-3*aimag(rz*sum(v*kz))/aimag(z)
        end if
        do c=1,3
          do k=1,n
            i=k+(e-1)*n
            local(c)=local(c)+g1(i,c,j)*w1(k,e,j)+g3(i,c,j)*w3(k,e,j)+g5(i,c,j)*merge(w3(k,e,j),w5(k,e,j),swap)
          end do
        end do
      end do
      gd(:,j)=-(alpha*matmul(local,rot)+gas_xyz(0,j)*gradomega(:,j))/(4*pi)
    end do
  end subroutine
end module
