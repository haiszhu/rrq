! Helmholtz evaluation at resolved sources or targets with fixed L1-L4 regions.
module lp16_helm3d_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_double_complex, c_ptr, c_null_ptr, c_loc
  use lp16_regions_mod, only: lp16_rule_r64, region_batch, region_rows, interpolate
  implicit none
  private
  public :: lp16_helm3dslp_direct_r64, lp16_helm3ddlp_direct_r64, lp16_helm3dsdlp_direct_r64

  public :: lp16_helm3dslpn_direct_r64, lp16_helm3ddlpn_direct_r64, lp16_helm3dsdlpn_direct_r64

#ifdef LP16_APPLE_ARM64
  public :: lp16_helm3ddlp_paired_matrix_r64, lp16_helm3dslp_paired_matrix_r64, lp16_helm3dslpn_paired_matrix_r64
  public :: lp16_helm3ddlpn_paired_matrix_r64
#endif

  interface
#ifdef LP16_APPLE_ARM64
    ! Each column stores real and imaginary parts in adjacent rows for real DGEMM.
    subroutine lp16_helm3dslp_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_helm3dslp_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(2*m*n)
    end subroutine

    subroutine lp16_helm3dslpn_paired_matrix_r64(m,tx,n,sx,sw,zk,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_helm3dslpn_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end subroutine

    subroutine lp16_helm3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_helm3ddlp_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(2*m*n)
    end subroutine

    subroutine lp16_helm3ddlpn_paired_matrix_r64(m,tx,n,sx,snx,sw,zk,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_helm3ddlpn_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double, c_double_complex
      integer(c_int64_t), value :: m,n
      integer(c_int), value :: neven,nodd
      real(c_double), intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      complex(c_double_complex), intent(in) :: zk
      integer(c_int), intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double), intent(out) :: K(6*m*n)
    end subroutine
#endif
    function evaluate(m,tx,n,sx,snx,sw,zk,sigma,us,ud) bind(C,name='lp16_helm3d_backend_r64') result(status)
      import :: c_int, c_int64_t, c_double, c_double_complex, c_ptr
      integer(c_int64_t),value :: m,n
      real(c_double),intent(in) :: tx(3,*),sx(3,*),sw(*)
      complex(c_double_complex),intent(in) :: zk,sigma(*)
      type(c_ptr),value :: snx,us,ud
      integer(c_int) :: status
    end function
    function derivatives(m,tx,n,sx,snx,sw,zk,sigma,sigma_x,gs,gd) bind(C,name='lp16_helm3dn_backend_r64') result(status)
      import :: c_int, c_int64_t, c_double, c_double_complex, c_ptr
      integer(c_int64_t),value :: m,n
      real(c_double),intent(in) :: tx(3,*),sx(3,*),sw(*)
      complex(c_double_complex),intent(in) :: zk,sigma(*)
      type(c_ptr),value :: snx,sigma_x,gs,gd
      integer(c_int) :: status
    end function
  end interface
contains
  subroutine lp16_helm3dslp_direct_r64(m,tx,n,sx,sw,zk,sigma,us,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    complex(r64),intent(out),target :: us(m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable,target :: us_l(:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(us_l(m_l))
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_null_ptr,rule%sw,zk,rho, &
                      c_loc(us_l),c_null_ptr)/=0)error stop 'lp16: backend allocation or size failure'
          us(batch%rows)=us_l
          deallocate(us_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      us=0
      return
    endif
    if(.not.present(sx).or..not.present(sw)) &
      error stop 'lp16: missing resolved quadrature data'
    if(evaluate(m,tx,n,sx,c_null_ptr,sw,zk,sigma,c_loc(us),c_null_ptr)/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_helm3ddlp_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    complex(r64),intent(out),target :: ud(m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable,target :: ud_l(:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(ud_l(m_l))
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,zk,rho, &
                      c_null_ptr,c_loc(ud_l))/=0)error stop 'lp16: backend allocation or size failure'
          ud(batch%rows)=ud_l
          deallocate(ud_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      ud=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'lp16: missing resolved quadrature data'
    if(evaluate(m,tx,n,sx,c_loc(snx),sw,zk,sigma,c_null_ptr,c_loc(ud))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_helm3dsdlp_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,us,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    complex(r64),intent(out),target :: us(m),ud(m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable,target :: us_l(:),ud_l(:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(us_l(m_l),ud_l(m_l))
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,zk,rho, &
                      c_loc(us_l),c_loc(ud_l))/=0)error stop 'lp16: backend allocation or size failure'
          us(batch%rows)=us_l
          ud(batch%rows)=ud_l
          deallocate(us_l,ud_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      us=0
      ud=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'lp16: missing resolved quadrature data'
    if(evaluate(m,tx,n,sx,c_loc(snx),sw,zk,sigma,c_loc(us),c_loc(ud))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

! Sn/Dn are target gradients; Dn contracts the source normal before summation.
  subroutine lp16_helm3dslpn_direct_r64(m,tx,n,sx,sw,zk,sigma,gs,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    complex(r64),intent(out),target :: gs(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    complex(r64),allocatable,target :: gs_l(:,:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(gs_l(3,m_l))
          if(derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,c_null_ptr,rule%sw,zk,rho,c_null_ptr, &
                      c_loc(gs_l),c_null_ptr)/=0)error stop 'lp16: backend allocation or size failure'
          gs(:,batch%rows)=gs_l
          deallocate(gs_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      gs=0
      return
    endif
    if(.not.present(sx).or..not.present(sw)) &
      error stop 'lp16: missing resolved quadrature data'
    if(derivatives(m,tx,n,sx,c_null_ptr,sw,zk,sigma,c_null_ptr,c_loc(gs),c_null_ptr)/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_helm3ddlpn_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,gd,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    complex(r64),intent(out),target :: gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    ! sigma_x: one value per target; gd is grad D_k[sigma] - sigma_x(j) grad D_0[1]
    ! at target j, the Laplace term in the same pass (lp16_lap3ddlpn_direct_r64's
    ! sigma_x and lp16_helm3ddlpn_closepanel_r64's adn_x).
    complex(r64),intent(in),optional,contiguous,target :: sigma_x(:)
    complex(r64),allocatable,target :: rx_l(:)
    type(c_ptr) :: rx
    type(region_batch) :: batches(4)
    complex(r64),allocatable,target :: gd_l(:,:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(sigma_x))then
      if(size(sigma_x,kind=int64)<m)error stop 'lp16: sigma_x needs one value per target'
    endif
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(gd_l(3,m_l))
          rx=c_null_ptr
          if(present(sigma_x))then
            rx_l=sigma_x(batch%rows)
            rx=c_loc(rx_l)
          endif
          if(derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,zk,rho,rx, &
                      c_null_ptr,c_loc(gd_l))/=0)error stop 'lp16: backend allocation or size failure'
          gd(:,batch%rows)=gd_l
          deallocate(gd_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      gd=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'lp16: missing resolved quadrature data'
    rx=c_null_ptr
    if(present(sigma_x))rx=c_loc(sigma_x)
    if(derivatives(m,tx,n,sx,c_loc(snx),sw,zk,sigma,rx,c_null_ptr,c_loc(gd))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_helm3dsdlpn_direct_r64(m,tx,n,sx,snx,sw,zk,sigma,gs,gd,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m)
    complex(r64),intent(in) :: zk,sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    complex(r64),intent(out),target :: gs(3,m),gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    ! sigma_x: one value per target; gd is grad D_k[sigma] - sigma_x(j) grad D_0[1]
    ! at target j, the Laplace term in the same pass (lp16_lap3ddlpn_direct_r64's
    ! sigma_x and lp16_helm3ddlpn_closepanel_r64's adn_x).
    complex(r64),intent(in),optional,contiguous,target :: sigma_x(:)
    complex(r64),allocatable,target :: rx_l(:)
    type(c_ptr) :: rx
    type(region_batch) :: batches(4)
    complex(r64),allocatable,target :: gs_l(:,:),gd_l(:,:)
    complex(r64),allocatable :: rho(:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(sigma_x))then
      if(size(sigma_x,kind=int64)<m)error stop 'lp16: sigma_x needs one value per target'
    endif
    if(present(region).or.present(rules))then
      batches=region_rows(m,size(sigma,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,kind=int64)
          allocate(gs_l(3,m_l),gd_l(3,m_l))
          rx=c_null_ptr
          if(present(sigma_x))then
            rx_l=sigma_x(batch%rows)
            rx=c_loc(rx_l)
          endif
          if(derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,zk,rho,rx, &
                      c_loc(gs_l),c_loc(gd_l))/=0)error stop 'lp16: backend allocation or size failure'
          gs(:,batch%rows)=gs_l
          gd(:,batch%rows)=gd_l
          deallocate(gs_l,gd_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      gs=0
      gd=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'lp16: missing resolved quadrature data'
    rx=c_null_ptr
    if(present(sigma_x))rx=c_loc(sigma_x)
    if(derivatives(m,tx,n,sx,c_loc(snx),sw,zk,sigma,rx,c_loc(gs),c_loc(gd))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine
end module
