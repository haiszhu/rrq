! Laplace evaluation at resolved sources or targets with fixed L1-L4 regions.
module lp16_lap3d_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_ptr, c_null_ptr, c_loc
  use lp16_regions_mod, only: lp16_lap3d_rule_r64 => lp16_rule_r64, region_batch, region_rows, interpolate
  implicit none
  private
  public :: lp16_lap3dslp_direct_r64, lp16_lap3ddlp_direct_r64, lp16_lap3dsdlp_direct_r64

  public :: lp16_lap3dslpn_direct_r64, lp16_lap3ddlpn_direct_r64, lp16_lap3dsdlpn_direct_r64

  public :: lp16_lap3d_rule_r64

  interface
    function evaluate(m,tx,n,sx,snx,sw,sigma,us,ud) bind(C,name='lp16_lap3d_backend_r64') result(status)
      import :: c_int, c_int64_t, c_double, c_ptr
      integer(c_int64_t),value :: m,n
      real(c_double),intent(in) :: tx(3,*),sx(3,*),sw(*),sigma(*)
      type(c_ptr),value :: snx,us,ud
      integer(c_int) :: status
    end function
    function derivatives(m,tx,n,sx,snx,sw,sigma,sigma_x,gs,gd) bind(C,name='lp16_lap3dn_backend_r64') result(status)
      import :: c_int, c_int64_t, c_double, c_ptr
      integer(c_int64_t),value :: m,n
      real(c_double),intent(in) :: tx(3,*),sx(3,*),sw(*),sigma(*)
      type(c_ptr),value :: snx,sigma_x,gs,gd
      integer(c_int) :: status
    end function
  end interface
contains
  subroutine lp16_lap3dslp_direct_r64(m,tx,n,sx,sw,sigma,us,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out),target :: us(m)
    integer,intent(in),optional :: region(:)
    type(lp16_lap3d_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: us_l(:)
    real(r64),allocatable :: rho(:)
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
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_null_ptr,rule%sw,rho, &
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
    if(evaluate(m,tx,n,sx,c_null_ptr,sw,sigma,c_loc(us),c_null_ptr)/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_lap3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: ud(m)
    integer,intent(in),optional :: region(:)
    type(lp16_lap3d_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: ud_l(:)
    real(r64),allocatable :: rho(:)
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
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho, &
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
    if(evaluate(m,tx,n,sx,c_loc(snx),sw,sigma,c_null_ptr,c_loc(ud))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_lap3dsdlp_direct_r64(m,tx,n,sx,snx,sw,sigma,us,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: us(m),ud(m)
    integer,intent(in),optional :: region(:)
    type(lp16_lap3d_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: us_l(:),ud_l(:)
    real(r64),allocatable :: rho(:)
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
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho, &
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
    if(evaluate(m,tx,n,sx,c_loc(snx),sw,sigma,c_loc(us),c_loc(ud))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_lap3dslpn_direct_r64(m,tx,n,sx,sw,sigma,gs,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out),target :: gs(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_lap3d_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: gs_l(:,:)
    real(r64),allocatable :: rho(:)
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
          if(derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,c_null_ptr,rule%sw,rho,c_null_ptr, &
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
    if(derivatives(m,tx,n,sx,c_null_ptr,sw,sigma,c_null_ptr,c_loc(gs),c_null_ptr)/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_lap3ddlpn_direct_r64(m,tx,n,sx,snx,sw,sigma,gd,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_lap3d_rule_r64),intent(in),optional,target :: rules(:)
    ! sigma_x: one value per target, taken off the density at that target, so
    ! gd is the gradient of D[sigma-sigma_x(j)] at target j, in the same pass.
    real(r64),intent(in),optional,contiguous,target :: sigma_x(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: gd_l(:,:),rx_l(:)
    type(c_ptr) :: rx
    real(r64),allocatable :: rho(:)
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
          if(derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho,rx, &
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
    if(derivatives(m,tx,n,sx,c_loc(snx),sw,sigma,rx,c_null_ptr,c_loc(gd))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_lap3dsdlpn_direct_r64(m,tx,n,sx,snx,sw,sigma,gs,gd,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: gs(3,m),gd(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_lap3d_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: gs_l(:,:),gd_l(:,:)
    real(r64),allocatable :: rho(:)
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
          allocate(gs_l(3,m_l),gd_l(3,m_l))
          if(derivatives(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho,c_null_ptr, &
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
    if(derivatives(m,tx,n,sx,c_loc(snx),sw,sigma,c_null_ptr,c_loc(gs),c_loc(gd))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine
end module
