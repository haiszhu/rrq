! Stokes evaluation at resolved sources or targets with fixed L1-L4 regions.
module lp16_sto3d_mod
  use, intrinsic :: iso_fortran_env, only: int64, r64 => real64
  use, intrinsic :: iso_c_binding, only: c_int, c_int64_t, c_double, c_ptr, c_null_ptr, c_loc
  use lp16_regions_mod, only: lp16_rule_r64, region_batch, region_rows, interpolate
  implicit none
  private
  public :: lp16_sto3dslp_direct_r64, lp16_sto3ddlp_direct_r64, lp16_sto3dsdlp_direct_r64
  public :: lp16_sto3ddlp_paired_matrix_r64, lp16_sto3dslp_paired_matrix_r64
  public :: lp16_sto3dslpn_paired_matrix_r64, lp16_sto3ddlpn_paired_matrix_r64

  public :: lp16_sto3dslpn_direct_r64, lp16_sto3ddlpn_direct_r64, lp16_sto3dsdlpn_direct_r64

  interface
    subroutine lp16_sto3dslp_paired_matrix_r64(m,tx,n,sx,sw,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_sto3dslp_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t),value :: m,n
      integer(c_int),value :: neven,nodd
      real(c_double),intent(in) :: tx(3,m),sx(3,n),sw(n)
      integer(c_int),intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double),intent(out) :: K(6*m*n)
    end subroutine
    subroutine lp16_sto3ddlp_paired_matrix_r64(m,tx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_sto3ddlp_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t),value :: m,n
      integer(c_int),value :: neven,nodd
      real(c_double),intent(in) :: tx(3,m),sx(3,n),snx(3,n),sw(n)
      integer(c_int),intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double),intent(out) :: K(6*m*n)
    end subroutine
    subroutine lp16_sto3dslpn_paired_matrix_r64(m,tx,tnx,n,sx,sw,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_sto3dslpn_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t),value :: m,n
      integer(c_int),value :: neven,nodd
      real(c_double),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),sw(n)
      integer(c_int),intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double),intent(out) :: K(6*m*n)
    end subroutine
    subroutine lp16_sto3ddlpn_paired_matrix_r64(m,tx,tnx,n,sx,snx,sw,pair_a,pair_b,neven,nodd,K) &
        bind(C,name='lp16_sto3ddlpn_paired_matrix_r64')
      import :: c_int, c_int64_t, c_double
      integer(c_int64_t),value :: m,n
      integer(c_int),value :: neven,nodd
      real(c_double),intent(in) :: tx(3,m),tnx(3,m),sx(3,n),snx(3,n),sw(n)
      integer(c_int),intent(in) :: pair_a(neven),pair_b(neven)
      real(c_double),intent(out) :: K(9*m*n)
    end subroutine
    function evaluate(m,tx,n,sx,snx,sw,sigma,us,ud) bind(C,name='lp16_sto3d_backend_r64') result(status)
      import :: c_int, c_int64_t, c_double, c_ptr
      integer(c_int64_t),value :: m,n
      real(c_double),intent(in) :: tx(3,*),sx(3,*),sw(*),sigma(3,*)
      type(c_ptr),value :: snx,us,ud
      integer(c_int) :: status
    end function
    function tractions(m,tx,tnx,n,sx,snx,sw,sigma,sigma_x,us,ud) bind(C,name='lp16_sto3dn_backend_r64') result(status)
      import :: c_int, c_int64_t, c_double, c_ptr
      integer(c_int64_t),value :: m,n
      real(c_double),intent(in) :: tx(3,*),tnx(3,*),sx(3,*),sw(*),sigma(3,*)
      type(c_ptr),value :: snx,sigma_x,us,ud
      integer(c_int) :: status
    end function
  end interface
contains
  subroutine lp16_sto3dslp_direct_r64(m,tx,n,sx,sw,sigma,us,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out),target :: us(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: us_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'lp16: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(us_l(3,m_l))
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_null_ptr,rule%sw,rho, &
                      c_loc(us_l),c_null_ptr)/=0)error stop 'lp16: backend allocation or size failure'
          us(:,batch%rows)=us_l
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

  subroutine lp16_sto3ddlp_direct_r64(m,tx,n,sx,snx,sw,sigma,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: ud(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: ud_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'lp16: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(ud_l(3,m_l))
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho, &
                      c_null_ptr,c_loc(ud_l))/=0)error stop 'lp16: backend allocation or size failure'
          ud(:,batch%rows)=ud_l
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

  subroutine lp16_sto3dsdlp_direct_r64(m,tx,n,sx,snx,sw,sigma,us,ud,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: us(3,m),ud(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: us_l(:,:),ud_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'lp16: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(us_l(3,m_l),ud_l(3,m_l))
          if(evaluate(m_l,tx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho, &
                      c_loc(us_l),c_loc(ud_l))/=0)error stop 'lp16: backend allocation or size failure'
          us(:,batch%rows)=us_l
          ud(:,batch%rows)=ud_l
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

! Sn/Dn are target-normal tractions; Dn uses the positive D velocity convention.
  subroutine lp16_sto3dslpn_direct_r64(m,tx,tnx,n,sx,sw,sigma,usn,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(out),target :: usn(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: usn_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'lp16: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.false.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(usn_l(3,m_l))
          if(tractions(m_l,tx(:,batch%rows),tnx(:,batch%rows),n_l,rule%sx,c_null_ptr,rule%sw,rho,c_null_ptr, &
                      c_loc(usn_l),c_null_ptr)/=0)error stop 'lp16: backend allocation or size failure'
          usn(:,batch%rows)=usn_l
          deallocate(usn_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      usn=0
      return
    endif
    if(.not.present(sx).or..not.present(sw)) &
      error stop 'lp16: missing resolved quadrature data'
    if(tractions(m,tx,tnx,n,sx,c_null_ptr,sw,sigma,c_null_ptr,c_loc(usn),c_null_ptr)/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_sto3ddlpn_direct_r64(m,tx,tnx,n,sx,snx,sw,sigma,udn,region,rules,sigma_x)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: udn(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    ! sigma_x: one vector per target, taken off the density at that target, so
    ! udn is the traction of D[sigma-sigma_x(:,j)] at target j, in the same pass.
    real(r64),intent(in),optional,contiguous,target :: sigma_x(:,:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: udn_l(:,:),rx_l(:,:)
    type(c_ptr) :: rx
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(sigma_x))then
      if(size(sigma_x,1)/=3.or.size(sigma_x,2,kind=int64)<m)error stop 'lp16: sigma_x needs one vector per target'
    endif
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'lp16: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(udn_l(3,m_l))
          rx=c_null_ptr
          if(present(sigma_x))then
            rx_l=sigma_x(:,batch%rows)
            rx=c_loc(rx_l)
          endif
          if(tractions(m_l,tx(:,batch%rows),tnx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho,rx, &
                      c_null_ptr,c_loc(udn_l))/=0)error stop 'lp16: backend allocation or size failure'
          udn(:,batch%rows)=udn_l
          deallocate(udn_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      udn=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'lp16: missing resolved quadrature data'
    rx=c_null_ptr
    if(present(sigma_x))rx=c_loc(sigma_x)
    if(tractions(m,tx,tnx,n,sx,c_loc(snx),sw,sigma,rx,c_null_ptr,c_loc(udn))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine

  subroutine lp16_sto3dsdlpn_direct_r64(m,tx,tnx,n,sx,snx,sw,sigma,usn,udn,region,rules)
    integer(int64),intent(in) :: m
    integer(int64),intent(in),optional :: n
    real(r64),intent(in) :: tx(3,m),tnx(3,m),sigma(:,:)
    real(r64),intent(in),optional :: sx(:,:),sw(:)
    real(r64),intent(in),optional,contiguous,target :: snx(:,:)
    real(r64),intent(out),target :: usn(3,m),udn(3,m)
    integer,intent(in),optional :: region(:)
    type(lp16_rule_r64),intent(in),optional,target :: rules(:)
    type(region_batch) :: batches(4)
    real(r64),allocatable,target :: usn_l(:,:),udn_l(:,:)
    real(r64),allocatable :: rho(:,:)
    integer(int64) :: m_l,n_l
    integer :: l

    if(m<0)error stop 'lp16: negative count'
    if(present(n))then
      if(n<0)error stop 'lp16: negative count'
    endif
    if(m==0)return
    if(present(region).or.present(rules))then
      if(size(sigma,1)/=3)error stop 'lp16: Stokes density must have three components'
      batches=region_rows(m,size(sigma,2,kind=int64),region,rules,.true.)
      do l=1,4
        associate(batch=>batches(l),rule=>rules(l))
          if(.not.allocated(batch%rows))cycle
          rho=interpolate(rule%p,sigma,batch%use_sme)
          m_l=size(batch%rows,kind=int64)
          n_l=size(rho,2,kind=int64)
          allocate(usn_l(3,m_l),udn_l(3,m_l))
          if(tractions(m_l,tx(:,batch%rows),tnx(:,batch%rows),n_l,rule%sx,c_loc(rule%snx),rule%sw,rho,c_null_ptr, &
                      c_loc(usn_l),c_loc(udn_l))/=0)error stop 'lp16: backend allocation or size failure'
          usn(:,batch%rows)=usn_l
          udn(:,batch%rows)=udn_l
          deallocate(usn_l,udn_l)
        end associate
      enddo
      return
    endif
    if(.not.present(n))error stop 'lp16: missing source count'
    if(n==0)then
      usn=0
      udn=0
      return
    endif
    if(.not.present(sx).or..not.present(sw).or..not.present(snx)) &
      error stop 'lp16: missing resolved quadrature data'
    if(tractions(m,tx,tnx,n,sx,c_loc(snx),sw,sigma,c_null_ptr,c_loc(usn),c_loc(udn))/=0) &
      error stop 'lp16: backend allocation or size failure'
  end subroutine
end module
