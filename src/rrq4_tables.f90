module rrq4_tables_mod
  use iso_fortran_env, only: r64=>real64
  use iso_c_binding, only: c_int, c_loc
#ifdef RRQ_METAL
  use rrq8_metal, only: rrq4_tables=>rrq8_metal_tables
#else
  use rrq8_cuda, only: rrq4_tables
#endif
  use rrq4_mod, only: rrq4_reference, rrq4_reference_r64, mid_rule
  use patchgeom, only: bernstein_rho, bernstein_rho_off
  use qa4_lap3d_mod, only: harmonic_index, harmonic_value, order4_tables
  implicit none
  private
  public :: rrq4_reference_tables, rrq4_gpu_reference_r64

  type :: rrq4_reference_tables
    type(rrq4_reference) :: cpu
    real(r64), allocatable :: mid_interp(:,:)
    real(r64) :: hermite(15,30)
    real(r64) :: foci(6,10)
    real(r64) :: rho_off(6,12), rho(6,12)
    real(r64) :: harmonic_value(4,64)
    integer(c_int) :: harmonic_index(4,64)
    real(r64) :: panel(80)
    integer(c_int) :: first(6,12), last(6,12), shift(6,12)
  end type

contains

  subroutine rrq4_gpu_reference_r64(ref,tables,info)
    type(rrq4_reference_tables), intent(inout), target :: ref
    type(rrq4_tables), intent(inout) :: tables
    integer, intent(inout) :: info
    integer, parameter :: ikernel(12)=[1,3,2,4,6,7,8,9,10,11,12,13]
    real(r64) :: even(10,30),odd(6,30)
    integer :: a,b,i,j,k,l,n,r,row,s
    call rrq4_reference_r64(ref%cpu,info)
    if(info/=0)return
    associate(c=>ref%cpu)
    allocate(ref%mid_interp(c%mid(ubound(c%mid,1)),15),source=0._r64)
    even=0; odd=0
    do j=1,6
      a=c%pair_a(j,0); b=c%pair_b(j,0)
      even(:,a)=even(:,a)+c%mid_hermite_even(:,j)
      even(:,10+a)=even(:,10+a)+c%mid_hermite_even(:,6+j); even(:,20+b)=even(:,20+b)+c%mid_hermite_even(:,6+j)
      odd(:,10+a)=odd(:,10+a)+c%mid_hermite_odd(:,4+j); odd(:,20+b)=odd(:,20+b)-c%mid_hermite_odd(:,4+j)
      if(j<=4)then
        even(:,b)=even(:,b)+c%mid_hermite_even(:,j)
        odd(:,a)=odd(:,a)+c%mid_hermite_odd(:,j); odd(:,b)=odd(:,b)-c%mid_hermite_odd(:,j)
        even(:,10+b)=even(:,10+b)+c%mid_hermite_even(:,12+j); even(:,20+a)=even(:,20+a)+c%mid_hermite_even(:,12+j)
        odd(:,10+b)=odd(:,10+b)+c%mid_hermite_odd(:,10+j); odd(:,20+a)=odd(:,20+a)-c%mid_hermite_odd(:,10+j)
      end if
      do r=1,ubound(c%mid,1); do i=1,c%neven(r); do s=1,-1,-2
        row=int(c%mid(r-1))+merge(c%pair_a(i,r),c%pair_b(i,r),s==1)
        ref%mid_interp(row,a)=c%mid_p_even(i,j,r); ref%mid_interp(row,b)=c%mid_p_even(i,j,r)
        if(j<=4)then
          ref%mid_interp(row,a)=c%mid_p_even(i,j,r)+s*c%mid_p_odd(i,j,r)
          ref%mid_interp(row,b)=c%mid_p_even(i,j,r)-s*c%mid_p_odd(i,j,r)
        end if
        ref%mid_interp(row,11:13)=c%mid_p_even(i,7:9,r); ref%mid_interp(row,14:15)=s*c%mid_p_odd(i,5:6,r)
      end do; end do; end do
    end do
    do j=1,6
      a=c%pair_a(j,0); b=c%pair_b(j,0)
      ref%hermite(a,:)=even(j,:)
      if(j>4)cycle
      ref%hermite(a,:)=(even(j,:)+odd(j,:))/2; ref%hermite(b,:)=(even(j,:)-odd(j,:))/2
    end do
    ref%hermite(11:13,:)=even(7:9,:); ref%hermite(14:15,:)=odd(5:6,:)
    ref%foci(:3,:)=c%corners; ref%foci(4:,:)=c%edge_mid
    do k=1,12
      n=0
      do l=1,6
        r=mid_rule(l,ikernel(k)); ref%first(l,k)=n
        if(l>1)then
          if(r==mid_rule(l-1,ikernel(k)))ref%first(l,k)=ref%first(l-1,k)
        end if
        ref%last(l,k)=ref%first(l,k)+int(c%mid(r)-c%mid(r-1)); ref%shift(l,k)=int(c%mid(r-1))-ref%first(l,k); n=ref%last(l,k)
      end do
    end do
    ref%rho=bernstein_rho(:,ikernel); ref%rho_off=bernstein_rho_off(:,ikernel)
    tables%mid_interp=c_loc(ref%mid_interp); tables%mid_weights=c_loc(c%mid_w); tables%rows=size(ref%mid_interp,1)
    tables%first=c_loc(ref%first); tables%last=c_loc(ref%last); tables%shift=c_loc(ref%shift)
    tables%rho_off=c_loc(ref%rho_off); tables%rho=c_loc(ref%rho)
    tables%hermite=c_loc(ref%hermite); tables%foci=c_loc(ref%foci)
    ref%panel=matmul(c%refine,c%tgl8)
    call order4_tables
    ref%harmonic_value=harmonic_value; ref%harmonic_index=harmonic_index
    tables%harmonic_value=c_loc(ref%harmonic_value); tables%harmonic_index=c_loc(ref%harmonic_index)
    tables%gl4=c_loc(c%tgl); tables%hermite8=c_loc(c%hermite8)
    tables%gl=c_loc(c%tgl8); tables%wgl=c_loc(c%wgl8); tables%leg=c_loc(c%legmat8)
    tables%panel=c_loc(ref%panel); tables%wparam=c_loc(c%wparam); tables%weights=c_loc(c%vr_w)
    tables%koorn_du=c_loc(c%du); tables%koorn_dv=c_loc(c%dv); tables%edge_interp=c_loc(c%edge_p)
    end associate
    tables%curvature=c_loc(ref%cpu%curvature); tables%cubic=c_loc(ref%cpu%cubic)
  end subroutine
end module
