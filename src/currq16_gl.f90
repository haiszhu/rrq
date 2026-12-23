! Reuse the production high/low GL transform without requiring the CPU MEX.
subroutine currq16_gl(nodes,hi,lo) bind(C)
  use iso_c_binding, only: c_double,c_int64_t
  use line_ssq_moments, only: rsqrt_pow_integrals_prepare_gl_transform_r64
  implicit none
  real(c_double), intent(in) :: nodes(16)
  real(c_double), intent(out) :: hi(16,16),lo(16,16)
  call rsqrt_pow_integrals_prepare_gl_transform_r64(16_c_int64_t,nodes,hi,lo)
end subroutine
