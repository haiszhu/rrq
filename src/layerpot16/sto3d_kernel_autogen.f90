  ! Written by python/lp_generate.py from the formulas in python/lp_operators.py. Change them there.
  pure function kernel_autogen(layer,d,n,a,f) result(v)
    integer,intent(in) :: layer
    real(r64),dimension(3),intent(in) :: d,n,a,f
    real(r64) :: w,v(3),x0,x1,x2,x3,x4,x5,x6,x7
    real(r64) :: R,s,u1,u2,u3
    real(r64),parameter :: c = 0.0795774715459476679_r64

    v = 0
    R = sqrt(d(1)*d(1) + d(2)*d(2) + d(3)*d(3))
    if(R <= 1.e-150_r64) return
    s = 1d0/R
    u1 = d(1)*s
    u2 = d(2)*s
    u3 = d(3)*s
    select case(layer)
    case(DLP)
      w = c*s*s
      x0 = 3*w*(f(1)*u1 + f(2)*u2 + f(3)*u3)*(n(1)*u1 + n(2)*u2 + n(3)*u3)
      v(1) = u1*x0
      v(2) = u2*x0
      v(3) = u3*x0
    case(SLP)
      w = c*s
      x0 = f(1)*u1 + f(2)*u2 + f(3)*u3
      x1 = 0.5d0*w
      v(1) = x1*(f(1) + u1*x0)
      v(2) = x1*(f(2) + u2*x0)
      v(3) = x1*(f(3) + u3*x0)
    case(SLPn)
      w = c*s*s
      x0 = 3*w*(a(1)*u1 + a(2)*u2 + a(3)*u3)*(f(1)*u1 + f(2)*u2 + f(3)*u3)
      v(1) = -u1*x0
      v(2) = -u2*x0
      v(3) = -u3*x0
    case(DLPn)
      w = c*s*s*s
      x0 = 2*f(1)*n(1) + 2*f(2)*n(2) + 2*f(3)*n(3)
      x1 = n(1)*u1 + n(2)*u2 + n(3)*u3
      x2 = a(1)*u1 + a(2)*u2 + a(3)*u3
      x3 = x1*x2
      x4 = 3*x3
      x5 = f(1)*u1 + f(2)*u2 + f(3)*u3
      x6 = 3*x2*x5
      x7 = 3*x1*(a(1)*f(1) + a(2)*f(2) + a(3)*f(3)) - 30*x3*x5 + 3*x5*(a(1)*n( &
      1) + a(2)*n(2) + a(3)*n(3))
      v(1) = w*(a(1)*x0 + f(1)*x4 + n(1)*x6 + u1*x7)
      v(2) = w*(a(2)*x0 + f(2)*x4 + n(2)*x6 + u2*x7)
      v(3) = w*(a(3)*x0 + f(3)*x4 + n(3)*x6 + u3*x7)
    end select
  end function
