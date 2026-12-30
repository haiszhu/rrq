  ! Written by python/lp_generate.py from the formulas in python/lp_operators.py. Change them there.
  pure function kernel_autogen(layer,d,n) result(v)
    integer,intent(in) :: layer
    real(r64),dimension(3),intent(in) :: d,n
    real(r64) :: w,v(6),x0,x1,x2,x3,x4,x5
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
      v(1) = w*(n(1)*u1 + n(2)*u2 + n(3)*u3)
    case(SLP)
      w = c*s
      v(1) = w
    case(SLPn)
      w = c*s*s
      v(1) = -u1*w
      v(2) = -u2*w
      v(3) = -u3*w
    case(DLPn)
      w = c*s*s*s
      x0 = 3*n(1)*u1 + 3*n(2)*u2 + 3*n(3)*u3
      v(1) = w*(n(1) - u1*x0)
      v(2) = w*(n(2) - u2*x0)
      v(3) = w*(n(3) - u3*x0)
    case(DLPnn)
      w = c*s*s*s*s
      x0 = n(1)*u1
      x1 = n(2)*u2
      x2 = n(3)*u3
      x3 = x1 + x2
      x4 = x0 + x3
      x5 = 3*w
      v(1) = x5*(-3*x0 - x3 + 5*x4*(u1*u1))
      v(2) = x5*(-n(1)*u2 - n(2)*u1 + 5*u1*u2*x4)
      v(3) = x5*(-n(1)*u3 - n(3)*u1 + 5*u1*u3*x4)
      v(4) = x5*(-x0 - 3*x1 - x2 + 5*x4*(u2*u2))
      v(5) = x5*(-n(2)*u3 - n(3)*u2 + 5*u2*u3*x4)
      v(6) = x5*(-x0 - x1 - 3*x2 + 5*x4*(u3*u3))
    end select
  end function
