! Written by python/pg_generate.py from the math in python/pg_operators.py. Change it there.
subroutine pg16_nodes_autogen(g, t, w, uv, weight)
integer, intent(in) :: g
real(dp), dimension(g), intent(in) :: t
real(dp), dimension(g), intent(in) :: w
real(dp), dimension(2, g, g, 3), intent(inout) :: uv
real(dp), dimension(g, g, 3), intent(inout) :: weight
integer :: p
integer :: q
do q = 1, g
   do p = 1, g
      uv(1, p, q, 1) = -1.0d0/6.0d0*t(p)*t(q) + (1.0d0/2.0d0)*t(p)
      uv(2, p, q, 1) = -1.0d0/6.0d0*t(p)*t(q) + (1.0d0/2.0d0)*t(q)
      weight(p, q, 1) = (-1.0d0/12.0d0*t(p) - 1.0d0/12.0d0*t(q) + 1.0d0/ &
      4.0d0)*w(p)*w(q)
      uv(1, p, q, 2) = (1.0d0/3.0d0)*t(p)*t(q) - 1.0d0/2.0d0*t(p) - &
      1.0d0/2.0d0*t(q) + 1
      uv(2, p, q, 2) = -1.0d0/6.0d0*t(p)*t(q) + (1.0d0/2.0d0)*t(p)
      weight(p, q, 2) = (-1.0d0/12.0d0*t(p) - 1.0d0/12.0d0*t(q) + 1.0d0/ &
      4.0d0)*w(p)*w(q)
      uv(1, p, q, 3) = -1.0d0/6.0d0*t(p)*t(q) + (1.0d0/2.0d0)*t(q)
      uv(2, p, q, 3) = (1.0d0/3.0d0)*t(p)*t(q) - 1.0d0/2.0d0*t(p) - &
      1.0d0/2.0d0*t(q) + 1
      weight(p, q, 3) = (-1.0d0/12.0d0*t(p) - 1.0d0/12.0d0*t(q) + 1.0d0/ &
      4.0d0)*w(p)*w(q)
   end do
end do
end subroutine

subroutine pg16_interpolate_autogen(rows, first, n, nin, P, W, sx, rts, &
      rps, sigma, x, nx, rho)
integer, intent(in) :: rows
integer, intent(in) :: first
integer, intent(in) :: n
integer, intent(in) :: nin
real(dp), dimension(rows, 136), intent(in) :: P
real(dp), dimension(rows), intent(in) :: W
real(dp), dimension(3, 136), intent(in) :: sx
real(dp), dimension(3, 136), intent(in) :: rts
real(dp), dimension(3, 136), intent(in) :: rps
real(dp), dimension(nin, 136), intent(in) :: sigma
real(dp), dimension(3, n), intent(inout) :: x
real(dp), dimension(3, n), intent(inout) :: nx
real(dp), dimension(nin, n), intent(inout) :: rho
integer :: c
real(dp), dimension(3, 136) :: d
integer :: i
integer :: j
integer :: k
real(dp), dimension(3, 136) :: normal
do j = 1, 136
   do c = 1, 3
      d(c, j) = -sx(c, 1) + sx(c, j)
   end do
end do
do j = 1, 136
   normal(1, j) = -rps(2, j)*rts(3, j) + rps(3, j)*rts(2, j)
   normal(2, j) = rps(1, j)*rts(3, j) - rps(3, j)*rts(1, j)
   normal(3, j) = -rps(1, j)*rts(2, j) + rps(2, j)*rts(1, j)
end do
do i = 1, n
   do c = 1, 3
      x(c, i) = 0
      do j = 1, 136
         x(c, i) = P(first + i, j)*d(c, j) + x(c, i)
      end do
      x(c, i) = sx(c, 1) + x(c, i)
      nx(c, i) = 0
      do j = 1, 136
         nx(c, i) = P(first + i, j)*W(first + i)*normal(c, j) + nx(c, i)
      end do
   end do
end do
do i = 1, n
   do k = 1, nin
      rho(k, i) = 0
      do j = 1, 136
         rho(k, i) = P(first + i, j)*sigma(k, j) + rho(k, i)
      end do
   end do
end do
end subroutine

subroutine pg16_classify_autogen(uv, ikernel, m, edge_mid, sx, tx, v, &
      group)
real(dp), dimension(2, 136), intent(in) :: uv
integer, intent(in) :: ikernel
integer, intent(in) :: m
real(dp), dimension(3, 136), intent(in) :: edge_mid
real(dp), dimension(3, 136), intent(in) :: sx
real(dp), dimension(3, m), intent(in) :: tx
real(dp), dimension(3, 3), intent(in) :: v
integer, dimension(m), intent(inout) :: group
real(dp), dimension(3, 1) :: S
real(dp) :: area
real(dp), dimension(3, 1) :: axis
integer :: b
real(dp), dimension(m, 3) :: bary
real(dp), dimension(3, 3) :: bend
integer :: c
real(dp), dimension(3, 4) :: center
real(dp), dimension(m, 6) :: d
integer :: e
real(dp), dimension(m, 3) :: flat
real(dp), dimension(3, 6) :: focus
integer :: i
real(dp), dimension(m, 3) :: inside
real(dp), dimension(3, 3) :: inward
integer :: j
integer :: l
real(dp), dimension(6) :: length
real(dp), parameter, dimension(3, 1, 13) :: limit = reshape([1.67d0, &
      1.79d0, 1.25d0, 1.67d0, 1.79d0, 1.3d0, 1.42d0, 1.77d0, 1.23d0, &
      1.74d0, 1.8d0, 1.37d0, 2.12d0, 2.16d0, 1.43d0, 1.67d0, 1.79d0, &
      1.25d0, 1.42d0, 1.77d0, 1.23d0, 1.67d0, 1.79d0, 1.3d0, 1.74d0, &
      1.8d0, 1.37d0, 1.67d0, 1.79d0, 1.29d0, 1.6d0, 1.77d0, 1.26d0, &
      1.67d0, 1.79d0, 1.29d0, 2.12d0, 2.16d0, 1.34d0], [3, 1, 13])
real(dp) :: more
real(dp), dimension(3, 136) :: off
real(dp), dimension(m, 3) :: over
real(dp), dimension(m, 3) :: part
integer, dimension(m) :: place
real(dp), dimension(m, 4) :: q
real(dp), dimension(4) :: r2
real(dp), dimension(m) :: ratio
real(dp), dimension(3) :: rise
real(dp), dimension(m) :: scale
real(dp) :: uneven
S(1, 1) = (-v(2, 1) + v(2, 2))*(-v(3, 1) + v(3, 3)) - (-v(2, 1) + v(2, 3 &
      ))*(-v(3, 1) + v(3, 2))
S(2, 1) = -(-v(1, 1) + v(1, 2))*(-v(3, 1) + v(3, 3)) + (-v(1, 1) + v(1, &
      3))*(-v(3, 1) + v(3, 2))
S(3, 1) = (-v(1, 1) + v(1, 2))*(-v(2, 1) + v(2, 3)) - (-v(1, 1) + v(1, 3 &
      ))*(-v(2, 1) + v(2, 2))
axis(1, 1) = S(1, 1)/sqrt(S(1, 1)**2 + S(2, 1)**2 + S(3, 1)**2)
axis(2, 1) = S(2, 1)/sqrt(S(1, 1)**2 + S(2, 1)**2 + S(3, 1)**2)
axis(3, 1) = S(3, 1)/sqrt(S(1, 1)**2 + S(2, 1)**2 + S(3, 1)**2)
do b = 1, 3
   do c = 1, 3
      bend(c, b) = 0
      do j = 1, 136
         bend(c, b) = bend(c, b) + edge_mid(b, j)*sx(c, j)
      end do
      bend(c, b) = bend(c, b) - 1.0d0/2.0d0*v(c,       modulo(b + 1, 3) &
      + 1) - 1.0d0/2.0d0*v(c, b)
   end do
end do
do b = 1, 3
   rise(b) = axis(1, 1)*bend(1, b) + axis(2, 1)*bend(2, b) + axis(3, 1)* &
      bend(3, b)
end do
area = (1.0d0/2.0d0)*sqrt(S(1, 1)**2 + S(2, 1)**2 + S(3, 1)**2)
do j = 1, 136
   off(1, j) = -4*((-uv(1, j) - uv(2, j) + 1)*rise(1)*uv(2, j) + (-uv(1, &
      j) - uv(2, j) + 1)*rise(2)*uv(1, j) + rise(3)*uv(1, j)*uv(2, j))* &
      axis(1, 1) - (-uv(1, j) - uv(2, j) + 1)*v(1, 1) + sx(1, j) - uv(1 &
      , j)*v(1, 2) - uv(2, j)*v(1, 3)
   off(2, j) = -4*((-uv(1, j) - uv(2, j) + 1)*rise(1)*uv(2, j) + (-uv(1, &
      j) - uv(2, j) + 1)*rise(2)*uv(1, j) + rise(3)*uv(1, j)*uv(2, j))* &
      axis(2, 1) - (-uv(1, j) - uv(2, j) + 1)*v(2, 1) + sx(2, j) - uv(1 &
      , j)*v(2, 2) - uv(2, j)*v(2, 3)
   off(3, j) = -4*((-uv(1, j) - uv(2, j) + 1)*rise(1)*uv(2, j) + (-uv(1, &
      j) - uv(2, j) + 1)*rise(2)*uv(1, j) + rise(3)*uv(1, j)*uv(2, j))* &
      axis(3, 1) - (-uv(1, j) - uv(2, j) + 1)*v(3, 1) + sx(3, j) - uv(1 &
      , j)*v(3, 2) - uv(2, j)*v(3, 3)
end do
uneven = 0
do j = 1, 136
   do c = 1, 3
      uneven = uneven + off(c, j)**2
   end do
end do
uneven = (25.0d0/34.0d0)*uneven/area
do b = 1, 3
   inward(1, b) = (-(v(2,       modulo(b + 1, 3) + 1) - v(2, &
      modulo(b, 3) + 1))*S(3, 1) + (v(3,       modulo(b + 1, 3) + 1) - &
      v(3,       modulo(b, 3) + 1))*S(2, 1))/(S(1, 1)**2 + S(2, 1)**2 + &
      S(3, 1)**2)
   inward(2, b) = ((v(1,       modulo(b + 1, 3) + 1) - v(1,       modulo &
      (b, 3) + 1))*S(3, 1) - (v(3,       modulo(b + 1, 3) + 1) - v(3, &
      modulo(b, 3) + 1))*S(1, 1))/(S(1, 1)**2 + S(2, 1)**2 + S(3, 1)**2 &
      )
   inward(3, b) = (-(v(1,       modulo(b + 1, 3) + 1) - v(1, &
      modulo(b, 3) + 1))*S(2, 1) + (v(2,       modulo(b + 1, 3) + 1) - &
      v(2,       modulo(b, 3) + 1))*S(1, 1))/(S(1, 1)**2 + S(2, 1)**2 + &
      S(3, 1)**2)
end do
focus(1, 1) = v(1, 1)
focus(2, 1) = v(2, 1)
focus(3, 1) = v(3, 1)
focus(1, 2) = (1.0d0/2.0d0)*v(1, 1) + (1.0d0/2.0d0)*v(1, 2)
focus(2, 2) = (1.0d0/2.0d0)*v(2, 1) + (1.0d0/2.0d0)*v(2, 2)
focus(3, 2) = (1.0d0/2.0d0)*v(3, 1) + (1.0d0/2.0d0)*v(3, 2)
focus(1, 3) = v(1, 2)
focus(2, 3) = v(2, 2)
focus(3, 3) = v(3, 2)
focus(1, 4) = (1.0d0/2.0d0)*v(1, 2) + (1.0d0/2.0d0)*v(1, 3)
focus(2, 4) = (1.0d0/2.0d0)*v(2, 2) + (1.0d0/2.0d0)*v(2, 3)
focus(3, 4) = (1.0d0/2.0d0)*v(3, 2) + (1.0d0/2.0d0)*v(3, 3)
focus(1, 5) = v(1, 3)
focus(2, 5) = v(2, 3)
focus(3, 5) = v(3, 3)
focus(1, 6) = (1.0d0/2.0d0)*v(1, 1) + (1.0d0/2.0d0)*v(1, 3)
focus(2, 6) = (1.0d0/2.0d0)*v(2, 1) + (1.0d0/2.0d0)*v(2, 3)
focus(3, 6) = (1.0d0/2.0d0)*v(3, 1) + (1.0d0/2.0d0)*v(3, 3)
do e = 1, 6
   length(e) = sqrt((focus(1,       modulo(e, 6) + 1) - focus(1, e))**2 &
      + (focus(2,       modulo(e, 6) + 1) - focus(2, e))**2 + (focus(3, &
      modulo(e, 6) + 1) - focus(3, e))**2)
end do
do b = 1, 3
   do l = 1, m
      bary(l, b) = (tx(1, l) - v(1,       modulo(b, 3) + 1))*inward(1, b &
      ) + (tx(2, l) - v(2,       modulo(b, 3) + 1))*inward(2, b) + (tx( &
      3, l) - v(3,       modulo(b, 3) + 1))*inward(3, b)
      inside(l, b) = max(0.0d0, bary(l, b))
   end do
end do
do l = 1, m
   scale(l) = 4/(inside(l, 1) + inside(l, 2) + inside(l, 3))**2
   part(l, 1) = inside(l, 1)*inside(l, 3)*scale(l)
   part(l, 2) = inside(l, 1)*inside(l, 2)*scale(l)
   part(l, 3) = inside(l, 2)*inside(l, 3)*scale(l)
   flat(l, 1) = -bend(1, 1)*part(l, 1) - bend(1, 2)*part(l, 2) - bend(1, &
      3)*part(l, 3) + tx(1, l)
   flat(l, 2) = -bend(2, 1)*part(l, 1) - bend(2, 2)*part(l, 2) - bend(2, &
      3)*part(l, 3) + tx(2, l)
   flat(l, 3) = -bend(3, 1)*part(l, 1) - bend(3, 2)*part(l, 2) - bend(3, &
      3)*part(l, 3) + tx(3, l)
end do
do b = 1, 3
   do l = 1, m
      over(l, b) = (flat(l, 1) - v(1,       modulo(b, 3) + 1))*inward(1, &
      b) + (flat(l, 2) - v(2,       modulo(b, 3) + 1))*inward(2, b) + ( &
      flat(l, 3) - v(3,       modulo(b, 3) + 1))*inward(3, b)
   end do
end do
do e = 1, 6
   do l = 1, m
      d(l, e) = sqrt((flat(l, 1) - focus(1, e))**2 + (flat(l, 2) - focus &
      (2, e))**2 + (flat(l, 3) - focus(3, e))**2)
   end do
end do
do l = 1, m
   ratio(l) = min((d(l, 1) + d(l, 2))/length(1), (d(l, 1) + d(l, 6))/ &
      length(6), (d(l, 2) + d(l, 3))/length(2), (d(l, 3) + d(l, 4))/ &
      length(3), (d(l, 4) + d(l, 5))/length(4), (d(l, 5) + d(l, 6))/ &
      length(5))
   place(l) = merge(2, merge(3, 1, 0.2d0*(ratio(l) - 1)**2*max(abs(rise( &
      1)), abs(rise(2)), abs(rise(3)), 1.0d-9*length(1)) >= abs((tx(1, &
      l) - v(1, 1))*axis(1, 1) + (tx(2, l) - v(2, 1))*axis(2, 1) + (tx( &
      3, l) - v(3, 1))*axis(3, 1) - 4.0d0*bary(l, 1)*bary(l, 2)*rise(2 &
      ) - 4.0d0*bary(l, 1)*bary(l, 3)*rise(1) - 4.0d0*bary(l, 2)*bary(l &
      , 3)*rise(3))), min(over(l, 1), over(l, 2), over(l, 3)) >= 0)
end do
if (ikernel == 4 .or. ikernel == 5 .or. ikernel == 9 .or. ikernel == 10 &
      .or. ikernel == 12 .or. ikernel == 13) then
   more = 0.15d0
else
   more = 0
end if
center(1, 4) = (1.0d0/3.0d0)*v(1, 1) + (1.0d0/3.0d0)*v(1, 2) + (1.0d0/ &
      3.0d0)*v(1, 3)
center(2, 4) = (1.0d0/3.0d0)*v(2, 1) + (1.0d0/3.0d0)*v(2, 2) + (1.0d0/ &
      3.0d0)*v(2, 3)
center(3, 4) = (1.0d0/3.0d0)*v(3, 1) + (1.0d0/3.0d0)*v(3, 2) + (1.0d0/ &
      3.0d0)*v(3, 3)
r2(4) = max(area, (-center(1, 4) + v(1, 1))**2 + (-center(2, 4) + v(2, 1 &
      ))**2 + (-center(3, 4) + v(3, 1))**2, (-center(1, 4) + v(1, 2))** &
      2 + (-center(2, 4) + v(2, 2))**2 + (-center(3, 4) + v(3, 2))**2, &
      (-center(1, 4) + v(1, 3))**2 + (-center(2, 4) + v(2, 3))**2 + ( &
      -center(3, 4) + v(3, 3))**2)
do b = 1, 3
   center(1, b) = (7.0d0/36.0d0)*v(1,       modulo(b + 1, 3) + 1) + ( &
      7.0d0/36.0d0)*v(1,       modulo(b, 3) + 1) + (11.0d0/18.0d0)*v(1, &
      b)
   center(2, b) = (7.0d0/36.0d0)*v(2,       modulo(b + 1, 3) + 1) + ( &
      7.0d0/36.0d0)*v(2,       modulo(b, 3) + 1) + (11.0d0/18.0d0)*v(2, &
      b)
   center(3, b) = (7.0d0/36.0d0)*v(3,       modulo(b + 1, 3) + 1) + ( &
      7.0d0/36.0d0)*v(3,       modulo(b, 3) + 1) + (11.0d0/18.0d0)*v(3, &
      b)
   r2(b) = max((1.0d0/6.0d0)*area, (-center(1, b) + v(1, b))**2 + ( &
      -center(2, b) + v(2, b))**2 + (-center(3, b) + v(3, b))**2, ( &
      -center(1, b) + (1.0d0/2.0d0)*v(1,       modulo(b, 3) + 1) + ( &
      1.0d0/2.0d0)*v(1, b))**2 + (-center(2, b) + (1.0d0/2.0d0)*v(2, &
      modulo(b, 3) + 1) + (1.0d0/2.0d0)*v(2, b))**2 + (-center(3, b) + &
      (1.0d0/2.0d0)*v(3,       modulo(b, 3) + 1) + (1.0d0/2.0d0)*v(3, b &
      ))**2, (-center(1, b) + (1.0d0/2.0d0)*v(1,       modulo(b + 1, 3 &
      ) + 1) + (1.0d0/2.0d0)*v(1, b))**2 + (-center(2, b) + (1.0d0/ &
      2.0d0)*v(2,       modulo(b + 1, 3) + 1) + (1.0d0/2.0d0)*v(2, b)) &
      **2 + (-center(3, b) + (1.0d0/2.0d0)*v(3,       modulo(b + 1, 3) &
      + 1) + (1.0d0/2.0d0)*v(3, b))**2, (-center(1, b) + (1.0d0/3.0d0)* &
      v(1,       modulo(b + 1, 3) + 1) + (1.0d0/3.0d0)*v(1, &
      modulo(b, 3) + 1) + (1.0d0/3.0d0)*v(1, b))**2 + (-center(2, b) + &
      (1.0d0/3.0d0)*v(2,       modulo(b + 1, 3) + 1) + (1.0d0/3.0d0)*v( &
      2,       modulo(b, 3) + 1) + (1.0d0/3.0d0)*v(2, b))**2 + (-center &
      (3, b) + (1.0d0/3.0d0)*v(3,       modulo(b + 1, 3) + 1) + (1.0d0/ &
      3.0d0)*v(3,       modulo(b, 3) + 1) + (1.0d0/3.0d0)*v(3, b))**2)
end do
do i = 1, 4
   do l = 1, m
      q(l, i) = ((-center(1, i) + tx(1, l))**2 + (-center(2, i) + tx(2, &
      l))**2 + (-center(3, i) + tx(3, l))**2)/r2(i)
   end do
end do
do l = 1, m
   group(l) = merge(-3, merge(-2, merge(3, merge(-1, merge(0, merge(1, 2 &
      , (more + 1.55d0)**2 <= min(q(l, 1), q(l, 2))), (more + 1.55d0)** &
      2 <= min(q(l, 1), q(l, 3))), (more + 1.55d0)**2 <= min(q(l, 2), q &
      (l, 3))), ratio(l) < uneven + limit(place(l), 1, ikernel)), (more &
      + 1.55d0)**2 <= min(q(l, 1), q(l, 2), q(l, 3))), (more + 1.4d0)** &
      2 <= q(l, 4))
end do
end subroutine
