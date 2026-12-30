! Written by python/pg_generate.py from the math in python/pg_operators.py. Change it there.
subroutine pg4_interpolate_autogen(rows, first, n, nin, P, H, W, sx, rts &
      , rps, sigma, x, nx, rho)
integer, intent(in) :: rows
integer, intent(in) :: first
integer, intent(in) :: n
integer, intent(in) :: nin
real(dp), dimension(rows, 10), intent(in) :: P
real(dp), dimension(rows, 30), intent(in) :: H
real(dp), dimension(rows), intent(in) :: W
real(dp), dimension(3, 10), intent(in) :: sx
real(dp), dimension(3, 10), intent(in) :: rts
real(dp), dimension(3, 10), intent(in) :: rps
real(dp), dimension(nin, 10), intent(in) :: sigma
real(dp), dimension(3, n), intent(inout) :: x
real(dp), dimension(3, n), intent(inout) :: nx
real(dp), dimension(nin, n), intent(inout) :: rho
integer :: c
real(dp), dimension(3, 10) :: d
integer :: i
integer :: j
integer :: k
real(dp), dimension(3, 10) :: normal
do j = 1, 10
   do c = 1, 3
      d(c, j) = -sx(c, 1) + sx(c, j)
   end do
end do
do j = 1, 10
   normal(1, j) = -rps(2, j)*rts(3, j) + rps(3, j)*rts(2, j)
   normal(2, j) = rps(1, j)*rts(3, j) - rps(3, j)*rts(1, j)
   normal(3, j) = -rps(1, j)*rts(2, j) + rps(2, j)*rts(1, j)
end do
do i = 1, n
   do c = 1, 3
      x(c, i) = 0
      do j = 1, 10
         x(c, i) = H(first + i, j + 10)*rts(c, j) + H(first + i, j + 20) &
      *rps(c, j) + H(first + i, j)*d(c, j) + x(c, i)
      end do
      x(c, i) = sx(c, 1) + x(c, i)
      nx(c, i) = 0
      do j = 1, 10
         nx(c, i) = P(first + i, j)*W(first + i)*normal(c, j) + nx(c, i)
      end do
   end do
end do
do i = 1, n
   do k = 1, nin
      rho(k, i) = 0
      do j = 1, 10
         rho(k, i) = P(first + i, j)*sigma(k, j) + rho(k, i)
      end do
   end do
end do
end subroutine

subroutine pg4_classify_autogen(uv, ikernel, m, edge_mid, sx, tx, v, &
      group)
real(dp), dimension(2, 10), intent(in) :: uv
integer, intent(in) :: ikernel
integer, intent(in) :: m
real(dp), dimension(3, 10), intent(in) :: edge_mid
real(dp), dimension(3, 10), intent(in) :: sx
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
real(dp), dimension(m, 3) :: d
integer :: e
real(dp), dimension(m, 3) :: flat
real(dp), dimension(3, 3) :: focus
real(dp), dimension(m, 3) :: inside
real(dp), dimension(3, 3) :: inward
integer :: j
integer :: l
real(dp), dimension(3) :: length
real(dp), parameter, dimension(3, 2, 13) :: limit = reshape([1.85d0, &
      1.87d0, 1.39d0, 1.29d0, 1.37d0, 1.11d0, 1.87d0, 1.87d0, 1.88d0, &
      1.29d0, 1.37d0, 1.29d0, 1.66d0, 1.71d0, 1.65d0, 1.18d0, 1.26d0, &
      1.15d0, 1.97d0, 1.97d0, 1.95d0, 1.43d0, 1.44d0, 1.36d0, 2.02d0, &
      2.02d0, 1.97d0, 1.48d0, 1.49d0, 1.43d0, 1.85d0, 1.87d0, 1.39d0, &
      1.29d0, 1.37d0, 1.11d0, 1.66d0, 1.71d0, 1.65d0, 1.18d0, 1.26d0, &
      1.15d0, 1.87d0, 1.87d0, 1.88d0, 1.29d0, 1.37d0, 1.29d0, 1.97d0, &
      1.97d0, 1.95d0, 1.43d0, 1.44d0, 1.36d0, 2.09d0, 2.09d0, 1.59d0, &
      1.43d0, 1.48d0, 1.17d0, 1.85d0, 1.87d0, 1.68d0, 1.24d0, 1.32d0, &
      1.21d0, 1.98d0, 1.98d0, 1.86d0, 1.43d0, 1.44d0, 1.32d0, 2.17d0, &
      2.17d0, 1.9d0, 1.54d0, 1.54d0, 1.35d0], [3, 2, 13])
real(dp), dimension(3, 10) :: off
real(dp), dimension(m, 3) :: over
real(dp), dimension(m, 3) :: part
integer, dimension(m) :: place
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
      do j = 1, 10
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
do j = 1, 10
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
do j = 1, 10
   do c = 1, 3
      uneven = uneven + off(c, j)**2
   end do
end do
uneven = 10*uneven/area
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
focus(1, 2) = v(1, 2)
focus(2, 2) = v(2, 2)
focus(3, 2) = v(3, 2)
focus(1, 3) = v(1, 3)
focus(2, 3) = v(2, 3)
focus(3, 3) = v(3, 3)
do e = 1, 3
   length(e) = sqrt((focus(1,       modulo(e, 3) + 1) - focus(1, e))**2 &
      + (focus(2,       modulo(e, 3) + 1) - focus(2, e))**2 + (focus(3, &
      modulo(e, 3) + 1) - focus(3, e))**2)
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
do e = 1, 3
   do l = 1, m
      d(l, e) = sqrt((flat(l, 1) - focus(1, e))**2 + (flat(l, 2) - focus &
      (2, e))**2 + (flat(l, 3) - focus(3, e))**2)
   end do
end do
do l = 1, m
   ratio(l) = min((d(l, 1) + d(l, 2))/length(1), (d(l, 1) + d(l, 3))/ &
      length(3), (d(l, 2) + d(l, 3))/length(2))
   place(l) = merge(2, merge(3, 1, 0.1d0*(ratio(l) - 1)**2*max(abs(rise( &
      1)), abs(rise(2)), abs(rise(3)), 1.0d-9*length(1)) >= abs((tx(1, &
      l) - v(1, 1))*axis(1, 1) + (tx(2, l) - v(2, 1))*axis(2, 1) + (tx( &
      3, l) - v(3, 1))*axis(3, 1) - 4.0d0*bary(l, 1)*bary(l, 2)*rise(2 &
      ) - 4.0d0*bary(l, 1)*bary(l, 3)*rise(1) - 4.0d0*bary(l, 2)*bary(l &
      , 3)*rise(3))), min(over(l, 1), over(l, 2), over(l, 3)) >= 0)
   group(l) = merge(1, merge(2, 3, ratio(l) >= uneven + limit(place(l), &
      2, ikernel)), ratio(l) >= uneven + limit(place(l), 1, ikernel))
end do
end subroutine
