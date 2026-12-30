"""The 13 kernels of layerpot16. Target x, source y, d = x-y, R = |d|, normal n at y, normal a at x, Stokes density f, wavenumber k.

lp_generate.py prints them in each language."""
from itertools import combinations_with_replacement
from sympy import Float, I, Matrix, N, Symbol, collect, cos, exp, expand, factor, factor_terms, hessian, series, sin, sqrt, symbols

d, n, a, f = [Matrix(symbols(f'{v}1:4',real=True)) for v in 'dnaf']
k, h = symbols('k h')
c, C = Symbol('c'), Float('0.0795774715459476679')    # 1/(4 pi), a factor of every kernel, and its value
R = sqrt(d.dot(d))


def grad(G):                                      # at x
    return Matrix([G]).jacobian(d).T.applyfunc(factor_terms)


# d.d, d.n, ..., each with a name for adding up terms
dots = {Symbol(f'{x[0]}{y[0]}',positive=x is y): x.dot(y) for x, y in combinations_with_replacement((d,n,a,f),2)}


def along(G, v):                                  # (v.grad) G at x, which keeps v.d and the other dot products whole
    return G.subs({x: x+h*y for x, y in zip(d,v)},simultaneous=True).diff(h).subs(h,0)


def dn(G):                                        # at y, along n
    return factor_terms(-along(G,n))


def traction(U, P, a):                            # of the flow U with pressure P and viscosity 1
    # J = U.jacobian(d)
    # return (J+J.T-P*eye(3))*a
    # The same, with the dot products whole: J a is the derivative along a, and J.T a the gradient of U.a
    T = (along(U,a).applyfunc(factor_terms)+grad(factor(U.dot(a)))-P*a).subs({x: y for y, x in dots.items()})
    return Matrix([collect(expand(x),y) for x, y in zip(T,d)]).subs(dots)


def scalar(G):
    return {'DLP': dn(G), 'SLP': G, 'SLPn': grad(G), 'DLPn': grad(dn(G))}


# Laplace
G = c/R
lap3d = scalar(G) | {'DLPnn': hessian(dn(G),d)}

# Helmholtz, and the same for |kR| < 1 with the series of sin(kR)/(kR)
z = Symbol('z')
sinc = N(series(sin(z)/z,z,0,20).removeO(),20).subs(z,k*R)
helm3d = scalar(c*exp(I*k*R)/R)
helm3d_small = scalar(c*(cos(k*R)/R+I*k*sinc))

# Stokes: velocity U and pressure P of a point force f. The DLP has velocity D and pressure 2 dn(P)
U = c/2*(f/R+f.dot(d)*d/R**3)
P = c*f.dot(d)/R**3
D = -traction(U,P,n).applyfunc(factor)
sto3d = {'DLP': D, 'SLP': U, 'SLPn': traction(U,P,a).applyfunc(factor), 'DLPn': traction(D,2*dn(P),a)}
