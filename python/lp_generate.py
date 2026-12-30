"""Prints the kernels of lp_operators.py in Fortran and Python, with SymPy's cse, fcode and lambdify.

`python lp_generate.py` writes ../src/layerpot16/lap3d_kernel_autogen.f90, helm3d_kernel_autogen.f90 and sto3d_kernel_autogen.f90, each with the
function kernel_autogen. python() makes a function in memory, and inspect.getsource shows it.

A kernel is c R^-p times its value at the unit vector u = d/R and z = kR, with p-1 the number of its derivatives."""
from pathlib import Path
from sympy import Abs, Function, I, Matrix, Piecewise, Symbol, cse, exp, factor_terms, fcode, horner, lambdify, sqrt, symbols
from sympy.codegen.rewriting import create_expand_pow_optimization, optimize
from lp_operators import C, a, c, d, f, helm3d, helm3d_small, k, lap3d, n, sto3d, z

POWER = {'SLP': 1, 'DLP': 2, 'SLPn': 2, 'DLPn': 3, 'DLPnn': 4}
R, s, w, *u = symbols('R s w u1:4',real=True)
UNIT = [(R,sqrt(d.dot(d))),(s,1/R),*zip(u,d*s)]
class rsqrt(Function):                            # 1/sqrt in one step, in PyTorch
    def _torchcode(self, printer):
        return f'torch.rsqrt({printer._print(self.args[0])})'


FAST = [(s,rsqrt(d.dot(d))),(R,d.dot(d)*s),*UNIT[2:]]

def unit(name, K):
    """w times the components of a kernel at u and z, without the c, of a Hessian xx, xy, xz, yy, yz, zz."""
    K = [K[i] for i in (0,1,2,4,5,8)] if name == 'DLPnn' else Matrix([K])
    K = [w*factor_terms(x.subs(c,1).subs(d.dot(d),1).subs(k,z).subs(dict(zip(d,u)))) for x in K]
    K = [x.replace(lambda e: e.is_Rational and not e.is_Integer,lambda e: e.n(20)) for x in K]      # 0.5, not a division
    return [x.replace(lambda e: e.is_Add and e.free_symbols == {z} and e.is_polynomial(z),horner) for x in K]      # the series


def python(name, K, small=None, module='torch'):
    """A kernel as a function of d, n, a, f and k, for 'torch' or 'numpy'. Vectors are lists of 3 arrays. small is for |kR| < 1."""
    K = unit(name,K)
    if small is not None:
        K = [Piecewise((x,Abs(z) < 1),(y,True)) for x, y in zip(unit(name,small),K)]
    shared, K = cse(K)
    steps = (FAST if module == 'torch' else UNIT)+[(z,k*R),(w,C*s**POWER[name])]+shared, K
    return lambdify([d[:],n[:],a[:],f[:],k],K,module,cse=lambda _: steps)

def python_sum(name, K, small=None):
    """sum_j K(t_i-x_j) q_j at the targets t[i,:], over the nodes x[p,j,:] with normals n of the target's patch p[i].
    q is weight times density, a the target normals. A complex number is two reals."""
    import torch
    if not K.has(*f):                                             # the density multiplies the kernel
        q = f[0]+I*f[1] if K.has(k) else f[0]
        K, small = q*K, None if small is None else q*small
    K = python(name,K,small)

    @torch.compile(dynamic=True,recompile_limit=64)               # all the kernels share this code
    def total(t, x, n, q, p, a, k):
        x, n, q = [v[p].unbind(2) for v in (x,n,q)]
        g = q[0].shape[1] if t.device.type == 'mps' else 1        # nodes for one thread
        x, n, q = [[c.unflatten(1,(-1,g)) for c in (v*3)[:3]] for v in (x,n,q)]
        t, a = [[c[:,None] for c in v.unbind(1)] for v in (t,a)]
        u = 0
        for l in range(g):
            v = K([t[c]-x[c][...,l] for c in range(3)],[c[...,l] for c in n],a,[c[...,l] for c in q],k)
            u = u+torch.stack([y for c in v for y in ((c.real,c.imag) if c.is_complex() else (c,))])
        return u.sum(2).T
    return total


def fortran(equation, args, layers, small=None):
    """Writes the function kernel_autogen(layer,...) to ../src. small is for |kR| < 1."""
    names = {v[i]: Symbol(f'{v[i].name[0]}({i+1})') for v in (d,n,a,f) for i in range(3)}
    products = [create_expand_pow_optimization(9)]            # x*x for x**2
    used = set()

    def show(steps, tab):
        return ''.join(f'{tab}{x.strip()}\n' for v, e in steps
                       for x in fcode(optimize(e.xreplace(names),products),assign_to=v,source_format='free',standard=2008).split('\n'))

    def cases(layers, first, factor=1):
        text = '    select case(layer)\n'
        for name, K in layers.items():
            shared, K = cse([factor*x for x in unit(name,K)])
            used.update(v.name for v, _ in shared)
            text += f"    case({name})\n      w = {first}{'*s'*(POWER[name]-1)}\n"
            text += show(shared+[(f'v({i+1})',x) for i, x in enumerate(K)],'      ')
        return text+'    end select\n'

    if small:
        # exp(iz) goes into the weight, before the last factors 1/R, so that neither leaves the range of the numbers alone.
        large = cases(layers,'exp(-aimag(z))*(c*q*s*exp((0,1)*real(z)))',exp(-I*z))
        body = f"    z = k*R\n    if(abs(z) < 1) then\n{cases(small,'c*q*s')}    else\n{large}    end if\n"
    else:
        body = cases(layers,'c*s')
    kind = 'complex(r64),intent(in) :: k,q\n    complex(r64) :: z,w,' if small else 'real(r64) :: w,'
    text = f'''  ! Written by python/lp_generate.py from the formulas in python/lp_operators.py. Change them there.
  pure function kernel_autogen(layer,{args}) result(v)
    integer,intent(in) :: layer
    real(r64),dimension(3),intent(in) :: {','.join(v for v in args.split(',') if v in 'dnaf')}
    {kind}v({6 if 'DLPnn' in layers else 3}),{','.join(sorted(used,key=lambda v: int(v[1:])))}
    real(r64) :: R,s,u1,u2,u3
    real(r64),parameter :: c = {C}_r64

    v = 0
{show(UNIT[:1],'    ')}    if(R <= 1.e-150_r64) return
{show(UNIT[1:],'    ')}{body}  end function
'''
    path = Path(__file__).resolve().parents[1]/'src'/'layerpot16'/f'{equation}_kernel_autogen.f90'
    path.write_text(text)
    print(path)


if __name__ == '__main__':
    fortran('lap3d','d,n',lap3d)
    fortran('helm3d','k,d,n,q',helm3d,helm3d_small)
    fortran('sto3d','d,n,a,f',sto3d)
