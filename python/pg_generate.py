"""Prints the math of pg_operators.py in PyTorch and Fortran, with SymPy.

`python pg_generate.py` writes for orders 16, 8 and 4 ../src/patchgeom16/orders/vr16_autogen.f90, vr8_autogen.f90 and vr4_autogen.f90, with one
subroutine for each stage, and vr16_autogen.h, vr8_autogen.h and vr4_autogen.h with the numbers of the rule for the groups, for a
platform's own loop. The PyTorch functions, python_interpolate for step 1 and python_classify for step 2, are made in memory."""
from itertools import groupby, product
from pathlib import Path
import torch
from sympy import Add, Eq, Function, Idx, Indexed, IndexedBase, Piecewise, Symbol, UnevaluatedExpr, fcode, flatten, lambdify, symbols
from sympy.codegen.ast import Assignment, Declaration, Type, Variable, value_const
from sympy.codegen.fnodes import ArrayConstructor, Do, Subroutine, dimension, intent_in, intent_inout, reshape
import pg_operators as o


def python(args, out):
    """The formulas out as a function of args. Vectors are lists of 3 tensors."""
    return lambdify([v[:] if hasattr(v,'dot') else v for v in args],out,'torch',cse=True)


def python_interpolate():
    """x, normal, weight and density at the finer nodes of all patches, [p,j,:], with P and H from pg_tables_r64. The patch's first
    node is subtracted in the precision of the coordinates, and the rest is in the density's."""
    before, after = python([o.xu,o.xv,o.n0],[*o.N,o.side]), python([o.M,o.w0],[*o.normal,o.weight])

    @torch.compile(dynamic=True)
    def nodes(P, H, W, sx, snx, rts, rps, sigma):
        *N, side = before(*(v.unbind(2) for v in (rts,rps,snx)))
        N = torch.stack(N,2)*torch.sign(side.sum(1))[:,None,None]
        x = (torch.cat([sx-sx[:,:1],rts,rps],1)[:,:H.shape[1]].to(H).mT@H.T).mT
        v = (torch.cat([N.to(P),sigma],2).mT@P.T).mT
        *nx, w = after(v[:,:,:3].unbind(2),W)
        return sx[:,:1]+x, torch.stack(nx,2), w, v[:,:,3:]
    return nodes


dipole = python([o.s,o.q0],o.dipole)


class entry(Function):                            # x(i)
    def _torchcode(self, printer): return '{}[{}-1]'.format(*map(printer._print,self.args))


class over_nodes(Function):                       # a sum over the last axis, which stays
    def _torchcode(self, printer): return f'({printer._print(self.args[0])}).sum(-1,keepdim=True)'


def statements(equations):
    """The equations as steps for tensors, one after another. The nodes j are the last axis of a tensor and the targets l the only one.
    Every other index is written out: sx[2,j] is sx_2."""
    kept = lambda i: isinstance(i,Idx) and str(i) in ('j','l')
    def component(x):
        at = [i for i in x.indices if isinstance(i,Symbol)]       # another tensor, as in limit[place[l],1,1]
        name = Symbol('_'.join(str(i) for i in (x.base,*x.indices) if not kept(i) and i not in at))
        return entry(name,*at) if at else name
    tensors = lambda x: x.replace(lambda y: isinstance(y,Indexed),component)
    every = lambda indices: (dict(zip(indices,at)) for at in product(*(range(1,i.upper+2) for i in indices)))      # SymPy counts from 0

    out = []
    for e in equations:
        free = [i for i in getattr(e.lhs,'indices',()) if isinstance(i,Idx)]
        for at in every([i for i in free if not kept(i)]):
            rhs = 0
            for indices, terms in sums(e,free).items():
                x = Add(*(Add(*terms).subs({**at,**more}) for more in every([i for i in indices if not kept(i)])))
                rhs += over_nodes(tensors(x)) if any(map(kept,indices)) else tensors(x)
            out.append((tensors(e.lhs.subs(at)),rhs))
    return out


def python_classify(order, ikernel):
    """The group of every target t[l,:] of patch p[l], from the patches' nodes sx[p,j,:] and vertices v[p,k,:], with uv(2,nv), edge_mid(3,nv)
    and limit(3,:) for this kernel. First come the equations for a patch, and then those for a target."""
    given = {Symbol('ikernel',integer=True): ikernel}
    equations = []
    for e in o.classify(order):
        x = e.rhs.subs(given)
        if x.is_number: given[e.lhs] = x                          # what depends on the kernel alone
        else: equations.append(Eq(e.lhs,x))
    target = lambda e: any(str(i) == 'l' for i in e.atoms(Idx))
    before, after = (statements([e for e in equations if target(e) == way]) for way in (False,True))
    uv, edge_mid, limit, sx, v, t = map(symbols,('uv_1:3','edge_mid_1:4',f'limit_1:{len(o.LIMITS[order])+1}_{ikernel}','sx_1:4','v_1:4_1:4','tx_1:4'))
    done = {x for x, _ in after}
    shared = sorted({x for _, y in after for x in y.free_symbols}-done-{*t,*limit},key=str)      # what a target takes of its patch
    # clamp, as one of the two can be a number
    run = lambda args, steps, out: lambdify(args,out,[{'max': lambda x, y: torch.clamp(y,min=x)},'torch'],cse=lambda _: (steps,out))
    before = run([uv,edge_mid,sx,v],before,shared)
    after = run([limit,t,shared],after,[Symbol('group')])

    @torch.compile(dynamic=True,recompile_limit=64)               # all the kernels share this code
    def groups(uv, edge_mid, limit, sx, v, t, p):
        patch = before(uv.unbind(0),edge_mid.unbind(0),sx.unbind(2),v.mT.flatten(1)[:,:,None].unbind(1))
        return after(limit.unbind(1),t.unbind(1),[x[p,0] for x in patch])[0]
    return groups


def sums(e, free):
    """The terms of the right side by the indices that are summed."""
    out = {}
    for term in Add.make_args(e.rhs):
        out.setdefault(tuple(sorted(term.atoms(Idx)-set(free),key=str)),[]).append(term)
    return out


def loops(equations):
    """The equations as statements. Those in a row with the same indices on the left share their loops, and the other indices are sums."""
    def over(indices, body):
        for x in indices: body = [Do(body,x.label,1,x.upper+1)]            # SymPy counts from 0
        return body

    out = []
    for free, group in groupby(equations,lambda e: tuple(x for x in getattr(e.lhs,'indices',()) if isinstance(x,Idx))):
        body = []
        for e in group:
            summed = sums(e,free)
            rest = Add(*summed.pop((),()))                                 # added last, to keep the digits of the sums
            for indices, terms in summed.items():
                body += [Assignment(e.lhs,0),*over(indices,[Assignment(e.lhs,e.lhs+Add(*terms))])]
            if free and isinstance(rest,Piecewise): rest = UnevaluatedExpr(rest)      # merge, not if: the loop stays vector code
            if rest != 0:
                body.append(Assignment(e.lhs,e.lhs+rest if summed else rest))
        out += over(free,body)
    return out


def subroutine(name, args, equations, **tables):
    """The equations as a Fortran subroutine. What is not in args is local, and the sizes are those of the arrays. Each table has the
    numbers of a constant array, its last index first."""
    names = {str(x): x for kind in (Symbol,IndexedBase) for e in equations for x in e.atoms(kind)}
    done = {str(getattr(e.lhs,'base',e.lhs)) for e in equations}

    def declare(k, *way):
        x = names[k]
        size = [dimension(*x.shape)] if isinstance(x,IndexedBase) else []
        value = [reshape(ArrayConstructor(flatten(tables[k])),ArrayConstructor(x.shape))] if k in tables else []
        return Variable(Symbol(k),Type('integer' if x.is_integer else 'real(dp)'),*value,attrs=[*size,*way,*([value_const] if value else [])])
    body = [*(Declaration(declare(k)) for k in sorted(set(names)-set(args))),*loops(equations)]
    arguments = [declare(k,intent_inout if k in done else intent_in) for k in args]
    text = fcode(Subroutine(name,arguments,body),source_format='free',standard=2008,contract=False,name_mangling=False)
    return '\n'.join(x for x in text.split('\n') if x)+'\n'


def fortran(order):
    """Writes the subroutines of an order to ../src/patchgeom16/orders."""
    P = 'P H' if order == 4 else 'P'
    stages = [('interpolate',f'rows first n nin {P} W sx rts rps sigma x nx rho',o.interpolate(order),{}),
        ('classify','uv ikernel m edge_mid sx tx v group',o.classify(order),{'limit': o.limits(order)})]
    if order == 16: stages.insert(0,('nodes','g t w uv weight',o.nodes(),{}))   # only order 16 has rectangles
    text = [subroutine(f'pg{order}_{name}_autogen',args.split(),equations,**tables) for name, args, equations, tables in stages]
    path = Path(__file__).resolve().parents[1]/'src'/'patchgeom16'/'orders'/f'vr{order}_autogen.f90'
    path.write_text('\n'.join(['! Written by python/pg_generate.py from the math in python/pg_operators.py. Change it there.',*text]))
    print(path)
    braces = lambda x: str(x).replace('[','{').replace(']','}')
    numbers = [f'LIMIT[13][{len(o.LIMITS[order])}][3] = {braces(o.limits(order))}',f'ON_SURFACE = {o.ON_SURFACE[order]}',f'UNEVEN = {o.UNEVEN}']
    if order == 16: numbers.append(f'BALLS[13][2] = {braces([[f+(o.LARGER if k in o.HARDER else 0) for f in o.BALLS] for k in range(1,14)])}')
    path.with_suffix('.h').write_text('\n'.join(['/* Written by python/pg_generate.py from the math in python/pg_operators.py. Change it there. */',
        '/* LIMIT[ikernel-1][level][place-1] and the other numbers of classify. */',*(f'static const double {x};' for x in numbers),'']))


if __name__ == '__main__':
    for order in (16,8,4): fortran(order)
