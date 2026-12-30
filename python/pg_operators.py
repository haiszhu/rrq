"""Steps 1 and 2 of a patch, as math. pg_generate.py prints them: the three lists of equations in Fortran, and in PyTorch the formulas of
step 1 at one node and the equations of step 2.

A function on the patch is a polynomial in (u,v), known by its values at the patch's nodes j. The nodes i are those of a level.
Indices count from 1, and one that is only on the right of an equation is summed."""
from sympy import Abs, Eq, Float, Idx, IndexedBase, Matrix, Max, Min, Mod, Or, Piecewise, sqrt, symbols

# The levels, for every kernel, then comes near. Order 16: L1 is VR20 on the patch. L2-1 and L2-2 are two rules on three rectangles,
# GL16 x GL16 and GL24 x GL24, which a target takes only on the rectangle it is close to. Order 8: L1 is VR12 and L2 is VR18, both on
# the patch. Order 4: L1 is VR5 and L2 is VR9.
# At order 16 L1 and L2-1 end at balls. These are their radii, and what is added for DLPn, DLPnn, Stokes DLP and SLPn.
BALLS, LARGER, HARDER = (1.40,1.55), .15, (4,5,9,10,12,13)

# The last level, and at orders 8 and 4 L1 too, ends at the ellipsoids around the edges. An ellipsoid has its foci at the ends a,b of an
# edge, and is as large as its ratio (|t-a|+|t-b|)/|a-b|, where t is the target less the bend of the patch, see classify. The limits of
# the ratio are for an error of 1e-14 at order 16, 1e-9 at order 8 and 1e-5 at order 4. There are three, for targets beside the patch,
# over it, and on the surface that continues it.
#    Laplace  DLP  SLPn SLP  DLPn DLPnn    Stokes DLP SLP SLPn DLPn        Helmholtz takes those of Laplace
LIMITS = {
    16: [[   (1.67,1.67,1.42,1.74,2.12,           1.67,1.60,1.67,2.12),    # L2-2, beside
             (1.79,1.79,1.77,1.80,2.16,           1.79,1.77,1.79,2.16),    # over
             (1.25,1.30,1.23,1.37,1.43,           1.29,1.26,1.29,1.34)]],  # on the surface
    8: [[    (1.74,1.66,1.47,1.74,1.80,           1.71,1.55,1.71,1.82),    # L1
             (1.74,1.66,1.47,1.74,1.80,           1.71,1.56,1.71,1.82),
             (1.49,1.66,1.50,1.74,1.78,           1.49,1.52,1.71,1.82)],
        [    (1.29,1.29,1.20,1.33,1.42,           1.33,1.29,1.33,1.42),    # L2
             (1.31,1.32,1.25,1.36,1.42,           1.36,1.30,1.36,1.42),
             (1.15,1.25,1.17,1.30,1.35,           1.20,1.19,1.33,1.42)]],
    4: [[    (1.85,1.87,1.66,1.97,2.02,           2.09,1.85,1.98,2.17),    # L1
             (1.87,1.87,1.71,1.97,2.02,           2.09,1.87,1.98,2.17),
             (1.39,1.88,1.65,1.95,1.97,           1.59,1.68,1.86,1.90)],
        [    (1.29,1.29,1.18,1.43,1.48,           1.43,1.24,1.43,1.54),    # L2
             (1.37,1.37,1.26,1.44,1.49,           1.48,1.32,1.44,1.54),
             (1.11,1.29,1.15,1.36,1.43,           1.17,1.21,1.32,1.35)]]}
ON_SURFACE = {16: .2, 8: .1, 4: .1}               # how far from it, as a part of the patch's own rise
UNEVEN = 200                                      # the limits grow by so much times how uneven the patch is, see classify


def array(name, *shape, **kind):
    return IndexedBase(name,shape=shape,**kind)


def column(x, k):
    return Matrix([x[1,k],x[2,k],x[3,k]])


# ---- Once: the nodes of a GL rule on the rectangles. There is one for each vertex, and they meet at the patch's center
def rectangle(v1, v2, v3):
    return v1, (v1+v2)/2, (v1+v2+v3)/3, (v1+v3)/2


def point(a, b, x1, x2, x3, x4):                  # (a,b) in [0,1]^2
    return (1-a)*(1-b)*x1+a*(1-b)*x2+a*b*x3+(1-a)*b*x4


def nodes():
    """t and w are the rule on [0,1]. Its points (t_p,t_q) go to the nodes uv, with weights W, on each of the rectangles."""
    a, b, g = *symbols('a b'), symbols('g',integer=True)
    t, w, uv, W = array('t',g), array('w',g), array('uv',2,g,g,3), array('weight',g,g,3)
    p, q, v, out = Idx('p',g), Idx('q',g), [Matrix([0,0]),Matrix([1,0]),Matrix([0,1])], []
    for e in (1,2,3):
        x = point(a,b,*rectangle(*v)).expand()
        area = x.jacobian([a,b]).det().expand()
        at = {a: t[p], b: t[q]}
        out += [Eq(uv[1,p,q,e],x[0].subs(at)), Eq(uv[2,p,q,e],x[1].subs(at)), Eq(W[p,q,e],w[p]*w[q]*area.subs(at))]
        v = v[1:]+v[:1]
    return out


# ---- Step 1, one linear operator: P = B_i B_j^-1, with the polynomials B at the nodes i and j. It is made with the tables
def normal_area(xu, xv):                          # the normal times the area, which is what P interpolates
    return xu.cross(xv)


def interpolate(order):
    """The patch has nodes sx, tangents rts and rps, and nin densities sigma. A level has the n rows of P after first, and their weights W.
    Its nodes get the positions x, the normals nx times area and weight, and the densities rho. At order 4 the positions have one degree
    more than the polynomials B: the rows of H take them from the nodes and the tangents."""
    nv, (rows, first, n, nin) = order*(order+1)//2, symbols('rows first n nin',integer=True)
    P, W, sigma = array('P',rows,nv), array('W',rows), array('sigma',nin,nv)
    x, nx, rho = array('x',3,n), array('nx',3,n), array('rho',nin,n)
    sx, rts, rps, d, N = (array(name,3,nv) for name in ('sx','rts','rps','d','normal'))
    i, j, c, k = Idx('i',n), Idx('j',nv), Idx('c',3), Idx('k',nin)
    moved = P[first+i,j]*d[c,j]
    if order == 4:
        H = array('H',rows,3*nv)
        moved = H[first+i,j]*d[c,j]+H[first+i,nv+j]*rts[c,j]+H[first+i,2*nv+j]*rps[c,j]
    return [
        Eq(d[c,j],sx[c,j]-sx[c,1]),                                        # so that a patch far from the origin loses no digits
        *map(Eq,column(N,j),normal_area(column(rts,j),column(rps,j))),
        Eq(x[c,i],sx[c,1]+moved),
        Eq(nx[c,i],W[first+i]*P[first+i,j]*N[c,j]),
        Eq(rho[k,i],P[first+i,j]*sigma[k,j])]


# At one node. The tangents xu, xv and the unit normal n0 at a node j give N, and summed over the patch, the sign of side turns N along n0.
# M = P N at a node i, where the rule has the weight w0, gives the unit normal and the weight.
xu, xv, n0, M, s, q0 = [Matrix(symbols(f'{v}1:4',real=True)) for v in ('xu','xv','n','M','s','q')]
w0 = symbols('w',real=True)
N = normal_area(xu,xv)
side = N.dot(n0)
area = sqrt(M.dot(M))
normal, weight = M/area, w0*area

# What the packed sum of order 4 takes of a node s, from the patch's first node, with the dipole q0 = normal weight density/(4 pi)
dipole = [*s, s.dot(s), *(-q0/2), -s.dot(q0)]


# ---- Step 2: a target takes the first level that is far enough from it
def dist2(x, y):
    return (x-y).dot(x-y)


def radius2(center, corners, least):              # a ball reaches the farthest corner, and is at least so large
    return Max(least,*(dist2(x,center) for x in corners))


def foci(order, *v):
    """The ends of the edges, once around the patch. Order 16 has a rectangle at each vertex, so its edges are the halves."""
    return [x for a, b in zip(v,v[1:]+v[:1]) for x in ((a,(a+b)/2) if order == 16 else (a,))]


def group16(ratio, near, L1, far, q1, q2, q3, q4):
    """From the squared distances in radii, q1 to q3 from the rectangles' balls and q4 from the patch's: -3 for L1, -2 for L2-1, and 3 near.
    L2-2 is -1, 0 or 1 for GL24 on rectangle 1, 2 or 3 and GL16 on the others, and 2 for GL24 on all three."""
    return Piecewise((-3,q4 >= L1),(-2,Min(q1,q2,q3) >= far),(3,ratio < near),
        (-1,Min(q2,q3) >= far),(0,Min(q3,q1) >= far),(1,Min(q1,q2) >= far),(2,True))


def group8(ratio, L1, near):                      # order 4 too
    """1 for L1, 2 for L2, and 3 near."""
    return Piecewise((1,ratio >= L1),(2,ratio >= near),(3,True))


def limits(order):                                # limit[place,level,ikernel], place 1 beside the patch, 2 over it, 3 on the surface
    return [[[place[k-1] for place in level] for level in LIMITS[order]] for k in (1,2,3,4,5,1,3,2,4,6,7,8,9)]


def classify(order):
    """The group of each target l, for a patch with the nodes sx and the vertices v. The patch is taken as its triangle plus a quadratic
    that is 0 at the vertices and bend in the middle of the edges, which is 4 bend_e l_e l_(e-1) for edge e, from vertex e-1 to e, at the
    barycentric coordinates l. The ellipsoids are around the triangle's straight edges, so the target is moved to flat, by the quadratic
    at the point of the triangle next to it.

    The limits are larger for an uneven patch: its nodes are not at their barycentric coordinates in the triangle, moved along
    the axis by the quadratic, but off by a distance, whose mean square is divided by twice the area."""
    nv, (kernel, m) = order*(order+1)//2, symbols('ikernel m',integer=True)
    tx, sx, v = array('tx',3,m), array('sx',3,nv), array('v',3,3)
    edge_mid, limit = array('edge_mid',3,nv), array('limit',3,len(LIMITS[order]),13)
    v1, v2, v3 = (column(v,k) for k in (1,2,3))
    around = foci(order,v1,v2,v3)
    n = len(around)
    S, axis, bend, rise = array('S',3,1), array('axis',3,1), array('bend',3,3), array('rise',3)
    inward, focus, length = array('inward',3,3), array('focus',3,n), array('length',n)
    bary, inside, scale, part, flat = array('bary',m,3), array('inside',m,3), array('scale',m), array('part',m,3), array('flat',m,3)
    over, d, ratio = array('over',m,3), array('d',m,n), array('ratio',m)
    place, group = (array(name,m,integer=True) for name in ('place','group'))
    uv, off, area, uneven = array('uv',2,nv), array('off',3,nv), *symbols('area uneven',real=True)
    c, b, e, j, l = Idx('c',3), Idx('b',3), Idx('e',n), Idx('j',nv), Idx('l',m)
    t, y, S1, N, edges = column(tx,l), Matrix([flat[l,k] for k in (1,2,3)]), column(S,1), column(axis,1), ((1,3),(2,1),(3,2))
    at = (1-uv[1,j]-uv[2,j],uv[1,j],uv[2,j])
    height = (t-v1).dot(N)-4*sum(rise[k]*bary[l,k]*bary[l,q] for k, q in edges)          # over the quadratic that continues the patch
    ellipsoids = [
        *map(Eq,S1,normal_area(v2-v1,v3-v1)),
        *map(Eq,N,S1/sqrt(S1.dot(S1))),
        Eq(bend[c,b],edge_mid[b,j]*sx[c,j]-(v[c,b]+v[c,Mod(b+1,3)+1])/2),        # from the middle of the straight edge to the patch's
        Eq(rise[b],column(bend,b).dot(N)),
        Eq(area,sqrt(S1.dot(S1))/2),
        *(Eq(off[k,j],sx[k,j]-sum(v[k,q]*at[q-1] for q in (1,2,3))-4*N[k-1]*sum(rise[p]*at[p-1]*at[q-1] for p, q in edges)) for k in (1,2,3)),
        Eq(uneven,off[c,j]**2),
        Eq(uneven,UNEVEN*uneven/(2*nv*area)),
        *map(Eq,column(inward,b),S1.cross(column(v,Mod(b+1,3)+1)-column(v,Mod(b,3)+1))/S1.dot(S1)),
        *(eq for k, x in enumerate(around,1) for eq in map(Eq,column(focus,k),x)),
        Eq(length[e],sqrt(dist2(column(focus,Mod(e,n)+1),column(focus,e)))),
        Eq(bary[l,b],(t-column(v,Mod(b,3)+1)).dot(column(inward,b))),            # 1 at vertex b
        Eq(inside[l,b],Max(bary[l,b],Float(0))),
        Eq(scale[l],4/(inside[l,1]+inside[l,2]+inside[l,3])**2),
        *(Eq(part[l,k],scale[l]*inside[l,k]*inside[l,q]) for k, q in edges),
        *(Eq(flat[l,k],tx[k,l]-sum(bend[k,q]*part[l,q] for q in (1,2,3))) for k in (1,2,3)),
        Eq(over[l,b],(y-column(v,Mod(b,3)+1)).dot(column(inward,b))),
        Eq(d[l,e],sqrt(dist2(y,column(focus,e)))),
        Eq(ratio[l],Min(*((d[l,k]+d[l,k%n+1])/length[k] for k in range(1,n+1)))),
        Eq(place[l],Piecewise((2,Min(*(over[l,k] for k in (1,2,3))) >= 0),
            (3,Abs(height) <= ON_SURFACE[order]*Max(*(Abs(rise[k]) for k in (1,2,3)),1e-9*length[1])*(ratio[l]-1)**2),(1,True)))]
    ends = [uneven+limit[place[l],k+1,kernel] for k in range(len(LIMITS[order]))]
    if order != 16: return [*ellipsoids,Eq(group[l],group8(ratio[l],*ends))]

    more = symbols('more',real=True)
    center, r2, q = array('center',3,4), array('r2',4), array('q',m,4)      # balls 1 to 3 are the rectangles', the last is the patch's
    x, i = rectangle(*(column(v,k) for k in (b,Mod(b,3)+1,Mod(b+1,3)+1))), Idx('i',4)
    return [*ellipsoids,
        Eq(more,Piecewise((LARGER,Or(*(Eq(kernel,k) for k in HARDER))),(0,True))),
        *map(Eq,column(center,4),(v1+v2+v3)/3),
        Eq(r2[4],radius2(column(center,4),(v1,v2,v3),area)),
        *map(Eq,column(center,b),(2*x[0]+x[1]+2*x[2]+x[3])/6),
        Eq(r2[b],radius2(column(center,b),x,area/6)),
        Eq(q[l,i],dist2(t,column(center,i))/r2[i]),
        Eq(group[l],group16(ratio[l],*ends,*((f+more)**2 for f in BALLS),*(q[l,k] for k in (1,2,3,4))))]
