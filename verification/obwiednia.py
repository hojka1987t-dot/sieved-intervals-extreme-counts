# Theorem 1.6 and Table 4: the second-order cost at y = C p^2.
#   F_S(x) = x(1 - log x + L_S) + 2 sum_{m <= x} w_S(m) (m - x + x log(x/m)),   J_S(s,C) = F~_S(s+C) - F~_S(s),
# least cost over the offsets s and the sets S, with the rescaling E(C) = C inf_{C' >= C} m(C')/C'.
import numpy as np, math, itertools, sys
from scipy.optimize import minimize_scalar, brentq
L2 = math.log(2)
def primes_upto(n):
    s = np.ones(n+1, bool); s[:2] = False
    for i in range(2, int(n**0.5)+1):
        if s[i]: s[i*i::i] = False
    return [int(x) for x in np.nonzero(s)[0]]
X = 6000
ms = np.arange(X+1, dtype=float); logm = np.zeros(X+1); logm[1:] = np.log(ms[1:])
def weights(S):
    """w_S(m) for m <= X"""
    w = np.zeros(X+1); w[1] = 1.0
    for l in S:
        new = w*(l-2)/(l-1); q = l; k = 1
        while q <= X:
            idx = np.arange(q, X+1, q); new[idx] += w[idx//q]*float(l)**(-k); q *= l; k += 1
        w = new
    return w
fam = {}
def family(S):
    S = tuple(S)
    if S not in fam:
        w = weights(S)
        fam[S] = (np.cumsum(w), np.cumsum(w*ms), np.cumsum(w*logm), sum(l*math.log(l)/(l-1)**2 for l in S))
    return fam[S]
def FS(S, x):
    if x <= 0: return 0.0
    A0, A1, AL, Ls = family(S); k = int(math.floor(x))
    return x*(1-math.log(x)+Ls) + 2*(A1[k] - x*A0[k] + x*math.log(x)*A0[k] - x*AL[k])
def J(S, s, C):
    a, b = s, s+C
    if a >= 0: return FS(S, b) - FS(S, a)
    if b <= 0: return FS(S, -a) - FS(S, -b)
    return FS(S, -a) + FS(S, b)
def best_offset(S, C):
    ss = np.linspace(-C-4, 4, 4000)
    v = [J(S, s, C) for s in ss]; i = int(np.argmin(v))
    r = minimize_scalar(lambda s: J(S, s, C), bounds=(ss[max(i-2, 0)], ss[min(i+2, len(ss)-1)]), method='bounded', options={'xatol': 1e-10})
    return r.fun, r.x
P60 = primes_upto(60)
SEG = {l: tuple(q for q in P60 if q <= l) for l in P60}          # S_l
OFFS = [(), (2,), (2, 3), (2, 3, 5)]
CENTRAL = [S for r in range(5) for S in itertools.combinations((2, 3, 5, 7), r) if S not in OFFS] + [SEG[l] for l in P60 if l >= 11]
def m_all(C):
    best = None
    for S in OFFS:
        v, s = best_offset(S, C)
        if best is None or v < best[0]: best = (v, S, s)
    for S in CENTRAL:
        v = J(S, -C/2, C)
        if v < best[0]: best = (v, S, -C/2)
    return best

# ---- self-test of the closed form against the definition (S = {2,3}, numerical quadrature of K_S)
def K_direct(S, sig, mmax=200000):
    """K_S(sig) from the definition; the m > mmax are added exactly: sum w (log m - log sig) = L_S - sum_{m<=mmax} w log m - log sig (1 - sum_{m<=mmax} w)"""
    w = weights_big(S, mmax); m = np.nonzero(w)[0]
    Ls = sum(l*math.log(l)/(l-1)**2 for l in S)
    head = float(np.dot(w[m], np.abs(math.log(sig) - np.log(m))))
    return head + (Ls - float(np.dot(w[m], np.log(m)))) - math.log(sig)*(1 - float(w[m].sum()))
def weights_big(S, mmax):
    w = np.zeros(mmax+1); w[1] = 1.0
    for l in S:
        new = w*(l-2)/(l-1); q = l; k = 1
        while q <= mmax:
            idx = np.arange(q, mmax+1, q); new[idx] += w[idx//q]*float(l)**(-k); q *= l; k += 1
        w = new
    return w
for S in ((2,), (2, 3)):
    h = 1e-4; x = 37.3
    print(f"check S={S}: F_S'(x) = {(FS(S, x+h)-FS(S, x-h))/(2*h):.6f}, K_S(x) from the definition = {K_direct(S, x):.6f}; sum of w_S(m), m <= {X}: {family(S)[0][-1]:.6f}")
print(f"F_(2)(8) = {FS((2,), 8.0):.10f}, 12 log 2 = {12*L2:.10f}")

# ---- end points of the pieces
nu0 = lambda C: (math.sqrt(C*C+4) - C)/2
os0 = lambda C: C*math.log((C+math.sqrt(C*C+4))/2) - math.sqrt(C*C+4) + 2          # window [nu, nu+C] at 0, nu(nu+C) = 1
cen0 = lambda C: C*math.log(C/2) - C + 4                                            # central at 0 (C >= 2)
def os2(C):                                                                         # window ending before N/2
    r = minimize_scalar(lambda x: FS((2,), x+C) - FS((2,), x), bounds=(1e-6, 2.0), method='bounded', options={'xatol': 1e-12})
    return r.fun, r.x
cen = lambda S, C: 2*FS(S, C/2)
print(f"check: one-sided at 0 at C = 1, 2: {os0(1.0):.6f}, {os0(2.0):.6f}; by minimisation: {best_offset((), 1.0)[0]:.6f}, {best_offset((), 2.0)[0]:.6f}")
print("end points:")
print(f"  one-sided at 0 = central at 0:             C = {brentq(lambda C: os0(C)-cen0(C), 2.5, 4):.6f}")
print(f"  one-sided at 0 = C log 2 (rescaled):       C = {brentq(lambda C: os0(C)-C*L2, 2.5, 4):.6f}")
print(f"  central at 0 = one-sided at N/2:           C = {brentq(lambda C: cen0(C)-os2(C)[0], 6, 9):.6f}  (nu = {os2(brentq(lambda C: cen0(C)-os2(C)[0], 6, 9))[1]:.4f})")
print(f"  central at 0 = central at N/2:             C = {brentq(lambda C: cen0(C)-cen((2,), C), 8, 14):.6f}")
C1 = brentq(lambda C: os2(C)[0]-1.5*C*L2, 11, 13.2)
print(f"  one-sided at N/2 = (3/2) C log 2:          C = {C1:.10f}")
Cs = brentq(lambda C: os2(C)[0]-cen((2,), C), 12, 15)
print(f"  one-sided at N/2 = central at N/2:         C = {Cs:.10f}  (nu = {os2(Cs)[1]:.10f}); gain of the rescaled window there: {cen((2,), Cs)-1.5*Cs*L2:.6f}")
prev = (2,)
for l in (3, 5, 7, 11, 13, 17, 19, 23):
    S = SEG[l]
    lo, hi = 20.0, 3000.0
    c = brentq(lambda C: cen(S, C)-cen(prev, C), lo, hi)
    print(f"  central S_{l} = central S_{prev[-1]}:               C = {c:.3f}")
    prev = S

if len(sys.argv) > 1 and sys.argv[1] == 'quick': sys.exit()
# ---- the envelope on a grid
grid = np.concatenate([np.arange(0.25, 20, 0.05), np.arange(20, 1201, 1.0)])
vals = [m_all(C) for C in grid]
per = np.array([v[0]/C for v, C in zip(vals, grid)])
def name(S):
    if S == (): return "0"
    if S == (2,): return "N/2"
    if S == (2, 3): return "N/6"
    return "S=" + ",".join(map(str, S)) if len(S) <= 4 else f"S_{S[-1]}"
print("\nfamilies attaining the least cost of an aligned window on the grid (C from, C to, centre, central?):")
start = 0
for i in range(1, len(grid)+1):
    key = lambda j: (vals[j][1], abs(vals[j][2] + grid[j]/2) < 1e-6*max(1, grid[j]))
    if i == len(grid) or key(i) != key(start):
        print(f"   {grid[start]:8.2f} {grid[i-1]:8.2f}   {name(vals[start][1]):>10s}   {'central' if key(start)[1] else 'off-centre, s = %.3f .. %.3f' % (vals[start][2], vals[i-1][2])}")
        start = i
d = np.diff(per); idx = np.nonzero(d < -1e-10)[0]
grp = np.split(idx, np.nonzero(np.diff(idx) != 1)[0]+1) if len(idx) else []
print("the cost per unit length m(C)/C decreases on:", [(round(float(grid[g[0]]), 2), round(float(grid[g[-1]+1]), 2)) for g in grp])
def envelope(C):
    v = m_all(C); mask = grid >= C
    j = int(np.argmin(per[mask])); pv = per[mask][j]
    if pv < v[0]/C - 1e-9: return C*pv, "rescaled from C' = %.2f" % grid[mask][j]
    return v[0], ""
print("\n        C     E_0(C) (near 0)   least aligned  [centre, s]             E*(C)      E*(C)/C")
for C in (1, 2, 3.25, 4, 6, 7.5201, 8, 10, 12.9351, 13.2367, 14, 16, 20, 30, 46.869, 60, 100, 120.448, 200, 215.963, 300, 360.495, 490.768, 500, 1000):
    v0, s0 = best_offset((), C); v = m_all(C); E, how = envelope(C)
    print(f"{C:9.4f}   {v0:11.4f}      {v[0]:11.4f}  [{name(v[1]):>8s}, {v[2]:9.3f}]   {E:11.4f}   {E/C:7.4f}   {how}")
