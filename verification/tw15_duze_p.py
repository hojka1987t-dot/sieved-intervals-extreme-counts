# Theorem 1.5 at large p, without primes: the main term of Proposition 3.1,
#   2 H_S(Y) - 2 H_0(Y) = 2 sum_m c_S(m) B(Y/m, p) - 2 B(Y, p),     Y = p^u,
# divided by the asymptotic formula  -2 L_S omega'(u) Y/log^2 p.  The ratio should tend to 1 like 1 + O(1/log p),
# for every finite S and every u > 1, u != 2 (also beyond u = 3).  The m > 10^12 (total weight < 10^-7) are left out.
import math, numpy as np
from funkcje import Fn
F = Fn(4000)
_gl = np.polynomial.legendre.leggauss(12)
MMAX = 1e12

def B_over_Y_table(u, L):
    """x -> B(p^x, p)/p^u = int_1^x omega(v) exp((v - u) L) dv  for u - log(MMAX)/L <= x <= u (0 below 1)"""
    lo = max(1.0, u - math.log(MMAX)/L - 1e-9)
    start = max(1.0, lo - 60.0/L)                      # the part below `start` is < e^-60 of the rest
    pts = sorted(set(list(np.linspace(start, lo, 400)) + list(np.linspace(lo, u, 3001)) + [float(k) for k in range(2, 8) if start < k < u]))
    pts = np.array(pts); cum = np.zeros(len(pts))
    for i in range(len(pts)-1):
        a, b = pts[i], pts[i+1]
        v = 0.5*(b-a)*_gl[0] + 0.5*(a+b)
        cum[i+1] = cum[i] + 0.5*(b-a)*float(np.dot(_gl[1], F.om(v)*np.exp((v-u)*L)))
    return pts, cum
def smooth_numbers(S, bound):
    out = [1]
    for l in S:
        new = []
        for m in out:
            q = m
            while q <= bound: new.append(q); q *= l
        out = new
    return np.array(sorted(out), dtype=float)
def LS(S): return sum(l*math.log(l)/(l-1)**2 for l in S)
EXPS = (6, 12, 24, 48, 96, 192)
print("ratio (main term)/(asymptotic formula) for log10 p =", ", ".join(map(str, EXPS)))
for u in (1.5, 1.8, 2.5, 3.3, 3.8):
    print(f" u = {u}: omega'(u) = {F.omp(u):+.6f}")
    tabs = {e: B_over_Y_table(u, e*math.log(10)) for e in EXPS}
    for S in ((2,), (3,), (2, 3), (2, 3, 5), (2, 3, 5, 7)):
        ms = smooth_numbers(S, MMAX)
        cs = np.ones(len(ms))
        for l in S: cs *= np.where(np.mod(ms, l) == 0, 1.0, (l-2)/(l-1))
        row = []
        for e in EXPS:
            L = e*math.log(10); pts, cum = tabs[e]
            x = u - np.log(ms)/L
            ok = (x > 1) & (cs > 0)
            xo = x[ok]
            i = np.clip(np.searchsorted(pts, xo, side='right') - 1, 0, len(pts)-2)
            a = pts[i]                                   # B at x = table value at the node below + Gauss-Legendre on [a, x]
            v = a[:, None] + 0.5*(xo - a)[:, None]*(_gl[0][None, :] + 1.0)
            part = 0.5*(xo - a)*np.sum(_gl[1][None, :]*F.om(v.ravel()).reshape(v.shape)*np.exp((v-u)*L), axis=1)
            Bm = cum[i] + part
            diff = 2*float(np.dot(cs[ok], Bm)) - 2*cum[-1]
            row.append(diff/(-2*LS(S)*F.omp(u)/L**2))
        print(f"    S = {str(S):13s} " + "  ".join(f"{r:8.4f}" for r in row))
