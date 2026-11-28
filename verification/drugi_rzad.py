# Lemma 5.1 / Theorem 1.6(a) at large p, without primes: the main term H_S(T) = sum_m c_S(m) B(T/m, p) of Proposition 3.1
# against  sigma p^2/(2 log p) + U F_S(sigma),  U = p^2/(4 log^2 p),  T = sigma p^2.  The difference is O(p^2/log^3 p),
# so (H_S - sigma p^2/(2 log p))/U - F_S(sigma) should decrease like 1/log p.
import math, numpy as np
from funkcje import Fn
F = Fn(4000)
_gl = np.polynomial.legendre.leggauss(20)

def Bscaled(x_over_p2, L):
    """B(x, p)/p^2 for x = x_over_p2 * p^2 and L = log p (computed in the variable v = log t/log p, relative to p^2)"""
    if x_over_p2 <= 0: return 0.0
    u = 2 + math.log(x_over_p2)/L
    if u <= 1: return 0.0
    tot = 0.0
    # B = int_1^u omega(v) p^v dv ;  divide by p^2:  int_1^u omega(v) exp((v-2) L) dv ; only v within 60/L of u matters
    a = max(1.0, u - 60.0/L)
    pts = sorted(set([a, u] + [k for k in (2.0, 3.0) if a < k < u]))
    for lo, hi in zip(pts[:-1], pts[1:]):
        n = max(1, int((hi-lo)*L/0.5) + 1); h = (hi-lo)/n
        for i in range(n):
            l0 = lo + i*h; v = 0.5*h*_gl[0] + l0 + 0.5*h
            tot += 0.5*h*float(np.dot(_gl[1], F.om(v)*np.exp((v-2)*L)))
    return tot

def smooth_numbers(S, bound):
    out = [1]
    for l in S:
        new = []
        for m in out:
            q = m
            while q <= bound: new.append(q); q *= l
        out = new
    return sorted(out)
def wS(S, m):
    c = 1.0
    for l in S:
        if m % l: c *= (l-2)/(l-1)
    return c/m
def FS(S, x, mmax=10**7):
    Ls = sum(l*math.log(l)/(l-1)**2 for l in S)
    return x*(1 - math.log(x) + Ls) + 2*sum(wS(S, m)*(m - x + x*math.log(x/m)) for m in smooth_numbers(S, x) if m <= x)

print("   S            sigma   F_S(sigma)   (H_S(sigma p^2) - sigma p^2/(2 log p))/U  for log10 p = 6, 12, 24, 48, 96     [difference times log p]")
for S in ((), (2,), (2, 3), (2, 3, 5)):
    for sig in (0.5, 2.0, 8.0, 30.0):
        row = []; scaled = []
        for e in (6, 12, 24, 48, 96):
            L = e*math.log(10)
            # H/p^2 = sum_m c_S(m) B(sigma p^2/m)/p^2 ; terms with sigma p^2/m <= p vanish, i.e. m >= sigma p
            H = 0.0
            for m in smooth_numbers(S, min(sig*math.exp(min(L, 40.0)), 1e12)):
                c = wS(S, m)*m
                if c > 0: H += c*Bscaled(sig/m, L)
            val = (H - sig/(2*L))*4*L*L
            row.append(val); scaled.append((val - FS(S, sig))*L)
        print(f"   {str(S):10s}  {sig:5.1f}   {FS(S, sig):9.4f}    " + "  ".join(f"{v:9.4f}" for v in row) + "     [" + ", ".join(f"{v:+.2f}" for v in scaled) + "]")
