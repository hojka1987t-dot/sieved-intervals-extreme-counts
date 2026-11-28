# Section 5.3: the switches C_l between the central costs 2 F_{S_l}(C/2) of consecutive initial segments S_l,
# and the growth law C_l ~ const * l^{m_0}.  (Closed form (11) for F_S with prefix sums of the weights w_S.)
import numpy as np, math
from scipy.optimize import brentq
def primes_upto(n):
    s = np.ones(n+1, bool); s[:2] = False
    for i in range(2, int(n**0.5)+1):
        if s[i]: s[i*i::i] = False
    return np.nonzero(s)[0]
X = 3_000_000
ms = np.arange(X+1, dtype=np.float64); logm = np.zeros(X+1); logm[1:] = np.log(ms[1:])
def prefix(w): return np.cumsum(w), np.cumsum(w*ms), np.cumsum(w*logm)
def Fval(pre, L, x):
    A0, A1, AL = pre; k = int(math.floor(x))
    return x*(1-math.log(x)+L) + 2*(A1[k] - x*A0[k] + x*math.log(x)*A0[k] - x*AL[k])
def update(w, l):
    new = w*(l-2)/(l-1); q = l; k = 1
    while q <= X:
        idx = np.arange(q, X+1, q); new[idx] += w[idx//q]*float(l)**(-k); q *= l; k += 1
    return new
P = [int(p) for p in primes_upto(3200)]
w = np.zeros(X+1); w[1] = 1.0; L = 0.0
w = update(w, 2); L += 2*math.log(2)
pre0 = prefix(w); prev = 20.0
out = []
for l in P[1:]:
    w1 = update(w, l); L1 = L + l*math.log(l)/(l-1)**2
    pre1 = prefix(w1)
    f = lambda C: Fval(pre0, L, C/2) - Fval(pre1, L1, C/2)
    # scan upward for the last sign change (- to +) of F_{S_l^-} - F_{S_l}
    C = max(8.0, 0.6*prev); step = max(0.5, prev/400); v0 = f(C); lo = None
    while C < min(8*prev+400, 2*X-2):
        C2 = C+step; v = f(C2)
        if v0 < 0 and v >= 0: lo = (C, C2)
        v0 = v; C = C2
        if lo and C > 1.6*lo[1]: break
    if lo is None: print("no switch", l); break
    out.append((l, brentq(f, lo[0], lo[1])))
    w, L, pre0, prev = w1, L1, pre1, out[-1][1]
m0 = 1.4003003600
r = np.array([C/l**m0 for (l, C) in out]); ls = np.array([o[0] for o in out])
for (l, C) in out[:12]:
    print(f"l = {l:3d}   C_l = {C:10.3f}   C_l/l^m0 = {C/l**m0:.3f}")
for lo, hi in ((5, 100), (100, 1000), (1000, 3200)):
    m = (ls > lo) & (ls <= hi)
    print(f"{lo} < l <= {hi}: C_l/l^m0 in [{r[m].min():.2f}, {r[m].max():.2f}]  ({m.sum()} switches)")
print(f"last switch: l = {out[-1][0]}, C_l = {out[-1][1]:.1f}")
