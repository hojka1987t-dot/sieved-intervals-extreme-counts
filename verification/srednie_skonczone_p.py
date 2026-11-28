# Partially aligned windows at finite p (Theorem 1.1): the mean of #(G(N) cap [X-Y, X+Y]) over the multiples X of
# Q_z = prod_{z < l <= p} l is exactly 2 A_z(Y) phi(P_z)/P_z, A_z(Y) = #{1 <= t <= Y : no prime factor in (z, p]}.
# Ratio to the mean (2Y+1) phi(N)/N of all windows, for every prime threshold z, against G(u, theta), theta = log z/log p.
import numpy as np, math, sys
from wspolne import primes_upto, F
from funkcje import G, EG

def A_all(p, Y, zs, seg=1 << 24):
    """A_z(Y) for all z in zs (increasing list of thresholds), sieving by the primes in (z, p] in decreasing order"""
    P = primes_upto(p)[::-1]
    out = {z: 0 for z in zs}
    lo = 1
    while lo <= Y:
        hi = min(Y, lo + seg - 1)
        ok = np.ones(hi - lo + 1, bool)
        todo = sorted(zs, reverse=True)
        for l in P:
            while todo and l <= todo[0]:
                out[todo[0]] += int(ok.sum()); todo.pop(0)
            if not todo: break
            ok[(-lo) % l::l] = False
        for z in todo: out[z] += int(ok.sum())
        lo = hi + 1
    return out

cases = [(997, 2.0), (9973, 2.0), (31991, 2.0), (997, 1.5), (9973, 1.5), (997, 2.5), (997, 3.0)]
if len(sys.argv) > 1: cases += [(99991, 2.0), (9973, 2.5)]
for p, u in cases:
    Y = int(p**u)
    P = primes_upto(p)
    zs = [1] + [l for l in P if l <= p**0.9]          # z = 1: no shifted primes (windows centred at multiples of N)
    A = A_all(p, Y, zs)
    rows = []
    for z in zs:
        prod = 1.0
        for l in P:
            if l > z: prod *= 1 - 1/l
        mean_ratio = 2*A[z]/((2*Y+1)*prod) if z > 1 else (2*A[z] )/((2*Y+1)*prod)
        rows.append((z, mean_ratio))
    zmax = max(rows[1:], key=lambda r: r[1]); zmin = min(rows[1:], key=lambda r: r[1])
    th = np.linspace(0.01, 0.99, 197)
    g = np.array([G(F, u, t) for t in th])
    print(f"p={p} u={u} Y={Y}: windows at 0: {rows[0][1]:.4f} (e^g omega(u) = {EG*float(F.om(np.array([u]))[0]):.4f}); "
          f"largest mean {zmax[1]:.4f} at z={zmax[0]} (theta={math.log(zmax[0])/math.log(p):.3f}), sup G = {g.max():.4f} at theta={th[g.argmax()]:.3f}; "
          f"smallest mean {zmin[1]:.4f} at z={zmin[0]} (theta={math.log(zmin[0])/math.log(p):.3f}), inf G = {g.min():.4f} at theta={th[g.argmin()]:.3f}")
    sel = [r for r in rows if r[0] in (1, 2, 3, 5, 7, 11, 13, 17, 23, 31, 41, 61, 97)]
    print("      z: mean/overall mean, G(u, log z/log p):  " + "  ".join(f"{z}: {m:.4f}, {G(F, u, math.log(z)/math.log(p)) if z > 1 else EG*float(F.om(np.array([u]))[0]):.4f};" for z, m in sel))
