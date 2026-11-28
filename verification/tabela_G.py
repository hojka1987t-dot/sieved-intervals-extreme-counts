# The function G(u,theta) of Theorem 1.1: extreme values over theta, the bounds b^+(u) = sup_{v>=u,theta} G(v,theta),
# b^-(u) = inf_{v>=u,theta} G(v,theta), and the comparison with e^gamma max/min_{v>=u} omega(v)  (Maier; Granville-Lumley).
import numpy as np, sys, math
from scipy.optimize import brentq, minimize_scalar
from scipy.special import lambertw
from funkcje import Fn, G, EG
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
F = Fn(n)
om = lambda x: float(F.om(np.array([x]))[0])

# --- critical points of omega
zs = []
xs = np.arange(2.01, 7.0, 0.01); d = [F.omp(x) for x in xs]
for a, b, da, db in zip(xs[:-1], xs[1:], d[:-1], d[1:]):
    if da*db < 0: zs.append(brentq(F.omp, a, b, xtol=1e-13))
W1 = float(lambertw(1).real)
print("zeros of omega' on (2,7):", ", ".join(f"{z:.6f}" for z in zs))
print("omega there:             ", ", ".join(f"{om(z):.7f}" for z in zs))
print("e^gamma omega there:     ", ", ".join(f"{EG*om(z):.7f}" for z in zs))
print(f"v_0 = 1 + e^w = {1+math.exp(W1):.10f}, omega(v_0) = w = {W1:.10f} (w e^w = 1), e^gamma w = {EG*W1:.7f}")
print("omega(v_i - 1) - omega(v_i):", ", ".join(f"{om(z-1)-om(z):+.1e}" for z in zs))
print(f"G(2, 0.402) = {G(F, 2.0, 0.402):.6f};  G(u,1-) = {G(F, 1.5, 1-1e-12):.8f}, {G(F, 2.7, 1-1e-12):.8f}, {G(F, 4.2, 1-1e-12):.8f} (should be 1)")

# --- extremes over theta for each v
ths = np.concatenate([np.arange(0.004, 0.05, 0.002), np.arange(0.05, 0.9991, 0.005)])
def ext(v):
    g = np.array([G(F, v, t) for t in ths])
    res = []
    for sign, i in ((1, int(g.argmax())), (-1, int(g.argmin()))):
        a = ths[max(i-1, 0)]; b = ths[min(i+1, len(ths)-1)]
        r = minimize_scalar(lambda t: -sign*G(F, v, t), bounds=(a, b), method='bounded', options={'xatol': 1e-7})
        val, th = -sign*r.fun, r.x
        lim0 = EG*om(v)                       # theta -> 0
        if sign*(lim0 - val) > 0: val, th = lim0, 0.0
        if sign*(1.0 - val) > 0: val, th = 1.0, 1.0      # theta -> 1
        res.append((val, th))
    return res
step = 0.02
vs = np.round(np.arange(1.02, 6.0001, step), 4)
E = [ext(v) for v in vs]
gmax = np.array([e[0][0] for e in E]); tmax = np.array([e[0][1] for e in E])
gmin = np.array([e[1][0] for e in E]); tmin = np.array([e[1][1] for e in E])
vv = np.arange(1.0, 23.0, 0.0005); omv = F.om(vv)
maier_max = lambda u: EG*omv[vv >= u-1e-12].max()
maier_min = lambda u: EG*omv[vv >= u-1e-12].min()
def hull(u):
    m = vs >= u - 1e-9
    i = int(np.argmax(gmax[m])); j = int(np.argmin(gmin[m]))
    return gmax[m][i], vs[m][i], tmax[m][i], gmin[m][j], vs[m][j], tmin[m][j]
print("\n   u    sup_theta G(u,.) (theta)   b^+(u) (v, theta)        e^g max om |  inf_theta G(u,.) (theta)   b^-(u) (v, theta)        e^g min om")
for u in (1.2, 1.5, 1.8, 2.0, 2.2, 2.4, 2.5, 2.76, 3.0, 3.2, 3.5, 4.0, 4.5, 5.0):
    k = int(np.argmin(abs(vs-u)))
    bp, vp, tp, bm, vm, tm = hull(u)
    print(f"{u:5.2f}   {gmax[k]:.5f} ({tmax[k]:.3f})        {bp:.5f} ({vp:.2f}, {tp:.3f})   {maier_max(u):.5f}   |  {gmin[k]:.5f} ({tmin[k]:.3f})        {bm:.5f} ({vm:.2f}, {tm:.3f})   {maier_min(u):.5f}")
print("\nmargins on the grid of step", step)
print("   u     b^+ - e^g max om     b^- - e^g min om")
for u in vs:
    bp, vp, tp, bm, vm, tm = hull(u)
    print(f"{u:5.2f}   {bp-maier_max(u):+.3e} (v={vp:.2f}, th={tp:.3f})    {bm-maier_min(u):+.3e} (v={vm:.2f}, th={tm:.3f})")
