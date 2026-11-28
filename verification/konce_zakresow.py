# End points of the ranges in which the partially aligned windows improve the bounds e^gamma max/min omega,
# and two checks against Maier-Stewart: the threshold 1.500462... and their value g = 0.8667 at exponent 1.4622.
import numpy as np, sys, math
from scipy.optimize import brentq, minimize_scalar
from funkcje import Fn, G, EG
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
F = Fn(n)
om = lambda x: float(F.om(np.array([x]))[0])
ths = np.concatenate([np.arange(0.004, 0.05, 0.002), np.arange(0.05, 0.9991, 0.005)])
def ext(v, sign):
    g = np.array([G(F, v, t) for t in ths]); i = int((sign*g).argmax())
    a = ths[max(i-1, 0)]; b = ths[min(i+1, len(ths)-1)]
    r = minimize_scalar(lambda t: -sign*G(F, v, t), bounds=(a, b), method='bounded', options={'xatol': 1e-9})
    return -sign*r.fun, r.x
zs = [brentq(F.omp, a, b, xtol=1e-13) for a, b in ((2.5, 3.0), (3.2, 3.7), (4.0, 4.5), (4.8, 5.2))]
v0, v1, v2, v3 = zs
print("accuracy parameter n =", n)
for name, sign, target, lo, hi in (("sup_theta G(u,.) = e^g omega(v_0)", 1, EG*om(v0), 2.3, 2.5), ("sup_theta G(u,.) = e^g omega(v_2)", 1, EG*om(v2), 3.9, 4.15),
                                   ("inf_theta G(u,.) = e^g omega(v_1)", -1, EG*om(v1), 3.1, 3.3), ("inf_theta G(u,.) = e^g omega(v_3)", -1, EG*om(v3), 4.7, 4.95),
                                   ("inf_theta G(u,.) = e^g/2 (Maier-Stewart: 1.500462161)", -1, EG/2, 1.45, 1.55)):
    u = brentq(lambda x: ext(x, sign)[0] - target, lo, hi, xtol=1e-10)
    print(f"{name}: u = {u:.7f} (theta = {ext(u, sign)[1]:.4f})")
g, t = ext(1.4622, -1)
print(f"inf_theta G(1.4622, .) = {g:.5f} at theta = {t:.4f}, 1/theta = {1/t:.4f}   (Maier-Stewart: g = 0.8667 at sigma = 0.4622)")
g, t = ext(1.500462161, -1)
print(f"at u = 1.500462161: inf = {g:.9f} at 1/theta = {1/t:.6f}  (Maier-Stewart: v_min = 1.758121634), e^g/2 = {EG/2:.9f}")
for u, th in ((2.0, 0.402), (1.5, 0.176), (2.2, 0.129), (2.5, 0.282), (3.0, 0.148), (3.0, 0.501)):
    print(f"G({u},{th}) = {G(F, u, th):.9f}")
g, t = ext(2.0, 1); print(f"max_theta G(2,.) = {g:.9f} at theta = {t:.5f}")
