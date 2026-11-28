# Independent check of Corollary 1.2(c):  sigma^+(2) >= G(2, theta) with
#   G(2, theta) = rho(2/theta)/theta + int_0^{1/theta} rho(s)/(2 - theta s) ds      (omega(v) = 1/v on [1,2]),
# using only Dickman's rho, computed here by classical RK4 for the delay equation s rho'(s) = -rho(s-1)
# (a different integrator and step than in funkcje.py), and Simpson's rule.
import numpy as np, math
n = 20000                      # steps per unit
h = 1.0/n
N = 12*n
s = np.arange(N+1)*h
rho = np.ones(N+1)
# on [1,2]: rho = 1 - log s exactly (start of the method of steps)
rho[n:2*n+1] = 1 - np.log(s[n:2*n+1])
def interp(x):                 # cubic (4-point) interpolation of the already known rho at s = x
    j = int(x/h); j = min(max(j, 1), N-2); t = x/h - j
    y0, y1, y2, y3 = rho[j-1], rho[j], rho[j+1], rho[j+2]
    return y1 + 0.5*t*(y2 - y0 + t*(2*y0 - 5*y1 + 4*y2 - y3 + t*(3*(y1 - y2) + y3 - y0)))
for k in range(2*n, N):
    x = s[k]
    f = lambda xx: -interp(xx - 1)/xx          # rho(s-1) is known: s-1 <= current point - 1
    k1 = f(x); k2 = f(x + h/2); k4 = f(x + h)
    rho[k+1] = rho[k] + h*(k1 + 4*k2 + k4)/6   # RK4 reduces to Simpson: the right side does not depend on rho(x)
print(f"rho(2) = {rho[2*n]:.12f} (1 - log 2 = {1-math.log(2):.12f}); rho(3) = {rho[3*n]:.12f} (0.048608388291...); int rho = {np.sum((rho[:-1]+rho[1:])/2)*h:.10f} (e^gamma = 1.7810724180)")
def rho_at(x): return interp(x) if x < 11.9 else 0.0
def G2(theta, m=20000):
    b = 1.0/theta
    xs = np.linspace(0.0, b, 2*m+1)
    ys = np.array([rho_at(x) for x in xs])/(2 - theta*xs)
    simpson = (b/(2*m))/3*(ys[0] + ys[-1] + 4*ys[1:-1:2].sum() + 2*ys[2:-1:2].sum())
    return rho_at(2.0/theta)/theta + simpson
print(f"G(2, 0.402) = {G2(0.402):.8f}")
best = max((G2(t, 4000), t) for t in np.arange(0.390, 0.4141, 0.002))
print(f"largest value on the grid 0.390(0.002)0.414: {best[0]:.8f} at theta = {best[1]:.3f};   e^gamma omega(v_0) = 1.0101233")
