# Dickman's rho and Buchstab's omega (tabulated with step 1/n, splines between the integers) and G(u,theta) of (2)
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
EG = np.exp(0.5772156649015329)

def tabulate(n=4000, umax_rho=40, umax_om=24):
    h = 1.0/n
    # rho: rho=1 on [0,1]; rho'(u) = -rho(u-1)/u
    N = umax_rho*n
    u = np.arange(N+1)*h
    rho = np.ones(N+1)
    # Simpson-like: integrate rho'(t) = -rho(t-1)/t on each step with trapezoid + Richardson via exact pieces
    for k in range(n, N):
        f0 = -rho[k-n]/u[k]
        f1 = -rho[k+1-n]/u[k+1]
        # midpoint value by cubic-ish interpolation of rho(t-1): use average + curvature correction where available
        if k-n-1 >= 0 and k-n+2 <= N:
            rm = (-rho[k-n-1] + 9*rho[k-n] + 9*rho[k-n+1] - rho[k-n+2])/16.0
        else:
            rm = 0.5*(rho[k-n]+rho[k-n+1])
        fm = -rm/(u[k]+h/2)
        rho[k+1] = rho[k] + h*(f0+4*fm+f1)/6.0
    # omega: omega(u)=1/u on [1,2]; (u omega)' = omega(u-1)
    M = (umax_om-1)*n
    v = 1 + np.arange(M+1)*h
    om = 1.0/v
    g = v*om   # g = u*omega
    for k in range(n, M):
        f0 = om[k-n]; f1 = om[k+1-n]
        if k-n-1 >= 0 and k-n+2 <= M and (k-n) % n != 0 and (k-n+1) % n != 0:
            fm = (-om[k-n-1] + 9*om[k-n] + 9*om[k-n+1] - om[k-n+2])/16.0
        else:
            fm = 0.5*(f0+f1)
        g[k+1] = g[k] + h*(f0+4*fm+f1)/6.0
        om[k+1] = g[k+1]/v[k+1]
    return u, rho, v, om

class Fn:
    def __init__(self, n=4000):
        self.n = n
        u, rho, v, om = tabulate(n)
        self.u, self.rho_t, self.v, self.om_t = u, rho, v, om
        # piecewise splines between integers to respect kinks
        self.rho_s = [CubicSpline(u[i*n:(i+1)*n+1], rho[i*n:(i+1)*n+1]) for i in range(len(u)//n)]
        self.om_s = [CubicSpline(v[i*n:(i+1)*n+1], om[i*n:(i+1)*n+1]) for i in range(len(v)//n)]
    def rho(self, x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        i = np.clip(np.floor(x).astype(int), 0, len(self.rho_s)-1)
        for j in np.unique(i):
            m = (i == j)
            out[m] = self.rho_s[j](x[m])
        out[x < 0] = 0.0
        out[x >= len(self.rho_s)] = 0.0
        return out
    def om(self, x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        i = np.clip(np.floor(x-1).astype(int), 0, len(self.om_s)-1)
        for j in np.unique(i):
            m = (i == j)
            out[m] = self.om_s[j](x[m])
        out[x < 1] = 0.0
        return out
    def omp(self, x):
        j = int(np.clip(np.floor(x-1), 0, len(self.om_s)-1))
        return float(self.om_s[j](x, 1))

_gl = np.polynomial.legendre.leggauss(24)
def gl_int(f, a, b):
    x = 0.5*(b-a)*_gl[0] + 0.5*(b+a)
    return 0.5*(b-a)*np.dot(_gl[1], f(x))

def G(F, u, th):
    # G(u,theta) = rho(u/theta)/theta + int_0^{(u-1)/theta} rho(s) omega(u - theta s) ds
    smax = (u-1)/th
    # breakpoints: integers s (kinks of rho), and s where u - theta s is an integer >= 1 (kinks of omega)
    bp = set([0.0, smax])
    for k in range(1, int(np.floor(smax))+1):
        bp.add(float(k))
    for j in range(1, int(np.floor(u))+1):
        s = (u-j)/th
        if 0 < s < smax: bp.add(s)
    bp = sorted(bp)
    tot = 0.0
    for a, b in zip(bp[:-1], bp[1:]):
        if b - a < 1e-14: continue
        if a > 38: break
        tot += gl_int(lambda s: F.rho(s)*F.om(u - th*s), a, b)
    r = F.rho(np.array([u/th]))[0] if u/th < 39 else 0.0
    return r/th + tot
