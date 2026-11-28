# Corollary 1.2(a), proof: omega(v_2) = max of omega on [v_1, oo), omega(v_1) = min of omega on [v_0, oo).
# Cheer-Goldston (Math. Comp. 55 (1990)), Theorem 1: for v >= 2 the maximum and the minimum of omega on [v, oo)
# lie in [v, v+2]; Theorem 2 and Table 1: critical points and zeros of omega - e^-gamma.
# Here: omega on [1, 9] from power series (f = u*omega, f'(u) = omega(u-1); on each [k, k+1] a series about k+1/2
# with radius of convergence 3/2, 60 terms, accuracy about 1e-16), the zeros of omega', the values omega - e^-gamma
# against Table 1 of Cheer-Goldston, and both facts on [v_1, v_1+2] and [v_0, v_0+2].
import math
import numpy as np
from scipy.optimize import brentq

EMG = math.exp(-0.5772156649015329)
NT = 60

def series(kmax=9):
    a = {1: np.zeros(NT)}
    a[1][0] = 1.0                               # f = 1 on [1, 2]
    for k in range(2, kmax + 1):
        c = k - 0.5                             # centre of [k-1, k] (variable u-1)
        g = np.array([(-1.0) ** m / c ** (m + 1) for m in range(NT)])   # 1/(c + t)
        b = np.convolve(a[k - 1], g)[:NT]        # omega(u-1) = f_{k-1}(u-1)/(u-1) as a series in t = u - (k+1/2)
        new = np.zeros(NT)
        new[1:] = b[:-1] / np.arange(1, NT)
        f_left = np.polyval(a[k - 1][::-1], 0.5)  # f_{k-1}(k) (continuity at u = k)
        new[0] = f_left - np.polyval(new[::-1], -0.5)
        a[k] = new
    return a

A = series()

def omega(u):
    if u < 1: return 0.0
    k = min(int(math.floor(u)), max(A))
    return float(np.polyval(A[k][::-1], u - (k + 0.5))) / u

def domega(u):                                   # u omega'(u) = omega(u-1) - omega(u)
    return omega(u - 1) - omega(u)

W = lambda u: omega(u) - EMG

print('check: omega(2.5) = %.15f, (1 + log 1.5)/2.5 = %.15f' % (omega(2.5), (1 + math.log(1.5)) / 2.5))
print('       omega(3)   = %.15f, (1 + log 2)/3   = %.15f' % (omega(3.0), (1 + math.log(2)) / 3))

# zeros of omega' and of omega - e^-gamma on (2, 8.5): sign changes on a grid of step 1e-4, then brentq
us = np.arange(2.0005, 8.5, 1e-4)
d = np.array([domega(u) for u in us]); w = np.array([W(u) for u in us])
crit = [brentq(domega, us[i], us[i + 1], xtol=1e-14) for i in range(len(us) - 1) if d[i] * d[i + 1] < 0]
zeros = [brentq(W, us[i], us[i + 1], xtol=1e-14) for i in range(len(us) - 1) if w[i] * w[i + 1] < 0]

# Cheer-Goldston, Table 1 (values truncated to 5 digits): (critical point, omega - e^-gamma) and zeros
CG_crit = [(2.76322, 5.68380e-3), (3.46974, -6.36654e-4), (4.21753, 6.22072e-5), (4.99493, -5.01722e-6),
           (5.77973, 3.38871e-7), (6.56115, -2.03006e-8), (7.34605, 1.09487e-9), (8.13590, -5.33852e-11)]
CG_zeros = [2.48332, 3.22700, 4.00171, 4.78578, 5.56650, 6.35072, 7.14000, 7.93400]

print('\ncritical points v_i (zeros of omega\') and omega(v_i) - e^-gamma; in brackets Table 1 of Cheer-Goldston')
for i, (v, (vc, Wc)) in enumerate(zip(crit, CG_crit)):
    print('  v_%d = %.7f (%.5f)   omega - e^-gamma = %+.6e (%+.5e)   %s' % (i, v, vc, W(v), Wc, 'max' if W(v) > 0 else 'min'))
print('zeros of omega - e^-gamma: ' + ', '.join('%.5f (%.5f)' % (z, zc) for z, zc in zip(zeros, CG_zeros)))
ok = all(abs(v - vc) < 1e-5 for v, (vc, _) in zip(crit, CG_crit)) and all(abs(W(v) - Wc) <= 1e-5 * abs(Wc) + 1e-16 for v, (_, Wc) in zip(crit, CG_crit)) \
     and all(abs(z - zc) < 1e-4 for z, zc in zip(zeros, CG_zeros))
print('agreement with Table 1 (to the digits given there): %s' % ok)

v0, v1, v2, v3 = crit[:4]
print('\nfacts used in the proof of Corollary 1.2(a):')
print('  critical points in [v_1, v_1+2] = [%.5f, %.5f]: %s' % (v1, v1 + 2, ['%.5f' % v for v in crit if v1 - 1e-9 <= v <= v1 + 2]))
print('  omega(v_1+2) - e^-gamma = %+.3e < 0 < omega(v_2) - e^-gamma = %+.3e' % (W(v1 + 2), W(v2)))
print('  critical points in [v_0, v_0+2] = [%.5f, %.5f]: %s' % (v0, v0 + 2, ['%.5f' % v for v in crit if v0 - 1e-9 <= v <= v0 + 2]))
print('  omega(v_0+2) - e^-gamma = %+.3e > 0 > omega(v_1) - e^-gamma = %+.3e' % (W(v0 + 2), W(v1)))
grid1 = np.linspace(v1, v1 + 2, 200001); grid0 = np.linspace(v0, v0 + 2, 200001)
print('  max of omega on [v_1, v_1+2] at v_2: %s;  min of omega on [v_0, v_0+2] at v_1: %s'
      % (max(omega(u) for u in grid1[::100]) <= omega(v2) + 1e-15, min(omega(u) for u in grid0[::100]) >= omega(v1) - 1e-15))
