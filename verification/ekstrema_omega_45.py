# Independent check of ekstrema_omega.py in 45-digit decimal arithmetic (Python standard library only).
# Buchstab's omega and Dickman's rho from power series on [k, k+1] about k+1/2 (130 terms; the radius of
# convergence is 3/2, so the truncation error is far below 1e-45 on [k, k+1]).
# 1) critical points v_0 ... v_7 of omega and the values omega(v_i) - e^-gamma (compare with ekstrema_omega.txt
#    and Table 1 of Cheer-Goldston); the signs of omega - e^-gamma at v_1+2 and v_0+2 used in the proof of
#    Corollary 1.2(a).
# 2) a second route to the facts of Corollary 1.2(a) that does not use Theorem 1 of Cheer-Goldston:
#    with the classical bound |omega(u) - e^-gamma| <= rho(u-1)/u (a consequence of F = e^g(omega + rho(u-1)/u),
#    f = e^g(omega - rho(u-1)/u) and f < 1 < F for the linear sieve functions), find u_2 with
#    rho(u_2-1)/u_2 = omega(v_2) - e^-gamma and u_1 with rho(u_1-1)/u_1 = e^-gamma - omega(v_1); then list the
#    critical points in [v_1, u_2] and [v_0, u_1].
from decimal import Decimal as D, getcontext
getcontext().prec = 45
NT = 130
HALF = D(1) / 2
GAMMA = D('0.57721566490153286060651209008240243104215933593992')
EMG = (-GAMMA).exp()

def omega_series(kmax=9):
    a = {1: [D(1)] + [D(0)] * (NT - 1)}            # u*omega = 1 on [1, 2]
    for k in range(2, kmax + 1):
        c = D(k) - HALF
        g = [(-1) ** m / c ** (m + 1) for m in range(NT)]
        b = [sum(a[k - 1][j] * g[n - j] for j in range(n + 1)) for n in range(NT)]
        new = [D(0)] + [b[n - 1] / n for n in range(1, NT)]
        left = sum(a[k - 1][n] * HALF ** n for n in range(NT))
        new[0] = left - sum(new[n] * (-HALF) ** n for n in range(NT))
        a[k] = new
    return a

def rho_series(kmax=9):
    a = {0: [D(1)] + [D(0)] * (NT - 1)}            # rho = 1 on [0, 1]
    for k in range(1, kmax + 1):
        c = D(k) + HALF                            # rho'(u) = -rho(u-1)/u, u = c + t
        g = [(-1) ** m / c ** (m + 1) for m in range(NT)]
        b = [-sum(a[k - 1][j] * g[n - j] for j in range(n + 1)) for n in range(NT)]
        new = [D(0)] + [b[n - 1] / n for n in range(1, NT)]
        left = sum(a[k - 1][n] * HALF ** n for n in range(NT))
        new[0] = left - sum(new[n] * (-HALF) ** n for n in range(NT))
        a[k] = new
    return a

AO, AR = omega_series(), rho_series()

def horner(coef, t):
    s = D(0)
    for x in reversed(coef): s = s * t + x
    return s

def omega(u):
    k = int(u)
    return horner(AO[k], u - (k + HALF)) / u

def rho(u):
    k = int(u)
    return horner(AR[k], u - (k + HALF))

def W(u): return omega(u) - EMG
def dW(u): return omega(u - 1) - omega(u)          # u * omega'(u)

def bisect(f, a, b, steps=120):
    fa = f(a)
    for _ in range(steps):
        m = (a + b) / 2; fm = f(m)
        if (fm > 0) == (fa > 0): a, fa = m, fm
        else: b = m
    return (a + b) / 2

print('checks: omega(2.5) - (1 + log 1.5)/2.5 = %.1e;  rho(2) - (1 - log 2) = %.1e'
      % (omega(D('2.5')) - (1 + D('1.5').ln()) / D('2.5'), rho(D(2)) - (1 - D(2).ln())))

approx = ['2.7632228', '3.4697489', '4.2175394', '4.9949361', '5.7797392', '6.5611593', '7.3460516', '8.1359036']
crit = [bisect(dW, D(a) - D('0.001'), D(a) + D('0.001')) for a in approx]
print('\ncritical points of omega and omega(v_i) - e^-gamma (45 digits):')
for i, v in enumerate(crit):
    print('  v_%d = %s   omega - e^-gamma = %+.10e' % (i, str(v)[:14], float(W(v))))
v0, v1, v2, v3 = crit[:4]
print('\nsigns used in the proof of Corollary 1.2(a):')
print('  omega(v_1+2) - e^-gamma = %+.10e   (negative)' % float(W(v1 + 2)))
print('  omega(v_0+2) - e^-gamma = %+.10e   (positive)' % float(W(v0 + 2)))

t2, t1 = W(v2), -W(v1)
u2 = bisect(lambda u: rho(u - 1) / u - t2, D(5), D(7))
u1 = bisect(lambda u: rho(u - 1) / u - t1, D(4), D(6))
print('\nsecond route (classical bound |omega(u) - e^-gamma| <= rho(u-1)/u):')
print('  rho(u-1)/u = omega(v_2) - e^-gamma at u_2 = %.5f;  = e^-gamma - omega(v_1) at u_1 = %.5f' % (float(u2), float(u1)))
print('  critical points in [v_1, u_2]: %s' % ', '.join('v_%d (%+.2e)' % (i, float(W(v))) for i, v in enumerate(crit) if v1 <= v <= u2))
print('  critical points in [v_0, u_1]: %s' % ', '.join('v_%d (%+.2e)' % (i, float(W(v))) for i, v in enumerate(crit) if v0 <= v <= u1))
# no further critical points: omega' keeps its sign between consecutive v_i on a grid of step 1e-3
grid = [D(2) + D(k) / 1000 for k in range(1, 6501)]
signs = [dW(u) > 0 for u in grid]
changes = sum(1 for i in range(len(grid) - 1) if signs[i] != signs[i + 1])
print('  sign changes of omega\' on (2, 8.5), grid step 1e-3: %d (expected 8)' % changes)
ok2 = all(W(v) < t2 for v in crit[3:] if v <= u2) and all(W(v) > -t1 for v in crit[2:] if v <= u1)
print('  omega(v_2) is the largest and omega(v_1) the least value at the critical points up to u_2, u_1: %s' % ok2)
ratio = max(abs(W(u)) / (rho(u - 1) / u) for u in grid[::5])
print('  max of |omega(u) - e^-gamma| / (rho(u-1)/u) on the grid: %.4f (the bound holds there)' % float(ratio))
