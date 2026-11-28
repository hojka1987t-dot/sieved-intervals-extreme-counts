# Large C (Corollary 1.7 and Lemma 5.3; the normalisation of Banks-Ford-Tao):
#   m_0, kappa_2 = 2 P(V < m_0) - 1 = E|m_0 - V|/m_0, kappa = 1 + kappa_2, where V has density e^-gamma rho,
# and the cost of the mean over the classes of the primes <= K, 2 F_K(C/2) with F_K(x) = int_0^x E|log sigma - log M_K| dsigma,
# M_K = prod_{l<=K} l^{k_l}, P(k_l = k) = (1 - 1/l) l^-k, minimised over K, against kappa_2 C log C.
import numpy as np, math
from scipy.optimize import brentq
from funkcje import Fn, EG
F = Fn(4000)
m0 = brentq(lambda m: 0.75*m*m - 0.5*m*m*math.log(m) - 0.25 - 0.5*EG, 1.0, 2.0, xtol=1e-14)
PV = (2*m0 - 1 - m0*math.log(m0))/EG                 # P(V < m_0) = e^-gamma int_0^m0 rho
k2 = 2*PV - 1
print(f"m_0 = {m0:.10f};  P(V < m_0) = {PV:.10f};  kappa_2 = 2P - 1 = {k2:.10f};  kappa = 1 + kappa_2 = {1+k2:.10f}")
print(f"slope of sigma^-(2+delta): (e^gamma/4) kappa_2 = {EG*k2/4:.6f}  (Maier: e^gamma/4 = {EG/4:.6f})")
# numerical check of E|m_0 - V|/m_0 and of int s rho = e^gamma/2 with the tabulated rho
s = F.u; r = F.rho_t
from scipy.integrate import quad
print(f"check: int_0^m0 s rho ds = {0.5 + quad(lambda t: t*(1 - math.log(t)), 1, m0)[0]:.8f} (e^gamma/2 = {EG/2:.8f}); "
      f"E|m_0 - V|/m_0 = {np.trapezoid(r*abs(m0 - s), s)/EG/m0:.6f}; E V = {np.trapezoid(r*s, s)/EG:.6f}; E V^2 = {np.trapezoid(r*s*s, s)/EG:.6f}")

def primes_upto(n):
    sv = np.ones(n+1, bool); sv[:2] = False
    for i in range(2, int(n**0.5)+1):
        if sv[i]: sv[i*i::i] = False
    return [int(x) for x in np.nonzero(sv)[0]]

h = 0.002                                   # grid in log M
TMAX = 110.0
NB = int(TMAX/h) + 2
T = np.arange(NB)*h
def add_prime(d, l):
    """convolve the law d of log M with the law of k log l, P(k) = (1 - 1/l) l^-k; mass beyond TMAX goes to the last bin"""
    a = math.log(l); new = np.zeros(NB); k = 0; w = 1 - 1/l
    while w > 1e-18:
        x = k*a/h; j = int(x); f = x - j
        if j + 1 < NB:
            new[j:] += w*(1-f)*d[:NB-j]; new[j+1:] += w*f*d[:NB-j-1]
            new[-1] += w*((1-f)*d[NB-j:].sum() + f*d[NB-j-1:].sum())
        else:
            new[-1] += w*d.sum()
        k += 1; w /= l
    return new
def cost(d, C):
    """2 F_K(C/2):  F_K(x) = E[x(1 - log(x/M))] over M >= x plus E[2M + x log(x/M) - x] over M <= x"""
    x = C/2; tx = math.log(x)
    val = np.where(T >= tx, x*(1 - (tx - T)), 2*np.exp(np.minimum(T, tx)) + x*(tx - T) - x)
    return 2*float(np.dot(d, val))
Cs = [10.0**e for e in (2, 3, 4, 6, 9)]
KMAX = 10**7
checks = sorted(set([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]
                    + [int(round(10**x)) for x in np.arange(2.0, 7.01, 0.1)]))
best = {C: (9e9, 0) for C in Cs}
d = np.zeros(NB); d[0] = 1.0
P = primes_upto(KMAX); ip = 0
for K in checks:
    while ip < len(P) and P[ip] <= K:
        d = add_prime(d, P[ip]); ip += 1
    if K in (97, 1000, 100000, 10**7):
        m1 = float(np.dot(d, T)); m2 = float(np.dot(d, T*T))
        print(f"  K = {K}: E log M = {m1:.4f} (log K - gamma = {math.log(K)-0.5772157:.4f}); Var/log^2 K = {(m2-m1*m1)/math.log(K)**2:.4f}; mass in the last bin {d[-1]:.1e}")
    for C in Cs:
        v = cost(d, C)/(C*math.log(C))
        if v < best[C][0]: best[C] = (v, K)
print("\n       C     window at 0     best K   2F_K(C/2)/(C log C)   log K/log C   (limits: kappa_2 = %.4f, 1/m_0 = %.4f)" % (k2, 1/m0))
for C in Cs:
    w0 = (C*math.log(C/2) - C + 4)/(C*math.log(C))
    v, K = best[C]
    print(f"   {C:8.0e}     {w0:.4f}        {K:8d}       {v:.4f}             {math.log(K)/math.log(C):.3f}" + ("   (K at the end of the range)" if K == checks[-1] else ""))
