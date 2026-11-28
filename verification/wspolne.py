# Common tools: primes, the main term B(x,z) = int_z^x omega(log t/log z) dt/log z = int_1^u omega(v) z^v dv,
# and exact counts of integers without prime factors <= p in residue classes (segmented sieve).
import numpy as np, math
from funkcje import Fn
F = Fn(2000)
_gl = np.polynomial.legendre.leggauss(16)

def primes_upto(n):
    s = np.ones(n+1, bool); s[:2] = False
    for i in range(2, int(n**0.5)+1):
        if s[i]: s[i*i::i] = False
    return [int(x) for x in np.nonzero(s)[0]]

def B(x, z, step=0.02):
    """int_1^u omega(v) z^v dv with u = log x/log z (0 for x <= z)"""
    if x <= z: return 0.0
    L = math.log(z); u = math.log(x)/L
    tot = 0.0
    # pieces between integers (kinks of omega), subdivided
    a = 1.0
    while a < u - 1e-15:
        b = min(u, math.floor(a + 1e-12) + 1.0)
        n = max(1, int(math.ceil((b-a)/step)))
        h = (b-a)/n
        for i in range(n):
            lo = a + i*h; hi = lo + h
            v = 0.5*(hi-lo)*_gl[0] + 0.5*(hi+lo)
            tot += 0.5*(hi-lo)*float(np.dot(_gl[1], F.om(v)*np.exp(v*L)))
        a = b
    return tot

def phi_classes(x, p, d=1, seg=1 << 24):
    """numbers of 1 < n <= x without prime factors <= p, by residue class modulo d (array of length d)"""
    P = primes_upto(p)
    out = np.zeros(d, dtype=np.int64)
    lo = 2
    while lo <= x:
        hi = min(x, lo + seg - 1)
        ok = np.ones(hi - lo + 1, bool)
        for l in P:
            ok[(-lo) % l::l] = False
        idx = np.nonzero(ok)[0] + lo
        if d == 1: out[0] += idx.size
        else: out += np.bincount(idx % d, minlength=d)
        lo = hi + 1
    return out
