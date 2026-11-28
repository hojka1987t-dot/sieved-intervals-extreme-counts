# Theorem 1.5 and Proposition 3.1 (windows centred at X_S): exact counts against
#   (a) the main term of Proposition 3.1,  2 sum_m c_S(m) B(Y/m, p)  (+ the terms n = 1),  c_S(m) = prod_{l in S, l not | m} (l-2)/(l-1),
#   (b) the asymptotic formula  c_{X_S}(Y) - c_0(Y) ~ -2 L_S omega'(u) Y/log^2 p,  L_S = sum_{l in S} l log l/(l-1)^2.
import numpy as np, math, sys, itertools
from wspolne import B, primes_upto, F

def count(p, Y, S, cls):
    """number of t in [-Y,Y] with X+t coprime to p#, X = 0 mod l (l not in S), X = cls[l] mod l (l in S)"""
    P = primes_upto(p)
    ok = np.ones(2*Y+1, bool)             # index i <-> t = i - Y
    for l in P:
        a = cls[l] if l in S else 0
        ok[(Y - a) % l::l] = False
    return int(ok.sum())

def smooth_numbers(S, bound):
    out = [1]
    for l in S:
        new = []
        for m in out:
            q = m
            while q <= bound:
                new.append(q); q *= l
        out = new
    return sorted(out)

def main_term(p, Y, S, cls):
    """2 sum_m c_S(m) B(Y/m,p) + number of admissible t = +-m (n = 1)"""
    tot = 0.0; ones = 0
    for m in smooth_numbers(S, Y):
        c = 1.0
        for l in S:
            if m % l: c *= (l-2)/(l-1)
        if c > 0 and Y/m > p: tot += 2*c*B(Y/m, p, 0.05)
        for sg in (1, -1):
            if all((cls[l] + sg*m) % l for l in S): ones += 1
    return tot, ones

def LS(S): return sum(l*math.log(l)/(l-1)**2 for l in S)

cases = ((997, (1.5, 1.8, 2.5)), (9973, (1.5, 1.8)))
if len(sys.argv) > 1: cases = ((97, (3.5, 4.0, 4.4)), (997, (2.9,)), (9973, (2.0,)))      # additional cases
for p, us in cases:
    L = math.log(p)
    for u in us:
        Y = int(p**u)
        c0 = count(p, Y, (), {})
        m0, o0 = main_term(p, Y, (), {})
        print(f"p={p} u={u} Y={Y}: c_0 = {c0}; main term {m0+o0:.0f}; omega'(u) = {F.omp(u):+.4f}; Y/log^2 p = {Y/L**2:.0f}")
        for S, cls in (((2,), {2: 1}), ((3,), {3: 1}), ((5,), {5: 2}), ((2, 3), {2: 1, 3: 1}), ((2, 3, 5), {2: 1, 3: 2, 5: 1}), ((2, 3, 5, 7), {2: 1, 3: 1, 5: 2, 7: 3})):
            c = count(p, Y, S, cls)
            mt, ones = main_term(p, Y, S, cls)
            pred = -2*LS(S)*F.omp(u)*Y/L**2
            print(f"    S={str(S):12s} c - c_0 = {c-c0:+8d}; main terms {mt+ones-m0-o0:+10.0f}; asymptotic formula {pred:+9.0f}; "
                  f"exact/main-term difference {(c-c0)-(mt+ones-m0-o0):+7.0f}")
