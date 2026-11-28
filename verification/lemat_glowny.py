# Lemma 2.1 (integers without prime factors <= p, in residue classes):
#   #{1 < n <= x : P^-(n) > p, n = a mod d} = B(x,p)/phi(d) + O(x exp(-c sqrt(log p))),   x <= p^k.
# Exact counts by a segmented sieve against the main term; the identity behind the induction is checked too.
import math, sys, numpy as np
from wspolne import B, phi_classes, primes_upto, F
from scipy.integrate import quad

print("identity (6):  B(x,z) = li(x) - li(z) + int_z^sqrt(x) B(x/t,t) dt/log t")
def li_diff(a, b): return quad(lambda t: 1/math.log(t), a, b, limit=200)[0]
for z, u in ((50.0, 2.5), (50.0, 3.4), (50.0, 4.3), (200.0, 3.7)):
    x = z**u
    rhs = li_diff(z, x) + quad(lambda t: B(x/t, t, 0.05)/math.log(t), z, math.sqrt(x), limit=200, epsrel=1e-9)[0]
    lhs = B(x, z)
    print(f"  z={z:g} u={u}: B = {lhs:.6f}, right side = {rhs:.6f}, relative difference {abs(lhs-rhs)/lhs:.1e}")

print("\nexact counts against the main term (d = 1 and d = 30)")
print("   p     u          x       Phi(x,p)      B(x,p)   (Phi-B)/(x/log p)    largest class deviation mod 30, relative to B/8")
cases = [(97, (1.5, 2.5, 3.5, 4.5)), (251, (1.5, 2.5, 3.5)), (997, (1.5, 2.5, 3.0))]
if len(sys.argv) > 1: cases = [(97, (1.5, 2.5, 3.5, 4.5, 4.9)), (251, (1.5, 2.5, 3.5, 3.95)), (997, (1.5, 2.5, 3.0, 3.1)), (9973, (1.5, 2.0, 2.3))]
for p, us in cases:
    for u in us:
        x = int(p**u)
        cl = phi_classes(x, p, 30)
        tot = int(cl.sum()); w = B(x, p)
        red = [a for a in range(30) if math.gcd(a, 30) == 1]
        dev = max(abs(int(cl[a]) - w/8) for a in red)/(w/8)
        assert all(cl[a] == 0 for a in range(30) if math.gcd(a, 30) > 1)
        print(f"{p:5d}  {u:4.2f} {x:11d} {tot:12d} {w:14.1f}   {(tot-w)/(x/math.log(p)):+.5f}            {dev:.5f}")
