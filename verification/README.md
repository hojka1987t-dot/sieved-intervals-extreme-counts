# Verification scripts

Each script `X.py` prints its results; `run_all.sh` runs all of them and writes the output of `X.py` to `X.txt`. If a script fails, its error messages are left in `X.err` and `run_all.sh` ends with a non-zero exit status. The whole run takes about 20 minutes on 2 cores (10 minutes of it `srednie_skonczone_p.py`) and needs about 1 GB of memory. Requirements: Python 3 with `numpy` and `scipy` (see `../requirements.txt`); `ekstrema_omega_45.py` uses only the standard library.

Numbers of theorems, equations and tables refer to the paper.

| Script | What it computes | Where in the paper |
|---|---|---|
| `funkcje.py` | Dickman's function ρ and Buchstab's function ω on a grid of step 1/4000, with cubic splines between the integers; G(u,θ) by Gauss–Legendre quadrature split at the kinks. | shared module |
| `wspolne.py` | The main term B(x,z) = ∫ ω(log t / log z) dt / log z; a segmented sieve for the integers without prime factors up to p in residue classes. | shared module |
| `lemat_glowny.py` | Identity (6); exact counts Φ(x,p;30,a) against B(x,p)/8 for p = 97, 251, 997 and u up to 4.5 (beyond the range x ≤ p³). | Lemma 2.1 |
| `centra_S.py` | c_{X_S}(Y) − c_0(Y): exact counts, the main term of Proposition 3.1 and the asymptotic formula, for p = 997 and 9973 (the residues of X_S are those given in the caption of Table 2). | Proposition 3.1, Theorem 1.5, Table 2 |
| `tw15_duze_p.py` | The main term 2H_S − 2H_∅ against the asymptotic formula for p = 10^6 … 10^192 (main terms only), u = 1.5, 1.8, 2.5, 3.3, 3.8; the ratio tends to 1 like 1 + O(1/log p). | Theorem 1.5, §3.2 |
| `tabela_G.py` | The zeros of ω′ (v₀ … v₅); sup and inf of G(v,θ) over θ on a grid of v; the bounds b⁺(u), b⁻(u) and their margins against e^γ max ω and e^γ min ω. | Table 1, Corollary 1.2 |
| `ekstrema_omega.py` | ω from power series on the intervals [k, k+1] in double precision (accuracy about 10⁻¹⁶): the critical points v₀ … v₇, the zeros of ω − e^{−γ} and the values ω(v_i) − e^{−γ}, compared with Table 1 of Cheer and Goldston (agreement in all digits given there); the critical points in [v₁, v₁+2] and [v₀, v₀+2] and the sign of ω − e^{−γ} at the ends of these intervals. | §1.1; proof of Corollary 1.2(a) |
| `ekstrema_omega_45.py` | The same in 45-digit decimal arithmetic (standard library only), including the signs ω(v₁+2) − e^{−γ} = −4.9·10⁻⁷ and ω(v₀+2) − e^{−γ} = +1.3·10⁻⁶. Also a second route to the facts of Corollary 1.2(a) that does not use Theorem 1 of Cheer and Goldston: with the classical bound \|ω(u) − e^{−γ}\| ≤ ρ(u−1)/u, which is below ω(v₂) − e^{−γ} for u > 5.983 and below e^{−γ} − ω(v₁) for u > 5.161, it lists the critical points up to these points (only v₃ and v₄ besides v₀, v₁, v₂). | §1.1; proof of Corollary 1.2(a) |
| `konce_zakresow.py` | The ends of the ranges in Corollary 1.2(b); comparison with the constants of Maier and Stewart (threshold 1.500462161, 1/θ = 1.758121634, the value 0.8667 at 1.4622). | Corollary 1.2(b) |
| `sigma_plus_2.py` | G(2, 0.402) computed independently, from ρ only and with a different integration scheme. | Corollary 1.2(c) |
| `srednie_skonczone_p.py` | Exact means of partially aligned windows for finite p, by formula (10). | Table 3 |
| `obwiednia.py` | The costs J_S(s,C) computed with formula (11); the minimum over shifts and sets S; rescaled windows; the ends of the intervals; sample values. | Theorem 1.6, Table 4 |
| `drugi_rzad.py` | The main term H_S(σp²) against σp²/(2 log p) + U F_S(σ) for p = 10^6 … 10^96; the difference times log p is nearly constant (constants up to about −300). | Lemma 5.1, Theorem 1.6(a), §5.3 |
| `wzrost_ciagu.py` | The switches C_ℓ of the central costs for ℓ ≤ 3191 and the ratio C_ℓ / ℓ^{m₀}. | §5.3 |
| `stale_duze_C.py` | m₀ and κ₂; the cost of the mean over the classes of the primes up to K for C = 10² … 10⁹ against the limit κ₂ C log C. | (5), Lemma 5.3, §5.4 |

Notes:

- Accuracy of G: two discretisations (steps 1/2000 and 1/4000) differ by less than 3·10⁻⁸; `sigma_plus_2.py` gives G(2, 0.402) = 1.08197224 against 1.08197223.
- `tabela_G.py n` and `konce_zakresow.py n` take an optional number of grid steps per unit (default 4000).
- `lemat_glowny.py x` and `centra_S.py x` (any argument) compute additional cases; the output of `centra_S.py x` is in `centra_S_extra.txt` and includes p = 97 for u = 3.5, 4 and 4.4, where the main term differs from the exact count by less than 0.1% of c_0, which at such a small p is as large as the differences between the centres themselves.
- `obwiednia.py quick` prints only the ends of the intervals.
- The critical points v₅, v₆, v₇ are ill-conditioned (ω′ changes very slowly there), so a grid method in double precision can misplace them by about 10⁻⁴. The power series used here agree with 45-digit arithmetic and with Table 1 of Cheer and Goldston; nothing in the paper depends on v₅ … v₇.
- The ranges in Corollary 1.2(b) come from a grid search and root finding without certified error bounds. The end 4.866… is less precise than the others: the gain e^γ min ω − b⁻(u) is below 2·10⁻⁶ already for u > 4.84 (margins in `tabela_G.txt`). `konce_zakresow.py` gives 4.86640; an independent check with a different discretisation gave 4.86630.
