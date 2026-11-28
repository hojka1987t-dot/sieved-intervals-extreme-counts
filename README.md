# Sieved intervals with extreme counts and the critical points of Buchstab's function

Tomasz Hojka, November 2026

**Paper (PDF):** Zenodo, DOI: [10.5281/zenodo.24620892](https://doi.org/10.5281/zenodo.24620892)

This repository contains the LaTeX source of the paper and Python scripts that reproduce all numerical values computed in it.

## The paper in brief

Let N be the product of the primes up to p. The paper studies intervals ("windows") of length about p^u whose residues agree with those of an interval at 0 only for the primes in (p^θ, p], and counts the integers coprime to N in them.

- **Theorem 1.1.** On average such windows contain G(u,θ) times the mean number of integers coprime to N, with an explicit function G satisfying G(u,0+) = e^γ ω(u), where ω is Buchstab's function.
- **Corollary 1.2.** New bounds for the normalised extremes σ^±(u) of Granville and Lumley; for instance σ⁺(2) ≥ 1.0819, against e^γ max ω = 1.0101. Part (a) is proved for explicit intervals of u; the full ranges in part (b) are numerical.
- **Corollary 1.3.** The same bounds for primes in intervals of length (log x)^λ improve Maier's constants; numerically, the lower bound for many primes when 1 < λ < 2.405 or 2.764 < λ < 4.047, and the upper bound for few primes when 2 < λ < 3.231.
- **Theorems 1.4–1.6.** Windows aligned with multiples of ∏_{K<ℓ≤p} ℓ are not extremal for large p unless u = 2 or ω′(u) = 0; the second-order ordering of the centres 0, N/2, N/6, …; the second-order term at the exponent u = 2, with the least costs E\*(C) ≥ E(C) that we found.
- **Corollary 1.7.** For the quantity W_y of Banks, Ford and Tao: W_y ≤ y/log y + (1.4925… + o(1)) y log₂y / log²y, against the constant 2 for the residue classes a_p = 0.

## Contents

| Path | Contents |
|---|---|
| `paper/` | LaTeX source (`main.tex`, `s1_intro.tex` … `s6_primes.tex`, `refs.tex`; class `amsart`, standard packages). Build the PDF by running `pdflatex main.tex` three times in this folder (no BibTeX). |
| `verification/` | Python scripts that produce all numerical values computed in the paper, with their outputs (`*.txt`). See `verification/README.md` for the list of scripts and the results they check. |
| `computations/` | Reserved for further computations based on the paper. |
| `requirements.txt` | Python packages and the versions used to produce the outputs. |
| `CITATION.cff` | Citation data. |
| `LICENSE` | MIT License (code). |

## Reproducing the numbers

```
pip install -r requirements.txt
cd verification
bash run_all.sh
```

This runs all scripts and writes the output of each script `X.py` to `X.txt`. It takes about 20 minutes on 2 cores and needs about 1 GB of memory. If a script fails, `run_all.sh` reports it and ends with a non-zero exit status. Single scripts can be run with `python3 X.py`.

## How to cite

T. Hojka, *Sieved intervals with extreme counts and the critical points of Buchstab's function*, preprint (2026), Zenodo, DOI: [10.5281/zenodo.24620892](https://doi.org/10.5281/zenodo.24620892).
