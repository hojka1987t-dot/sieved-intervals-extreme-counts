#!/bin/bash
# Runs all verification scripts and writes the output of X.py to X.txt (about 20 minutes on 2 cores).
# A failing script leaves its error messages in X.err; the run then ends with a non-zero exit status.
set -u
failed=()
for s in ekstrema_omega ekstrema_omega_45 tabela_G konce_zakresow sigma_plus_2 stale_duze_C wzrost_ciagu obwiednia drugi_rzad tw15_duze_p lemat_glowny centra_S srednie_skonczone_p; do
  t0=$(date +%s)
  if python3 "$s.py" > "$s.txt" 2> "$s.err"; then
    rm -f "$s.err"
    echo "== $s: $(( $(date +%s) - t0 )) s"
  else
    echo "FAILED $s (see $s.err)"
    failed+=("$s")
  fi
done
if [ ${#failed[@]} -gt 0 ]; then
  echo "FAILED: ${failed[*]}"
  exit 1
fi
echo ALL-DONE
