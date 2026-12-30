# Vendored SmellNet Paper Runner

This directory contains the minimal SmellNet source snapshot used by
`scripts/run_smellnet_paper_compat.py` to reproduce the paper-facing metrics
from this repository alone.

Provenance:

- Upstream repository: `DeweiFeng/SmellNet`
- Upstream commit: `dde1eb01a859c13789d2b226398a542f0777fc42`
- Snapshot source: local paper reproduction tree used for the enose-chem
  metrics, including the paper additions for auxiliary spectra, ingredient
  subsets, and learned class controls in `models/run.py` and
  `models/load_data.py`.
- License: MIT; see `LICENSE`.

Only source files needed by the paper runner are vendored here. Training outputs,
checkpoints, logs, and upstream raw spectral payloads are intentionally excluded.
