# Reproducibility Guide

This repository is arranged so the AAAI workshop experiments can be audited from
a clean clone without a local SmellNet checkout. The paper training path uses the
vendored SmellNet runner in `third_party/smellnet_paper/`, released data under
`data/`, and a guarded exact runtime.

## What Is Pinned

Exact paper retraining requires:

- Python `3.14.7`
- torch `2.14.0+cu130`
- CUDA reported by torch `13.0`
- cuDNN reported by torch `92400`
- NumPy `2.5.3`
- pandas `3.0.6`
- scikit-learn `1.9.1`
- a CUDA-visible GPU

The launcher checks these versions before training:

```bash
uv run python scripts/run_smellnet_paper_exact.py --print-runtime
```

If any version differs, the job exits before spending GPU time.

## Portable Runtime Interface

For exact retraining on any HPC, provide a Python command that reports the pinned
runtime above. Two interfaces are supported:

```bash
export ENOSE_CHEM_PAPER_PYTHON=/path/to/exact/env/bin/python
uv run python scripts/run_smellnet_paper_exact.py --print-runtime
```

or:

```bash
export ENOSE_CHEM_PAPER_COMMAND="apptainer exec --nv /path/to/image.sif python"
uv run python scripts/run_smellnet_paper_exact.py --print-runtime
```

The launcher intentionally has no site-specific fallback. Public reproduction
should use an equivalent interpreter or container exposed through
`ENOSE_CHEM_PAPER_COMMAND` or `ENOSE_CHEM_PAPER_PYTHON`. Cluster scheduler files
and container images are not committed to this repository.

For publication, release the exact runtime as a portable artifact, such as an
Apptainer/Singularity image, Docker image, or locked environment export, and
record its digest in the paper artifact notes. The repository code is
self-contained, but exact retraining is only fully portable when that runtime is
available as a public or reviewer-accessible artifact.

## Data

Download and verify released data before running training:

```bash
uv sync --frozen --extra dev --extra scent
uv run enose-chem data download --destination .
uv run enose-chem data verify --root . --manifest data/manifests/release.csv
```

Large data files, checkpoints, scheduler logs, and fresh run outputs are ignored
by Git. Small canonical summary artifacts are retained under `results/canonical/`
for table-level inspection.

## Exact Training

Run the core and matched-coverage suites with the guarded launcher:

```bash
uv run python scripts/run_smellnet_paper_exact.py \
  --suite core \
  --seeds 1 7 21 42 63 84 100 126 168 210 \
  --device cuda \
  --output-dir results/runs/smellnet_paper_compat

uv run python scripts/run_smellnet_paper_exact.py \
  --suite matched_coverage_10seed \
  --seeds 1 7 21 42 63 84 100 126 168 210 \
  --device cuda \
  --output-dir results/runs/smellnet_paper_compat
```

Summarize and check paper-alignment:

```bash
uv run python scripts/summarize_matched_coverage_10seed.py
uv run python scripts/check_paper_alignment.py \
  --matched-summary-csv results/matched_coverage_10seed_summary/matched_coverage_condition_summary.csv
```

For cheap debugging, compare one fresh run to a reference artifact:

```bash
uv run python scripts/check_single_seed_parity.py \
  --observed-jsonl path/to/fresh/results.jsonl \
  --expected-jsonl path/to/reference/results.jsonl
```

## Repository Independence

Runtime reproduction does not import an external SmellNet checkout. The only
SmellNet code used by exact training is vendored under
`third_party/smellnet_paper/`, and the exact runner resolves all inputs from this
repository's released `data/` tree. The original SmellNet checkout was used only
to verify parity while preparing this release.
