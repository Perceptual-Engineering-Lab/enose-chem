# enose-chem

Research code and release manifests for:

**Chemical Supervision for Electronic Noses: Recognition Gains Do Not Establish
Chemical Grounding**

This repository contains the controlled electronic-nose experiments used to
compare sensor-only learning with GC-MS, 1H NMR, LC-MS, pretrained spectral
representations, multimodal fusion, and class-control supervision targets.
Paper and arXiv links will be added after public release. Experiment identifiers
are descriptive and validated at configuration load time.

## Links

- Code: https://github.com/Perceptual-Engineering-Lab/enose-chem
- Data: https://huggingface.co/datasets/terrytwk/enose-chem-data
- Paper: arXiv link to be added after public release.

## Quick Start

The package supports Python 3.11 and 3.12. From a clean clone:

```bash
uv sync --frozen --extra dev
uv run enose-chem --help
```

To run the test suite or current-stack training smoke tests, include the
PyTorch-bearing `scent` extra:

```bash
uv sync --frozen --extra dev --extra scent
uv run pytest
```

Install additional extras only when needed:

```bash
uv sync --frozen --extra dev --extra workflow
uv sync --frozen --extra dev --extra scent
uv sync --frozen --extra dev --extra rose
uv sync --frozen --extra dev --extra plot
```

`workflow` installs optional Snakemake support, `scent` installs optional SCENT
and current-stack PyTorch dependencies, `rose` installs optional ROSE-model
dependencies, and `plot` installs paper-plotting dependencies. Exact SmellNet
paper retraining uses the guarded runtime described in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Data Scope

This release supports controlled experiments on chemical supervision for
electronic-nose food classification. It contains the redistributable sensor
dataset, food-level processed supervision targets, class-control targets, fusion
targets derivable from released matrices, manifests, schemas, configuration files,
and provenance fields needed to reproduce or audit the release.

The release does **not** contain every upstream spectral input. Raw or
license-sensitive GC-MS, 1H NMR, LC-MS, checkpoint, cache, and scheduler-log files
are represented by source paths, checksums where available, configuration files,
and provenance inventory rather than redistributed payloads.

The released target tables use a common schema: `label` followed by numeric
features. The canonical sensor reproduction input is the staged SmellNet
directory split at `data/processed/sensor/base_data/training` and
`data/processed/sensor/base_data/testing`. The companion archive at
`data/processed/sensor/dataset.npz` contains the same split as padded arrays for
lightweight inspection and recording-holdout utilities.

## Data Access

The public dataset release is hosted on Hugging Face at
`terrytwk/enose-chem-data`; override it with `--repository` if the final public
Hugging Face namespace changes.

```bash
uv run enose-chem data download --destination .
uv run enose-chem data verify --root . --manifest data/manifests/release.csv
```

Maintainers can rebuild and validate the Hugging Face staging tree with:

```bash
export ENOSE_CHEM_SMELLNET_ROOT=/path/to/SmellNet
uv run python scripts/stage_smellnet_release.py --dry-run
uv run python scripts/stage_smellnet_release.py
uv run enose-chem data stage-hf --dry-run
uv run enose-chem data stage-hf
uv run enose-chem data upload-hf --dry-run
```

Large processed targets, checkpoints, caches, staging data, and logs are excluded
from Git. The release manifest supplies immutable SHA-256 checksums.

## Reproduce

Lightweight validation:

```bash
uv sync --frozen --extra dev --extra scent
uv run ruff check .
uv run pytest
```

The canonical paper reproduction path is the vendored SmellNet runner under
`third_party/smellnet_paper/`. It calls the original paper training code against
the released data files, so it does not require a separate SmellNet checkout.
For the matched/source-matched paper rows, the runner intentionally
uses the immutable staged source CSVs under `data/interim/sources/`; those are
the self-contained copies of the original SmellNet inputs used to produce the
paper metrics.

Prepare an exact paper runtime, download the released data, then run the
paper-compatible jobs. On HPC systems, provide either an equivalent Python
interpreter via `ENOSE_CHEM_PAPER_PYTHON` or a container command via
`ENOSE_CHEM_PAPER_COMMAND`, for example
`apptainer exec --nv /path/to/image.sif python`. The launcher verifies the exact
runtime before training starts. For a public artifact release, provide this
runtime as a portable container image or a documented environment with a stable
digest.

```bash
uv sync --frozen --extra dev --extra scent
uv run enose-chem data download --destination .
uv run enose-chem data verify --root . --manifest data/manifests/release.csv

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

uv run python scripts/summarize_matched_coverage_10seed.py
uv run python scripts/check_paper_alignment.py \
  --matched-summary-csv results/matched_coverage_10seed_summary/matched_coverage_condition_summary.csv
```

Long training runs may require a GPU-capable machine. This repository does not
ship cluster-specific launchers; adapt the CLI commands to the scheduler and
environment used by your institution. Keep scheduler scripts, logs, checkpoints,
and container images outside Git; they are intentionally ignored.

Target-supervised runs use the SmellNet paper objective: symmetric
sensor-chemistry contrastive learning with food-unique batches, temperature
`0.07`, and window-level cosine retrieval against the 50-food target bank.
`sensor_only` uses its learned classifier scores.

Expected ten-seed means for the core paper-compatible command include:

| experiment | n | Acc@1 | Acc@5 | macro F1 |
|---|---:|---:|---:|---:|
| `quality_filtered_1h_nmr` | 10 | 57.21 | 84.60 | 54.69 |
| `total_area_1h_nmr` | 10 | 55.04 | 82.75 | 52.52 |
| `ei_priority_gcms_total_area_1h_nmr` | 10 | 58.55 | 85.88 | 57.13 |

Exact single-seed retraining requires the historical paper runtime. The guarded
launcher checks that runtime before starting training. It accepts either
`ENOSE_CHEM_PAPER_COMMAND`, such as
`apptainer exec --nv smellnet-paper.sif python`, or `ENOSE_CHEM_PAPER_PYTHON`,
an equivalent interpreter path.

```bash
uv run python scripts/run_smellnet_paper_exact.py --print-runtime

uv run python scripts/run_smellnet_paper_exact.py \
  --suite matched_coverage_10seed \
  --experiments matched_443_ei_priority_gcms \
  --seeds 1 \
  --device cuda \
  --output-dir results/runs/smellnet_paper_historical_env_parity_debug
```

That runtime reports Python `3.14.7`, torch `2.14.0+cu130`, CUDA `13.0`, cuDNN
`92400`, NumPy `2.5.3`, pandas `3.0.6`, and scikit-learn `1.9.1`. Use the
single-seed parity check below to compare fresh reruns with archived artifacts;
small seed-level differences can still occur across GPU/runtime contexts even
when the released data and vendored SmellNet code are unchanged.

The repository also smoke-tests under the default `uv` environment. This newer
stack executes the vendored runner, but single-seed metrics are not expected to
be bitwise identical to historical artifacts.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the full independent-HPC
workflow and runtime contract.

For a narrow one-seed parity check, compare one fresh `results.jsonl` to a
known artifact:

```bash
uv run python scripts/check_single_seed_parity.py \
  --observed-jsonl path/to/fresh/results.jsonl \
  --expected-jsonl path/to/reference/results.jsonl
```

## Summaries And Canonical Outputs

Small canonical result snapshots live under `results/canonical/`. They are meant
to make the release inspectable without committing full training logs,
checkpoints, or scheduler output.

Useful summary commands include:

```bash
uv run python scripts/summarize_robustness_runs.py
uv run python scripts/prepare_sensor_embedding_rsa_runs.py
uv run python scripts/summarize_sensor_embedding_rsa.py
uv run python scripts/summarize_matched_coverage_10seed.py
```

The principal matched suite uses window 100, differencing period 25, learning
rate 3e-4, batch size 32, 90 epochs, and ten declared seeds. The vendored
SmellNet runner emits one `results.jsonl` per run plus compact CSV/Markdown
summaries in the requested output directory.

## Repository Map

- `configs/`: target, experiment, analysis, and suite declarations.
- `src/enose_chem/`: validated interfaces and reusable construction logic.
- `third_party/smellnet_paper/`: vendored SmellNet paper runner source.
- `workflow/`: optional local Snakemake execution for development checks.
- `results/canonical/`: small publication results and traceability metadata.
- `data/`: dataset card, schemas, manifests, and provenance notes.
- `scripts/`: staging, audit, reproduction, and summarization entrypoints.
- `tests/`: unit and regression tests for reusable code paths.

## Citation

Use [`CITATION.cff`](CITATION.cff) for software citation metadata. Until the final
AAAI workshop proceedings details are available, cite the repository as a
software artifact and cite the paper title above as an in-preparation workshop
paper.

## License And Provenance

Repository code is MIT licensed; see [`LICENSE`](LICENSE). This repository reuses
and refactors MIT-licensed portions of SmellNet, with attribution retained in the
license file.
Dataset payloads can have source-specific terms, so the software license does not
override upstream data licenses. The data card, release manifest, and source
metadata document what is redistributed, what is represented by checksum or
provenance, and what is intentionally excluded.
