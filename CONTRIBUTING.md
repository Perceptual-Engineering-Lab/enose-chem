# Contributing

This repository is primarily a research artifact for the paper:

**Chemical Supervision for Electronic Noses: Recognition Gains Do Not Establish
Chemical Grounding**

Contributions should preserve reproducibility and provenance. Prefer small,
reviewable changes that keep experiment identifiers, manifests, schemas, and
canonical outputs consistent.

## Development Checks

Use the locked environment where possible:

```bash
uv sync --frozen --extra dev
uv run ruff check .
uv run pytest
```

Workflow dry-runs are lightweight:

```bash
uv sync --frozen --extra dev --extra workflow
uv run snakemake --snakefile workflow/Snakefile --profile workflow/profiles/local --dry-run
```

Do not run training jobs on login nodes. Submit compute-heavy reproduction work
through the compute environment used by your institution.

## Data And Results

Keep large or license-sensitive files out of Git. Processed data, release
staging directories, checkpoints, run logs, and scheduler logs are ignored and
should be represented by manifests, checksums, or Hugging Face release artifacts.

When adding a new experiment, include or update the relevant config, suite entry,
test coverage for reusable code, and provenance notes. Canonical publication
tables belong under `results/canonical/`; full run directories belong under
`results/runs/` and should remain outside Git.
