---
pretty_name: enose-chem-data
license: other
---

# enose-chem-data

## Scope

This dataset supports chemical-supervision experiments for electronic-nose food
classification. Sensor recordings are direct food measurements. GC-MS and ¹H NMR
targets are primarily pooled **compound-reference spectra** linked to foods through
database annotations; they are not direct spectra of the measured food samples.
The mapped-31 LC-MS target is an experimental food-level RT-TIC measurement and is
identified separately for that reason when available. This release contains only
redistributable payloads and deterministic derived targets that can be checked by
manifest hash.

## Included payloads

- Processed sensor archive: `data/processed/sensor/dataset.npz`.
- Food-level GC-MS target matrices: acquisition-agnostic, EI-priority, SCENT, and
  matched-443 EI-priority variants.
- Food-level ¹H NMR target matrices: total-area binned, ROSE, source-matched
  binned, and source-matched ROSE variants.
- Deterministic fusion targets built from released GC-MS and NMR matrices.
- Deterministic class-control targets and repeated released random/shuffled
  control realizations.
- Configuration, schema, workflow, manifest, and canonical-result files needed to
  audit what was released and what was intentionally not redistributed.

## Not included

This release does not redistribute raw or license-sensitive upstream GC-MS, NMR,
LC-MS, checkpoint, cache, scheduler-log, or foundation-model artifact files.
Configurations may name targets whose upstream source tables are not part of this
release; those entries are retained for provenance and paper context rather than
as a claim that every configured target payload is present.

## Provenance and transformations

This release is derived from the original SmellNet Hugging Face dataset
`DeweiFeng/SmellNet`, observed at revision
`45405fec862fcd98cec03215b5e0d1477a377bec` with MIT license metadata. The
original dataset contains the full base sensor CSV hierarchy, `gcms_processed`
files, and mixture-data configurations; this release repackages a smaller,
checksum-verified subset plus additional deterministic targets and reproducibility
metadata for the chemical-supervision study.

The chemical supervision targets also rely on upstream chemistry resources used
by SmellNet and the extended target-construction workflow. FooDB provides food
constituent and food-compound association information used in food-level chemical
target construction. PubChem provides compound identifiers and compound-level
chemical/spectral records used in the NMR and source-matching paths. These
resources are cited in `data/manifests/references.csv`; this release does not
redistribute the full FooDB or PubChem databases.

Each release payload is listed in `data/manifests/release.csv` with SHA-256, byte
size, media type, upstream or generating source, source license, and redistribution
status. Selection audits and manifest metadata record compound links, rejected
spectra, acquisition metadata, representative spectrum choice, binning, pooling,
and normalization when those intermediate records are redistributable or can be
represented without copying restricted payloads. Run artifacts reference their
input hashes.

GC-MS targets in this release include acquisition-agnostic pooling, EI-priority
selection with generic GC-MS fallback, SCENT embeddings, and a matched-443
restriction. NMR targets include total-area-normalized binned ¹H spectra,
source-matched binned ¹H spectra, ROSE embeddings, and source-matched ROSE
embeddings. Fusion targets concatenate label-aligned released inputs and then apply
the declared target normalization.

## Schemas

- Target tables: `label` followed by numeric feature columns.
- Selection audits: source identifier, compound identifier, food label, acquisition
  metadata, decision, reason, and source checksum.
- Run records: validated by `RunRecord` and described in `data/schemas/run-record.schema.json`.
- Metrics: run identifier, experiment identifier, seed, split, metric, and value.

## Licenses

Only redistributable files are uploaded. Inputs that prohibit redistribution are
represented by an upstream URL, license note, and checksum. Users must obtain those
inputs under the applicable upstream terms. Repository code is MIT licensed; that
license does not override dataset-source licenses. In particular, FooDB carries
its own database terms, and PubChem content may have source-specific provenance
because PubChem aggregates data from many contributors.

## Limitations

Database coverage differs across foods and modalities. Pooling compound-reference
spectra does not model food matrix effects, concentration, preparation, headspace,
or the exact conditions of sensor recording. Acquisition-aware filtering improves
comparability but can reduce coverage. Foundation-model embeddings inherit their
pretraining biases. Report paired uncertainty and avoid causal or direct-chemistry
claims not supported by the experimental design.

