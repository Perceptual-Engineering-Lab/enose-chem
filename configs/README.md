# Experiment coverage

Configurations are declarative, validated, and use only the terminology in the
repository naming contract. The principal suite fixes window 100, differencing 25,
learning rate 3e-4, batch size 32, 90 epochs, and ten matched seeds.

Coverage by family:

- ScentFormer reproduction and learning-rate checks:
  `scentformer_reproduction_sensor_only`, `scentformer_learning_rate_check`.
- GC-MS acquisition ladder: `acquisition_agnostic_gcms`, `ei_only_gcms`,
  `ei_priority_gcms`, `gcms_with_ci_fallback`.
- Foundation and filtering studies: `scent_gcms`,
  `scent_acquisition_filtered_gcms`.
- ¹H NMR construction: `unfiltered_binned_1h_nmr`,
  `quality_filtered_1h_nmr`, `expanded_quality_filtered_1h_nmr`,
  `total_area_1h_nmr`, `rose_1h_nmr`, `source_matched_rose_1h_nmr`.
- Fusion: `ei_priority_gcms_total_area_1h_nmr`,
  `scent_gcms_total_area_1h_nmr`, `scent_gcms_rose_1h_nmr`.
- Controls: `random_class_vector_control`, `shuffled_chemistry_control`,
  `learned_class_vector_control`, plus released r0–r4 repeated realizations
  (`random_class_vector_control_realization_*`,
  `shuffled_chemistry_control_realization_*`).
- Derived and external chemistry: `gcms_tic`, `gcms_volatility`,
  `experimental_lcms_rt_tic_mapped_31`, `external_spectral_coverage`.
- Robustness and causal analysis: source-matched binned/ROSE ¹H NMR,
  EI-priority GC-MS + source-matched NMR fusions, acquisition-agnostic GC-MS,
  r0–r4 target controls, six-fold recording holdouts, and the matched
  443-compound GC-MS restriction. Use `configs/suites/robustness.yaml` for the
  official paper set.
- Sensor-Embedding RSA: `configs/suites/sensor_embedding_rsa.yaml` covers the
  six expanded paper conditions and ten seeds. Generate runnable manifests with
  `scripts/prepare_sensor_embedding_rsa_runs.py`; export and summarize results
  with `scripts/export_sensor_embedding_rsa.py` and
  `scripts/summarize_sensor_embedding_rsa.py`.
- Matched-coverage audit: `configs/suites/matched_coverage_10seed.yaml` compares
  full Mode2 GC-MS, 443-compound matched GC-MS, source-matched binned ¹H NMR, and
  matched GC-MS+NMR over ten seeds. Summarize outputs with
  `scripts/summarize_matched_coverage_10seed.py`.
- Analysis: paired statistics and representation geometry in `analysis/`.

Target inputs are data-release paths, never hidden aliases. Selection audits are
written beside built targets. Large inputs are obtained from the dataset release or
their licensed upstream source before running the graph.

