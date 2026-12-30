# Paper Priority Statistical Audits

Bootstrap seed: `20261118`. Bootstrap resamples per comparison: `10000`.

## Paired Bootstrap 95% CIs

All deltas are `target - baseline` over matched training seeds.

| comparison | n_seeds | mean_delta | bootstrap_ci95_low | bootstrap_ci95_high | positive_seeds | negative_seeds |
| --- | --- | --- | --- | --- | --- | --- |
| acq_aware_gcms_minus_sensor | 10 | 2.92829 | 1.87251 | 3.88496 | 10 | 0 |
| acq_aware_gcms_minus_acq_agnostic_gcms | 10 | 0.996016 | -0.478087 | 2.15139 | 8 | 2 |
| scent_minus_binned_gcms | 10 | 0.63745 | -1.15538 | 2.43028 | 6 | 4 |
| rose_nmr_minus_binned_nmr | 10 | -1.83267 | -3.22709 | -0.398409 | 2 | 8 |
| gcms_total_area_nmr_minus_gcms | 10 | 0.338646 | -1.63347 | 2.33068 | 6 | 4 |

Full metric table: `table2_paired_bootstrap_cis.csv`.

## Random/Shuffled Control Hierarchical Summary

Controls are summarized by target realization first, then across realizations. This avoids treating the 5 x 10 crossed runs as 50 fully independent target draws.

| family | n_realizations | acc1_mean_across_realizations | acc1_sd_across_realizations | acc1_min_realization_mean | acc1_max_realization_mean | f1_macro_mean_across_realizations | f1_macro_sd_across_realizations | f1_macro_min_realization_mean | f1_macro_max_realization_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random | 5 | 57.4462 | 0.334638 | 57.0916 | 57.8486 | 56.1049 | 0.283893 | 55.7629 | 56.4808 |
| shuffled | 5 | 57.2669 | 0.519344 | 56.4143 | 57.7291 | 55.8716 | 0.61002 | 54.9861 | 56.4879 |
| random_mode2_minus_control | 5 | 0.760955 | 0.334638 | 0.358565 | 1.11554 |  |  |  |  |
| random_mode2_minus_control | 5 |  |  |  |  | 0.45051 | 0.283893 | 0.0746854 | 0.792551 |
| shuffled_mode2_minus_control | 5 | 0.940238 | 0.519344 | 0.478086 | 1.79283 |  |  |  |  |
| shuffled_mode2_minus_control | 5 |  |  |  |  | 0.683826 | 0.61002 | 0.067548 | 1.5693 |

Per-realization means: `control_realization_means.csv`.

Per-realization Mode2-minus-control deltas: `control_realization_deltas.csv`.
