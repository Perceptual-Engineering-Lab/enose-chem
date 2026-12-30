# GC-MS Acquisition Selection Audit

This audit summarizes the existing filtered GC-MS mode selection files. The available audit schema records `source_group` and `n_spectra` per food-compound row, but it does not expose a chemically explicit derivatization flag such as native/derivatized/unknown. Therefore derivatization claims should remain conservative unless the raw upstream spectra metadata are re-parsed into a dedicated derivative-status field.

## Mode Summary

| mode | food_compound_rows | unique_foods | unique_compounds | median_spectra_per_food_compound | max_spectra_per_food_compound |
| --- | --- | --- | --- | --- | --- |
| 1 | 18614 | 50 | 774 | 4.00 | 24 |
| 2 | 20294 | 50 | 831 | 4.00 | 24 |
| 3 | 20298 | 50 | 835 | 4.00 | 24 |

## Source-Group Counts

| mode | source_group | food_compound_rows | mode_total | percent_of_mode |
| --- | --- | --- | --- | --- |
| 1 | ei_like | 18614 | 18614 | 100.00 |
| 2 | ei_like | 18614 | 20294 | 91.72 |
| 2 | generic_gcms | 1680 | 20294 | 8.28 |
| 3 | ci_like | 4 | 20298 | 0.02 |
| 3 | ei_like | 18614 | 20298 | 91.70 |
| 3 | generic_gcms | 1680 | 20298 | 8.28 |

## Interpretation

- Mode 2 is the main acquisition-aware GC-MS setting used in the paper-facing comparisons.
- `source_group` captures the acquisition/source grouping currently available in the processed audit files.
- The per-food table `gcms_selection_source_group_by_food.csv` should be used for appendix-level coverage details.
- Because derivative status is not directly represented here, any main-text language should say acquisition/source-aware filtering rather than confirmed non-derivatized filtering.
