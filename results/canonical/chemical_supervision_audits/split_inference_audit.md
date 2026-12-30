# Split And Inference Audit

The standard SmellNet split uses fixed directories: `base_data/training` and `base_data/testing`. Evaluation in `models/run.py` is window-level: each held-out recording is converted into overlapping windows, each window receives a class prediction, and metrics are computed over windows.

Chemical targets are food-level targets. In contrastive runs, every window from the same food is paired with the same food-level chemical target during training and evaluated by cosine retrieval against the food target bank.

## Split Summary

| split | foods | files | min_files_per_food | max_files_per_food | min_rows | max_rows |
| --- | --- | --- | --- | --- | --- | --- |
| test | 50 | 50 | 1 | 1 | 525 | 867 |
| train | 50 | 250 | 5 | 5 | 517 | 808 |

## Window Summary

| split | files | windows_w100_s50 | min_windows_per_file | max_windows_per_file |
| --- | --- | --- | --- | --- |
| test | 50 | 531 | 9 | 16 |
| train | 250 | 2649 | 9 | 15 |

## Reproducibility Notes

- Default main experiments use `window=100`, `stride=50`, `gradient=25`, `batch_size=32`, `lr=0.0003`, and `epochs=90` unless otherwise stated.
- The testing split contains one recording per food in the standard split; recording-holdout experiments rebuild train/test from filename suffixes rather than using this fixed directory split.
- This audit does not prove filename suffixes are true acquisition days; it only records the available split and recording indices.
