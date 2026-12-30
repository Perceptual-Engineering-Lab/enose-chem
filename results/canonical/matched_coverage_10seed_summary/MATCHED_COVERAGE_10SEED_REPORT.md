# Matched Coverage 10-Seed Report

## Purpose

This audit compares full acquisition-aware GC-MS against GC-MS restricted to the 443 compounds with filtered 1H NMR coverage, filtered binned 1H NMR alone, and simple matched GC-MS+NMR concatenation on the standard ten-seed cohort.

## Fixed Configuration

- Task: SmellNet-Base, 50 single foods
- Split: fixed `base_data/training` / `base_data/testing` directories
- Seeds: `1, 7, 21, 42, 63, 84, 100, 126, 168, 210`
- Model: Transformer, contrastive training
- Window / stride: 100 / 50
- Difference period: 25
- Epochs: 90
- Batch size: 32
- Optimizer: Adam, learning rate 3e-4, weight decay 0, gradient clipping 1.0
- Contrastive temperature: 0.07
- Software commit recorded by summarizer: `dde1eb01a859c13789d2b226398a542f0777fc42`
- Run source: `SmellNet results.jsonl`

## Target Identity

| condition | target_paths | target_checksums | compound_counts | target_dims | food_counts |
| --- | --- | --- | --- | --- | --- |
| full_acq_aware_gcms | data/processed/targets/ei_priority_gcms.csv | ed533de95b287c3b441416d070787288da3dbacf99e7597c59370c812e6e5cc3 | 831 | 460 | 50 |
| matched_gcms_443 | data/processed/targets/matched_443_ei_priority_gcms.csv | 395f376c7ad4294cdc556fae6fcc82d0b202a116e1df332270075c95099be772 | 443 | 460 | 50 |
| quality_filtered_binned_1h_nmr_443 | data/processed/targets/source_matched_binned_1h_nmr.csv | ae69d65502f0f06ce76fd2a659a3ec90ee351743e78c22ebc29e6c3dfc74cbf5 | 443 | 1200 | 50 |
| matched_gcms_443_plus_1h_nmr_443 | data/processed/targets/matched_443_ei_priority_gcms.csv;data/processed/targets/source_matched_binned_1h_nmr.csv | 395f376c7ad4294cdc556fae6fcc82d0b202a116e1df332270075c95099be772;ae69d65502f0f06ce76fd2a659a3ec90ee351743e78c22ebc29e6c3dfc74cbf5 | 443;443 | 460;1200 | 50;50 |

## Completion

Complete rows: 40 / 40.
Missing rows: 0.

## Condition Summary

| condition | n | acc1_mean | acc1_sd | acc5_mean | acc5_sd | macro_f1_mean | macro_f1_sd |
| --- | --- | --- | --- | --- | --- | --- | --- |
| full_acq_aware_gcms | 10 | 57.9283 | 1.8397 | 86.3147 | 0.8711 | 56.2406 | 1.7849 |
| matched_gcms_443 | 10 | 54.5618 | 1.6168 | 83.5060 | 1.3471 | 52.1641 | 1.6285 |
| quality_filtered_binned_1h_nmr_443 | 10 | 57.2112 | 1.9056 | 84.6016 | 1.0709 | 54.6939 | 1.8663 |
| matched_gcms_443_plus_1h_nmr_443 | 10 | 55.1195 | 1.8451 | 83.3865 | 1.4824 | 52.7510 | 1.8437 |

## Bootstrap Contrasts

| comparison | metric | n | mean_delta | sd_delta | ci95_low | ci95_high | bootstrap_seed | bootstrap_resamples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| matched_gcms_443_minus_full_acq_aware_gcms | acc1 | 10 | -3.3665 | 1.5585 | -4.2430 | -2.4104 | 20261118 | 10000 |
| matched_gcms_443_minus_full_acq_aware_gcms | acc5 | 10 | -2.8088 | 1.8196 | -3.8446 | -1.7131 | 20261118 | 10000 |
| matched_gcms_443_minus_full_acq_aware_gcms | macro_f1 | 10 | -4.0766 | 1.7395 | -5.1040 | -3.0715 | 20261118 | 10000 |
| nmr_minus_matched_gcms_443 | acc1 | 10 | 2.6494 | 1.7942 | 1.6733 | 3.7649 | 20261118 | 10000 |
| nmr_minus_matched_gcms_443 | acc5 | 10 | 1.0956 | 1.6407 | 0.1992 | 2.1713 | 20261118 | 10000 |
| nmr_minus_matched_gcms_443 | macro_f1 | 10 | 2.5298 | 1.7829 | 1.5121 | 3.5843 | 20261118 | 10000 |
| fusion_minus_matched_gcms_443 | acc1 | 10 | 0.5578 | 2.4484 | -0.8367 | 2.0120 | 20261118 | 10000 |
| fusion_minus_matched_gcms_443 | acc5 | 10 | -0.1195 | 1.3903 | -0.8765 | 0.7570 | 20261118 | 10000 |
| fusion_minus_matched_gcms_443 | macro_f1 | 10 | 0.5869 | 2.5829 | -0.9036 | 2.1443 | 20261118 | 10000 |
| fusion_minus_nmr | acc1 | 10 | -2.0916 | 2.8795 | -3.8247 | -0.4382 | 20261118 | 10000 |
| fusion_minus_nmr | acc5 | 10 | -1.2151 | 1.5009 | -2.0916 | -0.3586 | 20261118 | 10000 |
| fusion_minus_nmr | macro_f1 | 10 | -1.9429 | 2.5652 | -3.4278 | -0.4429 | 20261118 | 10000 |

## Per-Seed Deltas

| comparison | seed | delta_acc1 | delta_acc5 | delta_macro_f1 |
| --- | --- | --- | --- | --- |
| matched_gcms_443_minus_full_acq_aware_gcms | 1 | -2.1912 | -1.1952 | -2.0848 |
| matched_gcms_443_minus_full_acq_aware_gcms | 7 | -4.1833 | -2.9880 | -4.7212 |
| matched_gcms_443_minus_full_acq_aware_gcms | 21 | -2.9880 | -0.3984 | -4.0479 |
| matched_gcms_443_minus_full_acq_aware_gcms | 42 | -4.3825 | 0.0000 | -3.7552 |
| matched_gcms_443_minus_full_acq_aware_gcms | 63 | -4.9801 | -3.5857 | -3.9201 |
| matched_gcms_443_minus_full_acq_aware_gcms | 84 | -1.5936 | -4.9801 | -2.7526 |
| matched_gcms_443_minus_full_acq_aware_gcms | 100 | -4.5817 | -5.5777 | -6.1336 |
| matched_gcms_443_minus_full_acq_aware_gcms | 126 | -3.3865 | -3.1873 | -5.3274 |
| matched_gcms_443_minus_full_acq_aware_gcms | 168 | -0.3984 | -2.7888 | -1.2578 |
| matched_gcms_443_minus_full_acq_aware_gcms | 210 | -4.9801 | -3.3864 | -6.7650 |
| nmr_minus_matched_gcms_443 | 1 | 6.1753 | -0.1992 | 5.2417 |
| nmr_minus_matched_gcms_443 | 7 | 1.9920 | 1.1952 | 2.4105 |
| nmr_minus_matched_gcms_443 | 21 | 1.3944 | -0.1992 | 2.1846 |
| nmr_minus_matched_gcms_443 | 42 | 0.9960 | -0.3984 | -0.2755 |
| nmr_minus_matched_gcms_443 | 63 | 4.3825 | 0.7968 | 4.3077 |
| nmr_minus_matched_gcms_443 | 84 | 3.3864 | 2.5896 | 2.0718 |
| nmr_minus_matched_gcms_443 | 100 | 0.9960 | 0.9960 | 2.0032 |
| nmr_minus_matched_gcms_443 | 126 | 4.1833 | 4.7809 | 4.8579 |
| nmr_minus_matched_gcms_443 | 168 | 1.9920 | 1.7928 | 1.9172 |
| nmr_minus_matched_gcms_443 | 210 | 0.9960 | -0.3984 | 0.5788 |
| fusion_minus_matched_gcms_443 | 1 | 0.1992 | -0.9960 | 0.3030 |
| fusion_minus_matched_gcms_443 | 7 | -1.3944 | -1.1952 | -0.9912 |
| fusion_minus_matched_gcms_443 | 21 | -0.5976 | 0.5976 | -0.1514 |
| fusion_minus_matched_gcms_443 | 42 | 0.9960 | -1.7928 | 0.0379 |
| fusion_minus_matched_gcms_443 | 63 | 2.1912 | 0.3984 | 1.8628 |
| fusion_minus_matched_gcms_443 | 84 | -2.3904 | -0.7968 | -2.0418 |
| fusion_minus_matched_gcms_443 | 100 | 2.3904 | 0.9960 | 2.8623 |
| fusion_minus_matched_gcms_443 | 126 | 4.7809 | 2.7888 | 5.5059 |
| fusion_minus_matched_gcms_443 | 168 | -2.9880 | -1.3944 | -3.5059 |
| fusion_minus_matched_gcms_443 | 210 | 2.3904 | 0.1992 | 1.9876 |
| fusion_minus_nmr | 1 | -5.9761 | -0.7968 | -4.9387 |
| fusion_minus_nmr | 7 | -3.3865 | -2.3904 | -3.4017 |
| fusion_minus_nmr | 21 | -1.9920 | 0.7968 | -2.3360 |
| fusion_minus_nmr | 42 | 0.0000 | -1.3944 | 0.3133 |
| fusion_minus_nmr | 63 | -2.1912 | -0.3984 | -2.4449 |
| fusion_minus_nmr | 84 | -5.7769 | -3.3865 | -4.1135 |
| fusion_minus_nmr | 100 | 1.3944 | 0.0000 | 0.8591 |
| fusion_minus_nmr | 126 | 0.5976 | -1.9920 | 0.6480 |
| fusion_minus_nmr | 168 | -4.9801 | -3.1873 | -5.4231 |
| fusion_minus_nmr | 210 | 1.3944 | 0.5976 | 1.4087 |

## Output Files

- `matched_coverage_10seed_runs.csv`
- `matched_coverage_condition_summary.csv`
- `matched_coverage_paired_deltas.csv`
- `matched_coverage_bootstrap_cis.csv`
