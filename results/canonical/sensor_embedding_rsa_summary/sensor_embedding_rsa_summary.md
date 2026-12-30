# Sensor-Embedding RSA Summary

Sensor embeddings are held-out window embeddings averaged into one centroid per food. RSA uses Spearman correlation between upper-triangular food-food distance matrices.

## Condition Summary

| condition | n | acc@1_mean | acc@1_sd | acc@1_ci95_low | acc@1_ci95_high | acc@5_mean | acc@5_sd | acc@5_ci95_low | acc@5_ci95_high | f1_macro_mean | f1_macro_sd | f1_macro_ci95_low | f1_macro_ci95_high | rsa_mode2_mean | rsa_mode2_sd | rsa_mode2_ci95_low | rsa_mode2_ci95_high | nn_overlap_mode2_mean | nn_overlap_mode2_sd | nn_overlap_mode2_ci95_low | nn_overlap_mode2_ci95_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mode2 | 10 | 57.9283 | 1.83968 | 56.6123 | 59.2443 | 86.3147 | 0.871095 | 85.6916 | 86.9379 | 56.2406 | 1.78494 | 54.9638 | 57.5175 | 0.054639 | 0.0180268 | 0.0417434 | 0.0675347 | 0.1224 | 0.00983418 | 0.115365 | 0.129435 |
| random_mode2_r0 | 10 | 57.2112 | 2.67391 | 55.2984 | 59.124 | 85.4383 | 1.51839 | 84.3521 | 86.5244 | 55.7629 | 2.78736 | 53.7689 | 57.7568 | 0.0456441 | 0.0211043 | 0.030547 | 0.0607412 | 0.1264 | 0.0137534 | 0.116561 | 0.136239 |
| random_mode2_r1 | 10 | 57.8486 | 2.06634 | 56.3704 | 59.3268 | 84.9203 | 1.30812 | 83.9846 | 85.8561 | 56.4808 | 1.90116 | 55.1208 | 57.8408 | 0.0316917 | 0.0142141 | 0.0215235 | 0.0418599 | 0.1256 | 0.00868204 | 0.119389 | 0.131811 |
| sensor_only | 10 | 55.2988 | 1.89958 | 53.9399 | 56.6577 | 86.7729 | 1.29848 | 85.844 | 87.7018 | 53.6915 | 2.14577 | 52.1565 | 55.2265 | 0.0571076 | 0.0147276 | 0.0465721 | 0.0676431 | 0.1232 | 0.0106333 | 0.115593 | 0.130807 |
| shuffled_mode2_r0 | 10 | 57.6096 | 1.40167 | 56.6069 | 58.6123 | 85.2789 | 1.95506 | 83.8803 | 86.6775 | 56.4879 | 1.27366 | 55.5768 | 57.399 | 0.0335159 | 0.022219 | 0.0176213 | 0.0494104 | 0.13 | 0.021187 | 0.114844 | 0.145156 |
| shuffled_mode2_r1 | 10 | 57.1912 | 2.67663 | 55.2765 | 59.106 | 85.3984 | 1.31819 | 84.4554 | 86.3414 | 55.6572 | 2.67888 | 53.7408 | 57.5735 | 0.0279992 | 0.0246301 | 0.0103799 | 0.0456185 | 0.1324 | 0.014416 | 0.122087 | 0.142713 |

## Paired Deltas Versus Mode2

| comparison | metric | n | mean_delta | sd_delta | ci95_low | ci95_high | positive_seeds | negative_seeds | zero_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_mode2_r0_minus_mode2 | acc@1 | 10 | -0.71713 | 3.39257 | -3.14403 | 1.70977 | 6 | 4 | 0 |
| random_mode2_r1_minus_mode2 | acc@1 | 10 | -0.0796807 | 3.02428 | -2.24312 | 2.08376 | 4 | 6 | 0 |
| sensor_only_minus_mode2 | acc@1 | 10 | -2.62948 | 2.45558 | -4.3861 | -0.872865 | 1 | 9 | 0 |
| shuffled_mode2_r0_minus_mode2 | acc@1 | 10 | -0.318725 | 2.11693 | -1.83309 | 1.19564 | 5 | 4 | 1 |
| shuffled_mode2_r1_minus_mode2 | acc@1 | 10 | -0.737052 | 3.05163 | -2.92006 | 1.44595 | 3 | 7 | 0 |
| random_mode2_r0_minus_mode2 | acc@5 | 10 | -0.876492 | 1.29847 | -1.80536 | 0.05238 | 2 | 8 | 0 |
| random_mode2_r1_minus_mode2 | acc@5 | 10 | -1.39442 | 1.84733 | -2.71592 | -0.0729182 | 2 | 7 | 1 |
| sensor_only_minus_mode2 | acc@5 | 10 | 0.458166 | 1.8113 | -0.837561 | 1.75389 | 6 | 4 | 0 |
| shuffled_mode2_r0_minus_mode2 | acc@5 | 10 | -1.03585 | 2.38268 | -2.74032 | 0.668611 | 3 | 6 | 1 |
| shuffled_mode2_r1_minus_mode2 | acc@5 | 10 | -0.916333 | 1.40293 | -1.91993 | 0.0872649 | 3 | 6 | 1 |
| random_mode2_r0_minus_mode2 | f1_macro | 10 | -0.477749 | 3.34505 | -2.87065 | 1.91515 | 5 | 5 | 0 |
| random_mode2_r1_minus_mode2 | f1_macro | 10 | 0.240116 | 2.54825 | -1.58279 | 2.06302 | 5 | 5 | 0 |
| sensor_only_minus_mode2 | f1_macro | 10 | -2.54916 | 2.57062 | -4.38808 | -0.710252 | 2 | 8 | 0 |
| shuffled_mode2_r0_minus_mode2 | f1_macro | 10 | 0.247253 | 2.14243 | -1.28535 | 1.77986 | 5 | 5 | 0 |
| shuffled_mode2_r1_minus_mode2 | f1_macro | 10 | -0.583485 | 2.70446 | -2.51814 | 1.35117 | 3 | 7 | 0 |
| random_mode2_r0_minus_mode2 | rsa_mode2 | 10 | -0.00899493 | 0.0262197 | -0.0277514 | 0.00976152 | 4 | 6 | 0 |
| random_mode2_r1_minus_mode2 | rsa_mode2 | 10 | -0.0229473 | 0.0203003 | -0.0374693 | -0.00842539 | 0 | 10 | 0 |
| sensor_only_minus_mode2 | rsa_mode2 | 10 | 0.00246853 | 0.0268272 | -0.0167225 | 0.0216596 | 4 | 6 | 0 |
| shuffled_mode2_r0_minus_mode2 | rsa_mode2 | 10 | -0.0211232 | 0.0263054 | -0.0399409 | -0.00230546 | 3 | 7 | 0 |
| shuffled_mode2_r1_minus_mode2 | rsa_mode2 | 10 | -0.0266398 | 0.0354211 | -0.0519786 | -0.00130109 | 2 | 8 | 0 |
| random_mode2_r0_minus_mode2 | nn_overlap_mode2 | 10 | 0.004 | 0.013466 | -0.005633 | 0.013633 | 6 | 3 | 1 |
| random_mode2_r1_minus_mode2 | nn_overlap_mode2 | 10 | 0.0032 | 0.0156404 | -0.00798847 | 0.0143885 | 5 | 3 | 2 |
| sensor_only_minus_mode2 | nn_overlap_mode2 | 10 | 0.0008 | 0.0171581 | -0.0114742 | 0.0130742 | 4 | 5 | 1 |
| shuffled_mode2_r0_minus_mode2 | nn_overlap_mode2 | 10 | 0.0076 | 0.0221068 | -0.00821426 | 0.0234143 | 4 | 6 | 0 |
| shuffled_mode2_r1_minus_mode2 | nn_overlap_mode2 | 10 | 0.01 | 0.0210185 | -0.00503574 | 0.0250357 | 7 | 3 | 0 |

## Requested Paired Deltas

Deltas are computed as `mode2 - comparator`, matching the paper-facing direction.

| comparison | metric | target | baseline | n | mean_delta | sd_delta | ci95_low | ci95_high | positive_seeds | negative_seeds | zero_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mode2_minus_sensor_only | acc@1 | mode2 | sensor_only | 10 | 2.62948 | 2.45558 | 0.872865 | 4.3861 | 9 | 1 | 0 |
| mode2_minus_random_mode2_r0 | acc@1 | mode2 | random_mode2_r0 | 10 | 0.71713 | 3.39257 | -1.70977 | 3.14403 | 4 | 6 | 0 |
| mode2_minus_shuffled_mode2_r0 | acc@1 | mode2 | shuffled_mode2_r0 | 10 | 0.318725 | 2.11693 | -1.19564 | 1.83309 | 4 | 5 | 1 |
| mode2_minus_random_mode2_r1 | acc@1 | mode2 | random_mode2_r1 | 10 | 0.0796807 | 3.02428 | -2.08376 | 2.24312 | 6 | 4 | 0 |
| mode2_minus_shuffled_mode2_r1 | acc@1 | mode2 | shuffled_mode2_r1 | 10 | 0.737052 | 3.05163 | -1.44595 | 2.92006 | 7 | 3 | 0 |
| mode2_minus_sensor_only | acc@5 | mode2 | sensor_only | 10 | -0.458166 | 1.8113 | -1.75389 | 0.837561 | 4 | 6 | 0 |
| mode2_minus_random_mode2_r0 | acc@5 | mode2 | random_mode2_r0 | 10 | 0.876492 | 1.29847 | -0.05238 | 1.80536 | 8 | 2 | 0 |
| mode2_minus_shuffled_mode2_r0 | acc@5 | mode2 | shuffled_mode2_r0 | 10 | 1.03585 | 2.38268 | -0.668611 | 2.74032 | 6 | 3 | 1 |
| mode2_minus_random_mode2_r1 | acc@5 | mode2 | random_mode2_r1 | 10 | 1.39442 | 1.84733 | 0.0729182 | 2.71592 | 7 | 2 | 1 |
| mode2_minus_shuffled_mode2_r1 | acc@5 | mode2 | shuffled_mode2_r1 | 10 | 0.916333 | 1.40293 | -0.0872649 | 1.91993 | 6 | 3 | 1 |
| mode2_minus_sensor_only | f1_macro | mode2 | sensor_only | 10 | 2.54916 | 2.57062 | 0.710252 | 4.38808 | 8 | 2 | 0 |
| mode2_minus_random_mode2_r0 | f1_macro | mode2 | random_mode2_r0 | 10 | 0.477749 | 3.34505 | -1.91515 | 2.87065 | 5 | 5 | 0 |
| mode2_minus_shuffled_mode2_r0 | f1_macro | mode2 | shuffled_mode2_r0 | 10 | -0.247253 | 2.14243 | -1.77986 | 1.28535 | 5 | 5 | 0 |
| mode2_minus_random_mode2_r1 | f1_macro | mode2 | random_mode2_r1 | 10 | -0.240116 | 2.54825 | -2.06302 | 1.58279 | 5 | 5 | 0 |
| mode2_minus_shuffled_mode2_r1 | f1_macro | mode2 | shuffled_mode2_r1 | 10 | 0.583485 | 2.70446 | -1.35117 | 2.51814 | 7 | 3 | 0 |
| mode2_minus_sensor_only | rsa_mode2 | mode2 | sensor_only | 10 | -0.00246853 | 0.0268272 | -0.0216596 | 0.0167225 | 6 | 4 | 0 |
| mode2_minus_random_mode2_r0 | rsa_mode2 | mode2 | random_mode2_r0 | 10 | 0.00899493 | 0.0262197 | -0.00976152 | 0.0277514 | 6 | 4 | 0 |
| mode2_minus_shuffled_mode2_r0 | rsa_mode2 | mode2 | shuffled_mode2_r0 | 10 | 0.0211232 | 0.0263054 | 0.00230546 | 0.0399409 | 7 | 3 | 0 |
| mode2_minus_random_mode2_r1 | rsa_mode2 | mode2 | random_mode2_r1 | 10 | 0.0229473 | 0.0203003 | 0.00842539 | 0.0374693 | 10 | 0 | 0 |
| mode2_minus_shuffled_mode2_r1 | rsa_mode2 | mode2 | shuffled_mode2_r1 | 10 | 0.0266398 | 0.0354211 | 0.00130109 | 0.0519786 | 8 | 2 | 0 |
| mode2_minus_sensor_only | nn_overlap_mode2 | mode2 | sensor_only | 10 | -0.0008 | 0.0171581 | -0.0130742 | 0.0114742 | 5 | 4 | 1 |
| mode2_minus_random_mode2_r0 | nn_overlap_mode2 | mode2 | random_mode2_r0 | 10 | -0.004 | 0.013466 | -0.013633 | 0.005633 | 3 | 6 | 1 |
| mode2_minus_shuffled_mode2_r0 | nn_overlap_mode2 | mode2 | shuffled_mode2_r0 | 10 | -0.0076 | 0.0221068 | -0.0234143 | 0.00821426 | 6 | 4 | 0 |
| mode2_minus_random_mode2_r1 | nn_overlap_mode2 | mode2 | random_mode2_r1 | 10 | -0.0032 | 0.0156404 | -0.0143885 | 0.00798847 | 3 | 5 | 2 |
| mode2_minus_shuffled_mode2_r1 | nn_overlap_mode2 | mode2 | shuffled_mode2_r1 | 10 | -0.01 | 0.0210185 | -0.0250357 | 0.00503574 | 3 | 7 | 0 |

## Completed Runs

| condition | seed | acc@1 | acc@5 | f1_macro | rsa_mode2 | nn_overlap_mode2 |
| --- | --- | --- | --- | --- | --- | --- |
| mode2 | 1 | 57.3705 | 85.6574 | 55.3692 | 0.0255763 | 0.124 |
| mode2 | 7 | 59.761 | 86.6534 | 57.1821 | 0.0424066 | 0.124 |
| mode2 | 21 | 60.3586 | 86.0558 | 58.5079 | 0.0445833 | 0.12 |
| mode2 | 42 | 59.3626 | 85.259 | 57.1066 | 0.045165 | 0.124 |
| mode2 | 63 | 56.7729 | 87.251 | 53.9375 | 0.0542312 | 0.132 |
| mode2 | 84 | 56.7729 | 86.6534 | 56.4241 | 0.0462307 | 0.112 |
| mode2 | 100 | 58.5657 | 87.8486 | 57.0582 | 0.0889834 | 0.104 |
| mode2 | 126 | 55.5777 | 85.0598 | 54.7921 | 0.0661924 | 0.14 |
| mode2 | 168 | 55.1793 | 86.0558 | 53.4716 | 0.0725844 | 0.124 |
| mode2 | 210 | 59.5618 | 86.6534 | 58.5571 | 0.0604373 | 0.12 |
| random_mode2_r0 | 1 | 57.5697 | 84.8606 | 55.7308 | 0.0423808 | 0.12 |
| random_mode2_r0 | 7 | 57.5697 | 86.4542 | 56.014 | 0.0509458 | 0.136 |
| random_mode2_r0 | 21 | 59.3626 | 85.259 | 57.2936 | 0.0190869 | 0.12 |
| random_mode2_r0 | 42 | 51.7928 | 84.6614 | 51.0591 | 0.0694518 | 0.132 |
| random_mode2_r0 | 63 | 57.3705 | 84.8606 | 55.6651 | 0.0244826 | 0.108 |
| random_mode2_r0 | 84 | 58.3665 | 83.2669 | 56.6647 | 0.0368469 | 0.112 |
| random_mode2_r0 | 100 | 61.5538 | 88.247 | 61.3054 | 0.0400255 | 0.128 |
| random_mode2_r0 | 126 | 55.7769 | 83.8645 | 53.216 | 0.0241455 | 0.152 |
| random_mode2_r0 | 168 | 58.1673 | 87.251 | 57.2116 | 0.0724133 | 0.14 |
| random_mode2_r0 | 210 | 54.5817 | 85.6574 | 53.4688 | 0.0766619 | 0.116 |
| random_mode2_r1 | 1 | 58.5657 | 86.0558 | 57.0773 | 0.0244829 | 0.116 |
| random_mode2_r1 | 7 | 53.7849 | 82.2709 | 53.051 | 0.0276299 | 0.124 |
| random_mode2_r1 | 21 | 59.9602 | 84.6614 | 57.7851 | 0.0409406 | 0.128 |
| random_mode2_r1 | 42 | 59.1633 | 85.8566 | 58.7231 | 0.00966969 | 0.124 |
| random_mode2_r1 | 63 | 55.1793 | 85.8566 | 53.6289 | 0.0144431 | 0.132 |
| random_mode2_r1 | 84 | 57.5697 | 86.255 | 56.5047 | 0.036234 | 0.128 |
| random_mode2_r1 | 100 | 56.7729 | 83.0677 | 55.3782 | 0.0218244 | 0.144 |
| random_mode2_r1 | 126 | 59.9602 | 85.0598 | 57.9312 | 0.0511423 | 0.124 |
| random_mode2_r1 | 168 | 59.3626 | 85.0598 | 57.9421 | 0.0423988 | 0.124 |
| random_mode2_r1 | 210 | 58.1673 | 85.0598 | 56.786 | 0.0481515 | 0.112 |
| sensor_only | 1 | 54.7809 | 86.6534 | 53.2136 | 0.0757794 | 0.112 |
| sensor_only | 7 | 57.5697 | 89.0438 | 55.8639 | 0.0461214 | 0.128 |
| sensor_only | 21 | 56.5737 | 86.8526 | 55.3705 | 0.0888955 | 0.116 |
| sensor_only | 42 | 52.1912 | 86.8526 | 49.7072 | 0.0400001 | 0.128 |
| sensor_only | 63 | 56.5737 | 85.259 | 54.605 | 0.0532447 | 0.104 |
| sensor_only | 84 | 53.9841 | 85.6574 | 53.1447 | 0.0557646 | 0.136 |
| sensor_only | 100 | 54.5817 | 86.6534 | 53.495 | 0.0554458 | 0.136 |
| sensor_only | 126 | 57.7689 | 88.0478 | 56.5495 | 0.0446978 | 0.132 |
| sensor_only | 168 | 52.988 | 87.8486 | 50.8192 | 0.0547275 | 0.12 |
| sensor_only | 210 | 55.9761 | 84.8606 | 54.1462 | 0.0563991 | 0.12 |
| shuffled_mode2_r0 | 1 | 57.3705 | 85.259 | 56.1193 | -0.00385027 | 0.12 |
| shuffled_mode2_r0 | 7 | 57.7689 | 83.6653 | 56.8383 | 0.0367653 | 0.116 |
| shuffled_mode2_r0 | 21 | 57.9681 | 85.8566 | 56.681 | 0.0503482 | 0.172 |
| shuffled_mode2_r0 | 42 | 56.5737 | 87.6494 | 56.1234 | 0.0531033 | 0.108 |
| shuffled_mode2_r0 | 63 | 60.1594 | 87.8486 | 58.9752 | -0.00167586 | 0.124 |
| shuffled_mode2_r0 | 84 | 58.7649 | 81.4741 | 57.2916 | 0.0648226 | 0.108 |
| shuffled_mode2_r0 | 100 | 58.9641 | 84.8606 | 57.2235 | 0.0340687 | 0.124 |
| shuffled_mode2_r0 | 126 | 55.9761 | 86.4542 | 54.1353 | 0.0295707 | 0.136 |
| shuffled_mode2_r0 | 168 | 55.7769 | 86.0558 | 55.4616 | 0.0438319 | 0.16 |
| shuffled_mode2_r0 | 210 | 56.7729 | 83.6653 | 56.0299 | 0.0281741 | 0.132 |
| shuffled_mode2_r1 | 1 | 55.5777 | 86.6534 | 54.7014 | 0.0138707 | 0.12 |
| shuffled_mode2_r1 | 7 | 57.3705 | 86.8526 | 56.0982 | 0.0352642 | 0.144 |
| shuffled_mode2_r1 | 21 | 58.9641 | 85.259 | 57.3369 | 0.037888 | 0.132 |
| shuffled_mode2_r1 | 42 | 54.5817 | 85.259 | 53.4756 | 0.0232493 | 0.132 |
| shuffled_mode2_r1 | 63 | 58.7649 | 83.8645 | 57.073 | 0.0531421 | 0.112 |
| shuffled_mode2_r1 | 84 | 62.5498 | 86.8526 | 60.8774 | 0.0489456 | 0.116 |
| shuffled_mode2_r1 | 100 | 57.9681 | 85.4582 | 56.4258 | -0.000432016 | 0.16 |
| shuffled_mode2_r1 | 126 | 56.9721 | 83.2669 | 55.2251 | -0.00523808 | 0.128 |
| shuffled_mode2_r1 | 168 | 52.7888 | 84.0637 | 50.6632 | 0.00539927 | 0.14 |
| shuffled_mode2_r1 | 210 | 56.3745 | 86.4542 | 54.6948 | 0.067903 | 0.14 |
