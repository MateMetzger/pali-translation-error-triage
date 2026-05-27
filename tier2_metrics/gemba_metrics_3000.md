# GEMBA No-Reference Metrics: 3,000 Calibration Items

Scores were produced by: openai/gpt-5.5, google/gemini-3.1-pro-preview, anthropic/claude-sonnet-4.6.
Higher risk features mean lower GEMBA quality or greater scorer disagreement.

## AUC Summary

| Metric | Major vs non-major | Error vs valid | Major vs valid | Major vs minor |
|---|---:|---:|---:|---:|
| gemba_mean_risk | 0.970 | 0.910 | 0.985 | 0.864 |
| gemba_median_risk | 0.966 | 0.907 | 0.982 | 0.853 |
| gemba_lower_two_mean_risk | 0.964 | 0.899 | 0.979 | 0.854 |
| gemba_max_score_risk | 0.961 | 0.886 | 0.976 | 0.849 |
| gemba_min_score_risk | 0.948 | 0.875 | 0.964 | 0.829 |
| gemba_mean_plus_bt_chrf | 0.941 | 0.849 | 0.955 | 0.836 |
| gemba_mean_plus_tier1 | 0.935 | 0.854 | 0.950 | 0.825 |
| gemba_lower2_plus_tier1 | 0.932 | 0.851 | 0.948 | 0.819 |
| gemba_min_plus_tier1 | 0.926 | 0.843 | 0.942 | 0.810 |
| gemba_low_count_le_80 | 0.921 | 0.782 | 0.933 | 0.834 |
| gemba_mean_plus_bt_chrf_plus_tier1 | 0.920 | 0.828 | 0.935 | 0.809 |
| gemba_min_plus_bt_chrf_plus_tier1 | 0.914 | 0.823 | 0.930 | 0.796 |
| bt_chrf_plus_tier1 | 0.832 | 0.753 | 0.849 | 0.711 |
| bt_chrf_risk | 0.824 | 0.745 | 0.840 | 0.701 |
| refined_tier1_score | 0.820 | 0.739 | 0.836 | 0.704 |
| gemba_low_count_le_70 | 0.819 | 0.663 | 0.825 | 0.779 |
| gemba_score_range | 0.810 | 0.774 | 0.831 | 0.656 |
| gemba_score_std | 0.809 | 0.772 | 0.829 | 0.657 |
| gemba_low_count_le_60 | 0.759 | 0.619 | 0.762 | 0.736 |
| gemba_low_count_le_50 | 0.686 | 0.578 | 0.688 | 0.678 |
| gemba_low_count_le_40 | 0.586 | 0.536 | 0.586 | 0.581 |
| gemba_low_count_le_20 | 0.519 | 0.509 | 0.519 | 0.516 |

## Budget Curves

| Metric | Budget | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |
|---|---:|---:|---:|---:|---:|---:|
| gemba_mean_risk | 5% | 59.4% | 7.4% | 27.2% | 82.0% | 98.7% |
| gemba_mean_risk | 10% | 81.6% | 27.6% | 48.2% | 56.3% | 87.3% |
| gemba_mean_risk | 20% | 94.7% | 57.9% | 71.9% | 32.7% | 65.2% |
| gemba_min_score_risk | 5% | 55.6% | 8.3% | 26.3% | 76.7% | 95.3% |
| gemba_min_score_risk | 10% | 77.3% | 23.1% | 43.8% | 53.3% | 79.3% |
| gemba_min_score_risk | 20% | 89.9% | 47.5% | 63.6% | 31.0% | 57.7% |
| gemba_lower_two_mean_risk | 5% | 58.0% | 7.7% | 26.8% | 80.0% | 97.3% |
| gemba_lower_two_mean_risk | 10% | 80.7% | 25.2% | 46.3% | 55.7% | 84.0% |
| gemba_lower_two_mean_risk | 20% | 91.8% | 54.9% | 68.9% | 31.7% | 62.5% |
| gemba_score_range | 5% | 31.9% | 10.7% | 18.8% | 44.0% | 68.0% |
| gemba_score_range | 10% | 45.9% | 21.4% | 30.7% | 31.7% | 55.7% |
| gemba_score_range | 20% | 61.8% | 38.3% | 47.2% | 21.3% | 42.8% |
| refined_tier1_score | 5% | 30.4% | 11.0% | 18.4% | 42.0% | 66.7% |
| refined_tier1_score | 10% | 47.3% | 20.2% | 30.5% | 32.7% | 55.3% |
| refined_tier1_score | 20% | 71.0% | 39.8% | 51.7% | 24.5% | 46.8% |
| bt_chrf_plus_tier1 | 5% | 32.9% | 10.1% | 18.8% | 45.3% | 68.0% |
| bt_chrf_plus_tier1 | 10% | 50.7% | 19.9% | 31.6% | 35.0% | 57.3% |
| bt_chrf_plus_tier1 | 20% | 72.5% | 39.8% | 52.2% | 25.0% | 47.3% |
| gemba_mean_plus_tier1 | 5% | 53.6% | 9.8% | 26.5% | 74.0% | 96.0% |
| gemba_mean_plus_tier1 | 10% | 73.9% | 23.1% | 42.5% | 51.0% | 77.0% |
| gemba_mean_plus_tier1 | 20% | 85.5% | 44.2% | 59.9% | 29.5% | 54.3% |
| gemba_min_plus_tier1 | 5% | 50.2% | 10.1% | 25.4% | 69.3% | 92.0% |
| gemba_min_plus_tier1 | 10% | 69.1% | 21.4% | 39.5% | 47.7% | 71.7% |
| gemba_min_plus_tier1 | 20% | 85.0% | 44.2% | 59.7% | 29.3% | 54.2% |
| gemba_mean_plus_bt_chrf_plus_tier1 | 5% | 52.2% | 9.2% | 25.6% | 72.0% | 92.7% |
| gemba_mean_plus_bt_chrf_plus_tier1 | 10% | 70.0% | 22.8% | 40.8% | 48.3% | 74.0% |
| gemba_mean_plus_bt_chrf_plus_tier1 | 20% | 82.1% | 43.0% | 57.9% | 28.3% | 52.5% |

## One Low Score Thresholds

| Rule | Selected | Major precision | Any-error precision | Major recall | Any-error recall |
|---|---:|---:|---:|---:|---:|
| any GEMBA score <= 20 | 10 (0.3%) | 80.0% | 100.0% | 3.9% | 1.8% |
| any GEMBA score <= 40 | 43 (1.4%) | 83.7% | 93.0% | 17.4% | 7.4% |
| any GEMBA score <= 50 | 90 (3.0%) | 86.7% | 95.6% | 37.7% | 15.8% |
| any GEMBA score <= 60 | 136 (4.5%) | 80.1% | 96.3% | 52.7% | 24.1% |
| any GEMBA score <= 70 | 190 (6.3%) | 71.1% | 94.2% | 65.2% | 32.9% |
| any GEMBA score <= 80 | 555 (18.5%) | 33.5% | 61.3% | 89.9% | 62.5% |

## Dissent Thresholds

| Rule | Selected | Major precision | Any-error precision | Major recall | Any-error recall |
|---|---:|---:|---:|---:|---:|
| GEMBA score range >= 10 | 1483 (49.4%) | 11.9% | 29.7% | 85.0% | 80.9% |
| GEMBA score range >= 20 | 418 (13.9%) | 28.5% | 54.1% | 57.5% | 41.5% |
| GEMBA score range >= 30 | 96 (3.2%) | 62.5% | 90.6% | 29.0% | 16.0% |
| GEMBA score range >= 40 | 48 (1.6%) | 60.4% | 89.6% | 14.0% | 7.9% |
| GEMBA score range >= 50 | 17 (0.6%) | 52.9% | 76.5% | 4.3% | 2.4% |

## Overlap At 20% Budget

| Baseline | Comparator | Baseline major | Comparator major | Overlap | Comparator-unique | Union major recall |
|---|---|---:|---:|---:|---:|---:|
| refined_tier1_score | gemba_mean_risk | 147 | 196 | 146 | 50 | 95.2% |
| refined_tier1_score | gemba_min_score_risk | 147 | 186 | 144 | 42 | 91.3% |
| refined_tier1_score | gemba_mean_plus_tier1 | 147 | 177 | 147 | 30 | 85.5% |
| bt_chrf_plus_tier1 | gemba_mean_plus_tier1 | 150 | 177 | 148 | 29 | 86.5% |
| bt_chrf_plus_tier1 | gemba_mean_plus_bt_chrf_plus_tier1 | 150 | 170 | 150 | 20 | 82.1% |

## Initial Interpretation

- GEMBA mean risk is the strongest simple GEMBA feature. The single-lowest score is also useful, but weaker than the mean in this run.
- Pure dissent/range is much weaker than low-score features. Disagreement alone should not be treated as an error flag.
- A single low GEMBA score can be a useful warning, but threshold choice matters: strict thresholds are precise but miss most errors.
- Combining GEMBA with Tier 1 improves ranking more than combining backtranslation with Tier 1 did.
