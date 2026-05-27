# GEMBA No-Reference Metrics: 3,000 Calibration Items

Scores were produced by: deepseek/deepseek-v4-pro, qwen/qwen3.6-plus, x-ai/grok-4.3, moonshotai/kimi-k2.6.
Higher risk features mean lower GEMBA quality or greater scorer disagreement.

## AUC Summary

| Metric | Major vs non-major | Error vs valid | Major vs valid | Major vs minor |
|---|---:|---:|---:|---:|
| gemba_mean_plus_bt_chrf | 0.891 | 0.796 | 0.908 | 0.772 |
| gemba_mean_risk | 0.885 | 0.799 | 0.903 | 0.757 |
| gemba_lower_two_mean_risk | 0.884 | 0.795 | 0.901 | 0.757 |
| gemba_mean_plus_bt_chrf_plus_tier1 | 0.881 | 0.788 | 0.897 | 0.764 |
| gemba_lower2_plus_tier1 | 0.879 | 0.788 | 0.895 | 0.761 |
| gemba_mean_plus_tier1 | 0.878 | 0.789 | 0.894 | 0.761 |
| gemba_min_plus_bt_chrf_plus_tier1 | 0.878 | 0.783 | 0.894 | 0.758 |
| gemba_min_plus_tier1 | 0.875 | 0.779 | 0.892 | 0.756 |
| gemba_median_risk | 0.869 | 0.783 | 0.886 | 0.740 |
| gemba_min_score_risk | 0.864 | 0.763 | 0.880 | 0.750 |
| gemba_low_count_le_80 | 0.837 | 0.707 | 0.848 | 0.756 |
| bt_chrf_plus_tier1 | 0.832 | 0.753 | 0.849 | 0.711 |
| bt_chrf_risk | 0.824 | 0.745 | 0.840 | 0.701 |
| refined_tier1_score | 0.820 | 0.739 | 0.836 | 0.704 |
| gemba_score_std | 0.819 | 0.711 | 0.833 | 0.716 |
| gemba_score_range | 0.819 | 0.708 | 0.833 | 0.717 |
| gemba_low_count_le_70 | 0.816 | 0.693 | 0.826 | 0.742 |
| gemba_max_score_risk | 0.808 | 0.720 | 0.821 | 0.708 |
| gemba_low_count_le_60 | 0.743 | 0.636 | 0.750 | 0.694 |
| gemba_low_count_le_50 | 0.714 | 0.616 | 0.720 | 0.671 |
| gemba_low_count_le_40 | 0.696 | 0.606 | 0.701 | 0.656 |
| gemba_low_count_le_20 | 0.674 | 0.589 | 0.678 | 0.645 |

## Budget Curves

| Metric | Budget | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |
|---|---:|---:|---:|---:|---:|---:|
| gemba_mean_risk | 5% | 43.5% | 10.7% | 23.2% | 60.0% | 84.0% |
| gemba_mean_risk | 10% | 61.4% | 21.1% | 36.4% | 42.3% | 66.0% |
| gemba_mean_risk | 20% | 79.2% | 42.7% | 56.6% | 27.3% | 51.3% |
| gemba_min_score_risk | 5% | 38.2% | 8.6% | 19.9% | 52.7% | 72.0% |
| gemba_min_score_risk | 10% | 58.0% | 20.8% | 34.9% | 40.0% | 63.3% |
| gemba_min_score_risk | 20% | 79.7% | 38.6% | 54.2% | 27.5% | 49.2% |
| gemba_lower_two_mean_risk | 5% | 41.5% | 9.8% | 21.9% | 57.3% | 79.3% |
| gemba_lower_two_mean_risk | 10% | 60.9% | 22.0% | 36.8% | 42.0% | 66.7% |
| gemba_lower_two_mean_risk | 20% | 80.2% | 42.1% | 56.6% | 27.7% | 51.3% |
| gemba_score_range | 5% | 31.9% | 10.1% | 18.4% | 44.0% | 66.7% |
| gemba_score_range | 10% | 55.1% | 20.8% | 33.8% | 38.0% | 61.3% |
| gemba_score_range | 20% | 75.4% | 35.3% | 50.6% | 26.0% | 45.8% |
| refined_tier1_score | 5% | 30.4% | 11.0% | 18.4% | 42.0% | 66.7% |
| refined_tier1_score | 10% | 47.3% | 20.2% | 30.5% | 32.7% | 55.3% |
| refined_tier1_score | 20% | 71.0% | 39.8% | 51.7% | 24.5% | 46.8% |
| bt_chrf_plus_tier1 | 5% | 32.9% | 10.1% | 18.8% | 45.3% | 68.0% |
| bt_chrf_plus_tier1 | 10% | 50.7% | 19.9% | 31.6% | 35.0% | 57.3% |
| bt_chrf_plus_tier1 | 20% | 72.5% | 39.8% | 52.2% | 25.0% | 47.3% |
| gemba_mean_plus_tier1 | 5% | 45.4% | 10.7% | 23.9% | 62.7% | 86.7% |
| gemba_mean_plus_tier1 | 10% | 63.8% | 23.1% | 38.6% | 44.0% | 70.0% |
| gemba_mean_plus_tier1 | 20% | 77.8% | 41.5% | 55.3% | 26.8% | 50.2% |
| gemba_min_plus_tier1 | 5% | 43.5% | 10.4% | 23.0% | 60.0% | 83.3% |
| gemba_min_plus_tier1 | 10% | 58.5% | 22.3% | 36.0% | 40.3% | 65.3% |
| gemba_min_plus_tier1 | 20% | 77.3% | 40.4% | 54.4% | 26.7% | 49.3% |
| gemba_mean_plus_bt_chrf_plus_tier1 | 5% | 44.9% | 10.7% | 23.7% | 62.0% | 86.0% |
| gemba_mean_plus_bt_chrf_plus_tier1 | 10% | 62.8% | 24.0% | 38.8% | 43.3% | 70.3% |
| gemba_mean_plus_bt_chrf_plus_tier1 | 20% | 78.3% | 41.5% | 55.5% | 27.0% | 50.3% |

## One Low Score Thresholds

| Rule | Selected | Major precision | Any-error precision | Major recall | Any-error recall |
|---|---:|---:|---:|---:|---:|
| any GEMBA score <= 20 | 144 (4.8%) | 53.5% | 72.9% | 37.2% | 19.3% |
| any GEMBA score <= 40 | 176 (5.9%) | 49.4% | 71.6% | 42.0% | 23.2% |
| any GEMBA score <= 50 | 193 (6.4%) | 49.2% | 71.5% | 45.9% | 25.4% |
| any GEMBA score <= 60 | 235 (7.8%) | 46.0% | 68.9% | 52.2% | 29.8% |
| any GEMBA score <= 70 | 387 (12.9%) | 37.0% | 61.2% | 69.1% | 43.6% |
| any GEMBA score <= 80 | 463 (15.4%) | 33.3% | 56.2% | 74.4% | 47.8% |

## Dissent Thresholds

| Rule | Selected | Major precision | Any-error precision | Major recall | Any-error recall |
|---|---:|---:|---:|---:|---:|
| GEMBA score range >= 10 | 1777 (59.2%) | 10.6% | 24.4% | 90.8% | 79.6% |
| GEMBA score range >= 20 | 369 (12.3%) | 34.4% | 56.6% | 61.4% | 38.4% |
| GEMBA score range >= 30 | 217 (7.2%) | 39.6% | 63.1% | 41.5% | 25.2% |
| GEMBA score range >= 40 | 155 (5.2%) | 43.9% | 67.7% | 32.9% | 19.3% |
| GEMBA score range >= 50 | 129 (4.3%) | 42.6% | 65.9% | 26.6% | 15.6% |

## Overlap At 20% Budget

| Baseline | Comparator | Baseline major | Comparator major | Overlap | Comparator-unique | Union major recall |
|---|---|---:|---:|---:|---:|---:|
| refined_tier1_score | gemba_mean_risk | 147 | 164 | 133 | 31 | 86.0% |
| refined_tier1_score | gemba_min_score_risk | 147 | 165 | 136 | 29 | 85.0% |
| refined_tier1_score | gemba_mean_plus_tier1 | 147 | 161 | 146 | 15 | 78.3% |
| bt_chrf_plus_tier1 | gemba_mean_plus_tier1 | 150 | 161 | 145 | 16 | 80.2% |
| bt_chrf_plus_tier1 | gemba_mean_plus_bt_chrf_plus_tier1 | 150 | 162 | 149 | 13 | 78.7% |

## Initial Interpretation

- GEMBA mean risk is the strongest simple GEMBA feature. The single-lowest score is also useful, but weaker than the mean in this run.
- Pure dissent/range is much weaker than low-score features. Disagreement alone should not be treated as an error flag.
- A single low GEMBA score can be a useful warning, but threshold choice matters: strict thresholds are precise but miss most errors.
- Combining GEMBA with Tier 1 improves ranking more than combining backtranslation with Tier 1 did.
