# GEMBA Detection by Candidate Translator

All budget curves use `gemba_mean_risk = 100 - mean_score` unless otherwise noted.

## Label Distribution

| Candidate translator | n | Major | Minor | Valid | Any error |
|---|---:|---:|---:|---:|---:|
| deepseek | 987 | 31 | 55 | 901 | 86 |
| grok | 983 | 57 | 111 | 815 | 168 |
| qwen | 1030 | 119 | 171 | 740 | 290 |

## Mean GEMBA Scores by Label

| Candidate translator | Label | n | Mean score | Mean min score | Mean range |
|---|---|---:|---:|---:|---:|
| deepseek | major | 31 | 73.3 | 61.5 | 23.1 |
| deepseek | minor | 55 | 82.3 | 73.9 | 16.1 |
| deepseek | valid | 901 | 90.2 | 84.0 | 10.6 |
| grok | major | 57 | 62.1 | 49.0 | 24.5 |
| grok | minor | 111 | 84.1 | 76.0 | 14.9 |
| grok | valid | 815 | 92.4 | 88.8 | 5.9 |
| qwen | major | 119 | 65.9 | 46.6 | 34.4 |
| qwen | minor | 171 | 83.7 | 74.2 | 17.0 |
| qwen | valid | 740 | 90.6 | 84.7 | 10.1 |

## AUC by Translator

| Candidate translator | Metric | Major vs non-major | Major vs valid | Error vs valid | Major vs minor |
|---|---|---:|---:|---:|---:|
| deepseek | gemba_mean_risk | 0.854 | 0.864 | 0.794 | 0.676 |
| deepseek | gemba_min_score_risk | 0.862 | 0.871 | 0.770 | 0.709 |
| deepseek | gemba_score_range | 0.841 | 0.849 | 0.733 | 0.709 |
| grok | gemba_mean_risk | 0.866 | 0.884 | 0.792 | 0.729 |
| grok | gemba_min_score_risk | 0.855 | 0.872 | 0.773 | 0.734 |
| grok | gemba_score_range | 0.792 | 0.810 | 0.719 | 0.663 |
| qwen | gemba_mean_risk | 0.910 | 0.936 | 0.829 | 0.797 |
| qwen | gemba_min_score_risk | 0.870 | 0.894 | 0.770 | 0.768 |
| qwen | gemba_score_range | 0.829 | 0.848 | 0.704 | 0.745 |

## Within-Translator Review Budgets

Here each translator gets its own top 5%, 10%, or 20% review budget.

| Candidate translator | Budget | Selected | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| deepseek | 5% | 50 | 38.7% | 20.0% | 26.7% | 24.0% | 46.0% |
| deepseek | 10% | 99 | 64.5% | 38.2% | 47.7% | 20.2% | 41.4% |
| deepseek | 20% | 198 | 80.6% | 54.5% | 64.0% | 12.6% | 27.8% |
| grok | 5% | 50 | 45.6% | 13.5% | 24.4% | 52.0% | 82.0% |
| grok | 10% | 99 | 59.6% | 21.6% | 34.5% | 34.3% | 58.6% |
| grok | 20% | 197 | 71.9% | 47.7% | 56.0% | 20.8% | 47.7% |
| qwen | 5% | 52 | 34.5% | 4.1% | 16.6% | 78.8% | 92.3% |
| qwen | 10% | 103 | 53.8% | 14.6% | 30.7% | 62.1% | 86.4% |
| qwen | 20% | 206 | 78.2% | 35.1% | 52.8% | 45.1% | 74.3% |

## Global Review Budgets

Here a single global GEMBA ranking is used across all translator models; rows show what happens to each translator inside that global review set.

| Candidate translator | Global budget | Selected from model | Major recall | Any-error recall | Major precision | Any-error precision |
|---|---:|---:|---:|---:|---:|---:|
| deepseek | 5% | 20 | 22.6% | 12.8% | 35.0% | 55.0% |
| deepseek | 10% | 77 | 58.1% | 39.5% | 23.4% | 44.2% |
| deepseek | 20% | 179 | 77.4% | 60.5% | 13.4% | 29.1% |
| grok | 5% | 49 | 45.6% | 24.4% | 53.1% | 83.7% |
| grok | 10% | 85 | 56.1% | 31.5% | 37.6% | 62.4% |
| grok | 20% | 164 | 66.7% | 47.6% | 23.2% | 48.8% |
| qwen | 5% | 81 | 47.9% | 25.5% | 70.4% | 91.4% |
| qwen | 10% | 138 | 64.7% | 38.3% | 55.8% | 80.4% |
| qwen | 20% | 257 | 85.7% | 60.7% | 39.7% | 68.5% |

## Single-Low-Score Thresholds

| Candidate translator | Rule | Selected | Major recall | Any-error recall | Major precision | Any-error precision |
|---|---|---:|---:|---:|---:|---:|
| deepseek | any score <= 50 | 34 (3.4%) | 29.0% | 17.4% | 26.5% | 44.1% |
| deepseek | any score <= 60 | 45 (4.6%) | 41.9% | 25.6% | 28.9% | 48.9% |
| deepseek | any score <= 70 | 113 (11.4%) | 74.2% | 51.2% | 20.4% | 38.9% |
| deepseek | any score <= 80 | 136 (13.8%) | 77.4% | 55.8% | 17.6% | 35.3% |
| grok | any score <= 50 | 69 (7.0%) | 49.1% | 26.8% | 40.6% | 65.2% |
| grok | any score <= 60 | 85 (8.6%) | 52.6% | 29.8% | 35.3% | 58.8% |
| grok | any score <= 70 | 95 (9.7%) | 57.9% | 33.9% | 34.7% | 60.0% |
| grok | any score <= 80 | 126 (12.8%) | 64.9% | 38.7% | 29.4% | 51.6% |
| qwen | any score <= 50 | 90 (8.7%) | 48.7% | 26.9% | 64.4% | 86.7% |
| qwen | any score <= 60 | 105 (10.2%) | 54.6% | 31.0% | 61.9% | 85.7% |
| qwen | any score <= 70 | 179 (17.4%) | 73.1% | 46.9% | 48.6% | 76.0% |
| qwen | any score <= 80 | 201 (19.5%) | 78.2% | 50.7% | 46.3% | 73.1% |

## Interpretation

- GEMBA separates major errors from valid translations strongly for all three candidate translators.
- The score scale and recall/precision curve should be read separately by translator, because scorer panels can use the 0-100 scale differently.
- Within-translator budgets show whether the detector works for each model family under equal review effort.
- Global budgets show how a single shared triage queue allocates review effort across translator models.
- DeepSeek has the smallest number of major-error positives, so its percentages are less stable.
