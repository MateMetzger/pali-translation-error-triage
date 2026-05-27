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
| deepseek | major | 31 | 68.8 | 53.8 | 28.5 |
| deepseek | minor | 55 | 86.5 | 76.2 | 18.9 |
| deepseek | valid | 901 | 95.4 | 90.2 | 9.4 |
| grok | major | 57 | 69.1 | 57.5 | 21.4 |
| grok | minor | 111 | 86.9 | 77.6 | 17.1 |
| grok | valid | 815 | 95.1 | 89.7 | 9.5 |
| qwen | major | 119 | 69.6 | 57.1 | 23.0 |
| qwen | minor | 171 | 87.2 | 78.8 | 15.5 |
| qwen | valid | 740 | 95.2 | 89.9 | 9.5 |

## AUC by Translator

| Candidate translator | Metric | Major vs non-major | Major vs valid | Error vs valid | Major vs minor |
|---|---|---:|---:|---:|---:|
| deepseek | gemba_mean_risk | 0.981 | 0.988 | 0.925 | 0.865 |
| deepseek | gemba_min_score_risk | 0.958 | 0.967 | 0.896 | 0.822 |
| deepseek | gemba_score_range | 0.841 | 0.852 | 0.813 | 0.661 |
| grok | gemba_mean_risk | 0.968 | 0.985 | 0.893 | 0.850 |
| grok | gemba_min_score_risk | 0.944 | 0.962 | 0.857 | 0.813 |
| grok | gemba_score_range | 0.775 | 0.799 | 0.760 | 0.606 |
| qwen | gemba_mean_risk | 0.963 | 0.984 | 0.913 | 0.871 |
| qwen | gemba_min_score_risk | 0.942 | 0.965 | 0.878 | 0.841 |
| qwen | gemba_score_range | 0.813 | 0.843 | 0.770 | 0.686 |

## Within-Translator Review Budgets

Here each translator gets its own top 5%, 10%, or 20% review budget.

| Candidate translator | Budget | Selected | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| deepseek | 5% | 50 | 80.6% | 27.3% | 46.5% | 50.0% | 80.0% |
| deepseek | 10% | 99 | 93.5% | 43.6% | 61.6% | 29.3% | 53.5% |
| deepseek | 20% | 198 | 100.0% | 69.1% | 80.2% | 15.7% | 34.8% |
| grok | 5% | 50 | 63.2% | 12.6% | 29.8% | 72.0% | 100.0% |
| grok | 10% | 99 | 82.5% | 31.5% | 48.8% | 47.5% | 82.8% |
| grok | 20% | 197 | 96.5% | 56.8% | 70.2% | 27.9% | 59.9% |
| qwen | 5% | 52 | 42.9% | 0.6% | 17.9% | 98.1% | 100.0% |
| qwen | 10% | 103 | 66.4% | 12.3% | 34.5% | 76.7% | 97.1% |
| qwen | 20% | 206 | 89.1% | 42.7% | 61.7% | 51.5% | 86.9% |

## Global Review Budgets

Here a single global GEMBA ranking is used across all translator models; rows show what happens to each translator inside that global review set.

| Candidate translator | Global budget | Selected from model | Major recall | Any-error recall | Major precision | Any-error precision |
|---|---:|---:|---:|---:|---:|---:|
| deepseek | 5% | 23 | 64.5% | 25.6% | 87.0% | 95.7% |
| deepseek | 10% | 51 | 80.6% | 47.7% | 49.0% | 80.4% |
| deepseek | 20% | 137 | 96.8% | 70.9% | 21.9% | 44.5% |
| grok | 5% | 42 | 54.4% | 25.0% | 73.8% | 100.0% |
| grok | 10% | 93 | 78.9% | 45.8% | 48.4% | 82.8% |
| grok | 20% | 195 | 96.5% | 70.2% | 28.2% | 60.5% |
| qwen | 5% | 85 | 60.5% | 29.0% | 84.7% | 98.8% |
| qwen | 10% | 156 | 83.2% | 49.7% | 63.5% | 92.3% |
| qwen | 20% | 268 | 93.3% | 73.1% | 41.4% | 79.1% |

## Single-Low-Score Thresholds

| Candidate translator | Rule | Selected | Major recall | Any-error recall | Major precision | Any-error precision |
|---|---|---:|---:|---:|---:|---:|
| deepseek | any score <= 50 | 21 (2.1%) | 54.8% | 22.1% | 81.0% | 90.5% |
| deepseek | any score <= 60 | 26 (2.6%) | 61.3% | 26.7% | 73.1% | 88.5% |
| deepseek | any score <= 70 | 37 (3.7%) | 71.0% | 37.2% | 59.5% | 86.5% |
| deepseek | any score <= 80 | 133 (13.5%) | 87.1% | 61.6% | 20.3% | 39.8% |
| grok | any score <= 50 | 18 (1.8%) | 24.6% | 10.7% | 77.8% | 100.0% |
| grok | any score <= 60 | 38 (3.9%) | 47.4% | 22.6% | 71.1% | 100.0% |
| grok | any score <= 70 | 55 (5.6%) | 63.2% | 30.4% | 65.5% | 92.7% |
| grok | any score <= 80 | 183 (18.6%) | 89.5% | 60.1% | 27.9% | 55.2% |
| qwen | any score <= 50 | 51 (5.0%) | 39.5% | 16.9% | 92.2% | 96.1% |
| qwen | any score <= 60 | 72 (7.0%) | 52.9% | 24.1% | 87.5% | 97.2% |
| qwen | any score <= 70 | 98 (9.5%) | 64.7% | 33.1% | 78.6% | 98.0% |
| qwen | any score <= 80 | 239 (23.2%) | 90.8% | 64.1% | 45.2% | 77.8% |

## Interpretation

- GEMBA separates major errors from valid translations strongly for all three candidate translators.
- The score scale and recall/precision curve should be read separately by translator, because scorer panels can use the 0-100 scale differently.
- Within-translator budgets show whether the detector works for each model family under equal review effort.
- Global budgets show how a single shared triage queue allocates review effort across translator models.
- DeepSeek has the smallest number of major-error positives, so its percentages are less stable.
