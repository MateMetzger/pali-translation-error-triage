# Backtranslation Metrics: 3,000 Calibration Items

These are local lexical metrics computed from GPT-5.5 English-to-Pali backtranslations.

## AUC Summary

| Metric | Major vs non-major | Error vs valid | Major vs valid | Major vs minor |
|---|---:|---:|---:|---:|
| bt_chrf_plus_tier1 | 0.832 | 0.753 | 0.849 | 0.711 |
| bt_char5_plus_tier1 | 0.830 | 0.751 | 0.846 | 0.710 |
| bt_content_jaccard_plus_tier1 | 0.826 | 0.752 | 0.843 | 0.703 |
| bt_chrf_risk | 0.824 | 0.745 | 0.840 | 0.701 |
| refined_tier1_score | 0.820 | 0.739 | 0.836 | 0.704 |
| bt_char5_weighted_jaccard_risk | 0.818 | 0.740 | 0.835 | 0.699 |
| bt_content_weighted_jaccard_risk | 0.802 | 0.734 | 0.819 | 0.673 |
| bt_content_recall_df10_risk | 0.679 | 0.624 | 0.685 | 0.635 |
| bt_char5_recall_df10_risk | 0.658 | 0.599 | 0.661 | 0.632 |
| bt_content_recall_df3_risk | 0.592 | 0.537 | 0.591 | 0.603 |
| bt_char5_recall_df3_risk | 0.555 | 0.510 | 0.552 | 0.579 |

## Labeled-Sample Budget Curves

| Metric | Budget | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision |
|---|---:|---:|---:|---:|---:|---:|
| refined_tier1_score | 5% | 30.4% | 11.0% | 18.4% | 42.0% | 66.7% |
| refined_tier1_score | 10% | 47.3% | 20.2% | 30.5% | 32.7% | 55.3% |
| refined_tier1_score | 20% | 71.0% | 39.8% | 51.7% | 24.5% | 46.8% |
| bt_char5_weighted_jaccard_risk | 5% | 28.5% | 9.2% | 16.5% | 39.3% | 60.0% |
| bt_char5_weighted_jaccard_risk | 10% | 42.0% | 20.8% | 28.9% | 29.0% | 52.3% |
| bt_char5_weighted_jaccard_risk | 20% | 68.6% | 34.4% | 47.4% | 23.7% | 43.0% |
| bt_chrf_risk | 5% | 28.0% | 10.4% | 17.1% | 38.7% | 62.0% |
| bt_chrf_risk | 10% | 46.4% | 20.2% | 30.1% | 32.0% | 54.7% |
| bt_chrf_risk | 20% | 67.1% | 34.1% | 46.7% | 23.2% | 42.3% |
| bt_content_weighted_jaccard_risk | 5% | 24.2% | 10.1% | 15.4% | 33.3% | 56.0% |
| bt_content_weighted_jaccard_risk | 10% | 44.9% | 19.9% | 29.4% | 31.0% | 53.3% |
| bt_content_weighted_jaccard_risk | 20% | 60.4% | 34.1% | 44.1% | 20.8% | 40.0% |
| bt_char5_recall_df10_risk | 5% | 23.2% | 8.9% | 14.3% | 32.0% | 52.0% |
| bt_char5_recall_df10_risk | 10% | 28.0% | 12.5% | 18.4% | 19.3% | 33.3% |
| bt_char5_recall_df10_risk | 20% | 30.9% | 19.0% | 23.5% | 10.7% | 21.3% |
| bt_content_recall_df10_risk | 5% | 25.1% | 7.1% | 14.0% | 34.7% | 50.7% |
| bt_content_recall_df10_risk | 10% | 37.2% | 14.5% | 23.2% | 25.7% | 42.0% |
| bt_content_recall_df10_risk | 20% | 39.6% | 21.1% | 28.1% | 13.7% | 25.5% |
| bt_char5_recall_df3_risk | 5% | 25.6% | 7.7% | 14.5% | 35.3% | 52.7% |
| bt_char5_recall_df3_risk | 10% | 44.9% | 18.4% | 28.5% | 31.0% | 51.7% |
| bt_char5_recall_df3_risk | 20% | 51.7% | 26.7% | 36.2% | 17.8% | 32.8% |
| bt_content_recall_df3_risk | 5% | 26.1% | 7.4% | 14.5% | 36.0% | 52.7% |
| bt_content_recall_df3_risk | 10% | 46.4% | 16.3% | 27.8% | 32.0% | 50.3% |
| bt_content_recall_df3_risk | 20% | 52.7% | 25.8% | 36.0% | 18.2% | 32.7% |
| bt_char5_plus_tier1 | 5% | 30.0% | 10.7% | 18.0% | 41.3% | 65.3% |
| bt_char5_plus_tier1 | 10% | 50.7% | 19.6% | 31.4% | 35.0% | 57.0% |
| bt_char5_plus_tier1 | 20% | 71.5% | 39.8% | 51.8% | 24.7% | 47.0% |
| bt_chrf_plus_tier1 | 5% | 32.9% | 10.1% | 18.8% | 45.3% | 68.0% |
| bt_chrf_plus_tier1 | 10% | 50.7% | 19.9% | 31.6% | 35.0% | 57.3% |
| bt_chrf_plus_tier1 | 20% | 72.5% | 39.8% | 52.2% | 25.0% | 47.3% |
| bt_content_jaccard_plus_tier1 | 5% | 30.9% | 10.1% | 18.0% | 42.7% | 65.3% |
| bt_content_jaccard_plus_tier1 | 10% | 50.2% | 20.8% | 32.0% | 34.7% | 58.0% |
| bt_content_jaccard_plus_tier1 | 20% | 70.5% | 40.1% | 51.7% | 24.3% | 46.8% |

## Overlap With Refined Tier 1 At 20%

| Metric | Tier 1 major | Metric major | Overlap | Metric-unique | Union major recall |
|---|---:|---:|---:|---:|---:|
| bt_char5_weighted_jaccard_risk | 147 | 142 | 132 | 10 | 75.8% |
| bt_chrf_risk | 147 | 139 | 128 | 11 | 76.3% |
| bt_content_weighted_jaccard_risk | 147 | 125 | 115 | 10 | 75.8% |
| bt_char5_plus_tier1 | 147 | 148 | 145 | 3 | 72.5% |
| bt_chrf_plus_tier1 | 147 | 150 | 144 | 6 | 73.9% |
| bt_content_jaccard_plus_tier1 | 147 | 146 | 143 | 3 | 72.5% |

## Initial Interpretation

- Backtranslation lexical risks should be judged both by standalone ranking and by whether they catch major errors missed by refined Tier 1.
- If a backtranslation metric has moderate standalone recall but many unique caught major errors, it is valuable for a Tier 2 cascade.
