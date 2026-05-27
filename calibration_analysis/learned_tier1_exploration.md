# Learned Tier 1 Exploration

This explores learned Tier 1 major-error ranking models. Cross-validation is grouped by passage id, so the same Pali passage cannot appear in both train and test folds.

## Grouped-CV Results At 20% Review Budget

| Scorer | Major recall | Minor recall | Any-error recall | Major precision | AUC |
|---|---:|---:|---:|---:|---:|
| random_forest_shallow | 59.5% +/- 18.3% | 32.0% | 37.7% | 8.4% | 0.843 |
| logistic_l2_balanced | 56.8% +/- 19.9% | 45.4% | 47.1% | 7.9% | 0.856 |
| hist_gradient_boosting | 56.1% +/- 19.8% | 40.2% | 42.5% | 7.8% | 0.854 |
| logistic_l1_balanced | 55.0% +/- 19.0% | 45.0% | 46.3% | 7.7% | 0.857 |

## Apparent Fixed-Score Baselines

| Scorer | Budget | Major recall | Minor recall | Any-error recall | Major precision |
|---|---:|---:|---:|---:|---:|
| original_equal_composite | 1% | 9.5% | 2.4% | 4.1% | 28.0% |
| original_equal_composite | 5% | 32.2% | 7.2% | 13.2% | 18.9% |
| original_equal_composite | 10% | 35.0% | 15.1% | 19.9% | 10.2% |
| original_equal_composite | 20% | 39.8% | 27.4% | 30.4% | 5.8% |
| refined_simple_0_7_novelty_0_3_peer | 1% | 8.9% | 3.2% | 4.6% | 26.2% |
| refined_simple_0_7_novelty_0_3_peer | 5% | 29.1% | 15.3% | 18.7% | 17.1% |
| refined_simple_0_7_novelty_0_3_peer | 10% | 40.0% | 26.7% | 29.9% | 11.7% |
| refined_simple_0_7_novelty_0_3_peer | 20% | 60.6% | 31.3% | 38.4% | 8.9% |
| source_novelty_only | 1% | 8.3% | 2.5% | 3.9% | 24.4% |
| source_novelty_only | 5% | 21.0% | 14.0% | 15.7% | 12.3% |
| source_novelty_only | 10% | 31.0% | 22.7% | 24.7% | 9.1% |
| source_novelty_only | 20% | 48.7% | 35.9% | 39.0% | 7.1% |
| peer_centroid_only | 1% | 10.0% | 1.4% | 3.5% | 29.2% |
| peer_centroid_only | 5% | 20.2% | 6.8% | 10.0% | 11.9% |
| peer_centroid_only | 10% | 27.3% | 15.9% | 18.6% | 8.0% |
| peer_centroid_only | 20% | 40.9% | 28.4% | 31.4% | 6.0% |

## Interpretation

- Learned models are viable, but the cross-validated results do not yet justify replacing the simple novelty-heavy Tier 1 score.
- Logistic regression is the most defensible learned baseline because it is stable and interpretable with only 207 major-error labels.
- Tree models should be treated as exploratory; they can model interactions, but the current label count is small.
- The best next step is to use learned models as comparison baselines, not as the primary detector, unless they show a clear held-out improvement after Tier 2 features are added.
