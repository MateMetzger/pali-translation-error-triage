# Calibration Analysis

Created: 2026-05-26T11:51:11.536575

## Headline

The LLM panel labeled 207 / 3000 items as major errors (6.9%, 95% Wilson 6.0%-7.9%). Total errors were 544 / 3000 (18.1%).

## Error Rate By Risk Stratum

| Stratum | n | Major % (95% CI) | Minor % (95% CI) | Any error % (95% CI) |
|---|---:|---:|---:|---:|
| very_high | 500 | 28.0% (24.2%-32.1%) | 21.6% (18.2%-25.4%) | 49.6% (45.2%-54.0%) |
| high | 500 | 4.6% (3.1%-6.8%) | 12.2% (9.6%-15.4%) | 16.8% (13.8%-20.3%) |
| upper_mid_20_40 | 500 | 3.4% (2.1%-5.4%) | 9.0% (6.8%-11.8%) | 12.4% (9.8%-15.6%) |
| medium | 500 | 1.4% (0.7%-2.9%) | 9.2% (7.0%-12.1%) | 10.6% (8.2%-13.6%) |
| lower_mid_60_80 | 500 | 2.2% (1.2%-3.9%) | 7.2% (5.2%-9.8%) | 9.4% (7.1%-12.3%) |
| low | 500 | 1.8% (0.9%-3.4%) | 8.2% (6.1%-10.9%) | 10.0% (7.7%-12.9%) |

## Stratified Full-Corpus Prevalence Estimate

These estimates weight each labeled risk stratum by its actual size in the 46,479-instance full corpus. The top-500 stratum is fully labeled; the other strata are sampled.

| Label | Estimated count | Estimated % (approx. 95% CI) |
|---|---:|---:|
| major | 1362.6 | 2.9% (2.3%-3.5%) |
| minor | 4304.5 | 9.3% (8.2%-10.3%) |
| error | 5667.1 | 12.2% (11.0%-13.4%) |

## Stratum-Boundary Review Estimates

These estimates use the six-stratum design and therefore apply most cleanly at broad risk-boundary budgets. Narrow budgets such as 5% and 10% still require finer sampling inside the 1-20% high-risk region for equally clean extrapolation.

| Budget region | Reviewed | Major recall | Major precision | Error recall | Error precision |
|---|---:|---:|---:|---:|---:|
| top_20_percent | 9296 (20.0%) | 40.0% | 5.9% | 30.5% | 18.6% |
| top_40_percent | 18592 (40.0%) | 63.2% | 4.6% | 50.8% | 15.5% |
| top_60_percent | 27888 (60.0%) | 72.7% | 3.6% | 68.2% | 13.9% |
| top_80_percent | 37184 (80.0%) | 87.7% | 3.2% | 83.6% | 12.7% |
| top_100_percent | 46479 (100.0%) | 100.0% | 2.9% | 100.0% | 12.2% |

## Labeled-Sample Review Budget Curves

These curves compare ranking metrics inside the 3,000-item labeled calibration sample. They are useful for comparing metrics, but they are not full-corpus prevalence estimates.

| Metric | Budget | Reviewed | Major recall | Major precision (95% CI) | Error recall | Error precision (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| preliminary_risk_score | 1% | 30 | 7.2% | 50.0% (33.2%-66.8%) | 3.5% | 63.3% (45.5%-78.1%) |
| preliminary_risk_score | 5% | 150 | 28.5% | 39.3% (31.9%-47.3%) | 16.0% | 58.0% (50.0%-65.6%) |
| preliminary_risk_score | 10% | 300 | 44.0% | 30.3% (25.4%-35.8%) | 26.7% | 48.3% (42.7%-54.0%) |
| preliminary_risk_score | 20% | 600 | 72.9% | 25.2% (21.9%-28.8%) | 50.0% | 45.3% (41.4%-49.3%) |
| preliminary_risk_score | 30% | 900 | 77.8% | 17.9% (15.5%-20.5%) | 58.6% | 35.4% (32.4%-38.6%) |
| source_novelty_index | 1% | 30 | 5.8% | 40.0% (24.6%-57.7%) | 3.5% | 63.3% (45.5%-78.1%) |
| source_novelty_index | 5% | 150 | 22.7% | 31.3% (24.5%-39.1%) | 16.2% | 58.7% (50.7%-66.2%) |
| source_novelty_index | 10% | 300 | 37.7% | 26.0% (21.4%-31.2%) | 27.8% | 50.3% (44.7%-56.0%) |
| source_novelty_index | 20% | 600 | 62.8% | 21.7% (18.6%-25.1%) | 46.0% | 41.7% (37.8%-45.7%) |
| source_novelty_index | 30% | 900 | 70.5% | 16.2% (14.0%-18.8%) | 57.5% | 34.8% (31.7%-37.9%) |
| candidate_distance_to_peer_centroid | 1% | 30 | 6.8% | 46.7% (30.2%-63.9%) | 3.7% | 66.7% (48.8%-80.8%) |
| candidate_distance_to_peer_centroid | 5% | 150 | 28.0% | 38.7% (31.2%-46.7%) | 14.3% | 52.0% (44.1%-59.8%) |
| candidate_distance_to_peer_centroid | 10% | 300 | 47.3% | 32.7% (27.6%-38.2%) | 28.1% | 51.0% (45.4%-56.6%) |
| candidate_distance_to_peer_centroid | 20% | 600 | 71.0% | 24.5% (21.2%-28.1%) | 46.9% | 42.5% (38.6%-46.5%) |
| candidate_distance_to_peer_centroid | 30% | 900 | 77.3% | 17.8% (15.4%-20.4%) | 59.6% | 36.0% (32.9%-39.2%) |
| source_candidate_distance | 1% | 30 | 2.4% | 16.7% (7.3%-33.6%) | 1.5% | 26.7% (14.2%-44.4%) |
| source_candidate_distance | 5% | 150 | 13.5% | 18.7% (13.2%-25.7%) | 10.5% | 38.0% (30.6%-46.0%) |
| source_candidate_distance | 10% | 300 | 29.0% | 20.0% (15.9%-24.9%) | 22.2% | 40.3% (34.9%-46.0%) |
| source_candidate_distance | 20% | 600 | 66.2% | 22.8% (19.7%-26.4%) | 44.9% | 40.7% (36.8%-44.6%) |
| source_candidate_distance | 30% | 900 | 73.9% | 17.0% (14.7%-19.6%) | 54.2% | 32.8% (29.8%-35.9%) |

## Full-Corpus Top-Rank Estimates

These use the actual full-corpus preliminary risk rank. The 1% budget is fully labeled because the top 500 tail was exhaustively adjudicated. Larger budgets are labeled-subset estimates only unless they align with the broad stratum-boundary estimates above.

| Budget | Full top-n | Labeled n | Coverage | Major precision (95% CI) | Error precision (95% CI) | Note |
|---:|---:|---:|---:|---:|---:|---|
| 1% | 465 | 465 | 100.0% | 28.4% (24.5%-32.6%) | 50.3% (45.8%-54.8%) | Exact for the labeled top-ranked budget. |
| 5% | 2324 | 573 | 24.7% | 26.5% (23.1%-30.3%) | 46.8% (42.7%-50.9%) | Observed precision among labeled items inside this full-corpus top-risk budget; not full-corpus recall. |
| 10% | 4648 | 684 | 14.7% | 22.7% (19.7%-25.9%) | 42.0% (38.3%-45.7%) | Observed precision among labeled items inside this full-corpus top-risk budget; not full-corpus recall. |
| 20% | 9296 | 1000 | 10.8% | 16.3% (14.1%-18.7%) | 33.2% (30.4%-36.2%) | Observed precision among labeled items inside this full-corpus top-risk budget; not full-corpus recall. |
| 30% | 13944 | 1253 | 9.0% | 14.0% (12.2%-16.0%) | 29.4% (27.0%-32.0%) | Observed precision among labeled items inside this full-corpus top-risk budget; not full-corpus recall. |

## AUC Summary

| Metric | Major vs non-major | Error vs valid | Major vs valid | Major vs minor |
|---|---:|---:|---:|---:|
| preliminary_risk_score | 0.814 | 0.713 | 0.828 | 0.715 |
| source_novelty_index | 0.758 | 0.703 | 0.775 | 0.638 |
| candidate_distance_to_peer_centroid | 0.826 | 0.725 | 0.839 | 0.732 |
| source_candidate_distance | 0.771 | 0.662 | 0.784 | 0.679 |
| normalized_peer_centroid_drift | 0.750 | 0.681 | 0.764 | 0.654 |
| sujato_candidate_distance | 0.806 | 0.691 | 0.818 | 0.718 |

## Interpretation Notes

- The 3,000-item calibration set is deliberately stratified by risk and should not be used as a raw unweighted corpus prevalence estimate.
- Because all six broad risk regions are now represented, stratified weighting can estimate full-corpus prevalence and broad-boundary recall.
- The very-high-risk top 500 are exhaustively labeled, so the 1% full-corpus top-risk budget can be reported directly.
- Fine-grained review budgets inside the 1-20% high-risk region, especially 5% and 10%, remain less clean than the 1%, 20%, 40%, 60%, and 80% boundaries unless the high-risk region is sampled more finely.
- The labeled-sample curves are appropriate for comparing risk metrics and choosing which score to calibrate next.
