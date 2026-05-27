# GEMBA and Source Novelty Interaction

## Correlation

| Feature | Correlation with source novelty |
|---|---:|
| gemba_mean_risk | 0.408 |
| gemba_min_risk | 0.420 |
| gemba_score_range | 0.374 |
| gemba_score_std | 0.368 |
| gemba_mean_score | -0.408 |
| gemba_min_score | -0.420 |

## AUC

| Metric | Major vs non-major | Major vs valid | Error vs valid |
|---|---:|---:|---:|
| gemba_mean_risk | 0.970 | 0.985 | 0.910 |
| gemba_mean_09_novelty_01 | 0.968 | 0.983 | 0.905 |
| gemba_mean_07_novelty_03 | 0.954 | 0.970 | 0.879 |
| gemba_min_risk | 0.948 | 0.964 | 0.875 |
| gemba_mean_plus_novelty_equal | 0.926 | 0.942 | 0.839 |
| gemba_min_plus_novelty_equal | 0.916 | 0.933 | 0.830 |
| gemba_score_range | 0.810 | 0.831 | 0.774 |
| source_novelty_index | 0.758 | 0.775 | 0.703 |

## GEMBA AUC Within Novelty Bands

| Band | n | Major n | GEMBA mean risk AUC | GEMBA min risk AUC | Score range AUC | Source novelty AUC |
|---|---:|---:|---:|---:|---:|---:|
| low | 863 | 29 | 0.978 | 0.952 | 0.775 | 0.518 |
| middle | 852 | 16 | 0.949 | 0.934 | 0.831 | 0.534 |
| high | 1285 | 162 | 0.960 | 0.929 | 0.773 | 0.742 |

## Overlap Between GEMBA Mean Risk and Source Novelty

| Budget | GEMBA major | Novelty major | Overlap | Novelty-unique | GEMBA-unique | Union recall | Equal-combo major |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5% | 123 | 47 | 36 | 11 | 87 | 64.7% | 101 |
| 10% | 169 | 78 | 71 | 7 | 98 | 85.0% | 149 |
| 20% | 196 | 130 | 128 | 2 | 68 | 95.7% | 179 |

## GEMBA Miss Profile

| GEMBA budget | Missed major n | Missed novelty mean | Caught novelty mean | Missed high-novelty share | Caught high-novelty share |
|---|---:|---:|---:|---:|---:|
| 5% | 84 | 0.529 | 1.016 | 70.2% | 83.7% |
| 10% | 38 | 0.328 | 0.929 | 60.5% | 82.2% |
| 20% | 11 | 0.000 | 0.865 | 45.5% | 80.1% |

## Interpretation

- Source novelty correlates moderately with GEMBA risk and score wobble.
- GEMBA does not appear to fail specifically on high-novelty passages; it remains strong inside each novelty band.
- Adding source novelty to GEMBA worsens ranking relative to GEMBA mean risk alone.
- Source novelty catches few major errors missed by GEMBA at the same nominal budget, especially once GEMBA budget reaches 10-20%.
- Source novelty remains useful as a cheap upstream prior, but not as a strong correction to GEMBA once GEMBA has been computed.
