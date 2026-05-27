# Author Anchor Analysis

The 500-item author anchor is diagnostically enriched around GEMBA behavior; percentages should not be read as corpus prevalence.

## Author Labels

| Label | Count |
|---|---:|
| VALID | 310 |
| MINOR | 99 |
| MAJOR | 91 |

## LLM Panel vs Author

- Three-class exact agreement: 72.4%
- Three-class Cohen's kappa: 0.559
- Binary ERROR recall/precision: 97.4% / 64.5%
- MAJOR recall/precision: 93.4% / 72.6%

| Author \ Panel | VALID | MINOR | MAJOR |
|---|---:|---:|---:|
| VALID | 208 | 96 | 6 |
| MINOR | 4 | 69 | 26 |
| MAJOR | 1 | 5 | 85 |

## Individual Judges vs Author

| Judge | Exact | Kappa | ERROR recall | ERROR precision | MAJOR recall | MAJOR precision |
|---|---:|---:|---:|---:|---:|---:|
| openai/gpt-5.5 | 73.0% | 0.569 | 98.9% | 65.3% | 94.5% | 69.9% |
| google/gemini-3.1-pro-preview | 71.0% | 0.525 | 93.2% | 66.0% | 94.5% | 65.2% |
| anthropic/claude-sonnet-4.6 | 72.6% | 0.530 | 87.4% | 70.3% | 81.3% | 65.5% |

## GEMBA vs Author AUC

| Metric | Major vs non-major | Major vs valid | Error vs valid |
|---|---:|---:|---:|
| strong_gemba_mean_risk | 0.924 | 0.966 | 0.931 |
| strong_gemba_min_score_risk | 0.904 | 0.951 | 0.907 |
| strong_gemba_score_range | 0.755 | 0.819 | 0.805 |
| peer_gemba_mean_risk | 0.789 | 0.833 | 0.772 |
| peer_gemba_min_score_risk | 0.747 | 0.774 | 0.709 |
| peer_gemba_score_range | 0.674 | 0.702 | 0.649 |

## GEMBA Mean-Risk Budget Curves

| Metric | Budget | Major recall | Major precision | Error recall | Error precision |
|---|---:|---:|---:|---:|---:|
| strong_gemba_mean_risk | 5% | 24.2% | 88.0% | 13.2% | 100.0% |
| strong_gemba_mean_risk | 10% | 47.3% | 86.0% | 25.3% | 96.0% |
| strong_gemba_mean_risk | 20% | 73.6% | 67.0% | 51.1% | 97.0% |
| peer_gemba_mean_risk | 5% | 18.7% | 68.0% | 13.2% | 100.0% |
| peer_gemba_mean_risk | 10% | 36.3% | 66.0% | 25.3% | 96.0% |
| peer_gemba_mean_risk | 20% | 56.0% | 51.0% | 44.7% | 85.0% |

## Single-Low-Score Thresholds

| Panel | Rule | Selected | Major recall | Major precision | Error recall | Error precision |
|---|---|---:|---:|---:|---:|---:|
| strong | any score <= 50 | 81 (16.2%) | 62.6% | 70.4% | 38.9% | 91.4% |
| strong | any score <= 60 | 111 (22.2%) | 75.8% | 62.2% | 52.6% | 90.1% |
| strong | any score <= 70 | 141 (28.2%) | 80.2% | 51.8% | 65.3% | 87.9% |
| strong | any score <= 80 | 192 (38.4%) | 91.2% | 43.2% | 78.9% | 78.1% |
| peer | any score <= 50 | 140 (28.0%) | 58.2% | 37.9% | 48.4% | 65.7% |
| peer | any score <= 60 | 160 (32.0%) | 64.8% | 36.9% | 53.2% | 63.1% |
| peer | any score <= 70 | 211 (42.2%) | 78.0% | 33.6% | 63.2% | 56.9% |
| peer | any score <= 80 | 226 (45.2%) | 79.1% | 31.9% | 66.8% | 56.2% |

## Interpretation

- The LLM panel is strongly anchored for high-sensitivity triage: it misses very few author-labeled errors or major errors.
- The panel is conservative and overcalls errors, especially minor errors: many panel-minor items are author-valid.
- Panel-major is much more reliable than panel-minor: most panel-major items are at least author-confirmed errors.
- Strong GEMBA remains highly predictive against author labels, although weaker than against LLM-panel labels.
- Peer GEMBA remains useful but is much weaker against author labels, supporting the judge-dependence conclusion.
