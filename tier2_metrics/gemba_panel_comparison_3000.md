# Strong GEMBA vs Peer GEMBA Panel Comparison

Strong panel: GPT-5.5, Gemini 3.1 Pro, Claude Sonnet 4.6. Peer panel: DeepSeek, Qwen, Grok, and Kimi, with self-scoring excluded.

## AUC Comparison

| Metric | Strong major AUC | Peer major AUC | Strong error-vs-valid AUC | Peer error-vs-valid AUC |
|---|---:|---:|---:|---:|
| gemba_mean_risk | 0.970 | 0.885 | 0.910 | 0.799 |
| gemba_min_score_risk | 0.948 | 0.864 | 0.875 | 0.763 |
| gemba_score_range | 0.810 | 0.819 | 0.774 | 0.708 |

## GEMBA Mean-Risk Budget Curves

| Budget | Panel | Major recall | Major precision | Any-error recall | Any-error precision |
|---|---|---:|---:|---:|---:|
| 1.0% | strong | 13.5% | 93.3% | 5.5% | 100.0% |
| 1.0% | peer | 11.1% | 76.7% | 5.3% | 96.7% |
| 5.0% | strong | 59.4% | 82.0% | 27.2% | 98.7% |
| 5.0% | peer | 43.5% | 60.0% | 23.2% | 84.0% |
| 10.0% | strong | 81.6% | 56.3% | 48.2% | 87.3% |
| 10.0% | peer | 61.4% | 42.3% | 36.4% | 66.0% |
| 20.0% | strong | 94.7% | 32.7% | 71.9% | 65.2% |
| 20.0% | peer | 79.2% | 27.3% | 56.6% | 51.3% |

## Overlap at the Same Budget

| Budget | Strong major | Peer major | Major overlap | Peer-unique major | Strong-unique major | Union major recall |
|---|---:|---:|---:|---:|---:|---:|
| 5.0% | 123 | 90 | 78 | 12 | 45 | 65.2% |
| 10.0% | 169 | 127 | 122 | 5 | 47 | 84.1% |
| 20.0% | 196 | 164 | 162 | 2 | 34 | 95.7% |

## Single-Low-Score Thresholds

| Rule | Panel | Selected | Major recall | Major precision | Any-error precision |
|---|---|---:|---:|---:|---:|
| any score <= 50 | strong | 90 | 37.7% | 86.7% | 95.6% |
| any score <= 50 | peer | 193 | 45.9% | 49.2% | 71.5% |
| any score <= 60 | strong | 136 | 52.7% | 80.1% | 96.3% |
| any score <= 60 | peer | 235 | 52.2% | 46.0% | 68.9% |
| any score <= 70 | strong | 190 | 65.2% | 71.1% | 94.2% |
| any score <= 70 | peer | 387 | 69.1% | 37.0% | 61.2% |
| any score <= 80 | strong | 555 | 89.9% | 33.5% | 61.3% |
| any score <= 80 | peer | 463 | 74.4% | 33.3% | 56.2% |

## Per-Translator GEMBA Mean-Risk AUC

| Candidate translator | Major n | Strong major AUC | Peer major AUC | Strong error-vs-valid AUC | Peer error-vs-valid AUC |
|---|---:|---:|---:|---:|---:|
| deepseek | 31 | 0.981 | 0.854 | 0.925 | 0.794 |
| grok | 57 | 0.968 | 0.866 | 0.893 | 0.792 |
| qwen | 119 | 0.963 | 0.910 | 0.913 | 0.829 |

## Interpretation

- The concern is partly valid: the strong GPT/Gemini/Claude panel is substantially better than the peer panel.
- The concern is not fully valid: peer-GEMBA still clearly beats cheap Tier 1 and backtranslation, so the GEMBA prompt/score carries real no-reference signal.
- Peer-GEMBA catches mostly the same major errors as the strong panel. It adds only a few unique major errors at equal review budgets, especially at 10-20%.
- Judge strength matters. GEMBA should be framed as judge-dependent, not as model-independent magic.
- The most defensible system is a cascade: cheap Tier 1 for triage, then strong GEMBA where budget allows. Peer-GEMBA can be reported as a sensitivity analysis showing that weaker judges retain useful but degraded signal.
