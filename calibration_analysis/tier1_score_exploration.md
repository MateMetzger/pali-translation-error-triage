# Tier 1 Score Exploration

This is exploratory. Apparent estimates use all labels; cross-validation is used only for the small weight search.

## Apparent Full-Corpus Estimates At 20% Review Budget

| Score | Major recall | Minor recall | Any-error recall | Major precision | Any-error precision | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Novelty + peer + 0.5 source rarity | 61.8% | 30.4% | 37.9% | 9.1% | 23.1% | 76.9% |
| CV-selected simple composite: 0.7 novelty + 0.3 peer | 60.6% | 31.3% | 38.4% | 8.9% | 23.4% | 76.6% |
| Novelty + peer + 0.5 char rarity | 54.9% | 30.1% | 36.1% | 8.0% | 22.0% | 78.0% |
| Novelty-heavy composite | 51.1% | 29.0% | 34.3% | 7.5% | 20.9% | 79.1% |
| Character 5-gram rarity only | 50.3% | 35.8% | 39.3% | 7.4% | 23.9% | 76.1% |
| Source novelty only | 48.7% | 35.9% | 39.0% | 7.1% | 23.8% | 76.2% |
| Novelty + peer equal | 48.4% | 30.8% | 35.0% | 7.1% | 21.3% | 78.7% |
| Refined source rarity only | 45.0% | 36.7% | 38.7% | 6.6% | 23.6% | 76.4% |
| Max(novelty, peer) | 43.2% | 30.1% | 33.3% | 6.3% | 20.3% | 79.7% |
| Peer-heavy composite | 42.0% | 29.8% | 32.8% | 6.2% | 20.0% | 80.0% |
| Peer-centroid distance only | 40.9% | 28.4% | 31.4% | 6.0% | 19.2% | 80.8% |
| Max(novelty, peer, source) | 40.7% | 26.8% | 30.1% | 6.0% | 18.4% | 81.6% |
| Normalized peer drift only | 40.0% | 28.3% | 31.1% | 5.9% | 19.0% | 81.0% |
| Original equal composite: novelty + peer + source-candidate | 39.8% | 27.4% | 30.4% | 5.8% | 18.5% | 81.5% |
| Novelty + peer + source equal | 39.8% | 27.4% | 30.4% | 5.8% | 18.5% | 81.5% |
| Source-candidate embedding distance only | 36.5% | 20.4% | 24.3% | 5.4% | 14.8% | 85.2% |
| Source/candidate length anomaly only | 25.9% | 18.4% | 20.2% | 3.8% | 12.3% | 87.7% |

## Fixed-Score Budget Curves For Leading Scores

| Score | Budget | Major recall | Minor recall | Any-error recall | Major precision |
|---|---:|---:|---:|---:|---:|
| Original equal composite: novelty + peer + source-candidate | 1% | 9.5% | 2.4% | 4.1% | 28.0% |
| Original equal composite: novelty + peer + source-candidate | 5% | 32.2% | 7.2% | 13.2% | 18.9% |
| Original equal composite: novelty + peer + source-candidate | 10% | 35.0% | 15.1% | 19.9% | 10.2% |
| Original equal composite: novelty + peer + source-candidate | 20% | 39.8% | 27.4% | 30.4% | 5.8% |
| Peer-centroid distance only | 1% | 10.0% | 1.4% | 3.5% | 29.2% |
| Peer-centroid distance only | 5% | 20.2% | 6.8% | 10.0% | 11.9% |
| Peer-centroid distance only | 10% | 27.3% | 15.9% | 18.6% | 8.0% |
| Peer-centroid distance only | 20% | 40.9% | 28.4% | 31.4% | 6.0% |
| Source novelty only | 1% | 8.3% | 2.5% | 3.9% | 24.4% |
| Source novelty only | 5% | 21.0% | 14.0% | 15.7% | 12.3% |
| Source novelty only | 10% | 31.0% | 22.7% | 24.7% | 9.1% |
| Source novelty only | 20% | 48.7% | 35.9% | 39.0% | 7.1% |
| Novelty + peer equal | 1% | 10.6% | 2.4% | 4.4% | 31.2% |
| Novelty + peer equal | 5% | 32.5% | 11.3% | 16.4% | 19.1% |
| Novelty + peer equal | 10% | 40.6% | 19.6% | 24.6% | 11.9% |
| Novelty + peer equal | 20% | 48.4% | 30.8% | 35.0% | 7.1% |
| Novelty-heavy composite | 1% | 10.0% | 2.6% | 4.4% | 29.3% |
| Novelty-heavy composite | 5% | 31.7% | 13.1% | 17.6% | 18.6% |
| Novelty-heavy composite | 10% | 41.0% | 20.2% | 25.2% | 12.0% |
| Novelty-heavy composite | 20% | 51.1% | 29.0% | 34.3% | 7.5% |
| CV-selected simple composite: 0.7 novelty + 0.3 peer | 1% | 8.9% | 3.2% | 4.6% | 26.2% |
| CV-selected simple composite: 0.7 novelty + 0.3 peer | 5% | 29.1% | 15.3% | 18.7% | 17.1% |
| CV-selected simple composite: 0.7 novelty + 0.3 peer | 10% | 40.0% | 26.7% | 29.9% | 11.7% |
| CV-selected simple composite: 0.7 novelty + 0.3 peer | 20% | 60.6% | 31.3% | 38.4% | 8.9% |
| Max(novelty, peer) | 1% | 10.5% | 1.3% | 3.5% | 30.8% |
| Max(novelty, peer) | 5% | 23.1% | 7.5% | 11.2% | 13.5% |
| Max(novelty, peer) | 10% | 34.0% | 16.7% | 20.9% | 10.0% |
| Max(novelty, peer) | 20% | 43.2% | 30.1% | 33.3% | 6.3% |

## Cross-Validated Weight Search

At a 20% review budget, fold-wise weight selection optimized major-error recall on training folds. Mean held-out major recall was 54.9%; mean held-out any-error recall was 38.1%; mean held-out major precision was 8.0%.

| Fold | Selected novelty | Selected peer | Selected source-candidate | Held-out major recall | Held-out major precision |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.7 | 0.3 | 0.0 | 38.1% | 5.4% |
| 1 | 0.7 | 0.3 | 0.0 | 77.6% | 9.4% |
| 2 | 0.7 | 0.3 | 0.0 | 72.8% | 10.9% |
| 3 | 0.7 | 0.3 | 0.0 | 64.9% | 11.2% |
| 4 | 0.8 | 0.2 | -0.0 | 21.2% | 3.2% |

## Interpretation

- Source novelty alone remains a surprisingly strong Tier 1 recall signal for major errors.
- Peer-centroid distance is the strongest translation-specific cheap signal.
- The current equal composite is competitive, but probably underweights source novelty for a recall-first Tier 1 router.
- Because source novelty is source-side only, it should not be used as a final error detector; it is best interpreted as a difficulty prior for routing to deeper checks.
