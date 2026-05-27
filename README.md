# Pali LLM Error Audit Reproducibility Package

This package contains the data and scripts needed to reproduce the quantitative results for the no-reference Pali-to-English LLM translation error-triage study.

## Package Contents

```text
corpus_sampling/
  Final Pali/Sujato corpus files and scripts used to build the corpus and source novelty profile.

translation/
  Translation runner, translation audit scripts, and final LLM translation outputs for:
  deepseek/deepseek-v4-pro, qwen/qwen3.6-plus, and x-ai/grok-4.3.

embeddings/
  OpenRouter embedding script and the completed SQLite embedding cache.

full_corpus_metrics/
  Script and outputs for the full 46,479-row translation-instance feature table.

calibration_set/
  Calibration samples, sampling metadata, LLM judge runner, and completed 3,000-item LLM adjudication file.

calibration_analysis/
  Scripts and outputs for calibration-set prevalence estimates, review-budget curves, source/peer routing scores, and learned baseline checks.

tier2_metrics/
  Backtranslation, GEMBA, peer-GEMBA, GEMBA agreement, and related analysis scripts and outputs.

human_anchor/
  Author-anchor input/output files and analysis scripts for the 500-item author-adjudicated anchor set.
```

The included data are sufficient to recompute the paper's reported tables and summary statistics without making new API calls. Scripts that call OpenRouter are included for transparency and reruns, but the corresponding outputs are already present.

## Setup

Use Python 3.11 or newer. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## Reproducing the Analysis from Included Outputs

Run these commands from the package root.

Rebuild the full-corpus feature table from the included corpus, translations, and embedding database:

```bash
python full_corpus_metrics/build_full_corpus_feature_table.py
```

Recompute calibration-set analysis and source/peer routing results:

```bash
python calibration_set/audit_calibration_judges.py
python calibration_analysis/analyze_calibration_results.py
python calibration_analysis/explore_tier1_scores.py
python calibration_analysis/explore_learned_tier1.py
```

Recompute backtranslation metrics:

```bash
python tier2_metrics/compute_backtranslation_metrics.py
```

Recompute strong GEMBA metrics:

```bash
python tier2_metrics/compute_gemba_metrics.py
python tier2_metrics/compute_gemba_by_translator.py
python tier2_metrics/compute_gemba_novelty_interaction.py
```

Recompute peer GEMBA metrics:

```bash
python tier2_metrics/compute_gemba_metrics.py \
  --gemba tier2_metrics/gemba/calibration_3000_peer_gemba_noref_scores.json \
  --out-csv tier2_metrics/peer_gemba_metrics_3000.csv \
  --out-json tier2_metrics/peer_gemba_metrics_3000.json \
  --out-md tier2_metrics/peer_gemba_metrics_3000.md

python tier2_metrics/compute_gemba_by_translator.py \
  --gemba-metrics tier2_metrics/peer_gemba_metrics_3000.csv \
  --out-json tier2_metrics/peer_gemba_by_translator_3000.json \
  --out-md tier2_metrics/peer_gemba_by_translator_3000.md
```

Recompute GEMBA scorer agreement:

```bash
python tier2_metrics/compute_gemba_agreement.py
```

Recompute author-anchor analysis:

```bash
python human_anchor/analyze_author_anchor.py
```

## Optional API Reruns

The following scripts require an `OPENROUTER_API_KEY` environment variable and will incur API costs:

```bash
python translation/translate_final_corpus.py --model deepseek/deepseek-v4-pro --reasoning none
python translation/translate_final_corpus.py --model qwen/qwen3.6-plus --reasoning none
python translation/translate_final_corpus.py --model x-ai/grok-4.3 --reasoning none
python embeddings/embed_final_corpus.py
python calibration_set/run_calibration_judges.py
python tier2_metrics/run_backtranslation.py
python tier2_metrics/run_gemba_scores.py
python tier2_metrics/run_peer_gemba_scores.py
```

The included outputs make these reruns unnecessary for reproducing the reported results. They are included so that readers can inspect prompts, API parameters, batching, retry logic, and output schemas.

## Important Files

- `corpus_sampling/final_sujato_test_corpus.json`: final 15,493-passage Pali source corpus with corresponding Sujato English reference text and source novelty features.
- `translation/outputs/*.json`: final LLM translation outputs.
- `embeddings/final_corpus_embeddings.sqlite`: embedding cache for Pali source, Sujato reference, and three candidate translations.
- `full_corpus_metrics/full_corpus_features.csv`: 46,479-row feature table, one row per `(translator model, passage)` translation instance.
- `calibration_set/calibration_sample_3000.json`: 3,000-item calibration sample before LLM adjudication.
- `calibration_set/judge_outputs/calibration_sample_3000_judged.json`: completed three-judge LLM adjudication output.
- `tier2_metrics/gemba/calibration_3000_gemba_noref_scores.json`: strong GEMBA scores.
- `tier2_metrics/gemba/calibration_3000_peer_gemba_noref_scores.json`: peer GEMBA scores.
- `tier2_metrics/backtranslations/openai-gpt-5.5_calibration_3000_backtranslations.json`: English-to-Pali backtranslations for the calibration sample.
- `human_anchor/final_anchor.json`: completed 500-item author-adjudicated anchor set.

## Data Sources

The Pali source text and Bhikkhu Sujato's English translations come from SuttaCentral/Bilara data. The relevant source data are publicly available at:

```text
https://github.com/suttacentral/bilara-data
```

The package includes the derived final corpus used in the study so that analysis can be reproduced without separately reconstructing the Bilara extraction.

To rebuild the corpus from raw Bilara files instead, clone `https://github.com/suttacentral/bilara-data` into the package root as `bilara-data/`, then run `python corpus_sampling/profile_sujato_corpus.py` and `python corpus_sampling/build_final_sujato_test_corpus.py`.

## Large File Note

`embeddings/final_corpus_embeddings.sqlite` is approximately 955 MB. If this package is uploaded to GitLab or another repository host, use Git LFS or another large-file mechanism if needed.

## Reproducibility Boundaries

This package supports reproduction of the analysis from the saved source corpus, translation outputs, embeddings, adjudications, GEMBA scores, and author-anchor labels. It does not attempt to reproduce stochastic API behavior exactly. Rerunning translation, adjudication, GEMBA, backtranslation, or embedding calls against current hosted models may produce different outputs because hosted models and provider infrastructure can change over time.
