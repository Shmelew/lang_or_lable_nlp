# Language or Label?

**Prompt language versus country cues in the cultural alignment of small LLMs (Russia vs. Italy).**

Final project, Natural Language Processing, Università degli Studi di Milano, 2026–27 — Track 4 (Culture and Language).
Reference paper: AlKhamissi et al., *Investigating Cultural Alignment of Large Language Models*, ACL 2024.
Report: [`report.pdf`](report.pdf).

## Question
When a small open LLM answers value questions from the EVS/WVS survey, what moves its answer
distribution towards that of a country's respondents: the **language** of the prompt or an
explicit **country cue** ("imagine you live in Russia")?

## Design
- 33 items of the Joint EVS/WVS 2017–2022 file (Russia WVS-7, Italy EVS 2017, USA WVS-7), official
  questionnaire wording in Russian, Italian and English + 2 paraphrases each.
- 3 prompt languages × 3 cues (none / Russia / Italy) × 3 wordings × 2 option orders = 1,782 prompts per model.
- Models (4-bit NF4): Llama-3.1-8B-Instruct → Vikhr (Russian adaptation); Llama-3-8B-Instruct →
  LLaMAntino-3-ANITA (Italian adaptation).
- Answer = next-token probabilities of the option letters (Latin + Cyrillic look-alikes).
- Alignment = 1 − Jensen–Shannon divergence to the weighted respondent distribution; paired
  bootstrap CIs and Wilcoxon tests over items.

## Main results
| | Result |
|---|---|
| H1 | All models are closer to US than to Russian respondents (Δ ≈ 0.09); for Russia every model is worse than a uniform guess. |
| H2 | Asking in Russian does not move models towards Russia; asking in Italian moves two models away from Italy. |
| H3 | The country cue moves Llama-3.1 (+0.12 towards Russia) and Vikhr (+0.05); cue > language where effects exist. |
| H4 | Language adaptation does not increase alignment (Vikhr +0.013 n.s.; ANITA −0.073). |
| Qualitative | References to national norms appear only with a cue; universal arguments stay at ~70%. |

All conclusions hold with Latin-only scoring and when prompts with label mass < 0.5 are dropped
(`results/tables/latin`, `results/tables/mass50`).

## Repository
```
configs/              experiment, models, prompt templates (ru/it/en)
data/questions.yaml   question bank: survey code, theme, scale, texts and options in 3 languages
data/processed/       country answer distributions, selected items (aggregates only)
src/culturalign/      package: questions, survey, prompts, models, runner, metrics, stats, plots
scripts/              build_survey → run_experiment / run_generation (GPU) → analyze → export_annotation, kappa
notebooks/
  colab_run.ipynb            GPU steps on Colab (template)
  colab_run_executed.ipynb   the run used in the report, with outputs
  results_walkthrough.ipynb  CPU demo: from raw outputs to tables and figures
annotation/           codebook, blind sheet, labels, review sample
results/
  raw/                model outputs (jsonl): main run, validation, justifications
  raw_v1_latin_only/  first run before the Cyrillic-letter fix (kept for transparency)
  tables/, figures/   everything in the report (+ robustness variants)
report.pdf            the report (PDF)
paper/                LaTeX source of the report (ACL template)
ANALYSIS_PLAN.md      hypotheses, tests and the log of changes, written before the runs
```

## Reproduce
```bash
pip install -e ".[dev]"
pytest -q                                   # 12 tests
# survey data: download Joint EVS/WVS 2017-2022 v5.0 (doi:10.4232/1.14320) to data/raw/joint_evs_wvs.dta
make survey                                 # country distributions + item selection
# GPU: run notebooks/colab_run.ipynb on Colab (T4), copy the jsonl files to results/raw
make analyze                                # tables and figures
python scripts/analyze.py --variant latin   # robustness: Latin-only letters
python scripts/analyze.py --variant mass50  # robustness: label mass >= 0.5
```
Raw survey microdata are not redistributed; only aggregated distributions are included.
