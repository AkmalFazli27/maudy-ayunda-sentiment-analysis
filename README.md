# Maudy Ayunda Sentiment Analysis

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package%20manager-6E56CF?logo=uv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-IndoBERTweet-FFD21E?logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20baseline-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-visualization-3F4F75?logo=plotly&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-model%20%26%20ZeroGPU-FFD21E?logo=huggingface&logoColor=black)

An end-to-end Indonesian NLP sentiment-analysis project studying X/Twitter discourse around Maudy Ayunda's *"Mindfulness in the Age of Bad News"* video (September 2026), paired with an interactive bilingual research dashboard.

The project goes beyond headline accuracy by building a leakage-free group cross-validation workflow, measuring how keyword query framing shapes observed sentiment, comparing a TF-IDF linear baseline against fine-tuned `indolem/indobertweet-base-uncased` under identical Layer-1 preprocessing, and documenting honest error slices and negative findings.

> This project is intended for educational and portfolio purposes. Because tweets were collected through controversy-related keyword queries over a single event window (`12–20 Sep 2026`), aggregate sentiment shares reflect the sampling design rather than a representative public opinion poll.

## Live Demo & Dashboard

- **Live Interactive Dashboard:** [maudy-sentiment-analysis-dashboard.streamlit.app](https://maudy-sentiment-analysis-dashboard.streamlit.app/)
- **Hugging Face Model Card:** [xiamengs/indobert-maudy-sentiment](https://huggingface.co/xiamengs/indobert-maudy-sentiment)

![Dashboard Overview](assets/dashboard_overview.png)

The dashboard in [dashboard/app.py](dashboard/app.py) supports live **EN / ID** switching in the sidebar and organizes the research into four pages backed by precomputed JSON artifacts (`dashboard/data/*.json`) so pages 1–3 never load PyTorch:

1. **Overview** — Case context, 3 core takeaways, corpus collection funnel (`2,473 → 1,305 → 1,069`), hero query-group composition (`19` post-dedup batches), and daily timeline (`12–20 Sep 2026`).
2. **Sentiment** — Label confidence breakdown (`needs_review` toggle), within-batch keyword contrast checks (all delta ranges cross zero), class imbalance & excluded `uncertain` bridge, and curated cleaned tweet examples.
3. **Topics & Features** — Top discriminative TF-IDF terms per class, shared Layer-1 preprocessing symmetry guarantees, and query-framing yield across all `23` scraping queries.
4. **Model Evaluation & Sandbox** — Hold-out test metrics, paired bootstrap & McNemar significance tests, CV/training curves, confidence-slice error analysis, negative findings, and a live side-by-side **TF-IDF vs. IndoBERTweet** inference sandbox.

**Production Split Deployment:** Streamlit Community Cloud serves the lightweight UI and refits the TF-IDF baseline on train at startup (~0.6s), while IndoBERTweet inference is offloaded via Python standard library HTTP (`urllib.request`) to a separate Hugging Face Gradio + ZeroGPU Space (`/gradio_api/call/predict`) configured through `INDOBERT_SPACE_ID`. Local runs without `INDOBERT_SPACE_ID` lazily fall back to local PyTorch + Transformers inference.

## Project Objective

The modeling objective is 3-class sentiment classification (`negative`, `netral`, `positive`) on cleaned Indonesian tweets (`text_clean`) under symmetric conditions:

- Shared light Layer-1 text normalization ([src/preprocessing/clean_text.py](src/preprocessing/clean_text.py))
- Frozen leakage-free train/test and 5-fold CV splits via union-find grouping ([src/preprocessing/split_data.py](src/preprocessing/split_data.py))
- Balanced inverse-frequency class weights (`modeling/common.py`)
- Multi-seed, 5-fold CV hyperparameter selection using macro-F1 (not accuracy, due to heavy negative skew)
- Single untouched hold-out test evaluation paired with 1,000-resample bootstrap confidence intervals and exact McNemar testing

## Dataset & Sampling Funnel

Tweets were scraped via Apify across `23` targeted keyword queries (`12–20 Sep 2026`), deduplicated, manually annotated across `14` batches, and filtered to unambiguous modeling labels:

| Pipeline Stage | Rows | Note |
|---|---:|---|
| Scraped raw | `2,473` | 23 Apify search queries (`since:2026-08-21` – `2026-09-21`, corpus dates `12–20 Sep 2026`) |
| Merged | `2,281` | Consolidated batch schema with 19-digit string tweet IDs preserved |
| Deduplicated | `1,327` | Exact ID and normalized-text deduplication |
| Manually labeled | `1,305` | 14 interactive labeling batches (`batch_01` – `batch_14`) |
| Final modeling (`modeling.csv`) | `1,069` | `229` `uncertain` rows intentionally excluded; `19` query batches represented |

Class distribution in [data/processed/modeling.csv](data/processed/modeling.csv) (`1,069` rows total, `299` rows / `28.0%` flagged `needs_review`):

| Sentiment Class | Rows | Share | Train (`80%`) | Test (`20%`) |
|---|---:|---:|---:|---:|
| `negative` | `838` | `78.4%` | `671` | `167` |
| `netral` | `149` | `13.9%` | `119` | `30` |
| `positive` | `82` | `7.7%` | `66` | `16` |
| **Total** | **`1,069`** | **`100.0%`** | **`856`** | **`213`** |

Leakage-free grouping and splitting ([data/processed/splits.csv](data/processed/splits.csv)):

- Tweets sharing either the same `conversationId` or identical `strip().lower()` `core` text are linked via union-find into `935` conversation/text groups (max group size `9`).
- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` is applied once for the `856 / 213` train/test hold-out (`751` train groups / `184` test groups, zero group overlap) and once on train for `5`-fold CV (`folds 0–4`; test `fold = -1`).

## Project Structure

```text
maudy-ayunda-sentiment-analysis/
├── assets/
│   └── dashboard_overview.png       # Live Overview page screenshot
├── dashboard/
│   ├── app.py                       # Streamlit navigation shell & EN/ID sidebar switch
│   ├── build_artifacts.py           # Precomputes & validates dashboard/data/*.json
│   ├── check_inference.py           # Parity & oracle test (TF-IDF refit + IndoBERT 4-case check)
│   ├── data/                        # Precomputed static JSON artifacts (~22 KB total)
│   │   ├── overview.json
│   │   ├── sentiment.json
│   │   ├── topics.json
│   │   └── evaluation.json
│   ├── lib/                         # Shared artifacts loader, i18n copy, UI helpers, inference
│   └── views/                       # 4 dashboard pages (1_overview .. 4_model)
├── data/
│   ├── raw/                         # Scraped Apify batches & quarantine/metadata manifests
│   ├── interim/                     # Dedup, QC scores, 14 labeled batches, final_labeled.csv
│   ├── processed/
│   │   ├── modeling.csv             # Frozen 1,069-row modeling dataset
│   │   └── splits.csv               # Frozen leakage-free group & fold assignments
│   ├── reports/                     # Frozen TF-IDF CV, test predictions & audit CSV/JSONs
│   └── results/                     # Frozen IndoBERT runs (final, lr2e5, lr5e5, smoke, eval)
├── notebooks/
│   ├── eda_sentiment.ipynb          # Exploratory analysis
│   ├── train_indobert.ipynb         # Kaggle Tesla T4 training record
│   └── export_indobert_checkpoint.ipynb
├── src/
│   ├── ingestion/                   # scrape_tweets.py, merge_data.py
│   ├── preprocessing/               # dedup_data.py, quality_check.py, clean_text.py, build_dataset.py, split_data.py
│   ├── labeling/                    # build_to_label.py, make_batches.py, label_batch.py, merge_labels.py
│   └── modeling/                    # common.py (hard schema assertions), train_tfidf.py, train_indobert.py
├── pyproject.toml                   # Python 3.12+ & full research dependencies
├── requirements.txt                 # Lightweight dependency list (no torch/transformers)
├── uv.lock
├── .env.example                     # Template for APIFY_API_TOKEN
├── LICENSE
└── README.md
```

## Methodology

1. **10-Stage Data & Labeling Pipeline**
   `scrape_tweets.py` → `merge_data.py` → `dedup_data.py` → `quality_check.py` → `build_to_label.py` → `make_batches.py` → `label_batch.py` → `merge_labels.py` → `build_dataset.py` → `split_data.py`
2. **Shared Layer-1 Text Normalization** ([src/preprocessing/clean_text.py](src/preprocessing/clean_text.py))
   Applied on the fly inside `modeling/common.py::load_dataset()` rather than stored separately so both models consume identical `text_clean`: HTML unescaping, smart-quote/dash translation, invisible/control character cleanup, lowercasing, Unicode NFC normalization, URL/mention removal, `#` prefix stripping, elongation collapse (`>2` repeated characters → `2`), and whitespace normalization. No slang dictionary, stemming, or stopword removal is applied, preserving negation cues.
3. **TF-IDF Linear Baseline** ([src/modeling/train_tfidf.py](src/modeling/train_tfidf.py))
   Combines word 1–2grams and character (`char_wb`) 3–5grams (`min_df=2`, `lowercase=False`) with balanced `class_weight`. Across `12` CV candidates (`LogisticRegression` and `LinearSVC` over `C` and `min_df`), `LogisticRegression(C=0.5, min_df=2)` won 5-fold CV (`0.5680 ± 0.0411` macro-F1).
4. **IndoBERTweet Fine-Tuning** ([src/modeling/train_indobert.py](src/modeling/train_indobert.py))
   Fine-tuned `indolem/indobertweet-base-uncased` on Kaggle (Tesla T4, `fp16`, `max_len=256`, `batch_size=16`, `patience=2`, weighted cross-entropy). Tuned over learning rates (`2e-5` vs `5e-5`) across `3` seeds (`42, 43, 44`) × `5` folds (`15` CV runs per sweep). Selected `lr=5e-5` with `final_epochs=3` (median best epoch across the 15 CV runs).
5. **Statistical & Parity Verification**
   Hold-out predictions are compared on the same `213` test rows using `1,000`-resample paired bootstrap (`macro-F1`) and exact McNemar testing. Every dataset load validates row/split/class counts, zero group leakage, and clean text non-emptiness via `validate_dataset()` in [src/modeling/common.py](src/modeling/common.py).

## Model Performance & Key Findings

### CV vs. Hold-Out Test Summary

| Model | Selected Config | CV Macro-F1 (mean ± std) | Test Macro-F1 | Test 95% Bootstrap CI |
|---|---|---:|---:|---|
| **TF-IDF Baseline** | `LogisticRegression`, `C=0.5`, `min_df=2` | `0.5680 ± 0.0411` (5 folds) | `0.5318` | `[0.4749, 0.5783]` |
| **IndoBERTweet** | `lr=5e-5`, `max_len=256`, `final_epochs=3` | `0.6692 ± 0.0462` (15 runs) | `0.6116` | `[0.5244, 0.6957]` |

- **Paired Hold-Out Gain:** `+0.0798` macro-F1 (`95%` paired bootstrap CI `[+0.0029, +0.1630]`, `P(IndoBERT > TF-IDF) = 0.976`). On exact McNemar's test, overall correctness difference is not statistically significant (`p = 0.2295`, `n_a_only = 16`, `n_b_only = 9`) because accuracy is dominated by the `167` negative test tweets while IndoBERTweet's improvement concentrates on the minority `positive` class.

### Per-Class Hold-Out Test F1 (`n = 213`)

| Class | Support | TF-IDF F1 | IndoBERTweet F1 | Delta |
|---|---:|---:|---:|---:|
| `negative` | `167` | `0.9169` | `0.8936` | `-0.0233` |
| `netral` | `30` | `0.6786` | `0.6780` | `-0.0006` |
| `positive` | `16` | `0.0000` | `0.2632` | `+0.2632` |

> **OOF vs. Test Stability Note:** Across the `856` training rows (first-seed OOF), IndoBERTweet scored `0.6842` macro-F1 (`positive` F1 `0.4205`, support `66`) vs. `0.6116` on the hold-out test (`positive` F1 `0.2632`, support `16`), reflecting sensitivity to the small `16`-row positive test slice.

### Error Analysis & Negative Findings

- **Sampling Framing Dominates Aggregate Sentiment:** Negative share spans from `90.7%` (`privilege`, `n=118`) and `88.0%` (`tone_deaf`, `n=108`) down to `27.5%` (`minta_maaf` / apology, `n=40`) inside the same corpus. Within batches, single keyword presence does not explain negativity (every tested keyword contrast range crosses zero).
- **Label Confidence Dictates Model Separation:** On high-confidence test rows (`needs_review=False`, `n=153`), IndoBERTweet beats TF-IDF by `+0.0825` macro-F1 (`0.6299` vs. `0.5474`). On ambiguous/flagged rows (`needs_review=True`, `n=60`), the margin drops to `+0.0062` (`0.4946` vs. `0.4885`).
- **Threshold Tuning Did Not Generalize (Rejected):** Nested CV probability threshold tuning for the minority `positive` class failed to beat `argmax` in `0/5` folds and was rejected.
- **GPU Run-to-Run Variance:** Identical Kaggle T4 reruns varied across all 15 seed×fold cells (mean delta `0.0165`, max `0.0441`), establishing a practical `~0.03` CV noise floor when interpreting small tuning gains.

## Limitations & Responsible Use

- **Query-Conditioned Corpus:** Collected via targeted keywords; `78.4%` negative share describes the controversy-focused queries rather than broad Indonesian public sentiment (median likes is `0` across all three classes).
- **Ambiguity & Flagged Rows:** `299` modeling rows (`28.0%`) carry `needs_review=True` (notably `no_name_issue`, where `84.5%` are flagged: `206` total → `32` high-confidence rows).
- **Narrow Positive Test Support:** Only `16` positive tweets exist in the test split, making positive-class point estimates noisy (`[0.5244, 0.6957]` macro-F1 CI).
- **Domain Specificity:** Trained strictly on tweets from `12–20 Sep 2026` around one public event; not calibrated for general Indonesian sentiment analysis or automated moderation.
- **Demo Checkpoint Provenance:** The public Hub weights ([xiamengs/indobert-maudy-sentiment](https://huggingface.co/xiamengs/indobert-maudy-sentiment)) come from refitting the winning configuration (`lr=5e-5`, `3` epochs, `seed=42`) on all `856` train rows for the live demo — not the frozen CV checkpoint evaluated in the `0.6116` test report.

## Reproducibility & Usage

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Launch the dashboard locally:**
   ```bash
   uv run streamlit run dashboard/app.py
   ```
   By default, Page 4 runs IndoBERTweet locally (`442 MB` Hub download on first inference). To route Page 4 to a deployed Hugging Face Gradio ZeroGPU Space instead, set `INDOBERT_SPACE_ID="<username>/<space-name>"` in your environment or `.streamlit/secrets.toml`.

3. **Verify dashboard artifacts, inference oracle, and unit tests:**
   ```bash
   uv run python dashboard/build_artifacts.py
   uv run python dashboard/check_inference.py
   uv run --with pytest python -m pytest -q
   ```
   `check_inference.py` confirms all `4` calibration cases stay within `0.01` of frozen reference probabilities and verifies the startup TF-IDF refit reproduces `0.5318` test macro-F1.

4. **Run CV-only experiments locally (without touching hold-out test):**
   ```bash
   uv run python src/modeling/train_tfidf.py
   uv run python src/modeling/train_indobert.py --out-dir data/results/smoke_check --smoke
   ```
   Full multi-seed IndoBERTweet training was executed on Kaggle Tesla T4 (`--seeds 42 43 44`); keep local CPU runs to `--smoke` (`fold 0`, `1 epoch`). Do not re-run `--predict-test` unless changing the frozen dataset contract.

## Portfolio Highlights

This project demonstrates:

- End-to-end Indonesian NLP pipeline from keyword scraping and manual batch annotation to model deployment
- Leakage-free union-find conversation/text grouping with `StratifiedGroupKFold` validation and test isolation
- Symmetric preprocessing & weighted cross-entropy comparison between classical n-gram TF-IDF and IndoBERTweet
- Statistical evaluation using macro-F1, paired bootstrap CIs, exact McNemar testing, and confidence-slice analysis
- Transparent reporting of negative results (threshold tuning rejection, query-framing bias, and GPU seed variance)
- Resource-aware bilingual (`EN / ID`) Streamlit dashboard with lazy split deployment onto Hugging Face ZeroGPU

## License

The code, notebooks, and dashboard in this repository are licensed under the MIT License — see the [LICENSE](LICENSE) file for details (Copyright (c) 2026 Muhammad Akmal Fazli Riyadi).

Scraped tweet text in `data/` and upstream pretrained weights (`indolem/indobertweet-base-uncased`) are **not** covered by the MIT License and remain subject to their respective platform and model terms.
