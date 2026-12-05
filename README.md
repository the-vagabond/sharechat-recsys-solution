# sharechat-recsys-solution
Solution Methodology: Row-Independent Multimodal Ensemble for ShareChat Video Watch Prediction

 ### 1. Problem Formulation & Strict Serving-Time Compliance

The objective is to predict binary video watch probability (`watched`, positive rate `4.98%`) evaluated by global **ROC-AUC** across a 78-hour future test horizon (`1,037,090` rows) given a 72-hour training history (`1,537,638` rows, `624` columns).

To guarantee **100% production serving-time compliance**, every component of this pipeline operates strictly **row-by-row** at inference time:

* **Zero Slate / Cross-Row Leakage:** `request_id` is dropped prior to ingestion. No within-slate rankings, group aggregations, or test-set statistics are computed.
* **Static Training-Only Artifacts:** All target encoding maps, frequency lookups, entity-mean profiles, and neural standardization statistics are fit exclusively on training data and frozen as static lookup tables for test inference.
* **Row-Independent Ensembling:** Final predictions are combined in **log-odds (logit) space** (`expit(sum(w_i * logit(p_i)))`) rather than rank averaging, ensuring each test row's score is completely independent of all other test rows.

---

### 2. Validation Strategy: Chronological Out-of-Time (OOT) Split

Because `test.parquet` immediately follows `train.parquet` chronologically, random K-Fold validation overestimates generalization due to temporal leakage and post-ID memorization.

* All training rows are sorted chronologically by `feature1` (request timestamp).
* Models and feature sets are validated on a strict **75% / 25% Out-of-Time (OOT) split** (~54h train vs. ~18h future validation).
* All target encoders and scalers are fit strictly inside the first 75% before transforming the final 25%, ensuring local OOT AUC tracks Public LB reliably.

---

### 3. Feature Engineering & Noise Pruning

* **Stationary Temporal & Viral Velocity Features:** Schema auditing revealed that `feature58` (Unix seconds) and `feature59` (milliseconds) encode post creation time, while `feature57` encodes creator/account creation time. Raw absolute timestamps cause trees to overfit to calendar dates and fail on future test videos. We replaced raw timestamps with stationary **`video_age_hrs`**, **`log_video_age_hrs`**, and **`account_age_days`** relative to `feature1`. Dividing lifetime cumulative counters (`feature238`, `feature239`, `feature243`, `feature245`, `feature249`, `feature252`) by `video_age_hrs` yields row-independent **viral velocity** metrics (`counts/hour`).
* **Dwell-Time & Rate Physics:** Engineered core domain interactions between video duration (`feature54`), dwell time (`feature493`), and top historical rate counters (`feature352`, `feature358`, `feature418–419`, `feature429–431`), including completion ratios (`log_ratio_493_54`, `deficit_493_54`), cross-window trend ratios, and log-odds aggregates.
* **Streaming Embedding Geometry:** Streamed the 14 raw 32-dim embedding columns (`feature26–32` vs. `feature40–46`) in PyArrow batches to compute 45 memory-safe geometric invariants (dot product, cosine similarity, L2 distance, norms, norm ratios, and cross-pair aggregates).
* **Leakage-Free Categorical Encoding & Deduplication:** Dropped `feature15` (constant), `feature5` (93.75% cold-start user ID), and `feature24` (exact 1-to-1 duplicate of `feature18`). Applied 5-fold Out-of-Fold Bayesian smoothed target encoding (`smoothing=30`) and log-frequency encoding to the remaining string columns.
* **Top-250 Gain Pruning:** A fast LightGBM scout on all `735` engineered features showed that over 450 columns contributed negligible gain while increasing variance and RAM usage. Pruning to the **Top 250 features by gain** improved generalization, halved memory footprint, and accelerated training.

---

### 4. Three-Paradigm Model Architecture & Ensembling

To maximize diversity and reduce variance on the hidden 60% Private Leaderboard, we combined three distinct modeling paradigms:

| Paradigm | Architecture & Key Signal | Training Setup | Public LB AUC |
| --- | --- | --- | --- |
| **1. Bagged Tabular + Deep Cross** | LightGBM + XGBoost (GPU) + CatBoost (GPU) + PyTorch DCN-v2 on Top-250 pruned features | 5-Fold Bagging (`lr=0.02`, 15 GBDTs) + DCN-v2 | `0.82769` |
| **2. Native Categorical Trees** | CatBoost GPU with native ordered target statistics on raw string columns + 7 explicit 2-way crosses (`feature18 x feature22`, `feature20 x feature21`, etc.) + label-free entity-mean deltas | Full-data GPU training with time-decay weights | `0.82562` |
| **3. Multimodal Raw-Embedding Transformer** | PyTorch 2-Layer Multi-Head Self-Attention over all 14 raw 32-dim embeddings `(B, 14, 33)` fused with a tabular residual branch | Mixed-precision (AMP), `float16` embedding streaming | — |
| **Final 3-Paradigm Ensemble** | **Row-independent logit blend (`0.88 / 0.08 / 0.04`)** | Strictly per-row `expit(sum(w * logit(p)))` | **`0.82780`** |

### 5. Reproducibility & Compute Efficiency

All pipelines run end-to-end on standard Kaggle GPU T4 instances (peak RAM under 8 GB) using PyArrow batch streaming, `float32`/`float16` downcasting, `xgb.QuantileDMatrix`, and on-GPU tensor standardization. Deterministic seeds (`seed=42`) are fixed across NumPy, PyTorch, LightGBM, XGBoost, and CatBoost.
