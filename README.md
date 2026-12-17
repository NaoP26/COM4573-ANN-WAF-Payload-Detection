# WAF Payload Injection Detection: MLP and 1D-CNN vs. Random Forest

Semester project for **COM4573 – Artificial Neural Networks** (Ankara University, Faculty of Engineering, Department of Computer Engineering), Fall 2026–2027.

Binary detection of malicious HTTP payloads (SQL injection and XSS) versus benign payloads, to support Web Application Firewall filtering. Two ANN configurations (an MLP on TF-IDF character n-grams and a 1D-CNN on character sequences) are compared with a Random Forest baseline on the same train/validation/test split.

## Status
- [x] Data preparation, cleaning, leakage control, shared split
- [x] Random Forest baseline (TF-IDF char 2–5 grams)
- [x] ANN-1: MLP on TF-IDF (`src/mlp.py`)
- [x] ANN-2: 1D-CNN on character sequences (`src/cnn.py`)
- [x] Model comparison and error analysis (`src/compare.py` -> `reports/comparison.txt`)
- [x] Latency and multi-seed repeat (`src/latency.py`, `src/multi_seed.py`)
- [ ] Final report

## Results

All three models use the same cleaned data (44,447 payloads, 37.5% malicious), the same stratified 70/15/15 split (seed 42) and the same threshold rule: the decision threshold is chosen on the validation set to maximize malicious recall subject to a false positive rate (FPR) of at most 1%.

| Model | Input | Test ROC-AUC | Test macro-F1 | Malicious precision | Malicious recall | FPR | False positives / false negatives |
|---|---|---|---|---|---|---|---|
| Random Forest (300 trees) | TF-IDF char 2-5-grams | 0.9999 | 0.9946 | 0.9874 | 0.9992 | 0.0077 | 32 / 2 |
| ANN-1: MLP | TF-IDF char 2-5-grams | 0.9996 | 0.9968 | 0.9948 | 0.9972 | 0.0031 | 13 / 7 |
| ANN-2: 1D-CNN | character sequences | 0.9999 | 0.9968 | 0.9944 | 0.9976 | 0.0034 | 14 / 6 |

The table is a single run (seed 42). Mean ± standard deviation over 5 model seeds (42-46, same split, threshold re-selected on validation for every seed; [`reports/multi_seed.txt`](reports/multi_seed.txt), code `src/multi_seed.py`):

| Model | ROC-AUC | macro-F1 | Malicious precision | Malicious recall | FPR |
|---|---|---|---|---|---|
| Random Forest | 0.9998 ± 0.0000 | 0.9946 ± 0.0004 | 0.9874 ± 0.0009 | 0.9992 ± 0.0000 | 0.0077 ± 0.0006 |
| ANN-1: MLP | 0.9998 ± 0.0001 | 0.9960 ± 0.0010 | 0.9924 ± 0.0026 | 0.9978 ± 0.0004 | 0.0046 ± 0.0016 |
| ANN-2: 1D-CNN | 0.9999 ± 0.0000 | 0.9947 ± 0.0016 | 0.9882 ± 0.0042 | 0.9986 ± 0.0008 | 0.0072 ± 0.0026 |

Seed 42 was a favorable run for the 1D-CNN (FPR 0.0034 against a five-seed mean of 0.0072), so the single-run table should not be read as a ranking. Test set: 6,668 payloads (2,501 malicious). Full tables, bootstrap intervals and error analysis: [`reports/comparison.txt`](reports/comparison.txt). Curves: [`reports/roc_pr_curves.png`](reports/roc_pr_curves.png), [`reports/mlp_loss_curves.png`](reports/mlp_loss_curves.png), [`reports/cnn_loss_curves.png`](reports/cnn_loss_curves.png).

### Findings
- **The three models rank payloads equally well.** ROC-AUC and PR-AUC are nearly identical. The differences in the table come mostly from where the validation-selected threshold lands: the Random Forest has the highest recall and the highest FPR, the MLP has the lowest FPR over five seeds, and the 1D-CNN's FPR varies from seed to seed (14 to 41 false positives) and on average is close to the Random Forest's. The validation-selected threshold of the 1D-CNN ranges from 0.027 to 0.141 across seeds. A single run (as in the first table) therefore overstates the neural networks' advantage; this does not show that one model is better overall.
- **The MLP and the 1D-CNN are statistically indistinguishable** on this test set. Because they differ in both architecture and input representation, their difference cannot be attributed to one of the two.
- **Results hold on a similarity-filtered test subset** (test payloads whose cosine similarity to the training set is below 0.9), so they do not rely only on near-duplicates.
- **Obfuscated variants** of the test payloads (single and double URL encoding, mixed case, HTML entities, SQL inline comments) are detected with recall of at least 0.997 by all models. This is largely an effect of the normalization step (iterative URL decoding, HTML unescaping, lowercasing), not of the models themselves.
- **Label noise:** the only two attacks missed by all three models are single words (`limit`, `bfilename`) that do not look like attacks, which suggests mislabeled samples in the source data.

### Latency and size
Measured on one laptop (Intel CPU, 1 thread; RTX 4080 Laptop GPU), 500 real test payloads, end to end (normalization, features, model). Absolute values vary by about 2x between runs on this machine; the ranking was stable. The neural networks were timed with untrained weights of the same architecture (latency depends on architecture, not on weights). Details: [`reports/latency.txt`](reports/latency.txt), code: `src/latency.py`.

| Model | Median per request (CPU) | Throughput (CPU, batched) | Size |
|---|---|---|---|
| Random Forest | 27.3 ms | 2,337 req/s | 40.4 MB |
| MLP | 10.6 ms | 529 req/s | 21.4M parameters (85.6 MB) |
| 1D-CNN | 0.83 ms | 1,935 req/s | 71,745 parameters (0.29 MB) |

The MLP's large first layer (167,041 TF-IDF features) makes it the largest and, on CPU, the slowest in throughput; the 1D-CNN is the smallest and has the lowest single-request latency. On GPU the 1D-CNN reaches 25,856 req/s.

### Cross-source test
To check whether high test scores reflect attack detection or the style of the data sources, each model was retrained on two sources and tested on the third (whole held-out source; vectorizer, vocabulary and threshold come from the training sources only). Mean ± standard deviation over 5 model seeds (42-46; summary: [`reports/cross_source_seeds.txt`](reports/cross_source_seeds.txt), per-seed files `reports/cross_source*.txt`, code: `src/cross_source.py <seed>` and `src/cross_source_summary.py`).

| Scenario (train → test) | Metric | RF | MLP | 1D-CNN |
|---|---|---|---|---|
| A: SQLi + benign names → XSS | ROC-AUC | 0.50 ± 0.03 | 0.78 ± 0.04 | 0.51 ± 0.09 |
| | malicious recall | 0.006 ± 0.004 | 0.004 ± 0.001 | 0.034 ± 0.021 |
| B: XSS + benign names → SQLi | ROC-AUC | 0.63 ± 0.04 | 0.49 ± 0.05 | 0.75 ± 0.04 |
| | malicious recall | 0.008 ± 0.001 | 0.016 ± 0.018 | 0.096 ± 0.122 |
| C: SQLi + XSS → unseen benign source | FPR (about 0.01 on validation) | 0.027 ± 0.001 | 0.018 ± 0.003 | 0.021 ± 0.010 |

- Scores do not transfer to an unseen attack family or source (A, B). This is expected to some degree: a model that never saw XSS is not supposed to detect it, and A and B change the attack family and the benign style at the same time, so they do not prove that the models learned source style.
- Scenario C changes only the benign style. The false positive rate rises by a factor of about 1.5 to 3 compared with validation (RF consistently the worst), which is a practical warning for a WAF facing traffic that differs from the training data.
- No model is consistently best across scenarios: the MLP has the highest AUC in A, the 1D-CNN in B. In A the 1D-CNN is at chance level (AUC range 0.38 to 0.59). The MLP's AUC of 0.78 in A comes with a recall of 0.004, i.e. the scores rank somewhat but the validation threshold misses almost everything. The 1D-CNN's recall in B varies from 0.001 to 0.30 across seeds, so the threshold is unstable there.

### Limitations
- **Weak performance on an unseen dataset.** On a separate set of SQL/JS fragments (1,105 rows) ROC-AUC is 0.77 ± 0.02 (RF), 0.51 ± 0.02 (MLP) and 0.65 ± 0.05 (1D-CNN) over five seeds (RF > 1D-CNN > MLP in every seed). Malicious recall there is 0.17 / 0.11 / 0.35 and FPR 0.04 / 0.004 / 0.089. This set labels SQL syntax, including ordinary analytical queries, as "malicious", so it does not measure attack detection cleanly. The attacks that all three models caught there were real ones (packed or obfuscated JavaScript).
- **Source confound.** Benign and malicious samples come from different sources with very different styles (names and addresses, Wikipedia HTML, synthetic SQL). A simple classifier predicts the benign source from the text with 77% accuracy, so part of the near-perfect test scores may reflect source differences rather than attack understanding.
- **Near-duplicate attack templates:** about 15% of test payloads (36% of malicious ones) have a training neighbor with cosine similarity of at least 0.9.
- **Small number of errors** (2 to 32 per model), five seeds for the main table and the cross-source test.
- **Plain numbers are missing from the data (label-conflict filter).** The filter removed 4,902 rows, but they come from only 4 skeleton groups (digits replaced by 0): 4,897 benign values such as `47209` or `23611263s` and 5 malicious-labeled ones (`1`, `0`, `1s`, `3.1E+017`, `#NAME?`, probably label errors). Without the filter the next deduplication step would have kept one row per group, so the dataset differs by only about 4 rows and the test scores are unaffected. However, the data contains no plain numbers at all. Scored on the removed benign rows (never seen in training; threshold from validation, 5 seeds), the Random Forest flags 60%, the MLP 66% and the 1D-CNN 23% (range 7% to 43%) of them as malicious, against about 1% FPR on validation. Numeric parameters are common in real traffic, so this is a practical weakness; it was not fixed (it would change the data preparation). Details: [`reports/label_conflict.txt`](reports/label_conflict.txt), code: `src/label_conflict.py`.
- The MLP uses feature scaling without mean-centering (to keep the TF-IDF matrix sparse), and the 1D-CNN truncates payloads at 213 characters (95th percentile of the training lengths).
- Not evaluated: real WAF traffic and adaptive attackers who craft payloads against the model.

## Data
Public Kaggle datasets (not redistributed here; check each dataset's license):
- `syedsaqlainhussain/sql-injection-dataset` (SQLiV3.csv)
- `syedsaqlainhussain/cross-site-scripting-xss-dataset-for-deep-learning`
- `evg3n1j/httpparamsdataset` (benign pool and a small lexical test set)

Download into `data/raw/<dataset-name>/` with the Kaggle CLI (`kaggle datasets download -d <slug> -p data/raw/<name> --unzip`).

## Pipeline
```
pip install -r requirements.txt
python src/prepare_data.py       # clean, deduplicate, stratified 70/15/15 split (seed 42) -> data/processed/
python src/test_similarity.py    # max cosine similarity of each test row to train
python src/make_obfuscated.py    # obfuscated variants of test payloads (evaluation only)
python src/rf_baseline.py        # Random Forest baseline, threshold chosen on validation
python src/mlp.py                # ANN-1: MLP on TF-IDF (PyTorch) -> reports/mlp_*
python src/cnn.py                # ANN-2: 1D-CNN on character sequences (PyTorch) -> reports/cnn_*
python src/compare.py            # comparison, bootstrap CIs and error analysis -> reports/comparison.txt, roc_pr_curves.png
python src/cross_source.py       # cross-source test (train on two sources, test on the third) -> reports/cross_source.txt
for s in 43 44 45 46; do python src/cross_source.py $s; done; python src/cross_source_summary.py   # 5-seed summary -> reports/cross_source_seeds.txt
python src/multi_seed.py         # 5-seed repeat of all three models -> reports/multi_seed.txt
python src/latency.py            # latency, throughput and model size -> reports/latency.txt
python src/label_conflict.py       # what the label-conflict filter removed and how the models score it -> reports/label_conflict.txt
python src/data_audit.py         # label-quality and normalization audit -> reports/data_audit.txt
```
`src/normalize.py` holds the shared normalization: iterative URL decoding and HTML unescaping, lowercasing and whitespace collapsing. Preprocessing statistics are fitted on the training set only.

## Notes
- Duplicates and near-duplicates are removed before splitting; remaining test-to-train similarity is reported separately.
- Decision thresholds are selected on validation data only; false positive rate is reported next to malicious precision and recall.
