# WAF Payload Injection Detection: MLP and 1D-CNN vs. Random Forest

Semester project for **COM4573 – Artificial Neural Networks** (Ankara University, Faculty of Engineering, Department of Computer Engineering), Fall 2026–2027.

Binary detection of malicious HTTP payloads (SQL injection and XSS) versus benign payloads, to support Web Application Firewall filtering. Two ANN configurations (an MLP on TF-IDF character n-grams and a 1D-CNN on character sequences) are compared with a Random Forest baseline on the same train/validation/test split.

## Status
- [x] Data preparation, cleaning, leakage control, shared split
- [x] Random Forest baseline (TF-IDF char 2–5 grams)
- [x] ANN-1: MLP on TF-IDF (`src/mlp.py`)
- [x] ANN-2: 1D-CNN on character sequences (`src/cnn.py`)
- [x] Model comparison and error analysis (`src/compare.py` -> `reports/comparison.txt`)
- [ ] Final report

## Results

All three models use the same cleaned data (44,447 payloads, 37.5% malicious), the same stratified 70/15/15 split (seed 42) and the same threshold rule: the decision threshold is chosen on the validation set to maximize malicious recall subject to a false positive rate (FPR) of at most 1%.

| Model | Input | Test ROC-AUC | Test macro-F1 | Malicious precision | Malicious recall | FPR | False positives / false negatives |
|---|---|---|---|---|---|---|---|
| Random Forest (300 trees) | TF-IDF char 2-5-grams | 0.9999 | 0.9946 | 0.9874 | 0.9992 | 0.0077 | 32 / 2 |
| ANN-1: MLP | TF-IDF char 2-5-grams | 0.9996 | 0.9968 | 0.9948 | 0.9972 | 0.0031 | 13 / 7 |
| ANN-2: 1D-CNN | character sequences | 0.9999 | 0.9968 | 0.9944 | 0.9976 | 0.0034 | 14 / 6 |

Test set: 6,668 payloads (2,501 malicious). Full tables, bootstrap intervals and error analysis: [`reports/comparison.txt`](reports/comparison.txt). Curves: [`reports/roc_pr_curves.png`](reports/roc_pr_curves.png), [`reports/mlp_loss_curves.png`](reports/mlp_loss_curves.png), [`reports/cnn_loss_curves.png`](reports/cnn_loss_curves.png).

### Findings
- **The three models rank payloads equally well.** ROC-AUC and PR-AUC are nearly identical. The differences in the table come mostly from where the validation-selected threshold lands: the neural networks give fewer false alarms, the Random Forest misses fewer attacks. Bootstrap resampling supports this trade-off, but it does not show that one model is better overall.
- **The MLP and the 1D-CNN are statistically indistinguishable** on this test set. Because they differ in both architecture and input representation, their difference cannot be attributed to one of the two.
- **Results hold on a similarity-filtered test subset** (test payloads whose cosine similarity to the training set is below 0.9), so they do not rely only on near-duplicates.
- **Obfuscated variants** of the test payloads (single and double URL encoding, mixed case, HTML entities, SQL inline comments) are detected with recall of at least 0.997 by all models. This is largely an effect of the normalization step (iterative URL decoding, HTML unescaping, lowercasing), not of the models themselves.
- **Label noise:** the only two attacks missed by all three models are single words (`limit`, `bfilename`) that do not look like attacks, which suggests mislabeled samples in the source data.

### Cross-source test
To check whether high test scores reflect attack detection or the style of the data sources, each model was retrained on two sources and tested on the third (whole held-out source; vectorizer, vocabulary and threshold come from the training sources only). Details: [`reports/cross_source.txt`](reports/cross_source.txt), code: `src/cross_source.py`.

| Scenario (train → test) | Metric | RF | MLP | 1D-CNN |
|---|---|---|---|---|
| A: SQLi + benign names → XSS | ROC-AUC / malicious recall | 0.48 / 0.003 | 0.78 / 0.003 | 0.58 / 0.021 |
| B: XSS + benign names → SQLi | ROC-AUC / malicious recall | 0.62 / 0.008 | 0.46 / 0.007 | 0.78 / 0.130 |
| C: SQLi + XSS → unseen benign source | FPR (about 0.01 on validation) | 0.028 | 0.016 | 0.017 |

- Scores do not transfer to an unseen attack family or source (A, B). This is expected to some degree: a model that never saw XSS is not supposed to detect it, and A and B change the attack family and the benign style at the same time, so they do not prove that the models learned source style.
- Scenario C changes only the benign style. The false positive rate rises by a factor of about 1.6 to 2.8 compared with validation, which is a practical warning for a WAF facing traffic that differs from the training data.
- No model is consistently best across scenarios (single random seed).

### Limitations
- **Weak performance on an unseen dataset.** On a separate set of SQL/JS fragments (1,105 rows) ROC-AUC is 0.79 (RF), 0.49 (MLP) and 0.57 (1D-CNN). This set labels SQL syntax, including ordinary analytical queries, as "malicious", so it does not measure attack detection cleanly. The attacks that all three models caught there were real ones (packed or obfuscated JavaScript).
- **Source confound.** Benign and malicious samples come from different sources with very different styles (names and addresses, Wikipedia HTML, synthetic SQL). A simple classifier predicts the benign source from the text with 77% accuracy, so part of the near-perfect test scores may reflect source differences rather than attack understanding.
- **Near-duplicate attack templates:** about 15% of test payloads (36% of malicious ones) have a training neighbor with cosine similarity of at least 0.9.
- **Small number of errors** (2 to 32 per model), a single random seed, and a label-conflict filter whose effect was not measured.
- The MLP uses feature scaling without mean-centering (to keep the TF-IDF matrix sparse), and the 1D-CNN truncates payloads at 213 characters (95th percentile of the training lengths).
- Not evaluated: real WAF traffic, latency, and adaptive attackers who craft payloads against the model.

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
python src/data_audit.py         # label-quality and normalization audit -> reports/data_audit.txt
```
`src/normalize.py` holds the shared normalization: iterative URL decoding and HTML unescaping, lowercasing and whitespace collapsing. Preprocessing statistics are fitted on the training set only.

## Notes
- Duplicates and near-duplicates are removed before splitting; remaining test-to-train similarity is reported separately.
- Decision thresholds are selected on validation data only; false positive rate is reported next to malicious precision and recall.
