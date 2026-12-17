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
python src/data_audit.py         # label-quality and normalization audit -> reports/data_audit.txt
```
`src/normalize.py` holds the shared normalization: iterative URL decoding and HTML unescaping, lowercasing and whitespace collapsing. Preprocessing statistics are fitted on the training set only.

## Notes
- Duplicates and near-duplicates are removed before splitting; remaining test-to-train similarity is reported separately.
- Decision thresholds are selected on validation data only; false positive rate is reported next to malicious precision and recall.
