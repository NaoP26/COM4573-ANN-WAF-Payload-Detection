"""Random Forest baseline on TF-IDF char n-grams (2-5), per proposal. Threshold chosen on validation."""
import html, re, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

SEED = 42
D = Path(__file__).resolve().parents[1] / "data/processed"
from normalize import norm

tr, va, te, rb = (pd.read_csv(D/f"{n}.csv", keep_default_na=False) for n in ("train", "val", "test", "robustness_lexical"))
vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=200_000, sublinear_tf=True)
X = {"train": vec.fit_transform(tr.text.map(norm))}           # fitted on train only
for n, df in (("val", va), ("test", te), ("rob", rb)): X[n] = vec.transform(df.text.map(norm))
y = {"train": tr.label.values, "val": va.label.values, "test": te.label.values, "rob": rb.label.values}

best = None
for n_est in (100, 300):                                       # small search, selected on validation PR-AUC
    rf = RandomForestClassifier(n_estimators=n_est, n_jobs=-1, random_state=SEED).fit(X["train"], y["train"])
    ap = average_precision_score(y["val"], rf.predict_proba(X["val"])[:, 1])
    print(f"n_estimators={n_est}: val PR-AUC={ap:.4f}")
    if best is None or ap > best[0]: best = (ap, n_est, rf)
_, n_est, rf = best; print("selected n_estimators =", n_est)

p = {k: rf.predict_proba(X[k])[:, 1] for k in ("val", "test", "rob")}
p["ob"] = rf.predict_proba(vec.transform(pd.read_csv(D/"robustness_obfuscated.csv", keep_default_na=False).text.map(norm)))[:, 1]
R = D.parents[1]/"reports"; R.mkdir(exist_ok=True); np.savez(R/"rf_probs.npz", **p)   # saved for the model comparison
# threshold on validation: max malicious recall subject to FPR <= 1%
cand = np.unique(p["val"]); ok = []
for t in cand:
    pred = p["val"] >= t; fpr = (pred & (y["val"] == 0)).sum() / (y["val"] == 0).sum()
    if fpr <= 0.01: ok.append((recall_score(y["val"], pred), -t, t))
thr = max(ok)[2]; print(f"threshold (val, FPR<=1%): {thr:.3f}")

SIM = 0.9
low = pd.read_csv(D/"test_maxsim.csv").max_sim.values < SIM    # test rows NOT near-duplicates of train

def report(k, name, mask=None):
    m = np.ones(len(y[k]), bool) if mask is None else mask
    yk, pk = y[k][m], p[k][m]
    pred = pk >= thr; tn, fp, fn, tp = confusion_matrix(yk, pred).ravel()
    print(f"\n[{name}] n={m.sum()} malicious={yk.sum()}\n  ROC-AUC={roc_auc_score(yk, pk):.4f} PR-AUC={average_precision_score(yk, pk):.4f} "
          f"macro-F1={f1_score(yk, pred, average='macro'):.4f}\n  malicious precision={precision_score(yk, pred):.4f} "
          f"recall={recall_score(yk, pred):.4f} FPR={fp/(fp+tn):.4f}\n  confusion [[TN FP],[FN TP]] = [[{tn} {fp}],[{fn} {tp}]]")
report("val", "validation"); report("test", "TEST"); report("test", f"TEST, similarity-filtered (max cosine to train < {SIM})", low); report("rob", "unseen obfuscated/lexical set")

# --- obfuscated variants of test payloads (per technique), same model/threshold ---
ob = pd.read_csv(D/"robustness_obfuscated.csv", keep_default_na=False)
pob = rf.predict_proba(vec.transform(ob.text.map(norm)))[:, 1] >= thr
print("\n[obfuscated test variants] technique: n_malicious, malicious recall, n_benign, FPR")
for t, g in ob.groupby("technique"):
    pr = pob[g.index]; m = g.label.values == 1
    print(f"  {t:12s} {m.sum():5d}  recall={pr[m].mean():.4f}   {(~m).sum():5d}  FPR={pr[~m].mean():.4f}")
