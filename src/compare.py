"""Model comparison + error analysis (RF vs MLP vs 1D-CNN) from saved probabilities. Writes reports/comparison.txt and roc_pr_curves.png."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from eval_utils import pick_threshold

ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data/processed"; R = ROOT/"reports"
te = pd.read_csv(D/"test.csv", keep_default_na=False); va = pd.read_csv(D/"val.csv", keep_default_na=False)
rb = pd.read_csv(D/"robustness_lexical.csv", keep_default_na=False); ob = pd.read_csv(D/"robustness_obfuscated.csv", keep_default_na=False)
low = pd.read_csv(D/"test_maxsim.csv").max_sim.values < 0.9
yv, yt, yr = va.label.values, te.label.values, rb.label.values
M = {"RF": "rf", "MLP": "mlp", "1D-CNN": "cnn"}
P = {m: dict(np.load(R/f"{f}_probs.npz")) for m, f in M.items()}
def thr_rf(y, p):  # same rule the RF baseline used (ties -> smaller threshold)
    ok = [(recall_score(y, p >= t), -t, t) for t in np.unique(p) if ((p >= t) & (y == 0)).sum() / (y == 0).sum() <= 0.01]
    return max(ok)[2]
T = {"RF": thr_rf(yv, P["RF"]["val"]), "MLP": pick_threshold(yv, P["MLP"]["val"]), "1D-CNN": pick_threshold(yv, P["1D-CNN"]["val"])}
out = []; w = lambda s="": (out.append(s), print(s))
w("Thresholds (selected on validation, max recall at FPR<=1%): " + ", ".join(f"{m}={t:.4f}" for m, t in T.items()))

def stats(y, p, t):
    pr = p >= t; tn, fp, fn, tp = confusion_matrix(y, pr, labels=[0, 1]).ravel()
    return dict(rocauc=roc_auc_score(y, p), prauc=average_precision_score(y, p), f1=f1_score(y, pr, average="macro"),
                prec=precision_score(y, pr, zero_division=0), rec=recall_score(y, pr), fpr=fp / (fp + tn), fp=fp, fn=fn)
def table(title, y, key, mask=None):
    w(f"\n== {title} ==")
    w(f"{'model':8s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'macroF1':>8s} {'prec':>7s} {'recall':>7s} {'FPR':>7s} {'FP':>5s} {'FN':>5s}")
    for m in M:
        p = P[m][key]; yy = y
        if mask is not None: p, yy = p[mask], y[mask]
        s = stats(yy, p, T[m])
        w(f"{m:8s} {s['rocauc']:8.4f} {s['prauc']:8.4f} {s['f1']:8.4f} {s['prec']:7.4f} {s['rec']:7.4f} {s['fpr']:7.4f} {s['fp']:5d} {s['fn']:5d}")
table("TEST", yt, "test"); table("TEST, similarity-filtered (max cosine < 0.9)", yt, "test", low); table("UNSEEN LEXICAL SET", yr, "rob")

w("\n== OBFUSCATED VARIANTS: malicious recall (FPR in brackets) ==")
w(f"{'technique':12s} " + " ".join(f"{m:>16s}" for m in M))
for t, g in ob.groupby("technique"):
    row = []
    for m in M:
        pr = P[m]["ob"][g.index] >= T[m]; mal = g.label.values == 1
        row.append(f"{pr[mal].mean():.4f} ({pr[~mal].mean():.4f})")
    w(f"{t:12s} " + " ".join(f"{r:>16s}" for r in row))

# ---- bootstrap uncertainty on the test set ----
rng = np.random.default_rng(42); B = 1000; n = len(yt); idx = rng.integers(0, n, (B, n))
def boot(m):
    pr = P[m]["test"] >= T[m]; f1, fpr, rec = [], [], []
    for i in idx:
        yy, pp = yt[i], pr[i]; neg = (yy == 0).sum(); pos = (yy == 1).sum()
        fpr.append(((pp) & (yy == 0)).sum() / neg); rec.append((pp & (yy == 1)).sum() / pos)
        f1.append(f1_score(yy, pp, average="macro"))
    return np.array(f1), np.array(fpr), np.array(rec)
BS = {m: boot(m) for m in M}
w("\n== BOOTSTRAP 95% CI on TEST (1000 resamples) ==")
for m in M:
    f1, fpr, rec = BS[m]; c = lambda a: f"{a.mean():.4f} [{np.percentile(a,2.5):.4f}, {np.percentile(a,97.5):.4f}]"
    w(f"{m:8s} macro-F1 {c(f1)}   FPR {c(fpr)}   recall {c(rec)}")
w("Paired differences (same resamples), share of resamples where first model is better:")
for a, b in (("MLP", "RF"), ("1D-CNN", "RF"), ("1D-CNN", "MLP")):
    w(f"  {a} vs {b}: macro-F1 higher in {(BS[a][0] > BS[b][0]).mean():.1%}; FPR lower in {(BS[a][1] < BS[b][1]).mean():.1%}; recall higher in {(BS[a][2] > BS[b][2]).mean():.1%}")

# ---- error analysis on TEST ----
E = {m: P[m]["test"] >= T[m] for m in M}; wrong = {m: E[m] != (yt == 1) for m in M}
w("\n== ERROR ANALYSIS (TEST) ==")
for kind, lab in (("False positives (benign flagged)", 0), ("False negatives (attacks missed)", 1)):
    w(f"\n{kind}:")
    s = {m: set(np.where(wrong[m] & (yt == lab))[0]) for m in M}
    w("  counts: " + ", ".join(f"{m}={len(v)}" for m, v in s.items()))
    w(f"  made by all three: {len(s['RF'] & s['MLP'] & s['1D-CNN'])}; only RF: {len(s['RF'] - s['MLP'] - s['1D-CNN'])}; "
      f"only MLP: {len(s['MLP'] - s['RF'] - s['1D-CNN'])}; only 1D-CNN: {len(s['1D-CNN'] - s['RF'] - s['MLP'])}")
    w("  by source: " + "; ".join(f"{m}: " + ", ".join(f"{k}={v}" for k, v in te.source[list(s[m])].value_counts().items()) for m in M))
    w("  base rate of that class by source: " + ", ".join(f"{k}={v}" for k, v in te.source[yt == lab].value_counts().items()))
    allm = sorted(s["RF"] & s["MLP"] & s["1D-CNN"])[:8]
    w("  examples missed/flagged by all three models:")
    for i in allm: w("    - " + te.text[i][:110].replace("\n", " "))
    anym = sorted((s["RF"] | s["MLP"] | s["1D-CNN"]) - (s["RF"] & s["MLP"] & s["1D-CNN"]))[:6]
    w("  examples where models disagree (model that erred): ")
    for i in anym: w(f"    - [{','.join(m for m in M if i in s[m])}] " + te.text[i][:100].replace("\n", " "))
w("\nPer-source FPR / recall on TEST:")
for src, g in te.groupby("source"):
    ii = g.index.values
    for m in M:
        neg, pos = (yt[ii] == 0), (yt[ii] == 1)
        r = f"recall={E[m][ii][pos].mean():.4f} (n={pos.sum()})" if pos.sum() else "recall=n/a (no malicious)"
        w(f"  {src:11s} {m:7s} FPR={E[m][ii][neg].mean():.4f} (n={neg.sum()})  {r}")

w("\n== UNSEEN LEXICAL SET: error analysis ==")
Er = {m: P[m]["rob"] >= T[m] for m in M}
caught = {m: set(np.where(Er[m] & (yr == 1))[0]) for m in M}; allpos = np.where(yr == 1)[0]
w(f"malicious: {len(allpos)}; caught by RF/MLP/CNN: " + "/".join(str(len(caught[m])) for m in M) +
  f"; caught by none: {len(set(allpos) - caught['RF'] - caught['MLP'] - caught['1D-CNN'])}; by all: {len(caught['RF'] & caught['MLP'] & caught['1D-CNN'])}")
w("examples of malicious fragments missed by all three:")
for i in sorted(set(allpos) - caught["RF"] - caught["MLP"] - caught["1D-CNN"])[:10]: w("    - " + rb.text[i][:110].replace("\n", " "))
w("examples caught by all three:")
for i in sorted(caught["RF"] & caught["MLP"] & caught["1D-CNN"])[:5]: w("    - " + rb.text[i][:110].replace("\n", " "))
w("benign flagged (FP) by at least two models:")
fps = [set(np.where(Er[m] & (yr == 0))[0]) for m in M]
two = sorted({i for i in set().union(*fps) if sum(i in f for f in fps) >= 2})
w(f"  count: {len(two)}")
for i in two[:8]: w("    - " + rb.text[i][:110].replace("\n", " "))
(R/"comparison.txt").write_text("\n".join(out), encoding="utf-8")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for m in M:
    f, t_, _ = roc_curve(yt, P[m]["test"]); ax[0].plot(f, t_, label=m)
    pr, rc, _ = precision_recall_curve(yt, P[m]["test"]); ax[1].plot(rc, pr, label=m)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)", xlim=(0, .05), ylim=(.95, 1.001))
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)", xlim=(.95, 1.001), ylim=(.95, 1.001))
ax[0].legend(); plt.tight_layout(); plt.savefig(R/"roc_pr_curves.png", dpi=150)
