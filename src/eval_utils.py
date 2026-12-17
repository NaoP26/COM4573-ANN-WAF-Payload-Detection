"""Shared evaluation: validation-based threshold + reports (same protocol as the Random Forest baseline)."""
import numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

def pick_threshold(y_val, p_val, max_fpr=0.01):
    """Max malicious recall on validation subject to FPR <= max_fpr (ties: higher threshold)."""
    ok = []
    for t in np.unique(p_val):
        pred = p_val >= t; fpr = (pred & (y_val == 0)).sum() / (y_val == 0).sum()
        if fpr <= max_fpr: ok.append((recall_score(y_val, pred), t))
    return max(ok, key=lambda x: (x[0], x[1]))[1]

def report(name, y, p, thr, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    yk, pk = y[m], p[m]; pred = pk >= thr
    tn, fp, fn, tp = confusion_matrix(yk, pred).ravel()
    s = (f"\n[{name}] n={m.sum()} malicious={yk.sum()}\n  ROC-AUC={roc_auc_score(yk, pk):.4f} PR-AUC={average_precision_score(yk, pk):.4f} "
         f"macro-F1={f1_score(yk, pred, average='macro'):.4f}\n  malicious precision={precision_score(yk, pred):.4f} "
         f"recall={recall_score(yk, pred):.4f} FPR={fp/(fp+tn):.4f}\n  confusion [[TN FP],[FN TP]] = [[{tn} {fp}],[{fn} {tp}]]")
    print(s); return s

def report_obfuscated(ob, p_ob, thr):
    pred = p_ob >= thr
    lines = ["\n[obfuscated test variants] technique: n_malicious, malicious recall, n_benign, FPR"]
    for t, g in ob.groupby("technique"):
        pr = pred[g.index]; m = g.label.values == 1
        lines.append(f"  {t:12s} {m.sum():5d}  recall={pr[m].mean():.4f}   {(~m).sum():5d}  FPR={pr[~m].mean():.4f}")
    s = "\n".join(lines); print(s); return s
