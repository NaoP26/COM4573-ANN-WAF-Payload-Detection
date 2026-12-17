"""Effect of the label-conflict filter in prepare_data.py.
The filter drops every row whose skeleton (digits->0, whitespace removed, normalized) occurs with both labels.
Step 1: inspect which rows were dropped. Step 2: score the dropped rows with models trained on the filtered train set
(never seen in training), using the validation-selected threshold (max recall s.t. val FPR<=1%).
Output: reports/label_conflict.txt. Usage: python src/label_conflict.py [seed ...]  (default 42 43 44 45 46)"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT/"data/raw"; R = ROOT/"reports"
seeds = [int(a) for a in sys.argv[1:]] or [42, 43, 44, 45, 46]
sys.argv = [sys.argv[0], str(seeds[0])]
# reuse model code (run_rf/run_mlp/run_cnn, data loading) from cross_source.py, everything before the scenario loop
src = (ROOT/"src/cross_source.py").read_text(encoding="utf-8").split("SCEN = ")[0]
g = {"__file__": str(ROOT/"src/cross_source.py"), "__name__": "cs"}; sys.path.insert(0, str(ROOT/"src")); exec(compile(src, "cross_source.py", "exec"), g)
from normalize import norm

def read(p, **kw):
    for enc in ("utf-8", "utf-16", "latin-1"):
        try: return pd.read_csv(p, encoding=enc, **kw)
        except Exception: pass
sq = read(RAW/"sql-injection-dataset/SQLiV3.csv", usecols=[0, 1], engine="python", on_bad_lines="skip"); sq.columns = ["text", "label"]
sq["label"] = pd.to_numeric(sq.label, errors="coerce"); sq = sq[sq.label.isin([0, 1]) & sq.text.notna()].assign(source="sqliv3")
xs = read(RAW/"cross-site-scripting-xss-dataset-for-deep-learning/XSS_dataset.csv", usecols=["Sentence", "Label"]); xs.columns = ["text", "label"]; xs = xs[xs.text.notna()].assign(source="xss_dl")
hp = read(RAW/"httpparamsdataset/payload_full.csv"); hp = hp[hp.attack_type == "norm"][["payload"]].rename(columns={"payload": "text"}); hp = hp[hp.text.notna()].assign(label=0, source="httpparams")
df = pd.concat([sq, xs, hp], ignore_index=True); df["text"] = df.text.astype(str); df["label"] = df.label.astype(int); df = df[df.text.str.strip().str.len() > 0]
df["k"] = df.text.map(lambda s: re.sub(r"\s+", "", re.sub(r"\d+", "0", norm(s)))); d = df.drop_duplicates(["text", "label"])
nl = d.groupby("k").label.nunique(); bad = nl[nl > 1].index; cf = d[d.k.isin(bad)].reset_index(drop=True)
cf["n"] = cf.text.map(norm)

out = []; w = lambda s="": (out.append(s), print(s, flush=True))
w("== Step 1: what the label-conflict filter removed ==")
w(f"{len(cf)} rows in {len(bad)} skeleton groups (after exact-duplicate removal); malicious-labeled: {int(cf.label.sum())}, benign-labeled: {int((cf.label==0).sum())}")
for k, r in cf.groupby("k"):
    w(f"  skeleton {k!r}: {len(r)} rows, malicious={int(r.label.sum())}; sources {dict(r.groupby('source').size())}")
    w(f"     benign examples: {[t[:30] for t in r[r.label==0].text.head(4)]}   malicious-labeled: {[t[:30] for t in r[r.label==1].text.head(5)]}")
w("Without the filter, the next step (skeleton dedup) would keep one row per skeleton, so the filter changes the dataset by about "
  f"{len(bad)} rows; its practical effect is that pure numbers and similar 'digit-only' benign values are absent from train/val/test.")

w("\n== Step 2: models trained on the filtered data, scored on the removed rows (never seen) ==")
ben = cf[cf.label == 0].reset_index(drop=True); mal = cf[cf.label == 1].reset_index(drop=True)
w(f"benign removed rows: {len(ben)}; malicious-labeled removed rows: {len(mal)} -> {list(mal.text)}")
tr0, va0 = g["tr0"], g["va0"]
res = {m: [] for m in ("RF", "MLP", "1D-CNN")}; probs = {m: [] for m in res}
ho = pd.concat([ben, mal], ignore_index=True); y = ho.label.values
for s in seeds:
    g["SEED"] = s
    for m, fn in (("RF", g["run_rf"]), ("MLP", g["run_mlp"]), ("1D-CNN", g["run_cnn"])):
        pv, ph = fn(tr0, va0, ho)
        if m == "RF":
            ok = [(((pv >= t) & (va0.label.values == 1)).sum() / (va0.label.values == 1).sum(), -t, t) for t in np.unique(pv)
                  if ((pv >= t) & (va0.label.values == 0)).sum() / (va0.label.values == 0).sum() <= 0.01]; thr = max(ok)[2]
        else: thr = g["pick_threshold"](va0.label.values, pv)
        res[m].append((s, thr, (ph[y == 0] >= thr).mean(), int((ph[y == 1] >= thr).sum()))); probs[m].append(ph)
        w(f"seed {s} {m:7s} thr {thr:.3f}  flagged benign removed rows: {res[m][-1][2]:.4f} ({int((ph[y==0]>=thr).sum())}/{len(ben)});  malicious-labeled flagged: {res[m][-1][3]}/{len(mal)}")
w("\nSummary over seeds (FPR on the removed benign rows; validation FPR is about 0.01):")
for m, r in res.items():
    a = np.array([x[2] for x in r]); w(f"  {m:7s} {a.mean():.4f} +- {a.std(ddof=1) if len(a)>1 else 0:.4f}  [{a.min():.4f} - {a.max():.4f}]   malicious-labeled flagged (mean) {np.mean([x[3] for x in r]):.1f}/{len(mal)}")
w("\nFPR on removed benign rows by group (skeleton), mean over seeds and models' own thresholds:")
for k in ho[ho.label == 0].k.unique():
    idx = np.where((y == 0) & (ho.k.values == k))[0]
    line = f"  {k!r:12s} n={len(idx):5d} "
    for m in res:
        f = np.mean([(probs[m][i][idx] >= res[m][i][1]).mean() for i in range(len(seeds))]); line += f" {m} {f:.3f}"
    w(line)
(R/"label_conflict.txt").write_text("\n".join(out), encoding="utf-8")
