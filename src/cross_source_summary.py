"""Aggregate cross-source results over seeds 42-46 (reads reports/cross_source*.txt) -> reports/cross_source_seeds.txt"""
import re
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / "reports"
files = {42: "cross_source.txt", **{s: f"cross_source_seed{s}.txt" for s in (43, 44, 45, 46)}}
data = {}  # (scenario letter, model) -> list of rows (auc, recall, fpr)
for seed, f in files.items():
    scen = None
    for line in (R / f).read_text(encoding="utf-8").splitlines():
        m = re.match(r"===== Scenario ([ABC])", line)
        if m: scen = m.group(1); continue
        m = re.match(r"(RF|MLP|1D-CNN)\s+(.*)", line)
        if m and scen:
            t = m.group(2).split("(")[0].split()
            g = lambda x: float("nan") if x == "n/a" else float(x)
            data.setdefault((scen, m.group(1)), []).append((g(t[0]), g(t[4]), g(t[5])))
out = []; w = lambda s: (out.append(s), print(s))
w("Cross-source test over 5 model seeds (42-46): mean +- std  [min - max]")
for sc, label, cols in (("A", "A: sqliv3+httpparams -> xss_dl", (0, 1)), ("B", "B: xss_dl+httpparams -> sqliv3", (0, 1)), ("C", "C: sqliv3+xss_dl -> httpparams (benign only)", (2,))):
    w(f"\n{label}")
    for m in ("RF", "MLP", "1D-CNN"):
        a = np.array(data[(sc, m)]); parts = []
        for c, n in zip((0, 1, 2), ("ROC-AUC", "recall", "FPR")):
            if c in cols: parts.append(f"{n} {a[:, c].mean():.3f} +- {a[:, c].std(ddof=1):.3f} [{a[:, c].min():.3f} - {a[:, c].max():.3f}]")
        w(f"  {m:7s} " + " | ".join(parts))
(R / "cross_source_seeds.txt").write_text("\n".join(out), encoding="utf-8")
