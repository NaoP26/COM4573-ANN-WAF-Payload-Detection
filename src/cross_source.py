"""Cross-source evaluation: do the models learn attacks, or the style of the data source?
Scenarios (train sources -> held-out source, whole held-out source is test):
  A: sqliv3 + httpparams -> xss_dl       (unseen attack family + unseen benign style)
  B: xss_dl + httpparams -> sqliv3       (unseen attack family + unseen benign style)
  C: sqliv3 + xss_dl     -> httpparams   (benign-only: unseen benign style, FPR only)
Vectorizer, vocabulary and decision threshold (max recall s.t. val FPR<=1%) come from the training sources only.
Same models/hyper-parameters as rf_baseline.py, mlp.py and cnn.py."""
import copy, random, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from normalize import norm
from eval_utils import pick_threshold

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42; ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data/processed"; R = ROOT/"reports"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rd = lambda n: pd.read_csv(D/f"{n}.csv", keep_default_na=False)
tr0, va0, te0 = rd("train"), rd("val"), rd("test"); allrows = pd.concat([tr0, va0, te0], ignore_index=True)
for df in (tr0, va0, allrows): df["n"] = df.text.map(norm)
out = []; w = lambda s="": (out.append(s), print(s, flush=True))
def seed_all(): random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

def fit_net(net, make_batch, n_train, ytr, val_fn, yval):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss(); yt_ = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    best, bad = (1e9, None), 0
    for ep in range(40):
        net.train(); perm = np.random.permutation(n_train)
        for i in range(0, n_train, 256):
            b = perm[i:i+256]; opt.zero_grad(); bce(net(make_batch(b)).squeeze(1), yt_[b]).backward(); opt.step()
        vl = log_loss(yval, np.clip(val_fn(), 1e-7, 1 - 1e-7))
        if vl < best[0]: best, bad = (vl, copy.deepcopy(net.state_dict())), 0
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(best[1]); return net

def run_rf(tr, va, ho):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=200_000, sublinear_tf=True)
    Xt = vec.fit_transform(tr.n); rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED).fit(Xt, tr.label.values)
    return rf.predict_proba(vec.transform(va.n))[:, 1], rf.predict_proba(vec.transform(ho.n))[:, 1]

def run_mlp(tr, va, ho):
    seed_all(); vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=200_000, sublinear_tf=True)
    Xt = vec.fit_transform(tr.n); sc = StandardScaler(with_mean=False).fit(Xt)
    Xt, Xv, Xh = sc.transform(Xt), sc.transform(vec.transform(va.n)), sc.transform(vec.transform(ho.n)); F = Xt.shape[1]
    net = nn.Sequential(nn.Linear(F, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    dense = lambda X, i: torch.from_numpy(X[i].toarray().astype(np.float32)).to(dev)
    def pred(X):
        net.eval(); o = []
        with torch.no_grad():
            for i in range(0, X.shape[0], 1024): o.append(torch.sigmoid(net(dense(X, np.arange(i, min(i + 1024, X.shape[0]))))).squeeze(1).cpu().numpy())
        return np.concatenate(o)
    fit_net(net, lambda b: dense(Xt, b), Xt.shape[0], tr.label.values, lambda: pred(Xv), va.label.values)
    return pred(Xv), pred(Xh)

class CNN(nn.Module):
    def __init__(s, V):
        super().__init__(); s.emb = nn.Embedding(V, 128, padding_idx=0); s.c1 = nn.Conv1d(128, 64, 3); s.c2 = nn.Conv1d(64, 128, 3)
        s.pool = nn.MaxPool1d(2); s.fc = nn.Linear(128, 64); s.drop = nn.Dropout(0.4); s.out = nn.Linear(64, 1)
    def forward(s, x):
        h = s.pool(torch.relu(s.c1(s.emb(x).transpose(1, 2)))); h = torch.relu(s.c2(h)).amax(dim=2); return s.out(s.drop(torch.relu(s.fc(h))))

def run_cnn(tr, va, ho):
    seed_all(); cnt = Counter("".join(tr.n)); vocab = {c: i + 2 for i, c in enumerate(c for c, k in cnt.items() if k >= 2)}
    L = int(min(np.percentile(tr.n.str.len(), 95), 512))
    def enc(series):
        X = np.zeros((len(series), L), dtype=np.int64)
        for i, s in enumerate(series):
            ids = [vocab.get(c, 1) for c in s[:L]]; X[i, :len(ids)] = ids
        return torch.from_numpy(X)
    Xt, Xv, Xh = enc(tr.n), enc(va.n), enc(ho.n); net = CNN(len(vocab) + 2).to(dev)
    def pred(X):
        net.eval(); o = []
        with torch.no_grad():
            for i in range(0, len(X), 1024): o.append(torch.sigmoid(net(X[i:i+1024].to(dev))).squeeze(1).cpu().numpy())
        return np.concatenate(o)
    fit_net(net, lambda b: Xt[b].to(dev), len(Xt), tr.label.values, lambda: pred(Xv), va.label.values)
    return pred(Xv), pred(Xh)

SCEN = {"A: train sqliv3+httpparams -> test xss_dl": ({"sqliv3", "httpparams"}, "xss_dl"),
        "B: train xss_dl+httpparams -> test sqliv3": ({"xss_dl", "httpparams"}, "sqliv3"),
        "C: train sqliv3+xss_dl -> test httpparams (benign only)": ({"sqliv3", "xss_dl"}, "httpparams")}
for name, (src, held) in SCEN.items():
    tr, va = tr0[tr0.source.isin(src)].reset_index(drop=True), va0[va0.source.isin(src)].reset_index(drop=True)
    ho = allrows[allrows.source == held].reset_index(drop=True); y = ho.label.values
    w(f"\n===== Scenario {name} =====\ntrain n={len(tr)}, val n={len(va)}, held-out n={len(ho)} (malicious={y.sum()}), "
      f"held-out text overlap with training texts: {ho.n.isin(set(tr.n)).mean():.1%}")
    w(f"{'model':8s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'macroF1':>8s} {'prec':>7s} {'recall':>7s} {'FPR':>7s}   (threshold from training-source validation: val FPR / thr)")
    for m, fn in (("RF", run_rf), ("MLP", run_mlp), ("1D-CNN", run_cnn)):
        pv, ph = fn(tr, va, ho)
        if m == "RF":   # same tie rule as the RF baseline
            ok = [(recall_score(va.label.values, pv >= t), -t, t) for t in np.unique(pv) if ((pv >= t) & (va.label.values == 0)).sum() / (va.label.values == 0).sum() <= 0.01]; thr = max(ok)[2]
        else: thr = pick_threshold(va.label.values, pv)
        pr = ph >= thr; neg = y == 0; fpr = pr[neg].mean(); vfpr = ((pv >= thr) & (va.label.values == 0)).sum() / (va.label.values == 0).sum()
        if y.sum() == 0: w(f"{m:8s} {'n/a':>8s} {'n/a':>8s} {'n/a':>8s} {'n/a':>7s} {'n/a':>7s} {fpr:7.4f}   ({vfpr:.4f} / {thr:.3f})")
        else: w(f"{m:8s} {roc_auc_score(y, ph):8.4f} {average_precision_score(y, ph):8.4f} {f1_score(y, pr, average='macro'):8.4f} "
                f"{precision_score(y, pr, zero_division=0):7.4f} {recall_score(y, pr):7.4f} {fpr:7.4f}   ({vfpr:.4f} / {thr:.3f})")
(R/("cross_source.txt" if SEED == 42 else f"cross_source_seed{SEED}.txt")).write_text("\n".join(out), encoding="utf-8")
