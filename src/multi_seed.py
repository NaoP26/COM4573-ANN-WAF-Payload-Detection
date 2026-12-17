"""Repeat RF, MLP and 1D-CNN with several model seeds (split fixed, as in the proposal). Reports mean +- std.
Per seed: threshold chosen on validation (max recall s.t. FPR<=1%), then test metrics, similarity-filtered test metrics
and the unseen lexical set. Writes reports/multi_seed.txt"""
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

SEEDS = [42, 43, 44, 45, 46]
ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data/processed"; R = ROOT/"reports"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rd = lambda n: pd.read_csv(D/f"{n}.csv", keep_default_na=False)
tr, va, te, rb = rd("train"), rd("val"), rd("test"), rd("robustness_lexical")
low = pd.read_csv(D/"test_maxsim.csv").max_sim.values < 0.9
for df in (tr, va, te, rb): df["n"] = df.text.map(norm)
y = {"val": va.label.values, "test": te.label.values, "rob": rb.label.values}
sets = {"val": va.n, "test": te.n, "rob": rb.n}
out = []; w = lambda s="": (out.append(s), print(s, flush=True))

def fit_net(net, make_batch, n_train, ytr, val_fn, yval):
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss(); yt_ = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    best, bad, ep_best = (1e9, None), 0, 0
    for ep in range(1, 41):
        net.train(); perm = np.random.permutation(n_train)
        for i in range(0, n_train, 256):
            b = perm[i:i+256]; opt.zero_grad(); bce(net(make_batch(b)).squeeze(1), yt_[b]).backward(); opt.step()
        vl = log_loss(yval, np.clip(val_fn(), 1e-7, 1 - 1e-7))
        if vl < best[0]: best, bad, ep_best = (vl, copy.deepcopy(net.state_dict())), 0, ep
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(best[1]); return ep_best

def seed_all(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
def tfidf(): return TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=200_000, sublinear_tf=True)
VEC = tfidf(); XTR = VEC.fit_transform(tr.n)                        # deterministic, fitted on train only
XS = {k: VEC.transform(v) for k, v in sets.items()}; SC = StandardScaler(with_mean=False).fit(XTR)
XSS = {k: SC.transform(v) for k, v in XS.items()}; XTRS = SC.transform(XTR)

def run_rf(seed):
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed).fit(XTR, tr.label.values)
    return {k: rf.predict_proba(XS[k])[:, 1] for k in sets}, None
def run_mlp(seed):
    seed_all(seed); F = XTRS.shape[1]
    net = nn.Sequential(nn.Linear(F, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    dense = lambda X, i: torch.from_numpy(X[i].toarray().astype(np.float32)).to(dev)
    def pred(X):
        net.eval(); o = []
        with torch.no_grad():
            for i in range(0, X.shape[0], 1024): o.append(torch.sigmoid(net(dense(X, np.arange(i, min(i + 1024, X.shape[0]))))).squeeze(1).cpu().numpy())
        return np.concatenate(o)
    ep = fit_net(net, lambda b: dense(XTRS, b), XTRS.shape[0], tr.label.values, lambda: pred(XSS["val"]), y["val"])
    return {k: pred(XSS[k]) for k in sets}, ep

cnt = Counter("".join(tr.n)); VOC = {c: i + 2 for i, c in enumerate(c for c, k in cnt.items() if k >= 2)}; L = int(min(np.percentile(tr.n.str.len(), 95), 512))
def enc(series):
    X = np.zeros((len(series), L), dtype=np.int64)
    for i, s in enumerate(series):
        ids = [VOC.get(c, 1) for c in s[:L]]; X[i, :len(ids)] = ids
    return torch.from_numpy(X)
XT, XC = enc(tr.n), {k: enc(v) for k, v in sets.items()}
class CNN(nn.Module):
    def __init__(s, V):
        super().__init__(); s.emb = nn.Embedding(V, 128, padding_idx=0); s.c1 = nn.Conv1d(128, 64, 3); s.c2 = nn.Conv1d(64, 128, 3)
        s.pool = nn.MaxPool1d(2); s.fc = nn.Linear(128, 64); s.drop = nn.Dropout(0.4); s.out = nn.Linear(64, 1)
    def forward(s, x):
        h = s.pool(torch.relu(s.c1(s.emb(x).transpose(1, 2)))); h = torch.relu(s.c2(h)).amax(dim=2); return s.out(s.drop(torch.relu(s.fc(h))))
def run_cnn(seed):
    seed_all(seed); net = CNN(len(VOC) + 2).to(dev)
    def pred(X):
        net.eval(); o = []
        with torch.no_grad():
            for i in range(0, len(X), 1024): o.append(torch.sigmoid(net(X[i:i+1024].to(dev))).squeeze(1).cpu().numpy())
        return np.concatenate(o)
    ep = fit_net(net, lambda b: XT[b].to(dev), len(XT), tr.label.values, lambda: pred(XC["val"]), y["val"])
    return {k: pred(XC[k]) for k in sets}, ep

def metrics(yy, p, thr):
    pr = p >= thr; neg = yy == 0
    return dict(auc=roc_auc_score(yy, p), prauc=average_precision_score(yy, p), f1=f1_score(yy, pr, average="macro"),
                prec=precision_score(yy, pr, zero_division=0), rec=recall_score(yy, pr), fpr=pr[neg].mean(), fp=int((pr & neg).sum()), fn=int((~pr & ~neg).sum()))
def rf_thr(yv, pv):
    ok = [(recall_score(yv, pv >= t), -t, t) for t in np.unique(pv) if ((pv >= t) & (yv == 0)).sum() / (yv == 0).sum() <= 0.01]; return max(ok)[2]

R_ = {m: [] for m in ("RF", "MLP", "1D-CNN")}
for seed in SEEDS:
    for m, fn in (("RF", run_rf), ("MLP", run_mlp), ("1D-CNN", run_cnn)):
        p, ep = fn(seed); thr = rf_thr(y["val"], p["val"]) if m == "RF" else pick_threshold(y["val"], p["val"])
        r = {"thr": thr, "ep": ep, "test": metrics(y["test"], p["test"], thr), "filt": metrics(y["test"][low], p["test"][low], thr),
             "rob": metrics(y["rob"], p["rob"], thr)}
        R_[m].append(r); t = r["test"]
        w(f"seed {seed} {m:7s} thr={thr:.3f} best_epoch={ep} | test AUC={t['auc']:.4f} F1={t['f1']:.4f} prec={t['prec']:.4f} rec={t['rec']:.4f} FPR={t['fpr']:.4f} FP/FN={t['fp']}/{t['fn']} | lexical AUC={r['rob']['auc']:.3f} rec={r['rob']['rec']:.3f}")

ms = lambda xs: f"{np.mean(xs):.4f} ± {np.std(xs, ddof=1):.4f}"
w(f"\n===== MEAN ± STD over {len(SEEDS)} model seeds (split fixed) =====")
for key, title in (("test", "TEST"), ("filt", "TEST, similarity-filtered"), ("rob", "UNSEEN LEXICAL SET")):
    w(f"\n[{title}]\n{'model':8s} {'ROC-AUC':>16s} {'PR-AUC':>16s} {'macro-F1':>16s} {'precision':>16s} {'recall':>16s} {'FPR':>16s}")
    for m, rs in R_.items():
        w(f"{m:8s} " + " ".join(f"{ms([r[key][k] for r in rs]):>16s}" for k in ("auc", "prauc", "f1", "prec", "rec", "fpr")))
w("\nTest FP / FN per seed: " + "; ".join(f"{m}: " + ",".join(f"{r['test']['fp']}/{r['test']['fn']}" for r in rs) for m, rs in R_.items()))
(R/"multi_seed.txt").write_text("\n".join(out), encoding="utf-8")
