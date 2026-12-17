"""ANN-1: MLP on TF-IDF char 2-5-grams (PyTorch). Same split, features and evaluation protocol as the Random Forest baseline.
Architecture (proposal): Input -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(64, ReLU) -> Sigmoid(1)
Training: binary cross-entropy, Adam, early stopping on validation loss."""
import copy, random
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from normalize import norm
from eval_utils import pick_threshold, report, report_obfuscated

SEED, BATCH, LR, MAX_EPOCHS, PATIENCE = 42, 256, 1e-3, 40, 4
ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data/processed"; R = ROOT/"reports"; R.mkdir(exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev)

tr, va, te, rb, ob = (pd.read_csv(D/f"{n}.csv", keep_default_na=False) for n in ("train", "val", "test", "robustness_lexical", "robustness_obfuscated"))
low = pd.read_csv(D/"test_maxsim.csv").max_sim.values < 0.9
vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=200_000, sublinear_tf=True)
Xtr = vec.fit_transform(tr.text.map(norm))                      # fitted on train only
sc = StandardScaler(with_mean=False).fit(Xtr)                   # scale only (keeps sparsity)
X = {"train": sc.transform(Xtr)}
for n, df in (("val", va), ("test", te), ("rob", rb), ("ob", ob)): X[n] = sc.transform(vec.transform(df.text.map(norm)))
y = {"train": tr.label.values, "val": va.label.values, "test": te.label.values, "rob": rb.label.values}
F = Xtr.shape[1]; print("features:", F)

def dense(Xs, idx): return torch.from_numpy(Xs[idx].toarray().astype(np.float32)).to(dev)
def predict(Xs):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, Xs.shape[0], 1024):
            out.append(torch.sigmoid(net(dense(Xs, np.arange(i, min(i+1024, Xs.shape[0]))))).squeeze(1).cpu().numpy())
    return np.concatenate(out)

net = nn.Sequential(nn.Linear(F, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=LR); bce = nn.BCEWithLogitsLoss()   # sigmoid folded into the loss
ytr = torch.from_numpy(y["train"].astype(np.float32)).to(dev)
hist, best, bad = [], (1e9, None, 0), 0
for ep in range(1, MAX_EPOCHS + 1):
    net.train(); perm = np.random.permutation(X["train"].shape[0]); tl = 0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i+BATCH]; opt.zero_grad()
        loss = bce(net(dense(X["train"], b)).squeeze(1), ytr[b]); loss.backward(); opt.step(); tl += loss.item() * len(b)
    tl /= len(perm); vl = log_loss(y["val"], np.clip(predict(X["val"]), 1e-7, 1 - 1e-7))
    hist.append((tl, vl)); print(f"epoch {ep:2d} train loss {tl:.4f}  val loss {vl:.4f}")
    if vl < best[0]: best, bad = (vl, copy.deepcopy(net.state_dict()), ep), 0
    else:
        bad += 1
        if bad >= PATIENCE: print("early stopping"); break
net.load_state_dict(best[1]); print("best epoch:", best[2])

plt.figure(figsize=(5, 3.2)); h = np.array(hist)
plt.plot(h[:, 0], label="train"); plt.plot(h[:, 1], label="validation"); plt.axvline(best[2] - 1, ls=":", c="gray")
plt.xlabel("epoch"); plt.ylabel("BCE loss"); plt.title("MLP loss curves"); plt.legend(); plt.tight_layout(); plt.savefig(R/"mlp_loss_curves.png", dpi=150)

p = {k: predict(X[k]) for k in ("val", "test", "rob", "ob")}
np.savez(R/"mlp_probs.npz", **p)
thr = pick_threshold(y["val"], p["val"]); print(f"\nthreshold (val, FPR<=1%): {thr:.4f}")
out = [f"MLP: features={F} best_epoch={best[2]} threshold={thr:.4f}",
       report("validation", y["val"], p["val"], thr), report("TEST", y["test"], p["test"], thr),
       report("TEST, similarity-filtered (max cosine to train < 0.9)", y["test"], p["test"], thr, low),
       report("unseen lexical set", y["rob"], p["rob"], thr), report_obfuscated(ob, p["ob"], thr)]
(R/"mlp_results.txt").write_text("\n".join(out), encoding="utf-8")
