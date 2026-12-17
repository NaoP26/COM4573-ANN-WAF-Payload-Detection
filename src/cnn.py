"""ANN-2: 1D-CNN on character sequences (PyTorch). Same split, normalization and evaluation protocol as the RF baseline and MLP.
Architecture (proposal): Embedding(128) -> Conv1D(64,k=3,ReLU) -> MaxPool1D -> Conv1D(128,k=3,ReLU) -> GlobalMaxPool1D
                         -> Dense(64,ReLU) -> Dropout(0.4) -> Sigmoid(1)
Training: binary cross-entropy, Adam, early stopping on validation loss."""
import copy, random
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import log_loss
from normalize import norm
from eval_utils import pick_threshold, report, report_obfuscated

SEED, BATCH, LR, MAX_EPOCHS, PATIENCE, CAP = 42, 256, 1e-3, 40, 4, 512
ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data/processed"; R = ROOT/"reports"; R.mkdir(exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print("device:", dev)

tr, va, te, rb, ob = (pd.read_csv(D/f"{n}.csv", keep_default_na=False) for n in ("train", "val", "test", "robustness_lexical", "robustness_obfuscated"))
low = pd.read_csv(D/"test_maxsim.csv").max_sim.values < 0.9
txt = {"train": tr.text.map(norm), "val": va.text.map(norm), "test": te.text.map(norm), "rob": rb.text.map(norm), "ob": ob.text.map(norm)}

# vocabulary and length from TRAIN only; 0 = padding, 1 = unknown char
cnt = Counter("".join(txt["train"])); vocab = {c: i + 2 for i, c in enumerate(c for c, n in cnt.items() if n >= 2)}
lens = txt["train"].str.len(); L = int(min(np.percentile(lens, 95), CAP))
print(f"vocab size: {len(vocab) + 2}; train length median={lens.median():.0f} p95={np.percentile(lens,95):.0f} max={lens.max()}; sequence length L={L}")
def encode(series):
    X = np.zeros((len(series), L), dtype=np.int64)
    for i, s in enumerate(series):
        ids = [vocab.get(c, 1) for c in s[:L]]; X[i, :len(ids)] = ids          # truncate / pad at the end
    return torch.from_numpy(X)
X = {k: encode(v) for k, v in txt.items()}
y = {"train": tr.label.values, "val": va.label.values, "test": te.label.values, "rob": rb.label.values}

class CNN(nn.Module):
    def __init__(s, V):
        super().__init__()
        s.emb = nn.Embedding(V, 128, padding_idx=0)
        s.c1 = nn.Conv1d(128, 64, 3); s.c2 = nn.Conv1d(64, 128, 3); s.pool = nn.MaxPool1d(2)
        s.fc = nn.Linear(128, 64); s.drop = nn.Dropout(0.4); s.out = nn.Linear(64, 1)
    def forward(s, x):
        h = s.emb(x).transpose(1, 2)
        h = s.pool(torch.relu(s.c1(h))); h = torch.relu(s.c2(h)).amax(dim=2)   # global max pool
        return s.out(s.drop(torch.relu(s.fc(h))))                               # logit; sigmoid folded into the loss
net = CNN(len(vocab) + 2).to(dev)
print("parameters:", sum(p.numel() for p in net.parameters()))

def predict(Xs):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xs), 1024): out.append(torch.sigmoid(net(Xs[i:i+1024].to(dev))).squeeze(1).cpu().numpy())
    return np.concatenate(out)

opt = torch.optim.Adam(net.parameters(), lr=LR); bce = nn.BCEWithLogitsLoss()
ytr = torch.from_numpy(y["train"].astype(np.float32)).to(dev)
hist, best, bad = [], (1e9, None, 0), 0
for ep in range(1, MAX_EPOCHS + 1):
    net.train(); perm = np.random.permutation(len(X["train"])); tl = 0
    for i in range(0, len(perm), BATCH):
        b = perm[i:i+BATCH]; opt.zero_grad()
        loss = bce(net(X["train"][b].to(dev)).squeeze(1), ytr[b]); loss.backward(); opt.step(); tl += loss.item() * len(b)
    tl /= len(perm); vl = log_loss(y["val"], np.clip(predict(X["val"]), 1e-7, 1 - 1e-7))
    hist.append((tl, vl)); print(f"epoch {ep:2d} train loss {tl:.4f}  val loss {vl:.4f}")
    if vl < best[0]: best, bad = (vl, copy.deepcopy(net.state_dict()), ep), 0
    else:
        bad += 1
        if bad >= PATIENCE: print("early stopping"); break
net.load_state_dict(best[1]); print("best epoch:", best[2])

plt.figure(figsize=(5, 3.2)); h = np.array(hist)
plt.plot(h[:, 0], label="train"); plt.plot(h[:, 1], label="validation"); plt.axvline(best[2] - 1, ls=":", c="gray")
plt.xlabel("epoch"); plt.ylabel("BCE loss"); plt.title("1D-CNN loss curves"); plt.legend(); plt.tight_layout(); plt.savefig(R/"cnn_loss_curves.png", dpi=150)

p = {k: predict(X[k]) for k in ("val", "test", "rob", "ob")}
np.savez(R/"cnn_probs.npz", **p)
thr = pick_threshold(y["val"], p["val"]); print(f"\nthreshold (val, FPR<=1%): {thr:.4f}")
out = [f"1D-CNN: vocab={len(vocab)+2} seq_len={L} best_epoch={best[2]} threshold={thr:.4f}",
       report("validation", y["val"], p["val"], thr), report("TEST", y["test"], p["test"], thr),
       report("TEST, similarity-filtered (max cosine to train < 0.9)", y["test"], p["test"], thr, low),
       report("unseen lexical set", y["rob"], p["rob"], thr), report_obfuscated(ob, p["ob"], thr)]
(R/"cnn_results.txt").write_text("\n".join(out), encoding="utf-8")
