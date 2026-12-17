"""Inference latency of RF, MLP and 1D-CNN (CPU single thread; ANNs also on GPU).
RF is fitted exactly like rf_baseline.py (latency depends on the trained trees). ANN latency depends on the architecture,
not on weight values, so the ANNs are measured with freshly initialised weights of the same architecture and the real
feature size / vocabulary / sequence length."""
import copy, pickle, platform, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from normalize import norm

SEED, N_SINGLE, WARM = 42, 500, 30
ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data/processed"; R = ROOT/"reports"
tr = pd.read_csv(D/"train.csv", keep_default_na=False); te = pd.read_csv(D/"test.csv", keep_default_na=False)
sample = te.text.sample(N_SINGLE, random_state=SEED).tolist()
out = []; w = lambda s="": (out.append(s), print(s, flush=True))
cpu = platform.processor(); gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
w(f"Hardware: CPU={cpu}; GPU={gpu}; torch={torch.__version__}; sklearn single-thread (n_jobs=1); torch CPU threads=1")
torch.set_num_threads(1); torch.manual_seed(SEED)

def stat(ts): a = np.array(ts) * 1000; return f"median {np.median(a):7.3f}  p95 {np.percentile(a,95):7.3f}  p99 {np.percentile(a,99):7.3f}"
def timeit(fn, items):
    for x in items[:WARM]: fn(x)
    ts = []
    for x in items: t = time.perf_counter(); fn(x); ts.append(time.perf_counter() - t)
    return ts

# ---------- fit feature extractors (train only) ----------
trn = tr.text.map(norm)
vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=200_000, sublinear_tf=True)
Xt = vec.fit_transform(trn); sc = StandardScaler(with_mean=False).fit(Xt); F = Xt.shape[1]
cnt = Counter("".join(trn)); vocab = {c: i + 2 for i, c in enumerate(c for c, k in cnt.items() if k >= 2)}
L = int(min(np.percentile(trn.str.len(), 95), 512))
rf = RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=SEED).fit(Xt, tr.label.values)
w(f"features={F}, vocab={len(vocab)+2}, seq_len={L}")

def enc(s):
    ids = [vocab.get(c, 1) for c in norm(s)[:L]]; x = np.zeros((1, L), dtype=np.int64); x[0, :len(ids)] = ids; return torch.from_numpy(x)
class CNN(nn.Module):
    def __init__(s, V):
        super().__init__(); s.emb = nn.Embedding(V, 128, padding_idx=0); s.c1 = nn.Conv1d(128, 64, 3); s.c2 = nn.Conv1d(64, 128, 3)
        s.pool = nn.MaxPool1d(2); s.fc = nn.Linear(128, 64); s.drop = nn.Dropout(0.4); s.out = nn.Linear(64, 1)
    def forward(s, x):
        h = s.pool(torch.relu(s.c1(s.emb(x).transpose(1, 2)))); h = torch.relu(s.c2(h)).amax(dim=2); return s.out(s.drop(torch.relu(s.fc(h))))
mlp = nn.Sequential(nn.Linear(F, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).eval()
cnn = CNN(len(vocab) + 2).eval()
npar = lambda m: sum(p.numel() for p in m.parameters())
w(f"\nModel size: RF pickle {len(pickle.dumps(rf))/1e6:.1f} MB | MLP {npar(mlp):,} parameters ({npar(mlp)*4/1e6:.1f} MB fp32) | 1D-CNN {npar(cnn):,} parameters ({npar(cnn)*4/1e6:.2f} MB fp32)")

# ---------- single-request latency (batch size 1) ----------
feat_tfidf = lambda s: sc.transform(vec.transform([norm(s)]))
w(f"\n== SINGLE REQUEST (batch=1), {N_SINGLE} real test payloads, milliseconds ==")
w("Preprocessing (normalize + features):")
w("  TF-IDF + scaling (RF input is unscaled TF-IDF; scaling adds little)   " + stat(timeit(feat_tfidf, sample)))
w("  character-sequence encoding (1D-CNN)                                  " + stat(timeit(enc, sample)))
Xs = [vec.transform([norm(s)]) for s in sample]; Xm = [sc.transform(x) for x in Xs]; Xc = [enc(s) for s in sample]
w("Model only, CPU single thread:")
w("  Random Forest predict_proba (300 trees)                               " + stat(timeit(lambda x: rf.predict_proba(x), Xs)))
with torch.no_grad():
    w("  MLP forward (sparse row -> dense -> net)                              " + stat(timeit(lambda x: mlp(torch.from_numpy(x.toarray().astype(np.float32))), Xm)))
    w("  1D-CNN forward                                                        " + stat(timeit(lambda x: cnn(x), Xc)))
    w("End to end (preprocess + model + score), CPU single thread:")
    w("  Random Forest                                                         " + stat(timeit(lambda s: rf.predict_proba(vec.transform([norm(s)])), sample)))
    w("  MLP                                                                   " + stat(timeit(lambda s: mlp(torch.from_numpy(feat_tfidf(s).toarray().astype(np.float32))), sample)))
    w("  1D-CNN                                                                " + stat(timeit(lambda s: cnn(enc(s)), sample)))
    if torch.cuda.is_available():
        mg, cg = copy.deepcopy(mlp).cuda(), copy.deepcopy(cnn).cuda()   # separate GPU copies; CPU models stay on CPU
        def sync(f):
            def g(x): r = f(x); torch.cuda.synchronize(); return r
            return g
        w("End to end on GPU (includes host->device copy), batch=1:")
        w("  MLP                                                                   " + stat(timeit(sync(lambda s: mg(torch.from_numpy(feat_tfidf(s).toarray().astype(np.float32)).cuda())), sample)))
        w("  1D-CNN                                                                " + stat(timeit(sync(lambda s: cg(enc(s).cuda())), sample)))

# ---------- batched throughput ----------
big = te.text.sample(2048, random_state=SEED).tolist()
def tput(fn, n=3):
    fn(big[:64]); ts = []
    for _ in range(n): t = time.perf_counter(); fn(big); ts.append(time.perf_counter() - t)
    return len(big) / np.median(ts)
w("\n== BATCHED THROUGHPUT, 2,048 test payloads, requests per second (end to end) ==")
with torch.no_grad():
    w(f"  RF, CPU 1 thread:     {tput(lambda b: rf.predict_proba(vec.transform([norm(s) for s in b]))):9.0f}")
    w(f"  MLP, CPU 1 thread:    {tput(lambda b: [mlp(torch.from_numpy(sc.transform(vec.transform([norm(s) for s in b[i:i+256]])).toarray().astype(np.float32))) for i in range(0, len(b), 256)]):9.0f}")
    def cnn_batch(b, m=cnn, dev="cpu"):
        X = torch.cat([enc(s) for s in b]); return [m(X[i:i+256].to(dev)) for i in range(0, len(X), 256)]
    w(f"  1D-CNN, CPU 1 thread: {tput(cnn_batch):9.0f}")
    if torch.cuda.is_available():
        def mlp_gpu(b): r = [mg(torch.from_numpy(sc.transform(vec.transform([norm(s) for s in b[i:i+256]])).toarray().astype(np.float32)).cuda()) for i in range(0, len(b), 256)]; torch.cuda.synchronize(); return r
        def cnn_gpu(b): r = cnn_batch(b, cg, "cuda"); torch.cuda.synchronize(); return r
        w(f"  MLP, GPU:             {tput(mlp_gpu):9.0f}")
        w(f"  1D-CNN, GPU:          {tput(cnn_gpu):9.0f}")
(R/"latency.txt").write_text("\n".join(out), encoding="utf-8")
