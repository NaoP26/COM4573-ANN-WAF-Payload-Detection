"""Phase 1: build a clean, leakage-controlled WAF payload dataset.
Sources: SQLiV3 (sqli+benign), XSS_dataset (xss+benign), HttpParamsDataset (benign pool + lexical test).
Output: data/processed/{train,val,test}.csv, robustness_lexical.csv, report printed to stdout."""
import html, re, sys, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

def read(p, **kw):
    for enc in ("utf-8", "utf-16", "latin-1"):
        try: return pd.read_csv(p, encoding=enc, **kw)
        except Exception: pass
    raise RuntimeError(p)

from normalize import norm, decode
def skeleton(s): return re.sub(r"\s+", "", re.sub(r"\d+", "0", norm(s)))

# ---- load ----
sq = read(RAW/"sql-injection-dataset/SQLiV3.csv", usecols=[0, 1], engine="python", on_bad_lines="skip")
sq.columns = ["text", "label"]; n0 = len(sq)
sq["label"] = pd.to_numeric(sq["label"], errors="coerce")
sq = sq[sq.label.isin([0, 1]) & sq.text.notna()].assign(source="sqliv3")
sq["attack_type"] = np.where(sq.label == 1, "sqli", "norm")
print(f"SQLiV3: {n0} raw rows -> {len(sq)} valid (dropped {n0-len(sq)} malformed/empty)")

xs = read(RAW/"cross-site-scripting-xss-dataset-for-deep-learning/XSS_dataset.csv", usecols=["Sentence", "Label"])
xs.columns = ["text", "label"]; xs = xs[xs.text.notna()].assign(source="xss_dl")
xs["attack_type"] = np.where(xs.label == 1, "xss", "norm")
print(f"XSS_dl: {len(xs)} rows")

hp = read(RAW/"httpparamsdataset/payload_full.csv")
hp = hp[hp.attack_type == "norm"][["payload"]].rename(columns={"payload": "text"})
hp = hp[hp.text.notna()].assign(label=0, source="httpparams", attack_type="norm")
print(f"HttpParams benign pool: {len(hp)} rows")

lex = read(RAW/"httpparamsdataset/payload_test_lexical.csv")
lex = lex[lex.payload.notna()].rename(columns={"payload": "text"})
lex["label"] = (lex.label == "anom").astype(int)

df = pd.concat([sq, xs, hp], ignore_index=True)
df["text"] = df.text.astype(str); df["label"] = df.label.astype(int)
df = df[df.text.str.strip().str.len() > 0]
print("\nBefore dedup:", len(df), df.groupby(["source", "label"]).size().to_dict())

# ---- dedup (exact -> normalized -> skeleton), drop label conflicts ----
df["k_norm"] = df.text.map(norm); df["k_skel"] = df.text.map(skeleton)
steps = {}
d = df.drop_duplicates(["text", "label"]); steps["exact"] = len(df) - len(d)
conf = d.groupby("k_skel").label.nunique(); bad = conf[conf > 1].index
steps["label-conflict groups (all rows dropped)"] = int(d.k_skel.isin(bad).sum())
d = d[~d.k_skel.isin(bad)]
n = len(d); d = d.drop_duplicates("k_norm"); steps["normalized dup"] = n - len(d)
n = len(d); d = d.drop_duplicates("k_skel"); steps["skeleton (digits/whitespace) near-dup"] = n - len(d)
print("Removed:", steps)
d = d[d.k_skel.str.len() > 0].reset_index(drop=True)
print("After dedup:", len(d), d.groupby(["source", "label"]).size().to_dict())
print("Class balance:", d.label.value_counts(normalize=True).round(3).to_dict())

# ---- split 70/15/15 stratified on label (as in the proposal) ----
strat = d.label
tr, tmp = train_test_split(d, test_size=0.30, random_state=SEED, stratify=strat)
va, te = train_test_split(tmp, test_size=0.50, random_state=SEED, stratify=strat.loc[tmp.index])
cols = ["text", "label", "source", "attack_type"]
for name, part in (("train", tr), ("val", va), ("test", te)):
    part[cols].to_csv(OUT/f"{name}.csv", index=False)
    print(f"{name}: {len(part)}  malicious={part.label.mean():.3f}")

# robustness set: lexical test minus anything seen in the dataset
seen = set(d.k_skel); lex["k"] = lex.text.map(skeleton)
lex = lex[~lex.k.isin(seen)].drop_duplicates("k")
lex[["text", "label"]].to_csv(OUT/"robustness_lexical.csv", index=False)
print(f"robustness_lexical: {len(lex)} rows (unseen), malicious={int(lex.label.sum())}")

# ---- near-duplicate leakage: test vs train cosine NN (char 3-grams) ----
vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=2, sublinear_tf=True).fit(tr.k_norm)
A, B = vec.transform(te.k_norm), vec.transform(tr.k_norm).T.tocsr()
mx = np.zeros(A.shape[0])
for i in range(0, A.shape[0], 500):
    mx[i:i+500] = (A[i:i+500] @ B).max(axis=1).toarray().ravel()
print("\nTest->train max cosine: " + ", ".join(f">={t}: {(mx>=t).mean():.1%}" for t in (0.95, 0.9, 0.8)))
for lab in (0, 1):
    print(f"  label {lab}: >=0.9 -> {(mx[te.label.values==lab]>=0.9).mean():.1%}")

# ---- source-confound probe: can text alone reveal the source? ----
def probe(sub, name):
    X = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=3, max_features=50000).fit_transform(sub.text)
    a, b, ya, yb = train_test_split(X, sub.source, test_size=0.3, random_state=SEED, stratify=sub.source)
    acc = LogisticRegression(max_iter=300).fit(a, ya).score(b, yb)
    print(f"  source predictable from text ({name}): acc={acc:.3f} (majority={yb.value_counts(normalize=True).max():.3f})")
print("\nSource-confound probe:")
probe(d[d.label == 0], "benign only")
print("  label-vs-source share:"); print(pd.crosstab(d.source, d.label, normalize="index").round(3).to_string())

# ---- normalization info-loss check ----
print("\nNormalization effect (share of payloads changed by url-decode/unescape/lower/space):")
for lab in (0, 1):
    s = d[d.label == lab].text
    ch = (s != s.map(norm)).mean(); dec = (s != s.map(decode)).mean()
    print(f"  label {lab}: any change {ch:.1%}, decode/unescape only {dec:.1%}")
