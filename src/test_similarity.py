"""Max cosine similarity of each test payload to the train set (char 3-grams on normalized text).
Saved to data/processed/test_maxsim.csv so every model is evaluated on the same similarity-filtered subset."""
import html, re, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

D = Path(__file__).resolve().parents[1] / "data/processed"
from normalize import norm

tr, te = (pd.read_csv(D/f"{n}.csv", keep_default_na=False) for n in ("train", "test"))
vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), min_df=2, sublinear_tf=True).fit(tr.text.map(norm))
A, B = vec.transform(te.text.map(norm)), vec.transform(tr.text.map(norm)).T.tocsr()
mx = np.concatenate([(A[i:i+500] @ B).max(axis=1).toarray().ravel() for i in range(0, A.shape[0], 500)])
pd.DataFrame({"max_sim": mx}).to_csv(D/"test_maxsim.csv", index=False)
for t in (0.8, 0.9, 0.95): print(f"test rows with max_sim >= {t}: {(mx>=t).mean():.1%}")
