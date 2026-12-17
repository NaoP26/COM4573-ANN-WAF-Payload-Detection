"""Builds an obfuscated evaluation set from TEST rows only (never used for training/threshold selection).
Each technique is applied separately so results can be reported per technique. Labels are unchanged."""
import random, re, urllib.parse
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parents[1] / "data/processed"
rng = random.Random(42)
te = pd.read_csv(D/"test.csv", keep_default_na=False)

def url_once(s):   return urllib.parse.quote(s, safe="")
def url_double(s): return urllib.parse.quote(urllib.parse.quote(s, safe=""), safe="")
def mixed_case(s): return "".join(c.upper() if rng.random() < .5 else c.lower() for c in s)
def sql_comment(s): return re.sub(r"\s+", "/**/", s.strip())          # SQL only: whitespace -> inline comment
def html_entity(s): return "".join(f"&#x{ord(c):x};" if not c.isalnum() and not c.isspace() and rng.random() < .6 else c for c in s)  # XSS/benign HTML

TECH = {"url_once": (url_once, None), "url_double": (url_double, None), "mixed_case": (mixed_case, None),
        "sql_comment": (sql_comment, {"sqliv3"}), "html_entity": (html_entity, {"xss_dl"})}
rows = []
for name, (fn, srcs) in TECH.items():
    sub = te if srcs is None else te[te.source.isin(srcs)]
    for _, r in sub.iterrows():
        rows.append({"text": fn(r.text), "label": r.label, "source": r.source, "technique": name})
out = pd.DataFrame(rows); out.to_csv(D/"robustness_obfuscated.csv", index=False)
print(out.groupby(["technique", "label"]).size().unstack().to_string())
