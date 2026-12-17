"""Phase-1 audit for instructor feedback: (1) label quality, (2) normalization info-loss.
Writes reports/data_audit.txt"""
import html, re, urllib.parse, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data/processed"; (ROOT/"reports").mkdir(exist_ok=True)
df = pd.concat([pd.read_csv(D/f"{n}.csv", keep_default_na=False).assign(split=n) for n in ("train", "val", "test")], ignore_index=True)
out = []; P = out.append
cut = lambda s, n=110: (s if len(s) <= n else s[:n] + "...").replace("\n", "\\n")
ATTACK = re.compile(r"<\s*script|onerror\s*=|onload\s*=|javascript:|<\s*img|<\s*svg|<\s*iframe|alert\s*\(|union\s+(all\s+)?select|\bor\b\s+\S+\s*=\s*\S+|--|;\s*drop\b|sleep\s*\(|pg_sleep|benchmark\s*\(|'\s*or\s*'|waitfor\s+delay|information_schema", re.I)

P("== 1. LABEL QUALITY ==")
P("Heuristic attack-pattern hit rate per source/label (regex for script tags, event handlers, UNION SELECT, OR x=y, comments, sleep, etc.):")
df["hit"] = df.text.map(lambda s: bool(ATTACK.search(urllib.parse.unquote(s))))
P(df.groupby(["source", "label"]).hit.agg(["mean", "size"]).round(3).to_string())
P("\nSuspicious benign (label 0 but matches attack pattern) -- 15 random per source:")
for src, g in df[(df.label == 0) & df.hit].groupby("source"):
    P(f" [{src}] {len(g)} rows"); [P("   0 | " + cut(t)) for t in g.sample(min(15, len(g)), random_state=1).text]
P("\nSuspicious malicious (label 1 but NO attack pattern) -- 15 random per source:")
for src, g in df[(df.label == 1) & ~df.hit].groupby("source"):
    P(f" [{src}] {len(g)} rows"); [P("   1 | " + cut(t)) for t in g.sample(min(15, len(g)), random_state=1).text]
P("\nRandom sample, 12 per source/label:")
for (src, lab), g in df.groupby(["source", "label"]):
    P(f" [{src} label={lab}]"); [P("   " + cut(t)) for t in g.sample(12, random_state=2).text]

P("\n\n== 2. NORMALIZATION INFO-LOSS ==")
from normalize import decode as dec
df["decoded"] = df.text.map(dec)
ch = df[df.text != df.decoded]
P(f"Rows changed by URL-decode/HTML-unescape: {len(ch)} / {len(df)} ({len(ch)/len(df):.1%}); by label: {ch.label.value_counts().to_dict()}")
P("\nRaw -> decoded examples (10 per label):")
for lab in (0, 1):
    P(f" label={lab}")
    for _, r in ch[ch.label == lab].sample(10, random_state=3).iterrows(): P(f"   RAW : {cut(r.text, 90)}\n   DEC : {cut(r.decoded, 90)}")
raw_hit = df.text.map(lambda s: bool(ATTACK.search(s))); dec_hit = df.decoded.map(lambda s: bool(ATTACK.search(s)))
P("\nAttack-pattern visibility, raw vs decoded (malicious rows):")
m = df.label == 1
P(f"  visible in raw: {raw_hit[m].mean():.3f}   visible after decode: {dec_hit[m].mean():.3f}   only after decode: {(~raw_hit[m] & dec_hit[m]).sum()}   lost by decode: {(raw_hit[m] & ~dec_hit[m]).sum()}")
P("Benign rows: pattern in raw %.3f, after decode %.3f" % (raw_hit[~m].mean(), dec_hit[~m].mean()))
low = df.text.map(lambda s: bool(ATTACK.search(s.lower()))) if False else None
P("\nLowercasing check: malicious rows whose case pattern differs from lowercase: %.1f%%" % (100 * (df[m].decoded != df[m].decoded.str.lower()).mean()))
P("  (char n-grams run on lowercased text; case-obfuscation like <ScRiPt> is therefore neutralized, mixed-case info is dropped.)")
Path(ROOT/"reports/data_audit.txt").write_text("\n".join(out), encoding="utf-8")
print("written", len(out), "lines")
