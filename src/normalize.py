"""Shared normalization: iterative URL-decode + HTML-unescape until stable (max 5 rounds), lowercase, collapse whitespace.
Uses unquote (not unquote_plus) so '+' is preserved."""
import html, re, urllib.parse

def decode(s, max_iter=5):
    s = str(s)
    for _ in range(max_iter):
        t = html.unescape(urllib.parse.unquote(s))
        if t == s: break
        s = t
    return s

def norm(s):
    return re.sub(r"\s+", " ", decode(s).lower()).strip()
