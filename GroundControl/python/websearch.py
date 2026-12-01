"""Web search as a fact source: code fetches result snippets, the board's own model writes
the answer (like wiki.py). Wikipedia stays first; this fills in when Wikipedia has no
article or nothing relevant (python/skills/tools.py).

Providers, picked automatically:
  * Brave Search API, if a key is set: GC_BRAVE_KEY in the environment, or
    {"brave_key": "..."} in secrets.json in the app folder (gitignored; you create the key
    yourself at https://brave.com/search/api/, nobody else ever needs your login).
  * DuckDuckGo Instant Answer API otherwise: no key, but it only knows "instant answers"
    (definitions, abstracts, quick facts), not full web results.

The query is the planner's short search phrase, sent with a generic user agent (no personal
details). Results come back in the same {title, extract, url} shape as Wikipedia's, so the
same fact picker and composer work on both.
"""
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

from wiki import UA, _trim

SECRETS = Path(__file__).resolve().parent.parent / "secrets.json"
TTL_S = 600


def brave_key():
    k = os.environ.get("GC_BRAVE_KEY")
    if k:
        return k.strip()
    try:
        return (json.loads(SECRETS.read_text()).get("brave_key") or "").strip() or None
    except (OSError, ValueError):
        return None


class WebSearch:
    def __init__(self, fetch=None, key=None):
        self.fetch = fetch or self._get
        self.key = key if key is not None else brave_key()
        self._cache = {}

    @property
    def provider(self):
        return "Brave Search" if self.key else "DuckDuckGo"

    @staticmethod
    def _get(url, headers=None):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})})
        with urllib.request.urlopen(req, timeout=8) as r:
            body = r.read()
        return json.loads(body) if body.strip() else {}      # DuckDuckGo sends an empty body for "no instant answer"

    def search(self, query, k=4):
        """-> {"provider", "results": [{title, extract, url}]} or None when nothing came back."""
        q = (query or "").strip()
        if not q:
            return None
        hit = self._cache.get(q.lower())
        if hit and time.time() - hit[0] < TTL_S:
            return hit[1]
        results = self._brave(q, k) if self.key else self._ddg(q, k)
        out = {"provider": self.provider, "results": results} if results else None
        self._cache[q.lower()] = (time.time(), out)
        return out

    def _brave(self, q, k):
        d = self.fetch("https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
            {"q": q, "count": k, "safesearch": "strict", "text_decorations": 0}),
            headers={"X-Subscription-Token": self.key})
        out = []
        for r in ((d.get("web") or {}).get("results") or [])[:k]:
            text = " ".join([r.get("description") or ""] + list(r.get("extra_snippets") or [])[:2])
            if text.strip():
                out.append({"title": r.get("title", ""), "extract": _trim(_strip_tags(text)), "url": r.get("url", "")})
        return out

    def _ddg(self, q, k):
        d = self.fetch("https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": q, "format": "json", "no_html": 1, "skip_disambig": 1, "no_redirect": 1}))
        out = []
        if d.get("Answer"):
            out.append({"title": "Instant answer", "extract": _trim(str(d["Answer"])), "url": d.get("AbstractURL", "")})
        if d.get("AbstractText"):
            out.append({"title": d.get("Heading") or q, "extract": _trim(d["AbstractText"]),
                        "url": d.get("AbstractURL", "")})
        if d.get("Definition"):
            out.append({"title": "Definition", "extract": _trim(d["Definition"]), "url": d.get("DefinitionURL", "")})
        for t in d.get("RelatedTopics") or []:
            if len(out) >= k:
                break
            if isinstance(t, dict) and t.get("Text"):
                out.append({"title": t["Text"][:60], "extract": _trim(t["Text"]), "url": t.get("FirstURL", "")})
        return out[:k]


def _strip_tags(s):
    import re
    return re.sub(r"<[^>]+>", "", s)
