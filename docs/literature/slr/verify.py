"""Verify every corpus item via Crossref (DOI) or arXiv API; store metadata."""
import json, time, urllib.request, urllib.parse, re, pathlib
from corpus import CORPUS
HERE = pathlib.Path(__file__).parent
def get(url, raw=False):
    req = urllib.request.Request(url, headers={"User-Agent": "slr-script/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode() if raw else json.load(r)
meta = {}
for key, ident, role, theme in CORPUS:
    try:
        if ident.startswith("arXiv:"):
            x = get("http://export.arxiv.org/api/query?id_list=" + ident[6:], raw=True)
            e = re.search(r"<entry>(.*?)</entry>", x, re.S).group(1)
            m = {"source": "arXiv API", "title": re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", e, re.S).group(1)).strip(),
                 "authors": re.findall(r"<name>(.*?)</name>", e), "year": int(re.search(r"<published>(\d{4})", e).group(1)),
                 "container": "arXiv preprint " + ident[6:], "doi": None, "arxiv": ident[6:], "type": "preprint"}
        else:
            msg = get("https://api.crossref.org/works/" + urllib.parse.quote(ident))["message"]
            dp = (msg.get("published-print") or msg.get("published-online") or msg.get("issued") or msg.get("published"))["date-parts"][0]
            m = {"source": "Crossref", "title": (msg.get("title") or [""])[0], "authors": [f"{a.get('given','')} {a.get('family','')}".strip() or a.get('name','') for a in msg.get("author", [])],
                 "year": dp[0], "container": (msg.get("container-title") or [""])[0], "volume": msg.get("volume"), "issue": msg.get("issue"),
                 "page": msg.get("page") or msg.get("article-number"), "doi": msg["DOI"], "type": msg.get("type"), "publisher": msg.get("publisher"),
                 "event": (msg.get("event") or {}).get("name"), "update_to": msg.get("update-to"), "relation": list((msg.get("relation") or {}).keys())}
        m.update({"key": key, "role": role, "theme": theme, "verified": True})
    except Exception as ex:
        m = {"key": key, "role": role, "theme": theme, "verified": False, "error": str(ex), "ident": ident}
    meta[key] = m
    print(key, m.get("verified"), m.get("year"), (m.get("title") or m.get("error"))[:80], "|", (m.get("container") or "")[:40], flush=True)
    time.sleep(0.3)
json.dump(meta, open(HERE / "verified_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
