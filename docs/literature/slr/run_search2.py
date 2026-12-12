"""Secondary searches: Semantic Scholar bulk search and arXiv API."""
import json, time, urllib.parse, urllib.request, datetime, pathlib, re
HERE = pathlib.Path(__file__).parent
def get(url, raw=False):
    req = urllib.request.Request(url, headers={"User-Agent": "slr-script/1.0"})
    for i in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode() if raw else json.load(r)
        except Exception as e:
            time.sleep(3 * (i + 1)); err = e
    raise err
S2Q = {
 "S2-1": '("visibility estimation" | "visibility detection" | "visibility prediction" | "visibility measurement") + (image | camera | video) + (deep | CNN | convolutional | "neural network")',
 "S2-2": '(fog | haze) + ("visibility distance" | "meteorological visibility" | "meteorological optical range" | "atmospheric visibility") + (camera | image)',
 "S2-3": 'visibility + (fog | haze | weather) + ("transfer learning" | pretrained | "fine-tuning")',
}
ARX = {
 "AX-1": 'all:"visibility estimation" OR all:"visibility detection" OR all:"meteorological visibility" OR all:"atmospheric visibility"',
}
log = json.loads((HERE / "search_log.json").read_text(encoding="utf-8"))
log = [l for l in log if l["database"].startswith("OpenAlex")]
for k, q in S2Q.items():
    url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk?" + urllib.parse.urlencode({"query": q, "year": "2010-2026", "fields": "title,year,externalIds,venue,publicationTypes,abstract,citationCount"})
    d = get(url); res = d.get("data", [])
    while d.get("token") and len(res) < 3000:
        time.sleep(1.2); d = get(url + "&token=" + d["token"]); res += d.get("data", [])
    (HERE / "raw" / f"{k}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    log.append({"id": k, "theme": "Semantic Scholar karşılığı", "query": q, "database": "Semantic Scholar (bulk search, title+abstract)",
                "date": datetime.date.today().isoformat(), "years": "2010-2026", "filters": "year:2010-2026", "hits": d.get("total"), "retrieved": len(res)})
    print(k, d.get("total"), len(res), flush=True); time.sleep(1.5)
for k, q in ARX.items():
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "max_results": 300})
    x = get(url, raw=True)
    total = int(re.search(r"<opensearch:totalResults[^>]*>(\d+)<", x).group(1))
    entries = re.findall(r"<entry>(.*?)</entry>", x, re.S)
    recs = []
    for e in entries:
        t = re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", e, re.S).group(1)).strip()
        y = int(re.search(r"<published>(\d{4})", e).group(1)); aid = re.search(r"<id>(.*?)</id>", e).group(1)
        s = re.sub(r"\s+", " ", re.search(r"<summary>(.*?)</summary>", e, re.S).group(1)).strip()
        doi = re.search(r"<arxiv:doi[^>]*>(.*?)</arxiv:doi>", e)
        recs.append({"title": t, "year": y, "id": aid, "abstract": s, "doi": doi.group(1) if doi else None})
    recs = [r for r in recs if r["year"] >= 2010]
    (HERE / "raw" / f"{k}.json").write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    log.append({"id": k, "theme": "arXiv ön baskıları", "query": q, "database": "arXiv API (all fields)", "date": datetime.date.today().isoformat(),
                "years": "2010-2026 (sonradan filtre)", "filters": "max_results 300", "hits": total, "retrieved": len(recs)})
    print(k, total, len(recs))
(HERE / "search_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
