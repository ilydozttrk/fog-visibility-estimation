"""Backward/forward snowballing via OpenAlex for seed records; log new candidates."""
import json, re, time, urllib.parse, urllib.request, pathlib
HERE = pathlib.Path(__file__).parent
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "slr-script/1.0"}), timeout=60) as r:
        return json.load(r)
R = json.load(open(HERE / "records.json", encoding="utf-8"))
byrid = {r["rid"][1:]: r for r in R}
known_t = {re.sub(r"[^a-z0-9]", "", (r["title"] or "").lower()) for r in R}
seeds = ["0060", "0063", "0088", "0079", "0109", "0054", "0087"]
out = {}
for s in seeds:
    w = byrid[s]
    oid = w["extra"] if str(w.get("extra", "")).startswith("https://openalex.org/") else None
    if not oid and w["doi"]:
        oid = get("https://api.openalex.org/works/doi:" + w["doi"] + "?select=id")["id"]
    wid = oid.rsplit("/", 1)[1]
    full = get(f"https://api.openalex.org/works/{wid}?select=id,referenced_works,cited_by_count")
    refs = full.get("referenced_works", [])
    back = []
    for i in range(0, len(refs), 50):
        ids = "|".join(x.rsplit("/", 1)[1] for x in refs[i:i+50])
        back += get(f"https://api.openalex.org/works?filter=openalex:{ids}&per-page=50&select=id,doi,title,publication_year,primary_location")["results"]
    fwd = get(f"https://api.openalex.org/works?filter=cites:{wid}&per-page=200&select=id,doi,title,publication_year,primary_location")["results"]
    def fmt(x):
        t = x.get("title") or ""
        return {"title": t, "year": x.get("publication_year"), "doi": (x.get("doi") or "").replace("https://doi.org/", ""),
                "venue": ((x.get("primary_location") or {}).get("source") or {}).get("display_name"),
                "new": re.sub(r"[^a-z0-9]", "", t.lower()) not in known_t}
    out[s] = {"title": w["title"], "n_refs": len(refs), "n_back": len(back), "n_fwd": len(fwd),
              "backward": [fmt(x) for x in back], "forward": [fmt(x) for x in fwd]}
    print(s, len(refs), len(back), len(fwd), flush=True); time.sleep(1)
json.dump(out, open(HERE / "snowball.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
