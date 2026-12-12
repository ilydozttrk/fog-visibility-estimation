"""Run the SLR searches on OpenAlex (title+abstract) and save raw results with metadata."""
import json, sys, time, urllib.parse, urllib.request, datetime, pathlib
HERE = pathlib.Path(__file__).parent
FIELDS = "id,doi,title,publication_year,type,primary_location,cited_by_count,abstract_inverted_index,authorships,language,is_retracted"
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "slr-script/1.0"}), timeout=60) as r:
        return json.load(r)
log = []
for q in json.load(open(HERE / "queries.json", encoding="utf-8")):
    flt = f"title_and_abstract.search:{q['query']},publication_year:2010-2026"
    base = "https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": flt, "per-page": 200, "select": FIELDS, "sort": "relevance_score:desc"})
    first = get(base)
    results = first["results"]
    count = first["meta"]["count"]
    if count > 200 and count <= 600:
        for page in (2, 3):
            if len(results) >= count: break
            results += get(base + f"&page={page}")["results"]
    (HERE / "raw" / f"{q['id']}.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    log.append({**q, "database": "OpenAlex (title_and_abstract.search)", "date": datetime.date.today().isoformat(),
                "years": "2010-2026", "filters": "publication_year:2010-2026", "hits": count, "retrieved": len(results)})
    print(q["id"], count, len(results), flush=True)
    time.sleep(1)
(HERE / "search_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
