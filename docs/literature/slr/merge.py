"""Merge raw search results, deduplicate (DOI, then normalised title), apply the keyword pre-screen."""
import json, re, pathlib, csv
HERE = pathlib.Path(__file__).parent
def norm_t(t): return re.sub(r"[^a-z0-9]", "", (t or "").lower())
def norm_doi(d):
    if not d: return None
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", d.strip().lower())
def inv(ii):
    if not ii: return ""
    pos = {p: w for w, ps in ii.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))
recs = {}
order = []
def add(src, title, year, doi, venue, typ, abstract, cites, extra=""):
    key = norm_doi(doi) or ("t:" + norm_t(title))
    tkey = "t:" + norm_t(title)
    for k in (key, tkey):
        if k in recs:
            recs[k]["sources"].add(src)
            if not recs[k]["abstract"] and abstract: recs[k]["abstract"] = abstract
            return
    r = {"title": title, "year": year, "doi": norm_doi(doi), "venue": venue, "type": typ, "abstract": abstract or "", "cites": cites, "sources": {src}, "extra": extra}
    recs[key] = r; recs[tkey] = r; order.append(r)
raw_counts = {}
for f in sorted((HERE / "raw").glob("*.json")):
    data = json.loads(f.read_text(encoding="utf-8")); raw_counts[f.stem] = len(data)
    for d in data:
        if f.stem.startswith("S2-"):
            add(f.stem, d.get("title"), d.get("year"), (d.get("externalIds") or {}).get("DOI"), d.get("venue"), ",".join(d.get("publicationTypes") or []), d.get("abstract"), d.get("citationCount"))
        elif f.stem.startswith("AX-"):
            add(f.stem, d["title"], d["year"], d.get("doi"), "arXiv", "preprint", d["abstract"], None, d["id"])
        else:
            loc = (d.get("primary_location") or {}).get("source") or {}
            add(f.stem, d.get("title"), d.get("publication_year"), d.get("doi"), loc.get("display_name"), d.get("type"), inv(d.get("abstract_inverted_index")), d.get("cited_by_count"), d.get("id"))
total_raw = sum(raw_counts.values())
uniq = order
vis = re.compile(r"visib|görüş", re.I); ctx = re.compile(r"fog|haze|hazy|mist|weather|atmospher|meteorolog|sis\b|airlight|dehaz|smog|aerosol", re.I)
for r in uniq:
    text = f"{r['title']} {r['abstract']}"
    r["prescreen"] = "pass" if (vis.search(text) and ctx.search(text)) else "fail"
n_pass = sum(r["prescreen"] == "pass" for r in uniq)
print("raw", total_raw, "unique", len(uniq), "duplicates", total_raw - len(uniq), "prescreen pass", n_pass)
with open(HERE / "records.csv", "w", newline="", encoding="utf-8") as h:
    w = csv.writer(h); w.writerow(["rid", "title", "year", "doi", "venue", "type", "cites", "sources", "prescreen", "has_abstract"])
    for i, r in enumerate(uniq):
        r["rid"] = f"R{i+1:04d}"
        w.writerow([r["rid"], r["title"], r["year"], r["doi"], r["venue"], r["type"], r["cites"], ";".join(sorted(r["sources"])), r["prescreen"], bool(r["abstract"])])
json.dump([{**r, "sources": sorted(r["sources"])} for r in uniq], open(HERE / "records.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump({"raw_counts": raw_counts, "total_raw": total_raw, "unique": len(uniq), "prescreen_pass": n_pass}, open(HERE / "prisma_counts.json", "w"), indent=1)
