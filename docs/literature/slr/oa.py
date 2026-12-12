import json, time, urllib.request, pathlib
HERE = pathlib.Path(__file__).parent
meta = json.load(open(HERE / "verified_meta.json", encoding="utf-8"))
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "slr-script/1.0"}), timeout=60) as r:
        return json.load(r)
for k, m in meta.items():
    if m["role"] != "S": continue
    if m.get("doi"):
        try:
            w = get("https://api.openalex.org/works/doi:" + m["doi"] + "?select=open_access,best_oa_location,cited_by_count,id")
            m["oa"] = w["open_access"]; m["oa_pdf"] = (w.get("best_oa_location") or {}).get("pdf_url"); m["oa_landing"] = (w.get("best_oa_location") or {}).get("landing_page_url")
            m["cited_by_openalex"] = w["cited_by_count"]; m["openalex"] = w["id"]
        except Exception as e:
            m["oa"] = {"error": str(e)}
    else:
        m["oa"] = {"is_oa": True, "oa_status": "preprint"}; m["oa_pdf"] = f"https://arxiv.org/pdf/{m['arxiv']}"
    print(k, m["oa"].get("is_oa"), m["oa"].get("oa_status"), m.get("oa_pdf"), m.get("oa_landing"), flush=True)
    time.sleep(0.2)
json.dump(meta, open(HERE / "verified_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
