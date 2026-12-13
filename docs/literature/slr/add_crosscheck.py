"""Add studies found in the 13.12.2026 cross-check (two AI-assisted web reviews) after Crossref verification."""
import json, urllib.request, urllib.parse, pathlib, time
HERE = pathlib.Path(__file__).parent
meta = json.load(open(HERE / "verified_meta.json", encoding="utf-8"))
NEW = {  # key: (doi, theme)
 "iparraguirre2026": ("10.1049/itr2.70160", "synthetic"),
 "liang2024night": ("10.1109/access.2024.3432974", "night"),
 "vishko2026": ("10.1007/s11760-026-05113-y", "dataset-real"),
 "outay2019": ("10.1007/s00779-019-01334-w", "early-dl"),
 "wang2023jmse": ("10.3390/jmse11071298", "attention"),
 "murray2026": ("10.2514/1.d0516", "dataset-real"),
 "chen2022rnn": ("10.1049/sil2.12164", "multimodal"),
 "dmrvisnet": ("10.1109/tits.2022.3180229", "fusion"),
}
def cr(doi):
    r = json.load(urllib.request.urlopen(urllib.request.Request("https://api.crossref.org/works/" + urllib.parse.quote(doi), headers={"User-Agent": "slr-script/1.0"}), timeout=90))["message"]
    au = [" ".join(x for x in [a.get("given"), a.get("family")] if x) for a in r.get("author", [])]
    return dict(source="Crossref", title=r["title"][0], authors=au, year=r["issued"]["date-parts"][0][0], container=(r.get("container-title") or [""])[0],
                volume=r.get("volume"), issue=r.get("issue"), page=r.get("page") or r.get("article-number"), doi=doi, type=r.get("type"), publisher=r.get("publisher"))
for k, (doi, theme) in NEW.items():
    m = cr(doi); old = meta.get(k, {})
    m.update(key=k, role="S", theme=theme, verified=True, added="crosscheck-2026-12-13" if k != "dmrvisnet" else old.get("added"))
    if k == "dmrvisnet": m["arxiv"] = None; m["note"] = "Önceden arXiv:2112.04278 sürümüyle kaydedilmişti; dergi sürümü IEEE T-ITS 2022."
    for f in ("abstract", "oa", "oa_pdf"):
        if f in old: m[f] = old[f]
    meta[k] = m; print(k, m["year"], m["container"], m["volume"], m["issue"], m["page"]); time.sleep(0.3)
json.dump(meta, open(HERE / "verified_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
