"""Format verified metadata as IEEE reference strings (bib.json)."""
import json, re, pathlib
HERE = pathlib.Path(__file__).parent
meta = json.load(open(HERE / "verified_meta.json", encoding="utf-8"))
manual = {
 "cidet_data": {"authors": ["Jitka Kopecká", "Petr Doležel", "Dušan Kopecký", "Dominik Štursa", "Zuzana Rácová", "Tomáš Krejčí"], "title": "Estimation of Atmospheric Visibility by Deep Learning Model Using Multimodal Dataset", "year": 2025, "kind": "dataset", "container": "Zenodo", "doi": "10.5281/zenodo.15494899", "verified": True, "source": "DataCite"},
 "kitchenham2007": {"authors": ["Barbara Kitchenham", "Stuart Charters"], "title": "Guidelines for performing systematic literature reviews in software engineering", "year": 2007, "kind": "report", "container": "Keele University and Durham University, EBSE Technical Report EBSE-2007-01", "doi": None, "verified": True, "source": "Petersen et al. 2015 kaynakçası (Crossref referans kaydı)"},
}
over = {
 "li2017webcam": {"authors": ["Sheng Li", "Hong Fu", "Wai-Lun Lo"]},
 "lo2020svr": {"authors": ["Wai Lun Lo", "Meimei Zhu", "Hong Fu"], "volume": "11", "issue": "2"},
 "hautiere2006": {"authors": ["Nicolas Hautière", "Jean-Philippe Tarel", "Jean Lavenant", "Didier Aubert"]},
 "deepquant": {"year": 2023},
 "prisma2020": {"volume": "372"},
 "lowlight2024": {"issue": "5"},
 "sakaridis2018": {"authors": ["Christos Sakaridis", "Dengxin Dai", "Luc Van Gool"]},
 "wohlin2014": {"container": "18th International Conference on Evaluation and Assessment in Software Engineering (EASE)"},
}
for k, v in over.items(): meta[k].update(v)
for k, v in manual.items():
    meta.setdefault(k, {}).update(v); meta[k]["key"] = k; meta[k]["role"] = "B"
def initials(name):
    parts = name.replace(",", "").split()
    if not parts: return name
    fam = parts[-1]; giv = parts[:-1]
    ini = " ".join("-".join(p[0] + "." for p in g.split("-") if p) for g in giv)
    return (ini + " " + fam).strip()
def authors(lst):
    a = [initials(x) for x in lst if x]
    if len(a) > 6: return a[0] + " et al."
    if len(a) <= 1: return "".join(a)
    if len(a) == 2: return a[0] + " and " + a[1]
    return ", ".join(a[:-1]) + ", and " + a[-1]
def fmt(m):
    au = authors(m.get("authors", [])); t = m["title"].strip().rstrip("."); y = m["year"]; c = m.get("container") or ""
    doi = f", doi: {m['doi']}." if m.get("doi") else "."
    typ = m.get("type") or m.get("kind")
    vol = f", vol. {m['volume']}" if m.get("volume") else ""; no = f", no. {m['issue']}" if m.get("issue") else ""
    pg = m.get("page"); pp = (f", pp. {pg.replace('-', '–')}" if pg and "-" in str(pg) else (f", Art. no. {pg}" if pg else ""))
    if m.get("arxiv"): return f"{au}, “{t},” arXiv preprint arXiv:{m['arxiv']}, {y}."
    if typ == "dataset": return f"{au}, “{t},” {c}, {y}, dataset{doi}"
    if typ == "report": return f"{au}, “{t},” {c}, {y}."
    if typ == "proceedings-article": return f"{au}, “{t},” in Proc. {c}{pp}, {y}{doi}"
    if typ == "book-chapter":
        if "Lecture Notes" in c: return f"{au}, “{t},” in Lecture Notes in Computer Science{vol}{pp}, {y}{doi}"
        return f"{au}, “{t},” in {c}, {m.get('publisher','')}{pp}, {y}{doi}"
    return f"{au}, “{t},” {c}{vol}{no}{pp}, {y}{doi}"
bib = {}
for k, m in meta.items():
    if not m.get("verified") or m.get("role") == "X": continue
    bib[k] = {"ref": fmt(m), "role": m["role"], "theme": m.get("theme"), "year": m["year"], "title": m["title"], "container": m.get("container"),
              "first_author": (m.get("authors") or ["?"])[0].split()[-1] if m.get("authors") else "?", "type": m.get("type") or m.get("kind"), "doi": m.get("doi"), "arxiv": m.get("arxiv")}
json.dump(bib, open(HERE / "bib.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in bib.items(): print(k, "|", v["ref"])
# Compound family name not split correctly by initials(): fix after formatting
for k, v in bib.items():
    v["ref"] = v["ref"].replace("K. A. Ouadil", "K. Ait Ouadil")
json.dump(bib, open(HERE / "bib.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
