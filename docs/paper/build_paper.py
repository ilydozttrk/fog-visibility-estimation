"""Resolve [@key] citations in makale_kaynak.md to IEEE numbers -> makale_taslagi.md."""
import json, re, pathlib
HERE = pathlib.Path(__file__).parent
bib = {k: v["ref"] for k, v in json.load(open(HERE.parent / "literature" / "slr" / "bib.json", encoding="utf-8")).items()}
bib.update(json.load(open(HERE / "extra_refs.json", encoding="utf-8")))
src = (HERE / "makale_kaynak.md").read_text(encoding="utf-8")
order = []
def cite(m):
    keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
    for k in keys:
        if k not in bib: raise KeyError(k)
        if k not in order: order.append(k)
    return ", ".join(f"[{order.index(k) + 1}]" for k in keys)
body = re.sub(r"\[(@[^\]]+)\]", cite, src)
refs = "\n".join(f"[{i + 1}] {bib[k]}" + "\n" for i, k in enumerate(order))
(HERE / "makale_taslagi.md").write_text(body.replace("{{REFERENCES}}", refs), encoding="utf-8")
words = len(re.sub(r"\|.*\||\$[^$]*\$", " ", body.split("## Kaynaklar")[0]).split())
print(f"refs {len(order)}, words ~{words}")
