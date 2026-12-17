"""Export per-query scores, ID sets, summaries and diagnostics. No corpus or gold files."""

from pathlib import Path
import sys, json, zipfile, collections, sqlite3, hashlib
from comparison.encode import save
from comparison.run import read
from comparison.analyze import load_rows


def export(root, run):
    out = run / "deliverables.zip"
    if not (run / "complete.json").is_file():
        raise ValueError("Run incomplete")
    split = read(root / "split.json")
    gold = read(root / "test_gold.json")
    panels = load_rows(run / "test.jsonl")
    names = ["OldFinal", "Current", "Combined"]
    db = sqlite3.connect("file:index/index.sqlite?mode=ro", uri=True)
    examples = {}
    for q, g in gold.items():
        rows = {m: panels[15, m][q] for m in names}
        ids = set().union(*(v["ids"] for v in rows.values()))
        examples[q] = {}
        for i in sorted(ids):
            row = json.loads(db.execute("SELECT data FROM papers WHERE id=?", (i,)).fetchone()[0])
            examples[q][i] = dict(
                title=row["title"], year=row["year"], known=i in g, placements=len(g.get(i, []))
            )
    db.close()
    save(run / "examples.json", examples)
    stats = {}
    for group in ("dev", "test"):
        labels = read(root / (group + "_gold.json"))
        stats[group] = dict(
            surveys=len(labels),
            linked=sum(bool(d) for d in labels.values()),
            distinct=len(set().union(*labels.values())),
            instances=sum(map(len, labels.values())),
            source=sum(split[q]["total"] for q in labels),
            original_paths=sum(split[q]["npaths"] for q in labels),
            eligible_paths=sum(len(set().union(*s.values())) for s in labels.values()),
            multi=sum(len(v) > 1 for s in labels.values() for v in s.values()),
        )
    stats["cross_split_unique"] = len(
        set().union(*gold.values()) & set().union(*read(root / "dev_gold.json").values())
    )
    save(run / "support.json", stats)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(run.iterdir()):
            if p.suffix in (".json", ".csv", ".jsonl") and p.is_file():
                z.write(p, p.name)
        for name in (
            "split.json",
            "exclusions.json",
            "corpus.json",
            "environment.json",
            "gpu_check.json",
            "assembled.json",
            "cache_audit.json",
            "embeddings/blocks.json",
        ):
            if (root / name).is_file():
                z.write(root / name, Path(name).name)
    print(out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    root = Path(sys.argv[1])
    export(root, root / (sys.argv[2] if len(sys.argv) > 2 else "run1"))
