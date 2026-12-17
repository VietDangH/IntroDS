"""Resume a comparison from private Drive artifacts. Test outcomes follow a persistent lock."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
from comparison.analyze import load_rows, summarize
from comparison.encode import DATA, REF_SHA, save
from comparison.legacy import Legacy, CudaPageRank
from comparison.metrics import score
from comparison.recommend import PROTOCOL, K, predict
from literature_map.encoder import Specter
from literature_map.index import file_hash, Index


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def dissimilarity(x):
    n = len(x)
    if n < 2:
        return None
    x = x.astype(float)
    return float(1 - (x @ x.T)[np.triu_indices(n, 1)].mean())


def fingerprint(root, backend):
    here = Path(__file__).parent
    paths = [
        here / f
        for f in ("protocol.json", "recommend.py", "legacy.py", "metrics.py", "run.py", "analyze.py")
    ]
    paths += sorted(Path("literature_map").glob("*.py")) + sorted(
        Path("OldMethod/research_roadmap").rglob("*.py")
    )
    payload = {str(p.relative_to(Path.cwd()) if p.is_absolute() else p): file_hash(p) for p in paths}
    for f in ("split.json", "queries.npz", "corpus.json", "assembled.json", "exclusions.json"):
        payload[f] = file_hash(root / f)
    return hashlib.sha256(json.dumps([backend, payload], sort_keys=True).encode()).hexdigest(), payload


def checkpoint(phase, qid, record, db, engine, folder, final, stamp):
    path = folder / (qid + ".json")
    if path.is_file():
        prior = read(path)
        if prior["stamp"] != stamp or prior["final"] != final:
            raise ValueError("Changed inputs or code, use a fresh run directory")
        return prior
    start = time.perf_counter()
    choices, screens, times = predict(db, engine, record["query"], final)
    times["wall"] = time.perf_counter() - start
    # No labels, paths or hit flags are available to predict().
    picks = {}
    for k, panel in choices.items():
        picks[str(k)] = {
            method: dict(ids=[db.ids[i] for i in items], dissimilarity=dissimilarity(db.matrix[items]))
            for method, items in panel.items()
        }
    result = dict(
        qid=qid, stage=phase, stamp=stamp, final=final, picks=picks, screens=screens, times=times
    )
    save(path, result)
    return result


def score_phase(root, run, phase, registry, records):
    gold = read(root / f"{phase}_gold.json")
    assert gold.keys() == records.keys()
    # The cross-split sensitivity is computed only after locking the winner.
    purged = set()
    if (run / "lock.json").exists():
        other = "dev" if phase == "test" else "test"
        purged = set().union(*(set(ids) for ids in read(root / f"{other}_gold.json").values()))
    rows = []
    diagnostics = {}
    for key, r in records.items():
        rec = registry[key]
        labels = gold[key]
        clean = {i: v for i, v in labels.items() if i not in purged}
        info = r["screens"]
        diag = {
            k: v
            for k, v in info.items()
            if k not in ("ordinary", "paired", "open", "alternative", "turns")
        }
        for name in ("ordinary", "paired", "open", "alternative"):
            if name in info:
                ids = info[name]
                diag[name] = dict(n=len(ids), **score(ids, labels, PROTOCOL["search"]["budget"]))
        if "paired" in info:
            diag["extra"] = len(set(info["paired"]) - set(info["ordinary"]))
            diag["gained_hits"] = len((set(info["paired"]) - set(info["ordinary"])) & set(labels))
            diag["lost_hits"] = len((set(info["ordinary"]) - set(info["paired"])) & set(labels))
            diag["renewal_change"] = set(info["paired"]) != set(info["alternative"])
            diag["gains"] = [h["gain"] for h in info["turns"] if "gain" in h]
        diag["corpus_size"] = diag.pop("eligible")
        diagnostics[key] = dict(
            family=rec["family"], eligible=len(labels), purged=len(clean), timing=r["times"], **diag
        )
        for size, panel in r["picks"].items():
            k = int(size)
            for m, p in panel.items():
                picked = p["ids"]
                scores = score(picked, labels, k)
                scores.update(dissimilarity=p["dissimilarity"], recovery=scores["hits"] / rec["total"])
                rows.append(
                    dict(
                        qid=key,
                        family=rec["family"],
                        k=k,
                        method=m,
                        ids=picked,
                        total=rec["total"],
                        npaths=rec["npaths"],
                        eligible=len(labels),
                        scores=scores,
                        outside_dev=score(picked, clean, k),
                    )
                )
    dest = run / (phase + ".jsonl")
    temp = dest.with_suffix(".tmp")
    temp.write_text(
        "".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf8",
    )
    temp.replace(dest)
    save(run / (phase + "_diagnostics.json"), diagnostics)
    return load_rows(dest)


def select(panels, key="scores"):
    scores = {}
    for method in PROTOCOL["old_candidates"]:
        s, _ = summarize(panels[K, method], key)
        scores[method] = {m: s[m] for m in ("matched", "hits")}
    winner = max(scores, key=lambda name: (scores[name]["matched"], scores[name]["hits"]))
    return winner, scores


def evaluate(root, run, backend, dev_only):
    run.mkdir(parents=True, exist_ok=True)
    stamp, hashes = fingerprint(root, backend)
    if (run / "inputs.json").exists():
        if read(run / "inputs.json")["stamp"] != stamp:
            raise ValueError("Dependency or input change. Choose a new run ID.")
    else:
        save(run / "inputs.json", dict(stamp=stamp, backend=backend, hashes=hashes))
    before = time.perf_counter()
    registry = read(root / "split.json")
    assert file_hash(root / "split.json") == read(root / "corpus.json")["split_sha"]
    assert file_hash(DATA / "references_final.jsonl") == REF_SHA
    assert file_hash(root / "queries.npz") == read(root / "environment.json")["sha"]
    assert read(Path("index/manifest.json")) == read(root / "assembled.json")["manifest"]
    with np.load(root / "queries.npz") as q:
        qvec = dict(zip(q["texts"].tolist(), q["matrix"]))
    enc = SimpleNamespace(query=qvec.__getitem__, width=768, signature=Specter.signature)
    with Index("index", enc) as db:
        opened = time.perf_counter()
        engine = Legacy(db, DATA / "references_final.jsonl", db.spec["exclusions"])
        if backend == "cuda":
            check = read(root / "gpu_check.json")
            assert len(check) == 3 and all(o["same"] and o["max_abs"] < 1e-12 for o in check)
            engine.pagerank = CudaPageRank(engine.graph)
        if not (run / "initialization.json").exists():
            save(
                run / "initialization.json",
                dict(
                    index_seconds=opened - before,
                    graph_seconds=time.perf_counter() - opened,
                    nodes=engine.graph.shape[0],
                    edges=engine.graph.nnz,
                ),
            )
        final = None
        for phase in ("dev", "test"):
            folder = run / (phase + "_checkpoints")
            folder.mkdir(exist_ok=True)
            queries = {k: r for k, r in registry.items() if r["split"] == phase}
            start = time.perf_counter()
            print("START", phase, len(queries), utc())
            records = {}
            for j, (key, r) in enumerate(queries.items(), 1):
                records[key] = checkpoint(phase, key, r, db, engine, folder, final, stamp)
                if j % 5 == 0 or j == 1 or j == len(queries):
                    print(phase, j, "of", len(queries), round(time.perf_counter() - start, 1), "s")
            panels = score_phase(root, run, phase, registry, records)
            if phase == "dev":
                final, results = select(panels)
                lock = run / "lock.json"
                if not lock.exists():
                    save(
                        lock,
                        dict(
                            old_final=final,
                            development=results,
                            stamp=stamp,
                            utc=utc(),
                            rule="family mean matched, then hits, then protocol order",
                        ),
                    )
                prior = read(lock)
                assert (
                    prior["old_final"] == final
                    and prior["development"] == results
                    and prior["stamp"] == stamp
                )
                print("LOCKED", final, prior["utc"], results)
                panels = score_phase(root, run, phase, registry, records)
                restricted, stats = select(panels, "outside_dev")
                save(run / "sensitivity.json", dict(restricted=restricted, development=stats))
                if dev_only:
                    return
        save(
            run / "complete.json",
            dict(
                stamp=stamp,
                utc=utc(),
                old_final=final,
                hashes={p.name: file_hash(p) for p in run.glob("*.jsonl")},
            ),
        )
        print("COMPLETE", utc())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--name", default="run1")
    parser.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    evaluate(args.root, args.root / args.name, args.backend, args.dev_only)
