"""Freeze split and source exclusions before building lexical statistics. Assemble vector index separately."""

import argparse, re, json, zipfile, time, hashlib, sqlite3, shutil, sys, unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from contextlib import closing

import numpy as np
from literature_map.index import rows, create_tables, file_hash, FORMAT, tokens
from literature_map.encoder import Specter
from comparison.encode import DATA, PAPER_SHA, REF_SHA, GOLD_SHA, save


def query(title):
    q = re.sub(
        r"(?i)^(?:an? |the )?(?:(?:comprehensive|systematic|recent|brief|extensive) )?(?:survey|review|overview) (?:on|of) ",
        "",
        title.strip(),
    )
    return (
        re.sub(
            r"(?i)[,:\-–— ]+(?:an? )?(?:(?:comprehensive|systematic|brief|extensive) )?(?:survey|review|overview)[.! ]*$",
            "",
            q,
        ).strip()
        or title
    )


def family_words(q):
    return set(tokens(q)) - set(
        "in on an a for the with and of to from via using through at survey comprehensive overview review".split()
    )


def project(s):
    paths = defaultdict(set)

    def walk(d, path):
        for key, v in d.items():
            if key in s["papers_index"]:
                assert s["papers"][str(s["papers_index"][key])]["paperId"] == key
                paths[key].add(path)
            elif v:
                walk(v, path + (key,))

    walk(s["taxo_tree"], ())
    index = {p: str(n) for n, p in enumerate(sorted(set().union(*paths.values())))}
    return {k: sorted(index[p] for p in v) for k, v in paths.items()}, len(index)


def divide(records):
    parent = {k: k for k in records}

    def find(k):
        while k != parent[k]:
            k = parent[k]
        return k

    words = {k: family_words(r["query"]) for k, r in records.items()}
    ids = {k: set(r["gold"]) for k, r in records.items()}

    def jac(a, b):
        return len(a & b) / max(1, len(a | b))

    for a, b in combinations(sorted(records), 2):
        if (
            jac(words[a], words[b]) >= 0.50
            or jac(ids[a], ids[b]) >= 0.35
            or {a, b} == {"2408.08632", "2411.15296"}
        ):
            i, j = sorted([find(a), find(b)])
            parent[j] = i
    forced = {
        find(k)
        for k, r in records.items()
        if k in ("2408.08632", "2411.15296")
        or re.search(
            r"graph neural|graph convolut|\bgnns?\b|position(al)? (encod|embed)", r["title"], re.I
        )
    }
    for k, r in records.items():
        f = r["family"] = find(k)
        h = int(hashlib.sha256(("rec20261213-" + f).encode()).hexdigest()[:8], 16)
        r["split"] = "dev" if f in forced or h % 3 == 0 else "test"


def prepare(root):
    t = time.perf_counter()
    assert file_hash(DATA / "ground_new.zip") == GOLD_SHA
    assert file_hash(DATA / "papers_final.jsonl") == PAPER_SHA
    assert file_hash(DATA / "references_final.jsonl") == REF_SHA
    with zipfile.ZipFile(DATA / "ground_new.zip") as z:
        surveys = [json.loads(z.read(n)) for n in sorted(z.namelist()) if n.endswith(".json")]
    keys = {s["arxiv_id"].lower().split("v")[0] for s in surveys}
    names = {tuple(tokens(s["title"])) for s in surveys}
    core = set()
    ban = set()
    for i, p in rows(DATA / "papers_final.jsonl"):
        assert i not in core
        core.add(i)
        aid = str((p.get("externalIds") or {}).get("ArXiv", "")).lower().split("v")[0]
        if aid in keys or tuple(tokens(p["title"])) in names:
            ban.add(i)
    records = {}
    for s in surveys:
        gold, npaths = project(s)
        key = s["arxiv_id"]
        records[key] = dict(
            title=s["title"],
            query=query(s["title"]),
            total=len(gold),
            npaths=npaths,
            gold={k: v for k, v in gold.items() if k in core - ban},
        )
    assert len(records) == 156 and sum(r["total"] for r in records.values()) == 10922
    divide(records)
    save(
        root / "split.json",
        {k: {a: b for a, b in r.items() if a != "gold"} for k, r in records.items()},
    )
    for split in ("dev", "test"):
        save(
            root / (split + "_gold.json"),
            {k: r["gold"] for k, r in records.items() if r["split"] == split},
        )
    print(
        "excluded",
        len(ban),
        "count",
        len(records),
        "dev",
        sum(r["split"] == "dev" for r in records.values()),
    )
    save(root / "exclusions.json", sorted(ban))
    print(
        "matched",
        sum(len(r["gold"]) for r in records.values()),
        "families",
        len(set(r["family"] for r in records.values())),
    )
    tmp = Path("lexical.tmp")
    if tmp.exists():
        raise FileExistsError("Choose a fresh staging directory")
    with closing(sqlite3.connect(tmp)) as db:
        n = create_tables(db, DATA / "papers_final.jsonl", DATA / "references_final.jsonl", ban)
    shutil.copyfile(tmp, root / "lexical.sqlite")
    save(
        root / "corpus.json",
        dict(
            n=n,
            lexical_sha=file_hash(tmp),
            split_sha=file_hash(root / "split.json"),
            elapsed=time.perf_counter() - t,
            source_papers=PAPER_SHA,
            source_refs=REF_SHA,
            benchmark=GOLD_SHA,
        ),
    )
    print("lexical ready", n, time.perf_counter() - t)


def queries(root):
    import torch
    from importlib.metadata import version

    records = json.loads((root / "split.json").read_text())
    t = time.perf_counter()
    enc = Specter(".models", "cuda")
    enc.model.half()
    queries = sorted(set(r["query"] for r in records.values()))
    torch.cuda.synchronize()
    loaded = time.perf_counter() - t
    times = []
    vectors = []
    for q in queries:
        t = time.perf_counter()
        vectors.append(enc.query(q))
        times.append(time.perf_counter() - t)
    np.savez(root / "queries.npz", texts=queries, matrix=np.array(vectors))
    save(
        root / "environment.json",
        dict(
            python=sys.version,
            versions={
                n: version(n)
                for n in [
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "pandas",
                    "regex",
                    "torch",
                    "transformers",
                    "adapters",
                    "huggingface-hub",
                    "tokenizers",
                ]
            },
            device=torch.cuda.get_device_name(),
            encoder=enc.signature,
            query_seconds=times,
            model_load=loaded,
            precision="fp16 inference, fp32 normalization",
            sha=file_hash(root / "queries.npz"),
        ),
    )
    print("queries", len(queries), "load", loaded, "query median", np.median(times))


def assemble(root):
    t = time.perf_counter()
    manifest = json.loads((root / "embeddings/blocks.json").read_text())
    corpus = json.loads((root / "corpus.json").read_text())
    assert manifest["spec"]["encoder"] == Specter.signature and manifest["spec"]["papers"] == PAPER_SHA
    assert sum(r["n"] for r in manifest["blocks"].values()) == 130855
    dest = Path("index")
    dest.mkdir(exist_ok=True)
    sql = dest / "index.sqlite"
    shutil.copyfile(root / "lexical.sqlite", sql)
    assert file_hash(sql) == corpus["lexical_sha"]
    excluded = set(json.loads((root / "exclusions.json").read_text()))
    with closing(sqlite3.connect(sql)) as db:
        pos = {k: i for i, (k,) in enumerate(db.execute("SELECT id FROM papers ORDER BY id"))}
        assert len(pos) == corpus["n"] and not set(pos) & excluded
        vec = dest / "papers.npy"
        out = np.lib.format.open_memmap(vec, mode="w+", dtype="float32", shape=(len(pos), 768))
        seen = set()
        for name, meta in manifest["blocks"].items():
            path = root / "embeddings" / name
            assert file_hash(path) == meta["sha"]
            with np.load(path) as chunk:
                ids = chunk["ids"].tolist()
                assert not set(ids) & seen and len(set(ids)) == len(ids)
                seen.update(ids)
                take = [j for j, k in enumerate(ids) if k in pos]
                out[[pos[ids[j]] for j in take]] = chunk["matrix"][take]
                db.executemany(
                    "UPDATE papers SET truncated=1 WHERE id=?",
                    [(ids[j],) for j in np.flatnonzero(chunk["truncated"])],
                )
        db.commit()
        assert seen == set(pos) | excluded and np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-5)
        out.flush()
        del out
        trunc = db.execute("SELECT sum(truncated) FROM papers").fetchone()[0]
    spec = dict(
        format=FORMAT,
        encoder=Specter.signature,
        count=len(pos),
        width=768,
        exclusions=sorted(excluded),
        truncated=trunc,
        files={"papers_final.jsonl": PAPER_SHA, "references_final.jsonl": REF_SHA},
        preprocessing=dict(
            precision="fp16 inference fp32 normalization",
            normalization="NFKC + casefold",
            title_ngrams=[2, 3],
        ),
        digests={p.name: file_hash(p) for p in [sql, vec]},
    )
    save(dest / "manifest.json", spec)
    save(root / "assembled.json", dict(manifest=spec, seconds=time.perf_counter() - t))
    print("ready", len(pos), time.perf_counter() - t)


if __name__ == "__main__":
    task, folder = sys.argv[1:]
    {"prepare": prepare, "assemble": assemble, "queries": queries}[task](Path(folder))
