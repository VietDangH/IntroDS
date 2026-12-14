from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from .config import Config, FEATURES
from .corpus import Corpus
from .features import Annotations, QueryContext
from .io import CsvWriter, Paper, dump_json, empty_directory, jsonl, sha256, write_line
from .resume import empty_summaries, restore_dataset, save_progress
from .sampling import negatives, prepare_metadata


PAIR_FIELDS = ["query_id", "candidate_id", "split", "query_year", "candidate_year",
               "sample_source", "retrieved", "retrieval_rank", "label_cite", "label_rank", *FEATURES]
STAGE_FIELDS = ["query_id", "candidate_id", "split", "rank", "channel", "label_cite"]


def load_engine(prepared, index_dir, embeddings=None, **overrides):
    prepared = Path(prepared)
    corpus = Corpus.load(prepared)
    config = Config(**json.loads((prepared / "config.json").read_text(encoding="utf-8")))
    config = replace(config, **{k: v for k, v in overrides.items() if v is not None})
    # Only load the local artifact produced by this project's `index` command.
    index = joblib.load(Path(index_dir) / "text_index.joblib")
    if index.fingerprint != corpus.fingerprint:
        raise ValueError("Index belongs to a different prepared corpus; rebuild the index")
    if (index.config.train_end, index.config.val_end) != (config.train_end, config.val_end):
        raise ValueError("Index time split mismatch")
    if index.config != replace(config, **{k: getattr(index.config, k) for k in
                                         ("text_k", "graph_k", "rank_label_threshold", "strict_negatives",
                                          "min_train_refs", "min_eval_refs")}):
        raise ValueError("Prepared index configuration changed; rebuild the index")
    if embeddings:
        index.attach_embeddings(embeddings)
    return corpus, index, config


def query_order(corpus, config, max_queries=None, query_ids=None):
    """Reproducible hash selection, independently within each temporal split."""
    groups = {split: [] for split in ("train", "val", "test")}
    skipped = Counter()
    for p in corpus.papers:
        if not p.is_query or (query_ids is not None and p.paper_id not in query_ids):
            continue
        split = config.split(p.year)
        required = config.min_train_refs if split == "train" else config.min_eval_refs
        if len(corpus.positives(p)) < required:
            skipped[f"{split}_insufficient_references"] += 1
            continue
        digest = hashlib.sha256(f"{config.random_seed}|{p.paper_id}".encode()).hexdigest()
        groups[split].append((digest, p))
    result = []
    for split, queries in groups.items():
        selected = sorted(queries, key=lambda x: x[0])
        if max_queries is not None:
            selected = selected[:max_queries]
        result.extend((split, p) for _, p in sorted(selected, key=lambda x: x[1].paper_id))
        skipped[f"{split}_query_limit"] = len(queries) - len(selected)
    return result, dict(skipped)


def _compute_query(corpus, index, split, query, config, annotations):
    """Compute one query without writing files; results can be committed in order."""
    ctx = QueryContext(corpus, index, query, config, annotations)
    positive = corpus.positives(query)
    retrieved = {v: r for r, v in enumerate(ctx.candidates, 1)}
    if split == "train":
        sources, audit = negatives(corpus, query, positive, ctx.graph, ctx.lexical_top100, config)
    else:
        sources, audit = {v: {"retrieved"} for v in ctx.candidates}, []
    rows, missing = [], Counter()
    for v in sorted(sources):
        features = ctx.features(v)
        missing.update(k for k, value in features.items() if not math.isfinite(value))
        true_citation = int(v in positive)
        weak = config.rank_label_threshold is not None and ctx.seed_counts[v] >= config.rank_label_threshold
        rows.append({"query_id": query.paper_id, "candidate_id": corpus.ids[v], "split": split,
                     "query_year": query.year, "candidate_year": corpus.years[v],
                     "sample_source": "|".join(sorted(sources[v])), "retrieved": int(v in retrieved),
                     "retrieval_rank": retrieved.get(v, ""), "label_cite": true_citation,
                     "label_rank": 2 if true_citation else int(weak), **features})
    stage_rows = [{"query_id": query.paper_id, "candidate_id": corpus.ids[v], "split": split,
                   "rank": rank, "channel": "text" if v in ctx.text_ids else "graph",
                   "label_cite": int(v in positive)} for v, rank in retrieved.items()]
    manifest = {"query_id": query.paper_id, "split": split, "year": query.year,
                "ground_truth": [corpus.ids[i] for i in sorted(positive)],
                "missed_positives": [corpus.ids[i] for i in sorted(positive - set(retrieved))],
                "anchors": [corpus.ids[i] for i in ctx.anchors],
                "seeds": [corpus.ids[i] for i in ctx.seeds], "candidate_count": len(retrieved),
                "candidate_recall": len(positive.intersection(retrieved)) / len(positive),
                "snapshot_fingerprint": ctx.graph.fingerprint,
                "snapshot_ms": ctx.snapshot_ms, "stage1_ms": ctx.stage1_ms,
                "query_domains": sorted(ctx.query_domains), "domain_source": ctx.domain_source}
    return {"pairs": rows, "stage": stage_rows, "audit": audit, "manifest": manifest,
            "missing": missing, "positives": len(positive.intersection(sources)),
            "shortfalls": sum(row["shortfall"] for row in audit),
            "without_negatives": split == "train" and not set(sources) - positive}


def _query_results(corpus, index, selected, config, annotations, workers):
    if workers == 1:
        for split, query in selected:
            yield _compute_query(corpus, index, split, query, config, annotations)
        return
    # Cached state is initialized once; workers share read-only corpus/index arrays.
    prepare_metadata(corpus)
    for lexical in (index.full_lexical, index.title_lexical, index.abstract_lexical):
        lexical.prepare_scoring()
    remaining = iter(selected)
    executor = ThreadPoolExecutor(max_workers=workers)
    pending = deque()

    def submit_next():
        item = next(remaining, None)
        if item is not None:
            split, query = item
            pending.append(executor.submit(_compute_query, corpus, index, split, query, config, annotations))

    try:
        for _ in range(workers):
            submit_next()
        while pending:
            result = pending.popleft().result()
            submit_next()
            yield result
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def build_dataset(prepared, index_dir, output, max_queries=None, embeddings=None,
                  annotation_file=None, query_ids=None, require_dense=False, *, resume=False,
                  stop_after_split=None, workers=1, **overrides):
    if max_queries is not None and max_queries < 1:
        raise ValueError("max_queries must be positive")
    if workers < 1:
        raise ValueError("workers must be positive")
    split_order = ("train", "val", "test")
    if stop_after_split is not None and stop_after_split not in split_order:
        raise ValueError("stop_after_split must be train, val or test")
    corpus, index, config = load_engine(prepared, index_dir, embeddings, **overrides)
    if require_dense and index.full is None:
        raise ValueError("--require-dense requires --embeddings")
    if resume:
        output = Path(output)
        if not output.is_dir():
            raise ValueError("Cannot resume: dataset directory does not exist")
    else:
        output = empty_directory(output)
    annotations = Annotations(annotation_file)
    selected, skipped = query_order(corpus, config, max_queries, query_ids)
    if not selected:
        raise ValueError("No eligible queries; check cutoffs and reference counts")
    identity = {"config": config.to_dict(), "corpus_fingerprint": corpus.fingerprint,
                "selection_hash": hashlib.sha256(json.dumps([(s, p.paper_id) for s, p in selected]).encode()).hexdigest(),
                "embedding_path": str(Path(embeddings).resolve()) if embeddings else None,
                "annotation_hash": sha256(annotation_file) if annotation_file else None}
    identity_path = output / "dataset_identity.json"
    if resume and identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Cannot resume: configuration or input selection changed")
    if resume:
        summaries, missing, resumed = restore_dataset(output, selected, corpus, PAIR_FIELDS, STAGE_FIELDS, FEATURES)
    else:
        summaries, missing, resumed = empty_summaries(), Counter(), 0
    # Keep the full selection identity so a later resume can continue into val/test.
    active_splits = split_order[:split_order.index(stop_after_split) + 1] if stop_after_split else split_order
    selected_this_run = [(split, query) for split, query in selected if split in active_splits]
    if resumed > len(selected_this_run):
        raise ValueError("Saved queries already extend beyond the requested stopping split")
    dump_json(identity_path, identity)
    save_progress(output, summaries, len(selected_this_run), resumed)
    started = perf_counter()
    with ExitStack() as stack:
        writers = {s: stack.enter_context(CsvWriter(output / f"{s}_pairs.csv", PAIR_FIELDS, append=resume)) for s in summaries}
        stage_writer = stack.enter_context(CsvWriter(output / "stage1_candidates.csv", STAGE_FIELDS, append=resume))
        manifest = stack.enter_context((output / "queries.jsonl").open("a" if resume else "w", encoding="utf-8"))
        audit_stream = stack.enter_context((output / "negative_sampling.jsonl").open("a" if resume else "w", encoding="utf-8"))
        data_streams = [*(writer.stream for writer in writers.values()), stage_writer.stream, audit_stream]
        results = _query_results(corpus, index, selected_this_run[resumed:], config, annotations, workers)
        stack.callback(results.close)
        for count, result in enumerate(results, resumed + 1):
            record = result["manifest"]
            split, query_id = record["split"], record["query_id"]
            for row in result["audit"]:
                write_line(audit_stream, row)
            for row in result["pairs"]:
                writers[split].row(row)
            for row in result["stage"]:
                stage_writer.row(row)
            missing.update(result["missing"])
            # The manifest is the commit record: publish it only after every data
            # file has been flushed for this query, so interrupted tails are recoverable.
            for stream in data_streams:
                stream.flush()
                os.fsync(stream.fileno())
            write_line(manifest, record)
            manifest.flush()
            os.fsync(manifest.fileno())
            stats = summaries[split]
            stats["queries"] += 1
            stats["pairs"] += len(result["pairs"])
            stats["positives"] += result["positives"]
            stats["shortfalls"] += result["shortfalls"]
            stats["recalls"].append(record["candidate_recall"])
            stats["stage1_ms"].append(record["stage1_ms"])
            stats["snapshot_ms"].append(record["snapshot_ms"])
            if result["pairs"]:
                stats["groups"].append(len(result["pairs"]))
                stats["query_ids"].append(query_id)
            else:
                stats["zero_candidate_queries"].append(query_id)
            if result["without_negatives"]:
                stats["queries_without_negatives"].append(query_id)
            if count == resumed + 1 or count % 10 == 0 or count == len(selected_this_run):
                save_progress(output, summaries, len(selected_this_run), resumed)
                print(f"Prepared {count}/{len(selected_this_run)} queries ({split}); elapsed {perf_counter() - started:.1f}s", flush=True)
    save_progress(output, summaries, len(selected_this_run), resumed, status="finalizing")
    for split, stats in summaries.items():
        dump_json(output / f"{split}_groups.json", {"query_ids": stats.pop("query_ids"),
                                                    "group_sizes": stats.pop("groups"),
                                                    "zero_candidate_queries": stats["zero_candidate_queries"]})
        for key in ("stage1_ms", "snapshot_ms"):
            values = stats.pop(key)
            stats[f"{key}_p50"] = float(np.percentile(values, 50)) if values else None
            stats[f"{key}_p95"] = float(np.percentile(values, 95)) if values else None
        recalls = stats.pop("recalls")
        stats["mean_candidate_recall"] = float(np.mean(recalls)) if recalls else None
    dump_json(output / "feature_schema.json", {
        "features": FEATURES, "column_count": len(FEATURES),
        "missing_features": dict(missing), "missing_value": "empty CSV cell = unknown, not zero",
        "never_train_on": [c for c in PAIR_FIELDS if c not in FEATURES],
        "c15": "Squared age is an extra numeric column in addition to c1..c16.",
        "c13": "Optional supplied annotation; no F1/F3 training is included.",
        "c16": "Domain keywords on candidates + anchor votes for query; optional predicted domain annotations.",
        "dense": index.embedding_backend,
    })
    report = {"config": config.to_dict(), "splits": summaries, "skipped": skipped,
              "completed_splits": list(active_splits), "all_splits_complete": len(active_splits) == 3,
              "missing_features": dict(missing), "elapsed_seconds": perf_counter() - started,
              "resumed_queries": resumed, "elapsed_scope": "current export session", "workers": workers,
              "corpus_fingerprint": corpus.fingerprint, "embedding_backend": index.embedding_backend,
              "stage1_timing": "Text scoring, RRF, seed PPR, expansion; excludes index fitting, snapshot construction and remaining pair features.",
              "rank_label_policy": "2=true citation, 1=optional shared-seed weak label, 0=other",
              "evaluation_policy": "No positive injection and no sampled negatives in val/test; use full ground_truth in queries.jsonl."}
    dump_json(output / "report.json", report)
    save_progress(output, summaries, len(selected_this_run), resumed, status="complete")
    return report


def draft_candidates(prepared, index_dir, draft_path, output, embeddings=None, draft_embeddings=None,
                     *, enrich=False, device="cpu"):
    if enrich and (embeddings is not None or draft_embeddings is not None):
        raise ValueError("Use --enrich with the sparse retrieval index alone")
    corpus, index, config = load_engine(prepared, index_dir, embeddings)
    row = json.loads(Path(draft_path).read_text(encoding="utf-8-sig"))
    query = Paper.parse(row, is_draft=True)
    if query is None:
        raise ValueError("Draft needs paperId/paper_id, year, and title or abstract")
    vectors = np.load(draft_embeddings, allow_pickle=False) if draft_embeddings else None
    ctx = QueryContext(corpus, index, query, config, draft_embeddings=vectors)
    if enrich:
        from .dense import DEFAULT_MODEL, DENSE_COLUMNS, draft_cosines
        rows = [query] + [corpus.papers[v] for v in ctx.candidates]
        dense = draft_cosines(rows, device=device)
    output = empty_directory(output)
    with CsvWriter(output / "candidate_features.csv", ["query_id", "candidate_id", "rank", *FEATURES]) as writer:
        for rank, v in enumerate(ctx.candidates, 1):
            features = ctx.features(v)
            if enrich:
                features.update(zip(DENSE_COLUMNS, map(float, dense[rank - 1])))
            writer.row({"query_id": query.paper_id, "candidate_id": corpus.ids[v], "rank": rank, **features})
    report = {"query_id": query.paper_id, "candidates": len(ctx.candidates), "stage1_ms": ctx.stage1_ms,
              "snapshot_ms": ctx.snapshot_ms, "embedding_backend": index.embedding_backend,
              "post_retrieval_encoder": DEFAULT_MODEL if enrich else None}
    dump_json(output / "report.json", report)
    return report
