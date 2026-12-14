"""Validate completed query outputs and recover interrupted dataset exports."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import uuid


def empty_summaries():
    return {s: {"queries": 0, "pairs": 0, "positives": 0, "shortfalls": 0,
                "recalls": [], "stage1_ms": [], "snapshot_ms": [], "groups": [], "query_ids": [],
                "zero_candidate_queries": [], "queries_without_negatives": []}
            for s in ("train", "val", "test")}


def _header_end(path, fields):
    if not path.exists() or not path.stat().st_size:
        return 0
    with path.open("rb") as stream:
        header = stream.readline()
        if next(csv.reader([header.decode("utf-8-sig")])) != fields:
            raise ValueError(f"Cannot resume: unexpected CSV columns in {path}")
        return stream.tell()


def _groups(path, completed, fields=None):
    """Read whole query blocks, ignoring only tails not committed in the manifest."""
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("rb") as stream:
        if fields is not None:
            stream.readline()  # Header is checked separately.
        current, rows, end = None, [], stream.tell()
        for raw in stream:
            if not raw.strip():
                continue
            if not raw.endswith(b"\n"):
                break
            if fields is None:
                row = json.loads(raw)
            else:
                values = next(csv.reader([raw.decode("utf-8")]))
                if not values or values[0] not in completed:
                    break
                if len(values) != len(fields):
                    raise ValueError(f"Cannot resume: incomplete committed row in {path}")
                row = dict(zip(fields, values))
            qid = row["query_id"]
            if qid not in completed:
                break
            if current is not None and qid != current:
                yield current, rows, end
                rows = []
            current = qid
            rows.append(row)
            end = stream.tell()
        if current is not None:
            yield current, rows, end


def restore_dataset(output, selected, corpus, pair_fields, stage_fields, features):
    """Rebuild reports without recomputing a single completed query's features."""
    output = Path(output)
    manifest_path = output / "queries.jsonl"
    if not manifest_path.exists():
        raise ValueError("Cannot resume without queries.jsonl")
    records, manifest_end = {}, 0
    with manifest_path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                break
            row = json.loads(raw)
            position = len(records)
            if position >= len(selected):
                raise ValueError("Cannot resume: saved queries exceed the requested selection")
            split, query = selected[position]
            if (row["query_id"], row["split"], row["year"]) != (query.paper_id, split, query.year):
                raise ValueError("Cannot resume: saved queries are not a prefix of this selection")
            truth = {corpus.ids[i] for i in corpus.positives(query)}
            if set(row["ground_truth"]) != truth:
                raise ValueError(f"Cannot resume: ground truth changed for {query.paper_id}")
            records[query.paper_id] = row
            manifest_end = stream.tell()

    summaries, missing = empty_summaries(), Counter()
    limits = {"queries.jsonl": 0, "negative_sampling.jsonl": 0}
    for split in summaries:
        name = f"{split}_pairs.csv"
        limits[name] = _header_end(output / name, pair_fields)
    limits["stage1_candidates.csv"] = _header_end(output / "stage1_candidates.csv", stage_fields)

    # Validate aligned query blocks across all files before accepting a commit.
    # Older exports buffered the files separately, so their final manifest row
    # can exist even when its corresponding CSV block was only partially saved.
    iterators = {name: iter(_groups(output / name, records, fields))
                 for name, fields in [(f"{split}_pairs.csv", pair_fields) for split in summaries]
                 + [("stage1_candidates.csv", stage_fields), ("negative_sampling.jsonl", None)]}
    pending = {}

    def take(name, qid):
        if name not in pending:
            pending[name] = next(iterators[name], None)
        block = pending[name]
        if block is not None and block[0] == qid:
            del pending[name]
            return block[1], block[2]
        return [], limits[name]

    manifest_offsets = {}
    with manifest_path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                break
            row = json.loads(raw)
            manifest_offsets[row["query_id"]] = stream.tell()
    accepted = 0
    last_id = next(reversed(records), None)
    try:
        for qid, record in records.items():
            split = record["split"]
            name = f"{split}_pairs.csv"
            pairs, pair_end = take(name, qid)
            stage, stage_end = take("stage1_candidates.csv", qid)
            audit, audit_end = take("negative_sampling.jsonl", qid)
            truth = set(record["ground_truth"])
            ids = {r["candidate_id"] for r in pairs}
            positives = {r["candidate_id"] for r in pairs if r["label_cite"] == "1"}
            retrieved = {r["candidate_id"] for r in stage}
            expected_positives = truth if split == "train" else truth - set(record["missed_positives"])
            valid = (len(ids) == len(pairs) and positives == expected_positives
                     and all(r["split"] == split for r in pairs)
                     and len(retrieved) == len(stage) == record["candidate_count"]
                     and truth & retrieved == truth - set(record["missed_positives"]))
            if split == "train":
                keys = {(r["positive_id"], r["type"]) for r in audit}
                expected_keys = {(pid, kind) for pid in truth for kind in ("lexical", "structural", "random")}
                expected_ids = truth | {pid for row in audit for pid in row["negative_ids"]}
                valid = valid and keys == expected_keys and len(keys) == len(audit) and ids == expected_ids
            else:
                valid = valid and ids == retrieved and not audit
            if not valid:
                if qid != last_id:
                    raise ValueError(f"Cannot resume: incomplete committed query {qid} before the final query")
                print(f"Final legacy query {qid} is incomplete; preserving its tail and retrying only this query", flush=True)
                break
            stats = summaries[split]
            stats["queries"] += 1
            stats["pairs"] += len(pairs)
            stats["positives"] += len(positives)
            stats["shortfalls"] += sum(r["shortfall"] for r in audit)
            stats["recalls"].append(record["candidate_recall"])
            for key in ("stage1_ms", "snapshot_ms"):
                stats[key].append(record[key])
            for row in pairs:
                missing.update(key for key in features if row[key] == "")
            if pairs:
                stats["query_ids"].append(qid)
                stats["groups"].append(len(pairs))
            else:
                stats["zero_candidate_queries"].append(qid)
            if split == "train" and len(positives) == len(pairs):
                stats["queries_without_negatives"].append(qid)
            limits[name] = pair_end
            limits["stage1_candidates.csv"] = stage_end
            limits["negative_sampling.jsonl"] = audit_end
            limits["queries.jsonl"] = manifest_offsets[qid]
            accepted += 1
    finally:
        for iterator in iterators.values():
            iterator.close()

    # Preserve uncommitted tails before trimming. All committed bytes remain untouched.
    recovered = []
    for name, limit in limits.items():
        path = output / name
        if path.exists() and path.stat().st_size > limit:
            backup = output / "resume_tails" / f"{uuid.uuid4().hex}_{name}"
            backup.parent.mkdir(exist_ok=True)
            with path.open("rb") as source, backup.open("wb") as target:
                source.seek(limit)
                shutil.copyfileobj(source, target)
            with path.open("r+b") as stream:
                stream.truncate(limit)
            recovered.append({"file": name, "kept_bytes": limit, "tail_backup": str(backup)})
    print(f"Resume verified {accepted} completed queries; preserved existing feature rows", flush=True)
    if recovered:
        print(f"Recovered uncommitted tails: {recovered}", flush=True)
    return summaries, missing, accepted


def save_progress(output, summaries, total, resumed, *, status="running"):
    row = {"status": status, "completed_queries": sum(s["queries"] for s in summaries.values()),
           "total_queries": total, "resumed_queries": resumed,
           "splits": {name: {key: stats[key] for key in ("queries", "pairs", "positives")}
                      for name, stats in summaries.items()},
           "updated_at": datetime.now(timezone.utc).isoformat()}
    path = Path(output) / "progress.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(row, indent=2), encoding="utf-8")
    temporary.replace(path)
