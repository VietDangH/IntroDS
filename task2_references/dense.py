"""Resumable dense encoding and c4/c5/c6 enrichment of existing pair tables.

Enrichment deliberately preserves the original retrieval, samples and all other
features. It does not rerun Stage 1 with a different embedding backend.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

from .io import role_parts, sha256


DENSE_COLUMNS = ("c4_dense_cosine", "c5_problem_method_cosine", "c6_method_method_cosine")
ROLES = ("full", "problem", "method")
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def replace_file(source, destination):
    """Windows readers/scanners can briefly deny rename; preserve the old file."""
    for attempt in range(30):
        try:
            Path(source).replace(destination)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(min(0.05 * 2 ** min(attempt, 5), 1.0))


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    replace_file(temporary, path)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def embedding_dimension(model):
    getter = getattr(model, "get_embedding_dimension", None)
    return getter() if getter else model.get_sentence_embedding_dimension()


def runtime_versions():
    result = {}
    for package in ("sentence-transformers", "transformers", "torch", "numpy"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


@contextmanager
def job_lock(path):
    """Prevent concurrent writers; process termination releases the OS lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def read_papers(prepared):
    """Read only encoder inputs, without allocating the full citation graph."""
    ids, titles, abstracts, years = [], [], [], []
    with (Path(prepared) / "papers.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            ids.append(row["paper_id"])
            titles.append(row["title"])
            abstracts.append(row["abstract"])
            years.append(row["year"])
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Prepared papers must have nonempty, unique IDs")
    # Match Corpus.fingerprint, without building adjacency/edge-position objects.
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode())
    digest.update(np.asarray(years, dtype=np.int32).tobytes())
    with np.load(Path(prepared) / "edges.npz", allow_pickle=False) as edges:
        for key in ("source", "target", "year"):
            digest.update(np.asarray(edges[key], dtype=np.int32).tobytes())
    return ids, titles, abstracts, digest.hexdigest()


def role_texts(role, titles, abstracts, start, stop):
    if role == "full":
        return [". ".join(value for value in (titles[i], abstracts[i]) if value) for i in range(start, stop)]
    part = 0 if role == "problem" else 1
    return [role_parts(abstracts[i])[part] for i in range(start, stop)]


def _default_encoder(model_name, revision, cache_dir, device, max_length):
    import torch
    from sentence_transformers import SentenceTransformer

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but this PyTorch build has no available CUDA GPU")
    torch.set_num_threads(4)
    model = SentenceTransformer(model_name, revision=revision, cache_folder=str(cache_dir),
                                device=device, trust_remote_code=False)
    model.max_seq_length = max_length
    if device == "cuda":
        model.half()
    model.eval()
    return model


def _encode(model, texts, batch_size):
    """Encode unique nonempty strings and keep empty input as an actual zero."""
    dimension = embedding_dimension(model)
    result = np.zeros((len(texts), dimension), dtype=np.float32)
    unique = list(dict.fromkeys(text for text in texts if text.strip()))
    if not unique:
        return result, batch_size
    while True:
        try:
            vectors = model.encode(unique, batch_size=batch_size, normalize_embeddings=True,
                                   show_progress_bar=False, convert_to_numpy=True)
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            import torch
            torch.cuda.empty_cache()
            print(f"CUDA memory limit: retrying with batch_size={batch_size}", flush=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.shape != (len(unique), dimension) or not np.isfinite(vectors).all():
        raise ValueError("Encoder returned invalid vectors")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(lengths < 1e-7):
        raise ValueError("Encoder returned zero for nonempty text")
    vectors /= lengths
    positions = {text: i for i, text in enumerate(unique)}
    for i, text in enumerate(texts):
        if text.strip():
            result[i] = vectors[positions[text]]
    return result, batch_size


def encode_corpus(prepared, output, *, model_name=DEFAULT_MODEL, revision=DEFAULT_REVISION,
                  device="cuda", batch_size=32, max_length=512, chunk_size=2048,
                  encoder_factory=None):
    """Flush a checkpoint after each chunk; restart never re-encodes saved rows."""
    if min(batch_size, max_length, chunk_size) < 1:
        raise ValueError("Batch, sequence and chunk sizes must be positive")
    prepared, output = Path(prepared), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "encoding_progress.json"
    print("Reading prepared paper text and validating embedding inputs", flush=True)
    ids, titles, abstracts, fingerprint = read_papers(prepared)
    identity = {"model": model_name, "revision": revision, "max_seq_length": max_length,
                "papers_sha256": sha256(prepared / "papers.jsonl"), "corpus_fingerprint": fingerprint,
                "papers": len(ids), "role_split": "ceil(40% words) / remaining 60%",
                "input_format": "title. abstract; roles are abstract only; no instructions",
                "empty_text": "zero vector", "normalization": "L2 float32",
                "libraries": runtime_versions()}
    # A completed export remains reusable after its temporary checkpoint is cleaned.
    if not state_path.exists() and (output / "manifest.json").is_file():
        manifest, positions, _ = load_embeddings(output)
        if any(manifest.get(key) != value for key, value in identity.items()):
            raise ValueError("Cannot reuse embeddings: corpus, model or encoder settings changed")
        if list(positions) != ids:
            raise ValueError("Saved embedding ID order changed")
        print("Reusing complete dense embeddings from manifest", flush=True)
        return manifest
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["identity"] != identity:
            raise ValueError("Cannot resume embeddings: corpus, model or encoder settings changed")
    else:
        existing = [p for p in output.iterdir() if p.name != "job.lock"]
        if existing:
            raise ValueError("Embedding directory has files but no encoding checkpoint")
        state = {"identity": identity, "status": "initializing", "rows": {r: 0 for r in ROLES}}
        atomic_json(state_path, state)
    if state.get("status") == "complete" and (output / "manifest.json").is_file():
        print("Dense embeddings already complete", flush=True)
        return json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    factory = encoder_factory or _default_encoder
    model = factory(model_name, revision, output.parent / "models", device, max_length)
    dimension = embedding_dimension(model)
    if state.get("dimension", dimension) != dimension:
        raise ValueError("Embedding dimension changed")
    state.update(dimension=dimension, device=device, status="encoding")
    id_path = output / "paper_ids.npy"
    if id_path.exists():
        if np.load(id_path, allow_pickle=False).tolist() != ids:
            raise ValueError("Saved embedding ID order changed")
    else:
        np.save(id_path, np.asarray(ids))
    active_batch = state.get("batch_size", batch_size)
    started = time.perf_counter()
    processed = 0
    for role in ROLES:
        path = output / f"{role}.npy"
        saved = int(state["rows"][role])
        if saved == len(ids):
            print(f"Skipping complete {role} embeddings ({saved} papers)", flush=True)
            continue
        matrix = np.lib.format.open_memmap(path, mode="r+" if saved else "w+", dtype=np.float32,
                                           shape=(len(ids), dimension))
        if matrix.shape != (len(ids), dimension) or matrix.dtype != np.float32:
            raise ValueError(f"Saved {role} array shape or dtype changed")
        for start in range(saved, len(ids), chunk_size):
            stop = min(start + chunk_size, len(ids))
            texts = role_texts(role, titles, abstracts, start, stop)
            vectors, active_batch = _encode(model, texts, active_batch)
            matrix[start:stop] = vectors
            matrix.flush()
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
            processed += stop - start
            state["rows"][role] = stop
            state.update(status="encoding", role=role, batch_size=active_batch,
                         updated_at=timestamp(), rows_per_second=processed / (time.perf_counter() - started))
            atomic_json(state_path, state)
            print(f"Encoded {role}: {stop}/{len(ids)}; {state['rows_per_second']:.1f} rows/s", flush=True)
        del matrix
    manifest = {**identity, "dimension": dimension, "device": device,
                "inference_precision": "float16" if device == "cuda" else "float32",
                "dtype": "float32", "completed_at": timestamp(), "complete": True,
                "truncation": f"Each input is truncated at {max_length} model tokens"}
    atomic_json(output / "manifest.json", manifest)
    state.update(status="complete", updated_at=timestamp())
    atomic_json(state_path, state)
    return manifest


def load_embeddings(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise ValueError("Dense embedding manifest is not marked complete")
    ids = np.load(folder / "paper_ids.npy", allow_pickle=False).tolist()
    positions = {pid: i for i, pid in enumerate(ids)}
    if len(positions) != len(ids):
        raise ValueError("Embedding IDs are not unique")
    matrices = [np.load(folder / f"{role}.npy", mmap_mode="r", allow_pickle=False) for role in ROLES]
    for role, matrix in zip(ROLES, matrices):
        if matrix.shape != (len(ids), manifest["dimension"]) or matrix.dtype != np.float32:
            raise ValueError(f"Invalid {role} embedding shape/dtype")
        for start in range(0, len(ids), 4096):
            block = matrix[start:start + 4096]
            norms = np.linalg.norm(block, axis=1)
            if not np.isfinite(block).all() or not np.all((norms < 1e-7) | np.isclose(norms, 1, atol=1e-4)):
                raise ValueError(f"Invalid {role} embedding values/norms")
    return manifest, positions, matrices


def pair_cosines(matrices, queries, candidates):
    full, problem, method = matrices
    # Bounded gathers; never construct an N-by-N similarity matrix.
    candidate_method = np.asarray(method[candidates])
    return np.column_stack([
        np.einsum("ij,ij->i", full[queries], full[candidates]),
        np.einsum("ij,ij->i", problem[queries], candidate_method),
        np.einsum("ij,ij->i", method[queries], candidate_method),
    ])


def draft_cosines(papers, device="cpu"):
    """Encode one draft followed by its retrieved candidates without changing retrieval."""
    if len(papers) < 2:
        return np.empty((0, 3), dtype=np.float32)
    model = _default_encoder(DEFAULT_MODEL, DEFAULT_REVISION, "artifacts/f4/model_cache", device, 512)
    titles = [p.title for p in papers]
    abstracts = [p.abstract for p in papers]
    matrices = [_encode(model, role_texts(role, titles, abstracts, 0, len(papers)), 32)[0]
                for role in ROLES]
    candidates = np.arange(1, len(papers))
    return pair_cosines(matrices, np.zeros_like(candidates), candidates)


def _signature(path):
    path = Path(path)
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def _fill_split(source, output, split, matrices, positions, state, state_path, chunk_size):
    path, destination = source / f"{split}_pairs.csv", output / f"{split}_pairs.csv"
    partial = destination.with_suffix(".csv.partial")
    identity = _signature(path)
    progress = state["splits"].get(split)
    if progress is not None and progress["source"] != identity:
        raise ValueError(f"Cannot resume: {split} source CSV changed")
    if progress is not None and progress.get("status") == "complete":
        if _signature(destination) != progress["output"]:
            raise ValueError(f"Completed {split} dense CSV changed")
        return
    if progress is None:
        if destination.exists() or partial.exists():
            raise ValueError(f"Unrecognized dense output for {split}")
        progress = {"source": identity, "rows": 0, "source_offset": 0, "output_offset": 0,
                    "status": "running"}
        state["splits"][split] = progress
        atomic_json(state_path, state)
    # Recover a crash after atomic publication but before saving its state.
    if destination.exists() and not partial.exists() and progress.get("ready"):
        progress.update(status="complete", output=_signature(destination))
        atomic_json(state_path, state)
        return
    with path.open("rb") as original:
        header = original.readline()
        fields = header.decode("utf-8-sig").strip().split(",")
        columns = [fields.index(name) for name in DENSE_COLUMNS]
        q_col, a_col = fields.index("query_id"), fields.index("candidate_id")
        if progress["source_offset"]:
            original.seek(progress["source_offset"])
        mode = "r+b" if partial.exists() else "w+b"
        with partial.open(mode) as target:
            if progress["output_offset"]:
                if partial.stat().st_size < progress["output_offset"]:
                    raise ValueError(f"Truncated checkpoint output for {split}")
                target.truncate(progress["output_offset"])
                target.seek(progress["output_offset"])
            else:
                target.seek(0)
                target.truncate()
                target.write(header)
            while True:
                rows = []
                for _ in range(chunk_size):
                    raw = original.readline()
                    if not raw:
                        break
                    newline = b"\r\n" if raw.endswith(b"\r\n") else b"\n"
                    if not raw.endswith(b"\n"):
                        raise ValueError(f"Incomplete source CSV row in {split}")
                    values = raw.rstrip(b"\r\n").split(b",")
                    if len(values) != len(fields):
                        raise ValueError(f"Unexpected/quoted CSV layout in {split}")
                    rows.append((values, newline))
                if not rows:
                    break
                query_indices = np.asarray([positions[v[q_col].decode("utf-8")] for v, _ in rows])
                candidate_indices = np.asarray([positions[v[a_col].decode("utf-8")] for v, _ in rows])
                scores = pair_cosines(matrices, query_indices, candidate_indices)
                if not np.isfinite(scores).all() or np.any(np.abs(scores) > 1.0001):
                    raise ValueError("Dense features are not finite cosines")
                for (values, newline), score in zip(rows, scores):
                    for column, value in zip(columns, score):
                        values[column] = repr(float(value)).encode("ascii")
                    target.write(b",".join(values) + newline)
                target.flush()
                os.fsync(target.fileno())
                progress.update(rows=progress["rows"] + len(rows), source_offset=original.tell(),
                                output_offset=target.tell())
                state.update(split=split, status="enriching", updated_at=timestamp())
                atomic_json(state_path, state)
                if progress["rows"] % (chunk_size * 16) == 0:
                    print(f"Enriched {split}: {progress['rows']} pairs", flush=True)
    progress["ready"] = True
    atomic_json(state_path, state)
    verify_enriched_csv(path, partial)
    if _signature(path) != identity:
        raise ValueError(f"Source {split} CSV changed during enrichment")
    replace_file(partial, destination)
    progress.update(status="complete", output=_signature(destination))
    state.update(updated_at=timestamp())
    atomic_json(state_path, state)
    print(f"Completed {split}: {progress['rows']} pairs; other columns preserved", flush=True)


def verify_enriched_csv(source, enriched):
    """Compare every non-dense cell, row order and label byte for byte."""
    rows = 0
    with Path(source).open("rb") as left, Path(enriched).open("rb") as right:
        header = left.readline()
        if header != right.readline():
            raise ValueError("Enriched CSV header changed")
        fields = header.decode("utf-8-sig").strip().split(",")
        dense = {fields.index(name) for name in DENSE_COLUMNS}
        while True:
            before, after = left.readline(), right.readline()
            if not before and not after:
                break
            old, new = before.rstrip(b"\r\n").split(b","), after.rstrip(b"\r\n").split(b",")
            if len(old) != len(fields) or len(new) != len(fields):
                raise ValueError("Enriched CSV has missing/extra rows or columns")
            for column in range(len(fields)):
                if column in dense:
                    number = float(new[column])
                    if not math.isfinite(number) or abs(number) > 1.0001:
                        raise ValueError("Invalid cosine feature in enriched CSV")
                elif old[column] != new[column]:
                    raise ValueError(f"Non-dense column {fields[column]} changed at row {rows}")
            rows += 1
    return rows


def enrich_dataset(source, embeddings, output, *, chunk_size=8192):
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    source, embeddings, output = Path(source), Path(embeddings), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError("Dense output must be separate from the source dataset")
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "enrichment_progress.json"
    manifest, positions, matrices = load_embeddings(embeddings)
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if not report.get("all_splits_complete") or manifest["corpus_fingerprint"] != report["corpus_fingerprint"]:
        raise ValueError("Source dataset must be complete and match the embedding corpus")
    identity = {"source": str(source.resolve()), "source_report_sha256": sha256(source / "report.json"),
                "embeddings": str(embeddings.resolve()), "embedding_manifest_sha256": sha256(embeddings / "manifest.json")}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["identity"] != identity:
            raise ValueError("Cannot resume: enrichment source or embeddings changed")
    else:
        if any(output.iterdir()):
            raise ValueError("Dense output must be empty or have a matching checkpoint")
        state = {"identity": identity, "splits": {}, "status": "enriching", "updated_at": timestamp()}
        atomic_json(state_path, state)
    for split in ("train", "val", "test"):
        _fill_split(source, output, split, matrices, positions, state, state_path, chunk_size)
        if state["splits"][split]["rows"] != report["splits"][split]["pairs"]:
            raise ValueError(f"Enriched {split} row count does not match source report")
    for filename in ("train_groups.json", "val_groups.json", "test_groups.json", "queries.jsonl",
                     "negative_sampling.jsonl", "stage1_candidates.csv"):
        path, destination = source / filename, output / filename
        signature = _signature(path)
        if not destination.exists() or _signature(destination) != signature:
            temporary = destination.with_suffix(destination.suffix + ".copying")
            shutil.copy2(path, temporary)
            if _signature(temporary) != signature:
                raise ValueError(f"Auxiliary copy failed for {filename}")
            replace_file(temporary, destination)
    schema = json.loads((source / "feature_schema.json").read_text(encoding="utf-8"))
    for name in DENSE_COLUMNS:
        schema["missing_features"].pop(name, None)
        report["missing_features"].pop(name, None)
    schema.update(dense="precomputed_dense", dense_model=manifest["model"])
    provenance = {"mode": "feature_only", "model": manifest["model"], "revision": manifest["revision"],
                  "embeddings": str(embeddings.resolve()), "dimension": manifest["dimension"],
                  "columns": list(DENSE_COLUMNS), "source_dataset": str(source.resolve()),
                  "retrieval": "original Stage 1, candidates, anchors and other features preserved",
                  "role_split": manifest["role_split"], "completed_at": timestamp(),
                  "empty_abstract": "problem/method zero vectors; corresponding cosine is 0",
                  "verification": "All non-dense cells and row order compared with source CSVs",
                  "files": state["splits"]}
    report["dense_enrichment"] = provenance
    report["feature_embedding_backend"] = "precomputed_dense"
    # embedding_backend in the source report describes its unchanged retrieval.
    atomic_json(output / "feature_schema.json", schema)
    atomic_json(output / "report.json", report)
    state.update(status="complete", updated_at=timestamp())
    atomic_json(state_path, state)
    print("Dense feature enrichment complete for Train, Validation and Test", flush=True)
    return provenance


def run_dense_job(prepared, source, embeddings, output, **encoding_options):
    """Long-running entry point suitable for Windows Task Scheduler."""
    embeddings = Path(embeddings)
    with job_lock(embeddings / "job.lock"):
        encode_corpus(prepared, embeddings, **encoding_options)
        return enrich_dataset(source, embeddings, output)
