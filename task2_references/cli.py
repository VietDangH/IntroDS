import argparse
import json
from pathlib import Path

from .config import Config
from .dataset import build_dataset, draft_candidates
from .index import build_index, embed_corpus
from .prepare import prepare
from .dense import DEFAULT_MODEL, DEFAULT_REVISION, run_dense_job


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a citation index, train on grouped pairs and rank draft references")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Normalize data/raw and create a timestamped graph")
    prep.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    prep.add_argument("--out", type=Path, default=Path("artifacts/f4/prepared"))
    prep.add_argument("--train-end", type=int, default=2021)
    prep.add_argument("--val-end", type=int, default=2023)
    prep.add_argument("--svd-dim", type=int, default=256)
    prep.add_argument("--max-features", type=int, default=30000)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--limit-main", type=int)
    prep.add_argument("--limit-outside", type=int)
    prep.add_argument("--no-outside", action="store_true")
    prep.add_argument("--dedup", choices=("none", "exact", "near"), default="exact")
    idx = commands.add_parser("index", help="Fit and save train-only BM25/TF-IDF/SVD indexes")
    idx.add_argument("--prepared", type=Path, default=Path("artifacts/f4/prepared"))
    idx.add_argument("--out", type=Path, default=Path("artifacts/f4/index"))
    emb = commands.add_parser("embed", help="Optionally generate full/problem/method dense vectors")
    emb.add_argument("--prepared", type=Path, default=Path("artifacts/f4/prepared"))
    emb.add_argument("--out", type=Path, default=Path("artifacts/f4/embeddings"))
    emb.add_argument("--model", required=True, help="SentenceTransformers-compatible model or local path")
    emb.add_argument("--batch-size", type=int, default=16)
    ds = commands.add_parser("dataset", help="Export train/val/test feature tables and sampling audits")
    ds.add_argument("--prepared", type=Path, default=Path("artifacts/f4/prepared"))
    ds.add_argument("--index", type=Path, default=Path("artifacts/f4/index"))
    ds.add_argument("--out", type=Path, default=Path("artifacts/f4/dataset"))
    ds.add_argument("--resume", action="store_true", help="Validate and append to an interrupted export; skip completed queries")
    ds.add_argument("--stop-after-split", choices=("train", "val", "test"),
                    help="Finish this split and stop; a later --resume can process remaining splits")
    ds.add_argument("--workers", type=int, default=1,
                    help="Concurrent query threads sharing the corpus/index; writes remain ordered")
    ds.add_argument("--max-queries", type=int, help="Maximum queries PER SPLIT; omit to process all")
    ds.add_argument("--query-ids", type=Path, help="Text file with canonical query IDs, one per line")
    ds.add_argument("--embeddings", type=Path)
    ds.add_argument("--annotations", type=Path)
    ds.add_argument("--require-dense", action="store_true")
    ds.add_argument("--strict-negatives", action="store_true")
    ds.add_argument("--rank-label-threshold", type=int)
    ds.add_argument("--min-train-refs", type=int, default=1)
    ds.add_argument("--min-eval-refs", type=int, default=5)
    ds.add_argument("--text-k", type=int, default=100)
    ds.add_argument("--graph-k", type=int, default=100)
    dense = commands.add_parser("dense-features", help="Resume dense encoding and fill c4/c5/c6 on existing pair CSVs")
    dense.add_argument("--prepared", type=Path, default=Path("artifacts/f4/prepared"))
    dense.add_argument("--source", type=Path, default=Path("artifacts/f4/dataset"))
    dense.add_argument("--embeddings", type=Path, default=Path("artifacts/f4/embeddings_bge_small"))
    dense.add_argument("--out", type=Path, default=Path("artifacts/f4/dataset_dense"))
    dense.add_argument("--model", default=DEFAULT_MODEL)
    dense.add_argument("--revision", default=DEFAULT_REVISION)
    dense.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    dense.add_argument("--batch-size", type=int, default=32)
    dense.add_argument("--max-length", type=int, default=512)
    dense.add_argument("--chunk-size", type=int, default=2048)
    draft = commands.add_parser("candidates", help="Retrieve candidates and features for a real new draft")
    draft.add_argument("--prepared", type=Path, default=Path("artifacts/f4/prepared"))
    draft.add_argument("--index", type=Path, default=Path("artifacts/f4/index"))
    draft.add_argument("--draft", type=Path, required=True)
    draft.add_argument("--out", type=Path, default=Path("artifacts/f4/draft"))
    draft.add_argument("--embeddings", type=Path)
    draft.add_argument("--draft-embeddings", type=Path)
    draft.add_argument("--enrich", action="store_true",
                       help="Compute BGE features after retrieval, matching the study training data")
    draft.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    rank = commands.add_parser("rank", help="Rank one candidate CSV with anchor support or fitted LambdaMART")
    rank.add_argument("csv", type=Path)
    rank.add_argument("--model", type=Path)
    rank.add_argument("--alpha", type=float, default=0.25)
    rank.add_argument("--allow-sparse", action="store_true")
    rank.add_argument("-k", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        if args.command == "rank":
            from .rerank import rank_draft
            report = rank_draft(args.csv, args.model, args.alpha, args.k, args.allow_sparse)
        elif args.command == "prepare":
            config = Config(train_end=args.train_end, val_end=args.val_end, svd_dim=args.svd_dim,
                            max_features=args.max_features, random_seed=args.seed)
            report = prepare(args.data_dir, args.out, config, args.limit_main, args.limit_outside,
                             not args.no_outside, args.dedup)
        elif args.command == "index":
            report = build_index(args.prepared, args.out)
        elif args.command == "embed":
            if args.batch_size < 1:
                raise ValueError("batch-size must be positive")
            report = embed_corpus(args.prepared, args.out, args.model, args.batch_size)
        elif args.command == "dataset":
            query_ids = set(args.query_ids.read_text(encoding="utf-8-sig").split()) if args.query_ids else None
            report = build_dataset(args.prepared, args.index, args.out, args.max_queries,
                                   args.embeddings, args.annotations, query_ids, args.require_dense,
                                   resume=args.resume, stop_after_split=args.stop_after_split, workers=args.workers,
                                   strict_negatives=args.strict_negatives,
                                   rank_label_threshold=args.rank_label_threshold,
                                   min_train_refs=args.min_train_refs, min_eval_refs=args.min_eval_refs,
                                   text_k=args.text_k, graph_k=args.graph_k)
        elif args.command == "dense-features":
            report = run_dense_job(args.prepared, args.source, args.embeddings, args.out,
                                   model_name=args.model, revision=args.revision, device=args.device,
                                   batch_size=args.batch_size, max_length=args.max_length,
                                   chunk_size=args.chunk_size)
        else:
            report = draft_candidates(args.prepared, args.index, args.draft, args.out,
                                      args.embeddings, args.draft_embeddings, enrich=args.enrich, device=args.device)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
