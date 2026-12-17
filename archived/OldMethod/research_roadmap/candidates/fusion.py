"""Fuse candidate sources, then rerank; preserve source evidence in separate fields."""
import numpy as np
import pandas as pd
from ..selection import normalize_nonnegative


def fuse_candidates(sources, repository, query_values, budget, config):
    if budget < 1 or config.rrf_k < 0 or config.method not in {"rrf", "query", "weighted"}:
        raise ValueError("Invalid candidate fusion configuration")
    if config.relevance_source not in {"query", "fusion"}:
        raise ValueError("relevance_source must be query or fusion")
    weights = list(config.source_weights.values()) + [config.query_weight, config.evidence_weight]
    if any(not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Fusion weights must be finite and nonnegative")
    rows = {}
    for source, frame in sources.items():
        if frame.paper_id.astype(str).duplicated().any():
            raise ValueError(f"Duplicate paper IDs in {source}")
        for rank, item in enumerate(frame.to_dict("records"), 1):
            pid = str(item["paper_id"])
            record = rows.setdefault(pid, {"paper_id": pid, "candidate_sources": [], "fusion_score_raw": 0.})
            record["candidate_sources"].append(source)
            record["fusion_score_raw"] += config.source_weights.get(source, 1.) / (config.rrf_k + rank)
            record[source + "_source_rank"] = rank
            for key, value in item.items():
                if key not in {"paper_id", "source", "relevance", "query_relevance"}:
                    record.setdefault(key, value)
            if source == "text":
                record["text_relevance"] = item.get("relevance", np.nan)
    frame = repository.candidate_frame(rows)
    details = pd.DataFrame(list(rows.values()))
    if frame.empty:
        for column in ("relevance", "query_relevance", "fusion_score_raw", "final_rerank_score", "candidate_rank"):
            frame[column] = pd.Series(dtype=float)
        return frame
    # Metadata always comes from repository; auxiliary source fields cannot replace it.
    details = details.drop(columns=[c for c in details if c in frame and c != "paper_id"])
    frame = frame.merge(details, on="paper_id", validate="one_to_one", how="left")
    frame["query_relevance"] = frame.paper_id.map(query_values)
    frame["fusion_score_normalized"] = normalize_nonnegative(frame.fusion_score_raw)
    if config.method == "query":
        rerank = frame.query_relevance
    elif config.method == "weighted":
        rerank = config.query_weight * frame.query_relevance + config.evidence_weight * frame.fusion_score_normalized
    else:
        rerank = frame.fusion_score_raw
    frame["final_rerank_score"] = rerank
    frame = frame.sort_values(["final_rerank_score", "paper_id"], ascending=[False, True], kind="stable").head(budget).reset_index(drop=True)
    frame["relevance"] = frame.query_relevance if config.relevance_source == "query" else frame.fusion_score_normalized
    frame["candidate_rank"] = np.arange(1, len(frame) + 1)
    return frame
