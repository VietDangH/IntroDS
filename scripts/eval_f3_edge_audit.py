"""Compare citation labels by evidence group and estimate uncertainty."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score

POS_LABELS = {"uses", "extends"}
NEG_LABELS = {"background", "compare"}
UNSURE_LABELS = {"unsure"}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return float(p), max(0.0, float(center - half)), min(1.0, float(center + half))


def evaluate_audit(sample_df: pd.DataFrame, key_df: pd.DataFrame, label_col: str = "label_uses_extends_background_compare_unsure", annotator2_col: str | None = None) -> Dict[str, Any]:
    merged = sample_df.merge(key_df, on="edge_id", how="outer", validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all() or merged.edge_id.isna().any():
        raise ValueError("Every edge needs exactly one label and one key")
    if set(merged["tier"]) != {"strong", "mid", "weak"}:
        raise ValueError("Expected three citation tiers")
    raw_labels = merged[label_col].fillna("").astype(str).str.strip().str.lower()
    valid_set = POS_LABELS | NEG_LABELS | UNSURE_LABELS
    unknown = sorted(set(raw_labels) - valid_set)
    if unknown:
        raise ValueError(f"Invalid or blank labels found in '{label_col}': {unknown}")

    merged["bin"] = np.where(
        raw_labels.isin(POS_LABELS),
        1,
        np.where(raw_labels.isin(NEG_LABELS), 0, -1),
    )

    strata_res: Dict[str, Any] = {}
    counts_2x2: Dict[str, Tuple[int, int]] = {}
    for st in ("strong", "mid", "weak"):
        sub = merged[merged["tier"] == st]
        n_total = len(sub)
        n_unsure = int((sub["bin"] == -1).sum())
        decided = sub[sub["bin"] >= 0]
        n_dec = len(decided)
        n_pos = int((decided["bin"] == 1).sum())
        n_neg = int((decided["bin"] == 0).sum())
        rate, lo, hi = wilson_ci(n_pos, n_dec)
        strata_res[st] = {
            "n_total": int(n_total),
            "n_unsure": n_unsure,
            "n_decided": int(n_dec),
            "label_counts": raw_labels.loc[sub.index].value_counts().to_dict(),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_rate": rate,
            "wilson_ci95": [lo, hi],
        }
        counts_2x2[st] = (n_pos, n_neg)

    tests = {}
    for left, right in combinations(counts_2x2, 2):
        odds, p = fisher_exact([counts_2x2[left], counts_2x2[right]], alternative="two-sided")
        tests[f"{left}_vs_{right}"] = {"odds_ratio": float(odds) if np.isfinite(odds) else None,
                                      "p_value": float(p)}
    res = {"n_rows": len(merged), "strata": strata_res, "fisher_tests": tests}

    if annotator2_col:
        l2 = merged[annotator2_col].fillna("").astype(str).str.strip().str.lower()
        res["cohens_kappa_5class"] = float(cohen_kappa_score(raw_labels, l2))
        b1 = merged["bin"].to_numpy()
        b2 = np.where(l2.isin(POS_LABELS), 1, np.where(l2.isin(NEG_LABELS), 0, -1))
        both = (b1 >= 0) & (b2 >= 0)
        res["cohens_kappa_binary_decided"] = float(cohen_kappa_score(b1[both], b2[both])) if both.any() else None

    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the labeled citation pairs by evidence tier")
    parser.add_argument("--sample", default="data/ground_truth/edge_audit_sample_filled.csv", help="Path to filled edge_audit_sample.csv")
    parser.add_argument("--key", default="data/ground_truth/edge_audit_key.csv", help="Path to edge_audit_key.csv")
    parser.add_argument("--label-col", default="label_uses_extends_background_compare_unsure")
    parser.add_argument("--annotator2-col", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    res = evaluate_audit(
        pd.read_csv(args.sample),
        pd.read_csv(args.key),
        label_col=args.label_col,
        annotator2_col=args.annotator2_col,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
