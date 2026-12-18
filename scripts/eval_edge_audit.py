#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Section 4: Score manual F3 edge audit against edge_audit_key.csv.

Maps:
  - Positive (inheritance): uses, extends
  - Negative (non-inheritance): background, compare
  - Unsure: excluded from positive/negative rate denominator and reported separately

Reports per-tier (strong / mid / weak) positive rates with 95% Wilson CIs,
Fisher's exact test (strong vs weak, strong vs mid, mid vs weak), and optional
inter-annotator Cohen's kappa. Intentionally omits unweighted overall P/R/F1
because the sample is stratified equally across tiers.
"""

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score

POS_LABELS = {"uses", "extends"}
NEG_LABELS = {"background", "compare"}
UNSURE_LABELS = {"unsure"}


def wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return float(p), max(0.0, float(center - half)), min(1.0, float(center + half))


def evaluate_audit(
    sample_df,
    key_df,
    label_col="label_uses_extends_background_compare_unsure",
    annotator2_col=None,
):
    merged = sample_df.merge(key_df, on="edge_id", how="inner")
    if len(merged) != len(key_df):
        raise ValueError(f"Expected {len(key_df)} matched rows on edge_id, got {len(merged)}")

    raw = merged[label_col].fillna("").astype(str).str.strip().str.lower()
    valid = POS_LABELS | NEG_LABELS | UNSURE_LABELS
    unknown = sorted(set(raw) - valid)
    if unknown:
        raise ValueError(f"Invalid or blank labels in '{label_col}': {unknown}")

    merged["raw_label"] = raw
    merged["bin"] = np.where(raw.isin(POS_LABELS), 1, np.where(raw.isin(NEG_LABELS), 0, -1))

    strata = {}
    counts = {}
    for tier in ("strong", "mid", "weak"):
        sub = merged[merged["tier"] == tier]
        n_total = int(len(sub))
        n_unsure = int((sub["bin"] == -1).sum())
        decided = sub[sub["bin"] >= 0]
        n_dec = int(len(decided))
        n_pos = int((decided["bin"] == 1).sum())
        n_neg = int((decided["bin"] == 0).sum())
        rate, lo, hi = wilson_ci(n_pos, n_dec)
        label_dist = sub["raw_label"].value_counts().to_dict()
        strata[tier] = {
            "n_total": n_total,
            "n_unsure": n_unsure,
            "n_decided": n_dec,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_rate": rate,
            "wilson_ci95": [lo, hi],
            "label_counts": {str(k): int(v) for k, v in label_dist.items()},
        }
        counts[tier] = (n_pos, n_neg)

    def _fisher(t_a, t_b):
        pa, na = counts[t_a]
        pb, nb = counts[t_b]
        if (pa + na) == 0 or (pb + nb) == 0:
            return {"odds_ratio": float("nan"), "p_value": float("nan")}
        odds, p = fisher_exact([[pa, na], [pb, nb]], alternative="two-sided")
        return {"odds_ratio": float(odds), "p_value": float(p)}

    fisher_tests = {
        "strong_vs_weak": _fisher("strong", "weak"),
        "strong_vs_mid": _fisher("strong", "mid"),
        "mid_vs_weak": _fisher("mid", "weak"),
    }

    kappa = None
    if annotator2_col and annotator2_col in merged.columns:
        raw2 = merged[annotator2_col].fillna("").astype(str).str.strip().str.lower()
        both_valid = raw.isin(valid) & raw2.isin(valid)
        if both_valid.any():
            b1 = np.where(raw.isin(POS_LABELS), 1, np.where(raw.isin(NEG_LABELS), 0, -1))
            b2 = np.where(raw2.isin(POS_LABELS), 1, np.where(raw2.isin(NEG_LABELS), 0, -1))
            both_dec = (b1 >= 0) & (b2 >= 0)
            kappa = {
                "n_5class": int(both_valid.sum()),
                "kappa_5class": float(cohen_kappa_score(raw[both_valid], raw2[both_valid])),
                "n_binary": int(both_dec.sum()),
                "kappa_binary": float(cohen_kappa_score(b1[both_dec], b2[both_dec])) if both_dec.any() else float("nan"),
            }

    return {
        "n_rows": int(len(merged)),
        "strata": strata,
        "fisher_tests": fisher_tests,
        "cohen_kappa": kappa,
        "note": "Unweighted overall Precision/Recall/F1 omitted intentionally because sampling is stratified equally (strong/mid/weak).",
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate completed F3 manual edge audit")
    ap.add_argument("--sample", default="edge_audit_sample.csv")
    ap.add_argument("--key", default="edge_audit_key.csv")
    ap.add_argument("--label_col", default="label_uses_extends_background_compare_unsure")
    ap.add_argument("--annotator2_col", default=None)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    res = evaluate_audit(
        pd.read_csv(args.sample),
        pd.read_csv(args.key),
        label_col=args.label_col,
        annotator2_col=args.annotator2_col,
    )
    print(json.dumps(res, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
