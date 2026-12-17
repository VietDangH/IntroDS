"""Aggregate comparisons by family without giving large families extra weight.

Run with python -m comparison.analyze comparison/results. Both split files
can be present or a single completed split can be summarized in isolation.
In the raw rows the cross-split purge is called outside_dev for both splits.
Here the view names identify which split's evidence IDs were removed.
"""

import argparse
import csv
import json
from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path

import numpy as np

CONFIG = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf8"))
PRIMARY = CONFIG["primary"]
MEASURES = (
    "matched",
    "hits",
    "spread",
    "paths",
    "breadth",
    "recall",
    "support",
    "hit_rate",
    "utility",
    "unjudged",
)
# Each difference is first method minus second. Only the first three rows
# of the contrast plan at the primary depth on unpurged test data are main.
MAIN = (
    ("Combined", "OldFinal"),
    ("Combined", "Current"),
    ("OldFinal", "Current"),
)
DIAGNOSTIC = (
    ("Combined", "NoCoverage"),
    ("Combined", "NoGraph"),
    ("Combined", "FixedCombined"),
    ("Combined", "PairedE1"),
    ("Combined", "PairedOld"),
    ("Current", "AlwaysOpen"),
    ("Current", "FixedCurrent"),
    ("Current", "PairedE1"),
    ("PairedOld", "OldFinal"),
    ("PairedOld", "PairedE1"),
    ("FixedCombined", "FixedCurrent"),
    ("FixedCombined", "OldFinal"),
    ("FixedCombined", "Light"),
    ("FixedCombined", "E1"),
    ("FixedCurrent", "E1"),
    ("OldFinal", "E1"),
    ("OldFinal", "OpenOld"),
    ("FixedCombined", "OpenCombined"),
    ("OpenCombined", "OpenOld"),
    ("OpenOld", "Hybrid"),
    ("OpenCombined", "Hybrid"),
) + tuple((a, b) for a in ("Combined", "Current", "OldFinal") for b in ("Hybrid", "Dense", "BM25"))


def load_rows(path):
    """Refuse duplicate, misaligned or incomplete method panels."""
    panels = defaultdict(dict)
    metadata = {}
    for n, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        qid, k, method = r["qid"], r["k"], r["method"]
        panel = panels[k, method]
        if qid in panel:
            raise ValueError(f"{path}:{n} repeated {qid}, {method}, k={k}")
        if k < 1 or len(r["ids"]) > k or len(set(r["ids"])) != len(r["ids"]):
            raise ValueError(f"{path}:{n} invalid selected set")
        signature = (
            r["family"],
            r["eligible"],
            r["total"],
            r["npaths"],
            r["outside_dev"]["recall"] is not None,
        )
        if metadata.setdefault(qid, signature) != signature:
            raise ValueError(f"{path}:{n} inconsistent metadata or sensitivity view for {qid}")
        if (r["scores"]["recall"] is not None) != bool(r["eligible"]):
            raise ValueError(f"{path}:{n} inconsistent eligibility")
        for key in ("scores", "outside_dev"):
            s = r[key]
            if not (
                0 <= s["matched"] <= min(s["hits"], s["paths"])
                and s["hits"] <= len(r["ids"])
                and s["unjudged"] + s["hits"] == len(r["ids"])
            ):
                raise ValueError(f"{path}:{n} invalid {key} counts")
        panel[qid] = r
    if not metadata:
        raise ValueError(f"{path} has no rows")
    for name, panel in panels.items():
        if panel.keys() != metadata.keys():
            raise ValueError(
                f"{path} incomplete panel {name}, missing {sorted(metadata.keys()-panel.keys())}"
            )
    return panels


def family_means(panel, key):
    """Return one row per family and counts of contributing surveys by endpoint."""
    values = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for qid in sorted(panel):
        r = panel[qid]
        group = values[r["family"]]
        s = r[key]
        n = len(r["ids"])
        k = r["k"]
        group["fill"].append(n / k)
        group["selected"].append(n)
        group["empty_rate"].append(int(n == 0))
        group["underfill_rate"].append(int(n < k))
        counts["empty"] += n == 0
        counts["underfilled"] += n < k
        # Original-source recovery always uses every survey as published.
        # In the purged view the numerator is the surviving subset of hits.
        group["recovery"].append(s["hits"] / r["total"])
        d = r["scores"].get("dissimilarity", r.get("dissimilarity"))
        if d is not None and n >= 2:
            group["dissimilarity"].append(d)
            counts["pair_surveys"] += 1
        if s["recall"] is None:
            continue
        counts["linked_surveys"] += 1
        counts["zero_hit_surveys"] += s["hits"] == 0
        group["zero_hit_rate"].append(int(s["hits"] == 0))
        for name in MEASURES:
            if not isfinite(s[name]):
                raise ValueError(f"{qid} has invalid {key}.{name}")
            group[name].append(s[name])
    means = {
        family: {name: fsum(v) / len(v) for name, v in columns.items()}
        for family, columns in sorted(values.items())
    }
    return means, counts


def summarize(panel, key):
    means, counts = family_means(panel, key)
    summary = {
        "surveys": len(panel),
        "families": len(means),
        "linked_surveys": counts["linked_surveys"],
        "linked_families": sum("hits" in row for row in means.values()),
        "pair_surveys": counts["pair_surveys"],
        "pair_families": sum("dissimilarity" in row for row in means.values()),
        "empty": counts["empty"],
        "underfilled": counts["underfilled"],
        "zero_hit_surveys": counts["zero_hit_surveys"],
    }
    for name in (
        *MEASURES,
        "zero_hit_rate",
        "recovery",
        "fill",
        "selected",
        "empty_rate",
        "underfill_rate",
        "dissimilarity",
    ):
        vals = [g[name] for g in means.values() if name in g]
        summary[name] = fsum(vals) / len(vals) if vals else None
    return summary, means


def compare(panels, means, key, k):
    """Paired percentile intervals using shared draws of linked test families."""
    any_method = next(iter(means))
    families = [f for f, g in means[any_method].items() if "hits" in g]
    if not families:
        return
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    draws = rng.integers(0, len(families), size=(CONFIG["bootstrap_replicates"], len(families)))
    for a, b in MAIN + DIAGNOSTIC:
        if a not in means or b not in means:
            continue
        left, right = panels[k, a], panels[k, b]
        linked = [q for q, row in left.items() if row[key]["recall"] is not None]
        changed = {q for q in left if set(left[q]["ids"]) != set(right[q]["ids"])}
        for metric in ("matched", "hits"):
            x = np.asarray([means[a][f][metric] for f in families])
            y = np.asarray([means[b][f][metric] for f in families])
            delta = x - y
            low, high = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
            yield dict(
                role="main" if key == "scores" and (a, b) in MAIN else "diagnostic",
                a=a,
                b=b,
                metric=metric,
                surveys=len(linked),
                families=len(families),
                mean_a=x.mean(),
                mean_b=y.mean(),
                delta=delta.mean(),
                low=low,
                high=high,
                wins=int((delta > 0).sum()),
                ties=int((delta == 0).sum()),
                losses=int((delta < 0).sum()),
                changed_sets=len(changed),
                all_surveys=len(left),
                changed_linked_sets=len(changed.intersection(linked)),
            )


def analyze(panels, split):
    summary, contrasts = [], []
    for key, view in (
        ("scores", "primary"),
        ("outside_dev", "outside_test" if split == "dev" else "outside_dev"),
    ):
        for k in sorted({k for k, _ in panels}):
            means = {}
            for depth, method in sorted(panels):
                if depth != k:
                    continue
                row, means[method] = summarize(panels[k, method], key)
                summary.append(dict(split=split, view=view, k=k, method=method, **row))
            if split == "test" and k == PRIMARY:
                contrasts.extend(
                    dict(split=split, view=view, k=k, **row) for row in compare(panels, means, key, k)
                )
    return summary, contrasts


def save(path, rows):
    if rows:
        with path.open("w", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    summary, contrasts = [], []
    seen = set()
    for split in ("dev", "test"):
        path = root / (split + ".jsonl")
        if not path.is_file():
            continue
        panels = load_rows(path)
        families = {row["family"] for row in next(iter(panels.values())).values()}
        if families & seen:
            raise ValueError(f"Development and test share families {families & seen}")
        seen.update(families)
        rows, comparisons = analyze(panels, split)
        summary.extend(rows)
        contrasts.extend(comparisons)
    if not summary:
        parser.error(f"No dev.jsonl or test.jsonl in {root}")
    save(root / "summary.csv", summary)
    save(root / "contrasts.csv", contrasts)


if __name__ == "__main__":
    main()
