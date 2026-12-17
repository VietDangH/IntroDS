"""Summarize recorded pool reach, operational cost and post-lock E6 ablations."""

import csv
from pathlib import Path
import sys
import json
from collections import Counter
import numpy as np
import pandas as pd


def diagnostic(folder):
    info = json.loads((folder / "test_diagnostics.json").read_text())
    rows = list(info.values())
    report = {}
    for m in (
        "probes",
        "positive",
        "charged",
        "duplicates",
        "extra",
        "gained_hits",
        "lost_hits",
        "renewal_change",
        "groups",
        "scans",
        "screen",
        "eligible",
        "purged",
    ):
        a = np.array([r[m] for r in rows])
        report[m] = dict(
            total=int(sum(a.tolist())),
            positive=int((a > 0).sum()),
            mean=float(a.mean()),
            median=float(np.median(a)),
            maximum=int(a.max()),
        )
    report["pools"] = {
        p: {m: sum(r[p][m] for r in rows) for m in ("n", "hits", "matched")}
        for p in ("ordinary", "paired", "alternative", "open")
    }
    report["pool_difference"] = sum(
        r["extra"] > 0 or r["paired"]["n"] != r["ordinary"]["n"] for r in rows
    )
    report["negative_turns"] = sum(g < 0 for r in rows for g in r["gains"])
    times = []
    for r in rows:
        t = r["timing"]
        ot = t["ordinary"]
        base = t["retrieval"]
        current = base + t["paired"]
        old = base + ot["graph"] + ot["facets"] + ot["E6"]
        comb = current + t["paired_features"]["graph"] + t["combined"]["Combined"]
        times.append(
            dict(
                retrieval=base,
                graph=ot["graph"],
                facets=ot["facets"],
                e6=ot["E6"],
                paired=t["paired"],
                cover=t["combined"]["Combined"],
                OldFinal=old,
                Current=current,
                Combined=comb,
                wall=t["wall"],
            )
        )
    report["time_s"] = {
        k: {"mean": float(v.mean()), "median": float(v.median()), "p95": float(v.quantile(0.95))}
        for k, v in pd.DataFrame(times).items()
    }
    report["ordinary_ppr_failures"] = sum(
        bool(r["ordinary"]["n"]) and not r["timing"]["ordinary"]["converged"] for r in rows
    )
    report["ordinary_available"] = np.mean(
        [r["timing"]["ordinary"]["available"] for r in rows if r["ordinary"]["n"]]
    )
    report["fewer_than_200"] = sum(r["screen"] < 200 for r in rows)
    if (folder / "mechanisms.csv").exists():
        df = pd.read_csv(folder / "mechanisms.csv")
        report["screen_hits"] = int(df[df.method == "E6"].screen_hits.sum())
        mean = (
            df[df.eligible > 0].groupby(["family", "method"])[["matched", "hits"]].mean().reset_index()
        )
        rng = np.random.default_rng(20261213)
        a = mean.pivot(index="family", columns="method", values="matched")
        ix = rng.integers(0, len(a), (10000, len(a)))
        diagnostics = mean.groupby("method")[["matched", "hits"]].mean()
        diagnostics["changed"] = df.groupby("method").changed.sum()
        for name in a:
            delta = (a.E6 - a[name]).to_numpy()
            diagnostics.loc[name, "E6_minus_variant"] = delta.mean()
            diagnostics.loc[name, ["lower", "upper"]] = np.percentile(
                delta[ix].mean(axis=1), [2.5, 97.5]
            )
        diagnostics.to_csv(folder / "ablation_summary.csv")
    (folder / "diagnostics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    diagnostic(Path(sys.argv[1]))
