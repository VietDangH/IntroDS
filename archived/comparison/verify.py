"""Offline release checks. Run from the extracted project root."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from comparison.analyze import load_rows, analyze

R = Path("comparison/results")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path


def check_table(path, rows):
    with path.open(encoding="utf8") as stream:
        saved = list(csv.DictReader(stream))
    assert len(rows) == len(saved)
    for row, expected in zip(rows, saved):
        for key, value in row.items():
            if isinstance(value, (int, float, np.number)):
                assert np.isclose(float(expected[key]), value, atol=1e-10, rtol=0), (path, key)
            else:
                assert expected[key] == str(value), (path, key)


def verify():
    release = Path("comparison/checksums.json")
    if release.is_file():
        for name, sha in read(release).items():
            check(Path(name), sha)
    for name, sha in read(R / "inputs.json")["hashes"].items():
        if name == "queries.npz":
            assert read(R / "environment.json")["sha"] == sha
        else:
            check(Path(name) if "/" in name else R / name, sha)
    for name, sha in read(R / "complete.json")["hashes"].items():
        check(R / name, sha)
    split = read(R / "split.json")
    assert len(split) == 156
    assert not (
        {v["family"] for v in split.values() if v["split"] == "dev"}
        & {v["family"] for v in split.values() if v["split"] == "test"}
    )
    lock = read(R / "lock.json")
    assert lock["stamp"] == read(R / "complete.json")["stamp"] == read(R / "inputs.json")["stamp"]
    assert lock["old_final"] == "E6"
    panels = {}
    for root, phases in [(R, ["dev", "test"]), (R / "ungated", ["test"])]:
        summary = []
        contrasts = []
        for phase in phases:
            panel = load_rows(root / (phase + ".jsonl"))
            queries = {i for i, r in split.items() if r["split"] == phase}
            assert all(set(p) == queries for p in panel.values())
            assert len(panel) == (65 if phase == "test" else 8)
            ss, cc = analyze(panel, phase)
            summary += ss
            contrasts += cc
            if phase == "dev":
                election = {
                    r["method"]: (r["matched"], r["hits"]) for r in ss if r["view"] == "primary"
                }
                assert max(election, key=election.get) == lock["old_final"]
            else:
                for k in (5, 15, 30):
                    for q in queries:
                        assert panel[k, "OldFinal"][q]["ids"] == panel[k, "E6"][q]["ids"]
                        assert (
                            len(
                                {
                                    len(panel[k, m][q]["ids"])
                                    for m in ["OldFinal", "Current", "Combined"]
                                }
                            )
                            == 1
                        )
                panels[root] = panel
        check_table(root / "summary.csv", summary)
        check_table(root / "contrasts.csv", contrasts)
    for fixed, opened in [("OpenOld", "OldFinal"), ("OpenCombined", "FixedCombined"), ("Hybrid", "E1")]:
        for q, row in panels[R][15, fixed].items():
            assert row["ids"] == panels[R / "ungated"][15, opened][q]["ids"]
    with (R / "mechanisms.csv").open(encoding="utf8") as stream:
        ablation = list(csv.DictReader(stream))
    assert len(ablation) == 536
    for row in ablation:
        if row["method"] in ("E6", "NoImportance"):
            m = "E6" if row["method"] == "E6" else "E5"
            expected = panels[R][15, m][row["qid"]]
            assert expected["ids"] == row["ids"].split()
    print(
        "Verified source and result hashes, split, development lock, set panels, paired tables and controls."
    )


if __name__ == "__main__":
    verify()
