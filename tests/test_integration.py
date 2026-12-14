"""Tests for shared entry points, corpus identity and query-level evaluation."""
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citations.__main__ import main
from citations.audit import audit
from e6.evaluate import evaluate, metrics
from e6.final import recommend
from e6.index import Recommender
from e6.prepare import prepare
from e6.ranking import unit_range
from f4.rerank import RAW_FEATURE_COLS, design, combine_query_normalized_scores, rank_draft


def jsonl(path, items):
    path.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf8")


@pytest.fixture
def source(tmp_path):
    jsonl(tmp_path / "papers_final.jsonl", [
        {"paperId": "b", "title": "Second study", "year": 2015, "abstract": "graph"},
        {"paperId": "a", "title": "First graph study", "year": 2014}])
    jsonl(tmp_path / "references_final.jsonl", [
        {"paperId": "b", "references": ["a", "other"]}, {"paperId": "a", "references": []}])
    jsonl(tmp_path / "outside_papers.jsonl", [{"paperId": "other", "cited_by_in_set": 1}])
    return tmp_path


def test_audit_and_release_check(source, capsys):
    main(["audit", str(source)])
    data = json.loads(capsys.readouterr().out)
    assert data["internal"] == data["external"] == data["outside_rows"] == 1
    assert data["core"] == data["edges"] == 2
    assert len(data["sha256"]) == 3 and data["nodes"] == 3
    with pytest.raises(SystemExit) as exc:
        main(["audit", str(source), "--check"])
    assert exc.value.code == 2 and "Different from" in capsys.readouterr().err


@pytest.mark.parametrize("targets, error", [(["a", "a"], "Duplicate"), (["b"], "self"), ([], "missing")])
def test_invalid_edges(source, targets, error):
    jsonl(source / "references_final.jsonl", [{"paperId": "b", "references": targets}])
    with pytest.raises(ValueError, match=error):
        audit(source)


def test_topic_index_alignment_and_integrity(source, monkeypatch):
    vector = np.eye(1, 384, dtype=np.float32)[0]
    monkeypatch.setattr("e6.prepare.batch_encoder", lambda device: lambda texts: np.tile(vector, (len(texts), 1)))
    dest = source / "index"
    prepare(source, dest, batch_size=1)
    with closing(Recommender(dest)) as db:
        assert db.ids == ("a", "b")
        assert db.incoming.tolist() == [1, 0]
        assert recommend(db, "graph", vector, k=2)[0]["paperId"] == "a"
        with pytest.raises(ValueError, match="topic"):
            recommend(db, "...", vector, k=1)
    with pytest.raises(FileExistsError):
        prepare(source, dest)
    (dest / "incoming.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="integrity"):
        Recommender(dest)
    assert unit_range([0, 0]).tolist() == [0, 0]
    assert unit_range([3, 3]).tolist() == [1, 1]


def test_paths_require_distinct_papers_and_macro_average():
    paths = {"p": ["A", "B"], "q": ["A"], "r": ["A"], "s": ["C"]}
    out = metrics(["p", "q", "r"], list(paths), paths)
    assert out["hits"] == 3 and out["matches"] == 2 and out["breadth"] == pytest.approx(2/3)
    assert metrics(["p"], ["p"], paths)["matches"] == 1
    with pytest.raises(ValueError, match="candidate"):
        metrics(["q"], ["p"], paths)
    rows = [dict(query_id=i, family=f, ranked=r, pool=list(paths), paths=paths)
            for i, (f, r) in enumerate([("A", ["p"]), ("A", ["q"]), ("B", ["p", "q", "s"])])]
    result = evaluate(rows + [dict(query_id=10, paths={})])
    assert result["linked"] == 3 and result["queries"] == 4
    assert result["metrics"]["matches"] == 2


def test_group_scaling():
    frame = pd.DataFrame({col: [0, 0, 0, 0] for col in RAW_FEATURE_COLS})
    frame["query_id"] = ["p", "p", "q", "q"]
    frame["c8_proxy_ref_frequency"] = [0, 2, 7, 7]
    X, groups = design(frame)
    assert X.shape == (4, 24) and groups.tolist() == [2, 2]
    scores = combine_query_normalized_scores(np.array([4, 2, 1, 3]), X[:, 7], groups)
    np.testing.assert_allclose(scores, [.25, .75, 0, .25])
    with pytest.raises(ValueError, match="Sort"):
        design(frame.iloc[::-1])


def test_draft_features_and_fitted_model(tmp_path):
    import lightgbm as lgb
    frame = pd.DataFrame({col: [0, 1, 2, 3] for col in RAW_FEATURE_COLS})
    frame["query_id"] = "one"
    frame["candidate_id"] = ["01", "02", "03", "04"]
    csv = tmp_path / "draft.csv"
    frame.to_csv(csv, index=False)
    assert rank_draft(csv, limit=1)[0]["paperId"] == "04"
    X, groups = design(frame)
    model = lgb.LGBMRanker(n_estimators=3, num_leaves=2, min_child_samples=1, verbosity=-1, n_jobs=1)
    model.fit(X, [0, 0, 1, 2], group=groups)
    weights = tmp_path / "model.txt"
    model.booster_.save_model(str(weights))
    result = rank_draft(csv, weights)
    assert len(result) == 4 and result[0]["paperId"] == "04"
    assert all(r["method"] == "hybrid_diversified" for r in result)
    frame["c4_dense_cosine"] = np.nan
    frame.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Dense features"):
        rank_draft(csv, weights)


def test_three_tasks_offline(capsys):
    main(["demo"])
    data = json.loads(capsys.readouterr().out)
    assert data["papers"] == 50 and data["edges"] == 283
    for task in ("foundation", "draft_anchor_baseline", "topic_hash_vector_demo"):
        assert len(set(data[task])) == 3


def test_report_inputs():
    results = Path(__file__).resolve().parents[1] / "results"
    get = lambda name: json.loads((results / f"{name}.json").read_text(encoding="utf8"))
    corpus, study, example = get("corpus"), get("studies"), get("attention")
    assert sum(corpus["by_venue"].values()) == sum(corpus["by_year"].values()) == corpus["core"]
    assert corpus["internal"] + corpus["external"] == corpus["edges"]
    assert sum(example["cited_by_year"].values()) == example["internal"]
    assert {i for i, j in example["edges_by_rank"] if j == 11} == set(range(1, 16)) - {11}
    draft, export = study["draft"], get("draft_export")
    assert draft["pairs"] == sum(v["pairs"] for v in export["splits"].values())
    assert draft["test_with_hits"] + draft["test_no_hits"] == export["splits"]["test"]["queries"]
