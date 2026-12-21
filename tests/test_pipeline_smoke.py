"""Checks for Task 1 on a small network and the published study records."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from citations.__main__ import main
from citations.sample import build_sample
from f3.config import parse_args
from f3.data import build_g_flow, load_data
from f3.metrics import edge_evidence, reach_counts
from scripts.analyze_f3_clusters import recompute_cohort_for_clusters
from scripts.eval_f3_edge_audit import evaluate_audit
from scripts.eval_f3_paired import paired_auc
from scripts.export_f3_tables import cohort_sizes

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STUDY = RESULTS / "foundation"
GOLD = ROOT / "data" / "ground_truth"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_foundation_cli_and_cached_topics(tmp_path, monkeypatch):
    build_sample(tmp_path)
    monkeypatch.chdir(tmp_path)
    opts = ["foundation", "--embed_backend", "tfidf", "--k", "4", "--min_cohort", "3",
            "--min_cluster", "2"]
    main(opts)
    folder = tmp_path / "artifacts/f3"
    scores = pd.read_csv(folder / "f3_scores.csv")
    assert len(scores) == 51 and scores.cluster.nunique() == 4
    outside = scores.loc[~scores.in_corpus].iloc[0]
    assert outside.indeg == 1 and pd.isna(outside.S_seminal)
    eligible = scores.in_corpus & (scores.year <= 2023) & (scores.indeg >= 5)
    assert eligible.equals(scores.S_seminal.notna())
    assert (scores.window_eligible == scores.S_window.notna()).all()
    assert (scores.loc[scores.window_eligible, "year"] <= 2020).all()
    assert (scores.loc[scores.window_eligible, "indeg_W"] >= 5).all()
    ranks = scores.loc[eligible].copy()
    a = ranks[["indeg", "pagerank", "hits_auth", "kcore"]].rank(pct=True).mean(axis=1)
    f = ranks[["breadth_disp", "longevity", "desc_core"]].rank(pct=True).mean(axis=1)
    np.testing.assert_allclose(ranks.S_seminal, (a + f)/2)
    cohort, level, *_ = recompute_cohort_for_clusters(scores, scores.cluster.to_numpy(), min_cohort=3)
    np.testing.assert_allclose(cohort, scores.S_seminal_cohort)
    np.testing.assert_array_equal(level, scores.cohort_level)
    assert cohort_sizes(ranks).values.sum() == len(ranks)
    main(["foundation", "--cluster_state", str(folder / "cluster_state.npz"),
          "--min_cohort", "3", "--out_dir", "artifacts/reload"])
    rerun = pd.read_csv("artifacts/reload/f3_scores.csv")
    pd.testing.assert_frame_equal(scores, rerun)


def test_merged_external_ids_and_deduplication(tmp_path, monkeypatch):
    raw = build_sample(tmp_path)
    monkeypatch.chdir(tmp_path)
    with (raw / "outside_papers.jsonl").open("w", encoding="utf8") as f:
        f.write(json.dumps(dict(paperId="external", title="Outside paper", year=2013,
                                merged_ids=["alias"])) + "\n")
    with (raw / "references_final.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(dict(paperId="SURVEY_3", references=["alias", "SURVEY_3", "missing"])) + "\n")
    nodes, c, d = load_data(parse_args([]))
    assert len(c) == 283 and not np.any(c == d)
    assert np.count_nonzero(~nodes.in_corpus.values[d]) == 1


def test_chronology_and_removal_of_same_year_cycles():
    years = np.array([2019, 2020, 2020, 2020, 2021, np.nan])
    c = np.array([1, 1, 2, 3, 4, 4, 0])
    d = np.array([0, 2, 1, 2, 3, 5, 4])
    cf, df, stats = build_g_flow(c, d, years, len(years))
    assert stats["n_same_year_cycle"] == 2
    assert stats["n_reverse_year"] == stats["n_missing_year"] == 1
    assert list(zip(cf, df)) == [(1, 0), (3, 2), (4, 3)]


def test_unique_reach_and_window():
    # A reaches D and E by two paths each. F is weak and G takes four steps.
    adj = csr_matrix([[int(i+j in {"AB","AC","BD","CD","DE","EG"}) for j in "ABCDEFG"]
                      for i in "ABCDEFG"])
    total, early = reach_counts(adj, 3, np.array([2010, 2010, 2012, 2015, 2016, 2015, 2018]), W=5, chunk=2)
    assert total[0] == 4 and early[0] == 2


def test_one_available_signal_does_not_make_a_strong_link():
    nodes = pd.DataFrame(dict(year=[2023]*4, title=["Reference"]*4, abstract=[""]*4))
    c, d = np.zeros(3, int), np.array([1, 2, 3])
    adj = csr_matrix((np.ones(3), (c,d)), shape=(4,4))
    vectors = np.array([[1.,0.], [1.,0.], [0.,1.], [-1.,0.]])
    ev = edge_evidence(nodes, c, d, adj, vectors, np.ones(4,bool), np.array([3,0,0,0]), parse_args([]))
    assert list(ev["avail"]) == [1,1,1] and not ev["strong"].any()
    assert ev["s1"][0] == 1 and np.isnan(ev["s2"]).all()


def test_results_match_snapshot_and_cohorts():
    snapshot = read(RESULTS / "snapshot_check.json")
    study = read(RESULTS / "studies.json")["foundation"]
    results = read(STUDY / "gold_eval_results.json")
    assert snapshot["matched"] - snapshot["excluded_after_cutoff"] == snapshot["n_g_cite"]
    assert (snapshot["n_g_cite"] - snapshot["n_missing_year"] - snapshot["n_reverse_year"]
            - snapshot["n_same_year_cycle"] == snapshot["n_g_flow"] == sum(study["tiers"].values()))
    counts = pd.read_csv(STUDY / "cohort_sizes.csv", index_col=0)
    assert counts.loc[2016, "4"] == 14 and counts.loc[2016].sum() == 1704
    assert counts.loc[2017, "4"] == 38
    assert counts.where(counts>=30).sum().sum() == study["year_x_cluster"]
    assert counts.where(counts<30).sum().sum() == study["year_only"]
    assert counts.values.sum() == snapshot["eligible"]
    for key, expected, best, talks in [("global_pool","eligible",119,10062),("window_pool","window",92,7569)]:
        pool = results[key]
        assert pool["tier1"]["n_pool"] == snapshot[expected]
        assert pool["tier2"]["n_gold"] == best
        assert pool["tier3"]["n_joined_eval"] == talks
        metric = pool["tier3"]["metrics"]["pagerank"]
        auc = sum(row["auc"]*(row["n_pos"]+row["n_neg"]) for row in metric["strata"])/talks
        assert auc == pytest.approx(metric["pooled_auc"])


def test_audit_key_and_rates():
    labels = pd.read_csv(GOLD / "edge_audit_sample_filled.csv")
    key = pd.read_csv(GOLD / "edge_audit_key.csv")
    actual = evaluate_audit(labels, key)
    assert actual == read(STUDY / "audit_results.json")
    assert actual["n_rows"] == 210
    assert actual["strata"]["weak"]["n_decided"] == 68
    assert actual["strata"]["strong"]["label_counts"]["compare"] == 44
    assert actual["fisher_tests"]["strong_vs_weak"]["p_value"] == pytest.approx(.1549534116)
    with pytest.raises(ValueError):
        evaluate_audit(labels.iloc[1:], key)
    with pytest.raises(ValueError):
        evaluate_audit(pd.concat([labels, labels.iloc[:1]]), key)


def test_paired_auc_has_finite_intervals_for_small_strata():
    df = pd.DataFrame(dict(venue=["test"]*4, year=[2019]*4, is_pos=[1,0,1,0],
                           paperId=list("abcd"), model=[1,0,1,0], baseline=[0,1,0,1]))
    row, = paired_auc(df, {"global":set(df.paperId)}, 50, 42, [("model","baseline","global")])
    assert row["delta"] == row["lo"] == row["hi"] == 1


def test_unknown_flags_are_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--obs_yaer", "2025"])
