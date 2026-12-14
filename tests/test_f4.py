from dataclasses import replace
import csv
import json
import math

import numpy as np
import pytest

from f4.config import Config, FEATURES
from f4.corpus import Corpus, Snapshot
from f4.dataset import build_dataset
from f4.features import Annotations, QueryContext
from f4.index import TextIndex, build_index, topk
from f4.io import Paper, dump_json, write_line
from f4.prepare import deduplicate, main_rows, prepare
from f4.sampling import negatives
from s2_data.clean_for_embedding import clean_rows, embedding_text


def paper(pid, year=2020, text="graph learning attention", venue="V", keywords=("graph",), main=True):
    return Paper(pid, f"{text} {pid}", f"We study {text} and propose an efficient method for {text}.",
                 year, venue, keywords, main)


def corpus_fixture(edges=None):
    papers = [paper("A", 2016), paper("B", 2015, "matrix algebra"), paper("H1", 2019),
              paper("H2", 2020), paper("Q", 2021), paper("IN", 2021), paper("FUTURE", 2025, "futureword xyz")]
    # Original q->A; A->B; H1,H2 -> A; IN->q; future->A.
    edges = edges if edges is not None else [(4, 0, 2021), (0, 1, 2016), (2, 0, 2019),
                                            (3, 0, 2020), (5, 4, 2021), (6, 0, 2025)]
    return Corpus(papers, [e[0] for e in edges], [e[1] for e in edges], [e[2] for e in edges])


@pytest.fixture
def config():
    return Config(svd_dim=3, text_k=2, graph_k=2, min_eval_refs=1)


def compare_features(left, right):
    for key in FEATURES:
        if math.isnan(left[key]):
            assert math.isnan(right[key])
        else:
            assert left[key] == pytest.approx(right[key], abs=1e-6), key


def test_mask_both_directions_and_future():
    corpus = corpus_fixture()
    q = corpus.papers[4]
    snap = Snapshot(corpus, q)
    assert 4 not in snap.eligible and 6 not in snap.eligible
    assert not len(snap.refs(4)) and not len(snap.citers(4))
    assert set(snap.citers(0)) == {2, 3}
    assert snap.velocity[0] == 1
    assert corpus.positives(q) == {0}


def test_ppr_stationary_distribution(config):
    corpus = Corpus([paper("A"), paper("B")], [0], [1], [2020])
    snap = Snapshot(corpus, paper("new", 2021))
    p = snap.ppr([0], [1], config)
    assert p.sum() == pytest.approx(1)
    assert p[0] == pytest.approx(1 / (1 + config.alpha), abs=1e-7)
    assert p[1] == pytest.approx(config.alpha / (1 + config.alpha), abs=1e-7)
    assert np.all(snap.ppr([], [], config) == 0)


def test_hidden_edges_cannot_affect_retrieval_or_features(config):
    a = corpus_fixture()
    b = corpus_fixture([(4, 1, 2021), (0, 1, 2016), (2, 0, 2019), (3, 0, 2020), (3, 4, 2021)])
    index = TextIndex(a, config)
    left, right = QueryContext(a, index, a.papers[4], config), QueryContext(b, index, b.papers[4], config)
    assert left.candidates == right.candidates
    assert left.graph.fingerprint == right.graph.fingerprint
    compare_features(left.features(0), right.features(0))


def test_future_text_not_used_to_fit(config):
    a = corpus_fixture()
    b = Corpus(a.papers[:-1], a.source[:-1], a.target[:-1], a.edge_year[:-1])
    ia, ib = TextIndex(a, config), TextIndex(b, config)
    assert "futureword" not in ia.full_lexical.vectorizer.vocabulary_
    assert "FUTURE" not in ia.fit_ids
    ca, cb = QueryContext(a, ia, a.papers[4], config), QueryContext(b, ib, b.papers[4], config)
    compare_features(ca.features(0), cb.features(0))


def test_query_keywords_not_copied(config):
    corpus = corpus_fixture()
    index = TextIndex(corpus, config)
    query = replace(corpus.papers[4], keywords=("secret_label",))
    context = QueryContext(corpus, index, query, config)
    assert "secret_label" not in context.query_domains


@pytest.mark.parametrize("abstract", [
    r"<p>We study $\alpha$ attention in graph networks and propose a robust learning method for document classification.</p>",
    "N/A",
    " ".join(f"token{i}" for i in range(510)),
])
def test_corpus_cleaning_uses_existing_policy(abstract):
    row = {"paperId": "cleaning_test", "title": r"<b>Graph $\alpha$ learning</b>. ",
           "abstract": abstract, "year": 2021, "conference": "ACL"}
    expected = clean_rows([row], keep=("conference", "year"))[0]
    paper = Paper.parse(row, is_query=True)
    assert paper.title == expected["title"]
    assert paper.abstract == expected["abstract"]
    assert paper.text == expected["text"]
    assert paper.venue == "ACL" and paper.is_query
    assert len(paper.abstract.split()) <= 500
    if abstract == "N/A":
        assert paper.abstract == ""


@pytest.mark.parametrize("abstract", [r"We propose $\alpha$ attention.", "word " * 510])
def test_live_draft_matches_existing_embedding_text(abstract):
    row = {"paper_id": "draft_cleaning", "title": "<b>A draft</b>.",
           "abstract": abstract, "year": 2024}
    draft = Paper.parse(row, is_draft=True)
    assert draft.text == embedding_text(row["title"], abstract)
    assert draft.abstract  # A short live draft is not discarded like a corpus stub.
    assert len(draft.abstract.split()) <= 500


def test_formulas_missing_features_and_limits(config):
    corpus = corpus_fixture()
    index = TextIndex(corpus, config)
    context = QueryContext(corpus, index, corpus.papers[4], config)
    f = context.features(0)
    assert f["c15_log_age_gap"] == pytest.approx(math.log(6))
    assert f["c15_age_gap_squared"] == 25
    assert f["c14_velocity_2y"] == 1
    assert all(math.isnan(f[key]) for key in ("c4_dense_cosine", "c5_problem_method_cosine",
                                             "c6_method_method_cosine", "c13_seminal_probability"))
    assert len(context.candidates) <= 4
    assert len(context.candidates) == len(set(context.candidates))
    assert not {4, 6}.intersection(context.candidates)


def test_graph_expansion_finds_foundation(config, monkeypatch):
    corpus = corpus_fixture()
    index = TextIndex(corpus, config)
    monkeypatch.setattr(index, "retrieve", lambda *_: ([2, 3], [2, 3], np.zeros(7)))
    context = QueryContext(corpus, index, corpus.papers[4], replace(config, graph_k=1))
    assert context.graph_ids == [0]
    assert context.seed_counts[0] == 2


def test_negative_sampling_342_determinism_and_no_positive(config):
    papers = [paper("Q", 2021), paper("A", 2018), paper("B", 2019)]
    papers += [paper(f"N{i}", 2020) for i in range(30)]
    corpus = Corpus(papers, [0, 0], [1, 2], [2021, 2021])
    snap = Snapshot(corpus, papers[0])
    args = (corpus, papers[0], {1, 2}, snap, list(range(1, 33)), config)
    sources, audit = negatives(*args)
    assert [r["actual"] for r in audit] == [3, 4, 2, 3, 4, 2]
    for pid in ("A", "B"):
        chosen = [v for r in audit if r["positive_id"] == pid for v in r["negative_ids"]]
        assert len(chosen) == len(set(chosen)) == 9
        assert not {"Q", "A", "B"}.intersection(chosen)
    assert sources[1] == sources[2] == {"positive"}
    assert negatives(*args) == (sources, audit)


def test_negative_shortfall_visible(config):
    corpus = Corpus([paper("Q", 2021), paper("A", 2020)], [0], [1], [2021])
    args = (corpus, corpus.papers[0], {1}, Snapshot(corpus, corpus.papers[0]), [], config)
    _, audit = negatives(*args)
    assert sum(r["shortfall"] for r in audit) == 9
    with pytest.raises(ValueError, match="missing"):
        negatives(*args[:-1], replace(config, strict_negatives=True))


def test_sampling_pool_view_matches_materialized_random_sample():
    import random
    from f4.sampling import _Without

    for size in (0, 1, 9, 40, 2000, 200000):
        values = list(range(0, size * 2, 2))
        for excluded in (set(), {0, 2, 4, 7, 10, 18, size * 2 - 2}):
            expected = sorted(set(values) - excluded)
            actual = _Without(values, excluded)
            assert len(actual) == len(expected)
            for seed in (0, 42, 123456):
                for requested in (2, 4, 9):
                    count = min(len(expected), requested)
                    assert random.Random(seed).sample(actual, count) == random.Random(seed).sample(expected, count)


def test_compact_ppr_matches_full_graph_with_masked_nodes(config):
    corpus = corpus_fixture()
    snapshot = Snapshot(corpus, corpus.papers[4])
    for seeds, weights in (([0, 0, 2, 4, 6], [1., 2., 0.5, 5., 10.]),
                           (snapshot.eligible, np.arange(len(snapshot.eligible), dtype=float) + 1)):
        restart = np.zeros(len(corpus.ids))
        for node, weight in zip(seeds, weights):
            if snapshot.allowed[node] and weight > 0:
                restart[node] += weight
        restart /= restart.sum()
        score = restart.copy()
        for _ in range(config.ppr_iterations):
            updated = config.alpha * (snapshot.inbound @ score + score[snapshot.dangling].sum() * restart) + (1-config.alpha) * restart
            if np.abs(updated-score).sum() < config.ppr_tolerance:
                break
            score = updated
        assert np.allclose(snapshot.ppr(seeds, weights, config), updated, atol=1e-13, rtol=1e-13)


def test_dense_query_vector_product_matches_sparse_product(config):
    corpus = corpus_fixture()
    index = TextIndex(corpus, config)
    for query in corpus.papers:
        actual = index.query(query)
        expected = (index.full_lexical.tfidf @ actual.tfidf.T).toarray().ravel()
        assert np.array_equal(actual.tfidf_scores, expected)


def write_s2(folder, papers, refs, outside=()):
    folder.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("papers_final.jsonl", papers), ("references_final.jsonl", refs), ("outside_papers.jsonl", outside)):
        with (folder / filename).open("w", encoding="utf-8") as stream:
            for row in rows:
                write_line(stream, row)


def test_actual_s2_format_outside_alias_and_invalid_metadata(tmp_path, config):
    source, target = tmp_path / "data", tmp_path / "prepared"
    write_s2(source, [{"paperId": "Q", "title": "graph", "abstract": "method", "year": 2021,
                       "conference": "ACL", "citationCount": 999}],
             [{"paperId": "Q", "references": ["alias_A", "BAD", "FUTURE", "Q"]}],
             [{"paperId": "A", "title": "matrix", "year": 2018, "merged_ids": ["alias_A"]},
              {"paperId": "BAD", "title": "unknown", "year": None},
              {"paperId": "FUTURE", "title": "future", "year": 2025}])
    report = prepare(source, target, config)
    corpus = Corpus.load(target)
    q = corpus.papers[corpus.positions["Q"]]
    assert q.venue == "ACL"
    assert corpus.positives(q) == {corpus.positions["A"]}
    assert report["counts"]["invalid_outside_papers"] == 1
    assert report["counts"]["future_references_removed"] == 1
    assert "citationCount" not in q.as_dict()


def test_duplicate_edges_keep_original_availability(tmp_path, config):
    source, target = tmp_path / "data", tmp_path / "prepared"
    write_s2(source, [{"paperId": "preprint", "title": "same title", "abstract": "same abstract", "year": 2020, "venue": "arxiv"},
                      {"paperId": "conference", "title": "same title", "abstract": "same abstract", "year": 2021, "venue": "ACL"},
                      {"paperId": "A", "title": "old method", "abstract": "older", "year": 2018}],
             [{"paperId": "conference", "references": ["A"]}])
    prepare(source, target, config)
    corpus = Corpus.load(target)
    assert "conference" not in corpus.ids
    q = corpus.papers[corpus.positions["preprint"]]
    assert q.venue == "arxiv" and q.year == 2020
    assert corpus.positives(q) == set()
    assert corpus.edge_year.tolist() == [2021]


def test_dense_feature_values_and_shape_validation(tmp_path, config):
    corpus = corpus_fixture()
    index = TextIndex(corpus, config)
    np.save(tmp_path / "paper_ids.npy", np.array(corpus.ids))
    np.save(tmp_path / "full.npy", np.tile([1., 0.], (7, 1)))
    np.save(tmp_path / "problem.npy", np.tile([0., 1.], (7, 1)))
    np.save(tmp_path / "method.npy", np.tile([1., 0.], (7, 1)))
    index.attach_embeddings(tmp_path)
    context = QueryContext(corpus, index, corpus.papers[4], config)
    f = context.features(0)
    assert f["c4_dense_cosine"] == 1 and f["c5_problem_method_cosine"] == 0 and f["c6_method_method_cosine"] == 1
    with pytest.raises(ValueError, match="draft"):
        index.query(paper("new", 2024))


def test_annotation_validation(tmp_path, config):
    corpus = corpus_fixture()
    q = corpus.papers[4]
    snap = Snapshot(corpus, q)
    row = {"query_id": "Q", "paper_id": "A", "as_of_year": 2021,
           "snapshot_fingerprint": snap.fingerprint, "fit_until_year": 2020,
           "labels_until_year": 2020, "prediction_kind": "oof", "fold_id": 0,
           "seminal_probability": 0.8}
    path = tmp_path / "annotations.jsonl"
    def save(r):
        path.write_text(json.dumps(r) + "\n", encoding="utf-8")
    save(row)
    assert Annotations(path).query_rows(q, snap, config)["A"]["seminal_probability"] == 0.8
    for changed, error in (({"labels_until_year": 2025}, "future"),
                           ({"snapshot_fingerprint": "wrong"}, "snapshot"),
                           ({"prediction_kind": "heldout"}, "OOF"),
                           ({"seminal_probability": 9}, "probability")):
        save({**row, **changed})
        with pytest.raises(ValueError, match=error):
            Annotations(path).query_rows(q, snap, config)


def test_topk_ties_are_deterministic():
    assert topk(np.ones(100), np.arange(100), 3) == [0, 1, 2]
    assert topk(np.zeros(5), np.arange(5), 3) == []


def test_limited_main_sampling_covers_three_time_splits(tmp_path, config):
    path = tmp_path / "papers.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for year in (2024, 2022, 2020):
            for n in range(10):
                write_line(stream, {"paperId": f"{year}_{n}", "title": "paper", "year": year})
    selected = list(main_rows(path, 9, config))
    assert len(selected) == 9
    assert {year: sum(p["year"] == year for p in selected) for year in (2020, 2022, 2024)} == {2020: 3, 2022: 3, 2024: 3}
    assert selected == list(main_rows(path, 9, config))


def test_near_dedup_verifies_title_abstract_and_year():
    title = " ".join(f"word{i}" for i in range(30))
    papers = [Paper("first", title, "graph neural representation learning attention", 2020),
              Paper("second", title + " extra", "graph neural representation learning attention", 2021),
              Paper("different", title, "chemistry molecular bonds reactions", 2021),
              Paper("later", title, "graph neural representation learning attention", 2025)]
    canonical, aliases = deduplicate(papers, "near")
    assert aliases["second"] == "first"
    assert aliases["different"] == "different" and aliases["later"] == "later"
    assert len(canonical) == 3


def test_all_features_present_with_dense_and_annotation(tmp_path, config):
    corpus = corpus_fixture()
    index = TextIndex(corpus, config)
    for name in ("full", "problem", "method"):
        np.save(tmp_path / f"{name}.npy", np.tile([1., 0.], (7, 1)))
    np.save(tmp_path / "paper_ids.npy", np.array(corpus.ids))
    index.attach_embeddings(tmp_path)
    q = corpus.papers[4]
    snapshot = Snapshot(corpus, q)
    path = tmp_path / "annotations.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for pid in ("Q", "A"):
            write_line(stream, {"query_id": "Q", "paper_id": pid, "as_of_year": 2021,
                                "snapshot_fingerprint": snapshot.fingerprint, "fit_until_year": 2020,
                                "labels_until_year": 2020, "prediction_kind": "oof", "fold_id": 0,
                                "domain_tags": ["graph"], "seminal_probability": 0.8})
    context = QueryContext(corpus, index, q, config, Annotations(path))
    f = context.features(0)
    assert all(math.isfinite(value) for value in f.values())
    assert f["c13_seminal_probability"] == 0.8
    assert f["c16_domain_venue_match"] == 1.5


def test_late_snapshot_edges_do_not_appear_early():
    corpus = Corpus([paper("A", 2018), paper("B", 2017)], [0], [1], [2021])
    early = Snapshot(corpus, paper("query_early", 2020))
    late = Snapshot(corpus, paper("query_late", 2022))
    assert list(early.refs(0)) == []
    assert list(late.refs(0)) == [1]


def test_empty_query_retrieves_nothing(config):
    corpus = corpus_fixture()
    index = TextIndex(corpus, config)
    context = QueryContext(corpus, index, Paper("new", "zzzzxxxxx", "yyyyzzzz", 2024), config)
    assert context.candidates == []


def test_export_groups_and_test_no_positive_injection(tmp_path, config):
    source = tmp_path / "source"
    papers = [paper("A", 2016, "matrix algebra"), paper("H", 2020), paper("Q", 2021),
              paper("V", 2022), paper("T", 2024)]
    write_s2(source, [p.as_dict() for p in papers],
             [{"paperId": pid, "references": ["A"]} for pid in ("Q", "V", "T")])
    prepared, index, output = tmp_path / "prepared", tmp_path / "index", tmp_path / "dataset"
    prepare(source, prepared, config, dedup="none")
    build_index(prepared, index)
    report = build_dataset(prepared, index, output, text_k=1, graph_k=0)
    for split, qid in (("train", "Q"), ("val", "V"), ("test", "T")):
        with (output / f"{split}_pairs.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert {r["query_id"] for r in rows} == {qid}
        assert len(rows) == len({(r["query_id"], r["candidate_id"]) for r in rows})
        groups = json.loads((output / f"{split}_groups.json").read_text())
        assert sum(groups["group_sizes"]) == len(rows)
        if split != "train":
            with (output / "stage1_candidates.csv").open(encoding="utf-8-sig") as stream:
                retrieved = {r["candidate_id"] for r in csv.DictReader(stream) if r["query_id"] == qid}
            assert {r["candidate_id"] for r in rows} == retrieved
        else:
            assert any(r["candidate_id"] == "A" and r["label_cite"] == "1" for r in rows)
    assert report["missing_features"]["c13_seminal_probability"] > 0
    assert len(FEATURES) == 17
    with pytest.raises(ValueError, match="empty"):
        build_dataset(prepared, index, output)


@pytest.mark.parametrize("committed_partial", [False, True])
def test_resume_skips_completed_queries_and_recovers_uncommitted_tails(tmp_path, config, monkeypatch, committed_partial):
    import f4.dataset as dataset_module

    source = tmp_path / "source"
    papers = [paper("A", 2016, "matrix algebra"), paper("H", 2020), paper("Q", 2021),
              paper("W", 2021), paper("V", 2022), paper("T", 2024)]
    write_s2(source, [p.as_dict() for p in papers],
             [{"paperId": pid, "references": ["A"]} for pid in ("Q", "W", "V", "T")])
    prepared, index = tmp_path / "prepared", tmp_path / "index"
    prepare(source, prepared, config, dedup="none")
    build_index(prepared, index)
    baseline, interrupted = tmp_path / "baseline", tmp_path / "interrupted"
    expected = build_dataset(prepared, index, baseline)
    context = dataset_module.QueryContext

    def stop_on_second(corpus, index, query, *args, **kwargs):
        if query.paper_id == "W":
            raise RuntimeError("simulated interruption")
        return context(corpus, index, query, *args, **kwargs)

    monkeypatch.setattr(dataset_module, "QueryContext", stop_on_second)
    with pytest.raises(RuntimeError, match="simulated"):
        build_dataset(prepared, index, interrupted)
    names = ["train_pairs.csv", "val_pairs.csv", "test_pairs.csv", "stage1_candidates.csv",
             "queries.jsonl", "negative_sampling.jsonl"]
    prefixes = {name: (interrupted / name).read_bytes() for name in names}
    for name in ("train_pairs.csv", "stage1_candidates.csv", "negative_sampling.jsonl"):
        tail = next(line for line in (baseline / name).read_bytes().splitlines(keepends=True)
                    if (b'"query_id": "W"' in line or line.startswith(b"W,"))
                    and (name != "train_pairs.csv" or line.decode().split(",")[8] == "0"))
        with (interrupted / name).open("ab") as stream:
            stream.write(tail)
    with (interrupted / "queries.jsonl").open("ab") as stream:
        if committed_partial:
            stream.write(next(line for line in (baseline / "queries.jsonl").read_bytes().splitlines(keepends=True)
                              if b'"query_id": "W"' in line))
        else:
            stream.write(b'{"query_id": "W"')
    called = []

    def resume_context(corpus, index, query, *args, **kwargs):
        assert query.paper_id != "Q", "Completed query must never be recomputed"
        called.append(query.paper_id)
        return context(corpus, index, query, *args, **kwargs)

    monkeypatch.setattr(dataset_module, "QueryContext", resume_context)
    actual = build_dataset(prepared, index, interrupted, resume=True)
    assert called == ["W", "V", "T"]
    assert actual["resumed_queries"] == 1
    assert actual["missing_features"] == expected["missing_features"]
    for split in ("train", "val", "test"):
        for key in ("queries", "pairs", "positives", "shortfalls", "mean_candidate_recall"):
            assert actual["splits"][split][key] == expected["splits"][split][key]
        assert (interrupted / f"{split}_groups.json").read_bytes() == (baseline / f"{split}_groups.json").read_bytes()
    for name in names:
        assert (interrupted / name).read_bytes().startswith(prefixes[name])
        if name != "queries.jsonl":  # Snapshot timing varies between runs.
            assert (interrupted / name).read_bytes() == (baseline / name).read_bytes()
    assert len(list((interrupted / "resume_tails").iterdir())) == 4
    # A second resume of a completed export only regenerates summaries.
    called.clear()
    build_dataset(prepared, index, interrupted, resume=True)
    assert called == []
    before = {name: (interrupted / name).read_bytes() for name in names}
    with pytest.raises(ValueError, match="configuration or input selection changed"):
        build_dataset(prepared, index, interrupted, resume=True, max_queries=1)
    assert before == {name: (interrupted / name).read_bytes() for name in names}


def test_resume_can_stop_after_train_then_continue_validation_test(tmp_path, config, monkeypatch):
    import f4.dataset as dataset_module

    source = tmp_path / "source"
    papers = [paper("A", 2016, "matrix algebra"), paper("H", 2020), paper("Q", 2021),
              paper("W", 2021), paper("V", 2022), paper("T", 2024)]
    write_s2(source, [p.as_dict() for p in papers],
             [{"paperId": pid, "references": ["A"]} for pid in ("Q", "W", "V", "T")])
    prepared, index, output = tmp_path / "prepared", tmp_path / "index", tmp_path / "dataset"
    prepare(source, prepared, config, dedup="none")
    build_index(prepared, index)
    context = dataset_module.QueryContext

    def interrupted_context(corpus, index, query, *args, **kwargs):
        if query.paper_id == "W":
            raise RuntimeError("simulated interruption")
        return context(corpus, index, query, *args, **kwargs)

    monkeypatch.setattr(dataset_module, "QueryContext", interrupted_context)
    with pytest.raises(RuntimeError, match="simulated"):
        build_dataset(prepared, index, output)
    called = []

    def tracking_context(corpus, index, query, *args, **kwargs):
        called.append(query.paper_id)
        return context(corpus, index, query, *args, **kwargs)

    monkeypatch.setattr(dataset_module, "QueryContext", tracking_context)
    report = build_dataset(prepared, index, output, resume=True, stop_after_split="train")
    assert called == ["W"]
    assert report["completed_splits"] == ["train"]
    assert not report["all_splits_complete"]
    assert report["splits"]["train"]["queries"] == 2
    assert report["splits"]["val"]["queries"] == report["splits"]["test"]["queries"] == 0
    progress = json.loads((output / "progress.json").read_text())
    assert progress["completed_queries"] == progress["total_queries"] == 2
    train_bytes = (output / "train_pairs.csv").read_bytes()
    called.clear()
    report = build_dataset(prepared, index, output, resume=True)
    assert called == ["V", "T"]
    assert report["all_splits_complete"]
    assert report["completed_splits"] == ["train", "val", "test"]
    assert (output / "train_pairs.csv").read_bytes() == train_bytes


def test_parallel_export_matches_serial_pairs_and_order(tmp_path, config):
    source = tmp_path / "source"
    papers = [paper("A", 2016, "matrix algebra"), paper("H", 2020)]
    papers += [paper(f"Q{i}", year) for i, year in enumerate((2019, 2020, 2021, 2022, 2023, 2024))]
    write_s2(source, [p.as_dict() for p in papers],
             [{"paperId": p.paper_id, "references": ["A"]} for p in papers[2:]])
    prepared, index = tmp_path / "prepared", tmp_path / "index"
    prepare(source, prepared, config, dedup="none")
    build_index(prepared, index)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    left = build_dataset(prepared, index, serial)
    right = build_dataset(prepared, index, parallel, workers=4)
    for name in ("train_pairs.csv", "val_pairs.csv", "test_pairs.csv", "stage1_candidates.csv",
                 "negative_sampling.jsonl", "train_groups.json", "val_groups.json", "test_groups.json"):
        assert (serial / name).read_bytes() == (parallel / name).read_bytes(), name
    def records(path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row.pop("stage1_ms")
            row.pop("snapshot_ms")
        return rows
    assert records(serial / "queries.jsonl") == records(parallel / "queries.jsonl")
    assert left["missing_features"] == right["missing_features"]
    for split in ("train", "val", "test"):
        for key in ("queries", "pairs", "positives", "shortfalls", "mean_candidate_recall"):
            assert left["splits"][split][key] == right["splits"][split][key]
