"""Cross-check the published figures against the analysis and ranking routines."""
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from e6.evaluate import metrics
from e6.ranking import scores
from e6.retrieve import reciprocal
from f4.rerank import combine_query_normalized_scores

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIGURES = REPORT / "figures"


def result(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf8"))


def test_citation_distributions():
    counts, corpus = result("citation_matrices"), result("corpus")
    year = np.asarray(counts["by_year"])
    venue = np.asarray(counts["by_venue"])
    assert year.sum() == venue.sum() == corpus["internal"]
    assert np.triu(year, k=1).sum() == corpus["later_internal_targets"]
    assert np.trace(venue) == 627881
    y = counts["years"].index(2025)
    assert year[y].sum() == 444154 and year[y, y-1] == 95662
    v = counts["venues"].index("CVPR")
    np.testing.assert_allclose(venue[v:, v] / venue[v:].sum(axis=1), [.415, .424, .416], atol=.0005)


def test_cohort_comparison():
    counts, corpus = result("citation_matrices"), result("corpus")
    matrix = np.asarray(counts["by_year"])
    end = counts["years"].index(2025)
    for publication, at_five, through_2025 in [(2015, 24.59, 46.71), (2019, 30.99, 35.17)]:
        col = counts["years"].index(publication)
        total = corpus["by_year"][str(publication)]
        series = matrix[col+1:end+1, col].cumsum() / total
        assert round(series[4], 2) == at_five
        assert round(series[-1], 2) == through_2025


def test_award_comparison():
    """Each row reports winners in the first 100 and 500 of the same ranking."""
    study = result("studies")["foundation"]
    n = study["award_n"]
    assert n == 46
    methods = ["Citations", "PageRank", "Authority", "Foundation", "Global"]
    rates = np.array([study["award_recall"][method] for method in methods])
    winners = np.rint(n * rates).astype(int)
    np.testing.assert_allclose(winners / n, rates, atol=.0005)
    np.testing.assert_array_equal(winners[:2], [[19, 29], [21, 36]])
    assert np.all(winners[:, 0] <= winners[:, 1])

    root = ET.parse(FIGURES / "graph_results.svg")
    labels = [el.text for el in root.iter("{http://www.w3.org/2000/svg}text")]
    assert f"Winners found (out of {n})" in labels
    for top100, top500 in winners:
        assert any(pair == (str(top100), str(top500)) for pair in zip(labels, labels[1:]))


def test_draft_curves():
    extra, draft = result("figure_data"), result("studies")["draft"]
    k = extra["cutoff"].index(10)
    for curve, model in [("BM25+", "BM25+"), ("Anchors", "Anchor"),
                         ("LambdaMART", "LambdaMART"), ("Combined", "Final")]:
        assert extra["draft_ndcg"][curve][k] == draft["test"][model][0]
        assert extra["draft_recall"][curve][k] == draft["test"][model][2]
    assert draft["alpha"][np.argmax(draft["validation_ndcg"])] == .25


def test_worked_rankings():
    combined = combine_query_normalized_scores(
        np.array([1., 4., 2., 0.]), np.array([7., 3., 1., 0.]), [4])
    np.testing.assert_allclose(combined, [.8125, .75, .375, 0])
    # A higher score means a better rank. B and E have no lexical match.
    fused = reciprocal(np.array([3, 0, 2, 1, 0]), positive=True) + reciprocal(np.array([4, 5, 3, 1, 2]))
    text, _, total = scores(fused, [0, 15, 3, 7, 255])
    ids = np.array(list("ABCDE"))
    assert "".join(ids[np.argsort(-text)]) == "ACDBE"
    assert "".join(ids[np.argsort(-total)]) == "EDCBA"
    for name, values, digits in [("blend", combined, 4), ("topic", total, 3)]:
        svg = (FIGURES / f"{name}.svg").read_text(encoding="utf8")
        for value in values:
            assert f"{value:.{digits}f}" in svg


def test_subtopic_reassignment():
    paths = {1: ["A", "B"], 2: ["B", "C"], 3: ["A"], 4: ["C"], 5: ["D"]}
    for size, expected in [(2, 2), (3, 3), (4, 3)]:
        found = metrics(list(paths)[:size], list(paths), paths)
        assert found["hits"] == size and found["matches"] == expected


def test_five_paper_network():
    from scipy.sparse import csr_matrix

    from f3.utils.graph_utils import (
        compute_hits_authority_csr,
        compute_kcore_undirected,
        compute_pagerank_csr,
    )

    links = {"BA", "CA", "DB", "DC", "EB", "ED"}
    graph = csr_matrix([[int(i + j in links) for j in "ABCDE"] for i in "ABCDE"])
    # A has no outgoing links. Its share returns to all five papers.
    first = compute_pagerank_csr(graph, max_iter=1)
    settled = compute_pagerank_csr(graph)
    np.testing.assert_allclose(first, [.404, .234, .149, .149, .064], atol=1e-6)
    np.testing.assert_allclose(settled, [.403, .200, .158, .140, .099], atol=.0005)
    svg = (FIGURES / "pagerank.svg").read_text(encoding="utf8")
    # Matplotlib places the source of each typeset matrix entry in an SVG comment.
    entries = re.findall(r"<!-- \$ (\d+\.\d+) \$ -->", svg)
    assert entries[-5:] == [f"{value:.3f}" for value in first]
    labels = re.findall(r">(\d\.\d{3})</text>", svg)
    assert labels[:5] == [f"{value:.3f}" for value in settled]

    # The HITS diagram omits the common normalization after each multiplication.
    authority, _ = compute_hits_authority_csr(graph, max_iter=2)
    displayed = np.array([4, 6, 3, 3, 0])
    np.testing.assert_allclose(authority, displayed / np.linalg.norm(displayed), atol=1e-6)
    np.testing.assert_array_equal(compute_kcore_undirected(5, *graph.nonzero()), [2] * 5)


def test_anchor_votes():
    similarity = np.array([1., .98, .95, .88, .86, .82, .80, .71, .59, .41])
    bibliographies = ["AB", "A", "A", "AB", "A", "A", "A", "AB", "C", "BC"]
    votes = np.array([[paper in refs for paper in "ABCD"] for refs in bibliographies])
    support = similarity @ votes
    np.testing.assert_allclose(support, [7, 3, 1, 0])
    svg = (FIGURES / "support.svg").read_text(encoding="utf8")
    for weight in support:
        assert f">{weight:.2f}<" in svg


def test_presentation_auc_and_draft_gain():
    from sklearn.metrics import dcg_score, ndcg_score

    from scripts.eval_f3_ground_truth import _fast_auc

    talks = np.array([.54, .70, .84])
    posters = np.array([.38, .54, .63, .92])
    auc = _fast_auc(talks, posters)
    assert auc == 7.5 / 12
    assert f"{auc:.3f}" in (FIGURES / "auc.svg").read_text(encoding="utf8")

    # X, Y and Z count for retrieval recall but cannot contribute to ideal gain.
    candidates, references = "ABCDEFGHIJ", set("ACXYZ")
    assert len(references.intersection(candidates)) / len(references) == .4
    found = np.array([[int(paper in references) for paper in candidates]])
    ranking = np.arange(10, 0, -1).reshape(1, -1)
    observed = dcg_score(found, ranking, k=10)
    ideal = dcg_score(found, found, k=10)
    svg = (FIGURES / "gain.svg").read_text(encoding="utf8")
    assert f"Observed   {observed:.3f}" in svg
    assert f"Ideal   {ideal:.3f}" in svg
    assert round(ndcg_score(found, ranking, k=10), 3) == .920


def test_report_figure_pairs():
    source = "\n".join(p.read_text(encoding="utf8") for p in REPORT.glob("*.tex"))
    names = re.findall(r"\\plate\{([\w_]+)\}", source)
    assert names and len(names) == len(set(names))
    for suffix in ("pdf", "svg"):
        assert set(names) == {p.stem for p in FIGURES.glob(f"*.{suffix}")}
    for name in names:
        assert (FIGURES / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
        assert ET.parse(FIGURES / f"{name}.svg").getroot().tag == "{http://www.w3.org/2000/svg}svg"
