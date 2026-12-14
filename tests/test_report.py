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


def test_report_figure_pairs():
    source = "\n".join(p.read_text(encoding="utf8") for p in REPORT.glob("*.tex"))
    names = re.findall(r"\\plate\{([\w_]+)\}", source)
    assert names and len(names) == len(set(names))
    for suffix in ("pdf", "svg"):
        assert set(names) == {p.stem for p in FIGURES.glob(f"*.{suffix}")}
    for name in names:
        assert (FIGURES / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
        assert ET.parse(FIGURES / f"{name}.svg").getroot().tag == "{http://www.w3.org/2000/svg}svg"
