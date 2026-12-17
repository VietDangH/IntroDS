"""Check the public output against its source index, including the two-page accounting."""

from bisect import bisect_left
from itertools import combinations

from .index import tokens


def require(ok, reason):
    if not ok:
        raise ValueError(f"Inconsistent reading map: {reason}")


def validate(result, index):
    trace = result["trace"]
    cfg = result["settings"]
    papers = result["papers"]
    groups = result["directions"]
    ids = set(papers)
    seen = set(trace["initial"])
    cost = len(seen)
    require(cost == len(trace["initial"]), "repeated initial paper")
    for k, t in enumerate(trace["turns"]):
        ordinary, directed = t["ordinary"], t.get("directed", [])
        union = set(ordinary + directed)
        require(union and not seen.intersection(union), "repeated or empty turn")
        require(
            len(set(ordinary)) == len(ordinary) and len(set(directed)) == len(directed),
            "duplicate within page",
        )
        require(t["cost"] == len(ordinary) + len(directed), "page cost")
        if directed:
            require(len(directed) == len(ordinary), "unequal pages")
            require(t["predicates"] == trace["builds"][k]["retained"], "changed predicates")
            require(set(t["votes"]) == union, "missing votes")
            require(t["overlap"] == sorted(set(ordinary) & set(directed)), "page overlap")

            def hits(page):
                return sum(t["votes"][key] == [t["direction"]] for key in page)

            gain = (hits(directed) - hits(ordinary)) / len(directed)
            require(t["gain"] == gain and t["closed"] == (gain <= 0), "renewal")
        seen.update(union)
        cost += t["cost"]
    require(len(seen) == trace["inspected"] and cost == trace["charged"] <= cfg["budget"], "budget")
    require(ids <= seen and (cfg["display"] is None or len(ids) <= cfg["display"]), "display")
    expected = set()
    for key, row in papers.items():
        i = bisect_left(index.ids, key)
        require(i < index.n and index.ids[i] == key, "non-core paper")
        source = index.paper(i)
        require(
            all(
                row[f] == source[f] for f in ("paperId", "title", "abstract", "year", "conference")
            ),
            "source",
        )
        expected.update((key, j) for j in source["refs"] if j in ids)
        require(row["groups"] == [g["id"] for g in groups if key in g["members"]], "assignment")
    require(
        expected == set(map(tuple, result["citations"]))
        and len(expected) == len(result["citations"]),
        "induced references",
    )
    require(
        set(result["unassigned"]) == {k for k, p in papers.items() if not p["groups"]}, "unassigned"
    )
    expected_links = {
        (g["id"], h["id"]): sorted(set(g["members"]) & set(h["members"]))
        for g, h in combinations(groups, 2)
        if set(g["members"]) & set(h["members"])
    }
    require(expected_links == {tuple(t["groups"]): t["papers"] for t in result["shared"]}, "links")

    def span(key, pos):
        text = papers[key][pos["field"]]
        require(0 <= pos["start"] < pos["end"] <= len(text), "source span")
        return text[pos["start"] : pos["end"]]

    for g in groups:
        anchors = set(g["anchors"])
        members = set(g["members"])
        require(len(anchors) == 2 and anchors <= members <= ids, "anchors")
        require(
            g["representative"] in members and set(g["evidence"]) == members,
            "representative or evidence",
        )
        pos = g["label_source"]
        require(
            pos["id"] in anchors and pos["field"] == "title" and span(pos["id"], pos) == g["label"],
            "label",
        )
        masked = set(tokens(result["topic"]) + tokens(g["label"]))
        for key, item in g["evidence"].items():
            peers = item["peers"]
            require({p["anchor"] for p in peers} == anchors - {key}, "peer coverage")
            require(item["score"] == min(p["score"] for p in peers) >= cfg["peer"], "support")
            for p in peers:
                terms = {entry["term"] for entry in p["tokens"]}
                require(len(terms) >= 2 and not terms & masked, "residual evidence")
                for entry in p["tokens"]:
                    term = entry["term"]
                    require(
                        term in tokens(span(key, entry["paper"]))
                        and term in tokens(span(p["anchor"], entry["anchor"])),
                        "evidence span",
                    )
