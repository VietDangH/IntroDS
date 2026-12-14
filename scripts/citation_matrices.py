"""Count core citations by year and venue. Rows index citing papers."""
from pathlib import Path
import json
from e6.index import rows


def count(source):
    years = list(range(2010, 2027))
    venues = ["NeurIPS", "ICML", "ICLR", "JMLR", "AAAI", "CVPR", "ICCV", "ECCV"]
    metadata = {key: (years.index(p["year"]), venues.index(p["conference"]))
                for key, p in rows(source / "papers_final.jsonl")}
    annual = [[0] * len(years) for _ in years]
    cross = [[0] * len(venues) for _ in venues]
    for key, row in rows(source / "references_final.jsonl"):
        y, v = metadata[key]
        for ref in row["references"]:
            if ref in metadata:
                yr, vr = metadata[ref]
                annual[y][yr] += 1
                cross[v][vr] += 1
    return {"years": years, "by_year": annual, "venues": venues, "by_venue": cross}


if __name__ == "__main__":
    print(json.dumps(count(Path("data/raw")), indent=2))
