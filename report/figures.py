"""Build print figures in the order in which they appear in the paper."""
import argparse
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from report_art import style
from measurements import attention, corpus, graph_results, draft_results, selection, topic_results, cohorts, peer_groups, audit
from mechanisms import overview, views, evidence, reach, scoring, retrieval, blend, topic, matching
from walkthroughs import editions, pagerank, authority, similarity, support, auc, gain
from figure_tools import publish

FIGURES = (overview, corpus, editions, views, pagerank, authority, evidence, reach, scoring,
           cohorts, peer_groups, similarity, retrieval, support, blend, topic, attention,
           graph_results, auc, audit, gain, draft_results, matching, selection, topic_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Names to redraw, default all")
    args = parser.parse_args()
    style()
    functions = {f.__name__: f for f in FIGURES}
    for name in args.names or functions.keys():
        if name not in functions:
            parser.error(f"Unknown figure {name}")
        publish(functions[name](), name)
