"""One command for the corpus checks and the three ranking tasks."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

TASKS = {
    "foundation": ("task1_influence.pipeline", "Rank papers in a graph snapshot"),
    "draft": ("task2_references.cli", "Prepare, retrieve and score draft references"),
    "topic-index": ("task3_reading_lists.prepare", "Build the core MiniLM and BM25 index"),
    "topic": ("task3_reading_lists.final", "Recommend a topic reading list"),
    "topic-eval": ("task3_reading_lists.evaluate", "Score rankings against linked survey paths"),
}


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in TASKS:
        return import_module(TASKS[args[0]][0]).main(args[1:])
    parser = argparse.ArgumentParser(description=__doc__, prog="python -m citations")
    sub = parser.add_subparsers(dest="command", required=True)
    for key, (_, help_text) in TASKS.items():
        sub.add_parser(key, help=help_text)
    audit = sub.add_parser("audit", help="Validate the source JSONL and count graph links")
    audit.add_argument("source", nargs="?", type=Path, default=Path("data/raw"))
    audit.add_argument("--check", action="store_true", help="Require the same files and statistics as the release")
    opts = parser.parse_args(args)
    from data.collection.audit import audit
    output = audit(opts.source)
    if opts.check:
        path = Path(__file__).resolve().parent / "data" / "results" / "corpus.json"
        expected = json.loads(path.read_text(encoding="utf8"))
        different = [key for key in expected if expected[key] != output.get(key)]
        if different:
            parser.error("Different from the study release: " + ", ".join(different))
    print(json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
