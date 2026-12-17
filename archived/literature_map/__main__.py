"""Command line for index construction, search and the report's worked example."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys

from .encoder import Specter, download
from .index import Index, prepare
from .search import Settings, search
from .report import render


def make_parser():
    parser = argparse.ArgumentParser(prog="python -m literature_map")
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="download pinned SPECTER2 files")
    build = commands.add_parser("prepare", help="build a reusable index")
    query = commands.add_parser("search", help="discover and organize core papers")
    demo = commands.add_parser("demo", help="reproduce the fictional worked example")
    for sub in (models, build, query):
        sub.add_argument("--models", type=Path, default=Path(".models"))
    for sub in (build, query):
        sub.add_argument("--device", default="auto")
        sub.add_argument("--index", required=True, type=Path)
    for sub in (demo, query):
        sub.add_argument("--json", type=Path, help="new JSON output file, otherwise stdout")
        sub.add_argument("--html", type=Path, help="new self-contained HTML reading map")
    build.add_argument("--source", required=True, type=Path)
    build.add_argument("--batch-size", type=int, default=16)
    build.add_argument("--resume", action="store_true")
    build.add_argument("--exclude", type=Path, help="one core ID per line, removed before indexing")
    query.add_argument("topic")
    query.add_argument("--notice", help="context note to show at the top of this reading map")
    query.add_argument("--settings", type=Path)
    query.add_argument("--venue", action="append")
    query.add_argument("--from-year", type=int)
    query.add_argument("--to-year", type=int)
    for f in fields(Settings):
        query.add_argument(
            "--" + f.name,
            type=float if isinstance(f.default, float) else int,
            help=f"override {f.name} (default {f.default})",
        )
    return parser


def execute(args):
    if args.command == "models":
        return download(args.models)
    if args.command == "prepare":
        exclude = args.exclude.read_text(encoding="utf8").splitlines() if args.exclude else []
        spec = prepare(
            args.source,
            args.index,
            Specter(args.models, args.device),
            batch_size=args.batch_size,
            exclude=filter(None, exclude),
            resume=args.resume,
            progress=lambda n, total: print(f"Encoded {n:,} / {total:,}", flush=True),
        )
        print(json.dumps(spec, indent=2))
        return

    paths = [p for p in (args.json, args.html) if p]
    if len({p.resolve() for p in paths}) != len(paths) or any(p.exists() for p in paths):
        raise ValueError("Choose distinct, new output paths. No file was overwritten.")
    if args.command == "demo":
        from .example import demo

        result = demo()
    else:
        config = json.loads(args.settings.read_text(encoding="utf8")) if args.settings else {}
        for f in fields(Settings):
            if (value := getattr(args, f.name)) is not None:
                config[f.name] = value
        settings = Settings(**config)
        if args.from_year and args.to_year and args.from_year > args.to_year:
            raise ValueError("from-year exceeds to-year")
        with Index(args.index, Specter(args.models, args.device)) as db:
            eligible = None
            if args.venue or args.from_year or args.to_year:
                eligible = set()
                for key, year, venue in db.db.execute(
                    "SELECT id,json_extract(data,'$.year'),json_extract(data,'$.conference') FROM papers"
                ):
                    if args.venue and venue not in args.venue:
                        continue
                    if args.from_year and (not year or year < args.from_year):
                        continue
                    if args.to_year and (not year or year > args.to_year):
                        continue
                    eligible.add(key)
            result = search(db, args.topic, settings, eligible_ids=eligible)
            if args.notice:
                result["notice"] = args.notice
            result["index"] = {
                k: db.spec[k]
                for k in ("format", "count", "files", "encoder", "digests", "preprocessing")
            }
            result["filters"] = dict(
                venues=args.venue, from_year=args.from_year, to_year=args.to_year
            )
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as handle:
            handle.write(data if path == args.json else render(result))
        print(f"Saved {path}", file=sys.stderr)
    if not args.json:
        print(data)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    try:
        execute(make_parser().parse_args())
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
