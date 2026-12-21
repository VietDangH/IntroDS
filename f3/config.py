"""Configuration, argument parsing, logging, and shared text/stat helpers for F3."""

import argparse
import logging
import os
import re
import sys
import time
from contextlib import contextmanager

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

log = logging.getLogger("f3")

DEFAULT_CONFIG = dict(
    papers="data/raw/papers_final.jsonl",
    refs="data/raw/references_final.jsonl",
    outside="data/raw/outside_papers.jsonl",
    out_dir="artifacts/f3",
    k=20,
    obs_year=2025,
    embed_backend="st",
    st_model="allenai-specter",
    emb_cache=None,
    recluster_from=None,
    cluster_state=None,
    cluster_names=None,
    gold_titles=None,
)

TOK = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

GENERIC_UNI = {
    "paper", "propose", "proposed", "method", "methods", "approach", "approaches", "novel", "new",
    "using", "based", "via", "towards", "toward", "model", "models", "learning", "network",
    "networks", "neural", "deep", "data", "dataset", "datasets", "framework", "efficient",
    "effective", "improving", "improved", "study", "analysis", "task", "tasks", "end", "system",
    "systems", "training", "image", "images", "video", "videos", "visual", "recognition",
}

NAME_STOP = set(ENGLISH_STOP_WORDS) | {
    "paper", "propose", "proposed", "method", "methods", "approach", "approaches", "novel", "new",
    "using", "based", "result", "results", "show", "shows", "demonstrate", "demonstrates",
    "present", "presents", "work", "task", "tasks", "existing", "experiments", "extensive",
    "however", "recent", "problem", "performance", "state", "art", "outperforms", "achieves",
    "achieve", "significantly", "effectiveness", "introduce", "introduced", "address",
    "challenging", "various", "well", "also", "different", "specific", "use", "used", "able",
    "http", "https", "www", "code", "available", "benchmark", "benchmarks", "dataset", "datasets",
    "model", "models", "data", "learning", "network", "networks", "neural", "deep",
    "framework", "training", "study", "analysis", "system", "systems", "algorithm", "algorithms",
    "mathbf", "mathcal", "mathrm", "mathbb", "textbf", "usepackage", "frac", "begin", "sep", "cite",
    "et", "al", "ref", "fig", "figure", "table", "arxiv", "preprint", "abstract", "pdf", "github", "com",
}


def teardown_logging():
    """Flush and close all active log handlers cleanly."""
    for h in list(log.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass
    log.handlers.clear()


def setup_logging(out_dir):
    """Configure stdout and file logging under <out_dir>/f3_run.log."""
    teardown_logging()
    os.makedirs(out_dir, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (
        logging.StreamHandler(sys.stderr),
        logging.FileHandler(os.path.join(out_dir, "f3_run.log"), mode="w", encoding="utf-8"),
    ):
        h.setFormatter(fmt)
        log.addHandler(h)


def section(title):
    """Write a formatted section banner to the F3 log."""
    log.info("")
    log.info("=" * 92)
    log.info(title)
    log.info("=" * 92)


@contextmanager
def timer(name):
    """Measure and log elapsed wall time for a pipeline step."""
    t0 = time.time()
    yield
    log.info(f"  [time] {name}: {time.time() - t0:.1f}s")


def log_stats(name, x):
    """Log count, mean, median, p90, p99, and max for a numeric array."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        log.info(f"  {name:<26} (khong co du lieu)")
        return
    q = np.percentile(x, [50, 90, 99])
    log.info(
        f"  {name:<26} n={x.size:>8} mean={x.mean():<10.4g} median={q[0]:<10.4g} "
        f"p90={q[1]:<10.4g} p99={q[2]:<10.4g} max={x.max():.4g}"
    )


def short(s, n=62):
    """Truncate a title or label safely to at most n characters."""
    s = str(s).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def build_parser(config=None):
    """Build ArgumentParser and validate CONFIG keys strictly before applying defaults."""
    ap = argparse.ArgumentParser(prog="python -m citations foundation", description="Rank influential papers", allow_abbrev=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--papers", help="Core paper metadata")
    ap.add_argument("--refs", help="Lists of references by paper")
    ap.add_argument("--outside", help="Cited papers outside the core collection")
    ap.add_argument("--out_dir", help="Directory for scores and diagnostics")
    ap.add_argument("--embed_backend", choices=["auto", "st", "tfidf"], default="auto")
    ap.add_argument(
        "--st_model",
        default="allenai-specter",
        help="Sentence Transformer model name or local path",
    )
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument(
        "--emb_cache",
        default=None,
        help="Reuse embeddings for the same papers and text",
    )
    ap.add_argument(
        "--recluster_from",
        default=None,
        help="Reuse reduced embeddings and refit the topic groups",
    )
    ap.add_argument(
        "--cluster_state",
        default=None,
        help="Load a saved topic model and skip clustering",
    )
    ap.add_argument(
        "--cluster_names",
        default=None,
        help="Optional names for a saved topic model",
    )
    ap.add_argument("--pca_dim", type=int, default=128)
    ap.add_argument("--k", type=int, default=None, help="Number of topic groups")
    ap.add_argument("--k_min", type=int, default=6)
    ap.add_argument("--k_max", type=int, default=60)
    ap.add_argument("--k_tol", type=float, default=0.003, help="Tolerance when choosing k by silhouette")
    ap.add_argument("--k_step", type=int, default=2)
    ap.add_argument("--min_cluster", type=int, default=10)
    ap.add_argument("--window", type=int, default=5, help="Years of follow-up for the window score")
    ap.add_argument("--obs_year", type=int, default=None, help="Last year of observed citations")
    ap.add_argument("--min_age", type=int, default=2, help="Minimum age in years")
    ap.add_argument("--min_cohort", type=int, default=30)
    ap.add_argument("--min_citers", type=int, default=5, help="Minimum number of citations")
    ap.add_argument("--shrink_m", type=float, default=5.0)
    ap.add_argument("--w_auth", type=float, default=0.5, help="Weight given to network position")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--core_hops", type=int, default=3)
    ap.add_argument("--q_pos", type=float, default=0.75, help="Minimum percentile for text and reference overlap")
    ap.add_argument(
        "--min_adopt",
        type=int,
        default=3,
        help="Minimum number of citing papers using a term",
    )
    ap.add_argument("--max_terms", type=int, default=8, help="Maximum candidate terms per title")
    ap.add_argument("--max_df_term", type=float, default=0.002)
    ap.add_argument("--min_prior_docs", type=int, default=500)
    ap.add_argument(
        "--desc_metric",
        default="desc_core",
        choices=["desc_core", "desc_2hop_all", "credit_evidence", "credit_frac"],
    )
    ap.add_argument(
        "--breadth_metric",
        default="breadth_disp",
        choices=["breadth_disp", "breadth_entropy", "breadth_nclusters"],
    )
    ap.add_argument("--gold_titles", default=None, help="One reference title per line for a quick check")
    ap.add_argument("--top_n", type=int, default=20)
    ap.add_argument("--audit_n", type=int, default=210)
    ap.add_argument(
        "--keep_existing_audit",
        action="store_true",
        help="Preserve existing audit rows and key",
    )
    ap.add_argument("--seed", type=int, default=42)

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    valid_dests = {a.dest for a in ap._actions if a.dest != "help"}
    unknown_keys = sorted(set(cfg.keys()) - valid_dests)
    if unknown_keys:
        raise SystemExit(
            f"Loi CONFIG: khoa khong hop le {unknown_keys}. Cac khoa hop le: {sorted(valid_dests)}"
        )
    ap.set_defaults(**cfg)
    return ap


def parse_args(argv=None, config=None):
    """Parse CLI args overlaid on validated CONFIG defaults."""
    ap = build_parser(config=config)
    args = ap.parse_args(argv)
    for need in ("papers", "refs"):
        if not getattr(args, need):
            raise SystemExit(f"Thieu duong dan '{need}': dien vao CONFIG o dau file hoac truyen --{need}")
    for key in ("window", "min_cohort", "core_hops", "min_citers", "batch_size", "pca_dim", "k_step"):
        if getattr(args, key) < 1:
            ap.error(f"--{key} must be positive")
    if args.k is not None and args.k < 1:
        ap.error("--k must be positive")
    if not (0 <= args.w_auth <= 1 and 0 <= args.q_pos <= 1 and 0 <= args.gamma < 1):
        ap.error("Use weights and percentiles in [0, 1] and gamma in [0, 1).")
    if not 1 <= args.max_terms <= 63 or args.min_age < 0 or args.shrink_m <= 0:
        ap.error("Use 1 to 63 terms, nonnegative min_age and positive shrink_m.")
    return args
