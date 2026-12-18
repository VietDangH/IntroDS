"""Configuration, argument parsing, logging, and shared text/stat helpers for F3."""

import argparse
import logging
import os
import re
import sys
import time
import warnings
from contextlib import contextmanager

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

warnings.filterwarnings("ignore", category=RuntimeWarning)
log = logging.getLogger("f3")

DEFAULT_CONFIG = dict(
    papers="papers_final.jsonl",
    refs="references_final.jsonl",
    outside="outside_papers.jsonl",
    out_dir="f3_final",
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
        logging.StreamHandler(sys.stdout),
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
    ap = argparse.ArgumentParser(description="F3 - Foundational paper ranking")
    ap.add_argument("--papers", default=None)
    ap.add_argument("--refs", default=None)
    ap.add_argument("--outside", default=None)
    ap.add_argument("--out_dir", default="f3_out")
    ap.add_argument("--embed_backend", choices=["auto", "st", "tfidf"], default="auto")
    ap.add_argument(
        "--st_model",
        default="allenai-specter",
        help="vd: allenai-specter | BAAI/bge-base-en-v1.5 | all-MiniLM-L6-v2 (nhanh)",
    )
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument(
        "--emb_cache",
        default=None,
        help="duong dan emb_cache.npz co san (neu khac <out_dir>/emb_cache.npz)",
    )
    ap.add_argument(
        "--recluster_from",
        default=None,
        help="duong dan cluster_state.npz cu de tai su dung E (PCA) va fit lai KMeans",
    )
    ap.add_argument(
        "--cluster_state",
        default=None,
        help="duong dan cluster_state.npz da luu -> bo qua embedding + KMeans (phan cum 1 lan)",
    )
    ap.add_argument(
        "--cluster_names",
        default=None,
        help="file ten cum (mac dinh: f3_clusters.csv canh cluster_state.npz; dung cot final_name neu co)",
    )
    ap.add_argument("--pca_dim", type=int, default=128)
    ap.add_argument("--k", type=int, default=None, help="dat co dinh so cum; mac dinh: tu chon bang silhouette")
    ap.add_argument("--k_min", type=int, default=6)
    ap.add_argument("--k_max", type=int, default=60)
    ap.add_argument("--k_tol", type=float, default=0.003, help="chon k nho nhat co silhouette >= max - k_tol")
    ap.add_argument("--k_step", type=int, default=2)
    ap.add_argument("--min_cluster", type=int, default=10)
    ap.add_argument("--window", type=int, default=5, help="W nam dau doi bai bao (khu thien kien tuoi)")
    ap.add_argument("--obs_year", type=int, default=None, help="mac dinh: nam lon nhat cua papers_final")
    ap.add_argument("--min_age", type=int, default=2, help="bai co tuoi < min_age -> too_recent")
    ap.add_argument("--min_cohort", type=int, default=30)
    ap.add_argument("--min_citers", type=int, default=5, help="< min_citers -> low_evidence")
    ap.add_argument("--shrink_m", type=float, default=5.0)
    ap.add_argument("--w_auth", type=float, default=0.5, help="trong so nhom Authority (nhom Foundation = 1 - w_auth)")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--core_hops", type=int, default=3)
    ap.add_argument("--q_pos", type=float, default=0.75, help="nguong phan vi de coi 1 tin hieu la duong tinh")
    ap.add_argument(
        "--min_adopt",
        type=int,
        default=3,
        help="so bai trich dan toi thieu dung thuat ngu de tin hieu s3 co hieu luc",
    )
    ap.add_argument("--max_terms", type=int, default=8, help="so thuat ngu ung vien toi da moi bai")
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
    ap.add_argument("--gold_titles", default=None, help="file txt, moi dong 1 tieu de bai 'nen tang' da biet")
    ap.add_argument("--top_n", type=int, default=20)
    ap.add_argument("--audit_n", type=int, default=210)
    ap.add_argument(
        "--keep_existing_audit",
        action="store_true",
        help="khong ghi de edge_audit_sample.csv / edge_audit_key.csv neu da ton tai trong out_dir",
    )
    ap.add_argument("--seed", type=int, default=42)

    cfg = DEFAULT_CONFIG if config is None else config
    valid_dests = {a.dest for a in ap._actions if a.dest != "help"}
    unknown_keys = sorted(set(cfg.keys()) - valid_dests)
    if unknown_keys:
        raise SystemExit(
            f"Loi CONFIG: khoa khong hop le {unknown_keys}. Cac khoa hop le: {sorted(valid_dests)}"
        )
    ap.set_defaults(**{k: v for k, v in cfg.items() if v is not None})
    return ap


def parse_args(argv=None, config=None):
    """Parse CLI args overlaid on validated CONFIG defaults."""
    ap = build_parser(config=config)
    args, _unknown = ap.parse_known_args(argv)
    for need in ("papers", "refs", "outside"):
        if not getattr(args, need):
            raise SystemExit(f"Thieu duong dan '{need}': dien vao CONFIG o dau file hoac truyen --{need}")
    return args
