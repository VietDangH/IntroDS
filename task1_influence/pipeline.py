"""Compute three influence rankings from the course corpus."""

import numpy as np
import scipy.sparse as sp

from task1_influence.clustering import (
    cluster_nodes,
    display_names,
    load_cluster_state,
    name_clusters,
    save_cluster_state,
)
from task1_influence.config import log, parse_args, section, setup_logging, teardown_logging
from task1_influence.data import build_g_flow, load_data
from task1_influence.metrics import (
    compute_authority_metrics,
    compute_foundation_and_window_metrics,
    edge_evidence,
)
from task1_influence.scoring import (
    compute_scores_and_diagnostics,
    eval_gold_titles_smoke,
    save_outputs_and_audit,
)


def run_pipeline(argv=None, config=None):
    """Execute the full F3 foundational paper ranking pipeline."""
    args = parse_args(argv=argv, config=config)
    setup_logging(args.out_dir)
    try:
        return _run_pipeline_impl(args)
    finally:
        teardown_logging()


def _run_pipeline_impl(args):
    np.random.seed(args.seed)
    log.info(
        "Influence ranking | "
        + ", ".join(f"{k}={v}" for k, v in vars(args).items() if k not in ("papers", "refs", "outside"))
    )

    nodes, c, d = load_data(args)
    n = len(nodes)
    yr = nodes.year.values.astype(float)
    in_corpus = nodes.in_corpus.values
    obs_year = args.obs_year or int(np.nanmax(yr[in_corpus]))
    log.info(f"  obs_year (nam quan sat) = {obs_year}")

    keep = ~(yr[c] > obs_year) & ~(yr[d] > obs_year)   # NaN year -> False -> giữ cạnh
    log.info(f"  cat moc obs_year: loai {int((~keep).sum())} canh co dau mut nam > {obs_year}")
    c, d = c[keep], d[keep]

    if args.cluster_state:
        section("2. NAP LAI PHAN CUM DA LUU")
        cluster, E, has_emb, ctab = load_cluster_state(args.cluster_state, args.cluster_names, nodes)
        ctab["display_name"] = display_names(ctab)
    else:
        cluster, E, has_emb, texts_all = cluster_nodes(nodes, args, args.out_dir)
        ctab = name_clusters(nodes, cluster, E, has_emb, texts_all)
        ctab["final_name"] = ""
        ctab["display_name"] = display_names(ctab)
        save_cluster_state(args.out_dir, nodes, cluster, E, has_emb, ctab)

    k = len(ctab)
    log.info(
        "\n  DE XUAT TEN CUM (c-TF-IDF tren corpus; kem 3 bai corpus gan tam cum nhat de ban dat ten cuoi cung):"
    )
    for _, r in ctab.iterrows():
        n_corp_c = int(r["n_corpus"]) if "n_corpus" in r and not np.isnan(r["n_corpus"]) else -1
        ym_c = (
            f"{r.year_median_corpus:.0f}"
            if "year_median_corpus" in r and pd_notna(r.year_median_corpus)
            else "n/a"
        )
        ym_all = f"{r.year_median:.0f}" if pd_notna(r.year_median) else "n/a"
        log.info(
            f"  C{int(r.cluster):<2d} n={int(r['size']):<7d} n_corpus={n_corp_c:<7d} "
            f"nam_tv={ym_all:<5s} (corpus={ym_c:<5s}) -> {r.display_name}"
        )
        log.info(f"       tu khoa : {r.keywords}")
        log.info(f"       dai dien: {r.representative_titles}")

    A, auth = compute_authority_metrics(c, d, n)
    cf, df_, _flow_stats = build_g_flow(c, d, yr, n)

    A_bin = sp.csr_matrix(A)
    ev = edge_evidence(nodes, cf, df_, A_bin, E, has_emb, auth["outdeg"], args)

    metrics, elig_w = compute_foundation_and_window_metrics(
        nodes, auth, cf, df_, ev, cluster, E, has_emb, k, obs_year, args
    )
    out = compute_scores_and_diagnostics(
        nodes, metrics, auth, elig_w, cluster, ctab, obs_year, args
    )
    eval_gold_titles_smoke(out, args.gold_titles)
    save_outputs_and_audit(out, ctab, nodes, cf, df_, ev, args.out_dir, args)
    return out, ctab


def pd_notna(val):
    return val is not None and not np.isnan(val)


def main(argv=None):
    run_pipeline(argv)


if __name__ == "__main__":
    main()
