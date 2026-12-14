"""Test pipeline smoke. See docs/foundation.md for the study protocol."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import pandas as pd

from f3.f0_preprocess import run_f0_pipeline
from f3.f1_salience_roles import run_f1_pipeline
from f3.f2_lineage_dag import run_f2_pipeline
from f3.f3_foundational import _build_bounded_query_groups, run_f3_pipeline
from f3.draft_baseline import run_f4_pipeline
from f3.f5_graph_rag import build_connected_context, run_f5_pipeline
from f3.utils.eval_utils import verify_alce_citations, wilcoxon_comparison
from citations.sample import build_sample


def test_end_to_end_pipeline_f0_to_f5(tmp_path: Path) -> None:
    """Chạy kiểm thử thông suốt toàn bộ pipeline F0 -> F1 -> F3 -> F2 -> F4 -> F5."""
    cfg = build_sample(tmp_path)
    proc_dir = Path(cfg["resolved_paths"]["processed_dir"])

    # 1. F0: Kiểm tra Tarjan SCC phá chu trình và cờ has_abstract / has_refs
    f0_stats = run_f0_pipeline(cfg)
    assert f0_stats["same_year_cycle_edges_removed"] >= 1
    nodes_df = pd.read_parquet(proc_dir / "nodes.parquet")
    flow_df = pd.read_parquet(proc_dir / "edges_flow.parquet")
    assert nodes_df["has_abstract"].eq(False).sum() == 3
    assert nodes_df["has_refs"].eq(False).sum() == 5
    g_flow = nx.DiGraph()
    g_flow.add_edges_from(zip(flow_df["src_idx"], flow_df["dst_idx"]))
    assert nx.is_directed_acyclic_graph(g_flow)

    # 2. F1: Kiểm tra giữ nguyên NaN khi thiếu abstract / thiếu refs & OOF
    f1_metrics = run_f1_pipeline(cfg)
    f1_edge_df = pd.read_parquet(proc_dir / "f1_edge_oof.parquet")
    assert f1_edge_df["E5_role_split"].isna().any(), "E5 phải giữ NaN cho bài title-only"
    assert f1_edge_df["E10_bib_jaccard"].isna().any(), "E10 phải giữ NaN cho bài thiếu refs"
    assert (f1_edge_df["w_salience_oof"] >= 0.0).all() and (f1_edge_df["w_salience_oof"] <= 1.0).all()
    assert f1_metrics["gold_audit"]["status"] == "evaluated"

    # 3. F3: Kiểm tra lát cắt thời gian T=2021, 2023, 2026 & Ground Truth 3 tầng + ML
    f3_report = run_f3_pipeline(cfg)
    f3_2021 = pd.read_parquet(proc_dir / "f3_scores_2021.parquet")
    f3_2026 = pd.read_parquet(proc_dir / "f3_scores_2026.parquet")
    assert f3_2021["year"].max() <= 2021, "f3_scores_2021 không được rò rỉ bài năm > 2021"
    for col in ("S_seminal", "S_seminal_cohort", "S_window"):
        assert f3_2026[col].notna().all(), f"{col} không được chứa NaN cho downstream"
    for col in ("cluster", "status", "cohort_level", "quadrant", "S_window_strict"):
        assert col in f3_2026.columns, f"Thiếu cột {col} trong f3_scores_2026"
    assert "diagnostics" in f3_report and "age_bias_rho" in f3_report["diagnostics"]
    assert f3_report["tier1_test_of_time"]["status"] == "evaluated"
    assert f3_report["tier2_best_papers"]["status"] == "evaluated"
    assert f3_report["tier3_oral_vs_poster"]["status"] == "evaluated"
    assert f3_report["ml_future_growth"]["status"] == "evaluated"

    # 4. F2: Kiểm tra xóa bài Survey khỏi đồ thị & tìm nhánh tiến hóa
    f2_res = run_f2_pipeline(cfg)
    assert f2_res["n_episodes_total"] >= 2
    for sample in f2_res["sample_lineages"]:
        masked_id = sample["masked_survey_id"]
        for path in sample["paths"]:
            assert all(node["paper_id"] != masked_id for node in path), "Bài Survey bị cấm xuất hiện trong đường đi!"

    # 5. F4: Kiểm tra gợi ý Cold-Start
    f4_metrics = run_f4_pipeline(cfg, max_queries_eval=20)
    assert f4_metrics["n_test_queries"] >= 1
    assert 0.0 <= f4_metrics["recall_10"] <= 1.0

    # 6. F5: Kiểm tra Graph-RAG, bảo vệ nút title-only & hậu kiểm ALCE
    f5_metrics = run_f5_pipeline(cfg)
    assert f5_metrics["n_test_qa"] >= 1
    assert f5_metrics["mean_hallucination_rate"] == 0.0

    # Kiểm tra riêng trường hợp nút cầu nối là title-only
    no_abs_idx = int(nodes_df.loc[~nodes_df["has_abstract"], "node_idx"].iloc[0])
    ctx = build_connected_context(
        ranked_cand_ids=[no_abs_idx] + nodes_df.loc[nodes_df["has_abstract"], "node_idx"].head(4).tolist(),
        nodes_df=nodes_df,
        full_dag=g_flow,
        edge_salience_map={(int(u), int(v)): float(w) for u, v, w in zip(f1_edge_df["src_idx"], f1_edge_df["dst_idx"], f1_edge_df["w_salience_oof"])},
        context_top_m=3,
        max_bridge_nodes=2,
    )
    assert no_abs_idx not in ctx["abstract_context_ids"], "Nút title-only không được lọt vào abstract_context_ids!"

    # Kiểm tra hàm ALCE & Wilcoxon
    alce_check = verify_alce_citations("Dựa trên [P_0_2015] và [FAKE_999].", ["P_0_2015"], ["P_0_2015"])
    assert alce_check["hallucinated_ids"] == ["FAKE_999"]
    w_res = wilcoxon_comparison([0.8, 0.7, 0.9, 0.85, 0.75, 0.88], [0.5, 0.5, 0.6, 0.55, 0.5, 0.6])
    assert w_res["significant_005"] is True


def test_f3_bounded_query_groups_exceeding_10000() -> None:
    """Đảm bảo _build_bounded_query_groups chia nhỏ nhóm > 10,000 dòng thành <= max_query_size."""
    n_rows = 29512
    rng = np.random.default_rng(42)
    df_syn = pd.DataFrame(
        {
            "year": np.where(np.arange(n_rows) < 15000, 2020, rng.integers(2015, 2021, size=n_rows)),
            "cluster": np.where(np.arange(n_rows) < 15000, 0, rng.integers(0, 12, size=n_rows)),
        }
    )
    order, groups = _build_bounded_query_groups(df_syn, max_query_size=2000, seed=42)
    assert len(order) == n_rows
    assert sum(groups) == n_rows
    assert max(groups) <= 2000 < 10000
    assert min(groups) >= 2
