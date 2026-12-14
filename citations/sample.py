"""Shared synthetic fixture for tests and the offline demonstration."""
from pathlib import Path
from typing import Any, Dict, List
import json

import pandas as pd

from f3.utils.text_utils import normalize_title


def build_sample(tmp_path: Path) -> Dict[str, Any]:
    """Tạo bộ dữ liệu giả lập 50 bài báo có đủ chu trình, title-only, survey và ground truth."""
    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    gt_dir = tmp_path / "data" / "ground_truth"
    art_dir = tmp_path / "artifacts"
    for d in (raw_dir, proc_dir, gt_dir, art_dir):
        d.mkdir(parents=True, exist_ok=True)

    papers: List[Dict[str, Any]] = []
    refs_list: List[Dict[str, Any]] = []

    topics = [
        ("Vision Transformer", "CV", "vision transformer image patch attention representation"),
        ("Graph Neural Network", "Graph", "graph neural network message passing node citation"),
        ("Reinforcement Learning Policy", "RL", "reinforcement learning policy gradient reward trajectory"),
        ("Language Model Pretraining", "NLP", "language model pretraining transformer token attention"),
    ]

    pid_by_topic_year: Dict[tuple[int, int], str] = {}
    years = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    idx = 0
    for t_i, (t_name, dom, kws) in enumerate(topics):
        for y in years:
            pid = f"P_{t_i}_{y}"
            pid_by_topic_year[(t_i, y)] = pid
            # Cố tình tạo vài bài title-only (abstract rỗng)
            is_title_only = (t_i == 1 and y in (2018, 2022)) or (t_i == 2 and y == 2020)
            abs_text = "" if is_title_only else (
                f"Existing methods face challenges in {kws}. "
                f"We propose a novel {t_name} architecture for year {y} improving {kws}. "
                f"Extensive experiments outperform state-of-the-art baselines on standard benchmarks."
            )
            papers.append(
                {
                    "paperId": pid,
                    "title": f"{t_name} Architecture Step {y}",
                    "abstract": abs_text,
                    "year": y,
                    "conference": ["NeurIPS", "ICLR", "CVPR", "ICML"][(t_i + y) % 4],
                    "citationCount": max(1, (2026 - y) * 15 + t_i * 5),
                    "in_official_list": True,
                }
            )
            idx += 1

    for t_i in range(len(topics)):
        for y in years:
            pid = pid_by_topic_year[(t_i, y)]
            # Trích dẫn chuỗi các năm trước trong cùng chủ đề + 1 bài chéo chủ đề
            my_refs = [pid_by_topic_year[(t_i, prev_y)] for prev_y in years if prev_y < y]
            if y >= 2018:
                other_t = (t_i + 1) % len(topics)
                my_refs.append(pid_by_topic_year[(other_t, y - 1)])
            # Tạo 1 bài thiếu danh sách tham khảo (has_refs == False)
            if t_i == 3 and y == 2019:
                my_refs = []
            refs_list.append({"paperId": pid, "references": my_refs})

    # Thêm 2 bài cùng năm 2020 tạo chu trình A <-> B để test Tarjan SCC
    papers.append(
        {
            "paperId": "CYC_A",
            "title": "Cyclic Vision Attention A",
            "abstract": "We propose cyclic attention for vision transformer image tasks and achieve strong results.",
            "year": 2020,
            "conference": "CVPR",
            "citationCount": 20,
            "in_official_list": True,
        }
    )
    papers.append(
        {
            "paperId": "CYC_B",
            "title": "Cyclic Vision Attention B",
            "abstract": "We introduce cyclic representation learning for vision transformer and evaluate benchmarks.",
            "year": 2020,
            "conference": "CVPR",
            "citationCount": 18,
            "in_official_list": True,
        }
    )
    refs_list.append({"paperId": "CYC_A", "references": ["CYC_B", "P_0_2017"]})
    refs_list.append({"paperId": "CYC_B", "references": ["CYC_A", "P_0_2018"]})

    # Thêm 4 bài Survey trích dẫn nhiều cột mốc để test F2
    for t_i, (t_name, _, kws) in enumerate(topics):
        s_pid = f"SURVEY_{t_i}"
        s_refs = [pid_by_topic_year[(t_i, y)] for y in years if y <= 2022]
        papers.append(
            {
                "paperId": s_pid,
                "title": f"A Survey of {t_name}",
                "abstract": f"This survey presents a comprehensive overview and taxonomy of {kws}. We review progress and challenges.",
                "year": 2023,
                "conference": "JMLR",
                "citationCount": 40,
                "in_official_list": True,
            }
        )
        refs_list.append({"paperId": s_pid, "references": s_refs})

    papers_path = raw_dir / "papers_final.jsonl"
    refs_path = raw_dir / "references_final.jsonl"
    with open(papers_path, "w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p) + "\n")
    with open(refs_path, "w", encoding="utf-8") as f:
        for r in refs_list:
            f.write(json.dumps(r) + "\n")

    # Ground truth mẫu cho F1 và F3 (để kiểm chứng cả 3 tầng)
    pd.DataFrame(
        [
            {"src_old": "P_0_2015", "dst_new": "P_0_2017", "gold_label": 2, "annotator_1": 2, "annotator_2": 2, "notes": "core"},
            {"src_old": "P_0_2016", "dst_new": "P_0_2018", "gold_label": 2, "annotator_1": 2, "annotator_2": 2, "notes": "core"},
            {"src_old": "P_1_2017", "dst_new": "P_0_2018", "gold_label": 0, "annotator_1": 0, "annotator_2": 0, "notes": "bg"},
            {"src_old": "P_3_2015", "dst_new": "P_3_2017", "gold_label": 1, "annotator_1": 1, "annotator_2": 1, "notes": "comp"},
        ]
    ).to_csv(gt_dir / "f1_edge_audit_gold.csv", index=False)

    pd.DataFrame(
        [
            {"title": "Vision Transformer Architecture Step 2015", "norm_title": normalize_title("Vision Transformer Architecture Step 2015"), "venue": "CVPR", "paper_year": 2015, "award_year": 2025, "award_name": "ToT"},
            {"title": "Language Model Pretraining Architecture Step 2015", "norm_title": normalize_title("Language Model Pretraining Architecture Step 2015"), "venue": "ICML", "paper_year": 2015, "award_year": 2025, "award_name": "ToT"},
        ]
    ).to_csv(gt_dir / "f3_tot_awards.csv", index=False)

    pd.DataFrame(
        [
            {"title": "Vision Transformer Architecture Step 2016", "norm_title": normalize_title("Vision Transformer Architecture Step 2016"), "venue": "NeurIPS", "year": 2016, "award_type": "Best Paper"},
        ]
    ).to_csv(gt_dir / "f3_best_papers.csv", index=False)

    pd.DataFrame(
        [
            {"title": "Vision Transformer Architecture Step 2018", "norm_title": normalize_title("Vision Transformer Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Oral"},
            {"title": "Graph Neural Network Architecture Step 2018", "norm_title": normalize_title("Graph Neural Network Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Oral"},
            {"title": "Reinforcement Learning Policy Architecture Step 2018", "norm_title": normalize_title("Reinforcement Learning Policy Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Poster"},
            {"title": "Language Model Pretraining Architecture Step 2018", "norm_title": normalize_title("Language Model Pretraining Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Poster"},
        ]
    ).to_csv(gt_dir / "f3_oral_vs_poster.csv", index=False)

    cfg = {
        "seed": 42,
        "resolved_paths": {
            "raw_papers": str(papers_path),
            "raw_references": str(refs_path),
            "optional_external_papers": None,
            "processed_dir": str(proc_dir),
            "ground_truth_dir": str(gt_dir),
            "artifacts_dir": str(art_dir),
        },
        "temporal": {
            "T_train": 2021,
            "T_val": 2023,
            "T_obs": 2026,
            "f3_eval_years": [2021, 2023, 2026],
        },
        "f0": {
            "min_abstract_len": 20,
            "lsh_num_perm": 64,
            "lsh_threshold": 0.85,
            "abstract_dup_cos": 0.90,
            "title_dup_cos": 0.92,
            "embedding_backend": "tfidf_svd",
            "embedding_dim": 32,
            "include_external_nodes": False,
        },
        "f1": {
            "s1_percentile_thresh": 0.75,
            "s2_jaccard_thresh": 0.05,
            "s3_term_thresh": 0.10,
            "n_folds": 3,
            "salience_weights": [0.20, 0.65, 1.00],
            "enable_self_training": False,
        },
        "f3": {
            "authority_weights": {"in_deg": 0.20, "pagerank": 0.35, "hits": 0.35, "kcore": 0.10},
            "use_kcore": True,
            "foundation_weights": {"breadth": 0.30, "longevity": 0.30, "desc_3hop": 0.20, "credit_evidence": 0.20},
            "window_years": 5,
            "survey_prob_thresh": 0.50,
            "survey_min_out_deg": 5,
            "ml_base_year": 2021,
            "ml_target_year": 2024,
        },
        "f2": {
            "top_k_retrieval": 30,
            "min_path_len": 3,
            "max_path_len": 8,
            "length_penalty_alpha": 0.70,
            "diverse_top_k": 2,
            "diverse_node_penalty": 0.70,
            "perceptron_epochs": 5,
            "perceptron_lr": 0.05,
            "perceptron_l2": 0.01,
            "min_survey_refs": 5,
        },
        "draft_baseline": {
            "test_min_year": 2024,
            "test_min_refs": 3,
            "neg_ratio": [3, 4, 2],
            "channel1_k": 25,
            "channel2_k": 25,
            "n_anchors": 5,
            "ppr_alpha": 0.50,
            "ppr_iter": 10,
            "lambda_red": 0.20,
            "lambda_cov": 0.15,
            "top_k_recommend": 5,
        },
        "f5": {
            "rrf_top_k": 20,
            "tau_rec": 0.40,
            "max_seeds": 6,
            "ppr_alpha": 0.55,
            "ppr_iter": 15,
            "cand_top_k": 30,
            "context_top_m": 4,
            "max_bridge_nodes": 2,
            "ltr_params": {
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 5,
                "reg_lambda": 5.0,
                "learning_rate": 0.05,
                "n_estimators": 40,
            },
        },
    }
    return cfg
