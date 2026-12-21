"""Shared synthetic fixture for tests and the offline demonstration."""
from pathlib import Path
import json


def build_sample(tmp_path: Path) -> Path:
    """Create four research topics with repeated citations, surveys and a same-year cycle."""
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    papers, refs_list = [], []

    topics = [
        ("Vision Transformer", "CV", "vision transformer image patch attention representation"),
        ("Graph Neural Network", "Graph", "graph neural network message passing node citation"),
        ("Reinforcement Learning Policy", "RL", "reinforcement learning policy gradient reward trajectory"),
        ("Language Model Pretraining", "NLP", "language model pretraining transformer token attention"),
    ]

    pid_by_topic_year: Dict[tuple[int, int], str] = {}
    years = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    for t_i, (t_name, _, kws) in enumerate(topics):
        for y in years:
            pid = f"P_{t_i}_{y}"
            pid_by_topic_year[(t_i, y)] = pid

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

    for t_i in range(len(topics)):
        for y in years:
            pid = pid_by_topic_year[(t_i, y)]

            my_refs = [pid_by_topic_year[(t_i, prev_y)] for prev_y in years if prev_y < y]
            if y >= 2018:
                other_t = (t_i + 1) % len(topics)
                my_refs.append(pid_by_topic_year[(other_t, y - 1)])

            if t_i == 3 and y == 2019:
                my_refs = []
            refs_list.append({"paperId": pid, "references": my_refs})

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

    # One survey cites a paper outside the core collection.
    refs_list[-1]["references"][-1] = "external"
    papers_path = raw_dir / "papers_final.jsonl"
    refs_path = raw_dir / "references_final.jsonl"
    with open(papers_path, "w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p) + "\n")
    with open(refs_path, "w", encoding="utf-8") as f:
        for r in refs_list:
            f.write(json.dumps(r) + "\n")

    (raw_dir / "outside_papers.jsonl").write_text(
        json.dumps({"paperId": "external", "year": 2014, "title": "Vision and language models"}) + "\n",
        encoding="utf8")
    return raw_dir
