"""Pipeline. See docs/foundation.md for the study protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from f3.f0_preprocess import run_f0_pipeline
from f3.f1_salience_roles import run_f1_pipeline
from f3.f2_lineage_dag import run_f2_pipeline
from f3.f3_foundational import run_f3_pipeline
from f3.draft_baseline import run_f4_pipeline
from f3.f5_graph_rag import run_f5_pipeline
from f3.utils.config_loader import ensure_dirs, load_config, setup_logging

LOGGER = setup_logging()


def run_stages(cfg: Dict[str, Any], stage: str = "foundation", limit: Optional[int] = None) -> Dict[str, Any]:
    """Điều phối chạy từng mô-đun hoặc toàn bộ pipeline F0->F1->F3->F2->F4->F5."""
    ensure_dirs(cfg)
    results: Dict[str, Any] = {}
    order = ["f0", "f1", "f3"] if stage in {"foundation", "all"} else [stage]
    if stage == "all":
        order.extend(["f2", "draft-baseline", "f5"])

    for st in order:
        LOGGER.info("========== BẮT ĐẦU GIAI ĐOẠN %s ==========", st.upper())
        if st == "f0":
            results["f0"] = run_f0_pipeline(cfg, limit=limit)
        elif st == "f1":
            results["f1"] = run_f1_pipeline(cfg)
        elif st == "f3":
            results["f3"] = run_f3_pipeline(cfg)
        elif st == "f2":
            results["f2"] = run_f2_pipeline(cfg)
        elif st == "draft-baseline":
            results["draft-baseline"] = run_f4_pipeline(cfg)
        elif st == "f5":
            results["f5"] = run_f5_pipeline(cfg)
        else:
            raise ValueError(f"Giai đoạn không hợp lệ: {st}")

    artifacts_dir = Path(cfg["resolved_paths"]["artifacts_dir"])
    with open(artifacts_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    LOGGER.info("Đã hoàn thành pipeline (%s).", ",".join(order))
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score foundational papers. The default runs preprocessing, salience and F3.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to the graph configuration")
    parser.add_argument(
        "--stage",
        default="foundation",
        choices=["foundation", "f0", "f1", "f3", "f2", "draft-baseline", "f5", "all"],
        help="Run one stage or include the optional graph extensions with all",
    )
    parser.add_argument("--limit", type=int, default=None, help="Restrict preprocessing to a prefix for development")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run_stages(cfg, stage=args.stage, limit=args.limit)


if __name__ == "__main__":
    main()
