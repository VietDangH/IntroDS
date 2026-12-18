"""End-to-end smoke and regression tests for the modular F3 pipeline and scripts."""

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from f3.pipeline import run_pipeline
from scripts.analyze_clusters import (
    compute_centroid_similarity,
    run_ari_stability,
    run_k_sensitivity,
    score_naming_validation,
)
from scripts.eval_edge_audit import evaluate_audit
from scripts.eval_gold import ACCEPTED_TIERS, run_gold_eval
from scripts.export_report_tables import export_tables


def _make_synthetic_dataset(root):
    rng = np.random.RandomState(42)
    topics = [
        ("transformer attention language model token sequence", "nlp"),
        ("convolutional residual image object detection pixel", "cv"),
        ("graph neural node message passing spectral", "gnn"),
        ("reinforcement policy gradient q-learning agent reward", "rl"),
    ]
    venues = ["NeurIPS", "ICML", "ICLR", "CVPR"]

    papers = []
    outside = []
    refs = []

    # 160 corpus papers (2015..2025)
    for i in range(160):
        t_idx = i % 4
        kw, _ = topics[t_idx]
        yr = 2015 + (i % 11)
        pid = f"C{i:04d}"
        # First 4 papers coin distinct rare terms
        extra = ""
        if i == 0:
            extra = "hyperattention mechanism "
        elif i == 1:
            extra = "quadconv block "
        elif i == 2:
            extra = "spectralhop layer "
        elif i == 3:
            extra = "advantageclip objective "
        title = f"{extra}{kw.split()[0].title()} {kw.split()[1]} study {i}"
        abst = (
            f"We study {kw} for scientific benchmarks with {extra}"
            f"using structured experiments, ablations, and multi-domain evaluation across tasks {i}. "
            f"Our empirical findings cover {kw} across multiple datasets and architectures."
        )
        papers.append(
            {
                "paperId": pid,
                "title": title,
                "abstract": abst,
                "year": yr,
                "conference": venues[i % len(venues)],
            }
        )

    # 80 outside papers (2012..2024), some with huge abstracts so old KMeans would get pulled if not corpus-only
    for j in range(80):
        yr = 2012 + (j % 13)
        pid = f"O{j:04d}"
        outside.append(
            {
                "paperId": pid,
                "title": f"External biology protein folding assay {j}",
                "abstract": (
                    f"Protein folding cellular assay enzyme kinetics chromatography buffer study {j} " * 3
                ),
                "year": yr,
                "venue": "BioArchive",
            }
        )

    # Build citations: older papers get many citations; paper C0004 gets ONLY same-year citations (longevity must be 0!)
    for i in range(160):
        yr_i = papers[i]["year"]
        pid = papers[i]["paperId"]
        rlist = []
        # Cite earlier corpus papers in same or adjacent topic (skip C0004 so it only gets same-year citations)
        for prev in range(i):
            if prev != 4 and papers[prev]["year"] < yr_i and (prev < 12 or (prev % 4 == i % 4 and rng.rand() < 0.35)):
                rlist.append(papers[prev]["paperId"])
        # Same-year citations to C0004 from papers of the exact same year (2019)
        if i != 4 and yr_i == papers[4]["year"]:
            rlist.append(papers[4]["paperId"])
        # Reverse-time bad citation to test G_flow filtering
        if i == 10:
            rlist.append(papers[15]["paperId"])  # 2025 cited by 2025 or later
        # Cite some outside papers
        for j in range(0, 20, 2):
            if outside[j]["year"] < yr_i and rng.rand() < 0.3:
                rlist.append(outside[j]["paperId"])
        # Ensure C0000..C0003 coined terms are adopted by >= 3 citers
        if yr_i > 2016:
            for c_root in range(4):
                if papers[c_root]["year"] < yr_i and papers[c_root]["paperId"] not in rlist:
                    rlist.append(papers[c_root]["paperId"])
        refs.append({"paperId": pid, "references": rlist[:25]})

    p_path = os.path.join(root, "papers_final.jsonl")
    r_path = os.path.join(root, "references_final.jsonl")
    o_path = os.path.join(root, "outside_papers.jsonl")
    pd.DataFrame(papers).to_json(p_path, orient="records", lines=True)
    pd.DataFrame(refs).to_json(r_path, orient="records", lines=True)
    pd.DataFrame(outside).to_json(o_path, orient="records", lines=True)
    return p_path, r_path, o_path, papers


class TestF3Pipeline(unittest.TestCase):
    def test_config_validation_rejects_typo(self):
        from f3.config import parse_args

        with self.assertRaises(SystemExit):
            parse_args(
                argv=[],
                config={
                    "papers": "a.jsonl",
                    "refs": "b.jsonl",
                    "outside": "c.jsonl",
                    "obs_yaer": 2025,  # intentional typo
                },
            )

    def test_end_to_end_pipeline_fixes_and_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_path, r_path, o_path, papers = _make_synthetic_dataset(tmp)
            out1 = os.path.join(tmp, "out1")
            gold_txt = os.path.join(tmp, "gold.txt")
            with open(gold_txt, "w", encoding="utf-8") as f:
                f.write(papers[0]["title"] + "\n" + papers[1]["title"] + "\n")

            cfg = {
                "papers": p_path,
                "refs": r_path,
                "outside": o_path,
                "out_dir": out1,
                "k": 4,
                "obs_year": 2025,
                "embed_backend": "tfidf",
                "min_cohort": 5,
                "min_citers": 2,
                "min_prior_docs": 1,
                "min_adopt": 2,
                "audit_n": 12,
                "gold_titles": gold_txt,
            }
            out_df, ctab = run_pipeline(argv=[], config=cfg)

            # 1. Only corpus papers are scored
            outside_rows = out_df[~out_df["in_corpus"]]
            self.assertTrue(outside_rows["S_seminal"].isna().all())
            self.assertTrue(outside_rows["S_seminal_cohort"].isna().all())
            self.assertTrue(outside_rows["S_window"].isna().all())

            # 2. Longevity excludes same-year citations (C0004 only has same-year citers)
            c4 = out_df[out_df["paperId"] == "C0004"].iloc[0]
            self.assertGreaterEqual(c4["indeg"], 1)
            self.assertEqual(c4["longevity"], 0.0)

            # 3. Expected files & log contents
            log_text = open(os.path.join(out1, "f3_run.log"), encoding="utf-8").read()
            self.assertIn("TRONG CORPUS co abstract >= 50 ky tu", log_text)
            self.assertIn("bo trich dan cung nam: yr[cf] > yr[df_]", log_text)
            self.assertIn("breadth_disp", log_text)
            self.assertIn("n_corpus=", log_text)
            self.assertTrue(os.path.exists(os.path.join(out1, "cluster_state.npz")))
            self.assertTrue(os.path.exists(os.path.join(out1, "cluster_assignments.csv")))

            # 4. Recluster from saved cluster_state.npz without recomputing embeddings
            out2 = os.path.join(tmp, "out2")
            cfg2 = dict(cfg)
            cfg2["out_dir"] = out2
            cfg2["recluster_from"] = os.path.join(out1, "cluster_state.npz")
            run_pipeline(argv=[], config=cfg2)
            log2 = open(os.path.join(out2, "f3_run.log"), encoding="utf-8").read()
            self.assertIn("TAI SU DUNG embedding da giam chieu", log2)

            # 5. Reload cluster_state with populated final_name & keep_existing_audit
            cl_df = pd.read_csv(os.path.join(out1, "f3_clusters.csv"))
            cl_df["final_name"] = [f"Domain: Topic {i}" for i in range(len(cl_df))]
            named_csv = os.path.join(tmp, "named_clusters.csv")
            cl_df.to_csv(named_csv, index=False)

            audit_sample_path = os.path.join(out1, "edge_audit_sample.csv")
            if os.path.exists(audit_sample_path):
                with open(audit_sample_path, "a", encoding="utf-8") as f:
                    f.write("")  # sentinel check via mtime
                mtime_before = os.path.getmtime(audit_sample_path)
            else:
                mtime_before = None

            cfg3 = dict(cfg)
            cfg3["cluster_state"] = os.path.join(out1, "cluster_state.npz")
            cfg3["cluster_names"] = named_csv
            cfg3["keep_existing_audit"] = True
            out3, _ = run_pipeline(argv=[], config=cfg3)
            self.assertTrue(any(str(x).startswith("Domain: Topic") for x in out3["cluster_name"]))
            if mtime_before is not None:
                self.assertEqual(os.path.getmtime(audit_sample_path), mtime_before)

            # 6. Companion script: eval_gold.py
            gt_dir = os.path.join(tmp, "gt")
            os.makedirs(gt_dir, exist_ok=True)
            pd.DataFrame(
                [
                    {
                        "title": papers[i]["title"],
                        "norm_title": papers[i]["title"].lower(),
                        "venue": papers[i]["conference"],
                        "paper_year": papers[i]["year"],
                        "award_year": papers[i]["year"] + 10,
                        "award_name": "Test of Time",
                        "paper_id": papers[i]["paperId"],
                        "source_url": "https://example.org",
                    }
                    for i in (0, 1, 2)
                ]
            ).to_csv(os.path.join(gt_dir, "f3_tot_awards.csv"), index=False)
            pd.DataFrame(
                [
                    {
                        "title": papers[i]["title"],
                        "norm_title": papers[i]["title"].lower(),
                        "venue": papers[i]["conference"],
                        "year": papers[i]["year"],
                        "award_type": "Best Paper",
                        "paper_id": papers[i]["paperId"],
                        "source_type": "official",
                        "source_url": "https://example.org",
                    }
                    for i in (3, 5, 6, 7)
                ]
            ).to_csv(os.path.join(gt_dir, "f3_best_papers.csv"), index=False)
            t3_rows = []
            for i in range(12, 80):
                t3_rows.append(
                    {
                        "title": papers[i]["title"],
                        "norm_title": papers[i]["title"].lower(),
                        "venue": papers[i]["conference"],
                        "year": papers[i]["year"],
                        "tier": "Oral" if i % 3 == 0 else "Poster",
                        "paper_id": papers[i]["paperId"],
                        "source_url": "https://example.org",
                    }
                )
            # Add a Rejected row to confirm filtering
            t3_rows.append(
                {
                    "title": papers[81]["title"],
                    "norm_title": papers[81]["title"].lower(),
                    "venue": papers[81]["conference"],
                    "year": papers[81]["year"],
                    "tier": "Rejected",
                    "paper_id": papers[81]["paperId"],
                    "source_url": "https://example.org",
                }
            )
            pd.DataFrame(t3_rows).to_csv(os.path.join(gt_dir, "f3_oral_vs_poster.csv"), index=False)

            gold_out = os.path.join(tmp, "gold_eval")
            gold_res = run_gold_eval(
                os.path.join(out1, "f3_scores.csv"), gt_dir, gold_out, n_boot=50, seed=42
            )
            self.assertEqual(gold_res["cross_tier_overlap"]["t3_non_accepted_dropped"], 1)
            self.assertIsNone(gold_res["global_pool"]["tier1"]["metrics"]["S_seminal_cohort"]["recall_100"])
            self.assertTrue(os.path.exists(os.path.join(gold_out, "gold_eval_summary.md")))
            self.assertTrue(os.path.exists(os.path.join(gold_out, "gold_match_verification_sample.csv")))

            # 7. Companion script: eval_edge_audit.py
            s_df = pd.DataFrame(
                [
                    {"edge_id": 0, "label_uses_extends_background_compare_unsure": "uses"},
                    {"edge_id": 1, "label_uses_extends_background_compare_unsure": "extends"},
                    {"edge_id": 2, "label_uses_extends_background_compare_unsure": "background"},
                    {"edge_id": 3, "label_uses_extends_background_compare_unsure": "compare"},
                    {"edge_id": 4, "label_uses_extends_background_compare_unsure": "unsure"},
                    {"edge_id": 5, "label_uses_extends_background_compare_unsure": "background"},
                ]
            )
            k_df = pd.DataFrame(
                [
                    {"edge_id": 0, "tier": "strong", "s1": 0.9, "s2": 0.8, "s3": 1.0},
                    {"edge_id": 1, "tier": "strong", "s1": 0.85, "s2": 0.9, "s3": np.nan},
                    {"edge_id": 2, "tier": "mid", "s1": 0.8, "s2": 0.2, "s3": np.nan},
                    {"edge_id": 3, "tier": "mid", "s1": 0.3, "s2": 0.8, "s3": np.nan},
                    {"edge_id": 4, "tier": "weak", "s1": 0.1, "s2": 0.2, "s3": np.nan},
                    {"edge_id": 5, "tier": "weak", "s1": 0.2, "s2": 0.1, "s3": np.nan},
                ]
            )
            aud_res = evaluate_audit(s_df, k_df)
            self.assertEqual(aud_res["strata"]["strong"]["pos_rate"], 1.0)
            self.assertEqual(aud_res["strata"]["weak"]["n_unsure"], 1)
            self.assertEqual(aud_res["strata"]["weak"]["pos_rate"], 0.0)

            # 8. Companion script: analyze_clusters helpers & export_report_tables
            with np.load(os.path.join(out1, "cluster_state.npz"), allow_pickle=True) as z:
                E_full = z["E"]
                he = z["has_emb"]
                cl_arr = z["cluster"]
            idx = np.where(he)[0]
            Z = E_full[idx]
            scores_aligned = pd.read_csv(os.path.join(out1, "cluster_assignments.csv"))[["paperId"]].merge(
                out_df, on="paperId", how="left"
            )
            in_corp_idx = np.where(scores_aligned["in_corpus"].to_numpy()[idx])[0]
            fit_m = scores_aligned["in_corpus"].to_numpy()[idx]
            ari = run_ari_stability(Z, fit_m, in_corp_idx, k=3, seeds=[42, 7], min_cluster=5)
            self.assertIn("ari_corpus_mean", ari)
            sens = run_k_sensitivity(
                scores_aligned, Z, idx, fit_m, in_corp_idx, ks=[3, 5], seed=42, min_cluster=5, gold_dir=gt_dir, n_boot=20
            )
            self.assertEqual(len(sens), 2)
            sim_df = compute_centroid_similarity(Z, cl_arr[idx])
            self.assertGreaterEqual(len(sim_df), 1)

            val_csv = os.path.join(tmp, "val.csv")
            pd.DataFrame(
                [
                    {"cluster": 0, "cluster_name": "C0", "is_match_0_1": 1},
                    {"cluster": 0, "cluster_name": "C0", "is_match_0_1": 0},
                ]
            ).to_csv(val_csv, index=False)
            self.assertAlmostEqual(score_naming_validation(val_csv)["overall_accuracy"], 0.5)

            rep_dir = os.path.join(tmp, "report_tables")
            export_tables(
                os.path.join(out1, "f3_scores.csv"),
                os.path.join(out1, "f3_clusters.csv"),
                rep_dir,
                make_plots=True,
            )
            self.assertTrue(os.path.exists(os.path.join(rep_dir, "report_tables.md")))
            self.assertTrue(os.path.exists(os.path.join(rep_dir, "fig_rho_year.png")))

    def test_real_ground_truth_csvs_parse_cleanly(self):
        gt_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ground_truth")
        t1 = pd.read_csv(os.path.join(gt_dir, "f3_tot_awards.csv"))
        t2 = pd.read_csv(os.path.join(gt_dir, "f3_best_papers.csv"))
        t3 = pd.read_csv(os.path.join(gt_dir, "f3_oral_vs_poster.csv"))
        self.assertEqual(len(t1), 47)
        self.assertEqual(len(t2), 123)
        self.assertEqual(len(t3), 12979)
        self.assertTrue(set(t3["tier"]).issubset(ACCEPTED_TIERS))


if __name__ == "__main__":
    unittest.main()
