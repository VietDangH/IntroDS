"""One fixed candidate pool, common features/facets, six selectors, full exports."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata
import json
import time

import numpy as np
import pandas as pd

from .facets import build_facets
from .communities.discovery import legacy_candidate_kmeans
from .configuration import FrameworkConfig, ConfigurationError
from .configuration.legacy import UNSET
from .configuration.resources import resolve_configuration
from .graph import GraphFeatures
from .selection import select_papers
from .utils import environment_versions, json_safe, safe_slug, stable_hash, write_json


METHODS = ["E1", "E2", "E3", "E4", "E5", "E6"]
# Deprecated read-only-style exports derived from canonical defaults, not settings.
from .configuration.legacy import field_mapping, get_path
FACET_DEFAULTS = {name: get_path(FrameworkConfig(), path) for name, path in field_mapping()["facet_config"].items()}
SELECTION_DEFAULTS = {name: get_path(FrameworkConfig(), path) for name, path in field_mapping()["selection_config"].items()}


def chronological_display(selected):
    """Presentation only: year ascending, then paper_id, unknown years last."""
    return selected.sort_values(["year", "paper_id"], kind="stable", na_position="last").reset_index(drop=True)


@dataclass
class ExperimentResult:
    query: str
    candidates: pd.DataFrame
    selections: dict
    chronological: dict
    summary: pd.DataFrame
    branches: pd.DataFrame
    manifest: dict
    output_path: Path | None

    def display(self):
        """Notebook tables, without conflating internal diagnostics with quality."""
        from IPython.display import display
        display(self.summary)
        display(self.branches)
        columns = ["selection_step", "title", "year", "venue", "branch_label",
                   "temporal_period", "relevance", "topic_importance", "graph_importance",
                   "graph_available", "marginal_gain"]
        for method, frame in self.chronological.items():
            print(f"\n{method}: chronological presentation (selection_step preserves algorithm order)")
            display(frame[[c for c in columns if c in frame]])
        print("Cluster coverage and embedding diversity are internal diagnostics, not proof of scientific quality.")

    def plot(self, save=True):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        if self.summary.empty:
            for axis in axes:
                axis.text(0.5, 0.5, "No candidates", ha="center")
            return fig
        labels = self.summary.method
        positions = np.arange(len(labels))
        axes[0].bar(positions - 0.2, self.summary.branch_coverage, width=0.4, label="Provisional branches")
        axes[0].bar(positions + 0.2, self.summary.temporal_coverage, width=0.4, label="Known-year periods")
        axes[0].set_xticks(positions, labels)
        axes[0].legend(fontsize=8)
        axes[0].set_title("Internal coverage counts")
        axes[1].bar(labels, self.summary.mean_relevance)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Mean normalized query relevance")
        axes[2].bar(labels, self.summary.mean_pairwise_similarity.fillna(0))
        axes[2].set_ylim(-1, 1)
        axes[2].set_title("Mean pairwise cosine (undefined for <2)")
        subtitle = "\nOffline validation: synthetic embeddings" if self.manifest["retrieval_config"].get("synthetic_encoder") else ""
        fig.suptitle(self.query + subtitle)
        fig.tight_layout()
        if save and self.output_path:
            fig.savefig(self.output_path / "comparison.png", dpi=160, bbox_inches="tight")
        return fig

    def plot_years(self, save=True):
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
        fig, ax = plt.subplots(figsize=(10, 4))
        all_years = []
        for index, (method, frame) in enumerate(self.chronological.items()):
            years = pd.to_numeric(frame.year, errors="coerce").dropna()
            counts = years.value_counts().sort_index()
            ax.scatter(counts.index, np.full(len(counts), index), s=30 + 35 * counts.to_numpy(), label=method, alpha=0.7)
            for year, count in counts.items():
                ax.annotate(str(count), (year, index), xytext=(7, 5), textcoords="offset points", fontsize=8)
            all_years.extend(years.tolist())
        ax.set_yticks(range(len(self.selections)), list(self.selections))
        ax.set_xlabel("Publication year (unknown years omitted)")
        if all_years:
            padding = max(0.75, (max(all_years) - min(all_years)) * 0.04)
            ax.set_xlim(min(all_years) - padding, max(all_years) + padding)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if all_years and max(all_years) - min(all_years) <= 15:
            ax.set_xticks(np.arange(int(min(all_years)), int(max(all_years)) + 1))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        title = "Selected papers by year (labels show counts)"
        if self.manifest["retrieval_config"].get("synthetic_encoder"):
            title += "\nOffline validation: synthetic embeddings"
        ax.set_title(title)
        fig.tight_layout()
        if save and self.output_path:
            fig.savefig(self.output_path / "selected_years.png", dpi=160, bbox_inches="tight")
        return fig


class RoadmapPipeline:
    def __init__(self, dataset, retrieval, output_dir=UNSET, cache_dir=UNSET, seed=UNSET,
                 graph_config=UNSET, facet_config=UNSET, selection_config=UNSET,
                 exclude_outside_candidates=UNSET, *, config=None):
        self.config = resolve_configuration(config, dataset, retrieval, output_dir=output_dir,
            cache_dir=cache_dir, seed=seed, graph_config=graph_config, facet_config=facet_config,
            selection_config=selection_config, exclude_outside_candidates=exclude_outside_candidates)
        self._config_snapshot = self.config.fingerprint()
        self.dataset, self.retrieval = dataset, retrieval
        if type(self) is RoadmapPipeline:
            c, layers = self.config.communities, self.config.graph.layers
            if (self.config.expansion.enabled or self.config.graph_retrieval.enabled or self.config.bridge.enabled
                    or c.method != "kmeans" or c.scope != "candidate" or c.kmeans_label_style != "legacy"
                    or c.naming.llm_enabled or layers.custom_layers
                    or any(getattr(layers, n).enabled for n in ("semantic", "co_citation", "bibliographic_coupling"))):
                raise ConfigurationError("RoadmapPipeline is the legacy baseline interface; use ResearchFramework for configured extensions")
        self.graph = self._make_graph_features()

    @property
    def seed(self): return self.config.seed

    @property
    def output_dir(self):
        return Path(self.config.output.directory) if self.config.output.directory else None

    @property
    def cache_dir(self):
        value = self.config.cache.derived.active_directory
        return Path(value) if value else None

    @property
    def exclude_outside_candidates(self): return self.config.retrieval.exclude_outside_candidates

    @property
    def graph_config(self): return self.config.graph.importance.to_dict()

    @property
    def facet_config(self):
        from .configuration.serialization import encode
        return {name: encode(get_path(self.config, path)) for name, path in field_mapping()["facet_config"].items()}

    @property
    def selection_config(self):
        return {name: get_path(self.config, path) for name, path in field_mapping()["selection_config"].items()}

    def _assert_configuration(self):
        try:
            unchanged = self.config.fingerprint() == self._config_snapshot
        except ConfigurationError:
            unchanged = False
        if not unchanged:
            raise ConfigurationError("Configuration changed after runner initialization; create a new ResearchFramework with the same retrieval/cache")
        if hasattr(self.retrieval, "assert_configuration"):
            self.retrieval.assert_configuration()
        if hasattr(self.graph, "assert_configuration"):
            self.graph.assert_configuration()

    def _make_graph_features(self):
        return GraphFeatures(self.dataset, self.cache_dir, config=self.config.graph.importance,
                             force_rebuild=self.config.cache.derived.force_rebuild)

    def _validate_methods(self, methods):
        if not methods or len(methods) != len(set(methods)) or set(methods) - set(METHODS):
            raise ValueError(f"Choose a nonempty unique subset of {METHODS}.")

    def _prepare_facets(self, candidates, embeddings, query):
        assignments = legacy_candidate_kmeans(candidates.paper_id, embeddings, self.config.communities, self.seed)
        return build_facets(candidates, embeddings, self.config.facets, assignments,
                            self.config.communities.naming, query=query)

    def _select(self, candidates, embeddings, method, k, coverage, facet_weights):
        return select_papers(candidates, embeddings, method, k, coverage=coverage,
                             facet_weights=facet_weights, config=self.config.selection)

    def _extra_manifest(self):
        from . import __version__
        return {"configuration": self.config.to_dict(), "configuration_schema_version": self.config.schema_version,
                "configuration_fingerprint": self.config.fingerprint(), "framework_version": __version__}

    def retrieve_candidates(self, query: str, top_n: int = 300, method: str | None = None):
        """Candidate-only outside ablation preserves full graph and citer scope."""
        if top_n < 1:
            raise ValueError("top_n must be positive.")
        method = method or self.config.retrieval.method
        count = top_n
        while True:
            candidates = self.retrieval.retrieve_candidates(query, top_n=count, method=method)
            if not self.exclude_outside_candidates:
                return candidates.head(top_n).reset_index(drop=True)
            filtered = candidates.loc[~candidates.is_outside.astype(bool)]
            if len(filtered) >= top_n or count >= len(self.retrieval.paper_ids):
                return filtered.head(top_n).reset_index(drop=True)
            count = min(max(count * 2, top_n), len(self.retrieval.paper_ids))

    def run_experiment(self, query: str, candidate_pool_size: int = 300,
                       k: int = 15, methods: list | None = None):
        self._assert_configuration()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Provide a nonempty topic query.")
        if type(k) is not int or type(candidate_pool_size) is not int or k < 1 or candidate_pool_size < 1:
            raise ValueError("k and candidate_pool_size must be positive.")
        methods = list(METHODS if methods is None else methods)
        self._validate_methods(methods)
        started = time.perf_counter()
        candidates = self.retrieve_candidates(query, candidate_pool_size)
        timings = {"retrieval_seconds": time.perf_counter() - started}
        feature_start = time.perf_counter()
        if len(candidates):
            if self.retrieval.embeddings is None:
                raise ConfigurationError("Paper analysis/selection requires text embeddings; build them or use ResearchFramework.from_config")
            original_ids = candidates.paper_id.astype(str).tolist()
            candidates, graph_report = self.graph.compute(candidates, self.retrieval, query)
            if candidates.paper_id.astype(str).tolist() != original_ids:
                raise ValueError("Importance scorer must preserve candidate IDs and row order")
            timings["graph_features_seconds"] = time.perf_counter() - feature_start
            facet_start = time.perf_counter()
            embeddings = np.asarray(self.retrieval.embeddings[candidates.embedding_index.to_numpy(dtype=int)])
            facets = self._prepare_facets(candidates, embeddings, query)
            candidates = facets.candidates
            branches = facets.branches
            coverage, facet_weights, facet_names = facets.coverage, facets.weights, facets.facet_names
            timings["facets_seconds"] = time.perf_counter() - facet_start
        else:
            graph_report = {"empty_candidates": True}
            embeddings = np.empty((0, 0))
            branches = pd.DataFrame()
            coverage, facet_weights, facet_names = np.empty((0, 0)), np.array([]), []
            for name in ("branch_id", "branch_label", "temporal_period", "graph_importance", "graph_available"):
                candidates[name] = pd.Series(dtype="object")
        selections, chronological, summaries = {}, {}, []
        for method in methods:
            t0 = time.perf_counter()
            if len(candidates):
                selected = self._select(candidates, embeddings, method, k, coverage, facet_weights)
            else:
                selected = candidates.copy()
                selected["selection_step"] = pd.Series(dtype=int)
                selected["marginal_gain"] = pd.Series(dtype=float)
            seconds = time.perf_counter() - t0
            if len(selected) != min(k, len(candidates)) or selected.paper_id.duplicated().any():
                raise AssertionError(f"{method} returned an invalid set size or repeated ID.")
            selected["query"], selected["method"] = query, method
            selections[method] = selected
            chronological[method] = chronological_display(selected)
            if len(selected) >= 2:
                e = np.asarray(self.retrieval.embeddings[selected.embedding_index.to_numpy(dtype=int)], dtype=float)
                norms = np.linalg.norm(e, axis=1, keepdims=True)
                e = np.divide(e, norms, out=np.zeros_like(e), where=norms > 0)
                pairwise = float(np.clip(e @ e.T, -1, 1)[np.triu_indices(len(e), 1)].mean())
            else:
                pairwise = np.nan
            known_periods = selected.temporal_period.dropna().astype(str)
            known_periods = known_periods[~known_periods.str.lower().isin(["unknown", "outside periods", "unassigned", "outside_manual_periods"])]
            summaries.append({"method": method, "selected_count": len(selected),
                              "execution_seconds": seconds,
                              "branch_coverage": selected.branch_id.nunique(),
                              "temporal_coverage": known_periods.nunique(),
                              "mean_relevance": float(selected.relevance.mean()) if len(selected) else np.nan,
                              "mean_selector_relevance": float(selected.selector_relevance.mean()) if len(selected) else np.nan,
                              "mean_importance": float(pd.to_numeric(selected.graph_importance, errors="coerce").mean()) if len(selected) else np.nan,
                              "mean_pairwise_similarity": pairwise,
                              "missing_graph_feature_rate": float((~selected.graph_available.astype(bool)).mean()) if len(selected) else np.nan,
                              "unknown_year_count": int(selected.year.isna().sum()),
                              "outside_candidate_count": int(selected.is_outside.sum()) if "is_outside" in selected else 0})
        timings["total_seconds_before_export"] = time.perf_counter() - started
        manifest = {"pipeline_version": "1.0.0", "query": query, "k": k,
                    "requested_candidate_pool_size": candidate_pool_size,
                    "actual_candidate_pool_size": len(candidates), "seed": self.seed,
                    "methods": methods, "candidate_ids": candidates.paper_id.tolist(),
                    "dataset_fingerprint": self.dataset.fingerprint,
                    "retrieval_config": self.retrieval.config, "retrieval_cache_key": getattr(self.retrieval, "cache_key", None),
                    "graph_config": self.graph.config, "graph_report": graph_report,
                    "facet_config": {"seed": self.seed, **self.facet_config},
                    "selection_config": self.selection_config,
                    "facet_names": facet_names, "facet_weights": facet_weights,
                    "exclude_outside_candidates": self.exclude_outside_candidates,
                    "outside_ablation_scope": "candidate eligibility only; graph and citation features retain the same observation universe",
                    "presentation_order": "year ascending; equal years by paper_id; unknown years last",
                    "selection_order": "selection_step, preserved independently of presentation",
                    "normalization_scope": "fixed candidate pool",
                    "relevance_scaling": {"relevance": "hybrid RRF score divided by maximum retrieved RRF score",
                                          "selector_relevance": "candidate-pool min-max scaling of relevance, shared by all selectors",
                                          "summary_mean_relevance": "mean of retrieval relevance, not an objective value"},
                    "metrics_status": "internal diagnostics; expert annotations required for scientific quality claims",
                    "time_protocol": "retrospective snapshot; no as-of-year simulation claimed",
                    "environment": environment_versions(), "timings": timings,
                    "data_report": self.dataset.report}
        manifest.update(self._extra_manifest())
        manifest["run_arguments"] = {"query": query, "candidate_pool_size": candidate_pool_size, "k": k, "methods": methods, "seed_ids": getattr(self, "_seed_ids", None)}
        manifest["resource_identity"] = {"dataset_fingerprint": self.dataset.fingerprint,
            "retrieval_cache_key": getattr(self.retrieval, "cache_key", None)}
        manifest = json_safe(manifest)
        result = ExperimentResult(query, candidates, selections, chronological,
                                  pd.DataFrame(summaries), branches, manifest, None)
        if self.output_dir:
            self._export(result, coverage)
        return result

    def _export(self, result, coverage):
        identity = {k: result.manifest[k] for k in ("query", "k", "candidate_ids", "seed", "dataset_fingerprint",
                    "retrieval_config", "graph_config", "facet_config", "selection_config", "methods", "exclude_outside_candidates", "configuration_fingerprint")}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = self.output_dir / safe_slug(result.query) / (stable_hash(identity)[:12] + "-" + stamp)
        out.mkdir(parents=True, exist_ok=False)
        result.output_path = out
        result.manifest["run_timestamp_utc"] = stamp
        result.manifest["output_path"] = str(out)
        write_json(out / "configuration.json", result.manifest)
        result.candidates.to_csv(out / "candidate_pool.csv", index=False)
        write_json(out / "candidate_pool.json", result.candidates.to_dict("records"))
        result.summary.to_csv(out / "experiment_summary.csv", index=False)
        result.branches.to_csv(out / "provisional_branches.csv", index=False)
        write_json(out / "provisional_branches.json", result.branches.to_dict("records"))
        np.savez_compressed(out / "facets.npz", coverage=coverage,
                            weights=np.asarray(result.manifest["facet_weights"]))
        for method, frame in result.selections.items():
            frame.to_csv(out / f"{method}_selected.csv", index=False)
            write_json(out / f"{method}_selected.json", frame.to_dict("records"))
            result.chronological[method].to_csv(out / f"{method}_chronological.csv", index=False)
        # Record the complete installed environment for reruns, not only direct dependencies.
        versions = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
                          if d.metadata.get("Name"))
        (out / "environment_freeze.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")
        (out / "README.txt").write_text(
            "Selections are in algorithm order. *_chronological.csv is display order only.\n"
            "Marginal gains have different objective units across methods.\n"
            "Internal cluster/time coverage and cosine diversity are not scientific ground truth.\n"
            "Missing graph importance is null, with explicit availability and selector fallback columns.\n"
            "See configuration.json for candidate IDs, input fingerprint, all feature settings and versions.\n",
            encoding="utf-8")


def compare_retrieval(pipeline, query, top_n=300, annotations=None):
    """Separate retrieval study; never feeds varying pools to selection comparison."""
    from .evaluation import evaluate_retrieval
    pools, records = {}, []
    for method in ("bm25", "dense", "hybrid"):
        start = time.perf_counter()
        pool = pipeline.retrieve_candidates(query, top_n, method)
        pools[method] = pool
        row = {"method": method, "returned_count": len(pool), "seconds": time.perf_counter() - start}
        if annotations is not None:
            row.update(evaluate_retrieval(pool, annotations, query, top_n))
        records.append(row)
    return pools, pd.DataFrame(records)
