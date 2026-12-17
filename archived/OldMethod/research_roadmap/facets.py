"""Provisional embedding clusters and shared temporal coverage facets.

All fitting is candidate-local. K-means uses O(nkd) time per iteration; TF-IDF
keyword extraction is sparse. The dense coverage matrix needs O(na) memory, where
a is the number of *observed* branch, period, and optional interaction facets.
Clusters are exploratory summaries, not expert-validated research branches.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np
import pandas as pd
from .communities.naming import name_branches
from .core.config import NamingConfig, FacetConfig, CommunityConfig
from .configuration.legacy import UNSET, from_legacy, component_config

from .selection import normalized_embeddings


@dataclass
class FacetResult:
    candidates: pd.DataFrame
    coverage: np.ndarray
    weights: np.ndarray
    facet_names: list[str]
    branches: pd.DataFrame


def _positive_integer(value, name):
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _years(frame):
    years = pd.to_numeric(frame.get("year", pd.Series(np.nan, index=frame.index)),
                          errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(years) & (years > 0) & (years == np.floor(years))
    return np.where(valid, years, np.nan)


def _manual_periods(periods):
    if periods is None:
        raise ValueError("manual_periods is required for the manual strategy")
    if isinstance(periods, Mapping):
        periods = [(label, bounds[0], bounds[1]) for label, bounds in periods.items()]
    result = []
    for period in periods:
        if isinstance(period, Mapping):
            label, start, end = period["label"], period["start"], period["end"]
        else:
            label, start, end = period
        label = str(label)
        if not label.strip() or label in {"Unknown", "Unassigned"}:
            raise ValueError("Manual period labels must be nonempty and not reserved")
        start, end = _positive_integer(start, "period start"), _positive_integer(end, "period end")
        if end < start:
            raise ValueError("Manual period end must be at least its start")
        result.append((label, start, end))
    result.sort(key=lambda item: (item[1], item[2], item[0]))
    if len({item[0] for item in result}) != len(result):
        raise ValueError("Manual period labels must be unique")
    for before, after in zip(result, result[1:]):
        if after[1] <= before[2]:
            raise ValueError("Inclusive manual historical periods must not overlap")
    return result


def temporal_periods(years: np.ndarray, strategy="fixed", year_bin_width=5,
                     quantile_bins=4, manual_periods=None):
    """Return row labels and observed periods in chronological order.

    Unknown years receive 'Unknown' and no temporal coverage. Known years outside
    manual intervals receive 'Unassigned', also without coverage. Manual bounds
    are inclusive. Empty periods and duplicate quantile boundaries are omitted.
    """
    labels = np.full(len(years), "Unknown", dtype=object)
    known = np.isfinite(years)
    method = str(strategy).lower()
    if method not in {"fixed", "quantile", "manual"}:
        raise ValueError("temporal_strategy must be fixed, quantile, or manual")
    if method == "manual":
        periods = _manual_periods(manual_periods)
        labels[known] = "Unassigned"
        observed = []
        for label, start, end in periods:
            mask = known & (years >= start) & (years <= end)
            if mask.any():
                labels[mask] = label
                observed.append(label)
        return labels, observed
    width = _positive_integer(year_bin_width, "year_bin_width")
    bins = _positive_integer(quantile_bins, "quantile_bins")
    if not known.any():
        return labels, []
    if method == "fixed":
        starts = (years[known].astype(int) // width) * width
        periods = [(int(start), int(start + width - 1)) for start in np.unique(starts)]
        known_positions = np.flatnonzero(known)
        observed = []
        for start, end in periods:
            label = str(start) if start == end else f"{start}-{end}"
            labels[known_positions[starts == start]] = label
            observed.append(label)
        return labels, observed
    valid_years = years[known].astype(int)
    if len(np.unique(valid_years)) == 1:
        label = str(valid_years[0])
        labels[known] = label
        return labels, [label]
    codes = np.asarray(pd.qcut(valid_years, q=min(bins, len(np.unique(valid_years))),
                              labels=False, duplicates="drop"), dtype=int)
    positions, observed = np.flatnonzero(known), []
    for code in sorted(set(codes)):
        mask = codes == code
        start, end = int(valid_years[mask].min()), int(valid_years[mask].max())
        label = str(start) if start == end else f"{start}-{end}"
        labels[positions[mask]] = label
        observed.append(label)
    return labels, observed


def discover_facets(candidates, embeddings, seed=42, n_clusters=UNSET,
                    temporal_strategy=UNSET, year_bin_width=UNSET, quantile_bins=UNSET,
                    manual_periods=UNSET, include_branch=UNSET, include_temporal=UNSET,
                    include_interactions=UNSET, **kw):
    """Deprecated legacy convenience boundary; canonical callers use build_facets."""
    legacy = {k: v for k, v in dict(n_clusters=n_clusters, temporal_strategy=temporal_strategy,
        year_bin_width=year_bin_width, quantile_bins=quantile_bins, manual_periods=manual_periods,
        include_branch=include_branch, include_temporal=include_temporal,
        include_interactions=include_interactions).items() if v is not UNSET}
    special = {k: kw.pop(k) for k in ("branch_assignments", "naming_config", "query", "naming_provider") if k in kw}
    legacy.update(kw)
    cfg = from_legacy(facet_config=legacy, _warn=bool(legacy))
    naming = special.get("naming_config", cfg.communities.naming)
    if "naming_config" in special:
        for old, new in (("n_keywords", "n_keywords"), ("n_representatives", "n_representatives"), ("keyword_max_features", "max_features")):
            if old in legacy and legacy[old] != getattr(naming, new):
                raise ValueError(f"Conflicting facet {old} and naming.{new}")
    assignments = special.get("branch_assignments")
    if assignments is None:
        from .communities.discovery import legacy_candidate_kmeans
        assignments = legacy_candidate_kmeans(candidates.paper_id, embeddings, cfg.communities, seed)
    return build_facets(candidates, embeddings, cfg.facets, assignments, naming,
                        query=special.get("query", ""), provider=special.get("naming_provider"))


def build_facets(candidates, embeddings, config, assignments, naming, query="", provider=None):
    """Coverage and naming consume existing memberships; no community fitting here."""
    config = component_config(FacetConfig, config, name="facets")
    naming = component_config(NamingConfig, naming, name="communities.naming")
    frame = candidates.copy().reset_index(drop=True)
    n = len(frame)
    if "paper_id" not in frame or frame["paper_id"].isna().any():
        raise ValueError("Every candidate requires a paper_id")
    ids = frame["paper_id"].astype(str).to_numpy()
    if len(set(ids)) != n:
        raise ValueError("Facet discovery requires unique paper IDs")
    x = normalized_embeddings(embeddings)
    if len(x) != n:
        raise ValueError("Embedding rows must align with candidate rows")
    columns = ["branch_id", "branch_label", "size", "keywords", "representative_ids",
               "representative_titles", "year_distribution", "unknown_year_count",
               "provisional"]
    years = _years(frame)
    period_labels, period_order = temporal_periods(
        years, config.temporal_strategy, config.year_bin_width, config.quantile_bins,
        None if config.manual_periods is None else [(p.label, p.start, p.end) for p in config.manual_periods])
    frame["temporal_period"] = period_labels
    if n == 0:
        frame["branch_id"] = pd.Series(dtype=str)
        frame["branch_label"] = pd.Series(dtype=str)
        return FacetResult(frame, np.zeros((0, 0)), np.zeros(0), [], pd.DataFrame(columns=columns))
    if not isinstance(assignments, pd.Series) or not assignments.index.is_unique:
        raise ValueError("branch_assignments must be an ID-indexed unique Series")
    branch_ids = assignments.reindex(ids).where(lambda series: series.notna(), None).to_numpy(dtype=object)
    labels = assignments.attrs.get("label_order", sorted({str(label) for label in branch_ids if pd.notna(label)}))
    canonical = {label: label for label in labels if np.any(branch_ids == label)}
    frame["branch_id"] = branch_ids
    summaries = name_branches(frame, x, branch_ids, naming, query=query,
                              provider=provider, label_order=list(canonical.values()))
    labels_by_branch = dict(zip(summaries.branch_id, summaries.branch_label))
    frame["branch_label"] = [labels_by_branch.get(branch) for branch in branch_ids]
    groups = []
    if config.include_branch:
        groups.append(("branch", [(branch, branch_ids == branch) for branch in canonical.values()]))
    if config.include_temporal:
        groups.append(("temporal", [(period, period_labels == period) for period in period_order]))
    if config.include_interactions and config.include_branch and config.include_temporal:
        interactions = []
        for branch in canonical.values():
            for period in period_order:
                mask = (branch_ids == branch) & (period_labels == period)
                if mask.any():
                    interactions.append((f"{branch}|{period}", mask))
        groups.append(("interaction", interactions))
    names, coverage_columns, weights = [], [], []
    for group, facets in groups:
        group_weight = getattr(config, f"{group}_weight")
        if not np.isfinite(group_weight) or group_weight < 0:
            raise ValueError("Facet group weights must be finite and nonnegative")
        if not facets:
            continue
        weight = group_weight / len(facets) if config.normalize_group_weights else group_weight
        for label, mask in facets:
            names.append(f"{group}:{label}")
            coverage_columns.append(mask.astype(float))
            weights.append(weight)
    coverage = np.column_stack(coverage_columns) if coverage_columns else np.zeros((n, 0))
    return FacetResult(frame, coverage, np.asarray(weights), names, summaries[columns])
