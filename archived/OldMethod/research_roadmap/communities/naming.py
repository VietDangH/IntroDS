"""Representative extraction, keyword scoring, then optional provider naming."""
from typing import Protocol
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from ..core.config import NamingConfig


class BranchLabelProvider(Protocol):
    def label(self, *, community_id: str, keywords: list[str], representative_papers: list[dict]) -> str: ...


def representative_papers(frame, embeddings, indices, count):
    centroid = embeddings[indices].mean(axis=0)
    distances = np.linalg.norm(embeddings[indices] - centroid, axis=1)
    ids = frame.paper_id.astype(str).to_numpy()
    return [i for i, _ in sorted(zip(indices, distances), key=lambda pair: (pair[1], ids[pair[0]]))[:count]]


def extract_keywords(texts, assignments, config, query=""):
    if config.method not in {"tfidf", "ctfidf", "none"}:
        raise ValueError("Naming method must be tfidf, ctfidf or none")
    if min(config.n_keywords, config.n_representatives, config.max_features) < 1:
        raise ValueError("Naming counts must be positive")
    if not 0 < config.max_document_frequency <= 1:
        raise ValueError("max_document_frequency must be in (0,1]")
    labels = sorted({str(v) for v in assignments if pd.notna(v)})
    result = {label: [] for label in labels}
    if config.method == "none" or not texts:
        return result
    kwargs = dict(stop_words=config.stop_words, ngram_range=tuple(config.ngram_range),
                  max_features=config.max_features, max_df=config.max_document_frequency)
    vectorizer = TfidfVectorizer(**kwargs) if config.method == "tfidf" else CountVectorizer(**kwargs)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" in str(exc) or "no terms remain" in str(exc).lower():
            return result
        raise
    terms = vectorizer.get_feature_names_out()
    excluded = set(config.generic_terms)
    if config.filter_query_terms:
        excluded.update(vectorizer.build_analyzer()(query))
    assignments = np.asarray(assignments, dtype=object)
    if config.method == "ctfidf":
        # Cluster TF / cluster token count times log(1 + average cluster length / corpus term count).
        total = np.asarray(matrix.sum(axis=0)).ravel()
        mean_length = float(total.sum()) / max(1, len(labels))
        inverse = np.log1p(np.divide(mean_length, total, out=np.zeros_like(total, dtype=float), where=total > 0))
    for label in labels:
        indices = np.flatnonzero(assignments == label)
        scores = np.asarray(matrix[indices].mean(axis=0)).ravel()
        if config.method == "ctfidf":
            counts = np.asarray(matrix[indices].sum(axis=0)).ravel()
            scores = counts / max(1., counts.sum()) * inverse
        order = sorted((i for i in np.flatnonzero(scores > 0) if terms[i] not in excluded),
                       key=lambda i: (-scores[i], terms[i]))
        result[label] = terms[order[:config.n_keywords]].tolist()
    return result


def name_branches(frame, embeddings, assignments, config=None, query="", provider=None, label_order=None):
    """Return names/summaries only: never modifies community membership."""
    config = config or NamingConfig()
    ids = frame.paper_id.astype(str).to_numpy()
    titles = frame.get("title", pd.Series("", index=frame.index)).fillna("").astype(str)
    abstracts = frame.get("abstract", pd.Series("", index=frame.index)).fillna("").astype(str)
    years = pd.to_numeric(frame.get("year", pd.Series(np.nan, index=frame.index)), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    years = np.where(np.isfinite(years) & (years > 0) & (years == np.floor(years)), years, np.nan)
    assignments = np.asarray(assignments, dtype=object)
    keywords = extract_keywords((titles + " " + abstracts).tolist(), assignments, config, query)
    rows = []
    for label in (label_order if label_order is not None else sorted(keywords)):
        indices = np.flatnonzero(assignments == label)
        if not len(indices):
            continue
        representatives = representative_papers(frame, embeddings, indices, config.n_representatives)
        words = keywords[label]
        name = ", ".join(words[:3]) or next((titles.iloc[i] for i in representatives if titles.iloc[i].strip()), label)
        if provider is not None:
            name = provider.label(community_id=label, keywords=words,
                                  representative_papers=frame.iloc[representatives].to_dict("records"))
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Label provider must return a nonempty string")
        counts = pd.Series(years[indices]).dropna().astype(int).value_counts().sort_index()
        rows.append({"branch_id": label, "branch_label": name, "size": len(indices),
                     "keywords": words, "representative_ids": ids[representatives].tolist(),
                     "representative_titles": titles.iloc[representatives].tolist(),
                     "year_distribution": {int(y): int(n) for y, n in counts.items()},
                     "unknown_year_count": int(np.isnan(years[indices]).sum()), "provisional": True})
    return pd.DataFrame(rows, columns=["branch_id", "branch_label", "size", "keywords", "representative_ids",
                                      "representative_titles", "year_distribution", "unknown_year_count", "provisional"])

