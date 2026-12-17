"""Small, dependency-light helpers for reproducible artifacts."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (Path,)):
        return str(value)
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def stable_hash(value):
    return hashlib.sha256(json.dumps(json_safe(value), sort_keys=True,
                                    ensure_ascii=False).encode("utf-8")).hexdigest()


def array_hash(values):
    a = np.ascontiguousarray(values)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    if a.dtype.kind in "OUS":
        for value in a:
            h.update(str(value).encode("utf-8"))
            h.update(b"\0")
    else:
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def safe_slug(query, max_length=70):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", query).strip("-_")[:max_length]
    return (slug or "topic") + "-" + hashlib.sha256(query.encode()).hexdigest()[:8]


def environment_versions():
    names = ["numpy", "pandas", "scipy", "scikit-learn", "sentence-transformers",
             "torch", "transformers", "faiss-cpu", "pyarrow", "matplotlib"]
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def normalize_feature(values, available=None):
    """Candidate-pool min/max scaling; unavailable values stay NaN.

    A constant positive feature maps to 1, an all-zero feature to 0. No
    unobserved value is silently filled before the selector's explicit fallback.
    """
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    if available is not None:
        valid &= np.asarray(available, dtype=bool)
    result = np.full(len(x), np.nan)
    if valid.any():
        lo, hi = x[valid].min(), x[valid].max()
        result[valid] = (x[valid] - lo) / (hi - lo) if hi > lo else float(hi > 0)
    return result
