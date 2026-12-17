"""Derived artifacts use separate dependency keys, never selection weights."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from ..utils import stable_hash, array_hash, write_json


def sparse_hash(matrix):
    a = sparse.csr_matrix(matrix)
    return stable_hash([a.shape, array_hash(a.data), array_hash(a.indices), array_hash(a.indptr)])


class ArtifactCache:
    VERSION = 1

    def __init__(self, root=None, enabled=True, force_rebuild=False):
        self.root = Path(root) / "derived_v1" if root and enabled else None
        self.force_rebuild = force_rebuild

    def key(self, kind, dependencies):
        return stable_hash({"version": self.VERSION, "kind": kind, "dependencies": dependencies})

    def load(self, kind, dependencies):
        key = self.key(kind, dependencies)
        folder = self.root / kind / key if self.root else None
        if folder and not self.force_rebuild and (folder / "complete.json").is_file():
            meta = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
            if meta["key"] != key:
                raise ValueError("Derived cache identity mismatch")
            if meta["type"] == "sparse":
                value = sparse.load_npz(folder / "value.npz").tocsr()
            else:
                value = np.load(folder / "value.npy", allow_pickle=False)
            return value, meta["report"]
        return None

    def save(self, kind, dependencies, value, report):
        if self.root is None:
            return
        key = self.key(kind, dependencies)
        folder = self.root / kind / key
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "complete.json"
        marker.unlink(missing_ok=True)
        is_sparse = sparse.issparse(value)
        if is_sparse:
            sparse.save_npz(folder / "value.npz", value)
        else:
            np.save(folder / "value.npy", value, allow_pickle=False)
        write_json(marker, {"key": key, "type": "sparse" if is_sparse else "array", "report": report})
