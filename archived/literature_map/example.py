"""Deterministic vectors from the report, exclusively for its fictional fixture."""

from math import sqrt
from pathlib import Path
import json
from contextlib import contextmanager
from uuid import uuid4
import shutil
import numpy as np

from .index import Index, prepare
from .search import Settings, search

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class ExampleEncoder:
    width = 16
    signature = {"family": "illustration only"}

    def query(self, topic):
        return np.eye(self.width)[0]

    def papers(self, records):
        vectors = []
        for row in records:
            key = row["paperId"]
            xyz = {
                "a": (0.8, 0.6, 0),
                "b": (0.8, 0.6, 0),
                "c": (0.8, 0, 0.6),
                "d": (0.8, 0, 0.6),
                "e": (0.68, sqrt(1 - 0.68**2), 0),
                "i": (0.64, sqrt(1 - 0.64**2), 0),
                "f": (0.66, 0.52, 0.52),
            }
            xyz.update({k: (0.75 - 0.01 * i, 0, 0) for i, k in enumerate("ghjklm")})
            v = np.zeros(self.width)
            v[:3] = xyz[key]
            v[3 + ord(key) - ord("a")] = sqrt(max(0, 1 - v @ v))
            vectors.append(v)
        return vectors, [False] * len(records)


@contextmanager
def workspace():
    # A fresh, project-local directory inherits the workspace permissions on Windows.
    path = Path.cwd().resolve() / (".demo-" + uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)


def demo():
    settings = Settings(**json.loads((EXAMPLES / "settings.json").read_text()))
    with workspace() as tmp:
        folder = tmp / "toy"
        encoder = ExampleEncoder()
        prepare(EXAMPLES, folder, encoder)
        with Index(folder, encoder) as db:
            result = search(db, "positional embeddings", settings)
        del db
    result["illustration"] = True
    return result
