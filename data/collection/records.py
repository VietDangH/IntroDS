"""Read paper and reference records keyed by paperId."""
import json


def rows(path):
    with path.open("rb") as stream:
        for n, raw in enumerate(stream, 1):
            item = json.loads(raw)
            key = item.get("paperId")
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{path}:{n} missing paperId")
            yield key, item
