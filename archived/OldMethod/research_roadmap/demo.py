"""Offline validation helpers. Hash vectors are NOT semantic model embeddings."""
import hashlib
import re

import numpy as np


class OfflineTestEncoder:
    """Deterministic signed bag-of-token hashes, exclusively for plumbing tests.

    Do not compare scientific retrieval quality using this encoder. The notebook
    defaults to a real sentence-transformer; this is an explicit offline option.
    """
    def __init__(self, dimension=128):
        self.dimension = dimension

    def encode(self, texts, **kwargs):
        result = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                token = hashlib.blake2b(word.encode(), digest_size=8).digest()
                slot = int.from_bytes(token[:4], "little") % self.dimension
                result[i, slot] += 1 if token[4] % 2 else -1
        return result

    encode_document = encode
    encode_query = encode
