"""Pinned SPECTER2 artifacts. Never send a paper or request text to a service."""

from pathlib import Path
import os
import tempfile
import numpy as np

REVISIONS = {
    "specter2_base": "3447645e1def9117997203454fa4495937bfbd83",
    "specter2": "2081559630a80fc5851d8f798a05ba81e9468089",
    "specter2_adhoc_query": "3f4448817028388648a74349ece07af4518ec5bd",
}


def download(root):
    import hashlib
    import requests

    for repo, rev in REVISIONS.items():
        rel = f"allenai/{repo}"
        dest = Path(root) / repo / rev
        dest.mkdir(parents=True, exist_ok=True)
        meta = requests.get(
            f"https://huggingface.co/api/models/{rel}/revision/{rev}?blobs=true", timeout=45
        )
        meta.raise_for_status()
        for item in meta.json()["siblings"]:
            name = item["rfilename"]
            if name not in {
                "config.json",
                "pytorch_model.bin",
                "tokenizer.json",
                "vocab.txt",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "adapter_config.json",
                "pytorch_adapter.bin",
            }:
                continue
            size = item["size"]
            lfs = item.get("lfs")
            expected = lfs["sha256"] if lfs else item["blobId"]

            def digest(file):
                h = hashlib.sha256() if lfs else hashlib.sha1(f"blob {size}\0".encode())
                with file.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        h.update(chunk)
                return h.hexdigest()

            dst = dest / name
            if dst.is_file() and digest(dst) == expected:
                continue
            print(f"Downloading {repo}/{name} ({size:,} bytes)", flush=True)
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as stream:
                tmp = Path(stream.name)
                try:
                    with requests.get(
                        f"https://huggingface.co/{rel}/resolve/{rev}/{name}",
                        stream=True,
                        timeout=(20, 120),
                    ) as response:
                        response.raise_for_status()
                        for chunk in response.iter_content(1 << 20):
                            stream.write(chunk)
                    stream.close()
                    if tmp.stat().st_size != size or digest(tmp) != expected:
                        raise IOError(f"Invalid model file {name}")
                    os.replace(tmp, dst)
                finally:
                    stream.close()
                    tmp.unlink(missing_ok=True)


class Specter:
    signature = {"family": "allenai/SPECTER2", "revisions": REVISIONS, "max_length": 512}
    width = 768

    def __init__(self, root, device="auto"):
        os.environ.setdefault("USE_TF", "0")
        import torch
        from adapters import AutoAdapterModel
        from transformers import AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(torch.get_num_threads(), 8))
        self.device = device
        paths = {k: str((Path(root) / k / v).resolve()) for k, v in REVISIONS.items()}
        if not all(Path(p).is_dir() for p in paths.values()):
            raise FileNotFoundError("Run python -m literature_map models first.")
        self.tokenizer = AutoTokenizer.from_pretrained(
            paths["specter2_base"], local_files_only=True
        )
        self.model = AutoAdapterModel.from_pretrained(paths["specter2_base"], local_files_only=True)
        for task, key in [("paper", "specter2"), ("topic", "specter2_adhoc_query")]:
            self.model.load_adapter(paths[key], source="hf", load_as=task, set_active=True)
        self.model.to(device).requires_grad_(False).eval()

    def _encode(self, texts, task):
        import torch

        if not self.model.active_adapters or self.model.active_adapters.flatten() != {task}:
            self.model.set_active_adapters(task)
        if self.model.active_adapters.flatten() != {task}:
            raise RuntimeError(f"Failed to activate SPECTER2 adapter {task}")
        with torch.inference_mode():
            batch = self.tokenizer(
                texts,
                padding=True,
                truncation=False,
                return_tensors="pt",
                return_token_type_ids=False,
                verbose=False,
            )
            truncated = (batch["attention_mask"].sum(dim=1) > 512).tolist()
            if any(truncated):
                batch = self.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
            result = self.model(**batch.to(self.device)).last_hidden_state[:, 0, :]
            return result.float().cpu().numpy(), truncated

    def papers(self, records):
        texts = [r["title"] + self.tokenizer.sep_token + r["abstract"] for r in records]
        return self._encode(texts, "paper")

    def query(self, topic):
        vectors, truncated = self._encode([topic], "topic")
        if truncated[0]:
            raise ValueError("Please shorten the topic to fit 512 model positions.")
        return vectors[0]
