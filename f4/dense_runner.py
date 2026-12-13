"""Run dense feature enrichment independently via Windows Task Scheduler."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import os
from pathlib import Path
import traceback
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("artifacts/f4/prepared"))
    parser.add_argument("--source", type=Path, default=Path("artifacts/f4/dataset"))
    parser.add_argument("--embeddings", type=Path, default=Path("artifacts/f4/embeddings_bge_small"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/f4/dataset_dense"))
    parser.add_argument("--log", type=Path, default=Path("artifacts/f4/dense_features.log"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "4" if name == "OMP_NUM_THREADS" else "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(f"Dense job started at {datetime.now().astimezone().isoformat()}", flush=True)
        try:
            from .dense import run_dense_job
            for attempt in range(4):
                try:
                    run_dense_job(args.prepared, args.source, args.embeddings, args.out,
                                  batch_size=args.batch_size)
                    break
                except PermissionError:
                    if attempt == 3:
                        raise
                    print("Windows file lock persisted; waiting 15s then resuming saved chunks", flush=True)
                    time.sleep(15)
            print("Dense job completed successfully", flush=True)
        except BaseException:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main()
