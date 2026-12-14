"""Check the original full-index ranking against the saved study example."""
import argparse
from contextlib import closing
from pathlib import Path

from .final import recommend
from .index import Recommender, encoder

TOPIC = "Attention Transformer"
EXPECTED = [
    "131ba9932572c92155874db93626cf299659254e",
    "268d347e8a55b5eb82fb5e7d2f800e33c75ab18a",
    "2a4024163826151303aa0bbb18320b8a67167794",
    "0acd7ff5817d29839b40197f7a4b600b7fba24e4",
    "48af9b314181b04edcc0b7224ffe4689036b755f",
    "0ae67202f0584afccefa770865d14a46655d2975",
    "e5cb26148791b57bfd36aa26ce2401e231d01b57",
    "97ed18b9f4197d71ad7a6bc4dade4f69b15cd139",
    "1a883522f3c0051d70be1f8cbdb8989a77395006",
    "7cd11b9f4502669b27794b222a03bbd741912015",
    "204e3073870fae3d05bcbc2f6a8e263d9b72e776",
    "ebbd118d7f6383f8a08eb6ea6fbfd24a19639505",
    "c8b25fab5608c3e033d34b4483ec47e68ba109b7",
    "ad7bcec33f5206d4f28687a6a5a950de67010651",
    "62b18cc55dcc7ffe52c28e1086aee893b7bc4334",
]


def verify(index):
    with closing(Recommender(index)) as db:
        if len(db.ids) != 130855:
            raise ValueError("Verification requires the 130,855-paper study index")
        papers = recommend(db, TOPIC, encoder()(TOPIC))
        if [p["paperId"] for p in papers] != EXPECTED:
            raise ValueError("Ranked IDs differ from the study example. Check index and model versions.")
        if papers[10]["candidate_rank"] != 699:
            raise ValueError("Unexpected initial retrieval rank for the Transformer paper")
    print("All 15 ranked IDs and the reference retrieval rank match.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    verify(parser.parse_args(argv).index)


if __name__ == "__main__":
    main()
