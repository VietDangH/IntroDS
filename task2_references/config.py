from dataclasses import asdict, dataclass


FEATURES = [
    "c1_bm25_title_abs", "c2_tfidf_cosine", "c3_lsa_cosine",
    "c4_dense_cosine", "c5_problem_method_cosine", "c6_method_method_cosine",
    "c7_keyphrase_overlap", "c8_proxy_ref_frequency", "c9_proxy_adamic_adar",
    "c10_proxy_ppr", "c11_proxy_cocitation", "c12_log_citerank",
    "c13_seminal_probability", "c14_velocity_2y", "c15_log_age_gap",
    "c16_domain_venue_match", "c15_age_gap_squared",
]


@dataclass(frozen=True)
class Config:
    train_end: int = 2021
    val_end: int = 2023
    svd_dim: int = 256
    max_features: int = 30000
    random_seed: int = 42
    text_k: int = 100
    graph_k: int = 100
    seed_k: int = 15
    anchor_k: int = 10
    rrf_k: int = 60
    min_shared_seeds: int = 2
    negative_counts: tuple[int, int, int] = (3, 4, 2)
    strict_negatives: bool = False
    rank_label_threshold: int | None = None
    min_train_refs: int = 1
    min_eval_refs: int = 5
    alpha: float = 0.85
    ppr_tolerance: float = 1e-8
    ppr_iterations: int = 250

    def __post_init__(self):
        if self.train_end >= self.val_end:
            raise ValueError("train_end must be less than val_end")
        if any(x < 1 for x in (self.svd_dim, self.max_features, self.text_k, self.seed_k,
                                self.anchor_k, self.rrf_k, self.min_train_refs, self.min_eval_refs)):
            raise ValueError("Dimensions and counts must be positive")
        if self.graph_k < 0 or len(self.negative_counts) != 3 or any(x < 0 for x in self.negative_counts):
            raise ValueError("Invalid candidate/negative counts")
        if not 0 < self.alpha < 1 or self.ppr_tolerance <= 0 or self.ppr_iterations < 1:
            raise ValueError("Invalid PPR parameters")
        if self.rank_label_threshold is not None and self.rank_label_threshold < 2:
            raise ValueError("rank_label_threshold must be >= 2")

    def split(self, year):
        return "train" if year <= self.train_end else "val" if year <= self.val_end else "test"

    def to_dict(self):
        return asdict(self)
