"""Resource construction from canonical configuration, outside algorithm modules."""
from .data import load_dataset
from .retrieval import RetrievalIndex


def build_retrieval(dataset, config, *, encoder=None):
    config = config.snapshot()
    retrieval = RetrievalIndex(dataset.papers, config.cache.retrieval.directory,
                               config=config.retrieval, seed=config.seed, encoder=encoder)
    retrieval.prepare_texts()
    retrieval.build_embeddings()
    lexical = config.retrieval.enabled and config.retrieval.method in {"bm25", "hybrid"}
    dense = (config.retrieval.enabled and config.retrieval.method in {"dense", "hybrid"}) or (
        config.graph.layers.semantic.enabled and config.graph.layers.semantic.backend == "reuse_faiss")
    if dense:
        retrieval.build_indexes(build_lexical=lexical)
    elif lexical:
        retrieval.build_lexical_index()
    return retrieval


def build_resources(config, *, encoder=None):
    config = config.snapshot()
    dataset = load_dataset(config.data, config.cache.normalized)
    return dataset, build_retrieval(dataset, config, encoder=encoder)
