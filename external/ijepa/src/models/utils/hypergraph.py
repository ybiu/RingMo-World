"""Compatibility import for the paper-faithful hypergraph module."""

from src.models.hypergraph import HypergraphCorrelation


class HypergraphFusion(HypergraphCorrelation):
    """Backward-compatible name for the full similarity-weighted module."""

    def __init__(self, dim, k=6, scale=1.0, drop_rate=0.0, chunk_size=4096, **kwargs):
        # The simplified replacement exposed these arguments.  Keep accepting
        # them so existing model and predictor configs continue to load.
        del scale, drop_rate
        super().__init__(dim=dim, k=k, chunk_size=chunk_size, **kwargs)
