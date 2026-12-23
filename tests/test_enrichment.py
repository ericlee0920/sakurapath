import numpy as np
import pandas as pd

from sakura.create import simulate_spatial_roi_adata
from sakura.enrichment import (
    get_adjacency_enrichment_matrix,
    get_neg_binomial_regression_params,
)
from sakura.preprocess import build_spatial_graph


def test_adjacency_enrichment_handles_nan_and_returns_valid_matrix():
    adata = simulate_spatial_roi_adata(1, 150, 8, 3, 1.0, "bias", gamma=2.0, seed=42)
    adata.obs["label_nan"] = adata.obs["label"].astype(object)
    adata.obs.iloc[:5, adata.obs.columns.get_loc("label_nan")] = np.nan

    build_spatial_graph(adata, strategy="threshold", threshold=6.0)
    res = get_adjacency_enrichment_matrix(
        adata, cluster_key="label_nan", n_permutations=50, seed=0
    )
    assert isinstance(res, pd.DataFrame)
    assert not res.empty
    assert np.all(np.isfinite(res.select_dtypes(include=[np.number]).to_numpy()))


def test_neg_binomial_regression_params():
    r, p = get_neg_binomial_regression_params([1, 2, 5, 10, 12, 3, 8])
    assert r > 0
    assert 0 < p < 1

    # Underdispersed case (constant counts -> variance == 0)
    r_const, p_const = get_neg_binomial_regression_params([5, 5, 5, 5])
    assert r_const > 0
    assert 0 < p_const < 1
