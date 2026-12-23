"""
Enrichment calculations.

Functions:
    get_adjacency_enrichment_matrix()
    get_neg_binomial_regression_params()

Copyright (c) 2026 Eric Lee
"""
from typing import Union, Tuple
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import triu
from statsmodels.stats.multitest import multipletests


def get_adjacency_enrichment_matrix(
        adata: AnnData,
        cluster_key: str,
        n_permutations: int = 1000,
        seed: int = 42
) -> pd.DataFrame:
    """
    Calculates adjacency enrichment across all clusters.

    Args:
        adata (AnnData): Annotated data matrix containing spatial neighbour relations in `adata.obsp['spatial_connectivities']`.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        n_permutations (int): Number of random permutations for empirical p-value calculation.
        seed (int): Seed for random number generator.

    Returns:
        pd.DataFrame: DataFrame containing enrichment scores for all clusters.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    adj_upper = triu(adata.obsp["spatial_connectivities"], k=0).tocoo()

    u_cells = adj_upper.row

    v_cells = adj_upper.col

    cats = pd.Categorical(adata.obs[cluster_key])

    categories = cats.categories.values

    codes = cats.codes

    k = len(categories)

    # Filter out unlabeled (NaN) cells and edges touching them
    valid_cells = codes >= 0
    valid_edges = valid_cells[u_cells] & valid_cells[v_cells]
    u_cells = u_cells[valid_edges]
    v_cells = v_cells[valid_edges]
    n_edges = len(u_cells)

    def _tally_edges(codes, u_cells, v_cells, k):
        r = np.minimum(codes[u_cells], codes[v_cells])

        c = np.maximum(codes[u_cells], codes[v_cells])

        lin = (r * k) + c

        return np.bincount(lin, minlength=k * k).reshape((k, k))

    observed = _tally_edges(codes, u_cells, v_cells, k)

    # Build expected matrix (undirected: off-diagonal is 2*E*p_i*p_j, diagonal is E*p_i^2)
    valid_counts = np.bincount(codes[valid_cells], minlength=k)
    props = valid_counts / max(valid_counts.sum(), 1)

    expected = 2 * n_edges * np.outer(props, props)
    np.fill_diagonal(expected, n_edges * (props ** 2))

    # Compute enrichment score
    with np.errstate(divide='ignore', invalid='ignore'):
        enrichment = (observed / expected) - 1

        enrichment = np.nan_to_num(enrichment, nan=0.0, posinf=0.0, neginf=0.0)  # Handle zero-division edges

    rng = np.random.default_rng(seed)

    valid_codes = codes[valid_cells]
    shuffled_codes = codes.copy()

    count_gt = np.zeros((k, k), dtype=np.int32)

    count_ls = np.zeros((k, k), dtype=np.int32)

    for _ in range(n_permutations):
        perm_valid = rng.permutation(valid_codes)
        shuffled_codes[valid_cells] = perm_valid

        perm_counts = _tally_edges(shuffled_codes, u_cells, v_cells, k)

        count_gt += (perm_counts >= observed)

        count_ls += (perm_counts <= observed)

    # Two-tailed empirical p-value calculation (Phipson-Smyth +1 correction)
    p_gt = (count_gt + 1) / (n_permutations + 1)

    p_ls = (count_ls + 1) / (n_permutations + 1)

    p_values = np.minimum(2.0 * np.minimum(p_gt, p_ls), 1.0)

    i_idx, j_idx = np.triu_indices(k, k=0)

    ae_df = pd.DataFrame({
        "Cluster 1": categories[i_idx],
        "Cluster 2": categories[j_idx],
        "Enrichment Score": enrichment[i_idx, j_idx],
        "p_val": p_values[i_idx, j_idx]
    })

    # FDR correction
    _, fdr_pvals, _, _ = multipletests(ae_df["p_val"], method='fdr_bh')

    ae_df["adj_p_val"] = fdr_pvals

    return ae_df


def get_neg_binomial_regression_params(
        cluster_count_per_fov: Union[np.ndarray, list, pd.Series],
        eps: float = 1e-6
) -> Tuple[float, float]:
    """
    Estimates Negative Binomial parameters (r, p) using method of moments.

    Args:
        cluster_count_per_fov (Union[np.ndarray, list, pd.Series]): Counts of cell of interest in each FOV.
        eps (float, optional): Epsilon floor to prevent division-by-zero or negative `r` when data is underdispersed (variance <= mean). Defaults to 1e-6.

    Returns:
        Tuple[float, float]: Estimated shape parameter `r` (number of successes) and probability parameter `p`.
    """
    counts = np.asarray(cluster_count_per_fov, dtype=np.float64)

    mu = float(np.mean(counts))

    var = float(np.var(counts))

    # Edge case: negative mu
    if mu <= 0:
        return 0.0, 1.0

    # NB requires overdispersion (var > mu)
    r = (mu ** 2) / max(var - mu, eps)

    p = mu / max(var, mu + eps)

    return r, p
