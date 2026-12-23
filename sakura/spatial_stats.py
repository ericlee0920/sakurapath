"""
Spatial statistics.

Functions:
    get_labeled_connected_components()
    get_compartment_cell_idxs()
    get_blanket_cell_idxs()
    get_centroid_cell_idx()
    get_centroid_neighbour_cell_idxs()
    get_distance_stats_from_centroid()
    get_distance_stats_by_cluster()
    get_interacting_pairs()
    get_densest_point()
    get_densest_cell_idx()
    get_hotspots_graph()
    get_hotspots_matrix()
    get_ligand_receptor_accessibility()
    ripley_l()
    ripley_cross_l()
    morans_i()
    lees_l()

Copyright (c) 2026 Eric Lee
"""
from typing import List, Union, Optional, Tuple
import itertools
import multiprocessing
import concurrent.futures
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.stats import norm, gaussian_kde
from scipy.spatial import ConvexHull, cKDTree
from scipy.sparse import issparse, csr_matrix, csgraph, triu, eye
from scipy.signal import convolve2d
from matplotlib.path import Path


def get_labeled_connected_components(
        adata: AnnData,
        cluster_key: str,
        type_qry: Union[int, str]
) -> List[List[int]]:
    """
    Identify spatial connected components for a target cell label.

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        type_qry (str): Targeted cell type to query.

    Returns:
        List[List[int]]: A list of connected components, where each component is a list of cell indices.
    """
    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs. Please run run_leiden first.")

    if type_qry not in pd.unique(adata.obs[cluster_key]):
        raise KeyError(f"'{type_qry}' not found.")

    # Get neighbour cell indices with target label
    target_mask = (adata.obs[cluster_key].values == type_qry)

    target_cell_idxs = np.flatnonzero(target_mask)

    adj = adata.obsp["spatial_connectivities"]

    target_adj = adj[target_mask, :][:, target_mask]

    target_adj_csr = target_adj.tocsr()

    target_adj_csr.data = np.ones_like(target_adj_csr.data, dtype=bool)

    # Compute connected components
    n_components, comp_labels = csgraph.connected_components(
        csgraph=target_adj_csr,
        directed=False,
        return_labels=True
    )

    # Edge case: No connections found between target cells
    if n_components == len(target_cell_idxs):
        return [[idx] for idx in target_cell_idxs.tolist()]

    df = pd.DataFrame({
        'cell_idx': target_cell_idxs,
        'comp_id': comp_labels
    })

    components_list = df.groupby('comp_id', sort=True)['cell_idx'].apply(list).tolist()

    return components_list


def get_compartment_cell_idxs(
        adata: AnnData,
        target_cell_idxs: Union[np.ndarray, List[int]]
) -> List[int]:
    """
    Identify compartmental cell indices via convex hull.

    Args:
        adata (AnnData): Annotated data matrix.
        target_cell_idxs (Union[np.ndarray, List[int]]): Target cell indices.

    Returns:
        List[int]: List of cell indices of all cells captured inside the generated spatial structures.
    """
    coords = adata.obsm["spatial"]

    target_idxs_array = np.asarray(target_cell_idxs)

    # Convex hull requires at least 3 points
    if len(target_idxs_array) < 3:
        return target_idxs_array.tolist()

    base_coords = coords[target_idxs_array]

    try:
        hull = ConvexHull(base_coords)

        hull_vertices = base_coords[hull.vertices]

        polygon = Path(hull_vertices)

        inside_mask = polygon.contains_points(coords)

        return np.flatnonzero(inside_mask).tolist()

    except Exception:
        return target_idxs_array.tolist()


def get_blanket_cell_idxs(
        adata: AnnData,
        target_cell_idxs: Union[np.ndarray, List[int]]
) -> np.ndarray:
    """
    Identify blanket cell indices surrounding target cell indices.

    Args:
        adata (AnnData): Annotated data matrix.
        target_cell_idxs (Union[np.ndarray, List[int]]): Target cell indices.

    Returns:
        np.ndarray: Array of unique cell indices that neighbour the targets.
    """
    if len(target_cell_idxs) == 0:
        raise ValueError("Cannot compute with an empty list of cells.")

    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    n_cells = adata.n_obs

    # Indicator mask for target cells
    target_mask = np.zeros(n_cells, dtype=bool)

    target_mask[target_cell_idxs] = True

    # Sparse matrix-vector product to find all 1-hop neighbors
    # adj @ target_mask sums connectivity weights to target cells for every node
    adj = adata.obsp["spatial_connectivities"]

    neighbor_signal = adj.dot(target_mask.astype(np.float32))

    # Neighbors that are not part of the target cells
    blanket_mask = (neighbor_signal > 0) & (~target_mask)

    return np.flatnonzero(blanket_mask)


def get_centroid_cell_idx(
        adata: AnnData,
        target_cell_idxs: Union[np.ndarray, List[int]]
) -> int:
    """
    Identify centroid cell index.

    Args:
        adata (AnnData): Annotated data matrix.
        target_cell_idxs (Union[np.ndarray, List[int]]): Target cell indices.

    Returns:
        int: The index of the cell closest to the centroid.
    """
    if len(target_cell_idxs) == 0:
        raise ValueError("Cannot compute with an empty list of cells.")

    # Edge case: only 1 cell
    if len(target_cell_idxs) == 1:
        return int(target_cell_idxs[0])

    coords = adata.obsm["spatial"][target_cell_idxs]

    # Map the local minimum of square distances to get index of centroid
    centroid = np.mean(coords, axis=0)

    closest_local_idx = np.argmin(np.sum((coords - centroid) ** 2, axis=1))

    closest_global_idx = int(target_cell_idxs[closest_local_idx])

    return closest_global_idx


def get_centroid_neighbour_cell_idxs(
        adata: AnnData,
        centroid_idx: int,
        radius: float
) -> List[int]:
    """
    Identify cell indices within a radius from the centroid cell.

    Args:
        adata (AnnData): Annotated data matrix.
        centroid_idx (int): The index of the cell closest to the centroid.
        radius (float): Neighbourhood radius.

    Returns:
        List[int]: List of cell indices located within radius of the centroid cell.
    """
    coords = adata.obsm["spatial"]

    centroid = coords[centroid_idx]

    # Compute squared distance across all cells, get indices within squared radius
    sq_distances = np.sum((coords - centroid) ** 2, axis=1)

    centroid_neighbour_cell_idxs = np.flatnonzero(sq_distances <= (float(radius) ** 2)).tolist()

    return centroid_neighbour_cell_idxs


def get_distance_stats_from_centroid(
        adata: AnnData,
        cluster_key: str,
        centroid_idx: int
) -> pd.DataFrame:
    """
    Calculate mean and standard deviation of distances from a centroid cell, grouped by cluster label.

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        centroid_idx (int): The index of the cell closest to the centroid.

    Returns:
        pd.DataFrame: DataFrame indexed by cluster labels with columns `['mean', 'std']`.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs. Please run run_leiden first.")

    coords = adata.obsm["spatial"]

    centroid = adata.obsm["spatial"][centroid_idx]

    distances = np.linalg.norm(coords - centroid, axis=1)

    labels = adata.obs[cluster_key].values

    df = pd.DataFrame({"label": labels, "distance": distances})

    stats_df = df.groupby("label", observed=False)["distance"].agg(["mean", "std"]).sort_index()

    # Edge case: cluster has only 1 cell
    stats_df["std"] = stats_df["std"].fillna(0.0)

    return stats_df


def get_distance_stats_by_cluster(
        adata: AnnData,
        cluster_key: str
) -> pd.DataFrame:
    """
    Calculate mean and standard deviation of neighbour distances, grouped by interacting cluster pairs.

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.

    Returns:
        pd.DataFrame: DataFrame indexed by interaction pairs (e.g., 'Cluster A - Cluster B') with columns `['mean', 'std']`.
    """
    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs. Please run run_leiden first.")

    # Extract unique undirected edges
    adj_upper = triu(adata.obsp["spatial_connectivities"], k=0).tocoo()

    u_cells = adj_upper.row

    v_cells = adj_upper.col

    if len(u_cells) == 0:
        return pd.DataFrame(columns=["mean", "std", "count"])

    # Extract distances
    coords = adata.obsm["spatial"]

    diffs = coords[u_cells] - coords[v_cells]

    dists = np.sqrt(np.sum(diffs ** 2, axis=1))

    # Set interaction labels
    cats = pd.Categorical(adata.obs[cluster_key])

    categories = np.asarray(cats.categories, dtype=str)

    codes = np.asarray(cats.codes, dtype=np.int64)

    u_codes = codes[u_cells]

    v_codes = codes[v_cells]

    # Set order
    c1_idx = np.minimum(u_codes, v_codes)

    c2_idx = np.maximum(u_codes, v_codes)

    interaction_pairs = np.char.add(
        np.char.add(categories[c1_idx], " - "),
        categories[c2_idx]
    )

    # Aggregate statistics
    df = pd.DataFrame({"interaction": interaction_pairs, "distance": dists})

    stats_df = (
        df.groupby("interaction", observed=False)["distance"]
        .agg(["mean", "std", "count"])
        .sort_index()
    )

    stats_df["std"] = stats_df["std"].fillna(0.0)

    return stats_df


def get_interacting_pairs(
        adata: AnnData,
        cluster_key: str,
        type_i: Union[int, str],
        type_j: Union[int, str],
        feat_i: Optional[Union[int, str]] = None,
        feat_j: Optional[Union[int, str]] = None,
        thres_i: Optional[float] = None,
        thres_j: Optional[float] = None
) -> np.ndarray:
    """
    Identify cell indices of spatial interacting pairs of specific cell types, optionally filtered by expression.

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        type_i (Union[int, str]): First cell type of interest.
        type_j (Union[int, str]): Second cell type of interest.
        feat_i (Optional[Union[int, str]]): Column index or gene name for filtering type_i.
        feat_j (Optional[Union[int, str]]): Column index or gene name for filtering type_j.
        thres_i (Optional[float]): Expression threshold for feat_i.
        thres_j (Optional[float]): Expression threshold for feat_j.

    Returns:
        np.ndarray: An array of edge indices of spatially interacting cells.
    """
    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs. Please run run_leiden first.")

    # Extract unique undirected edges
    adj_upper = triu(adata.obsp["spatial_connectivities"], k=0).tocoo()

    u_cells = adj_upper.row

    v_cells = adj_upper.col

    labels = adata.obs[cluster_key].values

    mask_i = (labels == type_i)

    mask_j = (labels == type_j)

    # Cell-level expression gating
    apply_expr_filter = all(v is not None for v in [feat_i, feat_j, thres_i, thres_j])

    if apply_expr_filter:
        def _get_expr_mask(feature: Union[int, str], threshold: float) -> np.ndarray:
            if isinstance(feature, int):
                col = adata.X[:, feature]

                vals = col.toarray().flatten() if issparse(col) else np.asarray(col).flatten()

            elif feature in adata.obs:
                vals = adata.obs[feature].values

            elif feature in adata.var_names:
                vals = adata.obs_vector(feature)

            else:
                raise KeyError(f"Feature '{feature}' not found in adata.obs or adata.var_names.")

            return vals > threshold

        mask_i = mask_i & _get_expr_mask(feat_i, thres_i)

        mask_j = mask_j & _get_expr_mask(feat_j, thres_j)

    # Undirected edge matching
    pair_match_forward = mask_i[u_cells] & mask_j[v_cells]

    if type_i == type_j:
        # Homotypic interaction
        valid_edge_mask = pair_match_forward

    else:
        # Heterotypic interaction
        pair_match_reverse = mask_j[u_cells] & mask_i[v_cells]
        valid_edge_mask = pair_match_forward | pair_match_reverse

    selected_edges = np.column_stack((u_cells[valid_edge_mask], v_cells[valid_edge_mask]))

    return selected_edges


def get_densest_point(
        adata: AnnData,
        grid_resolution: int = 100
) -> Tuple[float, float]:
    """
    Identify coordinates of the highest density region.

    Args:
        adata (AnnData): Annotated data matrix.
        grid_resolution (int, optional): Grid density for KDE evaluation. Defaults to 100.

    Returns:
        Tuple[float, float]: Coordinates of the highest density region.
    """
    coords = adata.obsm["spatial"]

    # Perform KDE
    kde = gaussian_kde(coords.T)

    # Evaluate KDE on a grid
    x_min, y_min = np.min(coords, axis=0)

    x_max, y_max = np.max(coords, axis=0)

    x_grid = np.linspace(x_min, x_max, grid_resolution)

    y_grid = np.linspace(y_min, y_max, grid_resolution)

    xx, yy = np.meshgrid(x_grid, y_grid)

    grid_coords = np.vstack([xx.ravel(), yy.ravel()])

    densities = kde(grid_coords)

    # Extract exact coordinates of maximum density
    max_idx = np.argmax(densities)

    densest_point = float(grid_coords[0, max_idx]), float(grid_coords[1, max_idx])

    return densest_point


def get_densest_cell_idx(
        adata: AnnData,
        grid_resolution: int = 100
) -> int:
    """
    Identify the cell index nearest to the densest point.

    Args:
        adata (AnnData): Annotated data matrix.
        grid_resolution (int, optional): Grid density for KDE evaluation. Defaults to 100.

    Returns:
        int: The cell index nearest to the densest point.
    """
    # Calculate the densest point
    dense_x, dense_y = get_densest_point(adata, grid_resolution=grid_resolution)

    # Compute index near the densest point
    tree = cKDTree(adata.obsm["spatial"])

    _, densest_idx = tree.query([dense_x, dense_y])

    return int(densest_idx)


def get_hotspots_graph(
        adata: AnnData,
        target_feature: str
) -> np.ndarray:
    """
    Detects spatial hotspots using the Getis-Ord Gi* statistic.

    Args:
        adata (AnnData): Annotated data matrix.
        target_feature (str): Column name of interest in adata.obs.

    Returns:
        np.ndarray: Binary array (1 for hot spot, 0 otherwise) at 95% confidence.
    """
    # Detect hot spots by comparing Gi* to z at 95% confidence
    gi_star_arr = _calculate_gi_star_graph(adata, target_feature)

    # Z-score critical value for a 95% confidence level
    z_critical = norm.ppf(0.975)

    return (gi_star_arr >= z_critical).astype(int)


def _calculate_gi_star_graph(
        adata: AnnData,
        target_feature: str
) -> np.ndarray:
    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    if target_feature in adata.obs.columns:
        vals = np.asarray(adata.obs[target_feature].values, dtype=np.float64)

    elif target_feature in adata.var_names:
        x_sub = adata[:, target_feature].X

        vals = x_sub.toarray().ravel() if issparse(x_sub) else np.asarray(x_sub).ravel()

        vals = vals.astype(np.float64)

    else:
        raise KeyError(f"'{target_feature}' not found in adata.obs or adata.var_names.")

    n_cells = adata.n_obs

    if n_cells < 2:
        return np.zeros(n_cells, dtype=np.float64)

    adj = adata.obsp["spatial_connectivities"]

    # Binarize existing connections and add diagonal 1s
    adj_binary = adj.copy().astype(bool).astype(np.float64)

    adj_with_self = (adj_binary + eye(n_cells, format="csr", dtype=np.float64)).tocsr()

    # 1.0 on entries in case an explicit self-loop already existed
    adj_with_self.data.fill(1.0)

    # Graph aggregations
    window_sum = adj_with_self.dot(vals)

    weight_arr = np.asarray(adj_with_self.sum(axis=1)).ravel()

    # Global statistics
    global_mean = np.mean(vals)

    global_std = np.std(vals)

    if global_std == 0.0:
        return np.zeros(n_cells, dtype=np.float64)

    # Gi* denominator
    var_factor = (n_cells * weight_arr - weight_arr ** 2) / (n_cells - 1)

    # Clip negative values resulting from float precision
    var_factor = np.maximum(var_factor, 0.0)

    denominator = global_std * np.sqrt(var_factor)

    # Compute z-scores with divide-by-zero guards
    with np.errstate(divide="ignore", invalid="ignore"):
        gi_star_arr = (window_sum - global_mean * weight_arr) / denominator

        gi_star_arr = np.nan_to_num(gi_star_arr, nan=0.0, posinf=0.0, neginf=0.0)

    return gi_star_arr


def get_hotspots_matrix(
        spot_mtx: np.ndarray,
        window_size: int = 3,
        weight_mtx: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Detects spatial hotspots for grid data using the Getis-Ord Gi* statistic.

    Args:
        spot_mtx (np.ndarray): 2D array of spatial observations.
        window_size (int): Size of the interaction window. Defaults to 3.
        weight_mtx (Optional[np.ndarray]): Custom weights. Defaults to a matrix of ones.

    Returns:
        np.ndarray: Binary array (1 for hot spot, 0 otherwise) at 95% confidence.
    """
    # Detect hot spots by comparing Gi* to z at 95% confidence
    gi_star_mtx = _calculate_gi_star_matrix(spot_mtx, window_size, weight_mtx)

    # Z-score critical value for a 95% confidence level
    z_critical = norm.ppf(0.975)

    return (gi_star_mtx >= z_critical).astype(int)


def _calculate_gi_star_matrix(
        col_spot_mtx: np.ndarray,
        window_size: int = 3,
        weight_mtx: Optional[np.ndarray] = None
) -> np.ndarray:
    # Default to unit weight matrix
    if weight_mtx is None:
        weight_mtx = np.ones((window_size, window_size), dtype=np.float64)

    # Calculate parameters
    n = col_spot_mtx.size

    global_mean = np.mean(col_spot_mtx)

    global_std = np.std(col_spot_mtx)

    # 2D Convolution with border-aware effective weight sums (avoids zero-padding bias)
    ones_mask = np.ones_like(col_spot_mtx, dtype=np.float64)
    window_sum = convolve2d(col_spot_mtx, weight_mtx, mode='same', boundary='fill', fillvalue=0)
    weight_sum = convolve2d(ones_mask, weight_mtx, mode='same', boundary='fill', fillvalue=0)
    weight_sq_sum = convolve2d(ones_mask, weight_mtx ** 2, mode='same', boundary='fill', fillvalue=0)

    # Gi* Calculation
    var_factor = np.maximum((n * weight_sq_sum - weight_sum ** 2) / max(n - 1, 1), 0.0)
    denominator = global_std * np.sqrt(var_factor)

    # Suppress divide-by-zero warnings for empty/constant matrices
    with np.errstate(divide='ignore', invalid='ignore'):
        gi_star_mtx = (window_sum - global_mean * weight_sum) / denominator

        gi_star_mtx = np.nan_to_num(gi_star_mtx, nan=0.0, posinf=0.0, neginf=0.0)

    return gi_star_mtx


def get_ligand_receptor_accessibility(
        adata: AnnData,
        cluster_key: str,
        type_r: str,
        type_l: str,
        feat_r: Union[int, str],
        feat_l: Union[int, str],
        thres_r: float,
        thres_l: float,
        radius: float = 30.0,
        decay_sigma: float = 10.0,
        image_id_key: Optional[str] = "image_id"
) -> np.ndarray:
    """
    Calculates ligand-receptor accessibility based on the 2SFCA method.

    Step 1 computes each receptor cell's ratio of receptor expression to the
    distance-weighted surrounding ligand supply. Step 2 sums those ratios back
    onto each ligand cell using the same Gaussian distance weights.

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        type_r (str): Receptor cell type.
        type_l (str): Ligand cell type.
        feat_r (Union[int, str]): Column index or gene name for the receptor.
        feat_l (Union[int, str]): Column index or gene name for the ligand.
        thres_r (float): Expression threshold for feat_r.
        thres_l (float): Expression threshold for feat_l.
        radius (float, optional): Catchment area radius. Defaults to 30.0.
        decay_sigma (float, optional): Gaussian decay standard deviation (> 0). Defaults to 10.0.
        image_id_key (Optional[str], optional): Column in `adata.obs` identifying separate images/FOVs so overlapping coordinates are not mixed. Defaults to "image_id".

    Returns:
        np.ndarray: Array of accessibility scores for ligand cells matching the length of adata.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs. Please run run_leiden first.")

    if decay_sigma <= 0:
        raise ValueError("decay_sigma must be positive.")

    if isinstance(feat_r, (int, np.integer)):
        feat_r = adata.var_names[int(feat_r)]

    if isinstance(feat_l, (int, np.integer)):
        feat_l = adata.var_names[int(feat_l)]

    exp_i = adata.obs_vector(feat_r)
    exp_j = adata.obs_vector(feat_l)
    labels = adata.obs[cluster_key].values
    spatial = adata.obsm["spatial"]

    ligand_accessibility = np.zeros(len(adata), dtype=np.float64)

    def _compute_group(group_idx: np.ndarray) -> None:
        g_labels = labels[group_idx]
        g_exp_i = exp_i[group_idx]
        g_exp_j = exp_j[group_idx]
        g_spatial = spatial[group_idx]

        local_r = np.where((g_labels == type_r) & (g_exp_i > thres_r))[0]
        local_l = np.where((g_labels == type_l) & (g_exp_j > thres_l))[0]

        if len(local_r) == 0 or len(local_l) == 0:
            return

        receptor_exp = g_exp_i[local_r]
        receptor_loc = g_spatial[local_r]
        ligand_exp = g_exp_j[local_l]
        ligand_loc = g_spatial[local_l]

        # Weighted matrix based on Gaussian Decay on distance matrix (receptors x ligands)
        tree_r = cKDTree(receptor_loc)
        tree_l = cKDTree(ligand_loc)

        dist_mat = tree_r.sparse_distance_matrix(tree_l, max_distance=radius, output_type='coo_matrix')
        w_data = np.exp(-(dist_mat.data ** 2) / (2 * decay_sigma ** 2))
        w_mtx = csr_matrix((w_data, (dist_mat.row, dist_mat.col)), shape=(len(local_r), len(local_l)))

        # Step 1: Receptor expression relative to surrounding distance-weighted ligand supply
        weighted_ligand_supply = w_mtx.dot(ligand_exp)

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = receptor_exp / weighted_ligand_supply
            ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)

        # Step 2: Aggregate accessibility scores onto ligand cells
        accessibility_scores = w_mtx.T.dot(ratio)
        ligand_accessibility[group_idx[local_l]] = accessibility_scores

    if image_id_key is not None and image_id_key in adata.obs:
        for img_id in pd.unique(adata.obs[image_id_key]):
            group_idx = np.flatnonzero(adata.obs[image_id_key].values == img_id)
            if len(group_idx) > 0:
                _compute_group(group_idx)
    else:
        _compute_group(np.arange(len(adata)))

    return ligand_accessibility


def ripley_l(
        adata: AnnData,
        cluster_key: str,
        type_qry: str,
        max_distance: float = 125,
        n_steps: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate homogeneous Ripley's L(r) - r with rectangular translation edge correction.

    Values > 0 indicate clustering, ~0 indicates spatial randomness, and < 0 indicates dispersion.

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        type_qry (str): Query cell type.
        max_distance (float, optional): Maximum spatial distance to evaluate. Defaults to 125.
        n_steps (int, optional): Number of radii steps to evaluate from 0 to max_distance. Defaults to 50.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - radii (np.ndarray): Evaluated radii.
            - l_ordered (np.ndarray): Ripley's L(r) - r at each radius.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs. Please run run_leiden first.")

    if type_qry not in pd.unique(adata.obs[cluster_key]):
        raise KeyError(f"'{type_qry}' not found.")

    spatial = adata[adata.obs[cluster_key] == type_qry].obsm["spatial"]
    n_pts = len(spatial)
    if n_pts < 2:
        raise ValueError(f"At least 2 cells of type '{type_qry}' are required for Ripley's L.")

    spatial_all = adata.obsm["spatial"]
    xmin, ymin = np.min(spatial_all, axis=0)
    xmax, ymax = np.max(spatial_all, axis=0)
    X_len = xmax - xmin
    Y_len = ymax - ymin
    window_area = X_len * Y_len

    tree = cKDTree(spatial)
    radii = np.linspace(max_distance / n_steps, max_distance, n_steps)

    # Single query for all unique undirected pairs (i < j) within max_distance
    pairs = tree.query_pairs(r=max_distance, output_type="ndarray")
    if len(pairs) == 0:
        return radii, -radii

    i_idx = pairs[:, 0]
    j_idx = pairs[:, 1]
    dx = np.abs(spatial[i_idx, 0] - spatial[j_idx, 0])
    dy = np.abs(spatial[i_idx, 1] - spatial[j_idx, 1])
    distances = np.hypot(dx, dy)

    overlap_area = np.maximum((X_len - dx) * (Y_len - dy), 1e-10)
    # Factor of 2 accounts for both ordered pairs (i, j) and (j, i)
    norm_factor = (window_area * window_area) / (n_pts * (n_pts - 1))
    pair_weights = 2.0 * norm_factor / overlap_area

    order = np.argsort(distances)
    sorted_dists = distances[order]
    cum_weights = np.cumsum(pair_weights[order])

    cutoffs = np.searchsorted(sorted_dists, radii, side="right")
    k_vals = np.where(cutoffs > 0, cum_weights[np.maximum(cutoffs - 1, 0)], 0.0)
    l_ordered = np.sqrt(k_vals / np.pi) - radii

    return radii, l_ordered


def _compute_single_radius_univariate(
        r: float,
        spatial: np.ndarray,
        tree: cKDTree,
        lambda_pts: np.ndarray,
        X_len: float,
        Y_len: float,
) -> tuple[float, float]:
    # Force workers=1 to prevent PyTorch/SciPy thread contention inside the ProcessPool
    ind_list = tree.query_ball_point(spatial, r=r, workers=1)

    counts = np.fromiter(map(len, ind_list), dtype=int)

    if counts.sum() == 0:
        return r, -r

    # Flatten the list of lists
    neighbors_flat = np.fromiter(itertools.chain.from_iterable(ind_list), dtype=int)

    origins_flat = np.repeat(np.arange(len(spatial)), counts)

    # Remove self-matches
    mask = neighbors_flat != origins_flat

    valid_neighbors = neighbors_flat[mask]

    valid_origins = origins_flat[mask]

    if valid_neighbors.size == 0:
        return r, -r

    # Intensity Weights (requires both origin and target densities for univariate)
    intensity_weights = 1.0 / (lambda_pts[valid_origins] * lambda_pts[valid_neighbors])

    # Edge Correction Weights
    dx = np.abs(spatial[valid_origins, 0] - spatial[valid_neighbors, 0])
    dy = np.abs(spatial[valid_origins, 1] - spatial[valid_neighbors, 1])

    # Protect against potential division by zero
    overlap_area = np.maximum((X_len - dx) * (Y_len - dy), 1e-10)

    edge_weights = 1 / overlap_area

    # Combine weights and sum
    k_r = np.sum(intensity_weights * edge_weights)

    l_r = np.sqrt(k_r / np.pi) - r

    return r, l_r


def ripley_cross_l(
        adata: AnnData,
        cluster_key: str,
        type_ref: str,
        type_qry: str,
        max_distance: float = 125,
        n_steps: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate homogeneous Ripley's cross-L(r) - r with rectangular translation edge correction.

    Values > 0 indicate attraction/co-localization, ~0 indicates spatial independence,
    and < 0 indicates segregation/repulsion.

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        type_ref (str): Reference cell type.
        type_qry (str): Query cell type.
        max_distance (float, optional): Maximum spatial distance to evaluate. Defaults to 125.
        n_steps (int, optional): Number of radii steps to evaluate from 0 to max_distance. Defaults to 50.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - radii (np.ndarray): Evaluated radii.
            - l_cross (np.ndarray): Ripley's cross-L(r) - r at each radius.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs. Please run run_leiden first.")

    spatial_ref = adata[adata.obs[cluster_key] == type_ref].obsm["spatial"]
    spatial_qry = adata[adata.obs[cluster_key] == type_qry].obsm["spatial"]
    n_ref = len(spatial_ref)
    n_qry = len(spatial_qry)

    if n_ref == 0 or n_qry == 0 or (type_ref == type_qry and n_ref < 2):
        raise ValueError("Need at least 1 reference and 1 query cell (or 2 cells if type_ref == type_qry).")

    spatial_all = adata.obsm["spatial"]
    xmin, ymin = np.min(spatial_all, axis=0)
    xmax, ymax = np.max(spatial_all, axis=0)
    X_len = xmax - xmin
    Y_len = ymax - ymin
    window_area = X_len * Y_len

    tree_qry = cKDTree(spatial_qry)
    radii = np.linspace(max_distance / n_steps, max_distance, n_steps)

    ind_list_max = tree_qry.query_ball_point(spatial_ref, r=max_distance)
    counts = np.fromiter(map(len, ind_list_max), dtype=int)
    if counts.sum() == 0:
        return radii, -radii

    neighbors_flat = np.fromiter(itertools.chain.from_iterable(ind_list_max), dtype=int)
    origins_flat = np.repeat(np.arange(n_ref), counts)

    if type_ref == type_qry:
        non_self = neighbors_flat != origins_flat
        neighbors_flat = neighbors_flat[non_self]
        origins_flat = origins_flat[non_self]
        if neighbors_flat.size == 0:
            return radii, -radii
        denom = n_ref * (n_ref - 1)
    else:
        denom = n_ref * n_qry

    dx = np.abs(spatial_ref[origins_flat, 0] - spatial_qry[neighbors_flat, 0])
    dy = np.abs(spatial_ref[origins_flat, 1] - spatial_qry[neighbors_flat, 1])
    distances = np.hypot(dx, dy)

    overlap_area = np.maximum((X_len - dx) * (Y_len - dy), 1e-10)
    pair_weights = (window_area * window_area) / (denom * overlap_area)

    order = np.argsort(distances)
    sorted_dists = distances[order]
    cum_weights = np.cumsum(pair_weights[order])

    cutoffs = np.searchsorted(sorted_dists, radii, side="right")
    k_cross = np.where(cutoffs > 0, cum_weights[np.maximum(cutoffs - 1, 0)], 0.0)
    l_cross = np.sqrt(k_cross / np.pi) - radii

    return radii, l_cross


def _compute_single_radius_cross(
        r: float,
        spatial_ref: np.ndarray,
        spatial_qry: np.ndarray,
        ind_list_max: list,
        lambda_qry: np.ndarray,
        X_len: float,
        Y_len: float,
        exclude_self: bool = False,
) -> tuple[float, float]:
    counts = np.fromiter(map(len, ind_list_max), dtype=int)

    if counts.sum() == 0:
        return r, -r

    # Flatten the list of lists
    neighbors_flat = np.fromiter(itertools.chain.from_iterable(ind_list_max), dtype=int)

    origins_flat = np.repeat(np.arange(len(spatial_ref)), counts)

    # Edge Correction Weights
    dx = np.abs(spatial_ref[origins_flat, 0] - spatial_qry[neighbors_flat, 0])

    dy = np.abs(spatial_ref[origins_flat, 1] - spatial_qry[neighbors_flat, 1])

    distances = np.hypot(dx, dy)
    valid_mask = distances <= r
    if exclude_self:
        valid_mask &= (neighbors_flat != origins_flat)

    if not np.any(valid_mask):
        return r, -r

    neighbors_valid = neighbors_flat[valid_mask]
    dx_valid = dx[valid_mask]
    dy_valid = dy[valid_mask]

    # Intensity Weights (using filtered neighbors)
    intensity_weights = 1.0 / lambda_qry[neighbors_valid]

    # Protect against potential division by zero
    overlap_area = np.maximum((X_len - dx_valid) * (Y_len - dy_valid), 1e-10)

    edge_weights = (X_len * Y_len) / overlap_area

    # Combine weights and sum
    s = np.sum(intensity_weights * edge_weights)

    # Calculate final L-cross metric
    norm = len(spatial_ref)

    k_cross_r = s / norm

    l_cross_r = np.sqrt(k_cross_r / np.pi) - r

    return r, l_cross_r


def morans_i(adata,
             n_perms=100,
             random_state=0
) -> pd.DataFrame:
    """
    Calculate Moran's I for spatial autocorrelation.

    Args:
        adata (anndata.AnnData): Annotated data matrix.
        n_perms (int, optional): Number of random permutations. Defaults to 100.
        random_state (int, optional): Random state. Defaults to 0.

    Returns:
        pd.DataFrame: Moran's I for spatial autocorrelation.

    """
    # Extract dense expression matrix and mean-center
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    Z = X - np.mean(X, axis=0)

    w_mtx = adata.obsp["spatial_connectivities"].copy()

    # Remove self-loops (diagonal) and eliminate empty entries
    w_mtx.setdiag(0)

    w_mtx.eliminate_zeros()

    # Row normalization using sparse array multiplication
    row_sums = np.array(w_mtx.sum(axis=1)).flatten()

    # Prevent division by zero for completely isolated cells
    row_sums[row_sums == 0] = 1.0

    inv_row_sums = 1.0 / row_sums

    w_mtx = w_mtx.multiply(inv_row_sums[:, np.newaxis]).tocsr()

    w_sum = w_mtx.sum()

    N = Z.shape[0]

    # Denominator: Variance of each variable
    z_var = np.sum(Z ** 2, axis=0)

    # Numerator: Spatial cross-product (diagonal of Z^T @ W @ Z)
    wz = w_mtx @ Z

    num = np.sum(Z * wz, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        I = (N / w_sum) * (num / z_var)
        I = np.nan_to_num(I, nan=0.0, posinf=0.0, neginf=0.0)

    # Permutations
    rng = np.random.default_rng(random_state)

    p_counts = np.zeros(Z.shape[1])

    for _ in range(n_perms):
        # Permute spatial rows to generate the null distribution
        Z_perm = rng.permutation(Z, axis=0)

        wz_perm = w_mtx @ Z_perm

        num_perm = np.sum(Z_perm * wz_perm, axis=0)

        with np.errstate(divide="ignore", invalid="ignore"):
            I_perm = (N / w_sum) * (num_perm / z_var)
            I_perm = np.nan_to_num(I_perm, nan=0.0, posinf=0.0, neginf=0.0)

        p_counts += (np.abs(I_perm) >= np.abs(I))

    p_vals = (p_counts + 1) / (n_perms + 1)

    df = pd.DataFrame({"var": adata.var_names, "morans_I": I, "p_value": p_vals})

    return df


def lees_l(adata,
           n_perms=100,
           random_state=0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate Lee's L for cross cell type spatial autocorrelation.

    Args:
        adata (anndata.AnnData): Annotated data matrix.
        n_perms (int, optional): Number of random permutations. Defaults to 100.
        random_state (int, optional): Random state. Defaults to 0.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Lee's L for spatial autocorrelation.
    """
    # Extract dense expression matrix and mean-center
    X = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X

    Z = X - np.mean(X, axis=0)

    w_mtx = adata.obsp["spatial_connectivities"].copy()

    # Remove self-loops (diagonal) and eliminate empty entries
    w_mtx.setdiag(0)

    w_mtx.eliminate_zeros()

    # Row normalization using sparse array multiplication
    row_sums = np.array(w_mtx.sum(axis=1)).flatten()

    # Prevent division by zero for completely isolated cells
    row_sums[row_sums == 0] = 1.0

    inv_row_sums = 1.0 / row_sums

    w_mtx = w_mtx.multiply(inv_row_sums[:, np.newaxis]).tocsr()

    # Row-standardized Lee's L (Lee 2001): (N / sum_i (sum_j w_ij)^2) * (WZ)^T (WZ) / (||Z_i|| ||Z_j||)
    N = Z.shape[0]
    row_sums_norm = np.asarray(w_mtx.sum(axis=1)).ravel()
    s0 = np.sum(row_sums_norm ** 2)
    z_norms = np.sqrt(np.sum(Z ** 2, axis=0))
    norm_outer = np.outer(z_norms, z_norms)

    wz = w_mtx @ Z
    with np.errstate(divide="ignore", invalid="ignore"):
        L = (N / s0) * ((wz.T @ wz) / norm_outer)
        L = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)

    # Permutations (symmetric permutation of spatial rows; two-tailed Phipson-Smyth p-values
    # because the null expectation of Lee's L is non-zero when markers are globally correlated)
    rng = np.random.default_rng(random_state)

    count_gt = np.zeros_like(L)
    count_ls = np.zeros_like(L)

    for _ in range(n_perms):
        Z_perm = rng.permutation(Z, axis=0)

        wz_perm = w_mtx @ Z_perm

        with np.errstate(divide="ignore", invalid="ignore"):
            L_perm = (N / s0) * ((wz_perm.T @ wz_perm) / norm_outer)
            L_perm = np.nan_to_num(L_perm, nan=0.0, posinf=0.0, neginf=0.0)

        count_gt += (L_perm >= L)
        count_ls += (L_perm <= L)

    p_gt = (count_gt + 1) / (n_perms + 1)
    p_ls = (count_ls + 1) / (n_perms + 1)
    p_mtx = np.minimum(2.0 * np.minimum(p_gt, p_ls), 1.0)

    l_df = pd.DataFrame(L, index=adata.var_names, columns=adata.var_names)

    p_df = pd.DataFrame(p_mtx, index=adata.var_names, columns=adata.var_names)

    return l_df, p_df
