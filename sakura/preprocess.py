"""
Preprocessing and normalizing spatial feature matrices.

Functions:
    create_spatial_feature_adata_from_qupath()
    create_spatial_feature_adata()
    normalize()
    build_spatial_graph()

Copyright (c) 2026 Eric Lee
"""
import warnings
from typing import Union, Optional, Literal
from pathlib import Path
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.stats import zscore
from scipy.sparse import issparse, csr_matrix, diags, spmatrix, coo_matrix
from scipy.spatial import Delaunay
from sklearn.neighbors import radius_neighbors_graph, kneighbors_graph


def create_spatial_feature_adata_from_qupath(
        path_dir: Union[str, Path],
        is_sparse: bool = False
) -> AnnData:
    """
    Processes QuPath measurement outputs and returns an AnnData object.

    Args:
        path_dir (Union[str, Path]): Directory containing 'measurements.csv'.
        is_sparse: If True, treats the expression matrix as sparse.

    Returns:
        AnnData: An AnnData object formatted with:
            - `X`: Expression matrix (dense or sparse).
            - `obs`: DataFrame with 'area' and 'image_id'.
            - `var`: DataFrame with feature names.
            - `obsm['spatial']`: Array of (X, Y) coordinates.
    """
    path_dir = Path(path_dir)

    file_path = path_dir / "measurements.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Could not find {file_path}")

    df = pd.read_csv(file_path)

    # Format
    var_names = [col for col in df.columns if "Cell" in col and "mean" in col]

    X = df[var_names].to_numpy()

    obs_df = df[["Image", "Cell: Area"]].copy()

    obs_df.columns = ["image_id", "area"]
    obs_df["image_id"] = pd.Categorical(obs_df["image_id"])

    var_df = pd.DataFrame(index=var_names)

    centroid_cols = [col for col in df.columns if "Centroid" in col]

    obsm_dict = {
        "spatial": df[centroid_cols[:2]].to_numpy()
    }

    if is_sparse:
        X = csr_matrix(X)

    adata = AnnData(
        X=X,
        obs=obs_df,
        var=var_df,
        obsm=obsm_dict
    )

    return adata


def create_spatial_feature_adata(
        path_dir: Union[str, Path],
        is_sparse: bool = False
) -> AnnData:
    """
    Processes segmented parquet file and returns an AnnData object.

    Args:
        path_dir (Union[str, Path]): Directory containing 'measurements.parquet'.
        is_sparse: If True, treats the expression matrix as sparse.

    Returns:
        AnnData: An AnnData object formatted with:
            - `X`: Expression matrix (dense or sparse).
            - `obs`: DataFrame with 'area' and 'image_id'.
            - `var`: DataFrame with feature names.
            - `obsm['spatial']`: Array of (X, Y) coordinates.
    """
    path_dir = Path(path_dir)

    file_path = path_dir / "measurements.parquet"

    if not file_path.exists():
        raise FileNotFoundError(f"Could not find {file_path}")

    df = pd.read_parquet(file_path)

    # Format
    var_names = [col for col in df.columns if "Cell" in col and "mean" in col]

    X = df[var_names].to_numpy()

    obs_df = df[["Image", "Cell: Area"]].copy()

    obs_df.columns = ["image_id", "area"]
    obs_df["image_id"] = pd.Categorical(obs_df["image_id"])

    var_df = pd.DataFrame(index=var_names)

    centroid_cols = [col for col in df.columns if "Centroid" in col]

    obsm_dict = {
        "spatial": df[centroid_cols[:2]].to_numpy()
    }

    if is_sparse:
        X = csr_matrix(X)

    adata = AnnData(
        X=X,
        obs=obs_df,
        var=var_df,
        obsm=obsm_dict
    )

    return adata


def normalize(
        adata: AnnData,
        method: str = "log",
        arcsinh_cofactor: float = 0.8,
        clip_percentile: float = 99.5,
        zero_center: bool = True,
        target_sum: float = 10000.0,
        cell_area_key: str = "area",
        nan_strategy: str = "zero",
        layer: Optional[str] = None,
        added_layer_name: Optional[str] = None
) -> None:
    """
    Normalizes dense (proteomics) and sparse CSR matrices (transcriptomics) in an AnnData object.

    Args:
        adata (AnnData): Annotated data matrix.
        method (str, optional): The normalization method to apply. One of 'arcsinh', 'log', 'clip', 'zscore', 'library_size', 'cell_area'. Defaults to "log".
        arcsinh_cofactor (float, optional): The cofactor used for the arcsinh transformation. Defaults to 0.8.
        clip_percentile (float, optional): The upper percentile threshold used for clipping expression values. Defaults to 99.5.
        zero_center (bool, optional): If True, mean-centers the data during z-scoring. Must be False for sparse matrices to preserve sparsity. Defaults to True.
        target_sum (float, optional): The target sum value to use for library size normalization. Defaults to 10000.
        cell_area_key (str, optional): The cell area key in adata.obs to use for cell area normalization. Defaults to 'area'.
        nan_strategy (str, optional): The strategy for handling NaN values. Valid options are 'zero' (replace with 0.0), 'mean' (replace with column mean), or 'raise' (throw an error). Defaults to "zero".
        layer (str, optional): The key in `adata.layers` to read the input data from. If None, reads from `adata.X`. Defaults to None.
        added_layer_name (str, optional): The key in `adata.layers` to save the normalized data to. If None, overwrites the source data (either `adata.X` or `adata.layers[layer]`). Defaults to None.

    Returns:
        None
    """
    valid_methods = ['arcsinh', 'log', 'clip', 'zscore', 'library_size', 'cell_area']

    if method not in valid_methods:
        raise ValueError(f"Method must be one of {valid_methods}")

    # Extracting layer
    target_matrix = adata.layers[layer].copy() if layer else adata.X.copy()

    # Float conversion for numerical processing
    if not np.issubdtype(target_matrix.dtype, np.floating):
        target_matrix = target_matrix.astype(np.float32)

    # Handling nans
    _handle_nans_matrix(target_matrix, strategy=nan_strategy)

    # Applying normalization
    target_matrix = _apply_normalization(
        matrix=target_matrix,
        method=method,
        arcsinh_cofactor=arcsinh_cofactor,
        clip_percentile=clip_percentile,
        zero_center=zero_center,
        target_sum=target_sum,
        cell_area=adata.obs[cell_area_key] if method == "cell_area" else None
    )

    # Storing layer
    if added_layer_name:
        adata.layers[added_layer_name] = target_matrix

    elif layer:
        adata.layers[layer] = target_matrix

    else:
        adata.X = target_matrix

    # Logging
    if "normalization_history" not in adata.uns:
        adata.uns["normalization_history"] = {}

    adata.uns["normalization_history"][method] = {
        "source": layer if layer else "X",
        "target": added_layer_name
        if added_layer_name
        else (layer if layer else "X"),
        "nan_strategy": nan_strategy,
    }


def _apply_normalization(
        matrix: Union[np.ndarray, spmatrix],
        method: str,
        arcsinh_cofactor: float,
        clip_percentile: float,
        zero_center: bool,
        target_sum: float = 10000.0,
        cell_area: np.ndarray = None
) -> Union[np.ndarray, spmatrix]:
    """
    Normalizes a dense or sparse matrix.
    """
    if issparse(matrix):
        if not isinstance(matrix, csr_matrix):
            matrix = matrix.tocsr()

        if method == "arcsinh":
            matrix.data = np.arcsinh(matrix.data / arcsinh_cofactor)

            return matrix

        elif method == "log":
            matrix.data = np.log1p(matrix.data)

            return matrix

        elif method == "zscore":
            if zero_center:
                raise ValueError(
                    "Cannot zero-center a sparse matrix without destroying sparsity. "
                    "Set zero_center=False to scale by standard deviation only."
                )

            means = np.asarray(matrix.mean(axis=0)).ravel()

            sq_means = np.asarray(matrix.power(2).mean(axis=0)).ravel()

            stds = np.sqrt(np.maximum(sq_means - means ** 2, 0.0))

            stds[stds == 0] = 1.0

            scaling_matrix = diags(1.0 / stds)

            return matrix.dot(scaling_matrix)

        elif method == "clip":
            warnings.warn(
                "Clipping a sparse matrix is computationally heavy. "
                "Converting to dense temporarily for threshold calculation."
            )

            dense_x = matrix.toarray()

            caps = np.percentile(dense_x, clip_percentile, axis=0)

            return csr_matrix(np.clip(dense_x, a_min=None, a_max=caps))

        elif method == "library_size":
            # Calculate total counts per cell (row sums)
            row_sums = np.asarray(matrix.sum(axis=1)).ravel()

            row_sums[row_sums == 0] = 1.0  # Prevent division by zero for empty cells

            # Left-multiply with a diagonal matrix
            scaling_matrix = diags(target_sum / row_sums)

            return scaling_matrix.dot(matrix)

        elif method == "cell_area":
            if cell_area is None:
                raise ValueError("Cell areas must be provided for cell area normalization.")

            areas = np.asarray(cell_area).flatten()

            areas[areas == 0] = 1.0  # Prevent division by zero

            # Left-multiply with a diagonal matrix
            scaling_matrix = diags(1.0 / areas)

            return scaling_matrix.dot(matrix)

        else:
            raise ValueError(f"Unknown normalization method for sparse matrix: {method}")

    else:
        if method == "arcsinh":
            return np.arcsinh(matrix / arcsinh_cofactor)

        elif method == "log":
            return np.log1p(matrix)

        elif method == "zscore":
            stds = np.std(matrix, axis=0)

            constant_cols = (stds == 0)

            matrix = zscore(matrix, axis=0)

            matrix[:, constant_cols] = 0.0

            return matrix

        elif method == "clip":
            caps = np.percentile(matrix, clip_percentile, axis=0)

            return np.clip(matrix, a_min=None, a_max=caps)

        elif method == "library_size":
            row_sums = matrix.sum(axis=1)

            row_sums[row_sums == 0] = 1.0

            return matrix * (target_sum / row_sums[:, np.newaxis])

        elif method == "cell_area":
            if cell_area is None:
                raise ValueError("Cell areas must be provided for cell area normalization.")

            areas = np.asarray(cell_area, dtype=np.float64).flatten()

            areas[areas == 0] = 1.0

            return matrix / areas[:, np.newaxis]

        else:
            raise ValueError(f"Unknown normalization method for dense matrix: {method}")


def _handle_nans_matrix(
        matrix: Union[np.ndarray, spmatrix],
        strategy: str
) -> None:
    """
    Detects and imputes NaNs in dense or sparse matrices in-place.
    """
    is_sparse = issparse(matrix)

    data_array = matrix.data if is_sparse else matrix

    if not np.isnan(data_array).any():
        return

    if strategy == "raise":
        raise ValueError("NaNs detected in expression matrix. Please impute or drop them.")

    elif strategy == "zero":
        np.nan_to_num(data_array, copy=False, nan=0.0)

    elif strategy == "mean":
        if is_sparse:
            warnings.warn(
                "Mean imputation on sparse matrices fills zeros and breaks sparsity. "
                "Falling back to 'zero' strategy."
            )

            np.nan_to_num(data_array, copy=False, nan=0.0)

        else:
            col_means = np.nanmean(matrix, axis=0)

            inds = np.where(np.isnan(matrix))

            matrix[inds] = np.take(col_means, inds[1])

    else:
        raise ValueError("nan_strategy must be 'zero', 'mean', or 'raise'")


def build_spatial_graph(
        adata: AnnData,
        strategy: Literal["threshold", "knn", "delaunay"] = "threshold",
        threshold: float = 30.0,
        k: int = 6,
        delaunay_max_dist: float = 20.0,
) -> None:
    """
    Computes a spatial neighbour graph using the coordinates in `adata.obsm['spatial']`
    and stores the adjacency matrix in `adata.obsp['spatial_connectivities']`.

    Args:
        adata (AnnData): Annotated data matrix.
        strategy (Literal["threshold", "knn", "delaunay"]): Method to construct the graph.
            - "threshold": Connects all cells within a physical radius (`threshold`).
            - "knn": Connects each cell to its `k` nearest neighbors.
            - "delaunay": Creates a contiguous tissue mesh via Delaunay triangulation.
        threshold (float, optional): Maximum distance radius. Used only if strategy="threshold".
        k (int, optional): Number of neighbors to find. Used only if strategy="knn".
        delaunay_max_dist (float, optional): Maximum edge distance to retain. Used only if strategy="delaunay".

    Returns:
        None
    """
    strategy = strategy.lower()

    coords = adata.obsm["spatial"]

    if strategy == "threshold":
        adj = _build_graph_thresholding(coords=coords, threshold=float(threshold))

        adata.uns["graph_strategy"] = f"threshold={float(threshold)}"

    elif strategy == "knn":
        adj = _build_graph_knn(coords=coords, k=k)

        adata.uns["graph_strategy"] = f"k={k}"

    elif strategy == "delaunay":
        adj = _build_graph_delaunay(coords=coords, delaunay_max_dist=delaunay_max_dist)

        adata.uns["graph_strategy"] = f"delaunay"

    else:
        raise ValueError("Strategy needs to be one of 'threshold', 'knn', 'delaunay'.")

    adata.obsp["spatial_connectivities"] = adj


def _build_graph_thresholding(
        coords: np.ndarray,
        threshold: float
) -> csr_matrix:
    """
    Constructs a spatial neighbour graph via thresholding.
    """
    # Empty or <2 arrays
    if coords is None:
        return csr_matrix((0, 0))
    if len(coords) < 2:
        return csr_matrix((len(coords), len(coords)))

    adj = radius_neighbors_graph(
        coords,
        radius=threshold,
        mode='connectivity',
        include_self=False,
        n_jobs=-1
    )

    return adj


def _build_graph_knn(
        coords: np.ndarray,
        k: int
) -> csr_matrix:
    """
    Constructs a spatial neighbour graph via KNN.
    """
    # Empty or <2 arrays
    if coords is None:
        return csr_matrix((0, 0))
    if len(coords) < 2:
        return csr_matrix((len(coords), len(coords)))

    actual_k = min(k, len(coords) - 1)

    adj = kneighbors_graph(
        coords,
        n_neighbors=actual_k,
        mode='connectivity',
        include_self=False,
        n_jobs=-1
    )

    # Force the graph to be symmetric (undirected) to reflect physical proximity
    adj = adj.maximum(adj.T)

    return adj


def _build_graph_delaunay(
        coords: np.ndarray,
        delaunay_max_dist: float = None
) -> csr_matrix:
    """
    Constructs a spatial neighbor graph via Delaunay triangulation.
    """
    # Empty or <3 arrays as required for triangulation
    if coords is None:
        return csr_matrix((0, 0))
    if len(coords) < 3:
        return csr_matrix((len(coords), len(coords)))

    coords = np.ascontiguousarray(coords, dtype=np.float64)

    tri = Delaunay(coords)

    # Vectorized edge extraction directly from the simplices array (N x 3)
    pointers = tri.simplices

    edges = np.vstack([
        pointers[:, [0, 1]],
        pointers[:, [1, 2]],
        pointers[:, [0, 2]]
    ])

    # Sort within each row to ensure (i, j) where i < j, then deduplicate via 1D int64 keys
    edges.sort(axis=1)
    n_pts = np.int64(len(coords))
    edge_keys = edges[:, 0].astype(np.int64) * n_pts + edges[:, 1].astype(np.int64)
    _, unique_idx = np.unique(edge_keys, return_index=True)
    unique_edges = edges[unique_idx]

    # Apply distance-based pruning to remove convex hull artifacts
    if delaunay_max_dist is not None:
        points_a = coords[unique_edges[:, 0]]

        points_b = coords[unique_edges[:, 1]]

        # Vectorized distance calculation of formed edges
        distances = np.linalg.norm(points_a - points_b, axis=1)

        unique_edges = unique_edges[distances <= delaunay_max_dist]

    # Convert edge list into symmetric sparse COO matrix
    data = np.ones(len(unique_edges))

    row = unique_edges[:, 0]

    col = unique_edges[:, 1]

    adj = coo_matrix((np.concatenate([data, data]),
                      (np.concatenate([row, col]),
                       np.concatenate([col, row]))), shape=(len(coords), len(coords)))

    adj = adj.tocsr()

    return adj
