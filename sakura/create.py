"""
Simulating a spatial dataset.

Functions:
    simulate_spatial_roi_adata()
    simulate_spatial_roi()
    simulate_spatial_counts_roi_adata()
    simulate_spatial_counts_roi()

Copyright (c) 2026 Eric Lee
"""
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

GLOBAL_CELL_INT_DIST = 3


def simulate_spatial_roi_adata(
        r_rois: int,
        i_cells: int,
        j_features: int,
        k_clusters: int,
        pixel_size: float,
        mixture_type: str,
        init_pos: Tuple[float, float] = (0.0, 0.0),
        seed: Optional[int] = None,
        potts_sweeps: int = 5,
        gamma: float = 1.5,
        resolve_overlaps: bool = True,
        overlap_iterations: int = 15,
        is_sparse: bool = False
) -> AnnData:
    """
    Generates a synthetic spatial dataset and returns an AnnData object.

    Calls `simulate_spatial_roi` and packages into a standard AnnData structure.

    Args:
        r_rois (int): Number of images (regions of interest; ROI) to generate.
        i_cells (int): Number of cells per ROI.
        j_features (int): Number of measured genes/proteins/features.
        k_clusters (int): Number of underlying cell clusters.
        pixel_size (float): Average pixel size to scale spatial distances.
        mixture_type (str): Interaction type; 'uni' (random) or 'bias' (homotypic).
        init_pos (Tuple[float, float], optional): Starting (X, Y) coordinates. Defaults to (0, 0).
        seed (int, optional): Random seed for reproducibility. Defaults to None.
        potts_sweeps (int, optional): Number of Gibbs sampling passes for the Potts model. Defaults to 5.
        gamma (float, optional): Coupling strength / inverse temperature parameter for Potts model. Defaults to 1.5.
        resolve_overlaps (bool, optional): Whether to apply force-directed relaxation to prevent overlapping cells. Defaults to True.
        overlap_iterations (int, optional): Maximum physics relaxation steps to resolve overlaps. Defaults to 15.
        is_sparse (bool, optional): If True, converts expression matrix `X` to a CSR sparse matrix. Defaults to False.

    Returns:
        AnnData: An AnnData object formatted with:
            - `X`: Expression matrix (dense or sparse).
            - `obs`: DataFrame with 'label', 'area', and 'image_id'.
            - `var`: DataFrame with feature names.
            - `obsm['spatial']`: Array of (X, Y) coordinates.
    """
    roi_dict = simulate_spatial_roi(
        r_rois=r_rois,
        i_cells=i_cells,
        j_features=j_features,
        k_clusters=k_clusters,
        pixel_size=pixel_size,
        mixture_type=mixture_type,
        init_pos=init_pos,
        seed=seed,
        potts_sweeps=potts_sweeps,
        gamma=gamma,
        resolve_overlaps=resolve_overlaps,
        overlap_iterations=overlap_iterations
    )

    # Format
    X = roi_dict["X"]
    if is_sparse:
        X = csr_matrix(roi_dict["X"])

    obs_df = pd.DataFrame({
        "image_id": roi_dict["image_id"],
        "area": roi_dict["area"],
        "label": pd.Categorical(roi_dict["label"]),
    }, index=[f"cell_{i}" for i in range(len(roi_dict["label"]))])

    var_df = pd.DataFrame(index=[f"Feature_{j + 1}" for j in range(j_features)])

    obsm_dict = {
        "spatial": roi_dict["spatial"]
    }

    adata = AnnData(
        X=X,
        obs=obs_df,
        var=var_df,
        obsm=obsm_dict
    )

    return adata


def simulate_spatial_counts_roi_adata(
        r_rois: int,
        i_cells: int,
        j_features: int,
        k_clusters: int,
        pixel_size: float,
        mixture_type: str,
        init_pos: Tuple[float, float] = (0.0, 0.0),
        seed: Optional[int] = None,
        potts_sweeps: int = 5,
        gamma: float = 1.5,
        resolve_overlaps: bool = True,
        overlap_iterations: int = 15,
        baseline_count: float = 1.5,
        marker_fold_change: float = 8.0,
        markers_per_cluster: Optional[int] = None,
        dispersion: float = 0.2,
        is_sparse: bool = True
) -> AnnData:
    """
    Generates a synthetic spatial transcriptomics (raw count) dataset and returns an AnnData object.

    Calls `simulate_spatial_counts_roi` and packages into a standard AnnData structure with
    non-negative integer counts (Negative Binomial / Poisson) suitable for downstream
    `normalize_total` + `log1p` workflows (e.g. CellTypist).

    Args:
        r_rois (int): Number of images (regions of interest; ROI) to generate.
        i_cells (int): Number of cells per ROI.
        j_features (int): Number of measured genes.
        k_clusters (int): Number of underlying cell clusters.
        pixel_size (float): Average pixel size to scale spatial distances.
        mixture_type (str): Interaction type; 'uni' (random) or 'bias' (homotypic).
        init_pos (Tuple[float, float], optional): Starting (X, Y) coordinates. Defaults to (0, 0).
        seed (int, optional): Random seed for reproducibility. Defaults to None.
        potts_sweeps (int, optional): Number of Gibbs sampling passes for the Potts model. Defaults to 5.
        gamma (float, optional): Coupling strength / inverse temperature parameter for Potts model. Defaults to 1.5.
        resolve_overlaps (bool, optional): Whether to apply force-directed relaxation to prevent overlapping cells. Defaults to True.
        overlap_iterations (int, optional): Maximum physics relaxation steps to resolve overlaps. Defaults to 15.
        baseline_count (float, optional): Baseline expected count per background gene. Defaults to 1.5.
        marker_fold_change (float, optional): Fold-change multiplier for cluster marker genes. Defaults to 8.0.
        markers_per_cluster (Optional[int], optional): Number of enriched marker genes assigned to each cluster.
            Defaults to `max(1, j_features // (2 * k_clusters))`.
        dispersion (float, optional): Negative Binomial dispersion parameter (Var = mu + dispersion * mu^2).
            Set to 0 for pure Poisson counts. Defaults to 0.2.
        is_sparse (bool, optional): If True, converts count matrix `X` to a CSR sparse matrix. Defaults to True.

    Returns:
        AnnData: An AnnData object formatted with:
            - `X`: Raw count matrix (CSR sparse or dense).
            - `obs`: DataFrame with 'image_id', 'area', and 'label'.
            - `var`: DataFrame with gene names ('Gene_1', ...).
            - `obsm['spatial']`: Array of (X, Y) coordinates.
    """
    roi_dict = simulate_spatial_counts_roi(
        r_rois=r_rois,
        i_cells=i_cells,
        j_features=j_features,
        k_clusters=k_clusters,
        pixel_size=pixel_size,
        mixture_type=mixture_type,
        init_pos=init_pos,
        seed=seed,
        potts_sweeps=potts_sweeps,
        gamma=gamma,
        resolve_overlaps=resolve_overlaps,
        overlap_iterations=overlap_iterations,
        baseline_count=baseline_count,
        marker_fold_change=marker_fold_change,
        markers_per_cluster=markers_per_cluster,
        dispersion=dispersion,
    )

    X = roi_dict["X"]
    if is_sparse:
        X = csr_matrix(X)

    obs_df = pd.DataFrame({
        "image_id": roi_dict["image_id"],
        "area": roi_dict["area"],
        "label": pd.Categorical(roi_dict["label"]),
    }, index=[f"cell_{i}" for i in range(len(roi_dict["label"]))])

    var_df = pd.DataFrame(index=[f"Gene_{j + 1}" for j in range(j_features)])

    obsm_dict = {
        "spatial": roi_dict["spatial"]
    }

    return AnnData(
        X=X,
        obs=obs_df,
        var=var_df,
        obsm=obsm_dict
    )


def simulate_spatial_roi(
        r_rois: int,
        i_cells: int,
        j_features: int,
        k_clusters: int,
        pixel_size: float,
        mixture_type: str,
        init_pos: Tuple[float, float] = (0.0, 0.0),
        seed: Optional[int] = None,
        potts_sweeps: int = 5,
        gamma: float = 1.5,
        resolve_overlaps: bool = True,
        overlap_iterations: int = 15
) -> Dict[str, np.ndarray]:
    """
    Generates a synthetic spatial proteomics (continuous) dataset and returns a dictionary.

    Simulates cell coordinates via a random walk,
    assigns clusters via a Potts model,
    and samples continuous expression profiles and cell sizes from Gaussians based on the assigned clusters.

    Args:
        r_rois (int): Number of images (regions of interest; ROI) to generate.
        i_cells (int): Number of cells per ROI.
        j_features (int): Number of measured genes/proteins/features.
        k_clusters (int): Number of underlying cell clusters.
        pixel_size (float): Average pixel size to scale spatial distances.
        mixture_type (str): Interaction type; 'uni' (random) or 'bias' (homotypic).
        init_pos (Tuple[float, float], optional): Starting (X, Y) coordinates. Defaults to (0, 0).
        seed (int, optional): Random seed for reproducibility. Defaults to None.
        potts_sweeps (int, optional): Number of Gibbs sampling passes for the Potts model. Defaults to 5.
        gamma (float, optional): Coupling strength / inverse temperature parameter for Potts model. Defaults to 1.5.
        resolve_overlaps (bool, optional): Whether to apply force-directed relaxation to prevent overlapping cells. Defaults to True.
        overlap_iterations (int, optional): Maximum physics relaxation steps to resolve overlaps. Defaults to 15.

    Returns:
        Dict[str, np.ndarray]: A dictionary containing concatenated arrays across all ROIs:
            - 'label': Cell cluster assignments (1D array).
            - 'area': Simulated cell areas (1D array).
            - 'X': Simulated continuous expression matrix (2D array, cells x features).
            - 'spatial': Simulated (X, Y) coordinates (2D array, cells x 2).
            - 'image_id': ROI identifier strings (1D array).
    """
    if seed is not None:
        np.random.seed(seed)

    # Initialize cluster-level continuous expression parameters
    mu = _sample_cluster_mean_expression(k_clusters, j_features, 0.0, 1.0)

    rois = _simulate_spatial_layout(
        r_rois=r_rois,
        i_cells=i_cells,
        k_clusters=k_clusters,
        pixel_size=pixel_size,
        mixture_type=mixture_type,
        init_pos=init_pos,
        potts_sweeps=potts_sweeps,
        gamma=gamma,
        resolve_overlaps=resolve_overlaps,
        overlap_iterations=overlap_iterations,
    )

    mapped_means = mu[rois["label"]]
    rois["X"] = stats.norm.rvs(loc=mapped_means, scale=0.1)

    return rois


def simulate_spatial_counts_roi(
        r_rois: int,
        i_cells: int,
        j_features: int,
        k_clusters: int,
        pixel_size: float,
        mixture_type: str,
        init_pos: Tuple[float, float] = (0.0, 0.0),
        seed: Optional[int] = None,
        potts_sweeps: int = 5,
        gamma: float = 1.5,
        resolve_overlaps: bool = True,
        overlap_iterations: int = 15,
        baseline_count: float = 1.5,
        marker_fold_change: float = 8.0,
        markers_per_cluster: Optional[int] = None,
        dispersion: float = 0.2,
) -> Dict[str, np.ndarray]:
    """
    Generates a synthetic spatial transcriptomics (raw count) dataset and returns a dictionary.

    Uses the same spatial random walk, Potts cluster assignment, and overlap relaxation as
    `simulate_spatial_roi`, but samples non-negative integer counts from a Negative Binomial
    (Gamma-Poisson mixture) or Poisson distribution with cluster-specific marker genes.

    Args:
        r_rois (int): Number of images (regions of interest; ROI) to generate.
        i_cells (int): Number of cells per ROI.
        j_features (int): Number of measured genes.
        k_clusters (int): Number of underlying cell clusters.
        pixel_size (float): Average pixel size to scale spatial distances.
        mixture_type (str): Interaction type; 'uni' (random) or 'bias' (homotypic).
        init_pos (Tuple[float, float], optional): Starting (X, Y) coordinates. Defaults to (0, 0).
        seed (int, optional): Random seed for reproducibility. Defaults to None.
        potts_sweeps (int, optional): Number of Gibbs sampling passes for the Potts model. Defaults to 5.
        gamma (float, optional): Coupling strength / inverse temperature parameter for Potts model. Defaults to 1.5.
        resolve_overlaps (bool, optional): Whether to apply force-directed relaxation to prevent overlapping cells. Defaults to True.
        overlap_iterations (int, optional): Maximum physics relaxation steps to resolve overlaps. Defaults to 15.
        baseline_count (float, optional): Baseline expected count per background gene. Defaults to 1.5.
        marker_fold_change (float, optional): Fold-change multiplier for cluster marker genes. Defaults to 8.0.
        markers_per_cluster (Optional[int], optional): Number of enriched marker genes assigned to each cluster.
            Defaults to `max(1, j_features // (2 * k_clusters))`.
        dispersion (float, optional): Negative Binomial dispersion parameter (Var = mu + dispersion * mu^2).
            Set to 0 for pure Poisson counts. Defaults to 0.2.

    Returns:
        Dict[str, np.ndarray]: A dictionary containing concatenated arrays across all ROIs:
            - 'label': Cell cluster assignments (1D array).
            - 'area': Simulated cell areas (1D array).
            - 'X': Simulated integer count matrix (2D array, cells x genes).
            - 'spatial': Simulated (X, Y) coordinates (2D array, cells x 2).
            - 'image_id': ROI identifier strings (1D array).
    """
    if baseline_count <= 0:
        raise ValueError("baseline_count must be positive.")
    if marker_fold_change <= 0:
        raise ValueError("marker_fold_change must be positive.")
    if dispersion < 0:
        raise ValueError("dispersion must be non-negative.")

    if seed is not None:
        np.random.seed(seed)

    rois = _simulate_spatial_layout(
        r_rois=r_rois,
        i_cells=i_cells,
        k_clusters=k_clusters,
        pixel_size=pixel_size,
        mixture_type=mixture_type,
        init_pos=init_pos,
        potts_sweeps=potts_sweeps,
        gamma=gamma,
        resolve_overlaps=resolve_overlaps,
        overlap_iterations=overlap_iterations,
    )

    cluster_means = _sample_cluster_count_means(
        k_clusters=k_clusters,
        j_features=j_features,
        baseline_count=baseline_count,
        marker_fold_change=marker_fold_change,
        markers_per_cluster=markers_per_cluster,
    )
    mapped_means = cluster_means[rois["label"]]

    if dispersion > 0:
        shape = 1.0 / dispersion
        scale = mapped_means * dispersion
        rates = np.random.gamma(shape=shape, scale=scale)
        rois["X"] = np.random.poisson(rates).astype(np.int32)
    else:
        rois["X"] = np.random.poisson(mapped_means).astype(np.int32)

    return rois


def _simulate_spatial_layout(
        r_rois: int,
        i_cells: int,
        k_clusters: int,
        pixel_size: float,
        mixture_type: str,
        init_pos: Tuple[float, float] = (0.0, 0.0),
        potts_sweeps: int = 5,
        gamma: float = 1.5,
        resolve_overlaps: bool = True,
        overlap_iterations: int = 15,
) -> Dict[str, np.ndarray]:
    """
    Shared spatial layout, Potts label, and cell area simulation across ROIs.
    """
    beta = _sample_cluster_interaction(k_clusters, mixture_type)

    cell_radii = _sample_cluster_cell_radii(k_clusters, pixel_size)

    total_cells = r_rois * i_cells
    rois = {
        "label": np.zeros(total_cells, dtype=int),
        "area": np.zeros(total_cells),
        "spatial": np.zeros((total_cells, 2)),
        "image_id": np.empty(total_cells, dtype=object)
    }

    for r in range(r_rois):
        start_idx = r * i_cells
        end_idx = start_idx + i_cells

        # Spatial Random Walk
        distances = stats.norm.rvs(loc=pixel_size * GLOBAL_CELL_INT_DIST, scale=0.5, size=i_cells)
        angles = stats.uniform.rvs(loc=0, scale=2 * np.pi, size=i_cells)
        dx = distances * np.cos(angles)
        dy = distances * np.sin(angles)
        spatial_x = np.cumsum(dx) + init_pos[0]
        spatial_y = np.cumsum(dy) + init_pos[1]
        coords = np.column_stack((spatial_x, spatial_y))

        # Potts model for labels
        labels = _sample_potts_labels(
            coords=coords,
            k_clusters=k_clusters,
            beta=beta,
            pixel_size=pixel_size,
            sweeps=potts_sweeps,
            gamma=gamma
        )
        rois["label"][start_idx:end_idx] = labels

        # Area sampling
        mapped_radii_means = cell_radii[labels]
        sampled_radii = np.maximum(0.1, stats.norm.rvs(loc=mapped_radii_means, scale=0.1))
        rois["area"][start_idx:end_idx] = np.pi * (sampled_radii ** 2)

        if resolve_overlaps:
            coords = _resolve_cell_overlaps(
                coords=coords,
                cell_radii=sampled_radii,
                iterations=overlap_iterations
            )

        rois["spatial"][start_idx:end_idx] = coords
        rois["image_id"][start_idx:end_idx] = f"roi_{r}"

    return rois


def _sample_cluster_count_means(
        k_clusters: int,
        j_features: int,
        baseline_count: float,
        marker_fold_change: float,
        markers_per_cluster: Optional[int] = None,
) -> np.ndarray:
    """
    Samples expected count matrix (k_clusters x j_features) with distinct marker genes per cluster.
    """
    gene_baseline = baseline_count * np.random.uniform(0.7, 1.3, size=j_features)
    means = np.tile(gene_baseline, (k_clusters, 1))

    if markers_per_cluster is None:
        markers_per_cluster = max(1, j_features // (2 * k_clusters))
    markers_per_cluster = min(markers_per_cluster, j_features)

    for k in range(k_clusters):
        start = (k * markers_per_cluster) % j_features
        idx = (start + np.arange(markers_per_cluster)) % j_features
        means[k, idx] *= marker_fold_change * np.random.uniform(0.7, 1.3, size=markers_per_cluster)

    return means


def _sample_cluster_mean_expression(
        k_clusters: int,
        j_features: int,
        mu_mean: float,
        mu_stdev: float
) -> np.ndarray:
    """
    Samples mean expression per cluster from N(mu_mean, mu_stdev).
    """
    return stats.norm.rvs(loc=mu_mean, scale=mu_stdev, size=(k_clusters, j_features))


def _sample_cluster_interaction(
        k_clusters: int,
        mixture_type: str
) -> np.ndarray:
    """
    Creates a normalized k x k beta transition matrix.
    """
    autonomous = stats.beta.rvs(a=1, b=1, size=k_clusters)

    non_autonomous = 1 - autonomous

    if mixture_type == "bias":
        beta = np.column_stack((autonomous, non_autonomous))

        swap_mask = beta[:, 0] < beta[:, 1]

        beta[swap_mask, 0], beta[swap_mask, 1] = beta[swap_mask, 1].copy(), beta[swap_mask, 0].copy()

    elif mixture_type == "uni":
        beta = np.column_stack((autonomous, non_autonomous))

    else:
        raise ValueError(f"Mixture type {mixture_type} is not supported.")

    beta_mtx = np.zeros((k_clusters, k_clusters))

    for i in range(k_clusters):
        for j in range(k_clusters):
            if i != j:
                beta_mtx[i, j] = beta[i, 1] * beta[j, 1]

            else:
                beta_mtx[i, j] = beta[i, 0] * beta[j, 0]

        # Normalize row
        beta_mtx[i] /= np.sum(beta_mtx[i])

    return beta_mtx


def _sample_cluster_cell_radii(
        k_clusters: int,
        pixel_size: float
) -> np.ndarray:
    """
    Samples baseline cell radii per cluster from N(pixel_size * 2, 1).
    """
    return stats.norm.rvs(loc=pixel_size * 2, scale=1.0, size=k_clusters)


def _sample_potts_labels(
        coords: np.ndarray,
        k_clusters: int,
        beta: np.ndarray,
        pixel_size: float,
        sweeps: int = 5,
        gamma: float = 1.5
) -> np.ndarray:
    r"""
    Constructs neighbor graph and updates labels based on neighbour labels via Potts model Gibbs sampler.

    For each cell $c$:
        1. Calculate its local energy $E(k)$ for choosing cluster $k$:
        $$E(k) = -\sum_{n \in \text{neighbors}(c)} \beta_{k, \text{label}(n)}$$

        2. Convert energy to probability via Softmax:
        $$P(\text{label}(c) = k) = \frac{\exp(E(k) / T)}{\sum_{j} \exp(E(j) / T)}$$

        3. Sample the new label from $P$.
    """
    i_cells = len(coords)

    tree = cKDTree(coords)

    # Radius search for neighbors
    radius = pixel_size * GLOBAL_CELL_INT_DIST

    neighbor_lists = tree.query_ball_point(coords, r=radius)

    # Initialize random labels
    labels = np.random.choice(k_clusters, size=i_cells)

    # Pre-clean neighbor list to remove self-index
    neighbors_clean = []

    for idx, nbrs in enumerate(neighbor_lists):
        neighbors_clean.append([n for n in nbrs if n != idx])

    # Gibbs Sampling
    for _ in range(sweeps):
        for idx in range(i_cells):
            nbrs = neighbors_clean[idx]

            if not nbrs:
                continue

            nbr_labels = labels[nbrs]

            # Sum interaction energies for clusters
            affinities = np.sum(beta[:, nbr_labels], axis=1)

            # Softmax with coupling constant gamma
            logits = gamma * affinities

            logits -= np.max(logits)  # Numerical stability

            probs = np.exp(logits)

            probs /= np.sum(probs)

            labels[idx] = np.random.choice(k_clusters, p=probs)

    return labels


def _resolve_cell_overlaps(
        coords: np.ndarray,
        cell_radii: np.ndarray,
        iterations: int = 15,
        repulsion_factor: float = 0.5
) -> np.ndarray:
    """
    Use an equal and opposite repulsive displacement vector to push overlapping cells apart.
    """
    coords = coords.copy()

    max_search_radius = float(np.max(cell_radii) * 2.0)

    for _ in range(iterations):
        tree = cKDTree(coords)

        # Choose pairs within twice the max radius
        pairs = tree.query_pairs(r=max_search_radius)

        if not pairs:
            break

        overlap_found = False

        for i, j in pairs:
            delta = coords[i] - coords[j]

            dist = float(np.linalg.norm(delta))

            min_dist = float(cell_radii[i] + cell_radii[j])

            if dist < min_dist:
                overlap_found = True

                # Normalized direction vector
                if dist < 1e-6:
                    # Random replusive direction if cells share the exact same point
                    angle = np.random.uniform(0, 2 * np.pi)

                    direction = np.array([np.cos(angle), np.sin(angle)])

                    dist = 1e-3

                else:
                    direction = delta / dist

                # Repulsion factor controls damping speed of the relaxation step
                overlap_depth = (min_dist - dist) * repulsion_factor

                displacement = direction * (overlap_depth / 2.0)

                coords[i] += displacement

                coords[j] -= displacement

        if not overlap_found:
            break

    return coords
