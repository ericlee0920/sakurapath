"""
Annotating cells.

Functions:
    update_labels()
    run_leiden()
    annotate_niches()
    refine_niches()
    transfer_labels()

Copyright (c) 2026 Eric Lee
"""
from typing import Union, List, Optional, Literal
import importlib
import inspect
import os
import numpy as np
import pandas as pd
from anndata import AnnData
import scanpy as sc
from scipy.sparse import issparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import radius_neighbors_graph
from scipy.cluster.hierarchy import linkage, fcluster


def update_labels(
        adata: AnnData,
        new_key: str,
        labels: Union[np.ndarray, list, pd.Series]
) -> None:
    """
    Updates or assigns a categorical label column in adata.obs.

    Args:
        adata (AnnData): Annotated data matrix.
        new_key (str, optional): Key added to `adata.obs` to store the results.
        labels (Union[np.ndarray, list, pd.Series]): The label data to assign.

    Returns:
        None
    """
    adata.obs[new_key] = pd.Categorical(labels)


def run_leiden(
        adata: AnnData,
        columns: List[str] = None,
        n_neighbors: int = 15,
        n_pcs: Optional[int] = None,
        resolution: float = 1.0,
        new_key: str = "leiden"
) -> None:
    """
    Performs Leiden clustering on a specific subset of features.

    Args:
        adata (AnnData): Annotated data matrix.
        columns (List[str]): List of `var_names` (genes/markers) to use for clustering. Defaults to None.
        n_neighbors (int, optional): Size of local graph neighborhood. Defaults to 15.
        n_pcs (Optional[int], optional): Number of PCs to use. Defaults to None.
        resolution (float, optional): Resolution of neighborhood. Defaults to 1.0.
        new_key (str, optional): Key added to `adata.obs` to store the results. Defaults to "leiden".

    Returns:
        None
    """
    if columns is None:
        temp_adata = adata.copy()
    else:
        temp_adata = adata[:, columns].copy()

    if n_pcs:
        sc.tl.pca(temp_adata, svd_solver='arpack')

    sc.pp.neighbors(temp_adata, n_neighbors=n_neighbors, n_pcs=n_pcs)

    sc.tl.leiden(temp_adata, resolution=resolution)

    adata.obs[new_key] = pd.Categorical(temp_adata.obs["leiden"].astype(int).to_numpy())


def annotate_niches(
        adata: AnnData,
        cluster_key: str,
        radius: float = 18.0,
        n_neighbors: int = 15,
        resolution: float = 1.0,
        new_key: str = 'niche_cluster',
        image_id_key: Optional[str] = "image_id",
) -> None:
    """
    Constructs cell niche clusters based on spatial neighborhood composition.
    Stores radius in uns["niche_strategy"]. Stores neighbourhood distributions in obsm['neighbourhood_distr'].

    Args:
        adata (AnnData): Annotated data matrix.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        radius (float, optional): Neighborhood radius. Defaults to 18.0.
        n_neighbors (int, optional): Size of local graph neighborhood. Defaults to 15.
        resolution (float, optional): Resolution of neighborhood. Defaults to 1.0.
        new_key (str, optional): Key added to `adata.obs` to store the results. Defaults to "niche_cluster".
        image_id_key (Optional[str], optional): Column in `adata.obs` identifying separate images/FOVs so neighbors are not mixed across images. Defaults to "image_id".

    Returns:
        None
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype("category")

    categories = labels.cat.categories
    codes = labels.cat.codes.to_numpy()
    valid_mask = codes >= 0

    one_hot = np.zeros((adata.n_obs, len(categories)), dtype=np.float32)
    one_hot[valid_mask, codes[valid_mask]] = 1.0

    # Calculate neighborhood cell type frequencies per image (avoid mixing overlapping FOV coords)
    if image_id_key is not None and image_id_key in adata.obs:
        neighbourhood_counts = np.zeros_like(one_hot)
        for img_id in pd.unique(adata.obs[image_id_key]):
            idx = np.flatnonzero(adata.obs[image_id_key].values == img_id)
            if len(idx) == 0:
                continue
            adj_sub = radius_neighbors_graph(adata.obsm["spatial"][idx],
                                             radius=radius,
                                             mode='connectivity',
                                             include_self=True,
                                             n_jobs=-1)
            neighbourhood_counts[idx] = adj_sub.dot(one_hot[idx])
    else:
        adj_mtx = radius_neighbors_graph(adata.obsm["spatial"],
                                         radius=radius,
                                         mode='connectivity',
                                         include_self=True,
                                         n_jobs=-1)
        neighbourhood_counts = adj_mtx.dot(one_hot)

    neighbourhood_distr = neighbourhood_counts / np.maximum(neighbourhood_counts.sum(axis=1, keepdims=True), 1)

    # Cluster neighborhood cell type frequencies for all cells
    temp_adata = AnnData(X=neighbourhood_distr)

    sc.pp.neighbors(temp_adata, n_neighbors=n_neighbors, use_rep='X')

    sc.tl.leiden(temp_adata, resolution=resolution)

    adata.obs[new_key] = pd.Categorical(temp_adata.obs["leiden"].astype(int).to_numpy())

    adata.uns["niche_strategy"] = f"r={radius}"

    adata.obsm['neighbourhood_distr'] = pd.DataFrame(neighbourhood_distr, index=adata.obs_names,
                                                     columns=categories)


def refine_niches(
        adata: AnnData,
        niche_key: str = 'niche_cluster',
        strategy: Literal["cluster", "classify"] = "cluster",
        target_cluster_num: int = 10,
        target_cluster_size: int = 500,
        n_estimators: int = 100,
        random_state: int = 42,
        new_key: str = 'niche_cluster_refined'
) -> None:
    """
    Refines cell niches clusters by merging smaller clusters into larger ones.

    Run `annotate_niches()` prior to running this function. Requires obsm['neighbourhood_distr'].

    Args:
        adata (AnnData): Annotated data matrix.
        niche_key (str): Column key in `adata.obs` defining niche cluster labels. Defaults to "niche_cluster".
        strategy (Literal["cluster", "classify"] = "cluster"): Method to refine niche clusters. Defaults to "cluster".
        target_cluster_num (int, optional): Number of clusters to merge for clustering. Defaults to 10.
        target_cluster_size (int, optional): Target size of clustered niches for classification. Defaults to 500.
        n_estimators (int, optional): Number of estimators for random forest classification. Defaults to 100.
        random_state (int, optional): Random state for random forest classification. Defaults to 42.
        new_key (str, optional): Key added to `adata.obs` to store the results. Defaults to "niche_cluster_refined".

    Returns:
        None
    """
    if niche_key not in adata.obs:
        raise KeyError(f"'{niche_key}' not found in adata.obs.")

    n_distr = adata.obsm["neighbourhood_distr"]

    labels = adata.obs[niche_key].copy()

    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    if strategy == "cluster":
        means = []

        for cat in labels.cat.categories:
            mask = (labels == cat).values
            cat_mean = np.mean(n_distr[mask], axis=0)
            means.append(cat_mean)

        cluster_df = pd.DataFrame(np.array(means), columns=n_distr.columns, index=labels.cat.categories)

        Z = linkage(cluster_df, method='ward', metric='euclidean')

        new_labels = fcluster(Z, t=target_cluster_num, criterion='maxclust')

        mapping_dict = dict(zip(cluster_df.index, new_labels))

        mapped_values = labels.astype(object).map(mapping_dict)

        adata.obs[new_key] = pd.Categorical(mapped_values)


    elif strategy == "classify":
        new_labels = labels.to_numpy().copy()

        unique_clusters, counts = np.unique(new_labels, return_counts=True)

        large_clusters = set(unique_clusters[counts >= target_cluster_size])

        if len(large_clusters) > 0 and len(large_clusters) < len(unique_clusters):
            train_mask = np.isin(new_labels, list(large_clusters))

            predict_mask = ~train_mask

            rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)

            rf.fit(n_distr[train_mask], new_labels[train_mask])

            # Overwrite small cluster labels
            new_labels[predict_mask] = rf.predict(n_distr[predict_mask])

        elif len(large_clusters) == 0:
            print(f"Warning: No clusters met the size threshold of {target_cluster_size}.")

        adata.obs[new_key] = pd.Categorical(new_labels)

    else:
        raise ValueError(f"Invalid strategy {strategy}.")


def transfer_labels(
        adata_query: AnnData,
        adata_ref: Optional[AnnData] = None,
        cluster_key: Optional[str] = None,
        strategy: Literal["rf", "celltypist"] = "rf",
        new_key: str = "tf_prediction",
        conf_key: str = "tf_confidence",
        min_confidence: Optional[float] = None,
        zscore: bool = False,
        n_estimators: int = 100,
        random_state: int = 42,
        n_jobs: int = -1,
        model_name: Optional[str] = None,
        majority_voting: bool = False,
        feature_selection: bool = False,
        max_iter: int = 100,
        check_expression: bool = True,
) -> None:
    """
    Transfers cell type annotations to `adata_query` using either a Random Forest classifier
    (best for low-plex spatial proteomics such as IMC/CyTOF) or CellTypist (best for spatial
    transcriptomics such as CosMx/Xenium/scRNA-seq).

    Args:
        adata_query (AnnData): Annotated data matrix to annotate.
        adata_ref (Optional[AnnData], optional): Reference AnnData with known labels. Required for
            `strategy="rf"`, and for `strategy="celltypist"` when `model_name` is not provided.
        cluster_key (Optional[str], optional): Column key in `adata_ref.obs` defining reference
            cluster labels. Required whenever `adata_ref` is used for training.
        strategy (Literal["rf", "celltypist"], optional): Label transfer method. Defaults to "rf".
        new_key (str, optional): Key added to `adata_query.obs` for predicted labels. Defaults to "tf_prediction".
        conf_key (str, optional): Key added to `adata_query.obs` for max probability scores. Defaults to "tf_confidence".
        min_confidence (Optional[float], optional): If provided, cells with confidence below this
            threshold are labeled `"Unknown"`. Defaults to None.
        zscore (bool, optional): If True, z-scores overlapping features independently in `adata_ref`
            and `adata_query` before training/prediction (only used for `strategy="rf"`). Defaults to False.
        n_estimators (int, optional): Number of trees for Random Forest. Defaults to 100.
        random_state (int, optional): Random seed for Random Forest. Defaults to 42.
        n_jobs (int, optional): CPU cores for Random Forest (-1 uses all available). Defaults to -1.
        model_name (Optional[str], optional): Pretrained CellTypist model name or path (e.g.
            `"Immune_All_Low.pkl"`). Only used for `strategy="celltypist"`. Defaults to None.
        majority_voting (bool, optional): Enable CellTypist local majority voting. Defaults to False.
        feature_selection (bool, optional): Enable CellTypist feature selection during training. Defaults to False.
        max_iter (int, optional): Maximum iterations for CellTypist model training. Defaults to 100.
        check_expression (bool, optional): Validate log1p(CP10K) expression format on `adata_ref`
            before subsetting to shared genes (only used when training on `adata_ref`). Defaults to True.

    Returns:
        None
    """
    strategy = strategy.lower()

    if strategy == "rf":
        if adata_ref is None or cluster_key is None:
            raise ValueError("`adata_ref` and `cluster_key` are required when strategy='rf'.")
        if cluster_key not in adata_ref.obs:
            raise KeyError(f"'{cluster_key}' not found in adata_ref.obs.")

        pred, prob = _transfer_labels_random_forest(
            adata_ref=adata_ref,
            adata_query=adata_query,
            cluster_key=cluster_key,
            zscore=zscore,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        adata_query.uns["label_transfer_strategy"] = "rf"

    elif strategy == "celltypist":
        if model_name is None:
            if adata_ref is None or cluster_key is None:
                raise ValueError(
                    "`adata_ref` and `cluster_key` are required when strategy='celltypist' "
                    "and `model_name` is not provided."
                )
            if cluster_key not in adata_ref.obs:
                raise KeyError(f"'{cluster_key}' not found in adata_ref.obs.")

        pred, prob = _transfer_labels_celltypist(
            adata_query=adata_query,
            adata_ref=adata_ref,
            cluster_key=cluster_key,
            model_name=model_name,
            majority_voting=majority_voting,
            feature_selection=feature_selection,
            max_iter=max_iter,
            check_expression=check_expression,
        )
        adata_query.uns["label_transfer_strategy"] = (
            f"celltypist:{model_name}" if model_name else "celltypist"
        )

    else:
        raise ValueError("strategy needs to be one of 'rf', 'celltypist'.")

    pred = np.asarray(pred, dtype=object)
    prob = np.asarray(prob, dtype=np.float64)

    if min_confidence is not None:
        pred = np.where(prob < min_confidence, "Unknown", pred)

    update_labels(adata_query, new_key=new_key, labels=pred)
    adata_query.obs[conf_key] = prob


def _transfer_labels_random_forest(
        adata_ref: AnnData,
        adata_query: AnnData,
        cluster_key: str,
        zscore: bool = False,
        n_estimators: int = 100,
        random_state: int = 42,
        n_jobs: int = -1,
):
    overlap_markers = adata_ref.var_names.intersection(adata_query.var_names)
    if len(overlap_markers) == 0:
        raise ValueError("No overlapping markers found between reference and query.")

    # Drop unlabeled (NaN) cells from reference before fitting
    ref_labels = adata_ref.obs[cluster_key]
    valid_ref = ref_labels.notna().to_numpy()
    if not np.any(valid_ref):
        raise ValueError(f"No non-null labels found in adata_ref.obs['{cluster_key}'].")

    X_ref = adata_ref[valid_ref, overlap_markers].X
    X_query = adata_query[:, overlap_markers].X
    # Convert object-dtype labels (e.g., int mixed with NaN before filtering) to a concrete dtype for sklearn
    y_ref = pd.Series(ref_labels.to_numpy()[valid_ref]).infer_objects().to_numpy()

    if zscore:
        def _col_zscore(mat):
            arr = mat.toarray() if issparse(mat) else np.asarray(mat, dtype=np.float64)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            std[std == 0] = 1.0
            return (arr - mean) / std

        X_ref = _col_zscore(X_ref)
        X_query = _col_zscore(X_query)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
        class_weight="balanced",
    )

    clf.fit(X_ref, y_ref)

    probabilities = clf.predict_proba(X_query)
    pred = clf.classes_[np.argmax(probabilities, axis=1)]
    max_probs = probabilities.max(axis=1)

    return pred, max_probs


def _transfer_labels_celltypist(
        adata_query: AnnData,
        adata_ref: Optional[AnnData] = None,
        cluster_key: Optional[str] = None,
        model_name: Optional[str] = None,
        majority_voting: bool = False,
        feature_selection: bool = False,
        max_iter: int = 100,
        check_expression: bool = True,
):
    """
    Transfer labels using CellTypist (optional dependency).

    Supports either training a new model on `adata_ref` or applying a pretrained model via
    `model_name`. Both datasets should be normalized to 10,000 counts per cell and log1p-transformed
    when `check_expression=True`.
    """
    try:
        import celltypist
    except ImportError as exc:
        raise ImportError(
            "celltypist is an optional dependency required for strategy='celltypist'. "
            "Install it with: pip install celltypist"
        ) from exc

    if model_name is not None:
        # Normalize backslashes for local files on Windows (celltypist.models.Model.load
        # checks `'/' not in model` before attempting to download the remote model index).
        resolved_model = (
            os.path.abspath(model_name).replace("\\", "/")
            if os.path.isfile(model_name)
            else model_name
        )
        model = celltypist.models.Model.load(model=resolved_model)
        query_subset = adata_query.copy()
    else:
        shared_genes = adata_ref.var_names.intersection(adata_query.var_names)
        if len(shared_genes) == 0:
            raise ValueError("No overlapping genes found between reference and query.")

        valid_ref = adata_ref.obs[cluster_key].notna().to_numpy()
        if not np.any(valid_ref):
            raise ValueError(f"No non-null labels found in adata_ref.obs['{cluster_key}'].")

        if check_expression:
            first_row = adata_ref[np.flatnonzero(valid_ref)[0], :].X
            if issparse(first_row):
                first_row = first_row.toarray()
            if np.abs(np.expm1(first_row).sum() - 10000) > 1:
                raise ValueError(
                    "Invalid reference expression matrix; expected log1p-normalized "
                    "expression to 10,000 counts per cell (set check_expression=False to skip)."
                )

        print(f"{len(shared_genes)} shared features for training...")
        ref_subset = adata_ref[valid_ref, shared_genes].copy()
        query_subset = adata_query.copy()

        print("Training CellTypist model...")
        # Compatibility shim: celltypist <=1.7.x passes `multi_class` and `n_jobs`
        # to sklearn.linear_model.LogisticRegression, which were removed in sklearn >=1.8/1.10.
        ct_train = importlib.import_module("celltypist.train")
        orig_lr = ct_train.LogisticRegression
        lr_params = inspect.signature(orig_lr.__init__).parameters
        needs_shim = ("multi_class" not in lr_params) or ("n_jobs" not in lr_params)
        if needs_shim:
            def _compat_lr(*args, **kwargs):
                return orig_lr(*args, **{k: v for k, v in kwargs.items() if k in lr_params})

            ct_train.LogisticRegression = _compat_lr
        try:
            model = celltypist.train(
                ref_subset,
                labels=cluster_key,
                feature_selection=feature_selection,
                max_iter=max_iter,
                check_expression=False,
            )
        finally:
            if needs_shim:
                ct_train.LogisticRegression = orig_lr

    print("Predicting labels on query data...")
    predictions = celltypist.annotate(
        query_subset,
        model=model,
        majority_voting=majority_voting,
    )

    label_col = "majority_voting" if majority_voting else "predicted_labels"
    pred = predictions.predicted_labels[label_col].to_numpy()
    max_probs = predictions.probability_matrix.max(axis=1).to_numpy()

    return pred, max_probs
