import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from sklearn.metrics import accuracy_score

from sakura.annotate import (
    annotate_niches,
    refine_niches,
    transfer_labels,
    update_labels,
)
from sakura.create import (
    simulate_spatial_counts_roi_adata,
    simulate_spatial_roi_adata,
)


def test_update_labels_and_niches():
    adata = simulate_spatial_roi_adata(2, 80, 6, 3, 1.0, "bias", seed=3)
    update_labels(adata, new_key="ct", labels=adata.obs["label"].astype(str))
    assert adata.obs["ct"].dtype.name == "category"

    annotate_niches(adata, cluster_key="ct", radius=8.0, n_neighbors=8, resolution=0.8)
    assert "niche_cluster" in adata.obs
    assert "neighbourhood_distr" in adata.obsm

    refine_niches(adata, niche_key="niche_cluster", strategy="cluster", target_cluster_num=2, new_key="niche_c")
    assert "niche_c" in adata.obs

    refine_niches(adata, niche_key="niche_cluster", strategy="classify", target_cluster_size=20, new_key="niche_rf")
    assert "niche_rf" in adata.obs


def test_transfer_labels_rf_with_batch_shift_and_nan():
    adata = simulate_spatial_roi_adata(2, 120, 16, 4, 1.0, "bias", seed=42)
    ref = adata[adata.obs["image_id"] == "roi_0"].copy()
    query = adata[adata.obs["image_id"] == "roi_1"].copy()

    # Add NaN row to ref and batch shift/scale to query
    ref.obs["label"] = ref.obs["label"].astype(object)
    ref.obs.iloc[:5, ref.obs.columns.get_loc("label")] = np.nan
    query.X = query.X * 2.5 + 3.0

    transfer_labels(
        query,
        adata_ref=ref,
        cluster_key="label",
        strategy="rf",
        zscore=True,
        min_confidence=0.4,
        n_estimators=50,
        random_state=0,
    )
    acc = accuracy_score(query.obs["label"].astype(str), query.obs["tf_prediction"].astype(str))
    assert acc > 0.95
    assert query.uns["label_transfer_strategy"] == "rf"


def test_transfer_labels_validation_errors():
    adata = simulate_spatial_roi_adata(1, 30, 5, 2, 1.0, "uni", seed=0)
    with pytest.raises(ValueError):
        transfer_labels(adata, strategy="rf")
    with pytest.raises(ValueError):
        transfer_labels(adata, strategy="celltypist")
    with pytest.raises(ValueError):
        transfer_labels(adata, adata_ref=adata, cluster_key="label", strategy="invalid")


def test_transfer_labels_celltypist_optional():
    pytest.importorskip("celltypist")
    adata = simulate_spatial_counts_roi_adata(2, 100, 120, 3, 1.0, "bias", seed=5)
    ref = adata[adata.obs["image_id"] == "roi_0"].copy()
    query = adata[adata.obs["image_id"] == "roi_1"].copy()

    for ad in (ref, query):
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)

    transfer_labels(
        query,
        adata_ref=ref,
        cluster_key="label",
        strategy="celltypist",
        max_iter=50,
        check_expression=True,
    )
    acc = accuracy_score(query.obs["label"].astype(str), query.obs["tf_prediction"].astype(str))
    assert acc > 0.95
    assert query.uns["label_transfer_strategy"] == "celltypist"
