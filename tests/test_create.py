import numpy as np
import pytest
from scipy.sparse import issparse

from sakura.create import (
    simulate_spatial_counts_roi_adata,
    simulate_spatial_roi_adata,
)


def test_simulate_spatial_roi_adata_proteomics():
    adata = simulate_spatial_roi_adata(
        r_rois=2,
        i_cells=60,
        j_features=12,
        k_clusters=3,
        pixel_size=1.0,
        mixture_type="bias",
        seed=42,
    )
    assert adata.shape == (120, 12)
    assert adata.var_names[0] == "Feature_1"
    assert adata.obs_names[0] == "cell_0"
    assert "spatial" in adata.obsm
    assert set(adata.obs["image_id"].unique()) == {"roi_0", "roi_1"}
    assert adata.obs["label"].dtype.name == "category"
    assert (adata.obs["area"] > 0).all()


def test_simulate_spatial_counts_roi_adata_nb_and_poisson():
    adata_nb = simulate_spatial_counts_roi_adata(
        r_rois=1,
        i_cells=80,
        j_features=30,
        k_clusters=3,
        pixel_size=1.0,
        mixture_type="bias",
        dispersion=0.2,
        seed=7,
        is_sparse=True,
    )
    assert adata_nb.shape == (80, 30)
    assert issparse(adata_nb.X)
    assert adata_nb.X.dtype == np.int32
    assert adata_nb.X.min() >= 0
    assert adata_nb.var_names[0] == "Gene_1"

    adata_pois = simulate_spatial_counts_roi_adata(
        r_rois=1,
        i_cells=40,
        j_features=20,
        k_clusters=2,
        pixel_size=1.0,
        mixture_type="uni",
        dispersion=0.0,
        seed=8,
        is_sparse=False,
    )
    assert not issparse(adata_pois.X)
    assert adata_pois.X.dtype == np.int32
    assert adata_pois.X.min() >= 0


def test_simulate_spatial_counts_invalid_params():
    with pytest.raises(ValueError, match="baseline_count"):
        simulate_spatial_counts_roi_adata(1, 10, 5, 2, 1.0, "uni", baseline_count=0)
    with pytest.raises(ValueError, match="marker_fold_change"):
        simulate_spatial_counts_roi_adata(1, 10, 5, 2, 1.0, "uni", marker_fold_change=-1)
    with pytest.raises(ValueError, match="dispersion"):
        simulate_spatial_counts_roi_adata(1, 10, 5, 2, 1.0, "uni", dispersion=-0.1)
