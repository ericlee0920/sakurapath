import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse

from sakura.create import simulate_spatial_roi_adata
from sakura.preprocess import build_spatial_graph, normalize


def test_normalize_methods_dense_and_sparse():
    adata = simulate_spatial_roi_adata(1, 50, 8, 2, 1.0, "uni", seed=0)
    adata.X = np.abs(adata.X) + 0.1

    normalize(adata, method="library_size", target_sum=100.0, added_layer_name="lib")
    assert np.allclose(adata.layers["lib"].sum(axis=1), 100.0, atol=1e-4)

    normalize(adata, method="cell_area", added_layer_name="area_norm")
    assert adata.layers["area_norm"].shape == adata.shape

    normalize(adata, method="arcsinh", arcsinh_cofactor=5.0, added_layer_name="asinh")
    assert np.all(np.isfinite(adata.layers["asinh"]))

    normalize(adata, method="zscore", added_layer_name="z")
    assert np.allclose(adata.layers["z"].mean(axis=0), 0.0, atol=1e-5)

    # Sparse path (zero_center=False preserves sparsity)
    adata_sp = adata.copy()
    adata_sp.X = csr_matrix(adata.X)
    normalize(adata_sp, method="zscore", zero_center=False, added_layer_name="z_sp")
    assert issparse(adata_sp.layers["z_sp"])
    assert np.all(np.isfinite(adata_sp.layers["z_sp"].data))


@pytest.mark.parametrize("strategy", ["threshold", "knn", "delaunay"])
def test_build_spatial_graph_strategies(strategy):
    adata = simulate_spatial_roi_adata(1, 60, 6, 2, 1.0, "bias", seed=1)
    build_spatial_graph(
        adata,
        strategy=strategy,
        threshold=10.0,
        k=5,
        delaunay_max_dist=20.0,
    )
    assert "spatial_connectivities" in adata.obsp
    assert adata.obsp["spatial_connectivities"].shape == (60, 60)
