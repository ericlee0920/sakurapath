import numpy as np
import pandas as pd
from anndata import AnnData

from sakura.create import simulate_spatial_roi_adata
from sakura.preprocess import build_spatial_graph
from sakura.spatial_stats import (
    get_hotspots_matrix,
    get_labeled_connected_components,
    lees_l,
    morans_i,
    ripley_cross_l,
    ripley_l,
)


def _make_csr_adata(n=400, seed=0):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 100, size=(n, 2))
    labels = pd.Categorical(rng.choice(["A", "B"], size=n))
    return AnnData(
        X=rng.normal(size=(n, 2)).astype(np.float32),
        obs=pd.DataFrame({"cell_type": labels}, index=[f"c_{i}" for i in range(n)]),
        var=pd.DataFrame(index=["M1", "M2"]),
        obsm={"spatial": coords},
    )


def test_ripley_l_and_cross_l_csr_near_zero():
    adata = _make_csr_adata(n=400, seed=42)
    radii, l_vals = ripley_l(adata, cluster_key="cell_type", type_qry="A", max_distance=20.0, n_steps=10)
    assert radii.shape == (10,)
    assert l_vals.shape == (10,)
    assert np.abs(l_vals.mean()) < 5.0

    cl_radii, cl_vals = ripley_cross_l(
        adata,
        cluster_key="cell_type",
        type_ref="A",
        type_qry="B",
        max_distance=20.0,
        n_steps=10,
    )
    assert cl_radii.shape == (10,)
    assert cl_vals.shape == (10,)
    assert np.abs(cl_vals.mean()) < 5.0


def test_morans_i_and_lees_l():
    adata = simulate_spatial_roi_adata(1, 150, 4, 3, 1.0, "bias", gamma=2.0, seed=7)
    build_spatial_graph(adata, strategy="knn", k=6)

    mi_df = morans_i(adata, n_perms=50, random_state=0)
    assert isinstance(mi_df, pd.DataFrame)
    assert {"var", "morans_I", "p_value"}.issubset(mi_df.columns)
    assert ((mi_df["p_value"] >= 0) & (mi_df["p_value"] <= 1)).all()

    ll_res = lees_l(adata, n_perms=50, random_state=0)
    assert isinstance(ll_res, tuple) and len(ll_res) == 2
    l_df, p_df = ll_res
    assert l_df.shape == (4, 4)
    assert p_df.shape == (4, 4)
    assert ((p_df.to_numpy() >= 0) & (p_df.to_numpy() <= 1)).all()


def test_hotspots_and_connected_components():
    adata = simulate_spatial_roi_adata(1, 120, 4, 3, 1.0, "bias", gamma=2.0, seed=11)
    build_spatial_graph(adata, strategy="threshold", threshold=6.0)
    target = adata.obs["label"].iloc[0]
    comps = get_labeled_connected_components(adata, cluster_key="label", type_qry=target)
    assert isinstance(comps, list)
    assert len(comps) >= 1

    grid = np.zeros((20, 20), dtype=np.float64)
    grid[8:12, 8:12] = 5.0
    hs = get_hotspots_matrix(grid, window_size=3)
    assert hs.shape == grid.shape
    assert hs[10, 10] == 1
    assert hs[0, 0] == 0
