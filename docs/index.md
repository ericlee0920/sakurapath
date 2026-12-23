# Sakura

**A single stop for single-cell spatial multiomics analysis.**

Sakura provides an end-to-end Python toolkit built on `AnnData` and `Scanpy` for extracting, segmenting, preprocessing, annotating, visualizing, and statistically analyzing multiplexed spatial proteomics (e.g., IMC) and spatial transcriptomics datasets.

---

## Key Capabilities

- **Extraction & Segmentation** — Read Hyperion `.mcd` files to multi-channel TIFFs (`sakura.extract`) and segment cells with Cellpose 4 plus full-FOV QC overlays (`sakura.segment`).
- **Preprocessing** — Convert single-cell tables to `AnnData`, normalize (library size, cell area, arcsinh, z-score), and construct spatial neighbor graphs (`sakura.preprocess`).
- **Annotation & Label Transfer** — Leiden clustering, spatial niche discovery and refinement, and label transfer with Random Forest (proteomics) or optional CellTypist (transcriptomics) (`sakura.annotate`).
- **Spatial Statistics & Enrichment** — Neighborhood enrichment permutation tests (`sakura.enrichment`), Ripley's L / cross-L, Moran's I, Lee's L, hotspot matrices, connected compartments, and ligand–receptor accessibility (`sakura.spatial_stats`).
- **Visualization** — Publication-ready spatial maps, heatmaps, embedding panels, hexbin/ridge plots, and correlation plots (`sakura.visualize`).
- **Simulation** — Generate synthetic spatial proteomics (continuous Gaussian) and spatial transcriptomics (raw Negative Binomial count) ROIs with Potts-model tissue architecture (`sakura.create`).

## Quick Start

```python
from sakura.create import simulate_spatial_roi_adata
from sakura.preprocess import build_spatial_graph
from sakura.enrichment import get_adjacency_enrichment_matrix

# Generate a synthetic spatial proteomics dataset
adata = simulate_spatial_roi_adata(
    r_rois=1,
    i_cells=1000,
    j_features=20,
    k_clusters=4,
    pixel_size=1.0,
    mixture_type="bias",
    seed=42,
)

# Build a spatial graph and compute neighborhood enrichment
build_spatial_graph(adata, strategy="threshold", threshold=5.0)
results = get_adjacency_enrichment_matrix(adata, cluster_key="label", n_permutations=100)
```

## Tutorials

Walk through the complete workflow using the executed example notebooks:

1. **A1: Pre-processing** — Download example tonsil IMC data from [Sakura-Data](https://github.com/ericlee0920/Sakura-Data/tree/main/tonsil_imc), extract TIFFs, segment with Cellpose, and build an `AnnData` object.
2. **A2: Phenotyping** — Leiden clustering, cell type annotation, QC heatmaps, and niche clustering.
3. **A3: Spatial Analysis** — Spatial graphs, adjacency enrichment, connected compartments, hotspots, and ligand–receptor accessibility.
4. **A4: Advanced Analysis** — Hexbin/ridge/correlation plots, Ripley's L / cross-L, Moran's I, and Lee's L.
5. **A5: Label Transfer** — Simulated spatial proteomics (Random Forest) and spatial transcriptomics (CellTypist) label transfer.

## Supported Inputs

- **`.tiff`** — Multiplexed image stacks
- **`.h5ad`** — Segmented single-cell datasets in `AnnData` format
- **`.mcd`** — Raw Imaging Mass Cytometry (Hyperion) files

## License

Sakura is licensed under the GNU General Public License v3.0 (`GPL-3.0-or-later`).
