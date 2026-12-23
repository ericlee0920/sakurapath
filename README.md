# Sakura

[![PyPI version](https://img.shields.io/pypi/v/sakurapath.svg)](https://pypi.org/project/sakurapath/)
[![Python versions](https://img.shields.io/pypi/pyversions/sakurapath.svg)](https://pypi.org/project/sakurapath/)
[![Docs](https://img.shields.io/badge/docs-zensical-e91e63.svg)](https://ericlee0920.github.io/sakurapath/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25559854.svg)](https://doi.org/10.5281/zenodo.25559854)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

A single stop for single-cell spatial multiomics analysis.

@ Eric Lee, Tina Hsu, 2026.

## Quick Start
Install from PyPI (note the distribution name is `sakurapath`, and the Python import name is `sakura`):
```commandline
pip install sakurapath
```
For optional transcriptomics label transfer support (`strategy="celltypist"`):
```commandline
pip install "sakurapath[celltypist]"
```

## For Developers
Clone this repo:
```commandline
git clone https://github.com/ericlee0920/sakurapath.git
```

## Dependencies
The list of required libraries are in `requirements.txt`.

## Quick Documentation
Full API reference and rendered tutorials are available at [ericlee0920.github.io/sakurapath](https://ericlee0920.github.io/sakurapath/). To preview locally, see `docs/installation.md` (`zensical serve`).

Quick start by going through the files in `example/`!

### Supporting inputs
1. **tiff** files: multiplexed image stacks.

2. **h5ad** files: segmented images in AnnData objects.

Modality specific file types of the following are supported:
- **mcd** files: machine files from Hyperion (Imaging Mass Cytometry).

### Example: Working with IMC data
Below we outline an example workflow to analyze IMC data using the notebooks in `example/`:

1. **`example/A1_pre-processing.ipynb`**
   Downloads the example tonsil IMC `.mcd` file from [Sakura-Data](https://github.com/ericlee0920/Sakura-Data/tree/main/tonsil_imc) (if not already present), extracts TIFFs, segments with Cellpose (with QC plots), and creates a normalized `AnnData` object using `sakura.extract`, `sakura.segment`, and `sakura.preprocess`.

2. **`example/A2_phenotyping.ipynb`**
   Performs Leiden clustering, cell phenotype annotation, quality checks, and cell niche clustering using `sakura.annotate` and `sakura.visualize`.

3. **`example/A3_spatial-analysis.ipynb`**
   Runs spatial visualization, spatial graph construction, adjacency enrichment, compartment analysis, hotspot detection, and ligand-receptor accessibility using `sakura.spatial_stats` and `sakura.enrichment`.

4. **`example/A4_advanced-analysis.ipynb`**
   Advanced marker correlations and spatial statistics (hexbin, ridgeplot, pairwise correlation, Ripley's L / cross-L, Moran's I, Lee's L).

5. **`example/A5_label-transfer.ipynb`**
   Simulates spatial proteomics (continuous Gaussian) and spatial transcriptomics (raw Negative Binomial counts) datasets using `sakura.create` and demonstrates `sakura.annotate.transfer_labels()` with Random Forest (`strategy="rf"`) and optional CellTypist (`strategy="celltypist"`).


## License
Sakura is licensed under the GNU GENERAL PUBLIC LICENSE.

## Cite
Sakura is described here:
- Lee E. University of British Columbia 2026. [Single-cell spatial profiling of aging and neoplastic tissue ecosystems.](https://dx.doi.org/10.14288/1.0455566)

Sakura is used in the following papers:
- Wu, Lee et al. bioRxiv 2026. [Single-cell spatial multi-omic characterization of the tumour microenvironment in transformed follicular lymphoma.](https://doi.org/10.64898/2026.08.11.743383)

- Zaikova et al. medRxiv 2026. [Multimodal modC enabled plasma ctDNA detection of residual disease in early stage triple negative breast cancer.](https://doi.org/10.64898/2026.12.18.26370666)

