# Installation

## Environment Setup

Sakura targets **Python 3.10+**. We recommend creating a fresh virtual or Conda environment:

```bash
conda create -n sakura python=3.10 -y
conda activate sakura
```

## Install from PyPI

The PyPI distribution name is **`sakurapath`** (imported in Python as `sakura`):

```bash
pip install sakurapath
```

With optional CellTypist support for transcriptomics label transfer:

```bash
pip install "sakurapath[celltypist]"
```

## Install from Source

Clone the repository and install its dependencies:

```bash
git clone https://github.com/ericlee0920/sakurapath.git
cd sakurapath
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

## Optional Dependencies

### CellTypist (for transcriptomics label transfer)

`sakura.annotate.transfer_labels(..., strategy="celltypist")` uses **CellTypist** as a lazy optional dependency so lightweight proteomics installations do not pull it in unnecessarily:

```bash
pip install celltypist
```

### Example Data

The A1–A4 tutorial notebooks automatically download the example tonsil Imaging Mass Cytometry file (`230426_tonsil.mcd`, ~97 MB) from [Sakura-Data](https://github.com/ericlee0920/Sakura-Data/tree/main/tonsil_imc) into `example/data/tonsil_imc/` on first run.

## Building Documentation Locally

To preview this documentation site locally with [Zensical](https://zensical.org/):

```bash
pip install -r docs/requirements-docs.txt
mkdir -p docs/tutorials && jupyter nbconvert --to markdown example/A*.ipynb --output-dir docs/tutorials
zensical serve
```

On Windows PowerShell:

```powershell
pip install -r docs/requirements-docs.txt
New-Item -ItemType Directory -Force -Path docs\tutorials | Out-Null
jupyter nbconvert --to markdown example\A*.ipynb --output-dir docs\tutorials
zensical serve
```

Then open `http://127.0.0.1:8000` in your browser.
