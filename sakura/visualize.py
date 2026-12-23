"""
Visualizing a spatial dataset.

Functions:
    plot_cell_area()
    plot_marker_distribution()
    plot_marker_distribution_multiple()
    plot_marker_heatmap()
    plot_marker_zscore_heatmap()
    plot_spatial_expression_panel()
    plot_spatial_correlation_panel()
    plot_embedding()
    plot_embedding_panel()
    plot_cluster_mean_heatmap()
    plot_cluster_zscore_mean_heatmap()
    plot_cluster_heatmap()
    plot_cluster_cell_count()
    plot_spatial_cluster_distribution()
    plot_spatial_cluster_panel()
    plot_edge_count()
    plot_spatial_graph()
    plot_spatial_distribution()
    plot_niche_mean_heatmap()
    plot_marker_hexbin()
    plot_marker_ridgeplot()

Copyright (c) 2026 Eric Lee
"""
from typing import Optional, Union, Tuple, List, Dict
from functools import wraps
import itertools
import inspect
import math
from pathlib import Path
import numpy as np
import pandas as pd
from anndata import AnnData
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, gaussian_kde
from scipy.sparse import issparse, isspmatrix_csr, triu
from matplotlib.collections import LineCollection
import statsmodels.api as sm

COLOR_CODE = ['#77b41f', '#b41f77', '#1f77b4', '#ff7f0e', '#ff9896', '#bd67bb', '#8c564b', '#fff80e',
              '#1fb45c', '#b41f2d', '#1f2db4', '#ff430e', '#ff96c9', '#9467bd', '#8c4b61', '#c1bb00',
              '#c7e8ae', '#e8aec7', '#aec7e8', '#ffbb78', '#ff96fd', '#c5b0d5', '#8c774b', '#090909',
              ]

COLORS = dict(zip(range(len(COLOR_CODE)), COLOR_CODE))


def handle_sakura_plot(func):
    """
    Decorator to handle figure creation, styling, and saving.
    """
    @wraps(func)
    def wrapper(
            *args,
            out_dir: Optional[Union[Path, str]] = None,
            figsize: Tuple[float, float] = (2.0, 2.0),
            dpi: int = 300,
            name: Optional[str] = None,
            base_fontsize: float = 8.0,
            dotsize: float = 1.0,
            show_legend: bool = True,
            show: bool = False,
            **kwargs
    ):
        rc_params = {
            "font.size": base_fontsize,
            "axes.titlesize": base_fontsize,
            "axes.labelsize": base_fontsize,
            "xtick.labelsize": base_fontsize,
            "ytick.labelsize": base_fontsize,
            "legend.fontsize": base_fontsize,
            "axes.titleweight": "bold",  # Bold titles
        }

        with plt.rc_context(rc_params):
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")

            # Check if function accepts parameter
            sig = inspect.signature(func)
            if 'dotsize' in sig.parameters:
                kwargs['dotsize'] = dotsize
            if 'show_legend' in sig.parameters:
                kwargs['show_legend'] = show_legend

            func(*args, ax=ax, **kwargs)

            # Standard Sakura styling
            ax.grid(axis='both', alpha=0.1)
            sns.despine(ax=ax)

            if out_dir:
                save_path = Path(out_dir)
                save_path.mkdir(parents=True, exist_ok=True)
                filename = f"{name}_{func.__name__}.png" if name else f"{func.__name__}.png"
                fig.savefig(save_path / filename, dpi=dpi)
                if not show:
                    plt.close(fig)

            if show:
                plt.show()

        return ax

    return wrapper


@handle_sakura_plot
def plot_cell_area(
        adata: AnnData,
        ax: plt.Axes,
        area_key: str = "area",
        binwidth: float = 3.0
):
    """
    Plot cell area.

    Args:
        adata (AnnData): Annotated data object.
        ax (plt.Axes): Axes for plotting.
        area_key (str): Column name in `adata.obs`.
        binwidth (float): Bin width for the histogram.
    """
    sns.histplot(
        x=adata.obs[area_key].to_numpy(),
        binwidth=binwidth,
        ax=ax
    )
    ax.set_xlabel("Cell Area")
    ax.set_ylabel("Cell Count")


@handle_sakura_plot
def plot_marker_distribution(
        adata: AnnData,
        ax: plt.Axes,
        ylim_max: float = None,
        title: str = None,
        xaxis_rotation: int = 0
):
    """
    Plot expression distribution per marker.

    Args:
        adata (AnnData): Annotated data object.
        ax (plt.Axes): Axes for plotting.
        ylim_max (float): Maximum Y limit to ensure scale consistency across splits.
        title (str): Title.
        xaxis_rotation (int): X-axis label rotation.
    """
    # Convert ONLY the subset to dense and melt it
    exp_mtx = adata.X.toarray() if issparse(adata.X) else adata.X
    exp_df = pd.DataFrame(exp_mtx, columns=adata.var_names)
    df_melt = exp_df.melt(var_name="mkr", value_name="exp")

    sns.stripplot(data=df_melt, x="mkr", y="exp", jitter=True, size=1, alpha=0.08, ax=ax)
    sns.violinplot(data=df_melt, x="mkr", y="exp", linewidth=1, color="white", inner=None, ax=ax)

    if ylim_max:
        ax.set_ylim(0, ylim_max)
    ax.set_xlabel("Marker", fontsize=8)
    ax.set_ylabel("Expression", fontsize=8)
    if title:
        ax.set_title(title, weight='bold', fontsize=8)
    ax.tick_params(axis='x', rotation=xaxis_rotation)


def plot_marker_distribution_multiple(
        adata: AnnData,
        set_count: int = 8,
        xaxis_rotation: int = 0,
        out_dir: Optional[Union[Path, str]] = None,
        figsize: Tuple[float, float] = (7.0, 3.0),
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        show: bool = False
):
    """
    Plot expression distribution per marker in batches.

    Args:
        adata (AnnData): Annotated data object.
        set_count (int): Count of markers to display per generated figure.
        xaxis_rotation (int): X-axis label rotation.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        figsize (Tuple[float, float]): Figure size dimensions.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
    """
    max_val = adata.X.max()
    if issparse(adata.X):
        # Sparse variance: E[X^2] - E[X]^2
        std_val = np.sqrt(np.maximum(adata.X.multiply(adata.X).mean() - adata.X.mean() ** 2, 0.0))
    else:
        std_val = adata.X.flatten().std()

    global_ylim = max_val + std_val

    for i in range(0, len(adata.var_names), set_count):
        markers = adata.var_names[i: i + set_count]
        chunk_idx = (i // set_count) + 1

        adata_sub = adata[:, markers]

        file_prefix = f"{name}" if name else ""
        file_name = f"{file_prefix}_cell_expression_violin_{i}_{i + len(markers) - 1}"

        # 3. Call the decorated core plotter
        plot_marker_distribution(
            adata=adata_sub,
            title=f"Marker intensities split {chunk_idx}",
            ylim_max=global_ylim,
            xaxis_rotation=xaxis_rotation,
            out_dir=out_dir,
            figsize=figsize,
            name=file_name,
            dpi=dpi,
            base_fontsize=base_fontsize,
            show=show
        )


def plot_marker_heatmap(
        adata: AnnData,
        cluster_key: str,
        xaxis_rotation: int = 35,
        out_dir: Optional[Union[Path, str]] = None,
        figsize: Tuple[float, float] = (7.0, 7.0),
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        show: bool = False
):
    """
    Plot cell expression heatmap.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        xaxis_rotation (int): X-axis label rotation.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        figsize (Tuple[float, float]): Figure size dimensions.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    X_mat = adata.X
    X_dense = X_mat.toarray() if issparse(X_mat) else X_mat

    labels = adata.obs[cluster_key].values
    df = pd.DataFrame(X_dense, columns=adata.var_names)
    df['label'] = labels

    df = df.sort_values(by="label")

    categories = pd.Categorical(df['label']).categories
    is_digit_labels = all(str(e).isdigit() for e in categories)

    if is_digit_labels:
        color_map = {cat: COLORS[int(cat) % len(COLORS)] for cat in categories}
        df['Cluster_Color'] = df['label'].map(color_map)
    else:
        color_map = {cat: COLORS[i % len(COLORS)] for i, cat in enumerate(categories)}
        df['Cluster_Color'] = df['label'].map(color_map)

    row_colors = df[['Cluster_Color']].rename(columns={'Cluster_Color': 'Cluster'})

    df = df.drop(columns=['label', 'Cluster_Color']).reset_index(drop=True)
    row_colors = row_colors.reset_index(drop=True)

    rc_params = {
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "xtick.labelsize": base_fontsize,
        "ytick.labelsize": base_fontsize,
        "axes.titleweight": "bold",
    }

    with plt.rc_context(rc_params):
        g = sns.clustermap(
            df,
            row_colors=row_colors,
            row_cluster=False,
            col_cluster=False,
            figsize=figsize,
            cmap=sns.diverging_palette(240, 10, n=9),
            cbar_pos=None,
            rasterized=True
        )

        g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=xaxis_rotation, ha="right")
        g.ax_heatmap.set_yticklabels([])
        g.ax_heatmap.tick_params(right=False, length=1, width=0.5)

        g.ax_row_colors.set_xticks([0.5])
        g.ax_row_colors.set_xticklabels(["Cluster"], rotation=xaxis_rotation, ha="right")
        g.ax_row_colors.tick_params(length=1, width=0.5)

        g.figure.suptitle("Expression heatmap", y=1.02)  # Use suptitle for ClusterGrid

        if out_dir is not None:
            save_path = Path(out_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            filename = f"{name}_cell_expression_heatmap.png" if name else "cell_expression_heatmap.png"
            g.savefig(save_path / filename, dpi=dpi, bbox_inches="tight")
            if not show:
                plt.close(g.figure)

        if show:
            plt.show()


def plot_marker_zscore_heatmap(
        adata: AnnData,
        column_names: List[str],
        cluster_key: str,
        xaxis_rotation: int = 35,
        out_dir: Optional[Union[Path, str]] = None,
        figsize: Tuple[float, float] = (7.0, 7.0),
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        show: bool = False
):
    """
    Plot z-scored cell expression heatmap.

    Args:
        adata (AnnData): Annotated data object.
        column_names (List[str]): Column gene/protein names.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        xaxis_rotation (int): X-axis label rotation.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        figsize (Tuple[float, float]): Figure size dimensions.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    valid_cols = [c for c in column_names if c in adata.var_names]
    if not valid_cols:
        raise ValueError("column_names are not in adata.var_names.")

    X_sub = adata[:, valid_cols].X
    X_dense = X_sub.toarray() if issparse(X_sub) else X_sub

    means = np.mean(X_dense, axis=0)
    stds = np.std(X_dense, axis=0)
    stds[stds == 0] = 1.0
    X_zscore = (X_dense - means) / stds

    labels = adata.obs[cluster_key].values
    df = pd.DataFrame(X_zscore, columns=valid_cols)
    df['label'] = labels

    df = df.sort_values(by="label")

    categories = pd.Categorical(df['label']).categories
    is_digit_labels = all(str(e).isdigit() for e in categories)

    if is_digit_labels:
        color_map = {cat: COLORS[int(cat) % len(COLORS)] for cat in categories}
        df['Cluster_Color'] = df['label'].map(color_map)
    else:
        color_map = {cat: COLORS[i % len(COLORS)] for i, cat in enumerate(categories)}
        df['Cluster_Color'] = df['label'].map(color_map)

    row_colors = df[['Cluster_Color']].rename(columns={'Cluster_Color': 'Cluster'})

    df = df.drop(columns=['label', 'Cluster_Color']).reset_index(drop=True)
    row_colors = row_colors.reset_index(drop=True)

    rc_params = {
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "xtick.labelsize": base_fontsize,
        "ytick.labelsize": base_fontsize,
        "axes.titleweight": "bold",
    }

    with plt.rc_context(rc_params):
        g = sns.clustermap(
            df,
            row_colors=row_colors,
            row_cluster=False,
            col_cluster=False,
            figsize=figsize,
            cmap=sns.diverging_palette(240, 10, n=9),
            cbar_pos=None,
            rasterized=True
        )

        g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=xaxis_rotation, ha="right")
        g.ax_heatmap.set_yticklabels([])
        g.ax_heatmap.tick_params(right=False, length=1, width=0.5)

        g.ax_row_colors.set_xticks([0.5])
        g.ax_row_colors.set_xticklabels(["Cluster"], rotation=xaxis_rotation, ha="right")
        g.ax_row_colors.tick_params(length=1, width=0.5)

        g.figure.suptitle("Z-scored expression heatmap", y=1.02)

        if out_dir is not None:
            save_path = Path(out_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            filename = f"{name}_cell_z_expression_heatmap.png" if name else "cell_z_expression_heatmap.png"
            g.savefig(save_path / filename, dpi=dpi, bbox_inches="tight")
            if not show:
                plt.close(g.figure)

        if show:
            plt.show()


def plot_spatial_expression_panel(
        adata: AnnData,
        n_cols: int = 5,
        figsize_factor: Tuple[float, float] = (1.4, 1.4),
        out_dir: Optional[Union[Path, str]] = None,
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        dotsize: float = 1.0,
        cmap: str = "rocket_r",
        show: bool = False,
):
    """
    Plot a panel of marker expressions spatially.

    Args:
        adata (AnnData): Annotated data object.
        n_cols (int): Number of columns in the subplot grid.
        figsize_factor (Tuple[float, float]): Width and height multiplier per subplot.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
        dotsize (float): Size of the scatter points.
        cmap (str): Colormap used for plotting.
    """
    n_vars = len(adata.var_names)
    rows = math.ceil(n_vars / n_cols)

    # Convert to CSC before the loop for rapid column extraction.
    X_mat = adata.X
    if issparse(X_mat) and isspmatrix_csr(X_mat):
        X_mat = X_mat.tocsc()

    fig_width = n_cols * figsize_factor[0]
    fig_height = rows * figsize_factor[1]

    rc_params = {
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "axes.titleweight": "bold",
    }

    with plt.rc_context(rc_params):
        fig, axes = plt.subplots(rows, n_cols, figsize=(fig_width, fig_height), layout="constrained")

        # Edge case: 1x1 grid
        axes = axes.flatten() if rows * n_cols > 1 else [axes]

        for i, ax in enumerate(axes):
            if i >= n_vars:
                ax.axis('off')
                continue

            exp_arr = X_mat[:, i].toarray().flatten() if issparse(X_mat) else X_mat[:, i]

            g = ax.scatter(
                adata.obsm["spatial"][:, 0],
                -adata.obsm["spatial"][:, 1],
                c=exp_arr,
                cmap=cmap,
                s=dotsize,
                edgecolors='none',
                rasterized=True
            )

            ax.set_aspect('equal') # Prevent tissue stretching
            ax.axis('off')
            ax.set_title(adata.var_names[i])

            cbar = fig.colorbar(g, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(length=1, width=0.5, labelsize=base_fontsize)

        if out_dir is not None:
            save_path = Path(out_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            filename = f"{name}_spatial_expression_panel.png" if name else "spatial_expression_panel.png"
            fig.savefig(save_path / filename, dpi=dpi, bbox_inches='tight', facecolor='white')
            if not show:
                plt.close(fig)

        if show:
            plt.show()


def plot_spatial_correlation_panel(
        adata: AnnData,
        threshold: float = 0.0,
        plot_coeff: bool = False,
        out_dir: Optional[Union[Path, str]] = None,
        figsize: Tuple[float, float] = (7.0, 7.0),
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        show: bool = False
):
    """
    Generate a pairplot-style grid showing intensity histograms (diagonal),
    intensity correlations (upper triangle), and spatial co-expression (lower triangle).

    Args:
        adata (AnnData): Annotated data object.
        threshold (Optional[float]): Threshold for correlation.
        plot_coeff (Optional[bool]): Whether to plot correlation coefficient.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        figsize (Tuple[float, float]): Figure size dimensions.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
    """
    X_mat = adata.X.toarray() if issparse(adata.X) else adata.X
    high_r_cols, low_r_cols = _split_by_correlation(X_mat, threshold=threshold)

    if len(high_r_cols) == 0 and len(low_r_cols) == 0:
        print(f"No columns available for correlation panel.")
        return

    plot_groups = []
    if len(high_r_cols) > 0:
        plot_groups.append(("high", high_r_cols))
    if len(low_r_cols) > 0:
        plot_groups.append(("low", low_r_cols))

    rc_params = {
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "axes.labelsize": base_fontsize,
        "xtick.labelsize": base_fontsize * 0.8,
        "ytick.labelsize": base_fontsize * 0.8,
    }

    with plt.rc_context(rc_params):
        for exp_type, col_indices in plot_groups:
            subset_exp = X_mat[:, col_indices]
            marker_names = adata.var_names[col_indices]
            n_markers = len(marker_names)

            if plot_coeff:
                corr_matrix = np.corrcoef(subset_exp, rowvar=False)
            col_means = np.mean(subset_exp, axis=0)

            fig, ax = plt.subplots(n_markers, n_markers, figsize=figsize, layout="constrained")

            # Edge case: 1x1 grid
            if n_markers == 1:
                ax = np.array([[ax]])

            for i in range(n_markers):
                for j in range(n_markers):
                    # Hide ticks for inner plots to prevent clutter
                    if i != n_markers - 1: ax[i, j].set_xticklabels([])
                    if j != 0: ax[i, j].set_yticklabels([])

                    # Diagonal: Histograms
                    if i == j:
                        ax[i, j].hist(subset_exp[:, i], bins=30, color="gray", alpha=0.7)
                        if j == 0: ax[i, j].set_ylabel(marker_names[i])
                        if i == n_markers - 1: ax[i, j].set_xlabel(marker_names[j])

                    # Upper Triangle: Intensity correlation
                    elif i < j:
                        ax[i, j].scatter(
                            subset_exp[:, j], subset_exp[:, i],
                            s=0.5, alpha=0.5, edgecolors='none', rasterized=True
                        )

                        if plot_coeff:
                            r_val = corr_matrix[i, j]
                            ax[i, j].text(
                                0.05, 0.85, f'r={r_val:.2f}',
                                transform=ax[i, j].transAxes,
                                weight="bold"
                            )

                    # Lower Triangle: Spatial co-expression
                    else:  # i > j
                        # Using combination index mapping equivalent to the original code
                        subset_loc0, subset_loc1 = _split_by_mean_expression(
                            subset_exp, adata.obsm["spatial"], col_means, (j, i)
                        )

                        ax[i, j].scatter(
                            subset_loc0[:, 0], -subset_loc0[:, 1],
                            s=0.5, c="#3b528b", edgecolors='none', rasterized=True
                        )
                        ax[i, j].scatter(
                            subset_loc1[:, 0], -subset_loc1[:, 1],
                            s=0.5, c="#e4e4e4", edgecolors='none', rasterized=True
                        )

                        ax[i, j].set_aspect('equal')
                        if j == 0: ax[i, j].set_ylabel(marker_names[i])
                        if i == n_markers - 1: ax[i, j].set_xlabel(marker_names[j])

            if out_dir is not None:
                save_path = Path(out_dir)
                save_path.mkdir(parents=True, exist_ok=True)
                coeff_str = "_coeff" if plot_coeff else ""
                filename = f"{name}_{exp_type}_threshold_{threshold}{coeff_str}.png" if name else f"{exp_type}_threshold_{threshold}{coeff_str}.png"
                fig.savefig(save_path / filename, dpi=dpi, bbox_inches="tight")
                if not show:
                    plt.close(fig)

            if show:
                plt.show()


@handle_sakura_plot
def plot_embedding(
        adata: AnnData,
        cluster_key: str,
        ax: plt.Axes,
        dotsize: float,
        show_legend: bool,
        color_map: Optional[Union[Dict, list]] = None,
        embedding_type: str = "umap"
):
    """
    Plot embedding colored by cluster label.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        ax (plt.Axes): Axes for plotting.
        dotsize (float): Dots size for plotting.
        show_legend (bool): Whether to show legend.
        color_map (Optional[Union[Dict, list]]): Optional custom color dictionary or list.
        embedding_type (str): Embedding type. One of "umap" or "pca".
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    if embedding_type == "umap":
        embedding = "X_umap"
    elif embedding_type == "pca":
        embedding = "X_pca"
    else:
        raise Exception(f"'{embedding_type}' not supported.")


    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories
    is_digit_labels = all(str(e).isdigit() for e in categories)

    palette = color_map if color_map is not None else COLORS

    umap_coords = adata.obsm[embedding]

    for i, cat in enumerate(categories):
        lbl_idxs = np.where(labels == cat)[0]

        if isinstance(palette, dict):
            if cat in palette:
                c_val = palette[cat]
            elif str(cat) in palette:
                c_val = palette[str(cat)]
            elif str(cat).isdigit() and int(cat) in palette:
                c_val = palette[int(cat)]
            else:
                # Fall back to cyclic color list from dictionary values or fallback list
                values = list(palette.values())
                c_val = values[i % len(values)]
        else:
            color_idx = int(cat) % len(palette) if is_digit_labels else i % len(palette)
            c_val = palette[color_idx]

        ax.scatter(
            umap_coords[lbl_idxs, 0],
            umap_coords[lbl_idxs, 1],
            c=[c_val],
            s=dotsize,
            label=str(cat),
            edgecolors='none',
            rasterized=True
        )

    ax.set_xticks([])
    ax.set_yticks([])

    if embedding == "X_umap":
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
    elif embedding == "X_pca":
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")

    for spine in ax.spines.values():
        spine.set_visible(False)

    if show_legend:
        marker_scale = max(1.0, 5.0 / dotsize) if dotsize > 0 else 1.0
        ax.legend(
            loc='center left',
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            markerscale=marker_scale
        )


def plot_embedding_panel(
        adata: AnnData,
        cluster_key: str,
        n_cols: int = 5,
        target_feature: Optional[str] = None,
        figsize_factor: Tuple[float, float] = (1.4, 1.4),
        out_dir: Optional[Union[Path, str]] = None,
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        dotsize: float = 1.0,
        color_map: Optional[Union[Dict, list]] = None,
        target_cmap: str = "coolwarm",
        embedding_type: str = "umap",
        show: bool = False
):
    """
    Plot an embedding panel colored by cluster label.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        n_cols (int): Number of columns in the subplot grid.
        target_feature (Optional[str]): If provided, overrides cluster coloring and colors by this `adata.obs` column.
        figsize_factor (Tuple[float, float]): Width and height multiplier per subplot.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
        dotsize (float): Size of the scatter points.
        color_map (Optional[Union[Dict, list]]): Optional custom color dictionary or list.
        target_cmap (str): Colormap to use if `target_feature` is continuous.
        embedding_type (str): Embedding type. One of "umap" or "pca".
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    if embedding_type == "umap":
        embedding = "X_umap"
    elif embedding_type == "pca":
        embedding = "X_pca"
    else:
        raise Exception(f"'{embedding_type}' not supported.")

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories
    is_digit_labels = all(str(e).isdigit() for e in categories)

    n_cats = len(categories)
    rows = math.ceil(n_cats / n_cols)

    fig_width = n_cols * figsize_factor[0]
    fig_height = rows * figsize_factor[1]

    palette = color_map if color_map is not None else COLORS

    target_vals = None
    target_is_numeric = False
    vmin, vmax = None, None
    target_cat_colors = None

    if target_feature is not None:
        target_vals = adata.obs[target_feature]
        target_is_numeric = pd.api.types.is_numeric_dtype(target_vals)

        if target_is_numeric:
            # Get global min/max so color scales match across subplots
            vmin, vmax = target_vals.min(), target_vals.max()
        else:
            # Handle Categorical Target Features using the palette
            target_vals = target_vals.astype('category')
            target_cat_colors = {}
            for idx, t_cat in enumerate(target_vals.cat.categories):
                if isinstance(palette, dict):
                    if t_cat in palette:
                        target_cat_colors[t_cat] = palette[t_cat]
                    elif str(t_cat) in palette:
                        target_cat_colors[t_cat] = palette[str(t_cat)]
                    else:
                        values = list(palette.values())
                        target_cat_colors[t_cat] = values[idx % len(values)]
                else:
                    target_cat_colors[t_cat] = palette[idx % len(palette)]

    pca_coords = adata.obsm[embedding]

    rc_params = {
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "axes.titleweight": "bold",
    }

    with plt.rc_context(rc_params):
        fig, axes = plt.subplots(rows, n_cols, figsize=(fig_width, fig_height), layout="constrained")

        # Edge case: 1x1 grid
        axes = axes.flatten() if rows * n_cols > 1 else [axes]

        for i, ax in enumerate(axes):
            if i >= n_cats:
                ax.axis('off')
                continue

            cat = categories[i]
            mask = (labels == cat)

            # Determine cluster default color in case we aren't using target_feature
            if target_feature is None:
                if isinstance(palette, dict):
                    if cat in palette:
                        c_val = palette[cat]
                    elif str(cat) in palette:
                        c_val = palette[str(cat)]
                    elif str(cat).isdigit() and int(cat) in palette:
                        c_val = palette[int(cat)]
                    else:
                        values = list(palette.values())
                        c_val = values[i % len(values)]
                else:
                    color_idx = int(cat) % len(palette) if is_digit_labels else i % len(palette)
                    c_val = palette[color_idx]

            bg_coords = pca_coords[~mask]
            fg_coords = pca_coords[mask]

            # Background (gray, zorder=1)
            ax.scatter(
                bg_coords[:, 0], bg_coords[:, 1],
                s=dotsize, c="#e0e0e0", edgecolors='none', rasterized=True, zorder=1
            )

            # Foreground (colored, zorder=2)
            if target_feature is not None:
                fg_vals = target_vals[mask]
                if target_is_numeric:
                    # Plot continuous values
                    ax.scatter(
                        fg_coords[:, 0], fg_coords[:, 1],
                        s=dotsize, c=fg_vals, cmap=target_cmap, vmin=vmin, vmax=vmax,
                        edgecolors='none', rasterized=True, zorder=2
                    )
                else:
                    # Plot mapped categorical values
                    c_vals = [target_cat_colors.get(v, "#cccccc") for v in fg_vals]
                    ax.scatter(
                        fg_coords[:, 0], fg_coords[:, 1],
                        s=dotsize, c=c_vals,
                        edgecolors='none', rasterized=True, zorder=2
                    )
            else:
                # Default behavior: Color by cluster key
                ax.scatter(
                    fg_coords[:, 0], fg_coords[:, 1],
                    s=dotsize, c=[c_val], edgecolors='none', rasterized=True, zorder=2
                )

            ax.set_title(str(cat))
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

        if out_dir is not None:
            save_path = Path(out_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            if embedding_type == "umap":
                filename = f"{name}_umap_panel.png" if name else "umap_panel.png"
            elif embedding_type == "pca":
                filename = f"{name}_pca_panel.png" if name else "pca_panel.png"
            fig.savefig(save_path / filename, dpi=dpi, bbox_inches="tight", facecolor="white")
            if not show:
                plt.close(fig)

        if show:
            plt.show()


@handle_sakura_plot
def plot_cluster_mean_heatmap(
        adata: AnnData,
        cluster_key: str,
        ax: plt.Axes,
        xaxis_rotation: int = 90,
        cmap: str = "coolwarm"
):
    """
    Plot a cluster mean heatmap.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        ax (plt.Axes): Axes for plotting.
        xaxis_rotation (int): X-axis label rotation.
        cmap (str): Colormap used for plotting.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories

    means = []
    for cat in categories:
        mask = (labels == cat).values
        subset_X = adata.X[mask]

        if issparse(subset_X):
            cat_mean = np.asarray(subset_X.mean(axis=0)).ravel()
        else:
            cat_mean = subset_X.mean(axis=0)

        means.append(cat_mean)

    cluster_df = pd.DataFrame(
        np.array(means),
        columns=adata.var_names,
        index=categories
    )

    sns.heatmap(cluster_df, cmap=cmap, ax=ax)

    ax.set_xlabel("Marker")
    ax.set_ylabel("Label")
    ax.set_title("Cluster mean heatmap")

    ax.tick_params(axis='x', rotation=xaxis_rotation)
    ax.tick_params(axis='y', rotation=0)


@handle_sakura_plot
def plot_cluster_zscore_mean_heatmap(
        adata: AnnData,
        column_names: List[str],
        cluster_key: str,
        ax: plt.Axes,
        xaxis_rotation: int = 90,
        cmap: str = "coolwarm"
):
    """
    Plot a z-score cluster mean heatmap.

    Args:
        adata (AnnData): Annotated data object.
        column_names (List[str]): Column gene/protein names.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        ax (plt.Axes): Axes for plotting.
        xaxis_rotation (int): X-axis label rotation.
        cmap (str): Colormap used for plotting.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    valid_cols = [c for c in column_names if c in adata.var_names]
    if not valid_cols:
        raise ValueError("column_names are not in adata.var_names.")

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories

    X_sub = adata[:, valid_cols].X
    X_dense = X_sub.toarray() if issparse(X_sub) else X_sub

    # Z-score
    means = np.mean(X_dense, axis=0)
    stds = np.std(X_dense, axis=0)
    stds[stds == 0] = 1.0
    X_zscore = (X_dense - means) / stds

    cluster_means = []
    for cat in categories:
        mask = (labels == cat).values
        cat_mean = np.mean(X_zscore[mask], axis=0)
        cluster_means.append(cat_mean)

    cluster_df = pd.DataFrame(np.array(cluster_means), columns=valid_cols, index=categories)

    sns.heatmap(cluster_df, cmap=cmap, ax=ax)

    ax.set_xlabel("Marker")
    ax.set_ylabel("Label")
    ax.set_title("Z-scored cluster mean heatmap")

    ax.tick_params(axis='x', rotation=xaxis_rotation)
    ax.tick_params(axis='y', rotation=0)


@handle_sakura_plot
def plot_cluster_heatmap_single(
        adata: AnnData,
        ax: plt.Axes,
        title: str,
        vmin: float,
        vmax: float,
        xaxis_rotation: int = 90,
        cmap: str = "coolwarm"
):
    """
    Plot a heatmap for a single cluster's cells.

    Args:
        adata (AnnData): Annotated data object.
        ax (plt.Axes): Axes for plotting.
        title (str): Title for the subplot.
        vmin (float): Global minimum value for the color scale.
        vmax (float): Global maximum value for the color scale.
        xaxis_rotation (int): X-axis label rotation.
        cmap (str): Colormap used for plotting.
    """
    X_dense = adata.X.toarray() if issparse(adata.X) else adata.X
    df = pd.DataFrame(X_dense, columns=adata.var_names)

    sns.heatmap(df, cmap=cmap, ax=ax, vmin=vmin, vmax=vmax, rasterized=True)

    ax.set_title(title)
    # ax.set_xlabel("Marker")
    ax.set_ylabel("Cells")

    ax.tick_params(axis='x', rotation=xaxis_rotation)
    ax.set_yticks([])


def plot_cluster_heatmap(
        adata: AnnData,
        cluster_key: str,
        out_dir: Optional[Union[Path, str]] = None,
        figsize: Tuple[float, float] = (5.0, 5.0),
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        show: bool = False
):
    """
    Generate individual cell-level expression heatmaps for every cluster in the dataset.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        figsize (Tuple[float, float]): Figure size dimensions.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
     """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories

    for cat in categories:
        mask = (labels == cat).values

        adata_sub = adata[mask]

        file_prefix = f"{name}_" if name else ""
        file_name = f"{file_prefix}heatmap_{cat}"

        plot_cluster_heatmap_single(
            adata=adata_sub,
            title=f"Cluster {cat} heatmap",
            vmin=adata.X.min(),
            vmax=adata.X.max(),
            out_dir=out_dir,
            name=file_name,
            figsize=figsize,
            dpi=dpi,
            base_fontsize=base_fontsize,
            show=show
        )


@handle_sakura_plot
def plot_cluster_cell_count(
        adata: AnnData,
        cluster_key: str,
        ax: plt.Axes,
        xaxis_rotation: int = 35
):
    """
    Plot cell count per cluster.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        ax (plt.Axes): Axes for plotting.
        xaxis_rotation (int): X-axis label rotation.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    counts = adata.obs[cluster_key].value_counts().sort_index().reset_index()
    counts.columns = ["Cluster", "Count"]

    sns.barplot(
        data=counts,
        x="Cluster",
        y="Count",
        ax=ax
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Cell Count")

    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels(ax.get_xticklabels(), rotation=xaxis_rotation, ha="right")


@handle_sakura_plot
def plot_spatial_cluster_distribution(
        adata: AnnData,
        cluster_key: str,
        ax: plt.Axes,
        dotsize: float,
        show_legend: bool,
        color_map: Optional[Union[Dict, list]] = None
):
    """
    Plot spatial coordinates of cells.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        ax (plt.Axes): Axes for plotting.
        dotsize (float): Dots size for plotting.
        show_legend (bool): Whether to show legend.
        color_map (Optional[Union[Dict, list]]): Optional custom color dictionary or list.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories
    is_digit_labels = all(str(e).isdigit() for e in categories)

    palette = color_map if color_map is not None else COLORS

    spatial_x = adata.obsm["spatial"][:, 0]
    spatial_y = -adata.obsm["spatial"][:, 1]

    for i, cat in enumerate(categories):
        mask = (labels == cat).values

        if isinstance(palette, dict):
            if cat in palette:
                c_val = palette[cat]
            else:
                color_list = list(palette.values())
                c_val = color_list[i % len(color_list)] if color_list else "#000000"
        else:
            color_idx = int(cat) % len(palette) if is_digit_labels else i % len(palette)
            c_val = palette[color_idx]

        ax.scatter(
            spatial_x[mask],
            spatial_y[mask],
            c=[c_val],
            s=dotsize,
            label=str(cat),
            edgecolors='none',
            rasterized=True
        )

    ax.set_aspect('equal')
    ax.axis('off')

    if show_legend:
        # marker_scale = max(1.0, 5.0 / dotsize) if dotsize > 0 else 1.0
        # ax.legend(
        #     loc='upper center',
        #     bbox_to_anchor=(0.5, -0.02),
        #     fancybox=True,
        #     ncol=4,
        #     frameon=False,
        #     markerscale=marker_scale
        # )
        ax.legend(
            loc='upper left',  # Anchor point of the legend box
            bbox_to_anchor=(1.0, 1.0),  # Place anchor at the top-right outside of the axes
            ncol=1,  # Force a single column
            fancybox=True,
            frameon=False,
            fontsize=6,
            markerscale=6
        )


def plot_spatial_cluster_panel(
        adata: AnnData,
        cluster_key: str,
        n_cols: int = 5,
        figsize_factor: Tuple[float, float] = (1.4, 1.4),
        out_dir: Optional[Union[Path, str]] = None,
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        dotsize: float = 1.0,
        color_map: Optional[Union[Dict, list]] = None,
        show: bool = False
):
    """
    Plot a panel of spatial coordinates of cells colored by cluster label.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        n_cols (int): Number of columns in the subplot grid.
        figsize_factor (Tuple[float, float]): Width and height multiplier per subplot.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
        dotsize (float): Size of the scatter points.
        color_map (Optional[Union[Dict, list]]): Optional custom color dictionary or list.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories
    is_digit_labels = all(str(e).isdigit() for e in categories)

    n_cats = len(categories)
    rows = math.ceil(n_cats / n_cols)

    fig_width = n_cols * figsize_factor[0]
    fig_height = rows * figsize_factor[1]

    palette = color_map if color_map is not None else COLORS

    spatial_x = adata.obsm["spatial"][:, 0]
    spatial_y = -adata.obsm["spatial"][:, 1]

    rc_params = {
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "axes.titleweight": "bold",
    }

    with plt.rc_context(rc_params):
        fig, axes = plt.subplots(rows, n_cols, figsize=(fig_width, fig_height), layout="constrained")

        # Edge case: 1x1 grid
        axes = axes.flatten() if rows * n_cols > 1 else [axes]

        for i, ax in enumerate(axes):
            if i >= n_cats:
                ax.axis('off')
                continue

            cat = categories[i]

            mask = (labels == cat).values

            if isinstance(palette, dict):
                if cat in palette:
                    c_val = palette[cat]
                elif str(cat) in palette:
                    c_val = palette[str(cat)]
                elif str(cat).isdigit() and int(cat) in palette:
                    c_val = palette[int(cat)]
                else:
                    values = list(palette.values())
                    c_val = values[i % len(values)] if values else "#000000"
            else:
                color_idx = int(cat) % len(palette) if is_digit_labels else i % len(palette)
                c_val = palette[color_idx]

            # Background (gray, zorder=1)
            ax.scatter(
                spatial_x[~mask], spatial_y[~mask],
                s=dotsize, c="#e0e0e0", edgecolors='none', rasterized=True, zorder=1
            )

            # Foreground (colored, zorder=2)
            ax.scatter(
                spatial_x[mask], spatial_y[mask],
                s=dotsize, c=[c_val], edgecolors='none', rasterized=True, zorder=2
            )

            ax.set_aspect('equal')
            ax.axis('off')

            ax.set_title(f"{cat} (n={mask.sum()})")

        if out_dir is not None:
            save_path = Path(out_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            filename = f"{name}_spatial_cluster_panel.png" if name else "spatial_cluster_panel.png"
            fig.savefig(save_path / filename, dpi=dpi, bbox_inches="tight", facecolor="white")
            if not show:
                plt.close(fig)

        if show:
            plt.show()


@handle_sakura_plot
def plot_edge_count(
        adata: AnnData,
        cluster_key: str,
        ax: plt.Axes,
        cmap: str = "RdPu",
        annot: bool = False,
        annot_size: float = 8.0
):
    """
    Plot a lower-triangle heatmap of spatial edge counts between cell clusters.

    Args:
        adata (AnnData): Annotated data object.
        cluster_key (str): Column key in `adata.obs` defining cluster labels.
        ax (plt.Axes): Axes for plotting.
        cmap (str): Colormap used for plotting.
        annot (bool): Whether to annotate the cells with their count values.
        annot_size (float): Font size for the annotations.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    labels = adata.obs[cluster_key].values

    # Calculate edge counts
    edge_count_df = _count_edges(adata, labels)

    mask = np.triu(np.ones(edge_count_df.shape, dtype=bool), k=1)

    sns.heatmap(
        edge_count_df,
        annot=annot,
        annot_kws={"size": annot_size},
        cmap=cmap,
        ax=ax,
        mask=mask,
        cbar=False
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Cluster")
    ax.set_title("Edge count")


@handle_sakura_plot
def plot_spatial_graph(
        adata: AnnData,
        ax: plt.Axes,
        dotsize: float,
        linewidth: float = 0.2,
        node_color: str = "#1f77b4",
        edge_color: str = "black"
):
    """
    Plot the spatial neighborhood network graph of cells.

    Args:
        adata (AnnData): Annotated data object.
        ax (plt.Axes): Axes for plotting.
        dotsize (float): Dots size for plotting.
        linewidth (float): Width of the lines (edges).
        node_color (str): Color of the cell nodes.
        edge_color (str): Color of the relation edges.
    """
    if "spatial_connectivities" not in adata.obsp:
        raise KeyError("Spatial relations not found. Please run build_spatial_graph first.")

    x = adata.obsm["spatial"][:, 0]
    y = -adata.obsm["spatial"][:, 1]
    coords = np.column_stack((x, y))
    adj = adata.obsp["spatial_connectivities"]

    adj_upper = triu(adj, k=1).tocoo()
    edges = np.column_stack((adj_upper.row, adj_upper.col))
    segments = coords[edges]

    edge_collection = LineCollection(
        segments,
        colors=edge_color,
        linewidths=linewidth,
        zorder=1,
        rasterized=True
    )
    ax.add_collection(edge_collection)

    ax.scatter(
        x, y,
        s=dotsize,
        c=node_color,
        edgecolors='none',
        zorder=2,
        rasterized=True
    )

    ax.set_aspect('equal')
    ax.axis('off')
    # ax.set_title(f"{name}")


@handle_sakura_plot
def plot_spatial_distribution(
        adata: AnnData,
        target_feature: str,
        ax: plt.Axes,
        dotsize: float,
        cell_idxs: Optional[np.ndarray] = None,
        cmap: str = "coolwarm"
):
    """
    Plot the spatial distribution of a metric (from .obs) or marker expression (from .var_names).

    Args:
        adata (AnnData): Annotated data object.
        target_feature (str): Column name in `adata.obs` OR feature name in `adata.var_names`.
        ax (plt.Axes): Axes for plotting.
        dotsize (float): Dots size for plotting.
        cell_idxs (Optional[np.ndarray]): Specific cell indices to plot. If None, plots all cells.
        cmap (str): Colormap used for plotting.
    """
    if target_feature in adata.obs.columns:
        vals = adata.obs[target_feature].values
    elif target_feature in adata.var_names:
        X_sub = adata[:, target_feature].X
        vals = X_sub.toarray().flatten() if issparse(X_sub) else X_sub.flatten()
    else:
        raise KeyError(f"'{target_feature}' not found in adata.obs or adata.var_names.")

    x = adata.obsm["spatial"][:, 0]
    y = -adata.obsm["spatial"][:, 1]

    if cell_idxs is not None:
        mask = np.zeros(adata.n_obs, dtype=bool)
        mask[cell_idxs] = True

        ax.scatter(
            x[~mask], y[~mask],
            s=dotsize, c="#e0e0e0", edgecolors='none', rasterized=True, zorder=1
        )

        sc = ax.scatter(
            x[mask], y[mask],
            s=dotsize, c=vals[mask], cmap=cmap, edgecolors='none', rasterized=True, zorder=2
        )
    else:
        sc = ax.scatter(
            x, y,
            s=dotsize, c=vals, cmap=cmap, edgecolors='none', rasterized=True
        )

    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f"{target_feature} Distribution")

    cbar = ax.figure.colorbar(sc, ax=ax, orientation='horizontal', fraction=0.046, pad=0.04)
    cbar.ax.tick_params(length=2, width=0.5)


def _split_by_correlation(exp_mtx: np.ndarray, threshold: float = 0.90):
    """
    Threshold correlation for columns to split into high and low column indices.

    Args:
        exp_mtx (np.ndarray): Expression matrix (Cells x Markers).
        threshold (float): Correlation threshold to split the columns.

    Returns:
        tuple: (high_r, low_r) as lists of integer column indices.
    """
    n_cols = exp_mtx.shape[1]

    if n_cols < 2:
        return [], list(range(n_cols))

    corr_matrix = spearmanr(exp_mtx, axis=0)[0]

    if n_cols == 2:
        corr_matrix = np.array([[1.0, corr_matrix], [corr_matrix, 1.0]])

    np.fill_diagonal(corr_matrix, 0.0)

    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

    high_mask = np.abs(corr_matrix) > threshold

    high_r = np.where(high_mask.any(axis=0))[0].tolist()

    low_r = list(set(range(n_cols)) - set(high_r))

    return high_r, low_r


def _split_by_mean_expression(
        exp_mtx: np.ndarray,
        loc: np.ndarray,
        mean_arr: np.ndarray,
        a: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Finds spatial locations of cells that co-express two markers above their respective means.

    Args:
        exp_mtx (np.ndarray): Expression matrix (Cells x Markers).
        loc (np.ndarray): Spatial coordinates array (Cells x 2).
        mean_arr (np.ndarray): Array of mean expression values per marker.
        a (Tuple[int, int]): Tuple of two column indices to compare.

    Returns:
        Tuple[np.ndarray, np.ndarray]: (loc_high, loc_low) numpy arrays of spatial coordinates.
    """
    mask0 = exp_mtx[:, a[0]] > mean_arr[a[0]]
    mask1 = exp_mtx[:, a[1]] > mean_arr[a[1]]

    high_mask = mask0 & mask1

    return loc[high_mask], loc[~high_mask]


def _count_edges(
        adata: AnnData,
        labels: np.ndarray
) -> pd.DataFrame:
    """
    Count the number of edges between clusters.

    Args:
        adata (AnnData): Annotated data object containing edges in `obsp["spatial_connectivities"]`.
        labels (np.ndarray): Array of cluster labels corresponding to cells.

    Returns:
        pd.DataFrame: A lower-triangular adjacency matrix of edge counts between clusters.
    """
    adj_upper = triu(adata.obsp["spatial_connectivities"], k=0).tocoo()
    codes, uniques = pd.factorize(labels, sort=True)
    n_cats = len(uniques)

    valid_edges = (codes[adj_upper.row] >= 0) & (codes[adj_upper.col] >= 0)
    u_valid = adj_upper.row[valid_edges]
    v_valid = adj_upper.col[valid_edges]

    row_idx = np.maximum(codes[u_valid], codes[v_valid])
    col_idx = np.minimum(codes[u_valid], codes[v_valid])

    # Convert 2D coordinates into a 1D flat index for bincount
    linear_idx = (row_idx * n_cats) + col_idx
    counts = np.bincount(linear_idx, minlength=n_cats * n_cats)

    # Reshape back to the 2D cluster x cluster matrix
    edge_count_matrix = counts.reshape((n_cats, n_cats))
    edge_df = pd.DataFrame(edge_count_matrix, columns=uniques, index=uniques)

    return edge_df


def plot_niche_mean_heatmap(
        adata: AnnData,
        niche_key: str,
        xaxis_rotation: int = 90,
        cmap: str = "coolwarm",
        out_dir: Optional[Union[Path, str]] = None,
        figsize: Tuple[float, float] = (7.0, 7.0),
        dpi: int = 300,
        name: Optional[str] = None,
        base_fontsize: float = 8.0,
        show: bool = False
):
    """
    Plot a niche mean heatmap.

    Args:
        adata (AnnData): Annotated data object.
        niche_key (str): Column key in `adata.obs` defining niche cluster labels.
        xaxis_rotation (int): X-axis label rotation.
        cmap (str): Colormap used for plotting.
        out_dir (Optional[Union[Path, str]]): Output directory path.
        figsize (Tuple[float, float]): Figure size dimensions.
        dpi (int): Resolution of the saved image.
        name (Optional[str]): Additional label prefix for the file name.
        base_fontsize (float): Font size for base font.
    """
    if niche_key not in adata.obs:
        raise KeyError(f"'{niche_key}' not found in adata.obs.")

    labels = adata.obs[niche_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype('category')

    categories = labels.cat.categories

    n_distr = adata.obsm["neighbourhood_distr"]

    means = []
    for cat in categories:
        mask = (labels == cat).values
        cat_mean = np.mean(n_distr[mask], axis=0)
        means.append(cat_mean)

    cluster_df = pd.DataFrame(
        np.array(means),
        columns=n_distr.columns,
        index=categories
    )

    rc_params = {
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize,
        "xtick.labelsize": base_fontsize,
        "ytick.labelsize": base_fontsize,
        "axes.titleweight": "bold",
    }

    with plt.rc_context(rc_params):
        g = sns.clustermap(
            cluster_df,
            method='ward',
            cmap=cmap,
            figsize=figsize,
            dendrogram_ratio=(0.1, 0.2),
            cbar_pos=(1.02, 0.8, 0.05, 0.18),
            rasterized=True
        )

        # Apply labels specifically to the heatmap axes
        g.ax_heatmap.set_xlabel("Cell type")
        g.ax_heatmap.set_ylabel("Label")

        # Format ticks dynamically to prevent UserWarnings
        g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=xaxis_rotation, ha="right")
        g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), rotation=0)

        g.figure.suptitle("Niche neighbourhood heatmap", y=1.02)

        if out_dir is not None:
            save_path = Path(out_dir)
            save_path.mkdir(parents=True, exist_ok=True)
            filename = f"{name}_niche_mean_heatmap.png" if name else "niche_mean_heatmap.png"
            g.savefig(save_path / filename, dpi=dpi, bbox_inches="tight")
            if not show:
                plt.close(g.figure)

        if show:
            plt.show()


@handle_sakura_plot
def plot_marker_hexbin(
        adata: AnnData,
        ax: plt.Axes,
        columns: List[str] = None,
        lowess_downsample_size: int = 2000,
        gridsize: int = 35,
        cmap: str = "coolwarm"
):
    """
    Plot a lower-triangle hexbin pairplot of feature intensities with LOWESS trend lines.

    Args:
        adata (AnnData): Annotated data object.
        ax (plt.Axes): Base axes injected by the decorator.
        columns (List[str]): List of `var_names` (genes/markers) to use for comparing. Defaults to None.
        lowess_downsample_size (int): Max cells to sample for the LOWESS trendline calculation.
        gridsize (int): Hexbin grid resolution.
        cmap (str): Colormap for the hexbin density.
    """
    if columns is None:
        valid_cols = adata.var_names
    else:
        valid_cols = [c for c in columns if c in adata.var_names]

    X_sub = adata[:, valid_cols].X
    X_dense = X_sub.toarray() if issparse(X_sub) else X_sub
    df_intensity = pd.DataFrame(X_dense, columns=valid_cols)

    n = len(valid_cols)

    # Convert the injected single ax into a bounding box for an N x N grid
    ax.set_axis_off()
    fig = ax.figure
    gs = ax.get_subplotspec().subgridspec(n, n, wspace=0.1, hspace=0.1)

    # Calculate safe sample size for LOWESS
    sample_size = min(lowess_downsample_size, len(df_intensity))

    # Populate the lower triangle
    for i in range(n):
        for j in range(n):
            if i <= j:
                # Skip upper triangle and diagonal
                continue

            row_name = valid_cols[i]
            col_name = valid_cols[j]

            # Generate the sub-axis within the grid
            sub_ax = fig.add_subplot(gs[i, j])

            # Hexbin (log scale for density)
            sub_ax.hexbin(
                df_intensity[col_name],
                df_intensity[row_name],
                gridsize=gridsize,
                cmap=cmap,
                bins='log',
                mincnt=1,
                rasterized=True  # Keeps vector files small
            )

            # LOWESS Trend Line
            subset = df_intensity[[row_name, col_name]].sample(n=sample_size).sort_values(by=col_name)
            z = sm.nonparametric.lowess(subset[row_name], subset[col_name], frac=0.3)
            sub_ax.plot(z[:, 0], z[:, 1], color='gray', linestyle='--', lw=1.5, alpha=0.9)

            # Fast Spearman Correlation Text
            rho, _ = spearmanr(df_intensity[col_name], df_intensity[row_name])
            sub_ax.text(
                0.95, 0.05, f'ρ = {rho:.2f}',
                transform=sub_ax.transAxes,
                color='black', ha='right', va='bottom', fontsize=10, fontweight='bold'
            )

            # Edge Labeling
            if j == 0:
                sub_ax.set_ylabel(row_name)
            else:
                sub_ax.tick_params(labelleft=False)

            if i == n - 1:
                sub_ax.set_xlabel(col_name)
            else:
                sub_ax.tick_params(labelbottom=False)


@handle_sakura_plot
def plot_marker_ridgeplot(
        adata: AnnData,
        columns: List[str],
        cluster_key: str,
        new_key: str,
        ax: plt.Axes,  # Injected by the decorator
        x_label: Optional[str] = None,
        overlap: float = 1.5
):
    """
    Plot a ridge plot of mean marker expressions across clusters.

    Args:
        adata (AnnData): Annotated data object.
        columns (List[str]): List of valid keys in `adata.var_names` to average.
        cluster_key (str): Column key in `adata.obs` defining clusters.
        new_key (str): Fallback X-axis label when `x_label` is not provided (not stored in `adata.obs`).
        ax (plt.Axes): Base axes injected by the decorator.
        x_label (Optional[str]): Label for the X-axis. Defaults to `column_name`.
        overlap (float): Multiplier for distributions stack/overlap.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"'{cluster_key}' not found in adata.obs.")

    valid_cols = [c for c in columns if c in adata.var_names]
    if not valid_cols:
        raise ValueError("None of the provided columns are in adata.var_names.")

    X_sub = adata[:, valid_cols].X

    vals = np.asarray(X_sub.mean(axis=1)).ravel()

    labels = adata.obs[cluster_key]
    if not isinstance(labels.dtype, pd.CategoricalDtype):
        labels = labels.astype("category")

    categories = labels.cat.categories

    # KDE
    x_min, x_max = vals.min(), vals.max()
    x_range = np.linspace(x_min - 0.5, x_max + 0.5, 500)

    densities = []
    for cat in categories:
        cat_vals = vals[labels == cat]
        # Return a flat line if low variance
        if len(cat_vals) > 1 and cat_vals.std() > 1e-6:
            kde = gaussian_kde(cat_vals)
            y = kde(x_range)
        else:
            y = np.zeros_like(x_range)
        densities.append(y)

    # Find the highest peak across all categories to scale the offset step
    global_max = max((y.max() for y in densities if y.any()), default=1.0)
    offset_step = global_max / overlap

    yticks = []
    yticklabels = []

    # Ridges
    for i, (cat, y_density) in enumerate(zip(categories, densities)):
        base_y = (len(categories) - 1 - i) * offset_step
        z = i

        # Shaded density fill
        ax.fill_between(x_range, base_y, base_y + y_density, color="cornflowerblue", alpha=0.8, zorder=z, lw=0)

        # Topline
        ax.plot(x_range, base_y + y_density, color="black", lw=1.2, zorder=z)

        # Baseline
        ax.plot(x_range, np.full_like(x_range, base_y), color="black", lw=0.5, zorder=z)

        yticks.append(base_y)
        yticklabels.append(str(cat))

    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.set_xlabel(x_label if x_label else new_key)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)


@handle_sakura_plot
def plot_correlation(
        adata: AnnData,
        feat_i: List[str],
        feat_j: List[str],
        ax: plt.Axes,
        n_col: int = 5,
        method: str = "spearman",
        dotsize: float = 2.0,
        alpha: float = 0.5,
        color: str = "#1f77b4"
):
    """
    Plot pairwise correlation scatterplots for all combinations of features in feat_i and feat_j.

    Args:
        adata (AnnData): Annotated data object.
        feat_i (List[str]): List of features for the X-axis (from adata.obs or adata.var_names).
        feat_j (List[str]): List of features for the Y-axis (from adata.obs or adata.var_names).
        ax (plt.Axes): Base axes injected by the decorator.
        n_col (int): Maximum number of columns in the subplot grid.
        method (str): Correlation method to use ('pearson' or 'spearman').
        dotsize (float): Size of the scatter points.
        alpha (float): Transparency of the scatter points.
        color (str): Color of the scatter points.
    """
    if not feat_i or not feat_j:
        raise ValueError("feat_i and feat_j must contain at least one feature.")

    if method.lower() not in ["pearson", "spearman"]:
        raise ValueError("Method must be either 'pearson' or 'spearman'.")

    def _extract_feature(feat: str) -> np.ndarray:
        if feat in adata.obs.columns:
            return np.asarray(adata.obs[feat].values, dtype=float)
        elif feat in adata.var_names:
            x_sub = adata[:, feat].X
            return x_sub.toarray().flatten() if issparse(x_sub) else np.asarray(x_sub).flatten()
        else:
            raise KeyError(f"Feature '{feat}' not found in adata.obs or adata.var_names.")

    # Pre-cache data to avoid redundant sparse matrix slicing
    unique_feats = set(feat_i).union(set(feat_j))
    data_cache = {feat: _extract_feature(feat) for feat in unique_feats}

    combinations = list(itertools.product(feat_i, feat_j))
    n_plots = len(combinations)

    n_col = min(n_col, n_plots)
    n_rows = int(np.ceil(n_plots / n_col))

    # Transform the injected ax into a grid
    ax.set_axis_off()
    fig = ax.figure
    gs = ax.get_subplotspec().subgridspec(n_rows, n_col, wspace=0.4, hspace=0.4)

    for idx, (f_i, f_j) in enumerate(combinations):
        r_idx = idx // n_col
        c_idx = idx % n_col

        sub_ax = fig.add_subplot(gs[r_idx, c_idx])

        x = data_cache[f_i]
        y = data_cache[f_j]

        sub_ax.scatter(
            x, y,
            s=dotsize, c=color, alpha=alpha,
            edgecolors='none', rasterized=True
        )

        valid_mask = ~np.isnan(x) & ~np.isnan(y)

        stat_prefix = "r" if method.lower() == "pearson" else "ρ"

        if valid_mask.sum() > 1:
            if method.lower() == "pearson":
                r_val, p_val = pearsonr(x[valid_mask], y[valid_mask])
            else:
                r_val, p_val = spearmanr(x[valid_mask], y[valid_mask])

            p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.3f}"
            text_str = f"{stat_prefix} = {r_val:.2f}\n{p_str}"
        else:
            text_str = f"{stat_prefix} = N/A\np = N/A"

        sub_ax.text(
            0.95, 0.95, text_str,
            transform=sub_ax.transAxes,
            ha='right', va='top',
            fontsize=9, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.85)
        )

        sub_ax.set_xlabel(f_i)
        sub_ax.set_ylabel(f_j)
        sub_ax.spines['top'].set_visible(False)
        sub_ax.spines['right'].set_visible(False)