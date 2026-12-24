"""
Segmenting cells.

Functions:
    run_cellpose_segmentation()

Copyright (c) 2026 Eric Lee
"""
import os
import traceback
import concurrent.futures
import multiprocessing
from typing import Union, Dict, Any, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import skimage.io as skio
from skimage.measure import regionprops_table
from skimage.segmentation import relabel_sequential, mark_boundaries


# os.environ["OMP_NUM_THREADS"] = "1"
_WORKER_CELLPOSE_MODEL = None
_WORKER_CELLPOSE_NAME = None
# _WORKER_MESMER_APP = None

def run_cellpose_segmentation(
        nuclear_channel: list[int],
        cytoplasm_channels: list[int],
        in_dir: Union[str, Path],
        out_dir: Union[str, Path],
        pretrained_model: str = 'cpsam_v2',
        diameter: float = None,
        flow_threshold: float = 0.4,
        cellprob_threshold: float = 0.0,
        kernel_size: int = 3,
        plot_mask: bool = False,
        plot_overlay: bool = False,
        plot_qc: bool = False,
        output_pred_df: bool = False,
        max_workers: int = max(1, multiprocessing.cpu_count() - 2)
) -> None:
    """
    Run cellpose concurrently across multiple FOVs.

    Note:
        A 'panel.csv' file is required with a column named 'Target'.

    Args:
        nuclear_channel (list[int]): Channel numbers for nuclear segmentation.
        cytoplasm_channels (list[int]): Channel numbers for cytoplasm segmentation.
        in_dir (Path): Directory containing the TIFF files.
        out_dir (Path): Directory where results will be saved.
        pretrained_model (str): Name of pretrained model ("cpdino", "cpsam_v2") or path to pretrained cellpose model. Default is "cpsam_v2".
        diameter (float): Diameters are used to rescale the image to 30 pix cell diameter. Default: None.
        flow_threshold (float): Flow threshold. Default is 0.4.
        cellprob_threshold (float): Pixels with value above threshold kept for masks, decrease to find more and larger masks. Default is 0.0.
        kernel_size (int, optional): Kernel size. Default is 3.
        plot_mask (bool, optional): Whether to output the segmentation mask plots. Default is False.
        plot_overlay (bool, optional): Whether to output the segmentation overlay plots. Default is False.
        plot_qc (bool, optional): Whether to output a multi-panel segmentation QC figure per FOV. Default is False.
        output_pred_df (bool, optional): Whether to store and save the prediction dataframe. Default is False.
        max_workers (int, optional): Maximum number of concurrent workers.

    Returns:
        None
    """
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    panel = _load_panel(in_dir)

    # Gather all images with the proper file format
    image_paths = list(in_dir.rglob("*.tif")) + list(in_dir.rglob("*.tiff"))

    exp_dfs = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all FOVs as asynchronous tasks
        futures = {
            executor.submit(
                run_cellpose_segmentation_single,
                img_path, roi, panel, nuclear_channel, cytoplasm_channels, out_dir,
                pretrained_model, diameter, flow_threshold, cellprob_threshold,
                kernel_size, plot_mask, plot_overlay, plot_qc, output_pred_df
            ): img_path for roi, img_path in enumerate(image_paths, start=1)
        }

        # Collect results as they complete
        for future in concurrent.futures.as_completed(futures):
            img_path = futures[future]

            try:
                result_df = future.result()

                exp_dfs.append(result_df)

            except Exception as exc:
                print(f"FOV {os.path.basename(img_path)} generated an exception: {exc}")
                traceback.print_exception(type(exc), exc, exc.__traceback__)

    if not exp_dfs:
        raise RuntimeError(f"No FOVs were successfully segmented from '{in_dir}'.")

    final_df = pd.concat(exp_dfs, ignore_index=True)

    final_df.to_parquet(out_dir / "measurements.parquet", index=False)


def run_cellpose_segmentation_single(
        image_path: Path,
        roi: int,
        panel: dict,
        nuclear_channel: list[int],
        cytoplasm_channels: list[int],
        out_dir: Union[str, Path],
        pretrained_model: str = 'cpsam_v2',
        diameter: float = None,
        flow_threshold: float = 0.4,
        cellprob_threshold: float = 0.0,
        kernel_size: int = 3,
        plot_mask: bool = False,
        plot_overlay: bool = False,
        plot_qc: bool = False,
        output_pred_df: bool = False,
) -> pd.DataFrame:
    """
    Run cellpose segmentation on a single FOV.
    """
    out_dir = Path(out_dir)
    file_name = os.path.basename(image_path)
    print(f"Processing {file_name}")

    # Read image directly by TIFF pages (bypasses fragile OME-series reshaping in newer tifffile)
    if image_path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(image_path, is_ome=False) as tif:
            if len(tif.pages) > 1:
                img = np.stack([page.asarray() for page in tif.pages], axis=0)
            else:
                img = tif.pages[0].asarray()
        if img.ndim > 3:
            img = np.squeeze(img)
    else:
        img = skio.imread(image_path)

    # Remove noise
    nuclei, cytoplasm = _image_denoise(img, nuclear_channel, cytoplasm_channels, kernel_size)

    # 3-channel input (H, W, 3) for Cellpose 4 (cpsam_v2): [cytoplasm, nuclei, zeros]
    x = np.stack([cytoplasm, nuclei, np.zeros_like(nuclei)], axis=-1)

    # Segment
    seg_pred = _run_cellpose_app(x,
                                 pretrained_model=pretrained_model,
                                 diameter=diameter,
                                 flow_threshold=flow_threshold,
                                 cellprob_threshold=cellprob_threshold)

    # Optional: plot segmentation mask
    if plot_mask:
        skio.imsave(out_dir / f"{file_name}_mask.tiff", seg_pred.astype(np.float32), check_contrast=False)

    # Optional: plot segmentation channel overlay
    if plot_overlay:
        _plot_cellpose_overlay(x, seg_pred, out_dir,
                               name=f"{pretrained_model}_diam{diameter}_flow{flow_threshold}_{file_name}")

    # Optional: plot multi-panel segmentation QC figure
    if plot_qc:
        _plot_segmentation_qc(
            nuclei=nuclei,
            cytoplasm=cytoplasm,
            seg_pred=seg_pred,
            out_dir=out_dir,
            name=f"{pretrained_model}_diam{diameter}_flow{flow_threshold}_{file_name}_qc",
        )

    # Optional: output the prediction to csv
    if output_pred_df:
        pd.DataFrame(seg_pred).to_csv(out_dir / f"{file_name}_cellpose_pred.csv", index=False)

    return _create_measurements_df(img, seg_pred, panel, file_name, roi)


def _run_cellpose_app(
        x: np.ndarray,
        pretrained_model: str = 'cpsam_v2',
        diameter: float = None,
        flow_threshold: float = 0.4,
        cellprob_threshold: float = 0.0
) -> np.ndarray:
    """
    Runs Cellpose inference on CPU (caches model per worker process).
    """
    global _WORKER_CELLPOSE_MODEL, _WORKER_CELLPOSE_NAME
    if _WORKER_CELLPOSE_MODEL is None or _WORKER_CELLPOSE_NAME != pretrained_model:
        from cellpose import models

        _WORKER_CELLPOSE_MODEL = models.CellposeModel(gpu=False, pretrained_model=pretrained_model)
        _WORKER_CELLPOSE_NAME = pretrained_model

    # Cellpose 4.x no longer requires explicit channels=[cyto, nuc].
    # Newer Cellpose versions may return the masks ndarray directly instead of a tuple.
    result = _WORKER_CELLPOSE_MODEL.eval(
        x,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold
    )
    masks = result[0] if isinstance(result, tuple) else result

    return masks


def _plot_cellpose_overlay(
        x: np.ndarray,
        seg_pred: np.ndarray,
        out_dir: Union[str, Path],
        name: str,
) -> None:
    """
    Plots an overlay of the prediction mask over the original composite image.
    """
    # Create an RGB representation in [0, 1]: Nuclei -> Blue, Cyto -> Green
    rgb_image = np.zeros((x.shape[0], x.shape[1], 3), dtype=np.float32)
    rgb_image[:, :, 1] = np.clip(x[:, :, 0], 0.0, 1.0)  # Cytoplasm
    rgb_image[:, :, 2] = np.clip(x[:, :, 1], 0.0, 1.0)  # Nuclei

    # Draw red boundaries around cells
    overlay = mark_boundaries(rgb_image, seg_pred, color=(1, 0, 0), mode='thick')

    plt.figure(figsize=(7, 7))
    plt.imshow(overlay)
    plt.axis('off')
    plt.tight_layout()

    plt.savefig(out_dir / f"{name}.png", dpi=150)
    plt.clf()
    plt.close()


def _plot_segmentation_qc(
        nuclei: np.ndarray,
        cytoplasm: np.ndarray,
        seg_pred: np.ndarray,
        out_dir: Union[str, Path],
        name: str,
        crop_size: int = 100,
        crop_center: Optional[tuple[int, int]] = None,
        outline_color: str = "#1e90ff",
        linewidth: float = 0.6,
        dpi: int = 200,
) -> Path:
    """
    Generate a clean segmentation QC figure showing full-FOV and zoomed DNA with thin blue outlines.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    from skimage.measure import find_contours, regionprops

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{name}.png"

    mask = seg_pred.astype(np.int32, copy=False)
    h, w = mask.shape
    half = min(crop_size, h, w) // 2

    nuc = np.clip(nuclei.astype(np.float32), 0.0, 1.0)

    # Pick densest crop region if not specified
    if crop_center is None:
        fg = (mask > 0).astype(np.float32)
        win = max(1, 2 * half)
        integral = cv2.boxFilter(fg, ddepth=-1, ksize=(win, win), normalize=True)
        y_lo, y_hi = half, max(half + 1, h - half)
        x_lo, x_hi = half, max(half + 1, w - half)
        sub = integral[y_lo:y_hi, x_lo:x_hi]
        ry, rx = np.unravel_index(np.argmax(sub), sub.shape)
        cy, cx = y_lo + ry, x_lo + rx
    else:
        cy, cx = crop_center
        cy = int(np.clip(cy, half, max(half, h - half)))
        cx = int(np.clip(cx, half, max(half, w - half)))

    y0, y1 = cy - half, cy + half
    x0, x1 = cx - half, cx + half

    # Summary stats
    unique_lbls, counts = np.unique(mask, return_counts=True)
    areas = counts[unique_lbls > 0]
    n_cells = len(areas)
    med_area = float(np.median(areas)) if n_cells > 0 else 0.0
    coverage_pct = 100.0 * float(np.mean(mask > 0))

    # Draw thin sub-pixel vector contours per cell using bbox slicing + LineCollection
    def _draw_contours(ax: plt.Axes, m: np.ndarray, lw: float) -> None:
        segments = []
        mh, mw = m.shape
        for prop in regionprops(m):
            r0, c0, r1, c1 = prop.bbox
            pr0, pc0 = max(0, r0 - 1), max(0, c0 - 1)
            pr1, pc1 = min(mh, r1 + 1), min(mw, c1 + 1)
            sub_bin = (m[pr0:pr1, pc0:pc1] == prop.label).astype(np.uint8)
            for contour in find_contours(sub_bin, 0.5):
                segments.append(np.column_stack((contour[:, 1] + pc0, contour[:, 0] + pr0)))
        if segments:
            ax.add_collection(LineCollection(segments, colors=outline_color, linewidths=lw))

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")

    ax_full.imshow(nuc, cmap="gray", vmin=0.0, vmax=1.0)
    _draw_contours(ax_full, mask, lw=linewidth * 0.6)
    ax_full.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.2, edgecolor="yellow", facecolor="none"))
    ax_full.set_title("Full FOV (DNA + outlines)", fontsize=10, fontweight="bold")
    ax_full.axis("off")

    ax_zoom.imshow(nuc[y0:y1, x0:x1], cmap="gray", vmin=0.0, vmax=1.0)
    _draw_contours(ax_zoom, mask[y0:y1, x0:x1], lw=linewidth * 1.4)
    ax_zoom.set_title(f"Zoom {x1 - x0}×{y1 - y0} px (DNA + outlines)", fontsize=10, fontweight="bold")
    ax_zoom.axis("off")

    fig.savefig(save_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return save_path


def _load_panel(
        in_dir: Union[Path, str]
) -> Dict[Any, int]:
    """
    Get the marker and its corresponding channel/index in the panel.
    """
    panel_df = pd.read_csv(in_dir / "panel.csv")

    return {name: int(index) for name, index in zip(panel_df['Target'], panel_df.index)}


def _image_denoise(
        img: np.ndarray,
        nuclear_channel: list[int],
        cytoplasm_channels: list[int],
        kernel_size: int,
        clip_percentile: float = 99.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Remove salt and pepper noise, percentile-clip hot pixels, and normalize channels to [0, 1].
    """
    if not isinstance(kernel_size, int) or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be an odd integer")

    def _process_channel(ch_idx: int) -> np.ndarray:
        """Helper to filter and percentile-normalized scale a single image channel."""
        channel = img[ch_idx, :, :]
        if channel.dtype not in (np.uint8, np.uint16, np.float32):
            channel = channel.astype(np.float32)
        filtered = cv2.medianBlur(channel, kernel_size) if kernel_size > 1 else channel

        min_val = np.min(filtered)
        high_val = np.percentile(filtered, clip_percentile)

        if np.isclose(min_val, high_val):
            return np.zeros_like(filtered, dtype=np.float32)

        return np.clip((filtered - min_val) / (high_val - min_val), 0.0, 1.0).astype(np.float32)

    def _combine_channels(ch_idxs: list[int]) -> np.ndarray:
        combined = np.zeros(img.shape[1:], dtype=np.float32)
        for i in ch_idxs:
            combined += _process_channel(i)
        high_val = np.percentile(combined, 99.8)
        return np.clip(combined / high_val, 0.0, 1.0) if high_val > 0 else combined

    nuclei = _combine_channels(nuclear_channel)
    cytoplasm = _combine_channels(cytoplasm_channels)

    return nuclei, cytoplasm


def _create_measurements_df(
        image: np.ndarray,
        mask: np.ndarray,
        panel_info: dict,
        image_name: str,
        roi_number: int
) -> pd.DataFrame:
    """
    Process a single image and its mask and returns a DataFrame.
    """
    # Ensure the mask is valid for regionprops analysis
    if not np.issubdtype(mask.dtype, np.integer):
        mask = mask.astype(int)

    # Map disjoint labels to sequential integers, keeping 0 as background
    mask = relabel_sequential(mask)[0]

    props = _add_geometric_measurements(mask)

    # Create base dataframe with geometric and metadata
    df = pd.DataFrame({
        'Image': image_name,
        'ROI': roi_number,
        'Centroid X px': props['centroid-1'],
        'Centroid Y px': props['centroid-0'],
        'Cell: Area': props['area'],
        'Cell: Perimeter': props['perimeter'],
        'Cell: Circularity': props['circularity'],
        'Cell: Max caliper': props['major_axis_length'],
        'Cell: Min caliper': props['minor_axis_length'],
        'Cell: Eccentricity': props['eccentricity'],
    })

    # Vectorized string concatenation bypasses the slow df.apply loop
    df['Object ID'] = [f"roi{roi_number}_{lbl}" for lbl in props['label']]

    # Reorder columns to bring IDs to the front
    columns = ['Image', 'Object ID', 'ROI'] + [col for col in df.columns if col not in ['Image', 'Object ID', 'ROI']]

    df = df[columns]

    return _add_intensity_measurements(df, mask, image, panel_info)


def _add_geometric_measurements(
        mask: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Calculate geometric properties.
    """
    props = regionprops_table(
        mask,
        properties=(
            'label', 'centroid', 'area', 'perimeter',
            'eccentricity', 'major_axis_length', 'minor_axis_length'
        )
    )

    perim_sq = props['perimeter'] ** 2

    props['circularity'] = np.divide(
        4 * np.pi * props['area'],
        perim_sq,
        out=np.zeros_like(props['area'], dtype=float),
        where=perim_sq != 0
    )

    return props


def _add_intensity_measurements(
        df: pd.DataFrame,
        mask: np.ndarray,
        image: np.ndarray,
        panel_info: dict
) -> pd.DataFrame:
    """
    Add intensity measurements for each marker to the base DataFrame.
    """
    def intensity_std(regionmask: np.ndarray, intensity_image: np.ndarray) -> np.ndarray:
        return np.std(intensity_image[regionmask], axis=0)

    intensity_image = np.moveaxis(image, 0, -1)

    # Process all multiplexed channels in a single C-level execution
    # Note: intensity_std passed via extra_properties for scikit-image<0.20 (deepcell==0.12.6) compatibility
    props = regionprops_table(
        mask,
        intensity_image=intensity_image,
        properties=('intensity_mean', 'intensity_max', 'intensity_min'),
        extra_properties=(intensity_std,)
    )

    # Map the returned multichannel arrays back to the panel names
    intensity_data = {}

    for marker, channel_index in panel_info.items():
        intensity_data[f'Cell: {marker} mean'] = props[f'intensity_mean-{channel_index}']

        intensity_data[f'Cell: {marker} std dev'] = props[f'intensity_std-{channel_index}']

        intensity_data[f'Cell: {marker} max'] = props[f'intensity_max-{channel_index}']

        intensity_data[f'Cell: {marker} min'] = props[f'intensity_min-{channel_index}']

    intensity_df = pd.DataFrame(intensity_data)

    return pd.concat([df, intensity_df], axis=1)
