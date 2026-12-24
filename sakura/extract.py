"""
Extracting files for spatial proteomic studies.

Functions:
    extract_mcd_for_imc()

Copyright (c) 2026 Eric Lee
"""
import os
import re
from io import BytesIO
from typing import Union
from pathlib import Path
import pandas as pd
from readimc import MCDFile
import tifffile
import xtiff
from xml.etree import ElementTree as ET


def extract_mcd_for_imc(
        in_dir: Union[str, Path],
        out_dir: Union[str, Path]
) -> None:
    """
    Extracts the panel and tiff files from MCD files.

    Args:
        in_dir (Path): Directory containing the source files.
        out_dir (Path): Directory where the results will be saved.

    Returns:
        None
    """
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)

    # Create output directory
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all paths of files in directory
    file_list = list(in_dir.rglob("*.mcd"))

    # Iteratively extract tiff files and its panel
    for mcd_path in file_list:
        file_name = os.path.basename(mcd_path)

        print(f"Processing {file_name}")

        _extract_panel_from_mcd(mcd_path, out_dir)

        _extract_tiffs_from_mcd(mcd_path, out_dir)


def _extract_panel_from_mcd(
        mcd_file: Union[str, Path],
        out_dir: Union[str, Path]
) -> None:
    """
    Extracting panel file from MCD file.
    """
    with MCDFile(mcd_file) as MCD_handle:
        panel_df = pd.DataFrame(
            [MCD_handle.slides[0].acquisitions[0].channel_names, MCD_handle.slides[0].acquisitions[0].channel_labels]).T

        panel_df.columns = ["Metal Tag", "Target"]

        panel_df.to_csv(Path(out_dir) / "panel.csv", index=False)


def _extract_tiffs_from_mcd(
        mcd_file: Union[str, Path],
        out_dir: Union[str, Path]
) -> None:
    """
    Extracting tiff files from MCD file.
    """
    with MCDFile(mcd_file) as MCD_handle:
        used_names = set()
        for slide in MCD_handle.slides:
            for acquisition in slide.acquisitions:
                try:
                    raw_desc = (acquisition.description or "").strip()
                    safe_desc = re.sub(r'[<>:"/\\|?*]+', "_", raw_desc).strip(" ._")
                    if safe_desc:
                        base_name = f"{Path(mcd_file).stem}_{safe_desc}"
                        if base_name in used_names:
                            base_name = f"{base_name}_s{slide.id}_a{acquisition.id}"
                    else:
                        base_name = f"{Path(mcd_file).stem}_s{slide.id}_a{acquisition.id}"
                    used_names.add(base_name)

                    img = MCD_handle.read_acquisition(acquisition)
                    out_path = Path(out_dir) / f"{base_name}.ome.tiff"

                    # Build OME-XML expecting TZCYXS shape, but write the (C, Y, X) array
                    # directly via tifffile to avoid xtiff 0.7.x + tifffile 2026.x writing
                    # 6D TZCYXS arrays as (Y, 1) pages.
                    img_6d = img.reshape(1, 1, *img.shape, 1)
                    ome_xml = _get_acquisition_ome_xml(
                        img_6d,
                        out_path.name,
                        acquisition.channel_labels,
                        False,
                        None,
                        None,
                        channel_fluors=acquisition.channel_names,
                    )
                    with BytesIO() as buf:
                        ome_xml.write(buf, encoding="utf-8", xml_declaration=True)
                        description = buf.getvalue()

                    big_tiff = img.nbytes > (2**32 - 2**25)
                    with tifffile.TiffWriter(out_path, bigtiff=big_tiff, byteorder="<") as writer:
                        writer.write(
                            data=img,
                            photometric="MINISBLACK",
                            description=description,
                            software="xtiff",
                            metadata=None,
                        )

                except Exception as e:
                    raise Exception(f"Error reading acquisition {acquisition.id} from file {MCD_handle.path.name}: {e}")


def _get_acquisition_ome_xml(
        img,
        image_name,
        channel_names,
        big_endian,
        pixel_size,
        pixel_depth,
        channel_fluors=None,
        **ome_xml_kwargs
) -> ET.ElementTree:
    """
    Build standard OME-XML metadata with channel metal tags stored in `Fluor`.
    """
    element_tree = xtiff.get_ome_xml(img, image_name, channel_names, big_endian, pixel_size, pixel_depth,
                                     **ome_xml_kwargs)

    if channel_fluors is not None:
        assert len(channel_fluors) == img.shape[2]

        channel_elems = element_tree.findall("./Image/Pixels/Channel")

        assert channel_elems is not None and len(channel_elems) == img.shape[2]

        for channel_elem, channel_fluor in zip(channel_elems, channel_fluors):
            channel_elem.set("Fluor", channel_fluor)

    return element_tree
