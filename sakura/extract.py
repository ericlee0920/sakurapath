"""
Extracting files for spatial proteomic studies.

Functions:
    extract_mcd_for_imc()

Copyright (c) 2026 Eric Lee
"""
import os
from typing import Union
from pathlib import Path
import pandas as pd
from readimc import MCDFile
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
        for slide in MCD_handle.slides:
            for acquisition in slide.acquisitions:
                try:
                    xtiff.to_tiff(img=MCD_handle.read_acquisition(acquisition),
                                  file=Path(out_dir) / f"{Path(mcd_file).stem}_s{slide.id}_a{acquisition.id}.ome.tiff",
                                  channel_names=acquisition.channel_labels,
                                  ome_xml_fun=_get_acquisition_ome_xml,
                                  channel_fluors=acquisition.channel_names,
                                  xml_metadata=MCD_handle.metadata.replace("\r\n", ""))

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
        xml_metadata=None,
        **ome_xml_kwargs
) -> ET.ElementTree:
    """
    Extracting ome.xml in MCD file.
    """
    element_tree = xtiff.get_ome_xml(img, image_name, channel_names, big_endian, pixel_size, pixel_depth,
                                     **ome_xml_kwargs)

    root_elem = element_tree.getroot()

    root_elem.set("Root", "Sakura")

    if channel_fluors is not None:
        assert len(channel_fluors) == img.shape[2]

        channel_elems = element_tree.findall("./Image/Pixels/Channel")

        assert channel_elems is not None and len(channel_elems) == img.shape[2]

        for channel_elem, channel_fluor in zip(channel_elems, channel_fluors):
            channel_elem.set("Fluor", channel_fluor)

    if xml_metadata is not None:
        structured_annot_elem = ET.SubElement(root_elem, "StructuredAnnotations")

        xml_annot_elem = ET.SubElement(structured_annot_elem, "XMLAnnotation")

        xml_annot_elem.set("ID", "Annotation:0")

        xml_annot_value_elem = ET.SubElement(xml_annot_elem, "Value")

        orig_metadata_elem = ET.SubElement(xml_annot_value_elem, "OriginalMetadata")

        orig_metadata_key_elem = ET.SubElement(orig_metadata_elem, "Key")

        orig_metadata_key_elem.text = "MCD-XML"

        orig_metadata_value_elem = ET.SubElement(orig_metadata_elem, "Value")

        orig_metadata_value_elem.text = xml_metadata

    return element_tree
