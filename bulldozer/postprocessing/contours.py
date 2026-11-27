#!/usr/bin/env python
#
# Copyright (c) 2022-2026 Centre National d'Etudes Spatiales (CNES).
#
# This file is part of Bulldozer
# (see https://github.com/CNES/bulldozer).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This module is used to generate contour maps.
"""

import ctypes as ct
import ctypes.util
import os
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from bulldozer.eomultiprocessing.bulldozer_manager import BulldozerContextManager
from bulldozer.utils.bulldozer_logger import Runtime, logger


def _load_gdal() -> ct.CDLL:
    """
    Load the native GDAL library, preferring Rasterio's GDAL.
    """
    root = Path(rasterio.__file__).resolve().parent.parent

    candidates: list[Path] = []
    for directory in (root / "rasterio.libs",):
        if directory.is_dir():
            for pattern in ("libgdal*.so*", "libgdal*.dylib", "*gdal*.dll"):
                candidates.extend(directory.glob(pattern))

    if candidates:
        return ct.CDLL(str(sorted(candidates)[0]))

    # Rasterio may use the system GDAL installation.
    library = ctypes.util.find_library("gdal")
    if library:
        return ct.CDLL(library)

    logger.error("GDAL native library not found")
    raise OSError("GDAL native library not found")


def _gdal_api(gdal: ct.CDLL) -> dict[str, Any]:
    """
    Configure ctypes signatures for the GDAL/OGR C API.
    """
    P = ct.c_void_p
    CI = ct.c_int
    D = ct.c_double
    S = ct.c_char_p

    def bind(name: str, restype: Any, *argtypes: Any) -> Any:
        func = getattr(gdal, name)
        func.restype = restype
        func.argtypes = list(argtypes)
        return func

    return {
        "register": bind("GDALAllRegister", None),
        "close": bind("GDALClose", None, P),
        "driver": bind("GDALGetDriverByName", P, S),
        "create": bind("GDALCreate", P, P, S, CI, CI, CI, CI, P),
        "add_band": bind("GDALAddBand", CI, P, CI, P),
        "band": bind("GDALGetRasterBand", P, P, CI),
        "set_transform": bind("GDALSetGeoTransform", CI, P, ct.POINTER(D)),
        "set_projection": bind("GDALSetProjection", CI, P, S),
        "set_nodata": bind("GDALSetRasterNoDataValue", CI, P, D),
        "layer": bind("GDALDatasetCreateLayer", P, P, S, P, CI, P),
        "field": bind("OGR_Fld_Create", P, S, CI),
        "destroy_field": bind("OGR_Fld_Destroy", None, P),
        "add_field": bind("OGR_L_CreateField", CI, P, P, CI),
        "srs_create": bind("OSRNewSpatialReference", P, S),
        "srs_destroy": bind("OSRDestroySpatialReference", None, P),
        "contour": bind("GDALContourGenerate", CI, P, D, D, CI, ct.POINTER(D), CI, D, P, CI, CI, P, P),
    }


def get_gdal_data() -> str:
    """
    Locate the GDAL auxiliary data directory.
    """
    rasterio_dir = Path(rasterio.__file__).resolve().parent

    candidates = [
        rasterio_dir / "gdal_data",
        rasterio_dir.parent / "share" / "gdal",
        Path("/usr/share/gdal"),
        Path("/usr/local/share/gdal"),
    ]

    for path in candidates:
        if (path / "tms_NZTM2000.json").is_file():
            return str(path)

    logger.error("GDAL_DATA directory not found")
    raise OSError("GDAL_DATA directory not found")


def configure_gdal_environment() -> None:
    """
    Configure the GDAL environment.
    """
    # Avoid invalid empty thread configuration
    if os.environ.get("GDAL_NUM_THREADS") == "":
        os.environ.pop("GDAL_NUM_THREADS")

    # Configure GDAL auxiliary data
    if not os.environ.get("GDAL_DATA"):
        os.environ["GDAL_DATA"] = get_gdal_data()


def generate_contours_method(
    dtm: np.ndarray,
    output_path: str | Path,
    profile: dict,
    interval: float = 10.0,
    nodata: float | None = None,
) -> None:
    """
    Generate contour lines from a DTM using native GDAL ctypes.

    Args:
        dtm: Processed 2D DTM array.
        output_path: Output GeoPackage path.
        profile: Rasterio profile containing transform and CRS.
        interval: Contour interval in elevation units.
        nodata: NoData value of the DTM.
    """

    output_path = Path(output_path).resolve()

    if output_path.suffix.lower() != ".gpkg":
        logger.error("Contour output must be a .gpkg file")

    if not np.isfinite(interval) or interval <= 0:
        logger.error("Contour interval must be positive")

    if dtm.ndim != 2:
        logger.error("DTM must be a 2D array")

    if profile.get("transform") is None:
        logger.error("Raster transform is required")

    if profile.get("crs") is None:
        logger.error("Raster CRS is required")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    configure_gdal_environment()

    gdal = _load_gdal()
    api = _gdal_api(gdal)
    api["register"]()

    height, width = dtm.shape

    src_handle = None
    dst_handle = None
    srs_handle = None
    success = False
    output_created = False

    try:
        # Create an empty in-memory GDAL dataset.
        mem_driver = api["driver"](b"MEM")
        if not mem_driver:
            logger.error("GDAL MEM driver unavailable")

        # GDT_Unknown = 0
        src_handle = api["create"](
            mem_driver,
            b"",
            width,
            height,
            0,
            0,
            None,
        )

        if not src_handle:
            logger.error("Cannot create in-memory DTM")

        # Attach the existing NumPy buffer directly to GDAL.
        # GDAL does not own or copy this memory.
        options = (
            f"DATAPOINTER={dtm.ctypes.data}".encode("ascii"),
            f"PIXELOFFSET={dtm.strides[1]}".encode("ascii"),
            f"LINEOFFSET={dtm.strides[0]}".encode("ascii"),
        )

        # GDAL string list (char **), NULL-terminated.
        option_list = (ct.c_char_p * (len(options) + 1))(
            *options,
            None,
        )

        # GDT_Float32 = 6
        if (
            api["add_band"](
                src_handle,
                6,
                ct.cast(option_list, ct.c_void_p),
            )
            != 0
        ):
            logger.error("Cannot attach NumPy DTM to GDAL memory")

        band = api["band"](src_handle, 1)
        if not band:
            logger.error("Cannot access DTM band")

        # Set geotransform.
        transform = profile["transform"]
        geotransform = (ct.c_double * 6)(*transform.to_gdal())

        if api["set_transform"](src_handle, geotransform) != 0:
            logger.error("Cannot set DTM geotransform")

        # Set projection.
        crs = rasterio.crs.CRS.from_user_input(profile["crs"])
        projection = crs.to_wkt().encode("utf-8")

        if api["set_projection"](src_handle, projection) != 0:
            logger.error("Cannot set DTM projection")

        # Configure NoData.
        if nodata is not None:
            if api["set_nodata"](band, float(nodata)) != 0:
                logger.error("Cannot set DTM NoData")

        # Create spatial reference.
        srs_handle = api["srs_create"](projection)
        if not srs_handle:
            logger.error("Invalid spatial reference")

        # Create GeoPackage.
        gpkg_driver = api["driver"](b"GPKG")
        if not gpkg_driver:
            logger.error("GPKG driver unavailable")

        if output_path.exists():
            output_path.unlink()

        dst_handle = api["create"](
            gpkg_driver,
            os.fsencode(output_path),
            0,
            0,
            0,
            0,
            None,
        )

        if not dst_handle:
            logger.error("Cannot create GeoPackage")

        output_created = True

        # OGR wkbLineString = 2
        layer = api["layer"](
            dst_handle,
            b"contours",
            srs_handle,
            2,
            None,
        )

        if not layer:
            logger.error("Cannot create contour layer")

        # OGR OFTReal = 2
        field = api["field"](b"elevation", 2)
        if not field:
            logger.error("Cannot create elevation field")

        try:
            if api["add_field"](layer, field, 1) != 0:
                logger.error("Cannot add elevation field")
        finally:
            api["destroy_field"](field)

        # Generate contour lines directly from NumPy memory.
        # Elevation is stored in field index 0.
        error = api["contour"](
            band,
            float(interval),
            0.0,
            0,
            None,
            int(nodata is not None),
            float(nodata) if nodata is not None else 0.0,
            layer,
            -1,
            0,
            None,
            None,
        )

        if error != 0:
            logger.error(f"GDALContourGenerate failed: {error}")

        success = True

    finally:
        # Close GDAL datasets before releasing NumPy memory.
        if dst_handle:
            api["close"](dst_handle)

        if srs_handle:
            api["srs_destroy"](srs_handle)

        if src_handle:
            api["close"](src_handle)

        if not success and output_created and output_path.exists():
            output_path.unlink()

    logger.info(f"Contour map generated: {output_path}")


@Runtime
def generate_contours(
    dtm: np.ndarray,
    dtm_profile: dict,
    nodata: float,
    manager: BulldozerContextManager,
    interval: float = 10.0,
) -> str:
    """
    Generate contour lines from a processed DTM using GDAL.

    Args:
        dtm: DTM to process (numpy array).
        dtm_profile: Profile of the input DTM.
        nodata: DTM NoData value.
        manager: Bulldozer context manager.
        interval: Contour interval in elevation units.
    """
    logger.info("Contour map generation...")

    contours_path = manager.get_path("contours.gpkg", "out")

    # Generate contours directly from the processed DTM.
    generate_contours_method(
        dtm=dtm,
        output_path=contours_path,
        profile=dtm_profile,
        interval=interval,
        nodata=nodata,
    )

    logger.info(f"Contour map saved: {contours_path}")

    return contours_path
