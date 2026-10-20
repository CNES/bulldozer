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
import tempfile
from pathlib import Path

import numpy as np
import rasterio

from bulldozer.utils.bulldozer_logger import logger


def _load_gdal():
    """
    Load the native GDAL library, preferring Rasterio's GDAL.
    """
    root = Path(rasterio.__file__).resolve().parent.parent

    candidates = []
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

    raise RuntimeError("GDAL native library not found")


def _gdal_api(gdal):
    """
    Configure ctypes signatures for the GDAL/OGR C API.
    """
    P = ct.c_void_p
    CI = ct.c_int
    D = ct.c_double
    S = ct.c_char_p

    def bind(name, restype, *argtypes):
        func = getattr(gdal, name)
        func.restype = restype
        func.argtypes = list(argtypes)
        return func

    return {
        "register": bind("GDALAllRegister", None),
        "open": bind("GDALOpen", P, S, CI),
        "close": bind("GDALClose", None, P),
        "band": bind("GDALGetRasterBand", P, P, CI),
        "nodata": bind("GDALGetRasterNoDataValue", D, P, ct.POINTER(CI)),
        "projection": bind("GDALGetProjectionRef", S, P),
        "driver": bind("GDALGetDriverByName", P, S),
        "create": bind("GDALCreate", P, P, S, CI, CI, CI, CI, P),
        "layer": bind("GDALDatasetCreateLayer", P, P, S, P, CI, P),
        "field": bind("OGR_Fld_Create", P, S, CI),
        "destroy_field": bind("OGR_Fld_Destroy", None, P),
        "add_field": bind("OGR_L_CreateField", CI, P, P, CI),
        "srs_create": bind("OSRNewSpatialReference", P, S),
        "srs_destroy": bind("OSRDestroySpatialReference", None, P),
        "contour": bind("GDALContourGenerate", CI, P, D, D, CI, ct.POINTER(D), CI, D, P, CI, CI, P, P),
    }


def get_gdal_data():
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

    raise RuntimeError("GDAL_DATA directory not found")


def configure_gdal_environment():
    # Avoid invalid empty thread configuration
    if os.environ.get("GDAL_NUM_THREADS") == "":
        os.environ.pop("GDAL_NUM_THREADS")

    # Configure GDAL auxiliary data
    if not os.environ.get("GDAL_DATA"):
        os.environ["GDAL_DATA"] = get_gdal_data()


def generate_contours(
    dtm: np.ndarray,
    output_path: str | Path,
    profile: dict,
    interval: float = 10.0,
    nodata: float | None = None,
) -> str:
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
        raise ValueError("Contour output must be a .gpkg file")

    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("Contour interval must be positive")

    if dtm.ndim != 2:
        raise ValueError("DTM must be a 2D array")

    if profile.get("transform") is None:
        raise ValueError("Raster transform is required")

    if profile.get("crs") is None:
        raise ValueError("Raster CRS is required")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    configure_gdal_environment()

    gdal = _load_gdal()
    api = _gdal_api(gdal)
    api["register"]()

    # Rasterio writes the processed array to a temporary GeoTIFF.
    # This ensures the contours use the modified DTM, not the
    # original input raster.
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_raster = Path(tmpdir) / "dtm_contour.tif"

        raster_profile = {
            "driver": "GTiff",
            "height": dtm.shape[0],
            "width": dtm.shape[1],
            "count": 1,
            "dtype": "float32",
            "crs": profile["crs"],
            "transform": profile["transform"],
            "nodata": nodata,
        }

        with rasterio.open(temp_raster, "w", **raster_profile) as dst:
            dst.write(dtm.astype(np.float32), 1)

        src_handle = None
        dst_handle = None
        srs_handle = None
        success = False

        try:
            src_handle = api["open"](os.fsencode(temp_raster), 0)
            if not src_handle:
                raise RuntimeError("Cannot open temporary DTM")

            band = api["band"](src_handle, 1)
            if not band:
                raise RuntimeError("Cannot access DTM band")

            # Read NoData from the temporary raster
            has_nodata = ct.c_int(0)
            nodata_value = api["nodata"](band, ct.byref(has_nodata))

            # Read spatial reference
            projection = api["projection"](src_handle)
            if not projection:
                raise RuntimeError("DTM has no projection")

            srs_handle = api["srs_create"](projection)
            if not srs_handle:
                raise RuntimeError("Invalid spatial reference")

            # Create GeoPackage
            driver = api["driver"](b"GPKG")
            if not driver:
                raise RuntimeError("GPKG driver unavailable")

            if output_path.exists():
                output_path.unlink()

            dst_handle = api["create"](
                driver,
                os.fsencode(output_path),
                0,
                0,
                0,
                0,
                None,
            )
            if not dst_handle:
                raise RuntimeError("Cannot create GeoPackage")

            # OGR wkbLineString = 2
            layer = api["layer"](
                dst_handle,
                b"contours",
                srs_handle,
                2,
                None,
            )
            if not layer:
                raise RuntimeError("Cannot create contour layer")

            # OGR OFTReal = 2
            field = api["field"](b"elevation", 2)
            if not field:
                raise RuntimeError("Cannot create elevation field")

            try:
                if api["add_field"](layer, field, 1) != 0:
                    raise RuntimeError("Cannot add elevation field")
            finally:
                api["destroy_field"](field)

            # Generate contour lines.
            # Elevation is stored in field index 0.
            error = api["contour"](
                band,
                float(interval),
                0.0,
                0,
                None,
                int(bool(has_nodata.value)),
                nodata_value if has_nodata.value else 0.0,
                layer,
                -1,
                0,
                None,
                None,
            )

            if error != 0:
                raise RuntimeError(f"GDALContourGenerate failed: {error}")

            success = True

        finally:
            if dst_handle:
                api["close"](dst_handle)
            if srs_handle:
                api["srs_destroy"](srs_handle)
            if src_handle:
                api["close"](src_handle)

            if not success and output_path.exists():
                output_path.unlink()

    logger.info(f"Contour map generated: {output_path}")
