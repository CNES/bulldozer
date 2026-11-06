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
This module aims to create a colored hillshade preview image.
"""

import math
from pathlib import Path

import geopandas as gpd
import matplotlib

# Prevents Matplotlib from trying to open an interactive graph window
matplotlib.use("Agg")
import numpy as np
import rasterio
from matplotlib import patches
from matplotlib import patheffects as pe
from matplotlib import ticker as mticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D, ScaledTranslation
from mpl_toolkits.axes_grid1 import make_axes_locatable
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from scipy.ndimage import correlate, distance_transform_edt

from bulldozer._version import __version__
from bulldozer.eomultiprocessing.bulldozer_manager import BulldozerContextManager
from bulldozer.utils.bulldozer_logger import Runtime, logger


def bulldozer_colormap() -> LinearSegmentedColormap:
    """
        This method returns the specific Bulldozer colorbar (blue > yellow > red palette).

    Returns:
        Bulldozer specific colorbar.
    """
    return LinearSegmentedColormap.from_list(
        "BuYlRd",
        [
            (0.00, "#2c7bb6"),  # Blue
            (0.25, "#abd9e9"),
            (0.50, "#ffffbf"),  # Yellow
            (0.75, "#fdae61"),
            (1.00, "#d7191c"),  # Red
        ],
    )


def compute_hillshade(
    dtm: np.ndarray,
    invalid: np.ndarray,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    z_factor: float = 1.0,
    cell_size: float | tuple[float, float] = 1.0,
) -> np.ndarray:
    """
    Compute hillshade illumination in [0, 1] using Horn gradients.
    Vectorial form: illumination = n . L, with n the surface normal and L the
    sun direction (east, north, up).

    Args:
        dtm: input DTM.
        invalid: boolean mask identifying invalid or NoData pixels.
        azimuth: sun azimuth angle in degrees, measured clockwise from north.
        altitude: sun elevation angle in degrees above the horizon.
        z_factor: vertical exaggeration factor applied to elevation values.
        cell_size: horizontal pixel size in map units.

    Returns:
        hillshade illumination array with values clipped to the range [0, 1].
    """
    if not np.isfinite(azimuth) or not np.isfinite(altitude) or not 0 < altitude <= 90:
        logger.error(f"Invalid azimuth (here: {azimuth}) or altitude (here: {altitude})")
        raise ValueError("Invalid azimuth, altitude")
    if np.ndim(cell_size) == 0:
        cs_x = cs_y = float(cell_size)
    else:
        cs_x, cs_y = (float(c) for c in cell_size)

    if invalid.any():
        # Fill with the nearest valid value
        idx = distance_transform_edt(invalid, return_distances=False, return_indices=True)
        filled_dtm = dtm[tuple(idx)]
        del idx
    else:
        filled_dtm = dtm
    # We use Horn kernel (we have to adapt the values because the north is at the top of the image)
    dx = correlate(
        filled_dtm, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32), mode="nearest"
    ) * np.float32(z_factor / (8.0 * cs_x))
    dy = correlate(
        filled_dtm, np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32), mode="nearest"
    ) * np.float32(z_factor / (8.0 * cs_y))
    hillshade = (math.sin(altitude) - math.cos(altitude) * (dx * math.sin(azimuth) + dy * math.cos(azimuth))) / np.sqrt(
        1 + dx * dx + dy * dy
    )
    return np.clip(hillshade, 0.0, 1.0, out=hillshade)


def round_to_displayable_number(value: float) -> float:
    """
    Round a value to closest value between 1, 2, or 5 times a power of ten.
    Ex: 0.8 -> 1, 1.7 -> 2, 27 -> 20, 780 -> 1000

    Args:
        value: value to round.

    Returns:
        rounded value or 1.0 if input value is invalid.
    """
    if not np.isfinite(value) or value <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(value))
    f = value / mag
    return mag * (1 if f < 1.5 else 2 if f < 3.5 else 5 if f < 7.5 else 10)


def scale_bar(ax: matplotlib.axes.Axes, bounds: tuple[float, float, float, float]) -> None:
    """
    Draw a two-segment scale bar on the map.

    Args:
        ax: Matplotlib axes on which to draw the scale bar.
        bounds: Map boundaries in the projected CRS, given as (left, bottom, right, top), in metres.
    """
    left, bottom, right, top = bounds
    w, h = right - left, top - bottom
    length = round_to_displayable_number(w * 0.22)
    if length >= 10:
        length = max(10, round(length / 10) * 10)
    if length >= w * 0.45:
        length = round_to_displayable_number(w * 0.20)
    x = left + w * 0.04
    y = bottom + h * 0.055
    bar_height = h * 0.018
    seg = length / 2
    for i in range(2):
        ax.add_patch(
            patches.Rectangle(
                (x + i * seg, y),
                seg,
                bar_height,
                facecolor="black" if i == 0 else "white",
                edgecolor="black",
                linewidth=0.7,
                zorder=10,
            )
        )
    unit, divisor = ("km", 1000) if length >= 1000 else ("m", 1)
    for i in range(3):
        label = f"{i * seg / divisor:g}" + (f" {unit}" if i == 2 else "")
        ax.text(
            x + i * seg,
            y + bar_height + h * 0.012,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            color="black",
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
            zorder=11,
        )


def north_arrow(ax: matplotlib.axes.Axes, crs: rasterio.crs.CRS, x: float, y: float) -> None:
    """
    Draw a north arrow indicating true north at a given map location.

    Args:
        ax: Matplotlib axes on which to draw the north arrow.
        crs: coordinate reference system of the raster.
        x: X coordinate of the map location used to estimate the true-north direction, expressed in the raster CRS.
        y: Y coordinate of the map location used to estimate the true-north direction, expressed in the raster CRS.

    Raises:
        ValueError: if the geographic coordinates cannot be determined or if the location is too close to the poles to estimate true north.
    """
    to_geo = Transformer.from_crs(crs, 4326, always_xy=True)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    lon, lat = to_geo.transform(x, y)
    if not np.isfinite(lon + lat) or abs(lat) >= 89.999:
        raise ValueError("Cannot estimate true north at this location.")
        raise ValueError("Cannot estimate true north at this location.")
    x2, y2 = to_grid.transform(lon, lat + 0.001)
    angle = math.degrees(math.atan2(x2 - x, y2 - y))
    trans = (
        Affine2D().rotate_deg(-angle).scale(0.6)
        + ax.figure.dpi_scale_trans
        + ScaledTranslation(0.90, 0.14, ax.transAxes)
    )
    ax.add_patch(patches.Circle((0, 0), 0.5, transform=trans, facecolor=(1, 1, 1, 0.75), edgecolor="black", zorder=20))
    ax.add_patch(
        patches.Polygon(
            [(0, 0.4), (-0.2, -0.3), (0, -0.14), (0.2, -0.3)],
            transform=trans,
            closed=True,
            facecolor="black",
            zorder=21,
        )
    )
    ax.text(
        0,
        0.56,
        "N",
        transform=trans,
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        zorder=22,
    )


def north_angle(crs: rasterio.crs.CRS, x: float, y: float) -> float:
    """Estimate clockwise angle from grid north to true north."""
    to_geo = Transformer.from_crs(crs, 4326, always_xy=True)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    lon, lat = to_geo.transform(x, y)
    if not np.isfinite(lon + lat) or abs(lat) >= 89.999:
        raise ValueError("Cannot estimate true north at this location.")
    x2, y2 = to_grid.transform(lon, lat + 0.001)
    return math.degrees(math.atan2(x2 - x, y2 - y))


def _north_arrow(ax: matplotlib.axes.Axes, angle: float = 0) -> None:
    """Draw a small true-north arrow."""
    trans = (
        Affine2D().rotate_deg(-angle).scale(0.6)
        + ax.figure.dpi_scale_trans
        + ScaledTranslation(0.90, 0.14, ax.transAxes)
    )
    ax.add_patch(patches.Circle((0, 0), 0.5, transform=trans, facecolor=(1, 1, 1, 0.75), edgecolor="black", zorder=20))
    ax.add_patch(
        patches.Polygon(
            [(0, 0.4), (-0.2, -0.3), (0, -0.14), (0.2, -0.3)],
            transform=trans,
            closed=True,
            facecolor="black",
            zorder=21,
        )
    )
    ax.text(
        0,
        0.56,
        "N",
        transform=trans,
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        zorder=22,
    )


def find_boundary_intersection(coordinates: np.ndarray, positions: np.ndarray, boundary: float) -> float | None:
    """Find the interpolated position where a line crosses a boundary.

    Args:
        coordinates : coordinates of the sampled line along the direction perpendicular to the boundary.
        positions : corresponding coordinates along the boundary direction.
        boundary : coordinate value of the boundary to intersect.

    Returns:
        interpolated position of the first detected intersection along the line, or None if no intersection is found.
    """
    distances = coordinates - boundary
    crossings = np.flatnonzero((distances[:-1] * distances[1:] <= 0) & (distances[:-1] != distances[1:]))
    if not crossings.size:
        return None
    i = crossings[0]
    fraction = distances[i] / (distances[i] - distances[i + 1])
    return float(positions[i] + fraction * (positions[i + 1] - positions[i]))


def lonlat_grid(ax: matplotlib.axes.Axes, bounds: tuple[float, float, float, float], crs: rasterio.crs.CRS) -> None:
    """
    Draw a longitude/latitude grid over the map and label its edge intersections.

    Args:
    ax : Matplotlib axes on which to draw the grid and labels.
    bounds : Map boundaries in the raster CRS, given as (left, bottom, right, top).
    crs : Coordinate reference system of the raster.
    """
    left, bottom, right, top = bounds
    to_geo = Transformer.from_crs(crs, 4326, always_xy=True)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    # Estimated geographic extent
    xs = np.linspace(left, right, 31)
    ys = np.linspace(bottom, top, 31)
    edge_x = np.concatenate([xs, xs, np.full_like(ys, left), np.full_like(ys, right)])
    edge_y = np.concatenate([np.full_like(xs, bottom), np.full_like(xs, top), ys, ys])
    lon, lat = to_geo.transform(edge_x, edge_y)

    valid = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90)
    if not valid.any():
        logger.error("Impossible to estimate the lon/lat extent. Maybe CRS issue.")
        raise ValueError("Impossible to estimate the lon/lat extent. Maybe CRS issue.")

    lon = np.asarray(lon)[valid]
    lat = np.asarray(lat)[valid]
    lon_min = lon.min()
    lon_max = lon.max()
    lat_min = lat.min()
    lat_max = lat.max()
    lon_step = round_to_displayable_number((lon_max - lon_min) / 5)
    lat_step = round_to_displayable_number((lat_max - lat_min) / 5)
    lats = np.linspace(lat_min, lat_max, 200)
    lons = np.linspace(lon_min, lon_max, 200)
    style = dict(color="black", alpha=0.30, linewidth=0.45, linestyle=":", zorder=4)

    meridians = np.arange(math.floor(lon_min / lon_step) * lon_step, lon_max + lon_step / 2, lon_step)
    for lon in meridians:
        x, y = (np.asarray(v) for v in to_grid.transform(np.full_like(lats, lon), lats))
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        x = x[ok]
        y = y[ok]
        ax.plot(x, y, **style)

        lx = find_boundary_intersection(y, x, bottom)
        if lx is not None and left <= lx <= right:
            ax.annotate(
                f"{abs(lon):.3f}°{'E' if lon >= 0 else 'W'}",
                (lx, bottom),
                xytext=(0, -3),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.5,
                annotation_clip=False,
            )

    parallels = np.arange(math.floor(lat_min / lat_step) * lat_step, lat_max + lat_step / 2, lat_step)
    for lat in parallels:
        x, y = (np.asarray(v) for v in to_grid.transform(lons, np.full_like(lons, lat)))
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        x = x[ok]
        y = y[ok]
        ax.plot(x, y, **style)
        ly = find_boundary_intersection(x, y, left)
        if ly is not None and bottom <= ly <= top:
            ax.annotate(
                f"{abs(lat):.3f}°{'N' if lat >= 0 else 'S'}",
                (left, ly),
                xytext=(-3, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=6.5,
                annotation_clip=False,
            )


@Runtime
def generate_preview(
    dtm_key: str | Path,
    manager: BulldozerContextManager,
    contours_path: str | Path | None = None,
    cmap: str | None = None,
    percentile_range: tuple[float, float] = (2.0, 98.0),
) -> None:
    """
    This method generates a colored hillshade preview image including optional contour map.

    Args:
        dtm_key: input DTM (path to file).
        manager: Bulldozer context manager.
        contours_path: associated contour map to the DTM.
        cmap: specific Matplotlib colormap, if None use the the default blue-yellow-red elevation palette.
        percentile_range: elevation clipping limits for the colormap.
    """
    logger.info("Preview generation...")
    # Inputs parameters
    min_width = 160
    min_height = 160

    # Inputs checks
    if not 0 <= percentile_range[0] and percentile_range[0] < percentile_range[1] and percentile_range[1] <= 100:
        logger.error(f"'percentile_range' must satisfy 0 <= low < high <= 100. (here: {percentile_range})")
        raise ValueError("'percentile_range' must satisfy 0 <= low < high <= 100.")
    if cmap is not None and not isinstance(cmap, str):
        logger.error(f"'cmap' must be a Matplotlib colormap name or None (here: {cmap})")
        raise TypeError("'cmap' must be a Matplotlib colormap name or None.")
    colormap = bulldozer_colormap()
    if cmap is None:
        colormap = bulldozer_colormap()
    else:
        colormap = matplotlib.colormaps[cmap]

    # Determines the DTM's read resolution based on the expected size of the final figure, then reads the raster directly at that reduced resolution
    with rasterio.open(Path(dtm_key)) as dtm_ds:
        width = dtm_ds.width
        height = dtm_ds.height
        bounds = tuple(dtm_ds.bounds)
        crs = dtm_ds.crs
        left, bottom, right, top = bounds
        if not np.isclose(dtm_ds.transform.b, 0) or not np.isclose(dtm_ds.transform.d, 0):
            logger.warning("Rotated/sheared raster: preview uses its rectangular extent.")

        aspect = width / height
        max_figure_size = 16.0  # size limit in inch of the Matplotlib figure
        # Computes figure size in inchs
        figure_width = min(max_figure_size, max(5.0, aspect * 7))
        figure_height = min(max_figure_size, max(4.0, figure_width / aspect))
        dpi = 200  # resolution in pixels by inch
        # Computes figure size in pixels
        target_width = max(1, min(width, int(figure_width * 0.76 * dpi)))
        target_height = max(1, min(height, int(figure_height * 0.80 * dpi)))
        max_side = max(target_width, target_height)
        max_preview_side = 2800  # size in pixels of the longest side of the DTM used to calculate the preview
        if max_side > max_preview_side:
            scale = max_preview_side / max_side
            target_width = max(1, min(width, int(target_width * scale)))
            target_height = max(1, min(height, int(target_height * scale)))
        # Load the resampled DTM to avoid the loading in memory of the full dtm
        downsampled_dtm = dtm_ds.read(
            1, out_shape=(target_height, target_width), masked=True, resampling=Resampling.average
        )

    # Nodata points in the resampled dtm
    invalid = np.ma.getmaskarray(downsampled_dtm)
    valid_elevation = np.asarray(downsampled_dtm.data, dtype=np.float32)
    del downsampled_dtm

    values = valid_elevation[~invalid]
    values = values[np.isfinite(values)]

    if not values.size:
        logger.error("No valid elevation data in resampled DTM.")
        raise ValueError("No valid elevation data in resampled DTM.")

    vmin, vmax = (float(v) for v in np.percentile(values, percentile_range))
    cell_x = (right - left) / target_width
    cell_y = (top - bottom) / target_height
    altitude = 45.0
    hillshade = compute_hillshade(
        valid_elevation, invalid, azimuth=315.0, altitude=altitude, cell_size=(cell_x, cell_y)
    )

    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    rgb = colormap(norm(np.where(invalid, vmin, valid_elevation)))[..., :3].astype(np.float32)
    # Neutral shading on flat terrain
    relief_strength = 1.2
    flat = math.sin(math.radians(altitude))
    shade = np.clip(flat + relief_strength * (hillshade - flat), 0, 1)
    factor = (0.35 + 0.90 * shade)[..., None].astype(np.float32)
    blended = np.clip(rgb * factor, 0, 1)
    blended[invalid] = 1
    del valid_elevation, hillshade, rgb, factor, shade

    # Draw figure
    fig = Figure(figsize=(figure_width, figure_height), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.16, top=0.94)
    ax.imshow(blended, extent=(left, right, bottom, top), origin="upper", interpolation="nearest")
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1)
    if width >= min_width and height >= min_height:
        # Display scale bar
        scale_bar(ax, bounds)

    # Optional contour overlay
    if contours_path is not None:
        contours = gpd.read_file(contours_path)
        if contours.empty:
            logger.warning("Contour overlay skipped: vector layer is empty.")
        else:
            contours.plot(ax=ax, color="black", linewidth=0.6, alpha=0.75, zorder=6)
            ax.set_xlim(left, right)
            ax.set_ylim(bottom, top)
            ax.set_aspect("equal", adjustable="box")

    # Elevation colorbar
    cax = make_axes_locatable(ax).append_axes("right", size=0.18, pad=0.12)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=colormap), cax=cax, extend="both")
    colorbar.set_label("Elevation (m)", fontsize=9)

    # Adapt the number of graduation on the colorbar
    span = vmax - vmin
    if span >= 5:
        step = max(1, round_to_displayable_number(span / 5))
        tick_start = math.ceil(vmin / step) * step
        tick_stop = math.floor(vmax / step) * step
        ticks = np.arange(tick_start, tick_stop + step * 0.5, step)
        if ticks.size >= 2:
            colorbar.set_ticks(ticks)
            colorbar.set_ticklabels([f"{int(round(t))}" for t in ticks])
        else:
            colorbar.locator = mticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10])
            colorbar.formatter = mticker.FormatStrFormatter("%.0f")
            colorbar.update_ticks()
    else:
        # Protect the formatter from near-zero spans and avoid excessive decimals
        safe_span = max(span, np.finfo(float).eps * max(abs(vmin), abs(vmax), 1.0))
        decimals = min(4, max(1, 1 - math.floor(math.log10(safe_span))))
        colorbar.locator = mticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
        colorbar.formatter = mticker.FormatStrFormatter(f"%.{decimals}f")
        colorbar.update_ticks()
    colorbar.ax.tick_params(labelsize=8)

    if crs is not None and width >= min_width and height >= min_height:
        try:
            pycrs = CRS.from_user_input(crs)
        except Exception as exc:
            logger.warning(f"Geographic grid and north arrow skipped. Invalid CRS (CRS: {crs}): {exc}")
        else:
            try:
                # Display lon/lat background grid
                lonlat_grid(ax, bounds, pycrs)
            except Exception as exc:
                logger.warning(f"Geographic grid skipped. Exception: {exc}")
            try:
                # Display north arrow
                north_arrow(ax, pycrs, (left + right) / 2, (bottom + top) / 2)
            except Exception as exc:
                logger.warning("North arrow skipped: %s", exc)

    # Copyright
    fig.text(
        0.985,
        0.035,
        f"Generated with Bulldozer {__version__} (https://github.com/CNES/bulldozer)",
        ha="right",
        va="bottom",
        fontsize=7,
        style="italic",
        color="#333333",
    )

    output_path = manager.get_path("preview.png", "out")
    try:
        fig.savefig(output_path, dpi=dpi, format="png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
    finally:
        fig.clear()
    logger.info(f"Hillshade PNG preview written to {output_path}")
