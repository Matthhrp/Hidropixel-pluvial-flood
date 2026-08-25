# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
fonctions_1.py -- Input-preparation utilities for Hidropixel (observed events).

Contents
--------
- extract_lu_year            : extract the land-use year from an event name
- validate_rasters            : check that all required rasters exist for a (catchment, year)
- load_basin_rasters          : load a catchment's rasters into memory
- save_raster                 : write an array to disk using a reference raster's metadata
- create_CN_raster            : build a Curve Number raster from land-use + soil rasters
- get_pluie_file_for_bv       : resolve which rainfall workbook to use for a catchment
- read_CN_Manning             : read the CN / Manning's n lookup table (Table 1)
- define_sheet_channel        : classify each pixel into sheet / shallow / channel flow
- calculate_travel_time_scs   : SCS velocity method travel-time raster (Sect. 2.3.2a)
- calculate_travel_time_swrrb : SWRRB method travel-time raster (Sect. 2.3.2b)

NOTE: create_CN_raster, define_sheet_channel, calculate_travel_time_scs and
calculate_travel_time_swrrb are not called by 2_hidropixel.py itself: they
are used upstream, by 1_preparation_inputs.py, to produce the pre-computed
rasters that 2_hidropixel.py and 3_distributed_real_event.py then read
from disk.
"""

import re
import math
import logging
from math import sqrt
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import rasterio
from numba import jit, njit
from openpyxl import load_workbook

logger = logging.getLogger(__name__)


# ============================================================
# Extract the land-use year from the event name
# ============================================================

def extract_lu_year(event_name: str, bv: int) -> int:
    """
    Extract the (2-digit) land-use year from an event name, following the
    naming convention used for each catchment group.

    Args:
        event_name: Event identifier, e.g. "P20210203" or "P07062022_pt1"
        bv: Catchment (basin) ID

    Returns:
        The last two digits of the year (e.g. 21, 22)

    Expected formats:
    - bv > 20 (AQUALIM network) : PYYYYMMDD or PYYYYMMDD_...
    - bv <= 20 (Chastre)        : PDDMMYYYY_ptX or PDDMMYYYY_...
    """
    if bv > 20:
        # AQUALIM format: PYYYYMMDD
        m = re.search(r"P(\d{4})\d{2}\d{2}", event_name)
    else:
        # Chastre format: PDDMMYYYY
        m = re.search(r"P\d{2}\d{2}(\d{4})", event_name)

    if not m:
        raise ValueError(
            f"Could not extract a year from '{event_name}' for catchment bv={bv}"
        )

    year = m.group(1)
    return int(year[-2:])  # last two digits


# ============================================================
# Raster validation
# ============================================================

def validate_rasters(
    bv: int,
    lu_year: int,
    output_clean: Path,
    required_base: list = None
) -> Dict[str, Path]:
    """
    Check that all rasters required for a given catchment/year are present.

    Args:
        bv: Catchment ID
        lu_year: Land-use year (2 digits, e.g. 21)
        output_clean: Folder containing the hydro-conditioned rasters
        required_base: List of base file names (without extension)

    Returns:
        Dict of validated raster paths

    Raises:
        FileNotFoundError if any required raster is missing
    """
    if required_base is None:
        required_base = [
            "dem_filled", "ws_aligned", "slope", "d8_accumulation",
            "d8_direction", "soil", "channel_mask", "streams_width"
        ]

    paths = {}
    missing = []

    # Static rasters (no year dependency)
    for base_name in required_base:
        path = output_clean / f"{base_name}_{bv}.tif"
        if path.exists():
            paths[base_name] = path
        else:
            missing.append(path.name)

    # Year-specific land-use raster
    lu_path = output_clean / f"land_use{lu_year}_{bv}.tif"
    if lu_path.exists():
        paths["land_use"] = lu_path
    else:
        missing.append(lu_path.name)

    if missing:
        raise FileNotFoundError(
            f"Catchment {bv}, year {lu_year}: missing rasters:\n" +
            "\n".join(f"  - {m}" for m in missing)
        )

    logger.debug(f"Catchment {bv}, year {lu_year}: {len(paths)} rasters validated")
    return paths


# ============================================================
# Raster writer
# ============================================================

def save_raster(dst_path, arr, ref_raster_path, dtype='float32'):
    """
    Save an array to disk, reusing the metadata (CRS, transform, ...) of a
    reference raster.
    """
    with rasterio.open(ref_raster_path) as ref:
        meta = ref.meta.copy()

    meta.update(dtype=dtype, count=1, compress='lzw')
    nod = meta.get('nodata', None)
    towrite = np.where(np.isnan(arr), nod if nod is not None else -9999, arr).astype(dtype)

    with rasterio.open(dst_path, 'w', **meta) as dst:
        dst.write(towrite, 1)


# ============================================================
# Catchment raster loader
# ============================================================

def load_basin_rasters(
    raster_paths: Dict[str, Path],
    align_to_dem: bool = True
) -> Dict[str, np.ndarray]:
    """
    Load a catchment's rasters into memory.

    Args:
        raster_paths: {name: Path} dict, as returned by validate_rasters
        align_to_dem: if True, all rasters are expected to already be
            aligned to the DEM grid (a warning is logged otherwise)

    Returns:
        {name: array} dict, plus 'meta', 'cell_size', 'bounds' and
        'basin_area_m2' keys.
    """
    rasters = {}

    # Load the DEM first as the reference grid
    with rasterio.open(raster_paths["dem_filled"]) as src:
        rasters["dem"] = src.read(1, masked=True).astype(np.float32)
        rasters["meta"] = src.meta.copy()
        rasters["cell_size"] = abs(src.transform.a)
        rasters["bounds"] = src.bounds

    # Load the remaining rasters
    for name, path in raster_paths.items():
        if name == "dem_filled":
            continue

        with rasterio.open(path) as src:
            data = src.read(1, masked=True)

            # Fill the mask before casting, to avoid cast warnings
            nodata_val = src.nodata if src.nodata is not None else -9999
            if np.ma.isMaskedArray(data):
                data = data.filled(nodata_val)

            # Clean NaN/inf before casting to int32
            if name in ["soil", "land_use"]:
                # Robust cast: float -> clean NaN/inf -> clip -> int32
                data = np.asarray(data, dtype=np.float64)
                data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
                data = np.clip(data, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
                data = data.astype(np.int32, copy=False)
            elif name in ["ws_aligned"]:
                data = data.astype(np.uint8)
            elif name in ["d8_direction", "d8_accumulation"]:
                data = data.astype(np.int32) if name == "d8_direction" else data.astype(np.float32)
            else:
                data = data.astype(np.float32)

            # Shape check (alignment must already have been done upstream)
            if data.shape != rasters["dem"].shape:
                logger.warning(
                    f"Raster {name} shape {data.shape} != DEM shape {rasters['dem'].shape}. "
                    f"These rasters must be co-registered before this step "
                    f"(align_rasters, not implemented in this module)."
                )

            rasters[name] = data

    # Catchment area
    mask = rasters.get("ws_aligned", rasters["dem"])
    rasters["basin_area_m2"] = np.nansum(mask == 1) * rasters["cell_size"]**2

    logger.info(
        f"Rasters loaded: {len(rasters)-3} arrays, "
        f"resolution {rasters['cell_size']:.2f} m, "
        f"area {rasters['basin_area_m2']/1e4:.2f} ha"
    )

    return rasters


# ============================================================
# Curve Number raster
# ============================================================

def create_CN_raster(ocs_raster, ws_raster, soil_raster, CN_values, nodata_value=np.nan):
    """
    Build a Curve Number raster from land-use codes and hydrologic soil
    group, following Table 1 of the manuscript.

    Args:
        ocs_raster: land-use code array
        ws_raster: catchment mask (1 = inside)
        soil_raster: hydrologic soil group, coded 2..5 (A..D)
        CN_values: array (n,5) -> [land_use_code, CN_A, CN_B, CN_C, CN_D]

    Returns:
        CN_raster (float32), CN_mean (catchment-averaged CN)
    """
    ws_mask = (ws_raster == 1)
    CN_raster = np.full(ocs_raster.shape, np.nan, dtype=np.float32)

    if CN_values is None:
        return CN_raster, 0.0

    codes = CN_values[:, 0].astype(int)
    cn_matrix = CN_values[:, 1:].astype(float)
    code_to_idx = {int(c): i for i, c in enumerate(codes)}

    rows, cols = np.where(ws_mask)
    if rows.size == 0:
        return CN_raster, 0.0

    ocs_flat = ocs_raster[rows, cols].astype(np.int64)
    soil_flat = soil_raster[rows, cols]

    cn_values_out = np.full(rows.shape, np.nan, dtype=np.float32)

    # Fallback: use the "crops" land-use code CN when a code is missing
    fallback_code = 10030
    fallback_idx = code_to_idx.get(fallback_code, None)

    missing_codes = set()

    for i_px, (ocs_code, soil_t) in enumerate(zip(ocs_flat, soil_flat)):
        idx = code_to_idx.get(int(ocs_code), None)
        if idx is None:
            missing_codes.add(int(ocs_code))
            if fallback_idx is not None:
                idx = fallback_idx
            else:
                continue

        try:
            # Explicit mapping for a soil raster coded 2-5 -> A..D (0..3)
            soil_idx = int(soil_t) - 2
            if soil_idx < 0 or soil_idx >= cn_matrix.shape[1]:
                soil_idx = 0
        except Exception:
            soil_idx = 0
        cn_values_out[i_px] = float(cn_matrix[idx, soil_idx])

    CN_raster[rows, cols] = cn_values_out

    # Combine catchment mask AND valid-value mask to compute the mean CN
    valid_mask = ws_mask & (~np.isnan(CN_raster))

    if np.any(valid_mask):
        CN_mean = float(np.nanmean(CN_raster[valid_mask]))
    else:
        CN_mean = 0.0
        logger.warning("No valid CN value found inside the catchment!")

    if missing_codes:
        logger.warning(f"Land-use codes missing from the CN table: {sorted(missing_codes)}")
        n_missing = sum(1 for code in ocs_flat if code in missing_codes)
        n_total = len(ocs_flat)
        logger.warning(f"  {n_missing}/{n_total} pixels ({n_missing/n_total*100:.1f}%) with no assigned CN")

    return CN_raster, CN_mean


# ============================================================
# Rainfall workbook selection per catchment
# ============================================================

def get_pluie_file_for_bv(
    bv: int,
    default_pluie: Path,
    special_pluie: Dict[int, Path]
) -> Path:
    """
    Return the rainfall workbook to use for a given catchment.

    Args:
        bv: Catchment ID
        default_pluie: default workbook
        special_pluie: {bv: Path} dict of catchment-specific overrides

    Returns:
        Path of the Excel workbook to use
    """
    return special_pluie.get(bv, default_pluie)


# ============================================================
# CN / Manning's n lookup table reader
# ============================================================

def read_CN_Manning(path, sheet_name):
    """
    Read the CN / Manning's n lookup table (Table 1 of the manuscript).

    Returns:
        CN_values: numpy array (n,5) -> [code, CN_A, CN_B, CN_C, CN_D]
        manning_values: numpy array (n,5) -> [code, manning_sheet, ki1, ki2, manning_channel]
    """
    wb_obj = load_workbook(path, data_only=True)
    sheet = wb_obj[sheet_name]

    def get_column_data(sheet, col_letter, as_type=float, skip_header=True):
        values = [cell.value for cell in sheet[col_letter]]
        if skip_header:
            values = values[1:]
        cleaned = []
        for v in values:
            if v is None:
                cleaned.append(None)
            else:
                try:
                    cleaned.append(as_type(v))
                except Exception:
                    cleaned.append(v)
        return cleaned

    column_code = get_column_data(sheet, 'B', as_type=int)
    column_CN_A = get_column_data(sheet, 'D')
    column_CN_B = get_column_data(sheet, 'E')
    column_CN_C = get_column_data(sheet, 'F')
    column_CN_D = get_column_data(sheet, 'G')
    column_manning_sheet = get_column_data(sheet, 'I')
    column_manning_shallow = get_column_data(sheet, 'K')
    column_ki = get_column_data(sheet, 'L')
    column_manning_channel = get_column_data(sheet, 'N')

    data_rows = [
        (code, cnA, cnB, cnC, cnD, ms, msh, ki, mc)
        for code, cnA, cnB, cnC, cnD, ms, msh, ki, mc in zip(
            column_code, column_CN_A, column_CN_B, column_CN_C, column_CN_D,
            column_manning_sheet, column_manning_shallow, column_ki, column_manning_channel
        )
        if code is not None
    ]

    data_rows = np.array(data_rows, dtype=object)
    if data_rows.size == 0:
        return None, None

    CN_values = data_rows[:, [0, 1, 2, 3, 4]]
    manning_values = data_rows[:, [0, 5, 6, 7, 8]]

    return CN_values, manning_values


# ============================================================
# Flow-direction helpers
# ============================================================

@jit(nopython=True, cache=True)  # Numba
def _find_source_pixels_vectorized(flow_dir, catch_mask):
    """Vectorized (Numba) detection of headwater/source pixels."""
    h, w = flow_dir.shape
    receives = np.zeros((h, w), dtype=np.bool_)

    # D8 codes, inverted (upstream neighbour offsets)
    inv_codes = np.array([32, 64, 128, 1, 2, 4, 8, 16], dtype=np.int32)
    inv_dr = np.array([0, -1, -1, -1, 0, 1, 1, 1], dtype=np.int32)
    inv_dc = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)

    for i in range(8):
        inv_code = inv_codes[i]
        dr = inv_dr[i]
        dc = inv_dc[i]

        for r in range(h):
            for c in range(w):
                sr = r - dr
                sc = c - dc
                if 0 <= sr < h and 0 <= sc < w:
                    if flow_dir[sr, sc] == inv_code and catch_mask[sr, sc]:
                        receives[r, c] = True

    sources = catch_mask & (~receives)

    return sources


# ============================================================
# Sheet / shallow / channel flow map (Numba-accelerated)
# ============================================================

@jit(nopython=True, cache=False)
def _compute_flow_length_numba(flow_direction, catch_mask, source_pixels, cell_size):
    """
    Compute, for every pixel, the maximum upstream flow-path length
    (Numba-accelerated). A pre-allocated numpy queue is used instead of a
    growing Python list, to avoid the reflected-list size limitation.
    """
    nrows, ncols = flow_direction.shape
    flow_length = np.full((nrows, ncols), -np.inf, dtype=np.float32)

    # D8 codes (Whitebox convention)
    d8_codes  = np.array([2, 4, 8, 16, 32, 64, 128, 1], dtype=np.int32)
    d8_dr     = np.array([0, 1, 1,  1,  0, -1,  -1, -1], dtype=np.int32)
    d8_dc     = np.array([1, 1, 0, -1, -1, -1,   0,  1], dtype=np.int32)
    diag_mask = np.array([0, 1, 0,  1,  0,  1,   0,  1], dtype=np.int32)

    # Pre-allocated queue: each cell can be re-evaluated at most once per
    # upstream neighbour -> safe upper bound = nrows * ncols * 8
    max_queue = nrows * ncols * 8
    queue_r = np.empty(max_queue, dtype=np.int32)
    queue_c = np.empty(max_queue, dtype=np.int32)
    queue_size = 0

    # Initialise at the source (headwater) pixels
    for r in range(nrows):
        for c in range(ncols):
            if source_pixels[r, c]:
                flow_length[r, c] = 0.0
                queue_r[queue_size] = r
                queue_c[queue_size] = c
                queue_size += 1

    visited = np.zeros((nrows, ncols), dtype=np.bool_)
    for i in range(queue_size):
        visited[queue_r[i], queue_c[i]] = True

    idx = 0
    while idx < queue_size:
        r = queue_r[idx]
        c = queue_c[idx]
        idx += 1

        current_dist = flow_length[r, c]
        d = flow_direction[r, c]

        d_idx = -1
        for i in range(8):
            if d8_codes[i] == d:
                d_idx = i
                break

        if d_idx == -1:
            continue

        dr = d8_dr[d_idx]
        dc = d8_dc[d_idx]
        nr = r + dr
        nc = c + dc

        if not (0 <= nr < nrows and 0 <= nc < ncols):
            continue
        if not catch_mask[nr, nc]:
            continue

        step = cell_size * (sqrt(2.0) if diag_mask[d_idx] else 1.0)
        new_dist = current_dist + step

        if not visited[nr, nc] or new_dist > flow_length[nr, nc]:
            flow_length[nr, nc] = new_dist
            visited[nr, nc] = True
            if queue_size < max_queue:
                queue_r[queue_size] = nr
                queue_c[queue_size] = nc
                queue_size += 1

    return flow_length


def define_sheet_channel(catchment, flow_direction, flow_accumulation,
                          cell_size, sheet_flow_threshold_m=30.0,
                          channel_mask=None):
    """
    Classify every catchment pixel into a flow regime, following Sect.
    2.3.2 of the manuscript (30 m sheet-flow threshold, area-based
    shallow/channel sub-classes).

    Returns:
        flow_map: float raster with codes
                  1.0 = sheet flow
                  2.0 = shallow concentrated flow, contributing area < 5 ha
                  3.0 = shallow concentrated flow, 5-50 ha
                  4.0 = channel-transition flow, 50-100 ha
                  5.0 = channel-transition flow, > 100 ha
                  6.0 = channel flow (mapped stream network)
                  NaN  = outside the catchment
        flow_length: distance to the nearest headwater pixel (m)
    """
    # Numba does not accept MaskedArray inputs -> convert to plain arrays
    if isinstance(catchment, np.ma.MaskedArray):
        catchment = np.ma.filled(catchment, 0)
    if isinstance(flow_direction, np.ma.MaskedArray):
        flow_direction = np.ma.filled(flow_direction, 0)
    if isinstance(flow_accumulation, np.ma.MaskedArray):
        flow_accumulation = np.ma.filled(flow_accumulation, np.nan)

    nrows, ncols = catchment.shape
    catch_mask = (catchment == 1)

    # 1) Find headwater (source) pixels (vectorized)
    source_pixels = _find_source_pixels_vectorized(flow_direction, catch_mask)

    # 2) Compute flow_length (Numba)
    flow_length = _compute_flow_length_numba(
        flow_direction,
        catch_mask,
        source_pixels,
        cell_size
    )

    # 3) Sheet-flow classification (< 30 m from a headwater, Sect. 2.3.2)
    sheet_flow = (flow_length < sheet_flow_threshold_m) & catch_mask

    # 4) Contributing area (ha)
    cell_area_m2 = cell_size * cell_size
    area_ha = (flow_accumulation * cell_area_m2) / 10000.0

    # 5) Final classification
    flow_map = np.full((nrows, ncols), np.nan, dtype=np.float32)

    # Sheet flow first
    flow_map[sheet_flow] = 1.0

    # Mapped channel network
    channel_bool = np.zeros_like(catch_mask, dtype=bool)
    if channel_mask is not None:
        channel_bool = (np.asarray(channel_mask) == 1) & catch_mask
    flow_map[channel_bool] = 6.0

    # Shallow / transitional-channel flow, sub-classed by contributing area
    remaining = catch_mask & (~sheet_flow) & (~channel_bool)

    flow_map[(area_ha < 5.0) & remaining] = 2.0
    flow_map[(area_ha >= 5.0) & (area_ha < 50.0) & remaining] = 3.0
    flow_map[(area_ha >= 50.0) & (area_ha < 100.0) & remaining] = 4.0
    flow_map[(area_ha >= 100.0) & remaining] = 5.0

    return flow_map, flow_length


# ============================================================
# SCS velocity-method travel time (Numba-accelerated, Sect. 2.3.2a)
# ============================================================

@njit(cache=True)
def _calculate_sheet_flow(length, manning_sheet, P24y2, slope, v_min, v_max):
    """Sheet-flow travel time (Eq. 7 of the manuscript)."""
    S = slope

    # SCS formula (minutes)
    travel_time_min = 5.474 * (manning_sheet * length) ** 0.8 / (
        (P24y2 ** 0.5) * (S ** 0.4))

    # Convert to velocity, then clamp to [v_min, v_max]
    travel_time_s = max(travel_time_min * 60.0, 1e-6)
    velocity_ms = length / travel_time_s
    velocity_ms_clamped = min(max(velocity_ms, v_min), v_max)

    # Recompute travel time from the clamped velocity
    travel_time = (length / velocity_ms_clamped) / 60.0

    return travel_time, velocity_ms_clamped


@njit(cache=True)
def _calculate_shallow_flow(length, manning_shallow, depth_m, slope, v_min, v_max):
    """Shallow-concentrated-flow travel time (Eq. 8 of the manuscript)."""
    S = slope

    # V = (1/n) x d^(2/3) x sqrt(S) (m/s)
    ki = (1.0 / manning_shallow) * (depth_m ** (2.0 / 3.0))
    velocity_ms = ki * math.sqrt(S)

    velocity_ms_clamped = min(max(velocity_ms, v_min), v_max)

    travel_time = (length / velocity_ms_clamped) / 60.0

    return travel_time, velocity_ms_clamped


@njit(cache=True)
def _calculate_channel_flow(length, manning_channel, depth_m, slope, width, side_slope_m,
                             v_min, v_max):
    """
    Channel-flow travel time (Eq. 9 of the manuscript), rectangular or
    trapezoidal cross-section (Manning's equation).
    """
    if side_slope_m > 0.0:
        # Trapezoidal
        b = width - 2.0 * side_slope_m * depth_m
        if b <= 0.0:
            b = width * 0.2
        A = depth_m * (b + side_slope_m * depth_m)
        P = b + 2.0 * depth_m * math.sqrt(1.0 + side_slope_m * side_slope_m)
    else:
        # Rectangular
        A = width * depth_m
        P = width + 2.0 * depth_m

    if P <= 0.0 or A <= 0.0:
        return -1.0, np.nan

    R = A / P

    v_ms = (1.0 / manning_channel) * (R ** (2.0 / 3.0)) * math.sqrt(slope)
    v_ms_clamped = min(max(v_ms, v_min), v_max)

    if v_ms_clamped <= 0.0:
        return -1.0, np.nan

    travel_time = (length / v_ms_clamped) / 60.0

    return travel_time, v_ms_clamped


@njit(cache=True)
def _get_depth_from_flow_type(fval):
    """
    Standard flow depth (m) per flow-regime code, following the
    site-specific area-to-depth relationship of Sect. 2.3.2a:
      2.0 -> < 5 ha    -> 7.6 cm
      3.0 -> 5-50 ha   -> 12.2 cm
      4.0 -> 50-100 ha -> 20.0 cm
      5.0 -> > 100 ha  -> 30.0 cm
    """
    if fval == 2.0:
        return 0.076
    elif fval == 3.0:
        return 0.122
    elif fval == 4.0:
        return 0.20
    elif fval == 5.0:
        return 0.30
    return -1.0


@njit(cache=True)
def _compute_travel_time_core(
    dem_raster, catchment, flow_direction, flow_type,
    cell_size, ous_raster, manning_values, P24y2,
    slope_min, v_sheet_min, v_sheet_max, v_shallow_min, v_shallow_max,
    streams_width, channel_depth_bv, channel_side_slope_m, v_channel_min, v_channel_max,
    outlet_row, outlet_col, slope_channel_raster
):
    """
    Numba-accelerated core of the SCS-velocity travel-time computation.

    slope_channel_raster: optional per-reach slope raster (NaN-filled if
    not used).
    """
    # Inverted D8 directions (used to find upstream neighbours)
    directions = np.array([2, 4, 8, 16, 32, 64, 128, 1], dtype=np.int32)
    d_rows = np.array([0, -1, -1, -1, 0, 1, 1, 1], dtype=np.int32)
    d_cols = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)

    diagonal_dirs = np.array([4, 16, 64, 1], dtype=np.int32)

    nrows, ncols = dem_raster.shape

    travel_time_map = np.full((nrows, ncols), np.nan, dtype=np.float32)
    velocity_map = np.full((nrows, ncols), np.nan, dtype=np.float32)
    travel_time_map[outlet_row, outlet_col] = 0.0

    cardinal_length = cell_size
    diagonal_length = cell_size * np.sqrt(2)

    # Breadth-first propagation queue (pre-allocated array, not a Python list)
    max_pixels = nrows * ncols
    queue = np.zeros((max_pixels, 2), dtype=np.int32)
    queue[0, 0] = outlet_row
    queue[0, 1] = outlet_col
    queue_start = 0
    queue_end = 1

    total_pixels = 0
    unmatched_manning = 0

    # Default Manning's n values (used only if no match is found in the table)
    default_manning_sheet = 0.101
    default_manning_shallow = 0.05
    default_manning_channel = 0.03

    while queue_start < queue_end:
        r = queue[queue_start, 0]
        c = queue[queue_start, 1]
        queue_start += 1

        for i in range(8):
            direction = directions[i]
            new_r = r + d_rows[i]
            new_c = c + d_cols[i]

            if not (0 <= new_r < nrows and 0 <= new_c < ncols):
                continue
            if catchment[new_r, new_c] != 1:
                continue
            if flow_direction[new_r, new_c] != direction:
                continue

            is_diagonal = False
            for diag_dir in diagonal_dirs:
                if direction == diag_dir:
                    is_diagonal = True
                    break
            length = diagonal_length if is_diagonal else cardinal_length

            # Slope: use the per-reach channel slope where available,
            # otherwise fall back to the local DEM gradient
            fval = flow_type[new_r, new_c]

            slope = slope_min
            if fval == 6.0:
                s_reach = slope_channel_raster[new_r, new_c]
                if np.isfinite(s_reach) and s_reach > 0:
                    slope = max(s_reach, slope_min)
                else:
                    raw_slope = (dem_raster[new_r, new_c] - dem_raster[r, c]) / length
                    slope = max(abs(raw_slope), slope_min)
            else:
                raw_slope = (dem_raster[new_r, new_c] - dem_raster[r, c]) / length
                slope = max(abs(raw_slope), slope_min)

            if not (0 <= new_r < ous_raster.shape[0] and 0 <= new_c < ous_raster.shape[1]):
                continue

            ous_code = ous_raster[new_r, new_c]
            total_pixels += 1

            # Look up Manning's n for this land-use code
            manning_sheet = default_manning_sheet
            manning_shallow = default_manning_shallow
            manning_channel = default_manning_channel
            found = False

            for j in range(manning_values.shape[0]):
                if manning_values[j, 0] == ous_code:
                    manning_sheet = manning_values[j, 1]
                    manning_shallow = manning_values[j, 2]
                    manning_channel = manning_values[j, 4]
                    found = True
                    break

            if not found:
                unmatched_manning += 1

            manning_sheet = max(manning_sheet, 0.015)
            manning_shallow = max(manning_shallow, 0.015)
            manning_channel = max(manning_channel, 0.010)

            travel_time = -1.0
            velocity_ms_clamped = np.nan

            # Sheet flow (code 1)
            if fval == 1.0:
                travel_time, velocity_ms_clamped = _calculate_sheet_flow(
                    length, manning_sheet, P24y2, slope, v_sheet_min, v_sheet_max
                )

            # Shallow concentrated flow (codes 2-3)
            elif fval == 2.0 or fval == 3.0:
                depth_m = _get_depth_from_flow_type(fval)
                travel_time, velocity_ms_clamped = _calculate_shallow_flow(
                    length, manning_shallow, depth_m, slope,
                    v_shallow_min, v_shallow_max
                )

            # Morphological shallow-to-channel transition (codes 4-5)
            elif fval == 4.0 or fval == 5.0:
                depth_m = _get_depth_from_flow_type(fval)
                travel_time, velocity_ms_clamped = _calculate_channel_flow(
                    length,
                    manning_shallow,
                    depth_m,
                    slope,
                    cell_size,
                    0.0,          # rectangular cross-section
                    v_shallow_min,
                    v_shallow_max
                )

            # Mapped channel (code 6)
            elif fval == 6.0:
                w = streams_width[new_r, new_c]
                if w <= 0.0:
                    w = cell_size * 0.5

                h = channel_depth_bv
                if h <= 0.0:
                    h = 0.5  # fallback depth (m), see Veeck et al. (2020)

                travel_time, velocity_ms_clamped = _calculate_channel_flow(
                    length,
                    manning_channel,
                    h,
                    slope,
                    w,
                    channel_side_slope_m,
                    v_channel_min,
                    v_channel_max
                )

            if travel_time < 0:
                continue

            new_tt = travel_time_map[r, c] + travel_time

            if np.isnan(travel_time_map[new_r, new_c]) or new_tt < travel_time_map[new_r, new_c]:
                travel_time_map[new_r, new_c] = new_tt
                velocity_map[new_r, new_c] = velocity_ms_clamped

                if queue_end < max_pixels:
                    queue[queue_end, 0] = new_r
                    queue[queue_end, 1] = new_c
                    queue_end += 1

    return travel_time_map, velocity_map, total_pixels, unmatched_manning


def calculate_travel_time_scs(
    dem_raster, catchment, flow_accumulation, flow_direction, flow_map,
    cell_size, ous_raster, manning_values,
    P24y2=38.6,
    slope_min=0.005,
    v_sheet_min=0.02, v_sheet_max=2.0,
    v_shallow_min=0.02, v_shallow_max=2.0,
    streams_width=None, channel_depth_bv=None, channel_side_slope_m=0.0,
    v_channel_min=0.1, v_channel_max=6.0,
    slope_channel_raster=None
):
    """
    Compute the SCS-velocity-method travel-time raster (Sect. 2.3.2a),
    Numba-accelerated.

    Additional channel parameters:
    - streams_width : known channel-width raster (m), or None
    - channel_depth_bv : characteristic catchment channel depth (m), or
      None for the built-in fallback
    - channel_side_slope_m : channel bank side slope (m/m)
    - v_channel_min, v_channel_max : channel velocity bounds (m/s)
    - slope_channel_raster : optional per-reach slope raster
    - flow_map : flow-regime raster from define_sheet_channel

    Returns:
        travel_time_map : 2D array, travel time in minutes
        velocity_map : 2D array, velocity in m/s
    """
    if isinstance(dem_raster, np.ma.MaskedArray):
        dem_raster = np.ma.filled(dem_raster, np.nan)
    if isinstance(flow_direction, np.ma.MaskedArray):
        flow_direction = np.ma.filled(flow_direction, 0)
    if isinstance(flow_accumulation, np.ma.MaskedArray):
        flow_accumulation = np.ma.filled(flow_accumulation, 0)
    if isinstance(flow_map, np.ma.MaskedArray):
        flow_map = np.ma.filled(flow_map, np.nan)
    if isinstance(ous_raster, np.ma.MaskedArray):
        ous_raster = np.ma.filled(ous_raster, 0)
    if isinstance(catchment, np.ma.MaskedArray):
        catchment = np.ma.filled(catchment, 0)

    # Type casting for Numba: all arrays must use consistent, plain dtypes
    dem_raster = np.ascontiguousarray(dem_raster, dtype=np.float32)
    flow_direction = np.ascontiguousarray(flow_direction, dtype=np.int32)
    flow_accumulation = np.ascontiguousarray(flow_accumulation, dtype=np.float32)
    flow_map = np.ascontiguousarray(flow_map, dtype=np.float32)
    ous_raster = np.ascontiguousarray(ous_raster, dtype=np.float32)
    catchment = np.ascontiguousarray(catchment, dtype=np.int32)

    # manning_values must be float32/float64, not a Python-object array
    manning_values = np.ascontiguousarray(manning_values, dtype=np.float32)

    if streams_width is None:
        streams_width_arr = np.zeros(dem_raster.shape, dtype=np.float32)
    else:
        streams_width_arr = np.ascontiguousarray(streams_width, dtype=np.float32)

    channel_depth_bv_f = float(channel_depth_bv) if channel_depth_bv is not None else -1.0
    channel_side_slope_m = float(channel_side_slope_m)
    v_channel_min = float(v_channel_min)
    v_channel_max = float(v_channel_max)

    # Catchment outlet = pixel of maximum flow accumulation
    outlet_row, outlet_col = np.unravel_index(
        np.nanargmax(flow_accumulation),
        flow_accumulation.shape
    )

    cell_size = float(cell_size)
    P24y2 = float(P24y2)
    slope_min = float(slope_min)
    v_sheet_min = float(v_sheet_min)
    v_sheet_max = float(v_sheet_max)
    v_shallow_min = float(v_shallow_min)
    v_shallow_max = float(v_shallow_max)
    outlet_row = int(outlet_row)
    outlet_col = int(outlet_col)

    if slope_channel_raster is not None:
        slope_channel_arr = np.ascontiguousarray(slope_channel_raster, dtype=np.float32)
    else:
        slope_channel_arr = np.full(dem_raster.shape, np.nan, dtype=np.float32)

    travel_time_map, velocity_map, total_pixels, unmatched_manning = _compute_travel_time_core(
        dem_raster, catchment, flow_direction, flow_map,
        cell_size, ous_raster, manning_values, P24y2,
        slope_min, v_sheet_min, v_sheet_max, v_shallow_min, v_shallow_max,
        streams_width_arr, channel_depth_bv_f, channel_side_slope_m, v_channel_min, v_channel_max,
        outlet_row, outlet_col, slope_channel_arr
    )

    # Post-processing: round to the nearest integer minute (Sect. 2.3.5).
    #
    # A 5-minute floor was previously applied here. It was removed after
    # tracing its likely provenance (NRCS/TR-55 minimum-Tc-for-design ->
    # Costa et al. 2019's pixel-scale TR-55 adaptation -> Veeck et
    # al./Hidropixel's pixel-to-pixel travel time -> Grimaldi et al.'s
    # distributed velocity/flow-time approach) and finding that the
    # 5-minute value itself is not clearly attributable to any of these
    # sources at the *elementary pixel travel-time* step specifically
    # (Grimaldi et al. instead impose a velocity bound of 0.02-2.0 m/s,
    # already implemented via v_sheet_min/max and v_shallow_min/max
    # above). Concretely, the floor was also forcing the outlet pixel's
    # own travel time (explicitly initialised to 0.0 above) up to 5 min,
    # distorting the reference point used throughout downstream
    # calculations (including the spatial-distribution algorithm of
    # Sect. 2.4.2, where nearby pixels' Tv is measured relative to this
    # reference) and flattening the fine Tv gradient near outlets and
    # confluences -- precisely where the manuscript documents local peak
    # amplification (Sect. 3.3). Removing it lets travel times take their
    # physically computed value, down to 0 min at the outlet itself.
    nrows, ncols = travel_time_map.shape
    for ro in range(nrows):
        for co in range(ncols):
            if catchment[ro, co] == 1 and not np.isnan(travel_time_map[ro, co]):
                travel_time_map[ro, co] = round(travel_time_map[ro, co])

    logger.info(f"Pixels processed: {total_pixels}")
    logger.info(f"Pixels with no Manning's n match: {unmatched_manning}")

    return travel_time_map, velocity_map


# ============================================================
# SWRRB travel time (Numba-accelerated, Sect. 2.3.2b)
# ============================================================

@njit(cache=True)
def _compute_travel_time_swrrb_core(
    dem_raster, catchment, flow_direction, flow_map, flow_accumulation,
    cell_size, ous_raster, manning_values, min_slope,
    outlet_row, outlet_col
):
    """
    Numba-accelerated core of the SWRRB travel-time computation
    (Williams et al., 1985; Eqs. 11-13 of the manuscript).

    T_sheet   = ((L * n_sheet)^0.6) / (18 * S^0.3) * 60 minutes
    T_channel = (0.62 * L_km * n_channel^0.75) / (A_eff^0.125 * S^0.375) * 60 minutes

    Slopes are computed between the start of each homogeneous segment
    (sheet or channel) and the outlet, per the manuscript's Sect. 2.3.2b.
    """
    nrows, ncols = dem_raster.shape

    directions = np.array([2, 4, 8, 16, 32, 64, 128, 1], dtype=np.int32)
    d_rows = np.array([0, -1, -1, -1, 0, 1, 1, 1], dtype=np.int32)
    d_cols = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int32)

    diagonal_dirs = np.array([4, 16, 64, 1], dtype=np.int32)

    travel_time_map = np.full((nrows, ncols), np.nan, dtype=np.float32)
    travel_time_map[outlet_row, outlet_col] = 0.0

    cardinal_length = cell_size
    diagonal_length = cell_size * np.sqrt(2)

    # Per-pixel running aggregate:
    # [sheet_count, sheet_length_m, sheet_manning_sum, sheet_start_dem,
    #  channel_count, channel_length_km, channel_manning_sum, channel_start_dem]
    agg = np.zeros((nrows, ncols, 8), dtype=np.float32)

    max_pixels = nrows * ncols
    queue = np.zeros((max_pixels, 2), dtype=np.int32)
    queue[0, 0] = outlet_row
    queue[0, 1] = outlet_col
    queue_start = 0
    queue_end = 1

    default_manning_sheet = 0.101
    default_manning_channel = 0.03

    # Effective drainage area (km^2)
    A_eff = (flow_accumulation[outlet_row, outlet_col] * cell_size * cell_size) / 1e6
    if A_eff <= 0:
        A_eff = 0.01  # fallback

    total_pixels = 0

    while queue_start < queue_end:
        d_r = queue[queue_start, 0]
        d_c = queue[queue_start, 1]
        queue_start += 1

        for i in range(8):
            direction = directions[i]
            u_r = d_r + d_rows[i]
            u_c = d_c + d_cols[i]

            if not (0 <= u_r < nrows and 0 <= u_c < ncols):
                continue
            if catchment[u_r, u_c] != 1:
                continue
            if flow_direction[u_r, u_c] != direction:
                continue

            is_diagonal = False
            for diag_dir in diagonal_dirs:
                if direction == diag_dir:
                    is_diagonal = True
                    break
            length = diagonal_length if is_diagonal else cardinal_length

            ous_code = ous_raster[u_r, u_c]
            manning_sheet = default_manning_sheet
            manning_channel = default_manning_channel

            for j in range(manning_values.shape[0]):
                if manning_values[j, 0] == ous_code:
                    manning_sheet = manning_values[j, 1]
                    manning_channel = manning_values[j, 4]
                    break

            manning_sheet = max(manning_sheet, 0.015)
            manning_channel = max(manning_channel, 0.010)

            fval = flow_map[u_r, u_c]
            u_type = 1 if fval <= 1 else 2  # 1 = sheet, 2 = channel

            downstream = agg[d_r, d_c, :]
            new_agg = np.zeros(8, dtype=np.float32)

            if u_type == 1:  # sheet
                if downstream[0] > 0:  # already in a sheet-flow segment
                    new_agg[0] = 1 + downstream[0]
                    new_agg[1] = length + downstream[1]
                    new_agg[2] = manning_sheet + downstream[2]
                    new_agg[3] = downstream[3]
                else:  # new sheet-flow segment starts here
                    new_agg[0] = 1
                    new_agg[1] = length
                    new_agg[2] = manning_sheet
                    new_agg[3] = dem_raster[u_r, u_c]

                new_agg[4] = downstream[4]
                new_agg[5] = downstream[5]
                new_agg[6] = downstream[6]
                new_agg[7] = downstream[7]

            else:  # channel
                new_agg[4] = 1 + downstream[4]
                new_agg[5] = (length / 1000.0) + downstream[5]
                new_agg[6] = manning_channel + downstream[6]

                if downstream[4] == 0:  # new channel segment starts here
                    new_agg[7] = dem_raster[u_r, u_c]
                else:
                    new_agg[7] = downstream[7]

                new_agg[0] = downstream[0]
                new_agg[1] = downstream[1]
                new_agg[2] = downstream[2]
                new_agg[3] = downstream[3]

            T_sheet = 0.0
            T_channel = 0.0

            if new_agg[0] > 0:
                avg_manning_sheet = new_agg[2] / new_agg[0]
                sheet_length = new_agg[1]
                sheet_start = new_agg[3]

                dh_sheet = sheet_start - dem_raster[d_r, d_c]
                if dh_sheet < 0:
                    dh_sheet = 0.0
                slope_sheet = max(min_slope, dh_sheet / sheet_length if sheet_length > 0 else min_slope)

                T_sheet = ((sheet_length * avg_manning_sheet) ** 0.6) / (18.0 * (slope_sheet ** 0.3)) * 60.0

            if new_agg[4] > 0:
                avg_manning_channel = new_agg[6] / new_agg[4]
                channel_length_km = new_agg[5]
                channel_start = new_agg[7]

                dh_channel = channel_start - dem_raster[outlet_row, outlet_col]
                if dh_channel < 0:
                    dh_channel = 0.0
                channel_length_m = channel_length_km * 1000.0
                slope_channel = max(min_slope, dh_channel / channel_length_m if channel_length_m > 0 else min_slope)

                T_channel = (0.62 * channel_length_km * (avg_manning_channel ** 0.75)) / \
                            ((A_eff ** 0.125) * (slope_channel ** 0.375)) * 60.0

            Tv_candidate = T_sheet + T_channel

            if np.isnan(travel_time_map[u_r, u_c]) or Tv_candidate < travel_time_map[u_r, u_c]:
                travel_time_map[u_r, u_c] = Tv_candidate
                agg[u_r, u_c, :] = new_agg

                if queue_end < max_pixels:
                    queue[queue_end, 0] = u_r
                    queue[queue_end, 1] = u_c
                    queue_end += 1

                total_pixels += 1

    return travel_time_map, total_pixels


def calculate_travel_time_swrrb(
    dem_raster, catchment, flow_accumulation, flow_direction, flow_map,
    cell_size, ous_raster, manning_values,
    min_slope=0.005
):
    """
    Compute the SWRRB travel-time raster, Numba-accelerated.

    Returns:
        travel_time_map: 2D array of travel times (minutes)
    """
    if isinstance(dem_raster, np.ma.MaskedArray):
        dem_raster = np.ma.filled(dem_raster, np.nan)
    if isinstance(flow_direction, np.ma.MaskedArray):
        flow_direction = np.ma.filled(flow_direction, 0)
    if isinstance(flow_accumulation, np.ma.MaskedArray):
        flow_accumulation = np.ma.filled(flow_accumulation, 0)
    if isinstance(flow_map, np.ma.MaskedArray):
        flow_map = np.ma.filled(flow_map, np.nan)
    if isinstance(ous_raster, np.ma.MaskedArray):
        ous_raster = np.ma.filled(ous_raster, 0)
    if isinstance(catchment, np.ma.MaskedArray):
        catchment = np.ma.filled(catchment, 0)

    dem_raster = np.ascontiguousarray(dem_raster, dtype=np.float32)
    flow_direction = np.ascontiguousarray(flow_direction, dtype=np.int32)
    flow_accumulation = np.ascontiguousarray(flow_accumulation, dtype=np.float32)
    flow_map = np.ascontiguousarray(flow_map, dtype=np.float32)
    ous_raster = np.ascontiguousarray(ous_raster, dtype=np.float32)
    catchment = np.ascontiguousarray(catchment, dtype=np.int32)
    manning_values = np.ascontiguousarray(manning_values, dtype=np.float32)

    outlet_row, outlet_col = np.unravel_index(
        np.nanargmax(flow_accumulation),
        flow_accumulation.shape
    )

    cell_size = float(cell_size)
    min_slope = float(min_slope)
    outlet_row = int(outlet_row)
    outlet_col = int(outlet_col)

    travel_time_map, total_pixels = _compute_travel_time_swrrb_core(
        dem_raster, catchment, flow_direction, flow_map, flow_accumulation,
        cell_size, ous_raster, manning_values, min_slope,
        outlet_row, outlet_col
    )

    # Post-processing: same rounding convention as calculate_travel_time_scs
    # (round to the nearest integer minute, no floor) -- see the note
    # there for the rationale behind removing the earlier 5-minute floor.
    nrows, ncols = travel_time_map.shape
    for ro in range(nrows):
        for co in range(ncols):
            if catchment[ro, co] == 1 and not np.isnan(travel_time_map[ro, co]):
                travel_time_map[ro, co] = round(travel_time_map[ro, co])

    logger.info(f"SWRRB: {total_pixels} pixels processed")

    return travel_time_map
