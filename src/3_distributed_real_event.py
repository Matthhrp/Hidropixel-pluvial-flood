# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
3_distributed_real_event.py

Generates a spatially distributed peak-discharge (Qp) and time-to-peak
(Tp) raster for a single observed rainfall-runoff event, by applying
Hidropixel iteratively to every pixel of the concentrated flow network
as a temporary outlet (Sect. 2.4.2 of the manuscript). Also exports
individual hydrographs at a set of spatially spaced sample pixels, to
illustrate spatial variability (Sect. 3.3.1, Fig. 10).

Approach:
  1. Load the observed hyetograph for the requested event.
  2. Load the pre-computed rasters (CN, SCS travel time, DEM) for the
     catchment (produced by 1_preparation_inputs.py).
  3. For every pixel along the concentrated flow network, treat it as a
     temporary outlet: walk the D8 flow-direction graph upstream, and for
     each contributing pixel subtract the target pixel's own travel time
     from its own travel time. This reproduces the "dynamically
     offsetting the global travel time map" procedure described in
     Sect. 2.4.2, implemented here as a local graph traversal rather than
     a global array shift -- the two are mathematically equivalent for a
     well-formed D8 flow network, since subtracting a constant (the
     target pixel's Tv) from every upstream travel time is exactly what
     "resetting the downstream boundary condition to the target pixel"
     means.
  4. Export the resulting Qp/Tp rasters, plus individual hydrographs at a
     handful of pixels spaced >= SPACING_M apart, to Excel files.

PREREQUISITE: run 1_preparation_inputs.py first.

PERFORMANCE NOTE: this implementation performs the upstream graph
traversal in pure Python (no Numba, no caching of upstream sets across
neighbouring target pixels -- only the resulting unit hydrographs are
cached). This is adequate for a single catchment/event at a time, but is
NOT the implementation behind the "~2 minutes per storm, ~8,700 temporary
outlets" benchmark of Sect. 2.3.5 / Appendix B: that benchmark was
produced by a separate, Numba-parallel (CSR graph + `prange`)
implementation (`hidropixel_propagation` / `_propagation_prange` /
`build_upstream_csr`) built for the larger-scale (AQUALIM / Wallonia-wide)
pipeline. That optimised engine targets the double-triangle design-storm
formulation (Sect. 2.4.1) rather than observed time-series rainfall, and
depends on an `idf_utils.py` module (Montana-coefficient lookup, IDF
tables) not yet available in this repository -- see README.md.
"""

import re
import sys
import logging
from datetime import datetime
from collections import OrderedDict, Counter

import numpy as np
import pandas as pd
import rasterio

import config
from fonctions_1 import (
    extract_lu_year,
    load_basin_rasters,
    validate_rasters,
    get_pluie_file_for_bv,
    read_CN_Manning,
    save_raster,
)
from fonctions_2 import (
    compute_hidropixel_hydrograph,
    methode_SCS_pluie_real,
)

# ============================================================
# Logging configuration
# ============================================================

config.LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = config.LOG_DIR / f"hidropixel_distributed_events_{datetime.now():%Y%m%d_%H%M%S}.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================
# RUN CONFIGURATION
# ============================================================

CONV_TIMESTEPS = 1000  # convolution time-step count
METHODE = "jain"        # SCS-CN volumetric method (Sect. 3.1: Jain is the adopted method)
SPACING_M = config.SPACING_M  # minimum spacing between sampled hydrograph pixels (m)
SEUIL_PIXELS_AXES = config.SEUIL_PIXELS_AXES  # min. contributing area (px) for a flow-path pixel

# Existing-output handling: if True, previously generated outputs are
# reused as-is rather than being recomputed/overwritten.
REUSE_EXISTING_OUTPUTS = True

# CN / Manning's n lookup table
CN_VALUES, MANNING_VALUES = read_CN_Manning(str(config.CN_TABLE), config.CN_SHEET)
MANNING_VALUES[:, 0] = MANNING_VALUES[:, 0].astype(int)

# Event to process. This script processes ONE observed event at a time
# (matching the single-event application of Sect. 3.3.1 / Fig. 10); loop
# externally over EVENTS if several events need spatial maps.
BV_ID = 11
EVENT_NAME = "P02012024_pt3"


# ============================================================
# Support functions
# ============================================================

def _resolve_precalc_raster(precalc_root, bv, lu, kind):
    """
    Resolve a pre-computed raster path under rasters_precalc_BV<id>/.

    A short list of legacy filename variants (different casing / no
    zero-padding on the LU year) is also tried, for backward
    compatibility with rasters generated before the naming convention was
    unified with 1_preparation_inputs.py -- new runs should only ever
    produce the canonical (first) variant.
    """
    base = precalc_root / f"rasters_precalc_BV{bv}"
    if kind == "cn":
        candidates = [
            base / f"CN_BV{bv}_LU{lu:02d}.tif",
            base / f"CN_BV{bv}_LU{lu}.tif",
        ]
    elif kind == "tt_scs":
        candidates = [
            base / f"tv_scs_BV{bv}_LU{lu:02d}.tif",
            base / f"Tv_scs_BV{bv}_LU{lu}.tif",
            base / f"Tv_scs_BV{bv}_LU{lu:02d}.tif",
        ]
    else:
        raise ValueError(f"Unknown raster kind: {kind}")

    return next((p for p in candidates if p.exists()), None)


def _find_col(cols, candidates):
    """Find a column among candidates (case-insensitive, whitespace-normalised)."""
    def _norm_col(name):
        return re.sub(r"\s+", " ", str(name).strip().lower())

    norm_map = {_norm_col(c): c for c in cols}
    for cand in candidates:
        key = _norm_col(cand)
        if key in norm_map:
            return norm_map[key]
    return None


def load_real_rainfall(bv, event_name):
    """
    Load the observed rainfall for a specific event.

    Returns:
        tuple: (time_min_array, rainfall_intensities, total_depth, dt_minutes)
    """
    pluie_file = get_pluie_file_for_bv(bv, config.DEFAULT_RAINFALL_FILE, config.SPECIAL_RAINFALL_FILES)

    if not pluie_file.exists():
        raise FileNotFoundError(f"Rainfall workbook not found: {pluie_file}")

    logger.info(f"Loading rainfall from: {pluie_file}")

    xls = pd.ExcelFile(pluie_file)

    if event_name not in xls.sheet_names:
        raise ValueError(f"Sheet {event_name} not found. Available: {xls.sheet_names}")

    df = pd.read_excel(xls, sheet_name=event_name)

    time_col = _find_col(df.columns, [
        "time_rain_list_5min", "Time_h", "Time (h)", "Time", "time", "t (h)", "time_min",
    ])
    p_col = _find_col(df.columns, [
        "hauteur_rain_list_5min", "P (mm)", "P_mm", "Rain (mm)", "Rain",
    ])

    if time_col is None or p_col is None:
        raise ValueError(f"Time or rainfall column not found: time_col={time_col}, p_col={p_col}")

    df[time_col] = pd.to_numeric(df[time_col], errors='coerce')
    df[p_col] = pd.to_numeric(df[p_col], errors='coerce')
    df = df.dropna(subset=[time_col])

    time_raw = df[time_col].to_numpy(dtype=float)
    pluie_heights = df[p_col].to_numpy(dtype=float)

    # Infer the time step (minutes) from the time column itself
    if len(time_raw) > 1:
        dt_candidates = np.diff(time_raw)
        dt_candidates = dt_candidates[np.isfinite(dt_candidates) & (dt_candidates > 0)]
        dt_min = float(np.nanmedian(dt_candidates)) if len(dt_candidates) > 0 else 5.0
    else:
        dt_min = 5.0

    # Guard against a mis-inferred time step (e.g. a time column in hours)
    if dt_min < 0.1 or dt_min > 60.0:
        dt_min = 5.0

    rainfall_intensities = pluie_heights / dt_min * 60.0
    total_depth = float(np.nansum(pluie_heights))

    logger.info(f"  Hyetograph: {len(time_raw)} points, P_tot={total_depth:.2f} mm, dt={dt_min:.1f} min")

    return time_raw, rainfall_intensities, total_depth, dt_min


def select_distributed_pixels(raster_path, spacing_m, cell_size_m=1.0, valid_mask=None):
    """
    Select pixels at least spacing_m apart, for individual hydrograph
    export. Selection is deterministic (one pixel per spacing_px x
    spacing_px grid block) rather than random.

    Args:
        raster_path: reference raster path
        spacing_m: minimum spacing (m)
        cell_size_m: pixel size (m)
        valid_mask: optional boolean mask restricting eligible pixels

    Returns:
        list of (row, col) tuples
    """
    with rasterio.open(raster_path) as src:
        data = src.read(1, masked=True)
    data = np.asarray(data.filled(np.nan), dtype=float)

    spacing_px = int(np.ceil(spacing_m / cell_size_m))
    if valid_mask is None:
        rows, cols = np.where(np.isfinite(data))
    else:
        rows, cols = np.where(np.asarray(valid_mask, dtype=bool))

    if len(rows) == 0:
        logger.warning(f"No valid pixel in {raster_path}")
        return []

    # Grid-block sampling: one pixel per spacing_px x spacing_px block,
    # guaranteeing stable spatial coverage.
    selected = []
    occupied_cells = set()
    for r, c in zip(rows, cols):
        key = (int(r // spacing_px), int(c // spacing_px))
        if key not in occupied_cells:
            occupied_cells.add(key)
            selected.append((int(r), int(c)))

    logger.info(f"Selected {len(selected)} pixels for hydrograph export (spacing={spacing_m} m)")
    return selected


def build_upstream_graph(flow_dir, ws_mask):
    """Build the upstream adjacency list from a D8 flow-direction raster."""
    d8 = {
        2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1),
        32: (0, -1), 64: (-1, -1), 128: (-1, 0), 1: (-1, 1)
    }

    nrows, ncols = flow_dir.shape
    upstream = [[[] for _ in range(ncols)] for _ in range(nrows)]

    for r in range(nrows):
        for c in range(ncols):
            if ws_mask[r, c] != 1:
                continue
            code = int(flow_dir[r, c]) if np.isfinite(flow_dir[r, c]) else -1
            if code not in d8:
                continue
            dr, dc = d8[code]
            rr, cc = r + dr, c + dc
            if 0 <= rr < nrows and 0 <= cc < ncols and ws_mask[rr, cc] == 1:
                upstream[rr][cc].append((r, c))

    return upstream


def compute_distributed_hydrograph_at_pixel(
    pixel_row, pixel_col,
    tt_map, CN_raster, ws_aligned, upstream_graph, cell_size_m,
    time_min_array, rainfall_intensities, total_depth,
    dt_minutes, conv_timesteps, methode, hydro_cache, time_step
):
    """
    Compute the distributed hydrograph at a single pixel, treating it as a
    temporary outlet (Sect. 2.4.2): walk the upstream flow network and lag
    each contributing pixel's unit hydrograph by (Tv_upstream - Tv_target),
    i.e. by its travel time relative to the target pixel rather than to
    the true catchment outlet. Returns the discharge (l/s) concentrated
    at this pixel from its own contributing area.
    """
    tt_ref = float(tt_map[pixel_row, pixel_col]) if np.isfinite(tt_map[pixel_row, pixel_col]) else np.nan
    if not np.isfinite(tt_ref):
        return np.array([])

    # Iterative upstream traversal
    stack = [(pixel_row, pixel_col)]
    visited = {(pixel_row, pixel_col)}
    pairs = []

    while stack:
        r, c = stack.pop()
        for ru, cu in upstream_graph[r][c]:
            if (ru, cu) in visited:
                continue
            visited.add((ru, cu))
            stack.append((ru, cu))

            tt_u = float(tt_map[ru, cu]) if np.isfinite(tt_map[ru, cu]) else np.nan
            cn_u = float(CN_raster[ru, cu]) if np.isfinite(CN_raster[ru, cu]) else np.nan
            if not np.isfinite(tt_u) or not np.isfinite(cn_u) or cn_u <= 0:
                continue

            dt_shift = tt_u - tt_ref
            if dt_shift < 0:
                continue

            # Snap to the model time step (alignment, not a reclassification)
            dt_shift = float(dt_minutes * round(dt_shift / dt_minutes))
            pairs.append((dt_shift, cn_u))

    # Local contribution of the target pixel itself
    cn_ref = float(CN_raster[pixel_row, pixel_col]) if np.isfinite(CN_raster[pixel_row, pixel_col]) else np.nan
    if np.isfinite(cn_ref) and cn_ref > 0:
        pairs.append((0.0, cn_ref))

    if not pairs:
        return np.array([])

    pair_counts = Counter(pairs)
    cell_area_m2 = float(cell_size_m) ** 2
    duration_min = float(time_min_array[-1] - time_min_array[0]) if len(time_min_array) > 1 else float(len(rainfall_intensities) * dt_minutes)
    intens = np.asarray(rainfall_intensities, dtype=np.float64)

    hydro = np.zeros(int(time_step), dtype=np.float64)
    for (dt_shift, cn_val), count in pair_counts.items():
        key = (float(dt_shift), float(cn_val), float(dt_minutes), str(methode).lower(), int(time_step))
        if key in hydro_cache:
            uh = hydro_cache[key]
        else:
            try:
                uh, _ = methode_SCS_pluie_real(
                    bv=float(cell_area_m2),
                    hauteur_totale_pluie=float(total_depth),
                    temps_pluie_total=float(duration_min),
                    intensite_pluie=intens,
                    tv=float(dt_shift),
                    cn=float(cn_val),
                    convolution_time_max=int(time_step),
                    DT=float(dt_minutes),
                    type_val=0,
                    methode=methode,
                )
                uh = np.asarray(uh, dtype=np.float64).ravel()
            except Exception:
                continue
            hydro_cache[key] = uh

        n = min(len(hydro), len(uh))
        hydro[:n] += uh[:n] * int(count)

    return hydro


def process_event_distributed(bv, event_name):
    """
    Process one observed event: generate the distributed Qp/Tp rasters
    and export hydrographs at a set of spatially spaced pixels.
    """
    try:
        logger.info(f"{'='*60}")
        logger.info(f"Processing catchment {bv} - event {event_name}")
        logger.info(f"{'='*60}")

        # 1) Load the observed rainfall
        time_min_raw, rainfall_intensities, total_depth, dt_min = load_real_rainfall(bv, event_name)

        # 2) Extract the land-use year
        try:
            lu = extract_lu_year(event_name, bv)
            logger.info(f"  LU year extracted from event name: {lu}")
        except Exception as e:
            logger.error(f"  Error extracting the LU year: {e}")
            return None

        # 3) Load the catchment's static rasters
        try:
            raster_paths = validate_rasters(bv, lu, config.INPUT_CLEAN)
            rasters = load_basin_rasters(raster_paths)
            logger.info(f"  Rasters loaded: {rasters['basin_area_m2']/1e4:.2f} ha")
        except Exception as e:
            logger.error(f"  Error loading rasters: {e}")
            return None

        # 4) Load the pre-computed CN raster
        cn_path = _resolve_precalc_raster(config.PRECALC_ROOT, bv, lu, "cn")
        if cn_path is None:
            logger.error("  Missing CN raster (run 1_preparation_inputs.py first)")
            return None

        try:
            with rasterio.open(cn_path) as src:
                CN_raster = src.read(1, masked=True)
            CN_raster = np.asarray(CN_raster.filled(np.nan), dtype=np.float32)
            logger.info("  CN raster loaded")
        except Exception as e:
            logger.error(f"  Error reading the CN raster: {e}")
            return None

        # 5) Load the pre-computed SCS travel-time raster
        tt_scs_path = _resolve_precalc_raster(config.PRECALC_ROOT, bv, lu, "tt_scs")
        if tt_scs_path is None:
            logger.error("  Missing SCS travel-time raster (run 1_preparation_inputs.py first)")
            return None

        try:
            with rasterio.open(tt_scs_path) as src:
                tt_scs = src.read(1, masked=True)
            tt_scs = np.asarray(tt_scs.filled(np.nan), dtype=np.float32)
            logger.info("  Travel-time raster loaded")
        except Exception as e:
            logger.error(f"  Error reading the travel-time raster: {e}")
            return None

        # 6) Build the uniform time axis
        time_min_array = np.arange(len(rainfall_intensities)) * dt_min
        duration_min = float(time_min_array[-1] - time_min_array[0]) if len(time_min_array) > 1 else float(len(rainfall_intensities) * dt_min)
        max_tt = float(np.nanmax(tt_scs[np.isfinite(tt_scs)])) if np.isfinite(tt_scs).any() else 0.0
        time_step = int((duration_min + max_tt) / dt_min) + int(CONV_TIMESTEPS)

        ws_mask = np.asarray(rasters["ws_aligned"], dtype=np.uint8)
        upstream_graph = build_upstream_graph(np.asarray(rasters["d8_direction"], dtype=np.float32), ws_mask)
        hydro_cache = OrderedDict()

        # 7) Whole-catchment Hidropixel hydrograph (outlet reference, for QC)
        logger.info("  Computing the whole-catchment (outlet) hydrograph...")
        hydro_hidro_scs = compute_hidropixel_hydrograph(
            tt_scs, CN_raster, rasters["ws_aligned"], rasters["cell_size"],
            time_min_array, rainfall_intensities, total_depth,
            dt_minutes=dt_min, CONV_TIMESTEPS=CONV_TIMESTEPS, methode=METHODE
        )
        qp_outlet_hydro = float(np.nanmax(hydro_hidro_scs)) if len(hydro_hidro_scs) > 0 else float("nan")
        tp_outlet_hydro = float(np.nanargmax(hydro_hidro_scs) * dt_min) if len(hydro_hidro_scs) > 0 else float("nan")

        # Output folder
        output_dir = config.PRECALC_ROOT / "distributed_real_events" / f"BV{bv}_{event_name}"
        output_dir.mkdir(parents=True, exist_ok=True)
        qp_out_path = output_dir / "Qp_distributed.tif"
        tp_out_path = output_dir / "Tp_distributed.tif"

        # 8) Distributed Qp/Tp map (Sect. 2.4.2)
        logger.info("  Generating the distributed Qp map...")

        if REUSE_EXISTING_OUTPUTS and qp_out_path.exists() and tp_out_path.exists():
            logger.info("  Existing Qp/Tp rasters found: reusing without overwrite")
            with rasterio.open(qp_out_path) as src:
                qp_map = src.read(1).astype(np.float32)
            with rasterio.open(tp_out_path) as src:
                tp_map = src.read(1).astype(np.float32)
        else:
            qp_map = np.full_like(CN_raster, np.nan, dtype=np.float32)
            tp_map = np.full_like(CN_raster, np.nan, dtype=np.float32)

        # Concentrated-flow-path mask: the 0.5 ha flow-accumulation
        # threshold of Sect. 2.4.2 (SEUIL_PIXELS_AXES = 5000 px at 1 m
        # resolution) is the primary delineation criterion, matching the
        # manuscript text and the author's later, larger-scale (AQUALIM /
        # Wallonia) implementation of this same routine.
        #
        # `channel_mask` (mapped stream network with surveyed geometry --
        # width, cross-section) is an optional input, relevant only for
        # larger basins where such field/GIS survey data exists; it is
        # not populated for the Chastre catchment (a dry valley with no
        # permanent channel network, Sect. 2.1) and is therefore not used
        # here to delineate flow paths.
        facc = np.asarray(rasters.get("d8_accumulation", np.zeros_like(CN_raster)), dtype=float)
        axis_mask = np.isfinite(facc) & (facc >= float(SEUIL_PIXELS_AXES))

        cn_valid_mask = (
            np.isfinite(CN_raster)
            & (CN_raster >= 20.0)
            & (CN_raster <= 100.0)
            & (rasters["ws_aligned"] == 1)
            & axis_mask
        )

        logger.info(f"  Valid flow-path pixels: {int(np.count_nonzero(cn_valid_mask))}")

        if not (REUSE_EXISTING_OUTPUTS and qp_out_path.exists() and tp_out_path.exists()):
            rows, cols = np.where(cn_valid_mask)
            for r, c in zip(rows, cols):
                q_pixel = compute_distributed_hydrograph_at_pixel(
                    r, c,
                    tt_scs, CN_raster, rasters["ws_aligned"], upstream_graph, rasters["cell_size"],
                    time_min_array, rainfall_intensities, total_depth,
                    dt_min, CONV_TIMESTEPS, METHODE, hydro_cache, time_step
                )

                if len(q_pixel) > 0:
                    qp_map[r, c] = np.nanmax(q_pixel)
                    tp_map[r, c] = np.nanargmax(q_pixel) * dt_min

        facc_full = np.asarray(rasters.get("d8_accumulation", np.full_like(CN_raster, np.nan)), dtype=float)
        outlet_mask = np.isfinite(facc_full) & (rasters["ws_aligned"] == 1)
        if np.any(outlet_mask):
            rr, cc = np.where(outlet_mask)
            idx_out = int(np.argmax(facc_full[rr, cc]))
            r_out, c_out = int(rr[idx_out]), int(cc[idx_out])
            qp_at_outlet_pixel = float(qp_map[r_out, c_out]) if np.isfinite(qp_map[r_out, c_out]) else float("nan")
            tp_at_outlet_pixel = float(tp_map[r_out, c_out]) if np.isfinite(tp_map[r_out, c_out]) else float("nan")
        else:
            r_out, c_out = -1, -1
            qp_at_outlet_pixel = float("nan")
            tp_at_outlet_pixel = float("nan")

        logger.info(f"  Outlet hydrograph Qp: {qp_outlet_hydro:.2f} l/s (Tp={tp_outlet_hydro:.1f} min)")
        logger.info(
            f"  Outlet pixel (row={r_out}, col={c_out}) -> Qp_map={qp_at_outlet_pixel:.2f} l/s, "
            f"Tp_map={tp_at_outlet_pixel:.1f} min"
        )

        # 9) Save the distributed Qp/Tp layers
        if REUSE_EXISTING_OUTPUTS and qp_out_path.exists() and tp_out_path.exists():
            logger.info(f"  Distributed layers kept as-is: {output_dir.name}")
        else:
            save_raster(str(qp_out_path), qp_map, str(tt_scs_path))
            save_raster(str(tp_out_path), tp_map, str(tt_scs_path))
            logger.info(f"  Distributed layers saved: {output_dir.name}")

        # 10-12) Optional: individual hydrograph export at spaced sample
        # pixels (illustrative, Sect. 3.3.1). The Qp/Tp rasters above are
        # the manuscript result and are always generated regardless of
        # this toggle.
        selected_pixels = []
        if config.EXPORT_PIXEL_HYDROGRAPHS:
            selected_pixels = select_distributed_pixels(
                str(tt_scs_path),
                SPACING_M,
                cell_size_m=rasters["cell_size"],
                valid_mask=cn_valid_mask,
            )

            # Raster of sampled-pixel locations (unique ID per pixel)
            selected_pix_map = np.full_like(CN_raster, np.nan, dtype=np.float32)
            for pix_id, (r, c) in enumerate(selected_pixels, start=1):
                selected_pix_map[r, c] = float(pix_id)

            selected_pix_tif = output_dir / "selected_hydrogram_pixels.tif"
            if REUSE_EXISTING_OUTPUTS and selected_pix_tif.exists():
                logger.info(f"  Sampled-pixel layer kept as-is: {selected_pix_tif.name}")
            else:
                save_raster(str(selected_pix_tif), selected_pix_map, str(tt_scs_path))

            # Lookup table (row/col + pixel-centre XY coordinates)
            points_table_path = output_dir / "selected_hydrogram_pixels_coords.csv"
            if selected_pixels:
                with rasterio.open(tt_scs_path) as src_ref:
                    transform = src_ref.transform
                rows_sel = [int(r) for r, _ in selected_pixels]
                cols_sel = [int(c) for _, c in selected_pixels]
                xs, ys = rasterio.transform.xy(transform, rows_sel, cols_sel, offset="center")

                df_points = pd.DataFrame({
                    "pixel_id": np.arange(1, len(selected_pixels) + 1, dtype=int),
                    "pixel_row": rows_sel,
                    "pixel_col": cols_sel,
                    "x": np.asarray(xs, dtype=float),
                    "y": np.asarray(ys, dtype=float),
                    "hydrogram_file": [f"hydro_pixel_row{r:04d}_col{c:04d}.xlsx" for r, c in selected_pixels],
                })
                if REUSE_EXISTING_OUTPUTS and points_table_path.exists():
                    logger.info(f"  Sampled-pixel coordinates kept as-is: {points_table_path.name}")
                else:
                    df_points.to_csv(points_table_path, index=False)
                logger.info(f"  Sampled-pixel layer: {selected_pix_tif.name}")
                logger.info(f"  Sampled-pixel coordinates: {points_table_path.name}")

            logger.info(f"  Exporting hydrographs at {len(selected_pixels)} pixels...")

            hydro_excel_dir = output_dir / "hydrogrammes_pixels"
            hydro_excel_dir.mkdir(exist_ok=True)

            hydro_data_list = []

            for idx, (r, c) in enumerate(selected_pixels):
                try:
                    q_pixel = compute_distributed_hydrograph_at_pixel(
                        r, c,
                        tt_scs, CN_raster, rasters["ws_aligned"], upstream_graph, rasters["cell_size"],
                        time_min_array, rainfall_intensities, total_depth,
                        dt_min, CONV_TIMESTEPS, METHODE, hydro_cache, time_step
                    )

                    if len(q_pixel) > 0:
                        time_pixel = np.arange(len(q_pixel), dtype=float) * float(dt_min)
                        df_pixel = pd.DataFrame({
                            'Time_min': time_pixel,
                            'Q_simulated_ls': q_pixel
                        })

                        pixel_file = hydro_excel_dir / f"hydro_pixel_row{r:04d}_col{c:04d}.xlsx"
                        if not (REUSE_EXISTING_OUTPUTS and pixel_file.exists()):
                            df_pixel.to_excel(pixel_file, index=False)

                        hydro_data_list.append({
                            'pixel_row': r,
                            'pixel_col': c,
                            'Qp_ls': np.nanmax(q_pixel),
                            'Tp_min': np.nanargmax(q_pixel) * dt_min,
                        })

                        if (idx + 1) % 100 == 0:
                            logger.info(f"    {idx + 1}/{len(selected_pixels)} hydrographs exported")
                except Exception as e:
                    logger.warning(f"    Error at pixel ({r}, {c}): {e}")

            if hydro_data_list:
                df_summary = pd.DataFrame(hydro_data_list)
                summary_file = output_dir / "hydrogrammes_pixels_summary.xlsx"
                if not (REUSE_EXISTING_OUTPUTS and summary_file.exists()):
                    df_summary.to_excel(summary_file, index=False)
                logger.info(f"  Summary saved: {summary_file.name}")
        else:
            logger.info("  Pixel hydrograph export disabled (config.EXPORT_PIXEL_HYDROGRAPHS=False)")

        logger.info(f"{'='*60}\n")

        return {
            "bv": bv,
            "event": event_name,
            "lu": lu,
            "p_total_mm": total_depth,
            "cn_mean": float(np.nanmean(CN_raster[cn_valid_mask])) if np.any(cn_valid_mask) else float("nan"),
            "qp_outlet_hydro_ls": qp_outlet_hydro,
            "tp_outlet_hydro_min": tp_outlet_hydro,
            "qp_outlet_pixel_ls": qp_at_outlet_pixel,
            "tp_outlet_pixel_min": tp_at_outlet_pixel,
            "qp_distributed_mean": float(np.nanmean(qp_map[np.isfinite(qp_map)])) if np.isfinite(qp_map).any() else float("nan"),
            "qp_distributed_max": float(np.nanmax(qp_map[np.isfinite(qp_map)])) if np.isfinite(qp_map).any() else float("nan"),
            "n_pixels_saved": len(selected_pixels),
            "output_dir": str(output_dir),
        }

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return None


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    logger.info(f"{'='*60}")
    logger.info("HIDROPIXEL - DISTRIBUTED LAYERS FOR AN OBSERVED EVENT")
    logger.info(f"{'='*60}")
    logger.info(f"Date: {datetime.now()}")
    logger.info(f"Catchment: {BV_ID}")
    logger.info(f"Event: {EVENT_NAME}")
    logger.info(f"Hydrograph pixel spacing: {SPACING_M} m")
    logger.info(f"Volumetric method: {METHODE}")
    logger.info(f"Log: {log_file}")
    logger.info(f"{'='*60}\n")

    result = process_event_distributed(BV_ID, EVENT_NAME)

    if result:
        logger.info(f"{'='*60}")
        logger.info("PROCESSING SUMMARY")
        logger.info(f"{'='*60}")
        for key, val in result.items():
            if key != "output_dir":
                logger.info(f"{key}: {val}")
        logger.info(f"Results: {result['output_dir']}")
        logger.info(f"{'='*60}")
    else:
        logger.error("Processing failed")
        sys.exit(1)

    logger.info(f"\nEnd: {datetime.now()}")
    logger.info(f"Log: {log_file}")
