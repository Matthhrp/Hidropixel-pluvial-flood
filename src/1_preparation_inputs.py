# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
1_preparation_inputs.py -- Prepares and pre-computes every raster input
required by 2_hidropixel.py (observed-events pipeline) and
3_distributed_real_event.py (spatial-distribution pipeline).

Steps:
1. Validate that the hydro-conditioned rasters (DEM, soil, land use per
   year, channel mask, etc.) exist for every (catchment, land-use-year)
   combination implied by the event list.
2. Verify that observed hyetograph/hydrograph workbooks are available and
   contain the expected event sheets.
3. Pre-compute, once per unique (catchment, land-use-year) combination:
   the flow-regime map (sheet/shallow/channel), the SCS-velocity travel
   time raster, the SWRRB travel time raster, and the Curve Number
   raster. Skips any step whose output already exists, unless
   config.FORCE_RECALC_TRAVEL_TIME is set to True.

IMPORTANT (reproducibility note): the output raster file names produced
here MUST match exactly what 2_hidropixel.py and 3_distributed_real_event.py
expect (lower-case "tv_scs"/"tv_swrrb"/"CN", zero-padded 2-digit land-use
year). This was NOT the case in an earlier version of this script (it used
"Tv_scs"/"Tv_swrrb" with a capital T and no zero-padding), which works by
accident on case-insensitive filesystems (Windows/NTFS) but silently
breaks on case-sensitive ones (Linux/macOS) -- exactly the kind of
mismatch that undermines cross-platform reproducibility. Fixed below.
"""

import logging
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio

import config
import idf_utils
from fonctions_1 import (
    extract_lu_year,
    get_pluie_file_for_bv,
    read_CN_Manning,
    validate_rasters,
    load_basin_rasters,
    define_sheet_channel,
    calculate_travel_time_scs,
    calculate_travel_time_swrrb,
    create_CN_raster,
    save_raster,
)

# ============================================================
# Logging configuration
# ============================================================

config.LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = config.LOG_DIR / f"preparation_{datetime.now():%Y%m%d_%H%M%S}.log"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================
# RUN CONFIGURATION
# ============================================================

# Catchments and event codes. Kept identical to 2_hidropixel.py's EVENTS
# dict, i.e. scoped to the n=39 validated events of Table C1 (catchment
# 12 = Point 2, 84 ha; catchment 11 = Point 3, 111 ha).
#
# NOTE: an earlier version of this script additionally listed
# "P30062016_pt2" for catchment 12, which is NOT part of the event list
# in 2_hidropixel.py (it was commented out there). Removed here for
# consistency between the two scripts -- please confirm this event was
# intentionally excluded from the analysis.
EVENTS = {
    12: ["P21092014_pt2", "P03012015_pt2", "P08012015_pt2", "P10012015_pt2",
         "P05062015_pt2", "P30012016_pt2", "P10062019_pt2",
         "P18062021_pt2", "P18082019_pt2", "P29062021_pt2", "P30062021_pt2",
         "P04012022_pt2", "P09012022_pt2", "P20022022_pt2", "P20052022_pt2",
         "P07062022_pt2", "P08062022_pt2", "P23072023_pt2", "P05122023_pt2",
         "P10122023_pt2", "P19122023_pt2", "P02012024_pt2", "P18062024_pt2",
         "P21062024_pt2", "P07092024_pt2", "P08092024_pt2", "P19112024_pt2",
         "P06122024_pt2", "P22122024_pt2"],
    11: ["P28122021_pt3", "P04012022_pt3", "P09012022_pt3", "P20112023_pt3",
         "P05122023_pt3", "P10122023_pt3", "P19122023_pt3", "P02012024_pt3",
         "P04052024_pt3", "P18062024_pt3"],
}

SELECTED_BVS = [11, 12]

# CN / Manning's n lookup table (Table 1 of the manuscript)
CN_VALUES, MANNING_VALUES = read_CN_Manning(str(config.CN_TABLE), config.CN_SHEET)
MANNING_VALUES[:, 0] = MANNING_VALUES[:, 0].astype(int)


# ============================================================
# Main routine
# ============================================================

def main():
    logger.info("=" * 60)
    logger.info("HIDROPIXEL INPUT PREPARATION (OBSERVED EVENTS)")
    logger.info("=" * 60)

    # Inventory of events per (catchment, land-use year)
    lu_inventory = defaultdict(set)  # {(bv, lu): {evt1, evt2, ...}}
    event_catalog = {}  # {(bv, evt): {"lu": .., "pluie_file": .., "niscode": ..}}
    p24y2_by_bv = {}  # {bv: P24 (mm), Eq. 7}

    for bv in SELECTED_BVS:
        events = EVENTS.get(bv, [])
        pluie_file = get_pluie_file_for_bv(bv, config.DEFAULT_RAINFALL_FILE, config.SPECIAL_RAINFALL_FILES)

        niscode = config.BV_TO_NISCODE[bv]
        # default_ret/default_duree here only affect the i1/i2/h_pluie
        # fields of the returned context (T=2yr, 60 min), which are
        # unused in this script -- only p24y2 is needed, and it is
        # resolved independently of these two arguments (nearest
        # available duration to 24 h, at T=2 years).
        idf_context = idf_utils.resolve_idf_context(
            master_precip_path=config.PRECIP_TABLE_PATH,
            master_montana_path=config.MONTANA_TABLE_PATH,
            niscode=niscode,
            default_ret=2,
            default_duree=3,
        )
        P24Y2_BV = idf_context["p24y2"]
        p24y2_by_bv[bv] = P24Y2_BV

        output_dir = config.PRECALC_ROOT / f"rasters_precalc_BV{bv}"
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"\nCatchment {bv}: {len(events)} events")

        for evt in events:
            try:
                lu = extract_lu_year(evt, bv)
                lu_inventory[(bv, lu)].add(evt)
                event_catalog[(bv, evt)] = {
                    "lu": lu,
                    "pluie_file": str(pluie_file),
                    "niscode": niscode,
                }
                logger.debug(f"  {evt} -> LU {lu}")
            except ValueError as e:
                logger.error(f"  {evt}: {e}")
                continue

    logger.info(f"\n{len(lu_inventory)} unique (catchment, land-use year) combinations detected")

    # ------------------------------------------------------------
    # Raster validation
    # ------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("RASTER VALIDATION")
    logger.info("=" * 60)

    missing_rasters = []

    for (bv, lu), events in lu_inventory.items():
        logger.info(f"\nCatchment {bv}, LU {lu} ({len(events)} events)...")
        try:
            raster_paths = validate_rasters(bv, lu, config.INPUT_CLEAN)
            logger.info(f"  OK, {len(raster_paths)} rasters validated")
        except FileNotFoundError as e:
            logger.error(f"  Missing rasters:\n{e}")
            missing_rasters.append((bv, lu))

    if missing_rasters:
        logger.error(f"\n{len(missing_rasters)} (catchment, LU) combinations with missing rasters")
        logger.error("Generate the missing rasters before continuing")
        return

    # ------------------------------------------------------------
    # Hyetograph validation
    # ------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("HYETOGRAPH VALIDATION")
    logger.info("=" * 60)

    missing_hyetos = []

    for bv in SELECTED_BVS:
        pluie_file = get_pluie_file_for_bv(bv, config.DEFAULT_RAINFALL_FILE, config.SPECIAL_RAINFALL_FILES)
        logger.info(f"\nCatchment {bv}: {pluie_file.name}")

        if not pluie_file.exists():
            logger.error(f"File not found: {pluie_file}")
            missing_hyetos.append(bv)
            continue

        try:
            xl = pd.ExcelFile(pluie_file)
            available_sheets = set(xl.sheet_names)
            required_sheets = set(EVENTS.get(bv, []))
            missing = required_sheets - available_sheets

            if missing:
                logger.warning(f"{len(missing)} missing sheets:")
                for m in list(missing)[:5]:
                    logger.warning(f"    - {m}")
                if len(missing) > 5:
                    logger.warning(f"    ... and {len(missing) - 5} more")
            else:
                logger.info(f"{len(required_sheets)} sheets available")
        except Exception as e:
            logger.error(f"Error reading workbook: {e}")
            missing_hyetos.append(bv)

    if missing_hyetos:
        logger.warning(f"\n{len(missing_hyetos)} catchment(s) with incomplete hyetographs")

    # ------------------------------------------------------------
    # Travel-time pre-computation
    # ------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("TRAVEL-TIME PRE-COMPUTATION")
    logger.info("=" * 60)

    for (bv, lu), events in lu_inventory.items():
        logger.info(f"\nCatchment {bv}, LU {lu}...")

        output_dir = config.PRECALC_ROOT / f"rasters_precalc_BV{bv}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Output paths -- MUST match the convention expected by
        # 2_hidropixel.py and 3_distributed_real_event.py exactly
        # (lower case, zero-padded 2-digit LU year).
        tt_scs_path = output_dir / f"tv_scs_BV{bv}_LU{lu:02d}.tif"
        tt_swrrb_path = output_dir / f"tv_swrrb_BV{bv}_LU{lu:02d}.tif"
        v_scs_path = output_dir / f"v_scs_BV{bv}_LU{lu:02d}.tif"
        flow_map_path = output_dir / f"flow_map_BV{bv}.tif"  # fixed per catchment (topography-only)
        cn_path = output_dir / f"CN_BV{bv}_LU{lu:02d}.tif"

        # Skip recomputation if every output already exists, unless the
        # user explicitly requested a forced recalculation.
        outputs_exist = all(p.exists() for p in [tt_scs_path, tt_swrrb_path, flow_map_path, cn_path])
        if outputs_exist and not config.FORCE_RECALC_TRAVEL_TIME:
            logger.info("  Travel times already computed (skip)")
            continue
        if outputs_exist and config.FORCE_RECALC_TRAVEL_TIME:
            logger.info("  Existing outputs found but FORCE_RECALC_TRAVEL_TIME=True: recomputing")

        try:
            raster_paths = validate_rasters(bv, lu, config.INPUT_CLEAN)
            rasters = load_basin_rasters(raster_paths)

            # 1) Flow-regime map (sheet / shallow / channel, Sect. 2.3.2)
            need_flow_map = config.FORCE_RECALC_TRAVEL_TIME or not flow_map_path.exists()
            if need_flow_map:
                logger.info("  Computing flow-regime map...")

                ws_clean = np.asarray(rasters["ws_aligned"], dtype=np.uint8)
                fd_clean = np.asarray(rasters["d8_direction"], dtype=np.int32)
                acc_clean = np.asarray(rasters["d8_accumulation"], dtype=np.float32)

                flow_map, _ = define_sheet_channel(
                    ws_clean, fd_clean, acc_clean,
                    rasters["cell_size"],
                    channel_mask=rasters.get("channel_mask"),
                )
                save_raster(str(flow_map_path), flow_map, str(raster_paths["dem_filled"]))
                logger.info("  Saved")
            else:
                with rasterio.open(flow_map_path) as src:
                    flow_map = src.read(1).astype(np.float32)

            rasters["flow_map"] = flow_map

            # 1b) Optional per-reach channel slope raster
            slope_channel_path = config.INPUT_CLEAN / f"slope_base_for_hydraulics_BV{bv}.tif"
            slope_channel_arr = None
            if slope_channel_path.exists():
                with rasterio.open(slope_channel_path) as src:
                    slope_channel_arr = src.read(1).astype(np.float32)
                logger.info("  Channel slope raster loaded")
            else:
                logger.debug(f"  No channel slope raster for catchment {bv}, using DEM-derived slopes")

            # 2) SCS-velocity travel time (Sect. 2.3.2a)
            need_tt_scs = config.FORCE_RECALC_TRAVEL_TIME or not tt_scs_path.exists()
            if need_tt_scs:
                logger.info("  Computing SCS travel time...")

                tt_scs, v_scs = calculate_travel_time_scs(
                    rasters["dem"],
                    rasters["ws_aligned"],
                    rasters["d8_accumulation"],
                    rasters["d8_direction"],
                    flow_map,
                    rasters["cell_size"],
                    rasters["land_use"],
                    MANNING_VALUES,
                    P24y2=p24y2_by_bv[bv],
                    slope_min=config.MIN_SLOPE,
                    v_sheet_min=config.V_SHEET_MIN,
                    v_sheet_max=config.V_SHEET_MAX,
                    v_shallow_min=config.V_SHALLOW_MIN,
                    v_shallow_max=config.V_SHALLOW_MAX,
                    streams_width=rasters.get("streams_width"),
                    channel_depth_bv=config.CHANNEL_DEPTH_BV.get(bv),
                    channel_side_slope_m=config.CHANNEL_SIDE_SLOPE_M,
                    v_channel_min=config.V_CHANNEL_MIN,
                    v_channel_max=config.V_CHANNEL_MAX,
                    slope_channel_raster=slope_channel_arr,
                )

                save_raster(str(tt_scs_path), tt_scs, str(raster_paths["dem_filled"]))
                save_raster(str(v_scs_path), v_scs, str(raster_paths["dem_filled"]))
                logger.info("  Saved")

            # 3) SWRRB travel time (Sect. 2.3.2b)
            need_tt_swrrb = config.FORCE_RECALC_TRAVEL_TIME or not tt_swrrb_path.exists()
            if need_tt_swrrb:
                logger.info("  Computing SWRRB travel time...")
                tt_swrrb = calculate_travel_time_swrrb(
                    dem_raster=rasters["dem"],
                    catchment=rasters["ws_aligned"],
                    flow_accumulation=rasters["d8_accumulation"],
                    flow_direction=rasters["d8_direction"],
                    flow_map=rasters["flow_map"],
                    cell_size=rasters["cell_size"],
                    ous_raster=rasters["land_use"],
                    manning_values=MANNING_VALUES,
                    min_slope=config.MIN_SLOPE,
                )
                save_raster(str(tt_swrrb_path), tt_swrrb, str(raster_paths["dem_filled"]))
                logger.info("  Saved")
            else:
                logger.info("  SWRRB travel time already exists")

            # 4) Curve Number raster (CNII, Sect. 2.3.1)
            need_cn = config.FORCE_RECALC_TRAVEL_TIME or not cn_path.exists()
            if need_cn:
                logger.info("  Computing CN raster...")
                cn_raster, cn_mean = create_CN_raster(
                    rasters["land_use"],
                    rasters["ws_aligned"],
                    rasters["soil"],
                    CN_VALUES,
                )
                save_raster(str(cn_path), cn_raster, str(raster_paths["dem_filled"]))
                logger.info(f"  Mean CN: {cn_mean:.1f}")
            else:
                logger.info("  CN raster already exists")

            logger.info(f"Travel times pre-computed for catchment {bv}, LU {lu}")

        except Exception as e:
            logger.exception(f"Error computing travel times: {e}")
            continue

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Catchments processed: {len(SELECTED_BVS)}")
    logger.info(f"Events catalogued: {len(event_catalog)}")
    logger.info(f"Unique (catchment, LU) combinations: {len(lu_inventory)}")
    logger.info(f"Pre-computed travel times under: {config.PRECALC_ROOT}")
    logger.info(f"\nLog: {log_file}")
    logger.info("=" * 60)
    logger.info("Preparation complete -- 2_hidropixel.py can now be run")


if __name__ == "__main__":
    main()
