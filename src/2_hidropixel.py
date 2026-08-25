# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
2_hidropixel.py -- Hidropixel simulation of observed rainfall-runoff events.

This script reproduces the validation results of Sect. 3.1-3.2 of the
manuscript: for each observed event, it computes four hydrographs
(distributed Hidropixel + lumped, for both the SCS-velocity and SWRRB
routing methods), compares them to the observed hydrograph, and exports
per-event hydrographs (Excel + PNG) plus a summary table (Qp, Tp, volumes).

PREREQUISITE: this script reads pre-computed rasters (hydro-conditioned
DEM/flow rasters, Curve Number rasters, SCS/SWRRB travel-time rasters,
longest-flow-path shapefiles) that must already exist under
config.INPUT_CLEAN / config.PRECALC_ROOT. These are produced by
1_preparation_inputs.py, which is not yet included in this repository
drop (see README.md, section "Repository status").

Usage:
    python 2_hidropixel.py

All run parameters (which catchments/events to process, which SCS-CN
formulation to use) are set in the "RUN CONFIGURATION" section below.
All file-system paths are imported from config.py -- do not hardcode
paths in this file.
"""

# ============================================================
# Imports
# ============================================================

import logging
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from joblib import Parallel, delayed

import config
from fonctions_1 import (
    extract_lu_year,
    load_basin_rasters,
    validate_rasters,
    get_pluie_file_for_bv,
    read_CN_Manning,
)
from fonctions_2 import (
    read_pluie_reelle,
    get_upstream_point,
    extract_date_from_event,
    generate_cn_vanoost,
    compute_hidropixel_hydrograph,
    compute_lumped_scs_hydrograph,
    compute_lumped_swrrb_hydrograph,
)

# ============================================================
# Logging configuration
# ============================================================

config.LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = config.LOG_DIR / f"hidropixel_events_{datetime.now():%Y%m%d_%H%M%S}.log"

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
# RUN CONFIGURATION -- safe to edit, no scientific formulas here
# ============================================================

# Parallelisation. NOTE (author, reproducibility audit): output_dir is now
# passed explicitly to every worker (see process_event/process_basin
# below), so N_WORKERS can safely be raised above 1. In the version this
# repository is based on, output_dir was read from a module-level global
# only set inside `if __name__ == "__main__":`, which would silently break
# under joblib's 'loky' backend (spawned worker processes do not execute
# the __main__ guard) as soon as N_WORKERS > 1.
N_WORKERS = config.N_WORKERS
FORCE_REGENERATE_CN_VANOOST = config.FORCE_REGENERATE_CN_VANOOST
CONV_TIMESTEPS = config.CONV_TIMESTEPS

# Volumetric (SCS-CN) method to use. Six formulations are implemented,
# matching Sect. 2.3.1 (Standard, Hawkins, Woodward, Jain) and Appendix D
# (Van Oost, Maugnard) of the manuscript:
#   "woodward"  lambda = 0.05, S0.05 = 0.8187*S0.2^1.15         (Eq. 5)
#   "hawkins"   lambda = 0.05, S0.05 = 1.42*S0.2                (Eq. 4)
#   "jain"      lambda = 0.3, alpha = 1.5                       (Eq. 6)
#   "std"       lambda = 0.2 (classic SCS-CN)
#   "vanoost"   dynamic CN (Van Oost, 2003) + Jain-style Ia     (Appendix D, Eq. D1)
#   "maugnard"  lambda depends on P_tot and CN (Maugnard, 2015) (Appendix D, Eq. D2)
#
# An additional volume-equalisation option ("egalite" in earlier versions
# of this script) was removed from this deposit: it is not part of the
# methodology described in the manuscript.
METHODE = "jain"

# Which catchments to simulate. This deposit is scoped to the two nested
# Chastre outlets described in the manuscript -- Point 2 (84 ha, ID 12)
# and Point 3 (111 ha, ID 11) -- which together total the n=39 validated
# events of Sect. 2.5.3 / Table C1 (29 + 10 = 39). Other catchment IDs
# used during development (AQUALIM network catchments used only for the
# computational-scalability benchmark of Appendix B, and additional
# exploratory sites) are intentionally excluded from this repository.
SELECTED_BVS = [11, 12]

# Rainfall/discharge event codes per catchment (Chastre only, matching
# Table C1 of the manuscript: 29 events at Point 2, 10 at Point 3).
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

# CN / Manning's n lookup table (Table 1 of the manuscript)
CN_VALUES, MANNING_VALUES = read_CN_Manning(str(config.CN_TABLE), config.CN_SHEET)
MANNING_VALUES[:, 0] = MANNING_VALUES[:, 0].astype(int)


# ============================================================
# Worker: process a single event
# ============================================================

def process_event(bv, event_name, output_dir):
    """
    Process one rainfall-runoff event for one catchment.

    Loads pre-computed rasters (travel time, CN) and the observed
    hyetograph/hydrograph, then computes the four hydrograph variants
    (Hidropixel/lumped x SCS/SWRRB).

    Args:
        bv: catchment ID
        event_name: event identifier (matches a sheet name in the
            rainfall workbook)
        output_dir: folder containing this catchment's pre-computed
            rasters (rasters_precalc_BV<bv>), passed explicitly rather
            than read from a module-level global -- see the N_WORKERS
            note above.

    Returns:
        dict of results (hydrographs, Qp, Tp, volumes), or None on failure
    """
    try:
        logger.info(f"Catchment {bv} - Event {event_name}")

        # 1) Extract the land-use year from the event name
        try:
            lu = extract_lu_year(event_name, bv)
        except ValueError as e:
            logger.error(f"  Could not extract land-use year: {e}")
            return None

        # 2) Load the observed hyetograph/hydrograph
        dt = 10 if bv > 20 else 5  # time step (AQUALIM vs Chastre)
        pluie_file = get_pluie_file_for_bv(bv, config.DEFAULT_RAINFALL_FILE, config.SPECIAL_RAINFALL_FILES)

        try:
            (
                time_min,
                time_rain_max,
                hauteur_rain_list_5min,
                hauteur_de_pluie,
                intensite_rain,
                debit_list_5min,
                debit_pointe,
                baseflow_list,
            ) = read_pluie_reelle(pluie_file, event_name, dt)
        except Exception as e:
            logger.error(f"  Error reading the observed hyetograph: {e}")
            return None

        # Convert time_min / time_rain_max: handle datetime timestamps
        # (used by the AQUALIM-network workbooks)
        if len(time_min) > 0 and isinstance(time_min[0], datetime):
            time_min_array = np.array([(t - time_min[0]).total_seconds() / 60 for t in time_min])
        else:
            time_min_array = np.asarray(time_min, dtype=float)

        if isinstance(time_rain_max, datetime):
            time_rain_max_val = (time_rain_max - time_min[0]).total_seconds() / 60
        else:
            time_rain_max_val = float(time_rain_max)

        # Convert rainfall depths (mm) into intensities (mm/h)
        rainfall_heights = np.asarray(hauteur_rain_list_5min, dtype=float)
        rainfall_intensities = rainfall_heights / dt * 60  # depth(mm) / dt(min) * 60 = intensity(mm/h)
        total_depth = float(hauteur_de_pluie)

        logger.info(f"  Hyetograph: {len(time_min_array)} points, P_tot={total_depth:.2f} mm, dt={dt} min")

        # 3) Load the catchment's static rasters
        try:
            raster_paths = validate_rasters(bv, lu, config.INPUT_CLEAN)
            rasters = load_basin_rasters(raster_paths)
        except Exception as e:
            logger.error(f"  Error loading rasters: {e}")
            return None

        # 4) Load the pre-computed travel-time rasters
        tt_scs_path = output_dir / f"tv_scs_BV{bv}_LU{lu:02d}.tif"
        tt_swrrb_path = output_dir / f"tv_swrrb_BV{bv}_LU{lu:02d}.tif"

        if not tt_scs_path.exists():
            logger.error(f"  SCS travel-time raster not found: {tt_scs_path}")
            logger.error("  Run 1_preparation_inputs.py first")
            return None

        if not tt_swrrb_path.exists():
            logger.error(f"  SWRRB travel-time raster not found: {tt_swrrb_path}")
            logger.error("  Run 1_preparation_inputs.py first")
            return None

        try:
            with rasterio.open(tt_scs_path) as src:
                tt_scs = src.read(1).astype(np.float32)

            with rasterio.open(tt_swrrb_path) as src:
                tt_swrrb = src.read(1).astype(np.float32)
        except Exception as e:
            logger.error(f"  Error loading travel-time rasters: {e}")
            return None

        logger.info(f"  Rasters loaded: {rasters['basin_area_m2']/1e4:.2f} ha")

        # 5) Load the pre-computed CN raster (+ Van Oost adjustment if needed)
        CN_base_path = output_dir / f"CN_BV{bv}_LU{lu:02d}.tif"

        if not CN_base_path.exists():
            logger.error(f"  Base CN raster not found: {CN_base_path}")
            return None

        CN_path_to_use = CN_base_path

        # Only the Van Oost method uses a dynamic, event-date-specific CN
        if METHODE == "vanoost":
            try:
                event_date_str = extract_date_from_event(event_name)
                CN_vanoost_path = output_dir / f"CN_VanOost_BV{bv}_{event_date_str}.tif"

                if FORCE_REGENERATE_CN_VANOOST or not CN_vanoost_path.exists():
                    logger.info(f"  Generating the Van Oost CN raster for date {event_date_str}...")
                    shp_path = config.SHP_PARCELLES_DICT.get(bv)
                    if not shp_path or not shp_path.exists():
                        raise FileNotFoundError(f"Parcel shapefile not found for catchment {bv}")

                    generate_cn_vanoost(
                        event_date_str=event_date_str,
                        path_csv_fcr=str(config.PATH_CSV_FCR),
                        path_shp_parcelles=str(shp_path),
                        path_soil_raster=str(raster_paths["soil"]),
                        path_raster_cn_base=str(CN_base_path),
                        path_raster_cn_out=str(CN_vanoost_path)
                    )

                CN_path_to_use = CN_vanoost_path
            except Exception as e:
                logger.error(f"  Error preparing the Van Oost CN raster: {e}")
                logger.warning("  Falling back to the base CN raster.")
                CN_path_to_use = CN_base_path

        try:
            with rasterio.open(CN_path_to_use) as src:
                CN_raster = src.read(1).astype(np.float32)

            # Catchment-averaged CN (catchment pixels only)
            valid_mask = (rasters["ws_aligned"] == 1) & (~np.isnan(CN_raster))
            if np.any(valid_mask):
                CN_mean = float(np.nanmean(CN_raster[valid_mask]))
            else:
                logger.error("  No valid CN value inside the catchment")
                return None

            logger.info(f"  Mean CN ({'Van Oost' if METHODE == 'vanoost' else 'base'}): {CN_mean:.1f}")
        except Exception as e:
            logger.error(f"  Error loading the CN raster: {e}")
            return None

        # ------- Reference Tc at the upstream point of the longest flow path -----
        longest_path_bv = config.INPUT_CLEAN / f"longest_path_{bv}.shp"
        travel_time_scs_val = None
        travel_time_swrrb_val = None

        if longest_path_bv.exists():
            try:
                gdf = gpd.read_file(str(longest_path_bv))
                if gdf.empty:
                    logger.warning("  No feature found in the longest-flow-path vector layer.")
                else:
                    gdf["LENGTH"] = gdf["LENGTH"].astype(float)
                    longest_feature = gdf.loc[gdf["LENGTH"].idxmax()]
                    path_length = longest_feature["LENGTH"]
                    logger.info(f"  Longest hydraulic flow path: {path_length:.2f} m")

                    dem_path = raster_paths["dem_filled"]
                    with rasterio.open(str(dem_path)) as src:
                        dem_transform = src.transform

                    upstream_point = get_upstream_point(longest_feature, tt_scs, dem_transform, search_radius=5)

                    if upstream_point is not None:
                        row_idx, col_idx = rowcol(dem_transform, upstream_point[0], upstream_point[1])

                        travel_time_scs_val = float(tt_scs[row_idx, col_idx])
                        travel_time_swrrb_val = float(tt_swrrb[row_idx, col_idx])
                        logger.info(f"  Upstream Tc (SCS): {travel_time_scs_val:.2f} min")
                        logger.info(f"  Upstream Tc (SWRRB): {travel_time_swrrb_val:.2f} min")
                    else:
                        logger.warning("  No valid upstream point found inside the catchment.")
            except Exception as e:
                logger.warning(f"  Error extracting the upstream Tc: {e}")
        else:
            logger.warning(f"  Longest-flow-path file not found: {longest_path_bv}")

        # 6) Hidropixel (distributed) hydrograph, SCS routing
        logger.info("  Computing the distributed Hidropixel/SCS hydrograph...")
        hydro_hidro_scs = compute_hidropixel_hydrograph(
            tt_scs, CN_raster, rasters["ws_aligned"], rasters["cell_size"],
            time_min_array, rainfall_intensities, total_depth,
            dt_minutes=dt, CONV_TIMESTEPS=CONV_TIMESTEPS, methode=METHODE
        )

        # 7) Lumped hydrograph, SCS routing
        logger.info("  Computing the lumped SCS hydrograph...")
        hydro_scs_lumped = compute_lumped_scs_hydrograph(
            tt_scs, CN_raster, rasters["ws_aligned"], rasters["cell_size"],
            time_rain_max_val, intensite_rain, total_depth,
            tc_upstream=travel_time_scs_val, dt_minutes=dt,
            CONV_TIMESTEPS=CONV_TIMESTEPS, methode=METHODE
        )

        # 8) Hidropixel (distributed) hydrograph, SWRRB routing
        logger.info("  Computing the distributed Hidropixel/SWRRB hydrograph...")
        hydro_hidro_swrrb = compute_hidropixel_hydrograph(
            tt_swrrb, CN_raster, rasters["ws_aligned"], rasters["cell_size"],
            time_min_array, rainfall_intensities, total_depth,
            dt_minutes=dt, CONV_TIMESTEPS=CONV_TIMESTEPS, methode=METHODE
        )

        # 9) Lumped hydrograph, SWRRB routing
        logger.info("  Computing the lumped SWRRB hydrograph...")
        hydro_swrrb_lumped = compute_lumped_swrrb_hydrograph(
            tt_swrrb, CN_raster, rasters["ws_aligned"], rasters["cell_size"],
            time_rain_max_val, intensite_rain, total_depth,
            tc_upstream=travel_time_swrrb_val, dt_minutes=dt,
            CONV_TIMESTEPS=CONV_TIMESTEPS, methode=METHODE
        )

        # Observed runoff volume (used for reporting/validation, Sect. 3.1)
        baseflow_arr = np.array(baseflow_list)
        debit_arr = np.array(debit_list_5min)
        if bv > 20:
            # AQUALIM catchments: not ephemeral, baseflow separation applied
            runoff_obs_ls = debit_arr - baseflow_arr
        else:
            # Chastre: dry-valley, ephemeral regime, Qbase ~ 0 (Sect. 2.5.3)
            runoff_obs_ls = debit_arr
        runoff_obs_ls = np.maximum(runoff_obs_ls, 0)
        vol_runoff_obs_m3 = np.nansum(runoff_obs_ls) * dt * 60 / 1000

        # 10) Extract hydrograph characteristics (Qp, Tp)
        qp_hidro_scs = np.nanmax(hydro_hidro_scs) if len(hydro_hidro_scs) > 0 else 0.0
        tp_hidro_scs = np.nanargmax(hydro_hidro_scs) * dt if len(hydro_hidro_scs) > 0 else 0.0

        qp_scs_lumped = np.nanmax(hydro_scs_lumped) if len(hydro_scs_lumped) > 0 else 0.0
        tp_scs_lumped = np.nanargmax(hydro_scs_lumped) * dt if len(hydro_scs_lumped) > 0 else 0.0

        qp_hidro_swrrb = np.nanmax(hydro_hidro_swrrb) if len(hydro_hidro_swrrb) > 0 else 0.0
        tp_hidro_swrrb = np.nanargmax(hydro_hidro_swrrb) * dt if len(hydro_hidro_swrrb) > 0 else 0.0

        qp_swrrb_lumped = np.nanmax(hydro_swrrb_lumped) if len(hydro_swrrb_lumped) > 0 else 0.0
        tp_swrrb_lumped = np.nanargmax(hydro_swrrb_lumped) * dt if len(hydro_swrrb_lumped) > 0 else 0.0

        logger.info(f"  Qp_hidro_SCS={qp_hidro_scs:.2f} l/s, Tp={tp_hidro_scs:.1f} min")
        logger.info(f"  Qp_SCS_lumped={qp_scs_lumped:.2f} l/s, Tp={tp_scs_lumped:.1f} min")
        logger.info(f"  Qp_hidro_SWRRB={qp_hidro_swrrb:.2f} l/s, Tp={tp_hidro_swrrb:.1f} min")
        logger.info(f"  Qp_SWRRB_lumped={qp_swrrb_lumped:.2f} l/s, Tp={tp_swrrb_lumped:.1f} min")

        # 11) Observed Qp, Tp
        qp_obs = np.nanmax(debit_list_5min) if len(debit_list_5min) > 0 else 0.0
        tp_obs = np.nanargmax(debit_list_5min) * dt if len(debit_list_5min) > 0 else 0.0

        # Simulated runoff volumes (m3): integral of each hydrograph.
        # Discharge is in l/s, dt in minutes -> volume = sum(Q)*dt(min)*60(s/min)/1000(l/m3)
        vol_hidro_scs_m3 = np.nansum(hydro_hidro_scs) * dt * 60 / 1000
        vol_scs_lumped_m3 = np.nansum(hydro_scs_lumped) * dt * 60 / 1000
        vol_hidro_swrrb_m3 = np.nansum(hydro_hidro_swrrb) * dt * 60 / 1000
        vol_swrrb_lumped_m3 = np.nansum(hydro_swrrb_lumped) * dt * 60 / 1000

        logger.info(f"  Vol_runoff_obs: {vol_runoff_obs_m3:.1f} m3")
        logger.info(f"  Vol_hidro_SCS: {vol_hidro_scs_m3:.1f} m3")
        logger.info(f"  Vol_SCS_lumped: {vol_scs_lumped_m3:.1f} m3")
        logger.info(f"  Vol_hidro_SWRRB: {vol_hidro_swrrb_m3:.1f} m3")
        logger.info(f"  Vol_SWRRB_lumped: {vol_swrrb_lumped_m3:.1f} m3")

        # 12) Assemble results
        results = {
            "bv": bv,
            "event": event_name,
            "lu": lu,
            "dt_min": dt,
            "p_total_mm": total_depth,
            "cn_mean": CN_mean,
            "basin_area_ha": rasters["basin_area_m2"] / 1e4,
            "qp_obs_ls": qp_obs,
            "tp_obs_min": tp_obs,
            "vol_runoff_obs_m3": vol_runoff_obs_m3,
            "qp_hidro_scs_ls": qp_hidro_scs,
            "tp_hidro_scs_min": tp_hidro_scs,
            "vol_hidro_scs_m3": vol_hidro_scs_m3,
            "qp_scs_lumped_ls": qp_scs_lumped,
            "tp_scs_lumped_min": tp_scs_lumped,
            "vol_scs_lumped_m3": vol_scs_lumped_m3,
            "qp_hidro_swrrb_ls": qp_hidro_swrrb,
            "tp_hidro_swrrb_min": tp_hidro_swrrb,
            "vol_hidro_swrrb_m3": vol_hidro_swrrb_m3,
            "qp_swrrb_lumped_ls": qp_swrrb_lumped,
            "tp_swrrb_lumped_min": tp_swrrb_lumped,
            "vol_swrrb_lumped_m3": vol_swrrb_lumped_m3,
            "time_min": time_min_array.tolist(),
            "hydro_hidro_scs": hydro_hidro_scs.tolist(),
            "hydro_scs_lumped": hydro_scs_lumped.tolist(),
            "hydro_hidro_swrrb": hydro_hidro_swrrb.tolist(),
            "hydro_swrrb_lumped": hydro_swrrb_lumped.tolist(),
            "obs_debit_list": debit_list_5min.tolist() if isinstance(debit_list_5min, np.ndarray) else debit_list_5min,
            "obs_baseflow_list": baseflow_list.tolist() if isinstance(baseflow_list, np.ndarray) else baseflow_list,
        }

        return results

    except Exception as e:
        logger.exception(f"Catchment {bv} - {event_name}: unexpected error")
        return None


# ============================================================
# Main function: process a whole catchment
# ============================================================

def process_basin(bv, output_dir):
    """Process all events for one catchment, in parallel."""

    logger.info(f"{'='*60}")
    logger.info(f"PROCESSING CATCHMENT {bv}")
    logger.info(f"{'='*60}")

    events = EVENTS.get(bv, [])
    if not events:
        logger.warning(f"Catchment {bv}: no events to process")
        return None

    logger.info(f"Catchment {bv}: {len(events)} events to process")

    # output_dir is passed explicitly to every worker (see N_WORKERS note above)
    results = Parallel(n_jobs=N_WORKERS, backend='loky', verbose=5)(
        delayed(process_event)(bv, evt, output_dir)
        for evt in events
    )

    results = [r for r in results if r is not None]

    if not results:
        logger.error(f"Catchment {bv}: no valid results")
        return None

    logger.info(f"\nCatchment {bv}: saving {len(results)} results...")

    # ---- Excel export with time series ----
    output_excel = output_dir / f"hydrogrammes_BV{bv}_{METHODE}.xlsx"
    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        for res in results:
            evt = res["event"]
            dt_res = res["dt_min"]

            n_hydro = max(
                len(res["hydro_hidro_scs"]),
                len(res["hydro_scs_lumped"]),
                len(res["hydro_hidro_swrrb"]),
                len(res["hydro_swrrb_lumped"])
            )

            # NOTE (author, reproducibility audit -- FIXED): the time axis
            # must use this event's actual time step (5 or 10 min), not a
            # hardcoded 0.5 min. The original script exported
            # `np.arange(n_hydro) * 0.5`, mislabeling the "Time_min" column
            # in every hydrogrammes_BV*.xlsx export by a factor of 10-20x
            # (the PNG plots were unaffected, since they already used
            # res["dt_min"] correctly).
            time_hydro = np.arange(n_hydro) * dt_res  # min

            df = pd.DataFrame({
                "Time_min": time_hydro,
                "Q_Hidropixel_SCS_ls": np.pad(res["hydro_hidro_scs"], (0, n_hydro - len(res["hydro_hidro_scs"]))),
                "Q_SCS_lumped_ls": np.pad(res["hydro_scs_lumped"], (0, n_hydro - len(res["hydro_scs_lumped"]))),
                "Q_Hidropixel_SWRRB_ls": np.pad(res["hydro_hidro_swrrb"], (0, n_hydro - len(res["hydro_hidro_swrrb"]))),
                "Q_SWRRB_lumped_ls": np.pad(res["hydro_swrrb_lumped"], (0, n_hydro - len(res["hydro_swrrb_lumped"])))
            })

            sheet_name = evt[:31]  # Excel sheet-name length limit
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    logger.info(f"  OK, Excel export: {output_excel.name}")

    # ---- Summary table (Qp, Tp, volumes) ----
    summary = pd.DataFrame(results)
    summary_cols = ["bv", "event", "lu", "p_total_mm", "cn_mean", "basin_area_ha",
                     "qp_obs_ls", "tp_obs_min", "vol_runoff_obs_m3",
                     "qp_hidro_scs_ls", "tp_hidro_scs_min", "vol_hidro_scs_m3",
                     "qp_scs_lumped_ls", "tp_scs_lumped_min", "vol_scs_lumped_m3",
                     "qp_hidro_swrrb_ls", "tp_hidro_swrrb_min", "vol_hidro_swrrb_m3",
                     "qp_swrrb_lumped_ls", "tp_swrrb_lumped_min", "vol_swrrb_lumped_m3"]
    summary = summary[summary_cols]

    summary_excel = output_dir / f"summary_BV{bv}_{METHODE}.xlsx"
    summary.to_excel(summary_excel, index=False)
    logger.info(f"  OK, summary: {summary_excel.name}")

    # ---- Hydrograph plots, one PNG per event ----
    logger.info(f"\nCatchment {bv}: generating hydrograph plots...")
    hydro_dir = config.HYDROGRAPH_DIR / f"V_{METHODE}"
    hydro_dir.mkdir(parents=True, exist_ok=True)

    for res in results:
        try:
            evt = res["event"]
            bv_res = res["bv"]
            dt = res["dt_min"]

            hydro_hidro_scs = np.array(res["hydro_hidro_scs"])
            hydro_scs_lumped = np.array(res["hydro_scs_lumped"])
            hydro_hidro_swrrb = np.array(res["hydro_hidro_swrrb"])
            hydro_swrrb_lumped = np.array(res["hydro_swrrb_lumped"])

            obs_debit = np.array(res["obs_debit_list"]) if res.get("obs_debit_list") else None
            obs_baseflow = np.array(res["obs_baseflow_list"]) if res.get("obs_baseflow_list") else None

            max_len = max(
                len(hydro_hidro_scs), len(hydro_scs_lumped),
                len(hydro_hidro_swrrb), len(hydro_swrrb_lumped),
                len(obs_debit) if obs_debit is not None else 0,
                len(obs_baseflow) if obs_baseflow is not None else 0
            )

            time_display = np.arange(max_len) * dt

            plt.figure(figsize=(14, 7))

            plt.plot(time_display, np.pad(hydro_hidro_scs, (0, max_len - len(hydro_hidro_scs))),
                     '-', lw=1.5, label="Hidropixel SCS", alpha=0.8)
            plt.plot(time_display, np.pad(hydro_scs_lumped, (0, max_len - len(hydro_scs_lumped))),
                     '-', lw=1.5, label="Lumped SCS", alpha=0.8)
            plt.plot(time_display, np.pad(hydro_hidro_swrrb, (0, max_len - len(hydro_hidro_swrrb))),
                     '--', lw=1.5, label="Hidropixel SWRRB", alpha=0.8)
            plt.plot(time_display, np.pad(hydro_swrrb_lumped, (0, max_len - len(hydro_swrrb_lumped))),
                     '--', lw=1.5, label="Lumped SWRRB", alpha=0.8)

            if obs_debit is not None and len(obs_debit) > 0:
                time_obs = np.arange(len(obs_debit)) * dt
                plt.plot(time_obs, obs_debit, 'o-', lw=2, markersize=4,
                         label="Observed discharge", color='black', alpha=0.7)

            if obs_baseflow is not None and len(obs_baseflow) > 0:
                time_obs = np.arange(len(obs_baseflow)) * dt
                runoff = obs_debit - obs_baseflow
                plt.plot(time_obs, runoff, 's--', lw=1.5, markersize=3,
                         label="Direct runoff (obs.)", color='gray', alpha=0.6)

            x_max = 0
            if obs_debit is not None and len(obs_debit) > 0:
                x_max = (len(obs_debit) - 1) * dt

            plt.title(f"Catchment {bv_res} - {evt} (V_{METHODE})", fontsize=12)
            plt.xlabel("Time (min)", fontsize=10)
            plt.ylabel("Discharge (l/s)", fontsize=10)
            plt.legend(fontsize=9, loc='upper right')
            plt.grid(True, alpha=0.3)
            if x_max > 0:
                plt.xlim(0, x_max)
            else:
                plt.xlim(0, time_display[-1])
            plt.ylim(0, None)

            out_png = hydro_dir / f"BV{bv_res}_{evt}.png"
            plt.savefig(out_png, dpi=300, bbox_inches='tight')
            plt.close()

            logger.debug(f"  Plot: {out_png.name}")

        except Exception as e:
            logger.warning(f"  Error generating the plot for {evt}: {e}")
            continue

    logger.info(f"  Plots saved to: {hydro_dir}")
    logger.info(f"{'='*60}\n")

    return {
        "bv": bv,
        "n_events": len(events),
        "n_success": len(results)
    }


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    logger.info(f"{'='*60}")
    logger.info("HIDROPIXEL - OBSERVED EVENTS")
    logger.info(f"{'='*60}")
    logger.info(f"Date: {datetime.now()}")
    logger.info(f"Workers: {N_WORKERS}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"{'='*60}\n")

    logger.info(f"Catchments to process: {SELECTED_BVS}\n")

    all_results = []

    for bv in SELECTED_BVS:
        # Folder created by 1_preparation_inputs.py
        output_dir = config.PRECALC_ROOT / f"rasters_precalc_BV{bv}"

        result = process_basin(bv, output_dir)
        if result:
            all_results.append(result)

    # ============================================================
    # Global summary
    # ============================================================

    logger.info(f"\n{'='*60}")
    logger.info("GLOBAL SUMMARY")
    logger.info(f"{'='*60}")

    total_events = sum(r["n_events"] for r in all_results)
    total_success = sum(r["n_success"] for r in all_results)

    for r in all_results:
        logger.info(
            f"Catchment {r['bv']}: {r['n_success']}/{r['n_events']} events processed "
            f"({r['n_success']/r['n_events']*100:.1f}%)"
        )

    if total_events > 0:
        logger.info(f"\n{'='*60}")
        logger.info(f"TOTAL: {total_success}/{total_events} events "
                     f"({total_success/total_events*100:.1f}%)")
        logger.info(f"{'='*60}")

    logger.info(f"\nFinished: {datetime.now()}")
    logger.info(f"Results directory: {config.PRECALC_ROOT}")
    logger.info(f"Log file: {log_file}")
