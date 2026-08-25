# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
4_distributed_design_storm.py

Generates spatially distributed peak-discharge (Qp) and time-to-peak (Tp)
rasters for synthetic design storms (25- and 100-year return periods,
Sect. 2.4.1, 3.3.2, Fig. 11-12 of the manuscript), using the optimised
(Numba-parallel) engine of fonctions_3.py.

Approach:
  1. Resolve the double-triangle design hyetograph parameters (i1, i2,
     h_pluie) for the requested return period and duration, via
     idf_utils.resolve_idf_context.
  2. Load the pre-computed rasters (CN, reference SCS travel time at
     T=2 years, flow-regime map) for the catchment.
  3. Compute the effective (SCS-CN excess) rainfall intensity E for both
     the design event and the T=2-year reference storm
     (fonctions_3.compute_effective_intensity_scs), then adjust the
     reference travel-time map for the extreme event using the
     Meyersohn (2016) kinematic-wave scaling (Eq. 14,
     fonctions_3.adjust_travel_time_meyersohn), and re-apply the
     rounding convention (fonctions_3.round_travel_time_map).
  4. Run fonctions_3.hidropixel_propagation (CSR graph + Numba `prange`)
     to produce the distributed Qp/Tp rasters and the full outlet
     hydrograph.

PREREQUISITE: run 1_preparation_inputs.py first (for the T=2-year
reference CN and SCS travel-time rasters).

DATA REQUIREMENT: config.MONTANA_TABLE_PATH (master_montana.csv) and
config.PRECIP_TABLE_PATH (master_precipitations.csv) -- the real,
Wallonia-wide master tables, keyed by niscode (config.BV_TO_NISCODE;
Chastre = 25117) -- are included in this deposit.
"""

import logging
from datetime import datetime

import numpy as np
import rasterio

import config
import idf_utils
from fonctions_1 import validate_rasters, load_basin_rasters, save_raster
from fonctions_3 import adjust_travel_time_meyersohn, round_travel_time_map, hidropixel_propagation, compute_effective_intensity_scs

# ============================================================
# Logging configuration
# ============================================================

config.LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file = config.LOG_DIR / f"hidropixel_design_storm_{datetime.now():%Y%m%d_%H%M%S}.log"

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

BV_ID = 11              # Point 3 (111 ha) -- matches the manuscript's Fig. 11-12 extent
LAND_USE_YEAR = 21       # land-use year (2 digits) to use for CN/travel-time rasters
RETURN_PERIODS_YEARS = config.DESIGN_STORM_RETURN_PERIODS_YEARS  # [25, 100]
DURATION_IDX = config.DESIGN_STORM_DURATION_IDX
CONV_TIMESTEPS = config.DESIGN_STORM_CONV_TIMESTEPS
SEUIL_PIXELS_AXES = config.SEUIL_PIXELS_AXES


def process_design_storm(bv, lu, return_period_years, duree_idx):
    """
    Generate the distributed Qp/Tp rasters for one design storm.

    Returns:
        dict summary, or None on failure.
    """
    logger.info(f"{'='*60}")
    logger.info(f"Catchment {bv} - design storm T={return_period_years} years")
    logger.info(f"{'='*60}")

    niscode = config.BV_TO_NISCODE[bv]

    # 1) Resolve the design-storm hyetograph parameters (i1, i2, h_pluie,
    # h_pluie_ref, p24y2) from the Wallonia-wide master tables, for this
    # catchment's commune (niscode)
    idf_context = idf_utils.resolve_idf_context(
        master_precip_path=config.PRECIP_TABLE_PATH,
        master_montana_path=config.MONTANA_TABLE_PATH,
        niscode=niscode,
        default_ret=return_period_years,
        default_duree=duree_idx,
    )
    logger.info(
        f"  IDF: niscode={idf_context['niscode']}, T={idf_context['retour_years']} yr, "
        f"duree={idf_context['duree_minutes']:.0f} min, "
        f"i1={idf_context['i1']:.1f} mm/h, i2={idf_context['i2']:.1f} mm/h, "
        f"h_pluie={idf_context['h_pluie']:.1f} mm, p24y2={idf_context['p24y2']:.1f} mm"
    )

    # 2) Load the catchment's static rasters and pre-computed T=2yr inputs
    try:
        raster_paths = validate_rasters(bv, lu, config.INPUT_CLEAN)
        rasters = load_basin_rasters(raster_paths)
    except Exception as e:
        logger.error(f"  Error loading rasters: {e}")
        return None

    precalc_dir = config.PRECALC_ROOT / f"rasters_precalc_BV{bv}"
    tt_ref_path = precalc_dir / f"tv_scs_BV{bv}_LU{lu:02d}.tif"
    cn_path = precalc_dir / f"CN_BV{bv}_LU{lu:02d}.tif"
    flow_map_path = precalc_dir / f"flow_map_BV{bv}.tif"

    for p in (tt_ref_path, cn_path, flow_map_path):
        if not p.exists():
            logger.error(f"  Missing pre-computed raster: {p} (run 1_preparation_inputs.py first)")
            return None

    with rasterio.open(tt_ref_path) as src:
        tt_ref_map = src.read(1).astype(np.float32)
    with rasterio.open(cn_path) as src:
        cn_raster = src.read(1).astype(np.float32)
    with rasterio.open(flow_map_path) as src:
        flow_map = src.read(1).astype(np.float32)

    # Effective rainfall intensity E (Sect. 2.3.2c / Eq. 14): the SCS-CN
    # excess ("effective") rainfall, not raw rainfall, matching the
    # manuscript's own terminology. Computed pixel-by-pixel from the
    # catchment's actual CN raster (Jain formulation, matching the
    # adopted volumetric method of Sect. 3.1), then averaged over the
    # catchment and divided by duration. E_ref uses the same CN raster
    # and duration but the T=2-year design depth (h_pluie_ref).
    e_event = compute_effective_intensity_scs(
        cn_raster, rasters["ws_aligned"], idf_context["h_pluie"], idf_context["duree_minutes"]
    )
    e_ref = compute_effective_intensity_scs(
        cn_raster, rasters["ws_aligned"], idf_context["h_pluie_ref"], idf_context["duree_minutes"]
    )

    # 3) Extreme-event travel-time adjustment (Eq. 14) + rounding
    tt_event_map, ratio_e = adjust_travel_time_meyersohn(tt_ref_map, flow_map, e_event, e_ref)
    tt_event_map = round_travel_time_map(tt_event_map, ws_mask=rasters["ws_aligned"])
    logger.info(f"  Meyersohn intensity ratio E/E_ref = {ratio_e:.2f}")

    output_dir = config.PRECALC_ROOT / "distributed_design_storms" / f"BV{bv}_T{return_period_years}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_raster(str(output_dir / f"Tv_SCS_T{return_period_years}.tif"), tt_event_map, str(tt_ref_path))

    # 4) Distributed Qp/Tp map (optimised CSR + Numba prange engine)
    duration_min = idf_context["duree_minutes"]
    time_step = int(duration_min / 0.5) + CONV_TIMESTEPS

    qp_map, tp_map, outlet_hydro, outlet_rc = hidropixel_propagation(
        fdir=np.asarray(rasters["d8_direction"], dtype=np.int32),
        facc=np.asarray(rasters["d8_accumulation"], dtype=np.float32),
        tt_map=tt_event_map,
        cn_raster=cn_raster,
        ws_mask=rasters["ws_aligned"],
        seuil_pixels=SEUIL_PIXELS_AXES,
        cell_size=rasters["cell_size"],
        i1=idf_context["i1"], i2=idf_context["i2"], h_pluie=idf_context["h_pluie"],
        duree_idx=duree_idx, time_step=time_step,
    )

    qp_out = output_dir / "Qp_distributed.tif"
    tp_out = output_dir / "Tp_distributed.tif"
    save_raster(str(qp_out), qp_map, str(tt_ref_path))
    save_raster(str(tp_out), tp_map, str(tt_ref_path))
    logger.info(f"  Distributed layers saved: {output_dir}")

    qp_outlet = float(np.nanmax(outlet_hydro)) if outlet_hydro is not None else float("nan")
    logger.info(f"  Outlet Qp (full hydrograph): {qp_outlet:.1f} l/s")
    logger.info(f"{'='*60}\n")

    return {
        "bv": bv,
        "return_period_years": return_period_years,
        "qp_outlet_ls": qp_outlet,
        "qp_distributed_max_ls": float(np.nanmax(qp_map[np.isfinite(qp_map)])) if np.isfinite(qp_map).any() else float("nan"),
        "output_dir": str(output_dir),
    }


if __name__ == "__main__":

    logger.info(f"{'='*60}")
    logger.info("HIDROPIXEL - DESIGN-STORM DISTRIBUTED MAPS")
    logger.info(f"{'='*60}")
    logger.info(f"Date: {datetime.now()}")
    logger.info(f"Catchment: {BV_ID}")
    logger.info(f"Return periods: {RETURN_PERIODS_YEARS}")
    logger.info(f"Log: {log_file}")
    logger.info(f"{'='*60}\n")

    results = []
    for t_years in RETURN_PERIODS_YEARS:
        r = process_design_storm(BV_ID, LAND_USE_YEAR, t_years, DURATION_IDX)
        if r:
            results.append(r)

    logger.info(f"\n{'='*60}")
    logger.info("SUMMARY")
    logger.info(f"{'='*60}")
    for r in results:
        logger.info(
            f"T={r['return_period_years']} yr: Qp_outlet={r['qp_outlet_ls']:.1f} l/s, "
            f"Qp_distributed_max={r['qp_distributed_max_ls']:.1f} l/s -> {r['output_dir']}"
        )
    logger.info(f"\nLog: {log_file}")
