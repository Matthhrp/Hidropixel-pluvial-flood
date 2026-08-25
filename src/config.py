# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
config.py -- Centralized path and parameter configuration.

Project : High-resolution mapping of pluvial flooding in ungauged
          agricultural catchments (Herpoel et al., submitted to HESS).

Edit the paths below to match your local environment BEFORE running any
script in this repository. No absolute, user-specific paths should remain
in the pipeline scripts themselves (fonctions_1.py, fonctions_2.py,
2_hidropixel.py, ...): every path is imported from this file so that the
whole pipeline can be relocated by editing a single line.

Recommended folder layout (see README.md for full details):

    <PROJECT_ROOT>/
    |-- data/
    |   |-- raw/
    |   |   |-- dem/              LiDAR DEM tiles (Geoportail Wallonie, 2021-2022)
    |   |   |-- land_use/         SIGEC parcels + LifeWatch land-cover, parcel shapefiles
    |   |   |-- soil/             Walloon soil infiltrability map (hydrologic soil groups)
    |   |   |-- rainfall/         Observed hyetograph/hydrograph workbooks (.xlsx)
    |   |   |-- field_surveys/    FCR (crop cover / crusting stage) survey, Van Oost method only
    |   |   `-- lookup_tables/    CN / Manning's n lookup table (Table 1 of the manuscript)
    |   `-- processed/
    |       |-- rasters_burn/               hydro-conditioned rasters (from 1_preparation_inputs.py)
    |       `-- rasters_precalc_BV<id>/     pre-computed CN & travel-time rasters, per catchment
    |-- results/
    |   |-- hydrogrammes/
    |   `-- logs/
    `-- src/
        |-- config.py
        |-- fonctions_1.py
        |-- fonctions_2.py
        |-- 1_preparation_inputs.py
        |-- 2_hidropixel.py
        `-- 3_distributed_real_event.py

This deposit is scoped to the two nested Chastre outlets described in
the manuscript: catchment ID 12 (Point 2, 84 ha) and ID 11 (Point 3,
111 ha), which together total the n=39 validated events of Sect. 2.5.3 /
Table C1 (29 + 10 = 39). Other catchment IDs used during development
(the AQUALIM-network catchments used only for the computational-
scalability benchmark of Appendix B, and additional exploratory sites)
are intentionally excluded from this repository.
"""

from pathlib import Path

# ------------------------------------------------------------------
# Project root (resolved automatically: one level up from this file,
# i.e. <PROJECT_ROOT>/src/config.py -> <PROJECT_ROOT>)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------
# Data directories -- EDIT if your data live elsewhere, or override
# via environment variables (useful on shared/HPC systems).
# ------------------------------------------------------------------
import os

DATA_RAW = Path(os.environ.get("HIDROPIXEL_DATA_RAW", PROJECT_ROOT / "data" / "raw"))
DATA_PROCESSED = Path(os.environ.get("HIDROPIXEL_DATA_PROCESSED", PROJECT_ROOT / "data" / "processed"))
RESULTS_DIR = Path(os.environ.get("HIDROPIXEL_RESULTS", PROJECT_ROOT / "results"))

# Hydro-conditioned rasters (DEM, flow direction/accumulation, soil, etc.)
# produced by 1_preparation_inputs.py (upstream script, see README.md).
INPUT_CLEAN = DATA_PROCESSED / "rasters_burn"

# Root folder containing one "rasters_precalc_BV<id>" sub-folder per
# catchment (CN raster, SCS/SWRRB travel-time rasters), also produced by
# 1_preparation_inputs.py.
PRECALC_ROOT = DATA_PROCESSED

# Field-observed crop cover / crusting stage (FCR) survey. Used only for
# the exploratory Van Oost (2003) dynamic-CN adjustment (Appendix D).
PATH_CSV_FCR = DATA_RAW / "field_surveys" / "master_FCR.xlsx"

# Parcel-level shapefile, keyed by catchment ID. Used only by the Van Oost
# dynamic-CN adjustment (generate_cn_vanoost in fonctions_2.py).
SHP_PARCELLES_DICT = {
    12: DATA_RAW / "land_use" / "parcelles_chastre.shp",
    11: DATA_RAW / "land_use" / "parcelles_chastre.shp",
}

# Observed rainfall-runoff hyetograph/hydrograph workbook, 5-min
# resolution (see fonctions_2.read_pluie_reelle), covering both Chastre
# outlets (Point 2 and Point 3).
DEFAULT_RAINFALL_FILE = DATA_RAW / "rainfall" / "observed_events_chastre.xlsx"

# Per-catchment overrides (none needed for this deposit's scope; kept as
# an empty dict so get_pluie_file_for_bv() still works if the pipeline is
# later extended to other catchments).
SPECIAL_RAINFALL_FILES = {}

# CN / Manning's n lookup table (Table 1 of the manuscript).
CN_TABLE = DATA_RAW / "lookup_tables" / "CN_Manning_table.xlsx"
CN_SHEET = "Sheet_NEH630"

CN_TABLE = DATA_RAW / "lookup_tables" / "CN_Manning_table.xlsx"
CN_SHEET = "Sheet_NEH630"

# IDF (Intensity-Duration-Frequency) master tables. These are the real,
# Wallonia-wide master tables (all Walloon communes, keyed by niscode --
# Belgian municipality code), used by idf_utils.resolve_idf_context to
# resolve Montana coefficients and the P24 reference depth (Eq. 7) for a
# given commune. Included in this deposit as provided.
MONTANA_TABLE_PATH = DATA_RAW / "lookup_tables" / "master_montana.csv"
PRECIP_TABLE_PATH = DATA_RAW / "lookup_tables" / "master_precipitations.csv"

# Maps catchment ID -> niscode (Belgian municipality code) used to query
# the master tables above. Chastre = 25117.
BV_TO_NISCODE = {
    11: "25117",
    12: "25117",
}

# Design-storm return periods reproduced in Sect. 3.3.2 / Fig. 11-12.
DESIGN_STORM_RETURN_PERIODS_YEARS = [25, 100]

# ------------------------------------------------------------------
# Output directories
# ------------------------------------------------------------------
LOG_DIR = RESULTS_DIR / "logs"
HYDROGRAPH_DIR = RESULTS_DIR / "hydrogrammes"

# ------------------------------------------------------------------
# Run parameters (safe to edit; do not change scientific formulas here)
# ------------------------------------------------------------------
N_WORKERS = 1                       # joblib workers; see README re: parallel safety
FORCE_REGENERATE_CN_VANOOST = False # re-generate Van Oost CN rasters even if cached
FORCE_RECALC_TRAVEL_TIME = False    # re-generate CN/travel-time rasters even if cached
CONV_TIMESTEPS = 2000               # number of convolution time steps (Sect. 2.3.5)

# ------------------------------------------------------------------
# Travel-time computation parameters (Sect. 2.3.2), shared by
# 1_preparation_inputs.py. Velocity bounds match the 0.02-2.0 m/s range
# stated in Sect. 2.3.2 for sheet/shallow flow; the channel bounds are not
# explicitly stated in the manuscript body and are kept as originally
# implemented.
# ------------------------------------------------------------------
MIN_SLOPE = 0.005
V_SHEET_MIN, V_SHEET_MAX = 0.02, 2.0
V_SHALLOW_MIN, V_SHALLOW_MAX = 0.02, 2.0
V_CHANNEL_MIN, V_CHANNEL_MAX = 0.1, 6.0
CHANNEL_SIDE_SLOPE_M = 0.5  # channel bank side slope (1V : CHANNEL_SIDE_SLOPE_M H)

# Characteristic channel depth (m) per catchment, used only for pixels
# classified as "mapped channel" (flow_map == 6) -- see
# fonctions_1.calculate_travel_time_scs. CONFIRMED (author): Chastre
# (11, 12) is a dry valley with no permanent, mapped channel network
# (Sect. 2.1) and is never classified as flow_map == 6, so this
# parameter -- and CHANNEL_SIDE_SLOPE_M above -- are never exercised for
# this deposit's catchments. Both are kept here, functional but unused,
# to demonstrate the option for other catchments (e.g. larger AQUALIM
# basins) that do have surveyed channel geometry (width, cross-section).
CHANNEL_DEPTH_BV = {}

# ------------------------------------------------------------------
# Spatial-distribution parameters (Sect. 2.4.2), used by
# 3_distributed_real_event.py.
# ------------------------------------------------------------------
# Minimum contributing area (in pixels) for a pixel to be treated as part
# of a "concentrated flow path" eligible for the distributed Qp map.
# At 1 m resolution, 5000 px = 0.5 ha, matching the threshold stated in
# Sect. 2.4.2.
SEUIL_PIXELS_AXES = 5000

# Minimum spacing (m) between sampled pixels when exporting individual
# hydrographs for spatial-variability illustration (Sect. 3.3.1).
SPACING_M = 40.0

# The distributed Qp/Tp rasters (the actual manuscript result, Fig. 10)
# are always generated. Individual per-pixel hydrograph export (Excel
# files at each sampled pixel) is illustrative rather than essential;
# toggle off to skip it and speed up / lighten the run.
EXPORT_PIXEL_HYDROGRAPHS = True

# ------------------------------------------------------------------
# Design-storm parameters (Sect. 2.4.1, 3.3.2), used by
# 4_distributed_design_storm.py.
# ------------------------------------------------------------------
# Convolution length, in 0.5-min time steps (the fixed design-storm time
# step, see fonctions_3._methode_scs_numba). 1200 steps = 10 hours.
DESIGN_STORM_CONV_TIMESTEPS = 1200

# Duration class for the 25-/100-year design storms of Sect. 3.3.2
# (index into idf_utils.DUREE_LIST_MIN_IDF). CONFIRMED (author): 60 min
# (index 3) is the correct duration used to produce Fig. 11-12.
DESIGN_STORM_DURATION_IDX = 3
