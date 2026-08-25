# Hidropixel-pluvial-flood

Code repository accompanying the manuscript:

> Herpoel, M., Baert, P., Bielders, C., Swerts, G., and Degré, A. (2026). *High-resolution
> mapping of pluvial flooding in ungauged agricultural catchments*, Hydrology and
> Earth System Sciences (HESS), EGUsphere, 1‑44. https://doi.org/10.5194/egusphere-2026-2511

TERRA Teaching and Research Centre, Gembloux Agro-Bio Tech, University of Liège. Correspondence: Matthieu Herpoel (herpoel.matthieu.pro@gmail.com).

---

## 1. What this code does

This repository implements **Hidropixel**, a parsimonious, fully distributed,
1 m-resolution rainfall-runoff model (based on Lima et al., 2024, *TUH+*), and
uses it to:

1. **Compare four SCS-CN runoff-generation formulations** (Standard, Hawkins,
   Woodward, Jain) under both lumped and pixel-distributed configurations,
   against 39 observed rainfall-runoff events at two nested outlets (84 ha and
   111 ha) of the Chastre experimental catchment (Belgian loess belt).
2. **Compare two spatially explicit routing/travel-time methods** (SCS
   velocity method and SWRRB) in terms of concentration time, peak discharge,
   and hydrograph shape.
3. **Generate spatially distributed peak-discharge (Qp) maps** along
   concentrated flow paths, including for 25- and 100-year design storms.

The scripts included in this drop reproduce items (1), (2), and part of
(3) above:
- `src/1_preparation_inputs.py` — hydro-conditions the DEM-derived
  inputs and pre-computes, per catchment: the flow-regime map, the SCS
  and SWRRB travel-time rasters, and the CN raster (Sect. 2.3, 2.5).
- `src/2_hidropixel.py` — for every one of the 39 observed events,
  computes four hydrographs (distributed Hidropixel x [SCS, SWRRB]
  routing, and lumped x [SCS, SWRRB] routing) and compares them against
  the observed hydrograph (Sect. 3.1, 3.2).
- `src/3_distributed_real_event.py` — for a single chosen observed
  event, generates the spatially distributed Qp/Tp rasters along the
  concentrated flow network, and exports hydrographs at a set of spaced
  sample pixels to illustrate spatial variability (Sect. 2.4.2, 3.3.1,
  Fig. 10).
- `src/4_distributed_design_storm.py` — generates the distributed Qp/Tp
  rasters for the 25- and 100-year synthetic design storms (Sect. 2.4.1,
  3.3.2, Fig. 11–12), using the double-triangle hyetograph
  (`idf_utils.py`) and the optimised, Numba-parallel spatial-distribution
  engine of `fonctions_3.py` (`hidropixel_propagation`, built on a CSR
  upstream-flow graph and `numba.prange`) — this is the implementation
  behind the "~2 minutes per storm, ~8,700 temporary outlets" benchmark
  of Sect. 2.3.5 / Appendix B.

> **Data included.** `master_montana.csv` and `master_precipitations.csv`
> (the real, Wallonia-wide master IDF tables, keyed by niscode -- Belgian
> municipality code; Chastre = 25117, `config.BV_TO_NISCODE`) are
> included in this deposit under `data/raw/lookup_tables/`, together with
> `CN_Manning_table.xlsx`.

## 2. Data used

| Data | Source | Used for |
|---|---|---|
| LiDAR DEM (1 m, aggregated from 0.5 m) | Geoportail Wallonie (2021–2022) | flow routing, travel time |
| Land-use / parcel data | SIGEC (declared agricultural parcels) + LifeWatch Wallonia land cover (Radoux et al., 2022) | CN, Manning's n |
| Soil hydrologic groups | Walloon soil infiltrability map (Demarcin et al., 2011) | CN |
| Observed hyetographs / hydrographs | Chastre experimental catchment (2014–2024), 5-min resolution | model validation (39 events, Table C1) |
| IDF (Intensity-Duration-Frequency) and Montana coefficient tables | Royal Meteorological Institute of Belgium (IRM/RMI); see `THIRD_PARTY_NOTICES.md` for terms of use | P24 lookup (Eq. 7), sheet-flow travel time, design-storm hyetograph (Sect. 2.4.1) |


## 3. Repository structure

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── THIRD_PARTY_NOTICES.md    # IRM/RMI data terms of use (separate from the MIT code license)
├── requirements.txt          # runtime dependencies (pinned)
├── requirements-dev.txt      # optional linting/formatting tools
├── src/
│   ├── config.py                    # ALL file-system paths and run parameters (edit this)
│   ├── fonctions_1.py                # raster I/O, CN raster, flow-map classification,
│   │                                  # SCS-velocity & SWRRB travel-time computation
│   ├── fonctions_2.py                # hyetograph reader, TUH+ unit hydrograph,
│   │                                  # Hidropixel (distributed) & lumped hydrographs,
│   │                                  # Van Oost dynamic-CN generator
│   ├── fonctions_3.py                # optimised (Numba-parallel) design-storm spatial-
│   │                                  # distribution engine (CSR graph + prange)
│   ├── idf_utils.py                  # double-triangle design hyetograph (Chocat et al. 1981)
│   │                                  # + single-basin Montana coefficient lookup
│   ├── 1_preparation_inputs.py       # pre-computes CN & travel-time rasters (run first)
│   ├── 2_hidropixel.py               # simulates the 39 observed events (Sect. 3.1-3.2)
│   ├── 3_distributed_real_event.py   # spatial Qp/Tp map for one observed event (Sect. 3.3.1)
│   └── 4_distributed_design_storm.py # spatial Qp/Tp maps for 25-/100-yr storms (Sect. 3.3.2)
├── data/
│   ├── raw/                    # place source data here (see config.py for the
│   │   ├── dem/                 exact expected sub-folders and file names)
│   │   ├── land_use/
│   │   ├── soil/
│   │   ├── rainfall/
│   │   ├── field_surveys/
│   │   └── lookup_tables/       # INCLUDED: CN_Manning_table.xlsx,
│   │                            # master_montana.csv, master_precipitations.csv
│   └── processed/               # outputs of 1_preparation_inputs.py land here
│       ├── rasters_burn/
│       ├── rasters_precalc_BV<id>/
│       ├── distributed_real_events/    # outputs of 3_distributed_real_event.py
│       └── distributed_design_storms/  # outputs of 4_distributed_design_storm.py
└── results/
    ├── hydrogrammes/            # per-event hydrograph plots (PNG), by SCS-CN method
    └── logs/                    # run logs
```

All paths are centralised in `src/config.py` — **no other file contains a
hardcoded, machine-specific path.** Edit `config.py` (or set the
`HIDROPIXEL_DATA_RAW` / `HIDROPIXEL_DATA_PROCESSED` / `HIDROPIXEL_RESULTS`
environment variables) to point at your local copy of the data.

## 4. Installation

Tested with **Python 3.11** on Windows and Linux.

```bash
# 1. Clone or unzip this repository, then move into it
cd hidropixel-pluvial-flood

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Install the runtime dependencies
pip install -r requirements.txt

# (optional) developer tools (black, pylint, isort)
pip install -r requirements-dev.txt
```

**System-level requirement:** the `whitebox` Python package is a wrapper
around the [WhiteboxTools](https://www.whiteboxgeo.com/geospatial-software/)
executable used for DEM hydro-conditioning (`1_preparation_inputs.py`). On
first import, `whitebox` will attempt to download the correct platform
binary automatically; on offline or restricted systems, download it manually
from the link above and point the `whitebox` package to it (see its
documentation).

## 5. Citation

If you use this code, please cite the associated article:

> Herpoel, M., Baert, P., Bielders, C., Swerts, G., and Degré, A. (2026). *High-resolution
> mapping of pluvial flooding in ungauged agricultural catchments*, Hydrology and
> Earth System Sciences (HESS), EGUsphere, 1‑44. https://doi.org/10.5194/egusphere-2026-2511

and this software repository:

> Herpoel, M., Baert, P., Bielders, C., Swerts, G., and Degré, A. (2026).
> *Hidropixel-pluvial-flood* (Version 1.0.0) [Software]. Zenodo.
> 10.5281/zenodo.22095185.

See also `CITATION.cff`.

## 6. License

Released under the **MIT License** (see `LICENSE`) for all source code
in this repository.

**Exception — third-party meteorological data.** The two IRM/RMI-sourced
lookup tables (`data/raw/lookup_tables/master_montana.csv` and
`master_precipitations.csv`) are **not** covered by the MIT license: they
remain the property of the Royal Meteorological Institute of Belgium
(IRM/RMI) under its own terms of use, which require attribution and
prohibit building commercial value-added meteorological services from
this data. See `THIRD_PARTY_NOTICES.md` for the full terms. All other
data files (`CN_Manning_table.xlsx`, and the observed rainfall data once
added) are original work by the manuscript's authors, covered by the MIT
license like the code.


## References

Demarcin, P., Sohier, C., Ilah Mokadem, A., Dautrebande, S., & Degré, A. (2011). Essai de cartographie des classes d’infiltrabilité des sols de Wallonie (Belgique). BASE. https://popups.uliege.be/1780-4507/index.php?id=7053

Lima, D. M., da Paz, A. R., Xuan, Y., & Piccilli, D. G. A. (2024). Incorporating spatial variability in surface runoff modeling with new DEM-based distributed approaches. Computational Geosciences. https://doi.org/10.1007/s10596-024-10321-x

Radoux, J., Bourdouxhe, A., Coppée, T., De Vroey, M., Dufrêne, M., & Defourny, P. (2022). A Consistent Land Cover Map Time Series at 2 m Spatial Resolution—The LifeWatch 2006-2015-2018-2019 Dataset for Wallonia. Data, 8(1), Article 1. https://doi.org/10.3390/data8010013


