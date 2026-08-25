# data/raw/

Place source data here, matching the sub-folders referenced in `src/config.py`.

## Included in this deposit

### `lookup_tables/CN_Manning_table.xlsx` (config.CN_TABLE)

Sheet `Sheet_NEH630` (Table 1 of the manuscript). Verified to match the
exact column layout `fonctions_1.read_CN_Manning` expects: B=land-use
code, D/E/F/G=CN(A/B/C/D), I=Manning sheet flow, K=Manning shallow flow,
L=`ki` coefficient, N=Manning channel flow.

### `lookup_tables/master_montana.csv` (config.MONTANA_TABLE_PATH)

**⚠️ Third-party data (IRM/RMI) — see `THIRD_PARTY_NOTICES.md` for the
full terms of use before reusing beyond this repository's scope.**

Wallonia-wide Montana IDF coefficient table, semicolon-separated,
covering all Walloon communes, sourced from the Royal Meteorological
Institute of Belgium (IRM/RMI):
```
niscode;Periode_Retour_ans;a1;b1;a2;b2;a3;b3
```
One row per (niscode, return period in years). `a1/b1`, `a2/b2`,
`a3/b3` are the Montana coefficients for the short (<=20 min), medium
(20-5760 min), and long (>5760 min) duration classes respectively.

### `lookup_tables/master_precipitations.csv` (config.PRECIP_TABLE_PATH)

**⚠️ Third-party data (IRM/RMI) — see `THIRD_PARTY_NOTICES.md`.**

Wallonia-wide rainfall-depth table, semicolon-separated, sourced from
the IRM/RMI:
```
niscode;Duree;2;5;10;15;20;25;30;40;50;75;100;200
```
One row per (niscode, duration). `Duree` values include a unit (e.g.
`10 min`, `1 h`, `1 d`). Columns `2`...`200` are return periods (years);
values are rainfall depths (mm).

Both master tables are read and resolved for a single commune at a time
via `idf_utils.resolve_idf_context(niscode=..., ...)`. This deposit only
ever queries niscode **25117 (Chastre)** -- see `config.BV_TO_NISCODE`.
Verified end to end: P24y2 (Eq. 7) resolves to 38.6 mm for niscode 25117,
matching the value previously hardcoded elsewhere in the codebase as a
default.

## Still needed (not included)

### `rainfall/observed_events_chastre.xlsx` (config.DEFAULT_RAINFALL_FILE)

**One sheet per event**, sheet name matching exactly the event codes
listed in `EVENTS` in `src/2_hidropixel.py` and `src/1_preparation_inputs.py`
(39 sheets total: 29 for catchment 12 / Point 2, 10 for catchment 11 /
Point 3). Each sheet, read by header name
(`fonctions_2.read_pluie_reelle`, `DT=5`):

| Column header | Content |
|---|---|
| `time_rain_list_5min` | Time (5-min steps) |
| `hauteur_rain_list_5min` | Rainfall depth per step (mm) |
| `debit_list_5min` | Observed discharge (l/s) |

(Column-name matching is fuzzy/case-insensitive, but keep these labels
for safety.)

### `field_surveys/master_FCR.xlsx` (config.PATH_CSV_FCR) -- OPTIONAL

Only needed for the Van Oost (2003) dynamic-CN variant (Appendix D,
`METHODE="vanoost"`). Omit if not reproducing that exploratory analysis.
Expected columns (fuzzy-matched): a date column, a parcel-ID column, an
`F` (facies/crusting stage) column, and a `C` (cover fraction) column.

### `land_use/parcelles_chastre.shp`

SIGEC parcel shapefile -- only needed for the Van Oost variant above.

### `dem/`, `soil/`

Source LiDAR DEM and soil infiltrability map -- inputs to the
(not-yet-included) DEM hydro-conditioning step that produces
`data/processed/rasters_burn/`. See README.md, "Repository status".

## Data availability

Per the manuscript's "Code and data availability" statement, the
underlying datasets are available from the corresponding author upon
reasonable request.
