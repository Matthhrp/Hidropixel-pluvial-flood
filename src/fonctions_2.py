# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
fonctions_2.py -- Core Hidropixel functions (TUH+ generation and routing).

Contents
--------
- read_pluie_reelle           : read an observed hyetograph/hydrograph workbook
- get_upstream_point           : locate the upstream point of the longest flow path
- generate_cn_vanoost           : dynamic CN raster, Van Oost (2003) method (Appendix D)
- methode_SCS_pluie_real        : per-pixel SCS-CN unit hydrograph (TUH+, Sect. 2.3.3)
- compute_hidropixel_hydrograph : distributed (pixel-by-pixel) hydrograph, Hidropixel
- methode_SCS_lumped            : basin-scale (lumped) SCS-CN hydrograph
- compute_lumped_scs_hydrograph : lumped hydrograph using the SCS-velocity Tc
- compute_lumped_swrrb_hydrograph : lumped hydrograph using the SWRRB Tc
"""

import re
import logging
from collections import Counter
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from numba import jit
from openpyxl import load_workbook
from rasterio.transform import rowcol
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize

logger = logging.getLogger(__name__)


# ============================================================
# Observed hyetograph/hydrograph reader
# ============================================================

def read_pluie_reelle(path, sheet, DT):
    """
    Read an observed hyetograph/hydrograph, with flexible column matching.

    Args:
        path: Excel workbook path
        sheet: sheet name (event identifier)
        DT: time step (5 or 10 minutes) -- determines which column layout
            is expected (Chastre vs AQUALIM network files)
    """
    wb_obj = load_workbook(path)
    sheet_rain1 = wb_obj[sheet]

    # NOTE: these dict *values* are literal column headers as they appear
    # in the source workbooks -- do not translate them, they are matched
    # against the actual file content below.
    if DT == 5:
        TARGET_HEADERS = {
            'time': 'time_rain_list_5min',
            'precip': 'hauteur_rain_list_5min',
            'discharge': 'debit_list_5min'
        }
    elif DT == 10:
        TARGET_HEADERS = {
            'time': '#Timestamp',
            'precip': 'P (mm) 10 min',
            'discharge': 'Q (l/s)',
            'baseflow': 'BF_EC'
        }
    else:
        raise ValueError(f"Unsupported time step DT={DT}. Only 5 or 10 are accepted.")

    def find_columns_by_name(ws, target_names):
        header_row = next(ws.iter_rows(min_row=1, max_row=1))
        found = {}
        for cell in header_row:
            if cell.value is None:
                continue
            cell_text = str(cell.value).strip().lower()
            for key, expected in target_names.items():
                if key in found:
                    continue
                exp = expected.strip().lower()
                if cell_text == exp or exp in cell_text or cell_text in exp:
                    found[key] = cell.column_letter
        return found

    col_map = find_columns_by_name(sheet_rain1, TARGET_HEADERS)
    missing = [k for k in TARGET_HEADERS if k not in col_map]
    if missing:
        raise KeyError(
            f"Missing columns in sheet {sheet_rain1.title}: {missing}. "
            f"Columns found: {col_map}"
        )

    time_rain_list_5min = np.array([cell.value for cell in sheet_rain1[col_map['time']][1:]])
    hauteur_rain_list_5min = np.array([cell.value for cell in sheet_rain1[col_map['precip']][1:]])
    debit_list_5min = np.array([cell.value for cell in sheet_rain1[col_map['discharge']][1:]])
    if DT == 10:
        baseflow_list = np.array([cell.value for cell in sheet_rain1[col_map['baseflow']][1:]])
    else:
        baseflow_list = None

    # Clean up None values
    hauteur_rain_array = np.array([x if x is not None else np.nan for x in hauteur_rain_list_5min])
    time_rain_array = np.array([val if val is not None else np.nan for val in time_rain_list_5min])

    time_rain_max = np.nanmax(time_rain_array)
    hauteur_rain_total = np.nansum(hauteur_rain_array)
    intensite_rain = [(value if value is not None else 0) * 60 / DT for value in hauteur_rain_list_5min]
    debit_pointe = np.nanmax(debit_list_5min)

    return time_rain_array, time_rain_max, hauteur_rain_list_5min, hauteur_rain_total, intensite_rain, debit_list_5min, debit_pointe, baseflow_list


# ============================================================
# Helper: locate the upstream point of the longest flow path
# ============================================================

def get_upstream_point(longest_feature, travel_time_raster, dem_transform, search_radius=5):
    """
    Locate the upstream endpoint of the catchment's longest hydraulic flow
    path (used to extract the reference Tc, Sect. 2.5.3), searching a small
    neighbourhood for the pixel with the largest valid travel time.

    Args:
        longest_feature: GeoDataFrame row for the longest flow path
        travel_time_raster: travel-time raster (SCS or SWRRB)
        dem_transform: affine transform of the reference DEM
        search_radius: search radius, in pixels

    Returns:
        (x, y) tuple of the upstream point, or None
    """
    from shapely.geometry import Point

    geom = longest_feature.geometry

    if geom.geom_type == 'LineString':
        coords = list(geom.coords)
        upstream_coord = coords[0]
    elif geom.geom_type == 'MultiLineString':
        coords = list(geom.geoms[0].coords)
        upstream_coord = coords[0]
    else:
        logger.warning(f"Unsupported geometry type: {geom.geom_type}")
        return None

    row, col = rowcol(dem_transform, upstream_coord[0], upstream_coord[1])

    # Search the neighbourhood for the pixel with the highest travel time
    max_tt = -np.inf
    best_row, best_col = row, col

    for dr in range(-search_radius, search_radius + 1):
        for dc in range(-search_radius, search_radius + 1):
            r, c = row + dr, col + dc
            if 0 <= r < travel_time_raster.shape[0] and 0 <= c < travel_time_raster.shape[1]:
                tt_val = travel_time_raster[r, c]
                if not np.isnan(tt_val) and tt_val > max_tt:
                    max_tt = tt_val
                    best_row, best_col = r, c

    x, y = rasterio.transform.xy(dem_transform, best_row, best_col)

    return (x, y)


# Van Oost (2003) parameters (Table 8-3 of the source thesis), plus a
# fixed "bare soil" class. Only used by the exploratory dynamic-CN
# adjustment discussed in Appendix D of the manuscript.
VAN_OOST_PARAMS = {
    'Row_crops': {
        'A': {'CNmax': 72, 'c1': 8, 'c2': 5},
        'B': {'CNmax': 81, 'c1': 6, 'c2': 5},
        'C': {'CNmax': 88, 'c1': 6, 'c2': 3},
        'D': {'CNmax': 91, 'c1': 6, 'c2': 3}
    },
    'Small_grain': {
        'A': {'CNmax': 65, 'c1': 5, 'c2': 12},
        'B': {'CNmax': 76, 'c1': 4, 'c2': 10},
        'C': {'CNmax': 84, 'c1': 4, 'c2': 7},
        'D': {'CNmax': 88, 'c1': 4, 'c2': 6}
    },
    'Vegetable_crops': {
        'A': {'CNmax': 72, 'c1': 8, 'c2': 5},
        'B': {'CNmax': 81, 'c1': 6, 'c2': 5},
        'C': {'CNmax': 88, 'c1': 6, 'c2': 3},
        'D': {'CNmax': 91, 'c1': 6, 'c2': 3}
    },
    'bare soil': {
        'A': {'CNmax': 77, 'c1': 0, 'c2': 0},
        'B': {'CNmax': 86, 'c1': 0, 'c2': 0},
        'C': {'CNmax': 91, 'c1': 0, 'c2': 0},
        'D': {'CNmax': 94, 'c1': 0, 'c2': 0}
    }
}

# Only crop classes get the field-survey-based (Cc, Cr) dynamic modulation
# of Van Oost (2003); other land covers keep a fixed CN (CNmax).
VAN_OOST_DYNAMIC_CROPS = {'Row_crops', 'Small_grain', 'Vegetable_crops'}


def extract_date_from_event(event_name):
    """
    Extract a YYYY-MM-DD date string from an event name.

    Supports both historical 8-digit encodings:
      - AQUALIM : PYYYYMMDD
      - Chastre : PDDMMYYYY
    """
    match_digits = re.search(r'P(\d{8})', event_name)
    if not match_digits:
        raise ValueError(f"Could not extract a date from {event_name}")

    token = match_digits.group(1)

    dt_ymd = pd.to_datetime(token, format='%Y%m%d', errors='coerce')
    dt_dmy = pd.to_datetime(token, format='%d%m%Y', errors='coerce')

    if pd.notna(dt_ymd) and pd.isna(dt_dmy):
        return dt_ymd.strftime('%Y-%m-%d')
    if pd.notna(dt_dmy) and pd.isna(dt_ymd):
        return dt_dmy.strftime('%Y-%m-%d')
    if pd.notna(dt_ymd) and pd.notna(dt_dmy):
        # Rare ambiguous case: prefer the AQUALIM (YMD) encoding if the
        # leading 4 digits form a plausible year.
        year_prefix = int(token[:4])
        if 1900 <= year_prefix <= 2100:
            return dt_ymd.strftime('%Y-%m-%d')
        return dt_dmy.strftime('%Y-%m-%d')

    raise ValueError(f"Invalid date in {event_name}: {token}")


def generate_cn_vanoost(event_date_str, path_csv_fcr, path_shp_parcelles, path_soil_raster, path_raster_cn_base, path_raster_cn_out):
    """
    Generate a Curve Number raster using the Van Oost (2003) dynamic
    formulation (Appendix D, Eq. D1) for a specific event date.

    The hydrologic soil group is derived from the soil raster, coded
    2=A, 3=B, 4=C, 5=D.
    """
    date_cible = pd.to_datetime(event_date_str)

    # 1. Load and prepare the FCR (field survey) table
    path_fcr = str(path_csv_fcr)
    if path_fcr.lower().endswith(('.xlsx', '.xls')):
        df_fcr = pd.read_excel(path_fcr)
    else:
        df_fcr = pd.read_csv(path_fcr, sep=';')

    def _pick_col(df, aliases):
        norm = {str(c).strip().lower().replace('\ufeff', ''): c for c in df.columns}
        for a in aliases:
            if a in norm:
                return norm[a]
        return None

    col_date = _pick_col(df_fcr, ['date', 'dates', 'timestamp'])
    col_parcelle = _pick_col(df_fcr, ['parcelle', 'id_parcelle', 'fid_1', 'fid1'])
    col_f = _pick_col(df_fcr, ['f', 'facies', 'facies_code'])
    col_c = _pick_col(df_fcr, ['c', 'couverture', 'cover', 'cc'])

    missing = []
    if col_date is None:
        missing.append('date')
    if col_parcelle is None:
        missing.append('parcelle')
    if col_f is None:
        missing.append('F')
    if col_c is None:
        missing.append('C')
    if missing:
        raise KeyError(f"Missing FCR columns: {missing} | columns found: {list(df_fcr.columns)}")

    df_fcr = df_fcr.rename(columns={
        col_date: 'date',
        col_parcelle: 'parcelle',
        col_f: 'F',
        col_c: 'C',
    })

    df_fcr['date'] = pd.to_datetime(df_fcr['date'], dayfirst=True, errors='coerce')
    if df_fcr['date'].isna().all():
        raise ValueError("The FCR 'date' column is invalid or empty")

    def _normalize_parcelle_key(value):
        """
        Normalize parcel IDs.

        Applies the rule to any parcel number: Na/Nb -> N
        (e.g. 2a/2b, 3a/3b, 145a/145b).
        """
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            if np.isfinite(value) and float(value).is_integer():
                return str(int(value))
        txt = str(value).strip()
        m_decimal = re.match(r'^(\d+)\.0$', txt)
        if m_decimal:
            return m_decimal.group(1)
        m_split_ab = re.match(r'^(\d+)\s*[-_ ]?([abAB])$', txt)
        if m_split_ab:
            return m_split_ab.group(1)
        return txt

    mapping_facies = {0: 1, 11: 2, 12: 3, 2: 4}
    mapping_couverture = {1: 10, 2: 40, 3: 80}
    df_fcr['F'] = pd.to_numeric(df_fcr['F'], errors='coerce')
    df_fcr['C'] = pd.to_numeric(df_fcr['C'], errors='coerce')
    df_fcr['Cr_val'] = df_fcr['F'].map(mapping_facies)
    df_fcr['Cc_val'] = df_fcr['C'].map(mapping_couverture)
    df_fcr['parcelle_norm'] = df_fcr['parcelle'].apply(_normalize_parcelle_key)

    # Parcels that were split in the field survey (e.g. 2a/2b) are
    # aggregated back onto their base parcel ID and date (mean of values).
    df_fcr_agg = (
        df_fcr.dropna(subset=['parcelle_norm', 'date'])
        .groupby(['parcelle_norm', 'date'], as_index=False)[['Cr_val', 'Cc_val']]
        .mean()
    )

    def get_fcr_for_date(df_parcelle, target_date):
        df_p = df_parcelle.sort_values('date').reset_index(drop=True)
        if df_p.empty:
            return pd.Series({'Cr_final': np.nan, 'Cc_final': np.nan})

        df_p['time_diff'] = abs((df_p['date'] - target_date).dt.total_seconds())
        min_diff = df_p['time_diff'].min()
        closest_rows = df_p[df_p['time_diff'] == min_diff]
        cr_final = closest_rows['Cr_val'].mean()

        if len(df_p) == 1 or target_date < df_p['date'].min() or target_date > df_p['date'].max():
            cc_final = closest_rows['Cc_val'].mean()
        else:
            df_before = df_p[df_p['date'] <= target_date].iloc[-1]
            df_after = df_p[df_p['date'] > target_date].iloc[0]
            t_tot = (df_after['date'] - df_before['date']).total_seconds()
            t_part = (target_date - df_before['date']).total_seconds()
            cc_final = df_before['Cc_val'] + (df_after['Cc_val'] - df_before['Cc_val']) * (t_part / t_tot)

        return pd.Series({'Cr_final': cr_final, 'Cc_final': cc_final})

    grouped = df_fcr_agg.groupby('parcelle_norm')
    try:
        fcr_processed = grouped.apply(
            get_fcr_for_date, target_date=date_cible, include_groups=False
        ).reset_index()
    except TypeError:
        # pandas < 2.2 compatibility (no 'include_groups' parameter)
        fcr_processed = grouped.apply(
            get_fcr_for_date, target_date=date_cible
        ).reset_index()

    # 2. Cross-reference with the parcel shapefile and compute the raster
    gdf = gpd.read_file(path_shp_parcelles)
    gdf_id_col = _pick_col(gdf, ['fid_parcel', 'fid_1', 'fid1', 'parcelle', 'id_parcelle', 'id'])
    if gdf_id_col is None:
        raise KeyError(
            f"No parcel ID column found in the shapefile. "
            f"Available columns: {list(gdf.columns)}"
        )
    crop_col = _pick_col(gdf, ['crop_type', 'crop', 'culture_desc', 'culture'])
    gdf['parcelle_norm'] = gdf[gdf_id_col].apply(_normalize_parcelle_key)
    gdf = gdf.merge(fcr_processed, on='parcelle_norm', how='left')

    def _normalize_crop_key(value):
        if pd.isna(value):
            return 'Row_crops'
        text = str(value).strip()
        text_lower = text.lower()

        if text in VAN_OOST_PARAMS:
            return text
        if 'small' in text_lower and 'grain' in text_lower:
            return 'Small_grain'
        if 'veget' in text_lower:
            return 'Vegetable_crops'
        if 'bare' in text_lower or 'sol nu' in text_lower:
            return 'bare soil'
        if 'row' in text_lower or 'crop' in text_lower or 'culture' in text_lower:
            return 'Row_crops'
        return 'Row_crops'

    crop_code_map = {
        'Row_crops': 1,
        'Small_grain': 2,
        'Vegetable_crops': 3,
        'bare soil': 4,
    }

    if crop_col:
        gdf['crop_key'] = gdf[crop_col].apply(_normalize_crop_key)
    else:
        gdf['crop_key'] = 'Row_crops'

    with rasterio.open(path_raster_cn_base) as base_src:
        meta = base_src.meta.copy()
        cn_base_array = base_src.read(1).astype(np.float32)
        base_transform = base_src.transform
        base_crs = base_src.crs
        base_shape = cn_base_array.shape

    with rasterio.open(path_soil_raster) as soil_src:
        soil_array = soil_src.read(1).astype(np.float32)
        soil_transform = soil_src.transform
        soil_crs = soil_src.crs
        soil_nodata = soil_src.nodata

        if soil_src.crs != base_crs or soil_src.transform != base_transform or soil_array.shape != base_shape:
            soil_on_base = np.full(base_shape, np.nan, dtype=np.float32)
            reproject(
                source=soil_array,
                destination=soil_on_base,
                src_transform=soil_transform,
                src_crs=soil_crs,
                dst_transform=base_transform,
                dst_crs=base_crs,
                resampling=Resampling.nearest,
                src_nodata=soil_nodata,
                dst_nodata=np.nan,
            )
        else:
            soil_on_base = soil_array

    if gdf.crs is not None and base_crs is not None and gdf.crs != base_crs:
        gdf = gdf.to_crs(base_crs)

    valid_geom_mask = gdf.geometry.notna() & ~gdf.geometry.is_empty
    gdf_valid = gdf.loc[valid_geom_mask].copy()

    if gdf_valid.empty:
        logger.warning(
            "No valid parcel geometry for the Van Oost CN raster. Falling back to the "
            "base CN raster %s.",
            path_raster_cn_base,
        )
        final_cn_array = cn_base_array
    else:
        crop_shapes = ((geom, crop_code_map.get(crop_key, 1)) for geom, crop_key in zip(gdf_valid.geometry, gdf_valid['crop_key']))
        cr_shapes = ((geom, cr_val) for geom, cr_val in zip(gdf_valid.geometry, gdf_valid['Cr_final']))
        cc_shapes = ((geom, cc_val) for geom, cc_val in zip(gdf_valid.geometry, gdf_valid['Cc_final']))

        crop_code_raster = rasterize(
            shapes=crop_shapes,
            out_shape=base_shape,
            transform=base_transform,
            fill=0,
            all_touched=True,
            dtype=np.int16,
        )
        cr_raster = rasterize(
            shapes=cr_shapes,
            out_shape=base_shape,
            transform=base_transform,
            fill=np.nan,
            all_touched=True,
            dtype=np.float32,
        )
        cc_raster = rasterize(
            shapes=cc_shapes,
            out_shape=base_shape,
            transform=base_transform,
            fill=np.nan,
            all_touched=True,
            dtype=np.float32,
        )

        final_cn_array = cn_base_array.copy()
        soil_valid_mask = np.isfinite(soil_on_base) & np.isin(soil_on_base, [2, 3, 4, 5])

        for crop_key, crop_code in crop_code_map.items():
            crop_mask = (crop_code_raster == crop_code) & soil_valid_mask
            if not np.any(crop_mask):
                continue

            params_by_hsg = VAN_OOST_PARAMS[crop_key]

            if crop_key in VAN_OOST_DYNAMIC_CROPS:
                # Eq. D1: CN_adj = CNmax - (Cc/100)*c1 + (Cr/4)*c2
                fcr_valid_mask = crop_mask & np.isfinite(cr_raster) & np.isfinite(cc_raster)
                if np.any(fcr_valid_mask):
                    for soil_value, hsg in zip((2, 3, 4, 5), ('A', 'B', 'C', 'D')):
                        hsg_mask = fcr_valid_mask & (soil_on_base == soil_value)
                        if not np.any(hsg_mask):
                            continue
                        params = params_by_hsg[hsg]
                        final_cn_array[hsg_mask] = (
                            params['CNmax']
                            - (cc_raster[hsg_mask] / 100.0) * params['c1']
                            + (cr_raster[hsg_mask] / 4.0) * params['c2']
                        )
            else:
                # Non-crop land cover: fixed CNmax, no field-survey modulation
                for soil_value, hsg in zip((2, 3, 4, 5), ('A', 'B', 'C', 'D')):
                    hsg_mask = crop_mask & (soil_on_base == soil_value)
                    if not np.any(hsg_mask):
                        continue
                    final_cn_array[hsg_mask] = params_by_hsg[hsg]['CNmax']

    with rasterio.open(path_raster_cn_out, 'w', **meta) as dst:
        dst.write(final_cn_array.astype(np.float32), 1)

    return path_raster_cn_out


# ============================================================
# SCS (TUH+) method, Numba-accelerated -- OBSERVED RAINFALL
# ============================================================

@jit(nopython=True, cache=True)
def _methode_scs_pluie_real_numba(bv, hauteur_totale_pluie, temps_pluie_total, intensite_pluie,
                                   tv, cn, convolution_time_max, DT, type_val, methode_idx):
    """
    Numba JIT core of methode_SCS_pluie_real, for observed hyetographs.

    Computes the elementary-cell unit hydrograph produced by applying the
    SCS-CN method (Sect. 2.3.1, Eqs. 1-6) followed by the TUH+ triangular
    unit hydrograph (Sect. 2.3.3, Eqs. 15-17) to a single pixel.

    Args:
        bv: cell area (m^2)
        hauteur_totale_pluie: total rainfall depth (mm)
        temps_pluie_total: total rainfall duration (min)
        intensite_pluie: intensity time series (mm/h)
        tv: pixel-to-outlet travel time (min)
        cn: Curve Number (clamped to [30, 100])
        convolution_time_max: max convolution length (time steps)
        DT: time step (min)
        type_val: 0 = apply the Tv lag before the hydrograph starts;
                  otherwise = no lag (used for the lumped/basin-scale variant)
        methode_idx: 0=woodward, 1=hawkins, 2=jain, 3=maugnard, 4=vanoost, 5=std
                     (see Sect. 2.3.1 and Appendix D for the corresponding
                     lambda / S formulations)

    Returns:
        debit: discharge time series (l/s -- see unit note below)
        runoff: total runoff volume (m^3)
    """
    # Step 1: CN and rainfall parameters
    cn = max(min(cn, 100.0), 30.0)
    hauteur_de_pluie = max(hauteur_totale_pluie, 0.000001)
    p = hauteur_de_pluie

    # Parameters per SCS-CN variant (Sect. 2.3.1)
    s_02 = 25.4 * (1000.0 / cn - 10.0)
    lambd_ = 0.05

    if methode_idx == 0:  # Woodward (Eq. 5): S0.05 = 0.8187 * S0.2^1.15
        s = 0.8187 * s_02**1.15
    elif methode_idx == 1:  # Hawkins (Eq. 4): S0.05 = 1.42 * S0.2
        s = 1.42 * s_02
    elif methode_idx == 2:  # Jain (Eq. 6): lambda=0.3, alpha=1.5
        lambd_ = 0.3
        s = s_02
    elif methode_idx == 3:  # Maugnard (2015, Appendix D, Eq. D2)
        lambd_ = -0.01527 - 0.04806 * p + 0.0007609 * p * cn
        # NOTE (author): this bound on lambda is not stated in the
        # manuscript's Eq. D2; please confirm it matches what was used to
        # produce Fig. D1, or document it explicitly.
        lambd_ = max(0.001, min(lambd_, 0.3))
        s = s_02
    elif methode_idx == 4:  # Van Oost dynamic CN + Jain-style Ia (Appendix D)
        lambd_ = 0.3
        s = s_02
    elif methode_idx == 5:  # Standard SCS-CN (lambda = 0.2)
        lambd_ = 0.2
        s = s_02

    # Ia formula: nonlinear (Jain-type, Eq. 6) for Jain and Van Oost,
    # linear (Ia = lambda*S) otherwise
    if methode_idx in (2, 4):  # jain, vanoost
        ia = lambd_ * s * (p / (p + s)) ** 1.5
    else:
        ia = lambd_ * s

    if p <= ia:
        return np.zeros(convolution_time_max, dtype=np.float64), 0.0

    # Total runoff depth (Eq. 1)
    r = ((p - ia) ** 2) / (p - ia + s)

    if np.isnan(r) or r <= 0:
        return np.zeros(convolution_time_max, dtype=np.float64), 0.0

    # Step 2: initialisation
    tu = DT
    nrow = int(temps_pluie_total / tu) + 1

    if nrow > len(intensite_pluie):
        nrow = len(intensite_pluie)

    # Working columns for the incremental-runoff computation
    debit_unitaire_col0 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col1 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col2 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col3 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col4 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col5 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col6 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col7 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col8 = np.zeros(nrow, dtype=np.float64)

    runoff_time = 0

    # Step 2: time-stepped SCS-CN runoff accounting
    for ro in range(nrow):
        debit_unitaire_col0[ro] = ro * tu
        debit_unitaire_col1[ro] = intensite_pluie[ro] / 60.0  # mm/min
        debit_unitaire_col2[ro] = debit_unitaire_col1[ro] * tu  # mm

        if ro > 0:
            debit_unitaire_col3[ro] = debit_unitaire_col3[ro - 1] + debit_unitaire_col2[ro]
        else:
            debit_unitaire_col3[ro] = debit_unitaire_col2[ro]

        debit_unitaire_col4[ro] = min(debit_unitaire_col3[ro], ia)
        d = s + debit_unitaire_col3[ro] - debit_unitaire_col4[ro]

        if d > 1e-10:
            debit_unitaire_col5[ro] = s * (debit_unitaire_col3[ro] - debit_unitaire_col4[ro]) / d
        else:
            debit_unitaire_col5[ro] = 0.0

        debit_unitaire_col6[ro] = debit_unitaire_col3[ro] - debit_unitaire_col4[ro] - debit_unitaire_col5[ro]

        if ro > 0:
            debit_unitaire_col7[ro] = debit_unitaire_col6[ro] - debit_unitaire_col6[ro - 1]
        else:
            debit_unitaire_col7[ro] = debit_unitaire_col6[ro]

        if debit_unitaire_col6[ro] > 0:
            runoff_time += 1

    # Step 3: TUH+ triangular unit hydrograph timing (Eqs. 15-16)
    #
    # runoff_duration corresponds to the "d" term of Eq. 15 (excess-
    # rainfall duration). It is set to the computational time step (tu),
    # i.e. the hydrograph is generated for a unit rainfall pulse of
    # duration tu and later superposed over the full hyetograph -- this
    # is the standard synthetic unit-hydrograph convention. NOTE (author):
    # please confirm this matches how "d" is defined in Eq. 15.
    runoff_duration = tu
    tm = runoff_duration / 2.0 + 0.6 * tv  # time to peak, Tp (Eq. 15)

    if np.isnan(tm) or tm <= 0:
        return np.zeros(convolution_time_max, dtype=np.float64), 0.0

    # Base time, Tb = 2.67 * Tp -- this is Eq. 16 of the manuscript, and
    # matches Eq. 14 of Lima et al. (2024), the TUH+ source paper, which
    # states the same relation unconditionally (Tb_i = 2.67 * Tp_i, no
    # threshold). A conditional branch that additionally allowed
    # Tb = 3*Tp for tm <= 0.375 has been removed: it does not appear in
    # either source. It is also unreachable here regardless of Tv, since
    # tm = tu/2 + 0.6*Tv and the observed-event time step tu is 5 or
    # 10 min (>= 2.5 min already from the tu/2 term alone) -- unlike the
    # much finer 0.5-min time step of the design-storm engine
    # (fonctions_3.py), where the equivalent branch could in principle be
    # reached for near-zero travel times and was removed for the same
    # reason.
    tc = tm * 8.0 / 3.0  # = 2.667 * tm

    # Step 4: unit discharge per time step.
    #
    # Unit note: bv is in m^2 and debit_unitaire_col7 is an incremental
    # rainfall depth in mm. Since 1 mm over 1 m^2 = 1 litre exactly
    # (0.001 m x 1 m^2 = 0.001 m^3 = 1 L), the product `bv * depth_mm`
    # yields a volume directly in LITRES, so the discharge below comes
    # out in L/s without any extra unit-conversion factor. This is
    # algebraically equivalent to the dimensionless Qp = 0.208*A/Tp
    # formula of Eq. 17 (checked: 2*A[km2]*1000/(2.67*Tp[h]*3600) =
    # 0.208*A[km2]/Tp[h]).
    for ro in range(nrow):
        if tc > 0:
            debit_unitaire_col8[ro] = 2.0 * bv * debit_unitaire_col7[ro] / (tc * 60.0)
        else:
            debit_unitaire_col8[ro] = 0.0

    # Step 5: convolution of the unit hydrograph over the storm
    temps_inter = int(tc / tu) if tc > 0 else 1
    if temps_inter <= 0:
        temps_inter = 1

    concol = nrow + 2
    convolution = np.zeros((convolution_time_max, concol), dtype=np.float64)

    for ro in range(convolution_time_max):
        convolution[ro, 0] = ro * tu

    for co in range(1, min(concol - 1, nrow + 1)):
        roqu = 0
        for ro in range(co, min(co + temps_inter, convolution_time_max)):
            time_diff = ro - co

            if time_diff * tu <= tm:
                if tm > 0:
                    convolution[ro, co] = debit_unitaire_col8[co - 1] / tm * tu * time_diff
                else:
                    convolution[ro, co] = debit_unitaire_col8[co - 1]
                roqu = ro
            else:
                if tc > tm:
                    convolution[ro, co] = debit_unitaire_col8[co - 1] / (tc - tm) * (tc - tm - tu * (ro - roqu))
                else:
                    convolution[ro, co] = 0.0

    # Sum across columns (superposition of unit pulses)
    for ro in range(convolution_time_max):
        sum_val = 0.0
        for co in range(1, concol - 1):
            sum_val += convolution[ro, co]
        convolution[ro, concol - 1] = sum_val

    # Step 6: apply the pixel-to-outlet lag (Tv)
    start_time = int(tv / tu) if type_val == 0 else 0
    debit = np.zeros(convolution_time_max, dtype=np.float64)

    for i in range(start_time, convolution_time_max):
        if i - start_time < convolution_time_max:
            debit[i] = convolution[i - start_time, concol - 1]

    # Step 7: total runoff volume (m^3)
    runoff = r * bv / 1000.0

    return debit, runoff


def methode_SCS_pluie_real(bv, hauteur_totale_pluie, temps_pluie_total, intensite_pluie,
                            tv, cn, convolution_time_max, DT, type_val, methode='woodward'):
    """
    Python wrapper around the Numba JIT core, for observed hyetographs.

    Args:
        methode: 'woodward', 'hawkins', 'jain', 'maugnard', 'vanoost' or 'std'
    """
    intensites_array = np.asarray(intensite_pluie, dtype=np.float64)

    methode_map = {'woodward': 0, 'hawkins': 1, 'jain': 2, 'maugnard': 3, 'vanoost': 4, 'std': 5}
    if isinstance(methode, str):
        methode_idx = methode_map.get(methode.lower(), 0)
    elif isinstance(methode, (int, np.integer)):
        methode_idx = int(methode)
    else:
        methode_idx = 0

    methode_idx = max(0, min(5, methode_idx))

    debit, runoff = _methode_scs_pluie_real_numba(
        float(bv),
        float(hauteur_totale_pluie),
        float(temps_pluie_total),
        intensites_array,
        float(tv),
        float(cn),
        int(convolution_time_max),
        float(DT),
        int(type_val),
        int(methode_idx)
    )

    # Column-shaped output, for compatibility with earlier code
    return debit.reshape(-1, 1), runoff


# ============================================================
# Hidropixel hydrograph (distributed, pixel-based SCS) -- OBSERVED RAINFALL
# ============================================================

def compute_hidropixel_hydrograph(
    tt_map, cn_raster, ws_mask, cell_size,
    time_min, intensities, total_depth, dt_minutes=5,
    CONV_TIMESTEPS=1000, methode='woodward'
):
    """
    Compute the fully distributed Hidropixel hydrograph by convolving and
    superposing each pixel's unit hydrograph (Sect. 2.3.3-2.3.4).
    Observed-rainfall version, Numba-accelerated.
    """
    duration_min = time_min[-1] - time_min[0] if len(time_min) > 1 else len(intensities) * dt_minutes

    max_tt = np.nanmax(tt_map)
    time_step = int((duration_min + max_tt) / dt_minutes) + CONV_TIMESTEPS

    hydro = np.zeros((time_step, 1), dtype=np.float64)

    # Valid pixels: inside the catchment, with a defined CN and travel time
    mask = (ws_mask == 1) & (~np.isnan(cn_raster)) & (~np.isnan(tt_map))
    if not np.any(mask):
        return hydro

    cell_area = cell_size ** 2
    intensities_array = np.asarray(intensities, dtype=np.float64)

    # Computational optimisation (Sect. 2.3.5): group pixels sharing the
    # same rounded (Tv, CN) pair, so the unit hydrograph is computed only
    # once per unique pair and then scaled by pixel count.
    pair_counts = Counter()
    for tv, cn in zip(tt_map[mask].ravel(), cn_raster[mask].ravel()):
        if np.isnan(tv) or np.isnan(cn) or tv < 0:
            continue
        pair_counts[(float(tv), float(cn))] += 1

    hydro_cache: Dict[Tuple[float, float], np.ndarray] = {}
    cache_hits = 0
    cache_misses = 0

    for (tv, cn), count in pair_counts.items():
        cache_key = (tv, cn)
        if cache_key in hydro_cache:
            uh = hydro_cache[cache_key]
            cache_hits += 1
        else:
            uh, _ = methode_SCS_pluie_real(
                bv=cell_area,
                hauteur_totale_pluie=total_depth,
                temps_pluie_total=duration_min,
                intensite_pluie=intensities_array,
                tv=tv,
                cn=cn,
                convolution_time_max=time_step,
                DT=dt_minutes,
                type_val=0,
                methode=methode
            )
            hydro_cache[cache_key] = uh
            cache_misses += 1

        hydro += uh[:time_step].reshape(-1, 1) * count

    cache_total = cache_hits + cache_misses
    if cache_total > 0:
        hit_rate = 100 * cache_hits / cache_total
        logger.debug(f"  Hidropixel cache: {cache_hits}/{cache_total} hits ({hit_rate:.1f}%)")

    logger.info("=== HIDROPIXEL (OBSERVED EVENT) DIAGNOSTICS ===")
    logger.info(f"Rainfall duration: {duration_min:.1f} min")
    logger.info(f"Max travel time: {max_tt:.1f} min")
    logger.info(f"DT: {dt_minutes} min")
    logger.info(f"Time steps: {time_step}")
    logger.info(f"Intensity series length: {len(intensities)}")
    logger.info(f"Peak discharge: {np.nanmax(hydro):.2f} l/s at {np.nanargmax(hydro) * dt_minutes:.1f} min")
    logger.info(f"Unique (Tv, CN) pairs: {len(pair_counts)} / {sum(pair_counts.values())} pixels")

    return hydro.ravel()


# ============================================================
# Lumped (basin-scale) SCS hydrograph -- OBSERVED RAINFALL
# ============================================================

@jit(nopython=True, cache=True)
def _methode_scs_lumped_numba(bv_total, hauteur_totale_pluie, temps_pluie_total, intensite_pluie,
                               tc_bassin, cn_mean, convolution_time_max, DT, methode_idx):
    """
    LUMPED variant: the whole catchment is treated as a single unit, using
    the catchment-scale Tc (not per-pixel Tv). No pixel-to-outlet lag is
    applied since the catchment is already modelled as a single entity.
    """
    cn = max(min(cn_mean, 100.0), 30.0)
    hauteur_de_pluie = max(hauteur_totale_pluie, 0.000001)
    p = hauteur_de_pluie

    s_02 = 25.4 * (1000.0 / cn - 10.0)
    lambd_ = 0.05

    if methode_idx == 0:  # woodward
        s = 0.8187 * s_02**1.15
    elif methode_idx == 1:  # hawkins
        s = 1.42 * s_02
    elif methode_idx == 2:  # jain
        lambd_ = 0.3
        s = s_02
    elif methode_idx == 3:  # Maugnard (2015), coupled with the classic CN (Appendix D, Eq. D2)
        lambd_ = -0.01527 - 0.04806 * p + 0.0007609 * p * cn
        # Bounded to avoid physically implausible (negative) lambda values,
        # see Panigrahi & Ramadas (2025) for the plausible range.
        lambd_ = max(0.001, min(lambd_, 0.3))
        s = s_02  # standard S derived from the classic (non-Van-Oost) CN
    elif methode_idx == 4:  # vanoost
        lambd_ = 0.3
        s = s_02
    elif methode_idx == 5:  # std
        lambd_ = 0.2
        s = s_02

    if methode_idx in (2, 4):  # jain, vanoost
        ia = lambd_ * s * (p / (p + s)) ** 1.5
    else:
        ia = lambd_ * s

    if p <= ia:
        return np.zeros(convolution_time_max, dtype=np.float64), 0.0

    r = ((p - ia) ** 2) / (p - ia + s)
    if np.isnan(r) or r <= 0:
        return np.zeros(convolution_time_max, dtype=np.float64), 0.0

    tu = DT
    nrow = min(int(temps_pluie_total / tu) + 1, len(intensite_pluie))

    debit_unitaire_col2 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col3 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col4 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col5 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col6 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col7 = np.zeros(nrow, dtype=np.float64)
    debit_unitaire_col8 = np.zeros(nrow, dtype=np.float64)

    for ro in range(nrow):
        intensite_mm_min = intensite_pluie[ro] / 60.0
        debit_unitaire_col2[ro] = intensite_mm_min * tu

        if ro > 0:
            debit_unitaire_col3[ro] = debit_unitaire_col3[ro - 1] + debit_unitaire_col2[ro]
        else:
            debit_unitaire_col3[ro] = debit_unitaire_col2[ro]

        debit_unitaire_col4[ro] = min(debit_unitaire_col3[ro], ia)
        d = s + debit_unitaire_col3[ro] - debit_unitaire_col4[ro]

        if d > 1e-10:
            debit_unitaire_col5[ro] = s * (debit_unitaire_col3[ro] - debit_unitaire_col4[ro]) / d
        else:
            debit_unitaire_col5[ro] = 0.0

        debit_unitaire_col6[ro] = debit_unitaire_col3[ro] - debit_unitaire_col4[ro] - debit_unitaire_col5[ro]

        if ro > 0:
            debit_unitaire_col7[ro] = debit_unitaire_col6[ro] - debit_unitaire_col6[ro - 1]
        else:
            debit_unitaire_col7[ro] = debit_unitaire_col6[ro]

    # LUMPED variant: use the catchment-scale Tc directly. Base time,
    # Tb = 2.67 * Tp (Eq. 16) -- see the equivalent, per-pixel computation
    # in _methode_scs_pluie_real_numba for the removed tm-threshold branch.
    runoff_duration = tu
    tm = runoff_duration / 2.0 + 0.6 * tc_bassin

    tc = tm * 8.0 / 3.0

    for ro in range(nrow):
        if tc > 0:
            debit_unitaire_col8[ro] = 2.0 * bv_total * debit_unitaire_col7[ro] / (tc * 60.0)

    temps_inter = int(tc / tu) if tc > 0 else 1
    if temps_inter <= 0:
        temps_inter = 1

    concol = nrow + 2
    convolution = np.zeros((convolution_time_max, concol), dtype=np.float64)

    for co in range(1, min(concol - 1, nrow + 1)):
        roqu = 0
        for ro in range(co, min(co + temps_inter, convolution_time_max)):
            time_diff = ro - co

            if time_diff * tu <= tm:
                if tm > 0:
                    convolution[ro, co] = debit_unitaire_col8[co - 1] / tm * tu * time_diff
                else:
                    convolution[ro, co] = debit_unitaire_col8[co - 1]
                roqu = ro
            else:
                if tc > tm:
                    convolution[ro, co] = debit_unitaire_col8[co - 1] / (tc - tm) * (tc - tm - tu * (ro - roqu))

    for ro in range(convolution_time_max):
        sum_val = 0.0
        for co in range(1, concol - 1):
            sum_val += convolution[ro, co]
        convolution[ro, concol - 1] = sum_val

    # No pixel-to-outlet lag for the lumped approach
    debit = np.zeros(convolution_time_max, dtype=np.float64)
    for i in range(convolution_time_max):
        debit[i] = convolution[i, concol - 1]

    runoff = r * bv_total / 1000.0

    return debit, runoff


def methode_SCS_lumped(bv_total, hauteur_totale_pluie, temps_pluie_total, intensite_pluie,
                        tc_bassin, cn_mean, convolution_time_max, DT, methode='woodward'):
    """Lumped (whole-catchment) variant."""
    methode_map = {'woodward': 0, 'hawkins': 1, 'jain': 2, 'maugnard': 3, 'vanoost': 4, 'std': 5}
    methode_idx = methode_map.get(methode.lower(), 0)

    debit, runoff = _methode_scs_lumped_numba(
        float(bv_total), float(hauteur_totale_pluie), float(temps_pluie_total),
        np.asarray(intensite_pluie, dtype=np.float64),
        float(tc_bassin), float(cn_mean), int(convolution_time_max), float(DT), int(methode_idx)
    )

    return debit.reshape(-1, 1), runoff


# ============================================================
# Lumped SCS / SWRRB hydrographs -- OBSERVED RAINFALL
# ============================================================

def compute_lumped_scs_hydrograph(
    tt_map, cn_raster, ws_mask, cell_size,
    time_rain_max, intensite_rain, total_depth, tc_upstream=None, dt_minutes=5,
    CONV_TIMESTEPS=1000, methode='woodward', type_val=1
):
    """
    Compute the lumped SCS hydrograph for the whole catchment
    (observed-rainfall version, Numba-accelerated).

    Args:
        tc_upstream: reference Tc at the upstream point of the longest
            flow path (min, see get_upstream_point / Sect. 2.5.3). If
            None, the run is aborted (no fallback to max(tt_map)).
        type_val: kept for API symmetry; unused here (the lumped hydrograph
            never applies a pixel-to-outlet lag, see
            _methode_scs_lumped_numba).
    """
    valid_mask = (ws_mask == 1) & (~np.isnan(cn_raster)) & (~np.isnan(tt_map))

    cn_mean = np.nanmean(cn_raster[valid_mask])
    basin_area = np.sum(valid_mask) * cell_size ** 2

    if not np.isfinite(cn_mean) or cn_mean <= 0 or cn_mean > 100:
        logger.error(f"Invalid mean CN: {cn_mean} (must be between 0 and 100)")
        return np.zeros(CONV_TIMESTEPS)

    if not np.isfinite(basin_area) or basin_area <= 0:
        logger.error(f"Invalid catchment area: {basin_area} m^2")
        return np.zeros(CONV_TIMESTEPS)

    if not np.isfinite(total_depth) or total_depth <= 0:
        logger.error(f"Invalid total rainfall depth: {total_depth} mm")
        return np.zeros(CONV_TIMESTEPS)

    if not np.isfinite(time_rain_max) or time_rain_max <= 0:
        logger.error(f"Invalid rainfall duration: {time_rain_max} min")
        return np.zeros(CONV_TIMESTEPS)

    if tc_upstream is not None:
        tc_min = float(tc_upstream)
        logger.info(f"Tc used (upstream point): {tc_min:.2f} min")
    else:
        logger.error("Missing upstream Tc")
        return np.zeros(CONV_TIMESTEPS)

    if not np.isfinite(tc_min) or tc_min <= 0:
        logger.error(f"Invalid Tc: {tc_min} min")
        return np.zeros(CONV_TIMESTEPS)

    logger.debug(f"Lumped SCS parameters: CN={cn_mean:.1f}, Tc={tc_min:.1f} min, "
                 f"Area={basin_area/1e6:.2f} km2, P={total_depth:.1f} mm")

    uh, _ = methode_SCS_lumped(
        bv_total=basin_area,
        hauteur_totale_pluie=total_depth,
        temps_pluie_total=time_rain_max,
        intensite_pluie=intensite_rain,
        tc_bassin=tc_min,
        cn_mean=cn_mean,
        convolution_time_max=CONV_TIMESTEPS,
        DT=dt_minutes,
        methode=methode
    )

    uh_max = np.nanmax(uh) if len(uh) > 0 else 0
    if not np.isfinite(uh_max) or uh_max > 1e6:  # sanity threshold: > 1e6 l/s is implausible
        logger.warning(f"Implausible lumped-SCS hydrograph: Qp={uh_max:.2e} l/s "
                        f"(CN={cn_mean:.1f}, Tc={tc_min:.1f} min)")

    return uh.ravel()


def compute_lumped_swrrb_hydrograph(
    tt_map, cn_raster, ws_mask, cell_size,
    time_rain_max, intensite_rain, total_depth, tc_upstream=None, dt_minutes=5,
    CONV_TIMESTEPS=1000, methode='woodward', type_val=1
):
    """
    Compute the lumped SWRRB hydrograph for the whole catchment
    (observed-rainfall version, Numba-accelerated).

    Args:
        tc_upstream: reference Tc at the upstream point of the longest
            flow path (min). If None, the run is aborted.
        type_val: kept for API symmetry; unused (see
            compute_lumped_scs_hydrograph).
    """
    valid_mask = (ws_mask == 1) & (~np.isnan(tt_map)) & (~np.isnan(cn_raster))

    if tc_upstream is not None:
        tc_min = float(tc_upstream)
        logger.info(f"Tc used (upstream point): {tc_min:.2f} min")
    else:
        logger.error("Missing upstream Tc")
        return np.zeros(CONV_TIMESTEPS)

    if not np.isfinite(tc_min) or tc_min <= 0:
        logger.error(f"Invalid Tc: {tc_min} min")
        return np.zeros(CONV_TIMESTEPS)

    cn_mean = np.nanmean(cn_raster[valid_mask])

    if not np.isfinite(cn_mean) or cn_mean <= 0 or cn_mean > 100:
        logger.error(f"Invalid mean CN: {cn_mean}")
        return np.zeros(CONV_TIMESTEPS)

    basin_area = np.sum(valid_mask) * (cell_size ** 2)

    if not np.isfinite(basin_area) or basin_area <= 0:
        logger.error(f"Invalid catchment area: {basin_area} m^2")
        return np.zeros(CONV_TIMESTEPS)

    if not np.isfinite(total_depth) or total_depth <= 0:
        logger.error(f"Invalid total rainfall depth: {total_depth} mm")
        return np.zeros(CONV_TIMESTEPS)

    if not np.isfinite(time_rain_max) or time_rain_max <= 0:
        logger.error(f"Invalid rainfall duration: {time_rain_max} min")
        return np.zeros(CONV_TIMESTEPS)

    logger.debug(f"Lumped SWRRB parameters: CN={cn_mean:.1f}, Tc={tc_min:.1f} min, "
                 f"Area={basin_area/1e6:.2f} km2, P={total_depth:.1f} mm")

    # NOTE: the SWRRB *travel-time computation* differs from SCS (see
    # fonctions_1.calculate_travel_time_swrrb), but the lumped hydrograph
    # itself is generated with the same methode_SCS_lumped routine, using
    # the SWRRB-derived Tc as input. This matches the manuscript's
    # description (Sect. 3.2.2): only the routing/travel-time estimation
    # differs between the two methods, not the unit-hydrograph shape.
    uh, _ = methode_SCS_lumped(
        bv_total=basin_area,
        hauteur_totale_pluie=total_depth,
        temps_pluie_total=time_rain_max,
        intensite_pluie=intensite_rain,
        tc_bassin=tc_min,
        cn_mean=cn_mean,
        convolution_time_max=CONV_TIMESTEPS,
        DT=dt_minutes,
        methode=methode
    )

    uh_max = np.nanmax(uh) if len(uh) > 0 else 0
    if not np.isfinite(uh_max) or uh_max > 1e6:
        logger.warning(f"Implausible lumped-SWRRB hydrograph: Qp={uh_max:.2e} l/s "
                        f"(CN={cn_mean:.1f}, Tc={tc_min:.1f} min)")

    return uh.ravel()
