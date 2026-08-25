# Copyright (c) 2026 Herpoel et al.
# This file is licensed under the MIT license (https://opensource.org/license/MIT).

"""
fonctions_3.py -- Optimised (Numba-parallel) spatial-distribution engine
for DESIGN-STORM applications (Sect. 2.4.1, 3.3.2 of the manuscript:
25- and 100-year double-triangle synthetic storms).

STATUS: staged, not yet wired into a runnable script in this deposit.

This module is a trimmed extract of the author's larger, Wallonia-wide
production codebase (which processes thousands of catchments across many
map tiles, keyed by Belgian municipality codes -- "niscode"). Only the
generic, catchment-agnostic computational core was kept here; everything
tile-/niscode-/AWAC-climate-scenario-specific was left out as it does not
apply to this deposit's single-catchment (Chastre) scope.

To become runnable, this module additionally needs `idf_utils.py`
(not included in this deposit), which supplies:
  - RETURN_PERIODS_IDF, DUREE_LIST_MIN_IDF: standard return-period (years)
    and duration (min) classes for the IDF curves;
  - open_file_idf / resolve_idf_context: reads the site's Montana
    coefficients and IDF table and derives, for a given return period and
    duration, the double-triangle hyetograph parameters used below
    (i1 = peak intensity, i2 = base intensity, h_pluie = total depth) and
    the reference P24 (24-h, 2-year depth, Eq. 7);
  - pluie_de_projet_double_triangle: builds the France-derived
    double-triangle design hyetograph itself (Chocat et al., 1981,
    Sect. 2.4.1) from those parameters.

Once `idf_utils.py` is available, a `4_distributed_design_storm.py`
script analogous to `3_distributed_real_event.py` can be written: it
would call 1_preparation_inputs.py-style raster loading, derive
(i1, i2, h_pluie, duree_idx) via idf_utils.resolve_idf_context for the
25- or 100-year storms, adjust the reference travel-time map for the
extreme event via adjust_travel_time_meyersohn() (Eq. 14 of the
manuscript, Meyersohn 2016), and call hidropixel_propagation() below to
produce the distributed Qp/Tp rasters (Fig. 11-12).

Contents
--------
- round_travel_time_map      : round travel times to the nearest minute (Sect. 2.3.5)
- adjust_travel_time_meyersohn: extreme-event travel-time scaling (Eq. 14, Meyersohn 2016)
- methode_SCS / _methode_scs_numba : per-pixel SCS-CN unit hydrograph for a
                                       double-triangle design hyetograph
- build_upstream_csr          : vectorised CSR upstream-flow graph builder
- hidropixel_propagation      : Numba-parallel distributed Qp/Tp engine
  (this is the implementation behind the "~2 minutes per storm,
  ~8,700 temporary outlets" benchmark of Sect. 2.3.5 / Appendix B --
  NOT the pure-Python version in 3_distributed_real_event.py, which is
  for observed time-series rainfall and processes one catchment/event at
  a time)
"""

import logging

import numpy as np
from numba import njit, prange, get_num_threads, get_thread_id

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Configuration: caching / discretisation bins for the parallel engine
# ------------------------------------------------------------------
UH_CLIP_MAX = 1e6  # sanity clip on individual unit-hydrograph ordinates (l/s)
UH_CLIP_MIN = 0

_TT_STEP_MIN = 1                              # travel-time discretisation step (min)
_TT_MAX_MIN = 12 * 60                          # max travel time considered (12 h)
_TT_BINS = (_TT_MAX_MIN // _TT_STEP_MIN) + 1   # number of travel-time bins
_CN_BINS = 71                                  # number of CN bins (30-100 inclusive)


# ============================================================
# Travel-time rounding and extreme-event adjustment (Sect. 2.3.2c, 2.3.5)
# ============================================================

def round_travel_time_map(tt_map, ws_mask=None, tv_min=None):
    """
    Round travel times to the nearest integer minute.

    Standardised on round-to-nearest (round()), matching
    fonctions_1.calculate_travel_time_scs / calculate_travel_time_swrrb.
    (An earlier extracted version of this function used np.ceil(),
    matching the manuscript's Sect. 2.3.5 wording literally; reconciled
    in favour of round() for consistency across the whole pipeline.)

    The tv_min floor (previously defaulted to 5.0) has been removed: its
    provenance could not be confidently traced to a specific source
    (checked against Lima et al. 2024, NRCS-NEH630/TR-55, and the likely
    Costa et al. 2019 -> Veeck et al. 2020 -> Grimaldi et al. lineage --
    Grimaldi et al. impose a *velocity* bound of 0.02-2.0 m/s instead,
    already implemented via v_sheet_min/max etc.), and it was found to
    distort the reference point of the spatial-distribution algorithm by
    forcing the outlet pixel's own travel time (0 by construction) up to
    the floor value. tv_min is kept as an optional parameter (None by
    default = no floor) in case a future analysis needs to reinstate one
    with a properly sourced value.
    """
    tt_out = np.asarray(tt_map, dtype=np.float32).copy()

    if ws_mask is None:
        valid = np.isfinite(tt_out)
    else:
        valid = (ws_mask == 1) & np.isfinite(tt_out)

    if np.any(valid):
        tt_round = np.round(tt_out[valid])
        if tv_min is not None:
            tt_round = np.maximum(tt_round, float(tv_min))
        tt_out[valid] = tt_round.astype(np.float32)

    return tt_out


def adjust_travel_time_meyersohn(tt_reference_map, flow_map, e_event, e_ref,
                                  m_sheet=-0.4, m_channel=-0.3):
    """
    Kinematic-wave scaling of the reference travel-time map for extreme
    events (Eq. 14 of the manuscript, Meyersohn 2016):

        Tv = Tv_ref * (E / E_ref)^m

    Exponent m = -0.4 for sheet flow (flow_map == 1), m = -0.3 for all
    other flow-regime classes (2-6: shallow, transitional-channel and
    mapped channel), matching Sect. 2.3.2c.

    Args:
        tt_reference_map: reference travel-time raster (2-year event)
        flow_map: flow-regime raster (fonctions_1.define_sheet_channel)
        e_event, e_ref: effective rainfall intensity of the extreme event
            and of the reference event, respectively (see
            compute_effective_intensity_scs for one way to derive these)

    Returns:
        (adjusted travel-time raster, intensity ratio E/E_ref)
    """
    tt_out = np.asarray(tt_reference_map, dtype=np.float32).copy()
    valid = np.isfinite(tt_out) & np.isfinite(flow_map)
    if not np.any(valid):
        return tt_out, 1.0

    er_safe = max(float(e_ref), 1e-12)
    ratio = max(float(e_event) / er_safe, 1e-12)

    sheet_mask = valid & (flow_map == 1.0)
    channel_mask = valid & (flow_map >= 2.0)

    if np.any(sheet_mask):
        tt_out[sheet_mask] = tt_out[sheet_mask] * (ratio ** float(m_sheet))
    if np.any(channel_mask):
        tt_out[channel_mask] = tt_out[channel_mask] * (ratio ** float(m_channel))

    return tt_out.astype(np.float32), ratio


def compute_effective_intensity_scs(cn_raster, ws_mask, pluie_totale_mm, duree_pluie_min):
    """
    Basin-mean effective rainfall intensity E (mm/min), via the SCS-CN
    method (Jain formulation): E = mean(SCS excess rainfall) / duration.
    Used to compute the E/E_ref ratio for adjust_travel_time_meyersohn.
    """
    valid = (ws_mask == 1) & np.isfinite(cn_raster)
    if not np.any(valid):
        return 0.0

    p = max(float(pluie_totale_mm), 1e-6)
    d = max(float(duree_pluie_min), 1e-6)

    cn = np.clip(cn_raster[valid].astype(np.float64), 30.0, 100.0)
    s_02 = 25.4 * (1000.0 / cn - 10.0)
    ia = s_02 * 0.3 * (p / (p + s_02)) ** 1.5

    runoff = np.zeros_like(cn, dtype=np.float64)
    mask_runoff = p > ia
    runoff[mask_runoff] = ((p - ia[mask_runoff]) ** 2) / (p - ia[mask_runoff] + s_02[mask_runoff])
    runoff = np.where(np.isfinite(runoff) & (runoff > 0.0), runoff, 0.0)

    r_mean = float(np.mean(runoff))
    return r_mean / d


# ============================================================
# SCS-CN unit hydrograph for a double-triangle design hyetograph
# (Sect. 2.4.1, Chocat et al. 1981)
# ============================================================

@njit(cache=True)
def _methode_scs_numba(bv, tv, cn, intensite_1, intensite_2, hauteur_de_pluie,
                        duree_idx, convolution_temps_max):
    """
    Numba-JIT unit hydrograph for a single pixel under a synthetic
    double-triangle design storm. Uses the Jain initial-abstraction
    formulation only (lambda=0.3, Eq. 6), matching the adopted method of
    Sect. 3.1/3.3 -- there is no CN-method selector here, unlike the
    observed-event equivalent in fonctions_2._methode_scs_pluie_real_numba
    which supports all six formulations.

    Args:
        bv: cell area (m^2)
        tv: pixel-to-outlet (or pixel-to-target, for the distributed
            application) travel time (min)
        cn: Curve Number (clamped to [30, 100])
        intensite_1: peak intensity of the double-triangle hyetograph (mm/h)
        intensite_2: base intensity of the double-triangle hyetograph (mm/h)
        hauteur_de_pluie: total design-storm rainfall depth (mm)
        duree_idx: index into the standard duration classes (below)
        convolution_temps_max: convolution length (time steps of 0.5 min)

    Returns:
        debit: discharge time series (l/s, see the mm*m2=litres note in
            fonctions_2._methode_scs_pluie_real_numba for the underlying
            unit trick)
        runoff: total runoff volume (m^3)
    """
    # Standard IDF duration classes (min): 10 min to 30 days
    duree_range = np.array([10, 20, 30, 60, 120, 180, 360, 720, 1440, 2880,
                             4320, 5760, 7200, 10080, 14400, 21600, 28800, 36000, 43200],
                            dtype=np.float32)

    hauteur_de_pluie = max(hauteur_de_pluie, 0.01)
    cn = max(min(cn, 100.0), 30.0)

    # Jain initial abstraction (Eq. 6): lambda=0.3, alpha=1.5
    lambd_ = 0.3
    s_02 = 25.4 * (1000.0 / cn - 10.0)
    p = hauteur_de_pluie
    ia = s_02 * lambd_ * (p / (p + s_02)) ** 1.5

    if p <= ia:  # no runoff
        return np.zeros(convolution_temps_max, dtype=np.float32), 0.0

    r = (p - ia) ** 2 / (p - ia + s_02)
    if r < 0 or not np.isfinite(r):
        return np.zeros(convolution_temps_max, dtype=np.float32), 0.0

    # Double-triangle hyetograph geometry (Sect. 2.4.1): the storm has
    # total duration t3, with the peak occupying the central 1/10th of
    # the duration (t1), symmetrically flanked by base-intensity rises
    # and falls (t2 = (t3-t1)/2 each side).
    duree_de_pluie = duree_range[duree_idx]
    tu = 0.5  # design-storm time step (min) -- finer than the 5/10 min
              # step used for observed events, to resolve the short,
              # intense synthetic peak
    nrow = int(duree_de_pluie / tu + 1)

    t3 = duree_de_pluie
    t1 = t3 / 10.0
    t2 = (t3 - t1) / 2.0

    intensity_diff = (intensite_1 - intensite_2) / t1 if t1 != 0 else 0.0

    intensite = np.zeros(nrow, dtype=np.float32)
    pluie_incr = np.zeros(nrow, dtype=np.float32)
    pluie_cumul = np.zeros(nrow, dtype=np.float32)
    abs_init = np.zeros(nrow, dtype=np.float32)
    infiltr = np.zeros(nrow, dtype=np.float32)
    ruissel_cumul = np.zeros(nrow, dtype=np.float32)
    ruissel_incr = np.zeros(nrow, dtype=np.float32)
    debit_unit = np.zeros(nrow, dtype=np.float32)

    rot2 = rot3 = rot4 = 0

    for ro in range(nrow):
        time_step = ro * tu

        # Double-triangle intensity profile
        if time_step <= t2:
            intensite[ro] = intensite_2 / t2 * time_step / 60.0 if t2 != 0 else 0.0
            rot2 = ro
        elif time_step <= t2 + t1 / 2.0:
            intensite[ro] = intensite[rot2] + intensity_diff * (ro - rot2) * tu * 2.0 / 60.0
            rot3 = ro
        elif time_step <= t2 + t1:
            intensite[ro] = intensite[rot3] - intensity_diff * (ro - rot3) * tu * 2.0 / 60.0
            rot4 = ro
        else:
            intensite[ro] = intensite[rot2] - intensite_2 / t2 * (ro - rot4) * tu / 60.0 if t2 != 0 else 0.0

        pluie_incr[ro] = intensite[ro] * tu
        pluie_cumul[ro] = pluie_cumul[ro - 1] + pluie_incr[ro] if ro > 0 else pluie_incr[ro]
        abs_init[ro] = min(pluie_cumul[ro], ia)

        denom = s_02 + pluie_cumul[ro] - abs_init[ro]
        if denom > 1e-10:
            infiltr[ro] = s_02 * (pluie_cumul[ro] - abs_init[ro]) / denom
        else:
            infiltr[ro] = 0.0

        ruissel_cumul[ro] = pluie_cumul[ro] - abs_init[ro] - infiltr[ro]
        ruissel_incr[ro] = ruissel_cumul[ro] - (ruissel_cumul[ro - 1] if ro > 0 else 0.0)

    # TUH+ timing (Eqs. 15-16). Tb = 2.67*Tp unconditionally, matching
    # Eq. 16 of the manuscript and Eq. 14 of Lima et al. (2024) -- see the
    # equivalent fix and rationale in
    # fonctions_2._methode_scs_pluie_real_numba.
    #
    # This branch used to be unreachable here too (when a 5-minute travel
    # -time floor was in force, tp >= 0.6*5 = 3 min > 0.375). Now that the
    # floor has been removed (see fonctions_1.calculate_travel_time_scs),
    # and given this design-storm engine's much finer time step
    # (tu = 0.5 min vs. 5-10 min for observed events), tp CAN legitimately
    # fall below 0.375 min for pixels very close to a target/outlet
    # (tv -> 0, runoff_duration = tu = 0.5 -> tp = 0.25 min). The
    # conditional branch (tb = tp*3) that used to sit here for these
    # cases has therefore been removed for the same reason as in the
    # observed-event pipeline: it is not part of the manuscript's Eq. 16.
    runoff_duration = np.count_nonzero(ruissel_cumul > 0) * tu
    tp = runoff_duration / 2.0 + 0.6 * tv

    if not np.isfinite(tp) or tp <= 0:
        return np.zeros(convolution_temps_max, dtype=np.float32), 0.0

    tb = tp * 8.0 / 3.0

    for ro in range(nrow):
        if tb > 0:
            debit_unit[ro] = 2.0 * bv * ruissel_incr[ro] / (tb * 60.0)
        else:
            debit_unit[ro] = 2.0 * bv * ruissel_incr[ro] / 60.0

    # Convolution
    temps_inter = int(tb / tu) if tb > 0 else 1
    convolution_sum = np.zeros(convolution_temps_max, dtype=np.float32)

    for co in range(nrow):
        for ro in range(co, min(co + temps_inter, convolution_temps_max)):
            time_diff = ro - co
            if tp > 0:
                if time_diff * tu <= tp:
                    contrib = debit_unit[co] / tp * tu * time_diff
                else:
                    if tb > tp:
                        contrib = debit_unit[co] / (tb - tp) * (tb - tp - tu * (time_diff - int(tp / tu)))
                    else:
                        contrib = 0.0
            else:
                contrib = debit_unit[co]

            convolution_sum[ro] += contrib

    # Pixel-to-target lag
    debit_final = np.zeros(convolution_temps_max, dtype=np.float32)
    start_time = int(tv / tu)

    for i in range(start_time, convolution_temps_max):
        if i - start_time < len(convolution_sum):
            debit_final[i] = convolution_sum[i - start_time]

    runoff_volume_m3 = r * bv / 1000.0  # mm * m^2 = litres -> /1000 = m^3

    return debit_final, runoff_volume_m3


def methode_SCS(bv, tv, cn, intensite_1, intensite_2, hauteur_de_pluie,
                 duree, convolution_temps_max):
    """Python wrapper around the Numba JIT core, for design storms."""
    debit, volume = _methode_scs_numba(
        float(bv), float(tv), float(cn),
        float(intensite_1), float(intensite_2), float(hauteur_de_pluie),
        int(duree), int(convolution_temps_max)
    )
    return debit.reshape(-1, 1), volume


# ============================================================
# CSR upstream-flow graph + Numba-parallel distributed propagation
# (the optimised engine behind the Appendix B / Sect. 2.3.5 benchmark)
# ============================================================

def build_upstream_csr(fdir: np.ndarray, mask: np.ndarray):
    """
    Build the upstream D8 flow graph in CSR (Compressed Sparse Row)
    format, fully vectorised with NumPy (O(N), no Python-level looping
    over pixels).

    Returns:
        (csr_data, csr_ptr): csr_data[csr_ptr[i]:csr_ptr[i+1]] gives the
        flat pixel indices immediately upstream of flat pixel i.
    """
    nrows, ncols = fdir.shape
    n_pixels = nrows * ncols

    # D8 upstream-neighbour offsets and the flow-direction code that
    # neighbour must carry to be flowing into the current pixel.
    D8 = [
        (0, -1, 2), (-1, -1, 4), (-1, 0, 8), (-1, 1, 16),
        (0, 1, 32), (1, 1, 64), (1, 0, 128), (1, -1, 1),
    ]

    mask_flat = np.asarray(mask, dtype=bool).ravel()
    fdir_flat = np.asarray(fdir, dtype=np.int32).ravel()

    in_mask_idx = np.where(mask_flat)[0]
    rows_m = in_mask_idx // ncols
    cols_m = in_mask_idx % ncols

    all_down = []
    all_up = []

    for dr, dc, code in D8:
        nr = rows_m + dr
        nc = cols_m + dc
        valid = (nr >= 0) & (nr < nrows) & (nc >= 0) & (nc < ncols)
        nr, nc = nr[valid], nc[valid]
        down_r = rows_m[valid]
        down_c = cols_m[valid]

        nbr_flat = nr * ncols + nc
        in_m = mask_flat[nbr_flat]
        has_code = (fdir_flat[nbr_flat] == code)
        sel = in_m & has_code

        all_down.append((down_r[sel] * ncols + down_c[sel]).astype(np.int32))
        all_up.append(nbr_flat[sel].astype(np.int32))

    if all_down:
        down_arr = np.concatenate(all_down)
        up_arr = np.concatenate(all_up)
    else:
        down_arr = np.empty(0, dtype=np.int32)
        up_arr = np.empty(0, dtype=np.int32)

    order = np.argsort(down_arr, kind='stable')
    down_arr = down_arr[order]
    up_arr = up_arr[order]

    counts = np.bincount(down_arr, minlength=n_pixels).astype(np.int32)
    csr_ptr = np.zeros(n_pixels + 1, dtype=np.int32)
    csr_ptr[1:] = np.cumsum(counts)

    return np.ascontiguousarray(up_arr), np.ascontiguousarray(csr_ptr)


@njit(parallel=True, cache=False)
def _propagation_prange(
    target_flat_arr, tt_flat, cn_flat, csr_data, csr_ptr, n_pixels,
    cell_size_sq, i1, i2, h_pluie, duree_idx, time_step,
    tt_step_min, tt_bins, cn_bins,
):
    """
    Parallel (numba.prange) distributed Qp/Tp computation: for every
    target pixel (treated as a temporary outlet, Sect. 2.4.2), walks the
    CSR upstream graph, bins contributing pixels by (rounded travel-time
    shift, rounded CN) to avoid redundant unit-hydrograph evaluations
    (Sect. 2.3.5 grouping optimisation), and returns the peak discharge
    and time-to-peak at every target.

    Thread-local scratch arrays (visited/stack/counts/hydro) avoid
    allocating per-target-pixel, and avoid cross-thread races.
    """
    n_targets = len(target_flat_arr)
    qp_out = np.full(n_targets, np.nan, dtype=np.float32)
    tp_out = np.full(n_targets, np.nan, dtype=np.float32)
    n_thr = get_num_threads()

    visited_tls = np.zeros((n_thr, n_pixels), dtype=np.bool_)
    vis_idx_tls = np.empty((n_thr, n_pixels), dtype=np.int32)
    stack_tls = np.empty((n_thr, n_pixels), dtype=np.int32)
    counts_tls = np.zeros((n_thr, tt_bins, cn_bins), dtype=np.int32)
    hydro_tls = np.zeros((n_thr, time_step), dtype=np.float32)

    for i in prange(n_targets):
        tid = get_thread_id()
        t_flat = target_flat_arr[i]
        tt_ref = tt_flat[t_flat]

        if tt_ref != tt_ref:  # NaN check
            continue

        visited = visited_tls[tid]
        vis_idx = vis_idx_tls[tid]
        stack = stack_tls[tid]
        counts = counts_tls[tid]
        hydro = hydro_tls[tid]

        for t in range(time_step):
            hydro[t] = 0.0
        for tt_b in range(tt_bins):
            for cn_b in range(cn_bins):
                counts[tt_b, cn_b] = 0

        stack[0] = t_flat
        visited[t_flat] = True
        vis_idx[0] = t_flat
        n_vis = 1
        head = 0
        tail = 1

        has_signal = False
        while head < tail:
            curr = stack[head]
            head += 1
            for j in range(csr_ptr[curr], csr_ptr[curr + 1]):
                nbr = csr_data[j]
                if visited[nbr]:
                    continue
                visited[nbr] = True
                vis_idx[n_vis] = nbr
                n_vis += 1
                stack[tail] = nbr
                tail += 1

                tt_u = tt_flat[nbr]
                cn_u = cn_flat[nbr]
                if tt_u != tt_u or cn_u != cn_u:
                    continue
                dt = tt_u - tt_ref
                if dt < 0.0:
                    continue

                tt_bin = int(round(dt / tt_step_min))
                cn_int = int(round(cn_u))
                cn_bin = cn_int - 30
                if 0 <= tt_bin < tt_bins and 0 <= cn_bin < cn_bins:
                    counts[tt_bin, cn_bin] += 1
                    has_signal = True

        if not has_signal:
            for k in range(n_vis):
                visited[vis_idx[k]] = False
            continue

        for tt_bin in range(tt_bins):
            for cn_bin in range(cn_bins):
                cnt = counts[tt_bin, cn_bin]
                if cnt == 0:
                    continue

                tt_val = float(tt_bin * tt_step_min)
                cn_val = float(cn_bin + 30)

                uh, _ = _methode_scs_numba(
                    cell_size_sq, tt_val, cn_val, i1, i2, h_pluie, duree_idx, time_step,
                )

                for t in range(time_step):
                    v = uh[t]
                    if v > UH_CLIP_MAX:
                        v = UH_CLIP_MAX
                    hydro[t] += v * cnt

        for k in range(n_vis):
            visited[vis_idx[k]] = False

        qp_val = 0.0
        tp_idx = 0
        for t in range(time_step):
            if hydro[t] > qp_val:
                qp_val = hydro[t]
                tp_idx = t

        qp_out[i] = qp_val
        tp_out[i] = float(tp_idx) * 0.5  # 0.5 min = the design-storm time step (tu)

    return qp_out, tp_out


def _compute_outlet_hydrograph(
    outlet_r, outlet_c, csr_data, csr_ptr, tt_flat, cn_flat,
    nrows, ncols, cell_sq, i1, i2, h_pluie, duree_idx, time_step,
):
    """
    Compute the full hydrograph at the true catchment outlet, via a
    plain (non-parallel) BFS over the CSR graph. Unlike
    _propagation_prange, this does not bin/group upstream pixels before
    evaluating the unit hydrograph -- it is called once per outlet
    (not once per target pixel), so the extra grouping overhead was not
    judged necessary in the source implementation.
    """
    outlet_flat = outlet_r * ncols + outlet_c
    tt_ref = float(tt_flat[outlet_flat])
    n_pixels = nrows * ncols

    visited = np.zeros(n_pixels, dtype=bool)
    stack = [outlet_flat]
    visited[outlet_flat] = True

    hydro = np.zeros(time_step, dtype=np.float64)
    n_upstream = 0

    while stack:
        curr = stack.pop()
        for j in range(csr_ptr[curr], csr_ptr[curr + 1]):
            nbr = int(csr_data[j])
            if visited[nbr]:
                continue
            visited[nbr] = True
            stack.append(nbr)

            tt_u = float(tt_flat[nbr])
            cn_u = float(cn_flat[nbr])

            if np.isnan(tt_u) or np.isnan(cn_u):
                continue

            dt = tt_u - tt_ref
            if dt < 0:
                continue

            tt_v = int(_TT_STEP_MIN * round(dt / float(_TT_STEP_MIN)))
            if tt_v > _TT_MAX_MIN:
                continue
            cn_v = int(round(cn_u))
            cn_v = max(30, min(cn_v, 100))

            try:
                uh, _ = _methode_scs_numba(
                    cell_sq, float(tt_v), float(cn_v), i1, i2, h_pluie, duree_idx, time_step,
                )
                hydro += np.asarray(uh, dtype=np.float64)
                n_upstream += 1
            except Exception:
                continue

    if n_upstream == 0:
        return None

    return hydro


def hidropixel_propagation(
    fdir, facc, tt_map, cn_raster, ws_mask,
    seuil_pixels, cell_size, i1, i2, h_pluie, duree_idx, time_step
):
    """
    Dispatcher: builds the CSR upstream graph, selects target pixels
    (contributing area >= seuil_pixels, i.e. the 0.5 ha flow-accumulation
    threshold of Sect. 2.4.2), runs the parallel propagation, and
    reconstructs the Qp/Tp rasters plus the full outlet hydrograph.

    Args:
        fdir, facc: D8 flow-direction and flow-accumulation rasters
        tt_map: (Meyersohn-adjusted, if applicable) travel-time raster
        cn_raster: Curve Number raster
        ws_mask: catchment mask (1 = inside)
        seuil_pixels: minimum contributing area (pixels) for a pixel to
            be treated as a concentrated-flow-path target
        cell_size: pixel size (m)
        i1, i2, h_pluie, duree_idx: double-triangle design-storm
            parameters, from idf_utils.resolve_idf_context

    Returns:
        (qp_map, tp_map, outlet_hydrograph, (outlet_row, outlet_col))
    """
    import time as _time

    nrows, ncols = fdir.shape
    n_pixels = nrows * ncols
    mask_b = (ws_mask == 1)

    t0 = _time.time()
    csr_data, csr_ptr = build_upstream_csr(fdir.astype(np.int32), mask_b)
    logger.info(f"  CSR graph: {len(csr_data):,} arcs in {_time.time()-t0:.2f}s")

    target_mask = mask_b & (facc >= seuil_pixels)
    target_coords = np.argwhere(target_mask)
    target_flat = (target_coords[:, 0] * ncols + target_coords[:, 1]).astype(np.int32)

    if len(target_flat) == 0:
        empty = np.full((nrows, ncols), np.nan, dtype=np.float32)
        return empty.copy(), empty.copy(), None, None

    masked_facc = np.where(mask_b, facc, -np.inf)
    outlet_r, outlet_c = np.unravel_index(np.argmax(masked_facc), facc.shape)
    outlet_flat = int(outlet_r * ncols + outlet_c)

    if outlet_flat not in set(target_flat.tolist()):
        target_flat = np.append(target_flat, outlet_flat).astype(np.int32)
        target_coords = np.vstack([target_coords, [outlet_r, outlet_c]])

    tt_flat = np.ascontiguousarray(tt_map.ravel().astype(np.float32))
    cn_flat = np.ascontiguousarray(cn_raster.ravel().astype(np.float32))

    t0 = _time.time()
    qp_flat, tp_flat = _propagation_prange(
        target_flat, tt_flat, cn_flat, csr_data, csr_ptr, n_pixels,
        float(cell_size ** 2), float(i1), float(i2), float(h_pluie),
        int(duree_idx), int(time_step),
        float(_TT_STEP_MIN), _TT_BINS, _CN_BINS,
    )
    logger.info(f"  Parallel propagation done in {_time.time() - t0:.1f}s")

    qp_map = np.full((nrows, ncols), np.nan, dtype=np.float32)
    tp_map = np.full((nrows, ncols), np.nan, dtype=np.float32)

    for k, (r, c) in enumerate(target_coords):
        qp_map[r, c] = qp_flat[k]
        tp_map[r, c] = tp_flat[k]

    outlet_hydro = _compute_outlet_hydrograph(
        outlet_r, outlet_c, csr_data, csr_ptr, tt_flat, cn_flat,
        nrows, ncols, float(cell_size ** 2), float(i1), float(i2), float(h_pluie),
        int(duree_idx), int(time_step),
    )

    return qp_map, tp_map, outlet_hydro, (int(outlet_r), int(outlet_c))
