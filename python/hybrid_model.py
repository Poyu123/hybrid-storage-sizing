"""Reduced-order energy-flow model for the hybrid wind-battery-supercapacitor system.

The model is a 1 s discrete-time energy-flow model.  It reproduces the three
design cases and supports the sizing and dispatch optimisation in the paper.

Sign convention
---------------
P_b > 0  battery discharges to the bus
P_b < 0  battery charges from the bus
P_sc > 0 supercapacitor discharges to the bus
P_sc < 0 supercapacitor charges from the bus
P_unmet >= 0 is load that cannot be served
P_curt >= 0 is wind that cannot be absorbed
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

DT = 1.0
T_END = 86400.0
N_STEPS = int(T_END / DT) + 1
T = np.arange(N_STEPS, dtype=np.float64) * DT

# Parameter vector order used by the numba kernel.
IDX = {
    "Eb_nom": 0,
    "Eb_min": 1,
    "Eb_max": 2,
    "Eb0": 3,
    "Pbmax": 4,
    "eta_b": 5,
    "tau": 6,
    "ksoc": 7,
    "socref": 8,
    "rate": 9,
    "Csc": 10,
    "Vmax": 11,
    "Vmin": 12,
    "Esc0": 13,
    "Pscmax": 14,
    "eta_sc": 15,
    "dt": 16,
}
NP = len(IDX)


def default_params() -> dict[str, float]:
    """Return the baseline parameter set used in the design report."""
    Csc = 120.0
    Vmax = 600.0
    Vmin = 350.0
    Esc0 = 0.5 * Csc * 550.0**2 / 3.6e6
    return {
        "Eb_nom": 600.0,
        "Eb_min": 60.0,
        "Eb_max": 570.0,
        "Eb0": 300.0,
        "Pbmax": 300.0,
        "eta_b": 0.95,
        "tau": 60.0,
        "ksoc": 0.5,
        "socref": 0.5,
        "rate": 10.0,
        "Csc": Csc,
        "Vmax": Vmax,
        "Vmin": Vmin,
        "Esc0": Esc0,
        "Pscmax": 500.0,
        "eta_sc": 0.95,
        "dt": DT,
    }


def pack(p: dict[str, float]) -> np.ndarray:
    """Pack a parameter dictionary into the vector expected by the kernel."""
    out = np.empty(NP, dtype=np.float64)
    for name, i in IDX.items():
        out[i] = float(p[name])
    return out


def load_wind(csv_path: str | Path) -> np.ndarray:
    """Load the GridWatch wind column and interpolate it to the 1 s grid."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    raw = df["wind"].to_numpy(dtype=np.float64)
    t_raw = np.arange(raw.size, dtype=np.float64) * 300.0
    wind = np.interp(T, t_raw, raw)
    # Linear extrapolation over the final few minutes, matching the MATLAB model.
    if T[-1] > t_raw[-1]:
        slope = (raw[-1] - raw[-2]) / (t_raw[-1] - t_raw[-2])
        mask = T > t_raw[-1]
        wind[mask] = raw[-1] + slope * (T[mask] - t_raw[-1])
    return wind


def make_case(case: int, wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the wind and load profiles for one of the three design cases."""
    w = wind.copy()
    load = np.full(N_STEPS, 480.0, dtype=np.float64)
    if case == 2:
        load[(T >= 12.0 * 3600.0) & (T < 12.0 * 3600.0 + 600.0)] = 720.0
    elif case == 3:
        w[(T >= 6.0 * 3600.0) & (T < 9.0 * 3600.0)] *= 0.30
        load[(T >= 6.5 * 3600.0) & (T < 9.0 * 3600.0)] = 600.0
    elif case != 1:
        raise ValueError(f"unknown case {case}")
    return w, load


@njit(cache=True)
def simulate(p, wind, load, batt_only):
    """Run the reduced-order model.

    Returns a metrics vector and the full traces.  Metrics order:
    0 unmet energy kWh
    1 maximum unmet power kW
    2 curtailed energy kWh
    3 battery throughput kWh
    4 battery peak ramp kW/s
    5 minimum battery SoC
    6 maximum battery SoC
    7 final battery SoC
    8 supercapacitor throughput kWh
    9 minimum supercapacitor SoC
    10 maximum supercapacitor SoC
    11 peak absolute supercapacitor power kW
    """
    Eb_nom = p[0]
    Eb_min = p[1]
    Eb_max = p[2]
    Eb0 = p[3]
    Pbmax = p[4]
    eta_b = p[5]
    tau = p[6]
    ksoc = p[7]
    socref = p[8]
    rate = p[9]
    Csc = p[10]
    Vmax = p[11]
    Vmin = p[12]
    Esc0 = p[13]
    Pscmax = p[14]
    eta_sc = p[15]
    dt = p[16]

    Esc_max = 0.5 * Csc * Vmax * Vmax / 3.6e6
    Esc_min = 0.5 * Csc * Vmin * Vmin / 3.6e6

    N = wind.size
    pb = np.zeros(N)
    psc = np.zeros(N)
    socb = np.zeros(N)
    socsc = np.zeros(N)
    unmet = np.zeros(N)
    curt = np.zeros(N)

    Eb = Eb0
    Esc = Esc0
    pb_prev = 0.0
    pb_f = 0.0

    unmet_e = 0.0
    max_unmet = 0.0
    curt_e = 0.0
    batt_thru = 0.0
    max_ramp = 0.0
    sc_thru = 0.0
    max_psc = 0.0
    min_soc_b = 1.0e9
    max_soc_b = -1.0e9
    min_soc_s = 1.0e9
    max_soc_s = -1.0e9

    for k in range(N):
        p_def = load[k] - wind[k]

        # Battery supervisory reference: low-pass filter plus SoC restoration.
        pb_f = pb_f + dt / tau * (p_def - pb_f)
        soc_now = Eb / Eb_nom
        ref = pb_f + ksoc * Pbmax * (soc_now - socref)
        ref = pb_prev + min(max(ref - pb_prev, -rate * dt), rate * dt)
        ref = min(max(ref, -Pbmax), Pbmax)

        # Smooth taper over the last 5 % of the usable window.
        taper_dis = min(1.0, max(0.0, (Eb - Eb_min) / (0.05 * Eb_nom)))
        taper_chg = min(1.0, max(0.0, (Eb_max - Eb) / (0.05 * Eb_nom)))
        max_dis = max(0.0, (Eb - Eb_min) * 3600.0 * eta_b / dt) * taper_dis
        max_chg = max(0.0, (Eb_max - Eb) * 3600.0 / (eta_b * dt)) * taper_chg
        pb_k = min(max(ref, -max_chg), max_dis)
        pb_k = pb_prev + min(max(pb_k - pb_prev, -rate * dt), rate * dt)

        if batt_only or Csc <= 0.0:
            psc_k = 0.0
        else:
            psc_k = min(max(p_def - pb_k, -Pscmax), Pscmax)
            taper_dis_s = min(1.0, max(0.0, (Esc - Esc_min) / (0.05 * Esc_max)))
            taper_chg_s = min(1.0, max(0.0, (Esc_max - Esc) / (0.05 * Esc_max)))
            max_dis_s = max(0.0, (Esc - Esc_min) * 3600.0 * eta_sc / dt) * taper_dis_s
            max_chg_s = max(0.0, (Esc_max - Esc) * 3600.0 / (eta_sc * dt)) * taper_chg_s
            psc_k = min(max(psc_k, -max_chg_s), max_dis_s)

        p_bal = p_def - pb_k - psc_k
        if p_bal > 0.0:
            unmet[k] = p_bal
            curt[k] = 0.0
        else:
            unmet[k] = 0.0
            curt[k] = -p_bal

        # Energy updates with one-way efficiency.
        if pb_k >= 0.0:
            Eb = Eb - pb_k * dt / (3600.0 * eta_b)
        else:
            Eb = Eb - pb_k * dt * eta_b / 3600.0
        Eb = min(max(Eb, Eb_min), Eb_max)

        if psc_k >= 0.0:
            Esc = Esc - psc_k * dt / (3600.0 * eta_sc)
        else:
            Esc = Esc - psc_k * dt * eta_sc / 3600.0
        Esc = min(max(Esc, Esc_min), Esc_max)

        # Metrics.
        pos = max(p_bal, 0.0)
        neg = max(-p_bal, 0.0)
        unmet_e = unmet_e + pos * dt / 3600.0
        max_unmet = max(max_unmet, pos)
        curt_e = curt_e + neg * dt / 3600.0
        batt_thru = batt_thru + abs(pb_k) * dt / 3600.0
        max_ramp = max(max_ramp, abs(pb_k - pb_prev) / dt)
        sc_thru = sc_thru + abs(psc_k) * dt / 3600.0
        max_psc = max(max_psc, abs(psc_k))

        soc_b = Eb / Eb_nom
        if Csc > 0.0:
            soc_s = Esc / Esc_max
        else:
            soc_s = 0.0
        if soc_b < min_soc_b:
            min_soc_b = soc_b
        if soc_b > max_soc_b:
            max_soc_b = soc_b
        if soc_s < min_soc_s:
            min_soc_s = soc_s
        if soc_s > max_soc_s:
            max_soc_s = soc_s

        pb[k] = pb_k
        psc[k] = psc_k
        socb[k] = soc_b
        socsc[k] = soc_s
        pb_prev = pb_k

    metrics = np.array(
        [
            unmet_e,
            max_unmet,
            curt_e,
            batt_thru,
            max_ramp,
            min_soc_b,
            max_soc_b,
            socb[N - 1],
            sc_thru,
            min_soc_s,
            max_soc_s,
            max_psc,
        ]
    )
    return metrics, pb, psc, socb, socsc, unmet, curt


def run_case(case: int, batt_only: bool = False, **overrides):
    """Convenience wrapper for the three deterministic cases."""
    p = default_params()
    p.update(overrides)
    wind = load_wind(Path(__file__).resolve().parents[1] / "data" / "wind_24h.csv")
    wind, load = make_case(case, wind)
    return simulate(pack(p), wind, load, batt_only)


def main() -> None:
    names = ["unmetE", "maxUnmet", "curtE", "battThru", "maxRamp",
             "minSocB", "maxSocB", "endSocB", "scThru", "minSocS", "maxSocS", "maxPsc"]
    out = {}
    for case in (1, 2, 3):
        for batt_only in (True, False):
            metrics, *_ = run_case(case, batt_only=batt_only)
            key = f"case{case}_{'battery' if batt_only else 'hybrid'}"
            out[key] = {n: float(v) for n, v in zip(names, metrics)}
            print(f"\n{key}")
            for n, v in zip(names, metrics):
                print(f"  {n:10s} {v:10.4f}")
    (Path(__file__).resolve().parents[1] / "results" / "results_python.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
