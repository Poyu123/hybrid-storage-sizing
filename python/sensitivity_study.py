"""One-at-a-time sensitivity study for the baseline hybrid design."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hybrid_model as hm

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
DATA = ROOT / "results"
DATA.mkdir(exist_ok=True)

WIND = hm.load_wind(ROOT / "data" / "wind_24h.csv")


def base_params() -> dict[str, float]:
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
        "Csc": 120.0,
        "Vmax": 600.0,
        "Vmin": 350.0,
        "Esc0": 0.5 * 120.0 * 550.0**2 / 3.6e6,
        "Pscmax": 500.0,
        "eta_sc": 0.95,
        "dt": hm.DT,
    }


def make_load(case: int, step_kw: float = 240.0, rise_kw: float = 120.0,
              lull_factor: float = 0.30) -> tuple[np.ndarray, np.ndarray]:
    w = WIND.copy()
    load = np.full(hm.N_STEPS, 480.0)
    if case == 2:
        load[(hm.T >= 12.0 * 3600.0) & (hm.T < 12.0 * 3600.0 + 600.0)] = 480.0 + step_kw
    elif case == 3:
        w[(hm.T >= 6.0 * 3600.0) & (hm.T < 9.0 * 3600.0)] *= lull_factor
        load[(hm.T >= 6.5 * 3600.0) & (hm.T < 9.0 * 3600.0)] = 480.0 + rise_kw
    return w, load


def run(p: dict[str, float], case: int, wind: np.ndarray, load: np.ndarray) -> dict[str, float]:
    metrics, *_ = hm.simulate(hm.pack(p), wind, load, False)
    names = ["unmetE", "maxUnmet", "curtE", "battThru", "maxRamp",
             "minSocB", "maxSocB", "endSocB", "scThru", "minSocS", "maxSocS", "maxPsc"]
    return {n: float(v) for n, v in zip(names, metrics)}


def main() -> None:
    rows = []
    base = base_params()
    w2, l2 = make_load(2)
    w3, l3 = make_load(3)

    def add(label: str, value: float, case: int, p: dict[str, float],
            wind: np.ndarray, load: np.ndarray) -> None:
        r = run(p, case, wind, load)
        rows.append({"parameter": label, "value": value, "case": case, **r})

    # tau
    for tau in [10, 20, 40, 60, 90, 120, 180]:
        p = dict(base, tau=float(tau))
        add("tau", tau, 2, p, w2, l2)
        add("tau", tau, 3, p, w3, l3)

    # battery ramp
    for rate in [2, 5, 10, 15, 20, 30]:
        p = dict(base, rate=float(rate))
        add("rate", rate, 2, p, w2, l2)
        add("rate", rate, 3, p, w3, l3)

    # battery efficiency
    for eta in [0.85, 0.90, 0.95, 1.00]:
        p = dict(base, eta_b=float(eta))
        add("eta_b", eta, 2, p, w2, l2)
        add("eta_b", eta, 3, p, w3, l3)

    # SC efficiency
    for eta in [0.85, 0.90, 0.95, 1.00]:
        p = dict(base, eta_sc=float(eta))
        add("eta_sc", eta, 2, p, w2, l2)
        add("eta_sc", eta, 3, p, w3, l3)

    # Wind scaling
    for scale in [0.80, 0.90, 1.00, 1.10, 1.20]:
        w2s, w3s = WIND * scale, WIND * scale
        w2s, l2s = make_load(2)
        w3s, l3s = make_load(3)
        w2s = w2s * scale
        w3s = w3s * scale
        add("wind_scale", scale, 2, base, w2s, l2s)
        add("wind_scale", scale, 3, base, w3s, l3s)

    # Load step magnitude in Case 2
    for step in [180, 210, 240, 270, 300]:
        w2s, l2s = make_load(2, step_kw=float(step))
        add("step_kw", step, 2, base, w2s, l2s)

    # Lull severity in Case 3
    for factor in [0.20, 0.25, 0.30, 0.35, 0.40]:
        w3s, l3s = make_load(3, lull_factor=float(factor))
        add("lull_factor", factor, 3, base, w3s, l3s)

    # SC size robustness
    for Csc in [40, 60, 80, 100, 120, 160, 200]:
        p = dict(base, Csc=float(Csc),
                 Esc0=0.5 * Csc * 550.0**2 / 3.6e6)
        add("Csc", Csc, 2, p, w2, l2)
        add("Csc", Csc, 3, p, w3, l3)

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "sensitivity_results.csv", index=False)

    # Line plots for tau and ramp.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharey=False)
    for ax, label, xlabel in [
        (axes[0], "tau", "Low-pass time constant (s)"),
        (axes[1], "rate", "Battery ramp limit (kW/s)"),
    ]:
        for case, marker in [(2, "o"), (3, "s")]:
            sub = df[(df.parameter == label) & (df.case == case)].sort_values("value")
            ax.plot(sub.value, sub.unmetE, marker=marker, lw=1.5, label=f"Case {case}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Unmet energy (kWh)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle("Sensitivity to the dispatch parameters")
    fig.tight_layout()
    fig.savefig(FIG / "fig_sensitivity_dispatch.pdf")
    fig.savefig(FIG / "fig_sensitivity_dispatch.png")
    plt.close(fig)

    # Tornado chart: range of Case 3 unmet when each parameter spans its range.
    params = ["tau", "rate", "eta_b", "eta_sc", "wind_scale", "Csc"]
    labels = ["Low-pass time constant", "Battery ramp limit",
              "Battery efficiency", "SC efficiency", "Wind scaling", "SC capacitance"]
    base3 = df[(df.parameter == "tau") & (df.value == 60) & (df.case == 3)].unmetE.iloc[0]
    base2 = df[(df.parameter == "tau") & (df.value == 60) & (df.case == 2)].unmetE.iloc[0]
    lows, highs = [], []
    for p in params:
        sub = df[(df.parameter == p) & (df.case == 3)].sort_values("value")
        lows.append(float(sub.unmetE.iloc[0] - base3))
        highs.append(float(sub.unmetE.iloc[-1] - base3))
    order = np.argsort(np.abs(np.array(highs) - np.array(lows)))[::-1]

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    y = np.arange(len(params))
    lo = np.array(lows)[order]
    hi = np.array(highs)[order]
    ax.barh(y, lo, color="#1f77b4", alpha=0.8, label="Low parameter value")
    ax.barh(y, hi, color="#d62728", alpha=0.8, label="High parameter value")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[i] for i in order])
    ax.set_xlabel("Change in Case 3 unmet energy (kWh)")
    ax.set_title("One-at-a-time sensitivity of Case 3 unmet energy")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_tornado_case3.pdf")
    fig.savefig(FIG / "fig_tornado_case3.png")
    plt.close(fig)

    # SC size trade-off.
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for case, marker in [(2, "o"), (3, "s")]:
        sub = df[(df.parameter == "Csc") & (df.case == case)].sort_values("value")
        ax.plot(sub.value, sub.unmetE, marker=marker, lw=1.5, label=f"Case {case}")
    ax.set_xlabel("Supercapacitor capacitance (F)")
    ax.set_ylabel("Unmet energy (kWh)")
    ax.set_title("Marginal value of additional supercapacitor capacity")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_sc_tradeoff.pdf")
    fig.savefig(FIG / "fig_sc_tradeoff.png")
    plt.close(fig)

    print(df.groupby(["parameter", "case"]).size().to_string())
    print(f"\nBaseline Case 2 unmet = {base2:.3f} kWh")
    print(f"Baseline Case 3 unmet = {base3:.3f} kWh")
    print(f"Wrote {len(df)} rows to {DATA / 'sensitivity_results.csv'}")


if __name__ == "__main__":
    main()
