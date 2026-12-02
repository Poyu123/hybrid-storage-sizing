"""Sizing study for the hybrid wind-battery-supercapacitor system.

The study sweeps battery nominal energy and supercapacitor capacitance, runs the
three deterministic cases, and writes the data and Pareto figures used in the
paper.
"""

from __future__ import annotations

import json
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

# Battery nominal energy in kWh and SC capacitance in F.
EB_GRID = [300.0, 450.0, 600.0, 750.0, 900.0, 1200.0, 1500.0, 1800.0]
CSC_GRID = [0.0, 20.0, 40.0, 60.0, 80.0, 120.0, 160.0, 200.0, 240.0, 300.0]

TAU = 60.0
RATE = 10.0
KSOC = 0.5
PSCMAX = 500.0
ETA = 0.95

WIND_RAW = hm.load_wind(ROOT / "data" / "wind_24h.csv")
CASES = {c: hm.make_case(c, WIND_RAW) for c in (1, 2, 3)}


def design_params(Eb_nom: float, Csc: float) -> dict[str, float]:
    Pbmax = min(0.5 * Eb_nom, 600.0)
    Esc0 = 0.5 * Csc * 550.0**2 / 3.6e6 if Csc > 0 else 0.0
    return {
        "Eb_nom": Eb_nom,
        "Eb_min": 0.10 * Eb_nom,
        "Eb_max": 0.95 * Eb_nom,
        "Eb0": 0.50 * Eb_nom,
        "Pbmax": Pbmax,
        "eta_b": ETA,
        "tau": TAU,
        "ksoc": KSOC,
        "socref": 0.5,
        "rate": RATE,
        "Csc": Csc,
        "Vmax": 600.0,
        "Vmin": 350.0,
        "Esc0": Esc0,
        "Pscmax": PSCMAX,
        "eta_sc": ETA,
        "dt": hm.DT,
    }


def run(Eb_nom: float, Csc: float, case: int, batt_only: bool) -> dict[str, float]:
    p = hm.pack(design_params(Eb_nom, Csc))
    wind, load = CASES[case]
    metrics, *_ = hm.simulate(p, wind, load, batt_only)
    names = ["unmetE", "maxUnmet", "curtE", "battThru", "maxRamp",
             "minSocB", "maxSocB", "endSocB", "scThru", "minSocS", "maxSocS", "maxPsc"]
    out = {n: float(v) for n, v in zip(names, metrics)}
    out["Eb_nom"] = Eb_nom
    out["Csc"] = Csc
    out["Esc_use"] = 0.5 * Csc * (600.0**2 - 350.0**2) / 3.6e6
    out["case"] = case
    out["batt_only"] = batt_only
    return out


def main() -> None:
    rows = []
    for Eb in EB_GRID:
        for Csc in CSC_GRID:
            for case in (1, 2, 3):
                for batt_only in (True, False):
                    if batt_only and Csc > 0.0:
                        # Battery-only results do not depend on the SC size.
                        continue
                    rows.append(run(Eb, Csc, case, batt_only))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "optimization_results.csv", index=False)

    # Compact JSON for the paper's tables.
    summary = {}
    for Eb in EB_GRID:
        for Csc in CSC_GRID:
            sub = df[(df.Eb_nom == Eb) & (df.Csc == Csc) & (~df.batt_only)]
            if sub.empty:
                continue
            summary[f"Eb{Eb:.0f}_Csc{Csc:.0f}"] = {
                f"case{int(r.case)}_{k}": float(getattr(r, k))
                for _, r in sub.iterrows()
                for k in ["unmetE", "maxUnmet", "battThru", "scThru", "curtE"]
            }
    (DATA / "optimization_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Figure 1: Case 3 unmet energy versus SC usable energy for each battery size.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(EB_GRID)))
    for color, Eb in zip(colors, EB_GRID):
        sub = df[(df.Eb_nom == Eb) & (~df.batt_only) & (df.case == 3)].sort_values("Esc_use")
        ax.plot(sub.Esc_use, sub.unmetE, marker="o", ms=4, lw=1.4,
                color=color, label=f"{Eb:.0f} kWh battery")
    ax.set_xlabel("Supercapacitor usable energy (kWh)")
    ax.set_ylabel("Case 3 unmet energy (kWh)")
    ax.set_title("Case 3 energy deficit versus storage sizing")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pareto_case3.pdf")
    fig.savefig(FIG / "fig_pareto_case3.png")
    plt.close(fig)

    # Figure 2: Case 2 unmet energy versus SC usable energy.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for color, Eb in zip(colors, EB_GRID):
        sub = df[(df.Eb_nom == Eb) & (~df.batt_only) & (df.case == 2)].sort_values("Esc_use")
        ax.plot(sub.Esc_use, sub.unmetE, marker="o", ms=4, lw=1.4,
                color=color, label=f"{Eb:.0f} kWh battery")
    ax.set_xlabel("Supercapacitor usable energy (kWh)")
    ax.set_ylabel("Case 2 unmet energy (kWh)")
    ax.set_title("Case 2 transient deficit versus storage sizing")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pareto_case2.pdf")
    fig.savefig(FIG / "fig_pareto_case2.png")
    plt.close(fig)

    # Figure 3: battery-only Case 3 deficit versus battery size.
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    sub = df[(df.batt_only) & (df.case == 3)].sort_values("Eb_nom")
    ax.plot(sub.Eb_nom, sub.unmetE, marker="s", color="#1f77b4", lw=1.6)
    ax.set_xlabel("Battery nominal energy (kWh)")
    ax.set_ylabel("Case 3 unmet energy (kWh)")
    ax.set_title("Battery-only resilience to the three-hour lull")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_battery_only_case3.pdf")
    fig.savefig(FIG / "fig_battery_only_case3.png")
    plt.close(fig)

    # Figure 4: battery throughput versus battery size for the hybrid design.
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for case, marker in zip((1, 2, 3), ("o", "s", "^")):
        sub = df[(~df.batt_only) & (df.case == case) & (df.Csc == 120.0)].sort_values("Eb_nom")
        ax.plot(sub.Eb_nom, sub.battThru, marker=marker, lw=1.4,
                label=f"Case {case}")
    ax.set_xlabel("Battery nominal energy (kWh)")
    ax.set_ylabel("Battery throughput (kWh)")
    ax.set_title("Battery utilisation with a 120 F supercapacitor")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig_battery_throughput.pdf")
    fig.savefig(FIG / "fig_battery_throughput.png")
    plt.close(fig)

    print(df.head(10).to_string(index=False))
    print(f"\nWrote {len(df)} rows to {DATA / 'optimization_results.csv'}")


if __name__ == "__main__":
    main()
