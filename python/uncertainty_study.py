"""Monte Carlo uncertainty study for the hybrid wind-battery-supercapacitor design."""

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

RAW = pd.read_csv(ROOT / "data" / "wind_24h.csv")
RAW.columns = RAW.columns.str.strip()
RAW_WIND = RAW["wind"].to_numpy(dtype=np.float64)
N_RAW = RAW_WIND.size
T_RAW = np.arange(N_RAW, dtype=np.float64) * 300.0


def interp_wind(raw: np.ndarray) -> np.ndarray:
    w = np.interp(hm.T, T_RAW, raw)
    if hm.T[-1] > T_RAW[-1]:
        slope = (raw[-1] - raw[-2]) / (T_RAW[-1] - T_RAW[-2])
        mask = hm.T > T_RAW[-1]
        w[mask] = raw[-1] + slope * (hm.T[mask] - T_RAW[-1])
    return w


def bootstrap_wind(rng: np.random.Generator, block: int = 36) -> np.ndarray:
    n_blocks = N_RAW // block
    starts = rng.integers(0, N_RAW - block + 1, size=n_blocks)
    pieces = [RAW_WIND[s:s + block] for s in starts]
    raw = np.concatenate(pieces)
    return interp_wind(raw)


def ar1_wind(rng: np.random.Generator, phi: float = 0.80, sigma: float = 0.10) -> np.ndarray:
    e = np.zeros(N_RAW)
    z = rng.standard_normal(N_RAW)
    e[0] = z[0]
    for k in range(1, N_RAW):
        e[k] = phi * e[k - 1] + np.sqrt(1.0 - phi * phi) * z[k]
    raw = RAW_WIND * (1.0 + sigma * e)
    raw = np.clip(raw, 0.0, 1200.0)
    return interp_wind(raw)


def params(Csc: float) -> dict[str, float]:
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
        "Vmax": 600.0,
        "Vmin": 350.0,
        "Esc0": 0.5 * Csc * 550.0**2 / 3.6e6,
        "Pscmax": 500.0,
        "eta_sc": 0.95,
        "dt": hm.DT,
    }


def load_case(case: int, step_kw: float, lull_factor: float, rise_kw: float) -> np.ndarray:
    load = np.full(hm.N_STEPS, 480.0)
    if case == 2:
        load[(hm.T >= 12.0 * 3600.0) & (hm.T < 12.0 * 3600.0 + 600.0)] = 480.0 + step_kw
    elif case == 3:
        load[(hm.T >= 6.5 * 3600.0) & (hm.T < 9.0 * 3600.0)] = 480.0 + rise_kw
    return load


def case_wind(case: int, wind: np.ndarray, lull_factor: float) -> np.ndarray:
    w = wind.copy()
    if case == 3:
        w[(hm.T >= 6.0 * 3600.0) & (hm.T < 9.0 * 3600.0)] *= lull_factor
    return w


def run(Csc: float, case: int, wind: np.ndarray, load: np.ndarray) -> dict[str, float]:
    metrics, *_ = hm.simulate(hm.pack(params(Csc)), wind, load, False)
    names = ["unmetE", "maxUnmet", "curtE", "battThru", "maxRamp",
             "minSocB", "maxSocB", "endSocB", "scThru", "minSocS", "maxSocS", "maxPsc"]
    return {n: float(v) for n, v in zip(names, metrics)}


def main() -> None:
    rng = np.random.default_rng(2026)
    rows = []
    n_scen = 200
    for i in range(n_scen):
        if i % 2 == 0:
            wind = bootstrap_wind(rng)
            source = "block bootstrap"
        else:
            wind = ar1_wind(rng)
            source = "AR(1)"
        step_kw = float(rng.uniform(180.0, 300.0))
        lull_factor = float(rng.uniform(0.20, 0.40))
        rise_kw = float(rng.uniform(80.0, 160.0))
        for Csc in (80.0, 120.0):
            for case in (2, 3):
                w = case_wind(case, wind, lull_factor)
                load = load_case(case, step_kw, lull_factor, rise_kw)
                r = run(Csc, case, w, load)
                rows.append({
                    "scenario": i,
                    "source": source,
                    "Csc": Csc,
                    "case": case,
                    "step_kw": step_kw,
                    "lull_factor": lull_factor,
                    "rise_kw": rise_kw,
                    **r,
                })
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "uncertainty_results.csv", index=False)

    # Case 2 unmet distribution.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for Csc, color in [(80.0, "#d62728"), (120.0, "#1f77b4")]:
        sub = df[(df.Csc == Csc) & (df.case == 2)].sort_values("unmetE")
        axes[0].hist(sub.unmetE, bins=30, alpha=0.55, color=color,
                     label=f"{Csc:.0f} F")
        axes[1].plot(sub.unmetE, np.linspace(0, 1, len(sub)),
                     lw=1.6, color=color, label=f"{Csc:.0f} F")
    axes[0].set_xlabel("Case 2 unmet energy (kWh)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Case 2 unmet energy (kWh)")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].set_title("Cumulative probability")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Case 2 robustness under wind and load uncertainty")
    fig.tight_layout()
    fig.savefig(FIG / "fig_uncertainty_case2.pdf")
    fig.savefig(FIG / "fig_uncertainty_case2.png")
    plt.close(fig)

    # Case 3 unmet distribution.
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for Csc, color in [(80.0, "#d62728"), (120.0, "#1f77b4")]:
        sub = df[(df.Csc == Csc) & (df.case == 3)].sort_values("unmetE")
        ax.plot(sub.unmetE, np.linspace(0, 1, len(sub)),
                lw=1.8, color=color, label=f"{Csc:.0f} F")
    ax.set_xlabel("Case 3 unmet energy (kWh)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("Case 3 robustness under wind and load uncertainty")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_uncertainty_case3.pdf")
    fig.savefig(FIG / "fig_uncertainty_case3.png")
    plt.close(fig)

    # Summary statistics.
    summary = {}
    for Csc in (80.0, 120.0):
        for case in (2, 3):
            sub = df[(df.Csc == Csc) & (df.case == case)]
            summary[f"Csc{Csc:.0f}_case{case}"] = {
                "mean": float(sub.unmetE.mean()),
                "p50": float(sub.unmetE.quantile(0.50)),
                "p95": float(sub.unmetE.quantile(0.95)),
                "max": float(sub.unmetE.max()),
                "prob_zero": float((sub.unmetE < 1e-6).mean()),
            }
    (DATA / "uncertainty_summary.json").write_text(
        pd.Series(summary).to_json(indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(summary).T.to_string())
    print(f"\nWrote {len(df)} rows to {DATA / 'uncertainty_results.csv'}")


if __name__ == "__main__":
    main()
