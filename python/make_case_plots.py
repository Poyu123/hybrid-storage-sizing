"""Regenerate the case-study figures with tight bounding boxes and paper notation."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import hybrid_model as hm

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

wind = hm.load_wind(ROOT / "data" / "wind_24h.csv")
cases = {c: hm.make_case(c, wind) for c in (1, 2, 3)}
p = hm.pack(hm.default_params())


def run(case: int, batt_only: bool):
    w, load = cases[case]
    return hm.simulate(p, w, load, batt_only)


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def hours(t):
    return t / 3600.0


# ---------------------------------------------------------------------------
# Case 1
# ---------------------------------------------------------------------------
m1h, pb1, psc1, socb1, socsc1, u1, c1 = run(1, False)
m1b, *_ = run(1, True)
w1, l1 = cases[1]

fig, ax = plt.subplots(3, 1, figsize=(6.6, 5.9), sharex=True)
ax[0].plot(hours(hm.T), w1, color="#1f77b4", lw=1.0, label="Wind $P_W$")
ax[0].plot(hours(hm.T), l1, color="#d62728", lw=1.0, ls="--", label="Load $P_L$")
ax[0].set_ylabel("Power (kW)")
ax[0].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[1].plot(hours(hm.T), pb1, color="#1f77b4", lw=1.0, label="Battery $P_B$")
ax[1].plot(hours(hm.T), psc1, color="#d62728", lw=1.0, label="Supercapacitor $P_S$")
ax[1].set_ylabel("Storage power (kW)")
ax[1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[2].plot(hours(hm.T), 100 * socb1, color="#1f77b4", lw=1.0, label="Battery $SoC_B$")
ax[2].plot(hours(hm.T), 100 * socsc1, color="#d62728", lw=1.0, label="Supercapacitor $SoC_S$")
ax[2].set_ylabel("SoC (%)")
ax[2].set_xlabel("Time (h)")
ax[2].set_ylim(0, 105)
ax[2].legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
ax[0].set_title("Case 1. Constant 480 kW load", fontsize=9)
for a in ax:
    a.set_xlim(0, 24)
fig.tight_layout()
save(fig, "design_case1_power_soc")

# ---------------------------------------------------------------------------
# Case 2 response, zoomed around midday
# ---------------------------------------------------------------------------
m2h, pb2, psc2, socb2, socsc2, u2, c2 = run(2, False)
m2b, pb2b, _, _, _, u2b, _ = run(2, True)
w2, l2 = cases[2]
win = (hm.T >= 11.5 * 3600) & (hm.T <= 13.0 * 3600)

fig, ax = plt.subplots(3, 1, figsize=(6.6, 5.9), sharex=True)
ax[0].plot(hours(hm.T[win]), w2[win], color="#1f77b4", lw=1.2, label="Wind $P_W$")
ax[0].plot(hours(hm.T[win]), l2[win], color="#d62728", lw=1.2, ls="--", label="Load $P_L$")
ax[0].set_ylabel("Power (kW)")
ax[0].legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
ax[1].plot(hours(hm.T[win]), pb2[win], color="#1f77b4", lw=1.2, label="Battery $P_B$")
ax[1].plot(hours(hm.T[win]), psc2[win], color="#d62728", lw=1.2, label="Supercapacitor $P_S$")
ax[1].set_ylabel("Storage power (kW)")
ax[1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[2].plot(hours(hm.T[win]), 100 * socb2[win], color="#1f77b4", lw=1.2, label="Battery $SoC_B$")
ax[2].plot(hours(hm.T[win]), 100 * socsc2[win], color="#d62728", lw=1.2, label="Supercapacitor $SoC_S$")
ax[2].set_ylabel("SoC (%)")
ax[2].set_xlabel("Time (h)")
ax[2].set_ylim(0, 105)
ax[2].legend(loc="lower left", fontsize=7, frameon=False, ncol=2)
ax[0].set_title("Case 2. 240 kW step for 10 min at midday", fontsize=9)
for a in ax:
    a.set_xlim(11.5, 13.0)
fig.tight_layout()
save(fig, "design_case2_response")

# Case 2 comparison: net demand, unmet load, SC power
fig, ax = plt.subplots(3, 1, figsize=(6.6, 5.9), sharex=True)
ax[0].plot(hours(hm.T[win]), l2[win] - w2[win], color="k", lw=1.2,
           label="Net demand $P_L-P_W$")
ax[0].plot(hours(hm.T[win]), pb2[win], color="#1f77b4", lw=1.0,
           label="Battery $P_B$")
ax[0].set_ylabel("Power (kW)")
ax[0].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[1].plot(hours(hm.T[win]), u2b[win], color="#d62728", lw=1.2, ls="--",
           label="Battery only")
ax[1].plot(hours(hm.T[win]), u2[win], color="#1f77b4", lw=1.2,
           label="Hybrid")
ax[1].set_ylabel("Unmet load (kW)")
ax[1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[2].plot(hours(hm.T[win]), psc2[win], color="#d62728", lw=1.2,
           label="Supercapacitor $P_S$")
ax[2].set_ylabel("SC power (kW)")
ax[2].set_xlabel("Time (h)")
ax[2].legend(loc="upper right", fontsize=7, frameon=False)
ax[0].set_title("Case 2. Transient deficit and supercapacitor support", fontsize=9)
for a in ax:
    a.set_xlim(11.5, 13.0)
fig.tight_layout()
save(fig, "design_case2_comparison")

# ---------------------------------------------------------------------------
# Case 3
# ---------------------------------------------------------------------------
m3h, pb3, psc3, socb3, socsc3, u3, c3 = run(3, False)
m3b, pb3b, _, _, _, u3b, _ = run(3, True)
w3, l3 = cases[3]
win3 = (hm.T >= 5.0 * 3600) & (hm.T <= 11.0 * 3600)

fig, ax = plt.subplots(4, 1, figsize=(6.6, 7.2), sharex=True)
ax[0].plot(hours(hm.T[win3]), w3[win3], color="#1f77b4", lw=1.2, label="Wind $P_W$")
ax[0].plot(hours(hm.T[win3]), l3[win3], color="#d62728", lw=1.2, ls="--", label="Load $P_L$")
ax[0].set_ylabel("Power (kW)")
ax[0].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[1].plot(hours(hm.T[win3]), pb3[win3], color="#1f77b4", lw=1.2, label="Battery $P_B$")
ax[1].plot(hours(hm.T[win3]), psc3[win3], color="#d62728", lw=1.2, label="Supercapacitor $P_S$")
ax[1].set_ylabel("Storage power (kW)")
ax[1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[2].plot(hours(hm.T[win3]), 100 * socb3[win3], color="#1f77b4", lw=1.2, label="Battery $SoC_B$")
ax[2].plot(hours(hm.T[win3]), 100 * socsc3[win3], color="#d62728", lw=1.2, label="Supercapacitor $SoC_S$")
ax[2].set_ylabel("SoC (%)")
ax[2].set_ylim(0, 105)
ax[2].legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
ax[3].plot(hours(hm.T[win3]), u3b[win3], color="#d62728", lw=1.2, ls="--", label="Battery only")
ax[3].plot(hours(hm.T[win3]), u3[win3], color="#1f77b4", lw=1.2, label="Hybrid")
ax[3].set_ylabel("Unmet load (kW)")
ax[3].set_xlabel("Time (h)")
ax[3].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[0].set_title("Case 3. Three-hour wind lull with a load rise", fontsize=9)
for a in ax:
    a.set_xlim(5, 11)
fig.tight_layout()
save(fig, "design_case3_severe")

# ---------------------------------------------------------------------------
# Cross-case unmet energy
# ---------------------------------------------------------------------------
names = ["Case 1", "Case 2", "Case 3"]
batt = [m1b[0], m2b[0], m3b[0]]
hyb = [m1h[0], m2h[0], m3h[0]]
x = np.arange(len(names))
width = 0.34
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.bar(x - width / 2, batt, width, color="#d62728", alpha=0.8, label="Battery only")
ax.bar(x + width / 2, hyb, width, color="#1f77b4", alpha=0.8, label="Hybrid")
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel("Unmet energy (kWh)")
ax.set_title("Unserved energy by case", fontsize=9)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "design_unmet_comparison")

print("Case metrics (hybrid):")
for name, m in [("Case 1", m1h), ("Case 2", m2h), ("Case 3", m3h)]:
    print(name, "unmet", m[0], "max", m[1], "batt", m[3], "sc", m[8])
