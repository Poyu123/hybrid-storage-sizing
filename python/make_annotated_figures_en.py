"""Annotated case figures in English, for the compact English paper."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hybrid_model as hm  # noqa: E402

FIG = HERE.parent / "figures" / "annotated"
FIG.mkdir(parents=True, exist_ok=True)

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

wind = hm.load_wind(HERE.parent / "data" / "wind_24h.csv")
cases = {c: hm.make_case(c, wind) for c in (1, 2, 3)}
p = hm.pack(hm.default_params())


def run(case: int, batt_only: bool):
    w, load = cases[case]
    return hm.simulate(p, w, load, batt_only)


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def box(ax, text, loc="lower left"):
    x, y, ha = {
        "lower left": (0.02, 0.04, "left"),
        "lower right": (0.98, 0.04, "right"),
    }[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="bottom",
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                    ec="gray", alpha=0.85))


# Case 1
m1, pb1, psc1, socb1, socsc1, u1, c1 = run(1, False)
w1, l1 = cases[1]
fig, ax = plt.subplots(3, 1, figsize=(6.6, 5.9), sharex=True)
ax[0].plot(hm.T / 3600, w1, color="#1f77b4", lw=1.0, label="Wind $P_W$")
ax[0].plot(hm.T / 3600, l1, color="#d62728", lw=1.0, ls="--", label="Load $P_L$")
ax[0].set_ylabel("Power (kW)")
ax[0].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
box(ax[0], "Battery throughput 1109.9 kWh\nCurtailment 1583 kWh\nSC throughput 1.0 kWh")
ax[1].plot(hm.T / 3600, pb1, color="#1f77b4", lw=1.0, label="Battery $P_B$")
ax[1].plot(hm.T / 3600, psc1, color="#d62728", lw=1.0, label="Supercapacitor $P_S$")
ax[1].set_ylabel("Storage power (kW)")
ax[1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[2].plot(hm.T / 3600, 100 * socb1, color="#1f77b4", lw=1.0, label="Battery $SoC_B$")
ax[2].plot(hm.T / 3600, 100 * socsc1, color="#d62728", lw=1.0, label="SC $SoC_S$")
ax[2].set_ylabel("SoC (%)")
ax[2].set_xlabel("Time (h)")
ax[2].set_ylim(0, 105)
ax[2].legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
ax[0].set_title("Case 1, constant 480 kW load", fontsize=9)
for a in ax:
    a.set_xlim(0, 24)
fig.tight_layout()
save(fig, "design_case1_power_soc")

# Case 2
m2, pb2, psc2, socb2, socsc2, u2, c2 = run(2, False)
w2, l2 = cases[2]
win = (hm.T >= 11.5 * 3600) & (hm.T <= 13.0 * 3600)
fig, ax = plt.subplots(3, 1, figsize=(6.6, 5.9), sharex=True)
ax[0].plot(hm.T[win] / 3600, w2[win], color="#1f77b4", lw=1.2, label="Wind $P_W$")
ax[0].plot(hm.T[win] / 3600, l2[win], color="#d62728", lw=1.2, ls="--", label="Load $P_L$")
ax[0].set_ylabel("Power (kW)")
ax[0].legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
box(ax[0], "Battery-only deficit 1.91 kWh\nPeak deficit 187.8 kW\nSC throughput 5.0 kWh", "lower right")
ax[1].plot(hm.T[win] / 3600, pb2[win], color="#1f77b4", lw=1.2, label="Battery $P_B$")
ax[1].plot(hm.T[win] / 3600, psc2[win], color="#d62728", lw=1.2, label="Supercapacitor $P_S$")
ax[1].set_ylabel("Storage power (kW)")
ax[1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[2].plot(hm.T[win] / 3600, 100 * socb2[win], color="#1f77b4", lw=1.2, label="Battery $SoC_B$")
ax[2].plot(hm.T[win] / 3600, 100 * socsc2[win], color="#d62728", lw=1.2, label="SC $SoC_S$")
ax[2].set_ylabel("SoC (%)")
ax[2].set_xlabel("Time (h)")
ax[2].set_ylim(0, 105)
ax[2].legend(loc="lower left", fontsize=7, frameon=False, ncol=2)
ax[0].set_title("Case 2, 240 kW step for ten minutes", fontsize=9)
for a in ax:
    a.set_xlim(11.5, 13.0)
fig.tight_layout()
save(fig, "design_case2_response")

# Case 3
m3, pb3, psc3, socb3, socsc3, u3, c3 = run(3, False)
w3, l3 = cases[3]
win3 = (hm.T >= 5.0 * 3600) & (hm.T <= 11.0 * 3600)
fig, ax = plt.subplots(4, 1, figsize=(6.6, 7.2), sharex=True)
ax[0].plot(hm.T[win3] / 3600, w3[win3], color="#1f77b4", lw=1.2, label="Wind $P_W$")
ax[0].plot(hm.T[win3] / 3600, l3[win3], color="#d62728", lw=1.2, ls="--", label="Load $P_L$")
ax[0].set_ylabel("Power (kW)")
ax[0].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
box(ax[0], "Battery-only deficit 748.73 kWh\nHybrid deficit 737.01 kWh\nSC net contribution 11.7 kWh")
ax[1].plot(hm.T[win3] / 3600, pb3[win3], color="#1f77b4", lw=1.2, label="Battery $P_B$")
ax[1].plot(hm.T[win3] / 3600, psc3[win3], color="#d62728", lw=1.2, label="Supercapacitor $P_S$")
ax[1].set_ylabel("Storage power (kW)")
ax[1].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
ax[2].plot(hm.T[win3] / 3600, 100 * socb3[win3], color="#1f77b4", lw=1.2, label="Battery $SoC_B$")
ax[2].plot(hm.T[win3] / 3600, 100 * socsc3[win3], color="#d62728", lw=1.2, label="SC $SoC_S$")
ax[2].set_ylabel("SoC (%)")
ax[2].set_ylim(0, 105)
ax[2].legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
ax[3].plot(hm.T[win3] / 3600, u3[win3], color="#1f77b4", lw=1.2, label="Hybrid")
ax[3].set_ylabel("Unmet (kW)")
ax[3].set_xlabel("Time (h)")
ax[3].legend(loc="upper right", fontsize=7, frameon=False)
ax[0].set_title("Case 3, three-hour lull with load rise", fontsize=9)
for a in ax:
    a.set_xlim(5, 11)
fig.tight_layout()
save(fig, "design_case3_severe")

# Cross-case unmet energy with value labels
names = ["Case 1", "Case 2", "Case 3"]
b1 = run(1, True)[0][0]
b2 = run(2, True)[0][0]
b3 = run(3, True)[0][0]
batt = [b1, b2, b3]
hyb = [m1[0], m2[0], m3[0]]
x = np.arange(len(names))
width = 0.34
fig, ax = plt.subplots(figsize=(5.4, 3.4))
bars1 = ax.bar(x - width / 2, batt, width, color="#d62728", alpha=0.8, label="Battery only")
bars2 = ax.bar(x + width / 2, hyb, width, color="#1f77b4", alpha=0.8, label="Hybrid")
for bars in (bars1, bars2):
    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6)
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel("Unmet energy (kWh)")
ax.set_title("Unmet energy by case", fontsize=9)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
save(fig, "design_unmet_comparison")

print("wrote", FIG)
