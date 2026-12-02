"""Generate the wind and load profile figure used in the model section."""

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

fig, axes = plt.subplots(3, 1, figsize=(6.8, 6.2), sharex=True)
titles = [
    "Case 1. Constant 480 kW load",
    "Case 2. 240 kW step for 10 min at midday",
    "Case 3. Three-hour wind lull with a load rise",
]
for ax, case, title in zip(axes, (1, 2, 3), titles):
    w, load = cases[case]
    ax.plot(hm.T / 3600.0, w, color="#1f77b4", lw=1.2, label="Wind power $P_W$")
    ax.plot(hm.T / 3600.0, load, color="#d62728", lw=1.2, ls="--", label="Load $P_L$")
    ax.set_ylabel("Power (kW)")
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, 850)
    ax.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
axes[-1].set_xlabel("Time (h)")
axes[-1].set_xlim(0, 24)
fig.tight_layout()
fig.savefig(FIG / "fig_wind_load_cases.pdf")
fig.savefig(FIG / "fig_wind_load_cases.png")
plt.close(fig)

# Net demand figure.
fig, ax = plt.subplots(figsize=(6.8, 3.4))
for case, ls in zip((1, 2, 3), ("-", "--", ":")):
    w, load = cases[case]
    ax.plot(hm.T / 3600.0, load - w, lw=1.2, ls=ls, label=f"Case {case}")
ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel("Time (h)")
ax.set_ylabel("Net demand $P_L-P_W$ (kW)")
ax.set_title("Net demand seen by the storage system")
ax.legend(frameon=False, ncol=3, fontsize=8)
ax.set_xlim(0, 24)
fig.tight_layout()
fig.savefig(FIG / "fig_net_demand.pdf")
fig.savefig(FIG / "fig_net_demand.png")
plt.close(fig)
