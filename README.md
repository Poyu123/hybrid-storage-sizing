# Wind–Battery–Supercapacitor Hybrid Storage

Code and data for the paper *Multi-Objective Sizing of Battery and Supercapacitor
Storage for Wind Power Smoothing*. The repository contains the reduced-order
energy-flow model, the sizing sweep, the sensitivity and Monte Carlo studies, the
figure scripts, and the MATLAB/Simulink validation models.

## Structure

| Path | Contents |
|---|---|
| `python/hybrid_model.py` | Reduced-order model with a Numba kernel, three deterministic cases, and the dispatch |
| `python/optimization_study.py` | Battery and supercapacitor sizing sweep, Pareto set, sizing figures |
| `python/sensitivity_study.py` | One-at-a-time sensitivity study, tornado chart, supercapacitor trade-off |
| `python/uncertainty_study.py` | 200-scenario block-bootstrap and AR(1) Monte Carlo study |
| `python/make_case_figures.py` | Wind and load profile figures |
| `python/make_case_plots.py` | Case-study figures with the paper notation |
| `python/make_annotated_figures_en.py` | Case figures with the key numbers annotated |
| `matlab/detailed_model.m` | Rint battery, RC supercapacitor, and turbine power-curve validation |
| `matlab/build_hybrid_simulink_modules.m` | Builds the component-based Simulink model |
| `matlab/hybrid_storage_modules.slx` | The built Simulink model |
| `matlab/sim_case.m` | Standalone MATLAB dispatch and plant function |
| `data/wind_24h.csv` | Wind power record, 288 five-minute samples |
| `data/simulink_results.mat` | Logged Simulink run used by `detailed_model.m` |
| `results/` | Precomputed sizing, sensitivity, and uncertainty results |

## Data

`data/wind_24h.csv` has three columns, `id`, `timestamp`, and `wind`. The `wind`
column is the wind-farm power in kW at the grid interface, sampled every five
minutes over 24 hours. The scripts interpolate the record to a one-second grid and
extrapolate the last five minutes.

Sign convention: positive battery and supercapacitor power means discharge. The net
demand is `P_D = P_L - P_W`, so a positive value is a deficit.

## Requirements

Python 3.11 or later with

```
pip install -r requirements.txt
```

MATLAB R2025b with Simulink is required for the `.m` and `.slx` files. The Python
scripts are independent of MATLAB.

## Running the Python studies

Run the scripts from the `python/` folder.

```
cd python
python hybrid_model.py            # case metrics, also written to ../results
python optimization_study.py      # sizing sweep and Pareto figures
python sensitivity_study.py       # one-at-a-time sensitivity
python uncertainty_study.py       # 200-scenario Monte Carlo
python make_case_figures.py       # wind and load profiles
python make_case_plots.py         # case-study figures
python make_annotated_figures_en.py
```

Figures are written to `figures/`, and tabular results to `results/`. The scripts
create both folders if they do not exist. `hybrid_model.py` compiles the Numba
kernel on first use, which takes a few seconds. The sizing sweep and the Monte
Carlo study each take a few minutes on a laptop.

## Running the MATLAB models

Run the scripts from the `matlab/` folder.

```
cd matlab
build_hybrid_simulink_modules     % rebuilds hybrid_storage_modules.slx
detailed_model                    % writes the validation figures to ../figures
```

`detailed_model.m` reads `../data/simulink_results.mat`, which is the logged run of
the Simulink model over the Case 2 window.

## Model summary

The plant is a wind farm, a battery, and a supercapacitor on a common DC bus. The
battery is an energy bucket with a 10–95 % state-of-charge window, a 300 kW limit,
a 10 kW/s ramp limit, and a one-way efficiency of 0.95. The supercapacitor follows
`E_S = 0.5 C_S V_S^2` over a 350–600 V window and supplies the residual that the
battery does not take. The supervisory dispatch is a first-order low-pass filter
with state-of-charge restoration. Sizing and dispatch are written as a
five-objective problem, and a grid search produces the Pareto set from which the
knee-point design is selected.

The three deterministic cases are a constant 480 kW load, a 240 kW step for ten
minutes at midday, and a three-hour wind lull with a load rise.
