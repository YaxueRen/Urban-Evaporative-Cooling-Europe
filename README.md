# Recurring patterns of marginal surface cooling across European cities

This repository accompanies the study of evapotranspiration (ET), land surface temperature (LST) and cooling efficiency (CE) in European functional urban areas (FUAs). Two independent starting points are available. For the full set of cities, start with the archived annual metrics. For the three cities in Fig. 1, start with model-ready pixels.

## Files and access

[GitHub](https://github.com/YaxueRen/Urban-Evaporative-Cooling-Europe) contains the analysis code, archived model outputs and figure and table data. [Zenodo](https://doi.org/10.5281/zenodo.25767860) preserves this repository as `Urban-Evaporative-Cooling-Europe.zip` and separately hosts `input_data.zip` for the three-city example. Workflow 1 needs only the repository. Workflow 2 needs both archives.

## Setup

Run commands from the repository root in a fresh Bash shell with no previous ET_* overrides. Use a separate output directory for each workflow. CPython 3.12.14 and the direct dependencies in [requirements.txt](requirements.txt) describe the environment used for reproduction checks. The original Python environment was not recorded in the archive.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Only the pixel workflow requires R. The original [R session](analysis/R_sessionInfo.txt) records R 4.5.1, mgcv 1.9-3, arrow 25.0.1, dplyr 1.1.4 and readr 2.1.5. Install these packages in an R environment with Parquet support. The following command installs currently available versions from CRAN. Consult the session file when matching the original versions.

```bash
Rscript -e 'install.packages(c("mgcv","arrow","dplyr","readr"), repos="https://cloud.r-project.org")'
```

## 1. Classify cities and analyse environmental associations

Run this block after setup. It fits each year independently from the archived metrics and then uses the 2018 reference cities for environmental analyses.

```bash
for year in 2018 2021; do
  ET_YEAR="$year" ET_OUTPUT_ROOT="reproduced/$year" \
    ET_CE_METRICS="model_outputs/$year/CE_metrics_MAIN_RAW_with_quality.csv" \
    python analysis/04_pam_classification.py || break
done

export ET_YEAR=2018
export ET_OUTPUT_ROOT=reproduced/2018
python analysis/environmental_signatures.py
python analysis/environmental_associations.py
python analysis/green_space_configuration.py
```

| Year | Classified cities | Reference cities with adjusted R² ≥ 0.5 |
|---|---:|---:|
| 2018 | 778 | 752 |
| 2021 | 773 | 761 |

In each year's `classification/` folder, check `city_classification.csv`, `reference_cities.csv`, `medoids.csv` and `robust_scaling.csv`. Partitioning around medoids uses three groups and Manhattan distances on cooling strength, robust peak position, retention ratio and relative terminal sensitivity. Each feature is centred on its reference median and divided by its reference IQR. Other cities are assigned to the nearest reference medoid.

The environmental scripts use the `city_predictors` sheet in `source_data/supplementary/TableS11.xlsx`. Outputs are in `reproduced/2018/environmental_associations/`. Expect 33 climate-adjusted contrasts, 88 gradient estimates across two adjustment specifications and 12 green-space configuration contrasts. For Fig. 5b, divide the fitted differences and both confidence bounds by `response_IQR` from `environmental_gradient_effects.csv`, matching variable, response and adjustment.

## 2. Fit the three 2018 examples in Fig. 1

Download [input_data.zip from the Zenodo record](https://doi.org/10.5281/zenodo.25767860) and save it alongside this README. Extract it once from the repository root.

```bash
python -m zipfile -e input_data.zip .
```

Check for `input_data/fua_code=AT001/data_0.parquet` and corresponding partitions for DK001 and EL001. Avoid nesting two input_data directories. The GAM script requires a new or empty output directory. Change the directory name for a fresh run.

```bash
export ET_YEAR=2018
export ET_PIXEL_ROOT=input_data
export ET_OUTPUT_ROOT=reproduced/demo_2018
Rscript analysis/02_gam_modelling.R
python analysis/03_ce_curves_metrics.py
```

Compare `GAM_model_quality.csv` against these expected results. Small numerical differences may occur across platforms.

| City | FUA | Pixels | Adjusted R² |
|---|---|---:|---:|
| Vienna | AT001 | 8,275,164 | 0.912418 |
| Copenhagen | DK001 | 2,341,954 | 0.876732 |
| Athens | EL001 | 3,254,944 | 0.943045 |

The additive model fits LST with smooths for ET, imperviousness density (IMD) and elevation (DEM), using basis dimensions 20, 10 and 20, discrete computation and fast REML. Predictions hold IMD and DEM at city medians and span 200 equally spaced ET values from the first to the 99th percentile. CE is the negative first derivative on the physical ET scale. Check `GAM_curves.csv`, `CE_curves.csv` and `CE_metrics.csv` against the corresponding cities in `model_outputs/2018/`. Use workflow 1 for classification.

## Coverage and inputs

- `analysis/01_et_preprocessing.py` documents the summer 2018 Landsat ET workflow and exports tile-level Parquet files. It requires external ETA and QA_PIXEL rasters, a master tile index, city masks and an FUA lookup under ET_DATA_ROOT. Neither workflow above requires this step. Supplementary Note 1 and Tables S1–S2 describe harmonization, quality control and compositing. 
- `model_outputs/` contains annual fitted curves and CE metrics with model diagnostics. To refit other cities, supply independently prepared, quality-screened partitions with finite numeric ET, LST, IMD and DEM columns under ET_PIXEL_ROOT. 
- `source_data/main_text/` contains numerical tables for Figs. 1–5. Fig. 6 is a workflow diagram. The Fig. 1 plotting samples are separate from the model inputs. `source_data/supplementary/` contains selected figure and table data through Fig. S26 and Table S11. Extract FigS2.rar to read its CSV. The archive provides annual classification scripts and selected results for interannual and sensitivity analyses. 

## Licences

The custom Python and R scripts in `analysis/` are distributed under the [BSD 3-Clause License](LICENSE) (BSD-3-Clause). The authors’ original contributions to the derived data in `model_outputs/`, `source_data/` and the separate Zenodo `input_data.zip` are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Credit the authors, link to the licence and indicate changes. Third-party software, source products and any third-party components of the datasets retain their original terms. These licences do not cover the article or its supplementary text.
