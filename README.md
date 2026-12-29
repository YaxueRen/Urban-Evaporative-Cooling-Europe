# Evapotranspiration and urban surface cooling

This repository provides the core analysis scripts and source data for the main manuscript and Supplementary Information. Figure and table numbering follows the submitted documents.

## Repository structure

- `analysis/`: seven core scripts (ET preprocessing, GAM, CE, PAM and three environmental analyses), plus the R session information.
- `source_data/main_text/`: Fig. 1–6.
- `source_data/supplementary/`: Supplementary Fig. S1–S26 and Tables S1–S11.

CSV files contain a single table. Excel workbooks contain separate worksheets for figure panels or different data structures. Numerical source tables retain archived values; supplementary tables reproduce the reported entries. Fig. 6 is an analytical workflow (non-numeric); Fig. S7 contains hypothetical illustrative curves, not observations.

## Running the core analysis

Prepare city-partitioned, model-ready Parquet files under `input_data/<year>/city_pixels/fua_code=<code>/`, with numeric ET, LST, IMD and DEM columns. Perform harmonization, quality control and observation-count eligibility screening during preprocessing, as described in the Supplementary Methods; downstream scripts use the resulting data. Raw gridded datasets and full pixel tables are not bundled.

After preparing the inputs, run from the repository root:

```sh
export ET_YEAR=2018
Rscript analysis/02_gam_modelling.R
python analysis/03_ce_curves_metrics.py
python analysis/04_pam_classification.py
python analysis/environmental_signatures.py
python analysis/environmental_associations.py
python analysis/green_space_configuration.py
```

For 2021, set `ET_YEAR=2021` and run the first three commands after preparing the corresponding inputs. Results are written to `reproduced/<year>/`. Optional overrides: `ET_DATA_ROOT` (ET preprocessing input), `ET_PIXEL_ROOT` (model-ready pixels), `ET_OUTPUT_ROOT`, `ET_CE_METRICS`, `ET_PAM_LABELS`, and `ET_DRIVERS`. Use a new GAM output directory when changing the input data or modelling settings; `ET_RESUME=1` resumes an interrupted unchanged GAM run.

To start directly from archived 2018 city metrics, set `ET_CE_METRICS=source_data/main_text/Fig3.xlsx` before running PAM. To start from archived assignments, set `ET_PAM_LABELS=source_data/main_text/Fig3.xlsx` before running the environmental scripts. The default 2018 driver table is the `city_predictors` worksheet of `source_data/supplementary/TableS11.xlsx`.

GAM fits additive ET, IMD and DEM smooths (basis dimensions 20, 10 and 20), with fast REML and discrete computation, predicting at 200 ET points between the first and 99th percentiles and holding covariates at city medians. CE is the negative first derivative. PAM uses four retained CE metrics, median/IQR scaling and Manhattan distances; the model-quality reference cohort defines three medoids, and remaining cities are assigned to fixed reference medoids. The environmental analysis uses the exported reference membership and the primary climate-adjusted contrasts, spline-based environmental gradients and conditional green-space associations.

R dependencies: mgcv, arrow, dplyr, readr. Python dependencies: numpy, pandas, scipy, patsy, pyproj, openpyxl, rasterio, pyarrow.

