from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t
from pyproj import Transformer

YEAR = os.environ.get("ET_YEAR", "2018")
RUN_ROOT = Path(os.environ.get("ET_OUTPUT_ROOT", Path("reproduced") / YEAR))
DRIVERS = Path(os.environ.get("ET_DRIVERS", Path("source_data/supplementary/TableS11.xlsx")))
PAM = Path(os.environ.get("ET_PAM_LABELS", RUN_ROOT / "classification/reference_cities.csv"))
OUT = RUN_ROOT / "environmental_associations"
PREDICTOR_GROUPS = {
    'C': [
        ('ERA5_t2m_mean_C', 'Air temperature'),
        ('ERA5_vpd_mean_kPa', 'VPD'),
        ('ERA5_wind10m_mean_ms', 'Wind speed'),
        ('ERA5_sw_down_mean_Wm2', 'Incoming solar radiation'),
        ('precipitation', 'Summer precipitation'),
        ('ERA5_soilwater1_mean_m3m3', 'Surface soil moisture'),
        ('TC1991_2020_AridityIndex_P_over_PET_mean', 'Climatic P/PET'),
        ('DEM_mean_m', 'Elevation'),
        ('Coast_distance_min_km', 'Distance to coast'),
    ],
    'U': [
        ('IMD_mean', 'Imperviousness'),
        ('ANBH_mean_built_m', 'Building height'),
        ('albedo', 'Surface albedo'),
    ],
    'V': [
        ('TCD_mean', 'Tree cover density'),
        ('MODIS_LAI_JJA_mean', 'Summer LAI'),
        ('grassland_cover', 'Grassland fraction'),
        ('blue_space_cover', 'Blue-space fraction'),
    ],
    'L': [
        ('UA9_SHDI', 'Land-use Shannon'),
        ('UA2018_green_general_AI50_pct', 'Green-space aggregation'),
        ('UA2018_water_LPI_pct_FUA', 'Largest water patch'),
        ('UA2018_developed_landuse_AI50_pct', 'Developed-land aggregation'),
    ],
}
GROUP_TITLES = {
    'C': 'Climate and geographic context',
    'U': 'Urban form and surface properties',
    'V': 'Blue-green cover and canopy condition',
    'L': 'Landscape composition and configuration',
}

BLOCK_SIZE_M = 300_000.0

BLOCK_OFFSETS = [(0., 0.), (.5, .5), (.25, .75), (.75, .25), (.5, 0.)]

CLIMATE_CLIP_QUANTILES = (0.01, 0.99)

RANK_SCALE = 100.0
SE_FLOOR = 1e-12

NONLINEAR_C = ['ERA5_t2m_mean_C', 'ERA5_vpd_mean_kPa',
               'TC1991_2020_AridityIndex_P_over_PET_mean']
LOG1P_COLS = {'IMD_mean', 'UA2018_water_LPI_pct_FUA', 'precipitation', 'Coast_distance_min_km'}

def load_reference(predictors, responses=()):
    drivers = pd.read_excel(DRIVERS, sheet_name="city_predictors") if DRIVERS.suffix.lower() == ".xlsx" else pd.read_csv(DRIVERS, low_memory=False)
    pam = pd.read_excel(PAM, sheet_name="city_metrics") if PAM.suffix.lower() == ".xlsx" else pd.read_csv(PAM, low_memory=False)
    for data in (drivers, pam):
        if data.fua_code.isna().any() or data.fua_code.duplicated().any():
            raise ValueError("Invalid FUA IDs.")
    if "r_sq" not in pam and "r_sq_DEM20" in pam:
        pam = pam.rename(columns={"r_sq_DEM20": "r_sq"})
    flags = pam.used_to_define_archetypes.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False})
    if flags.isna().any():
        raise ValueError("Invalid reference cohort flags.")
    hq = pam.loc[flags, ["fua_code", "cluster", "r_sq"] + list(responses)]
    if not len(hq):
        raise ValueError("Empty reference cohort.")
    fields = list(dict.fromkeys(["longitude", "latitude"] + list(predictors)))
    hq = hq.merge(drivers[["fua_code"] + fields], on="fua_code", how="left",
                  validate="one_to_one", indicator=True).sort_values("fua_code").reset_index(drop=True)
    if not hq["_merge"].eq("both").all():
        raise ValueError("Missing predictors for reference cities.")
    hq = hq.drop(columns="_merge")
    numeric = ["cluster", "r_sq"] + fields + list(responses)
    hq[numeric] = hq[numeric].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(hq[["longitude", "latitude", "r_sq"] + list(responses)].to_numpy(float)).all():
        raise ValueError("Missing coordinates, model quality or CE outcomes.")
    return hq

def assign_spatial_blocks(hq: pd.DataFrame):
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:3035', always_xy=True)
    xx, yy = transformer.transform(hq.longitude.to_numpy(float), hq.latitude.to_numpy(float))
    if not (np.isfinite(xx).all() and np.isfinite(yy).all()):
        raise ValueError('EPSG:3035 projection produced invalid coordinates')
    grids = []
    records = []
    for i, (sx, sy) in enumerate(BLOCK_OFFSETS, start=1):
        ix = np.floor((xx + sx * BLOCK_SIZE_M) / BLOCK_SIZE_M).astype(int)
        iy = np.floor((yy + sy * BLOCK_SIZE_M) / BLOCK_SIZE_M).astype(int)
        block = pd.factorize(pd.Series(list(zip(ix, iy))), sort=True)[0]

        grids.append(block)
        vc = pd.Series(block).value_counts()
        records.append(dict(grid_shift=i, shift_x_fraction=sx, shift_y_fraction=sy,
                            n_spatial_blocks=int(vc.size), smallest_block_n=int(vc.min()),
                            largest_block_n=int(vc.max()), median_block_n=float(vc.median()),
                            total_cities=int(vc.sum())))
    return grids, pd.DataFrame(records)

def robust_descriptive(hq: pd.DataFrame):
    rows = []
    for grp, variables in PREDICTOR_GROUPS.items():
        for field, label in variables:
            vals = hq[field].astype(float)
            med = float(vals.median())
            q1, q3 = float(vals.quantile(.25)), float(vals.quantile(.75))
            iqr = q3 - q1
            if not np.isfinite(iqr) or iqr <= 1e-12:
                raise ValueError(f'Near-zero IQR for {field}; robust-z undefined')
            for k in (1, 2, 3):
                v = hq.loc[hq.cluster.eq(k), field].dropna().astype(float)
                if v.empty:
                    raise ValueError(f'No valid data in C{k} for {field}')
                rows.append(dict(group=grp, variable=field, display=label,
                                 cluster=f'C{k}', n_valid=int(len(v)),
                                 n_missing_in_group=int(hq.cluster.eq(k).sum() - len(v)),
                                 pooled_median=med, pooled_IQR=iqr,
                                 class_median=float(v.median()),
                                 class_q25=float(v.quantile(.25)),
                                 class_q75=float(v.quantile(.75)),
                                 raw_median_robust_z=(float(v.median()) - med)/iqr,
                                 class_mean=float(v.mean())))
    return pd.DataFrame(rows)

def design_climate(hq: pd.DataFrame):
    feat = []
    names = []
    for field, _ in PREDICTOR_GROUPS['C']:
        v = hq[field].to_numpy(float)
        vclip = np.clip(v, *np.quantile(v, CLIMATE_CLIP_QUANTILES))
        med = np.median(vclip)
        iqr = np.quantile(vclip, .75) - np.quantile(vclip, .25)
        if iqr <= 0:
            raise ValueError(f'Climate field {field} has zero IQR')
        z = (vclip - med) / iqr
        feat.append(z)
        names.append(field)
    d1 = (hq.cluster.to_numpy() == 2).astype(float)
    d2 = (hq.cluster.to_numpy() == 3).astype(float)
    X = np.column_stack([np.ones(len(hq)), d1, d2, *feat])
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError(f'Climate adjustment design rank deficient; columns={names}')
    return X, ['Intercept', 'C2-C1', 'C3-C1'] + names

def spatial_robust_ols(y, X, grids):

    n, p = X.shape
    if n <= p + 10:
        raise ValueError('Insufficient observations for climate adjustment')
    xtx_inv = np.linalg.pinv(X.T @ X, rcond=1e-12)
    coef = xtx_inv @ X.T @ y
    resid = y - X @ coef
    all_covariances = []
    block_counts = []
    for groups in grids:
        u, inverse = np.unique(groups, return_inverse=True)
        G = len(u)
        if G <= max(15, p + 2):
            raise ValueError(f'Too few 300-km blocks ({G}) relative to parameters ({p})')
        sums = np.zeros((G, p), dtype=float)
        np.add.at(sums, inverse, X * resid[:, None])
        meat = sums.T @ sums
        cov = xtx_inv @ meat @ xtx_inv
        cov *= (G / (G-1)) * ((n-1)/(n-p))
        all_covariances.append(cov)
        block_counts.append(G)
    return coef, np.asarray(all_covariances), min(block_counts), max(block_counts)

def fdr_bh(pvalues):
    p = np.asarray(pvalues, float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok):
        order = ok[np.argsort(p[ok])]
        adjusted = p[order] * len(ok) / np.arange(1, len(ok)+1)
        out[order] = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    return out

def contrast_analysis(hq: pd.DataFrame, block_grids: list):
    X_all, design_cols = design_climate(hq)
    records = []
    for group in ('U', 'V', 'L'):
        for field, label in PREDICTOR_GROUPS[group]:
            s = hq[field].astype(float)
            mask = s.notna().to_numpy()
            x = s[mask].to_numpy(float)
            if len(x) < len(hq) - 3:
                raise ValueError(f'Too many missing values in environmental field {field}')

            y = (rankdata(x, method='average') - .5) / len(x) * RANK_SCALE
            X = X_all[mask]
            blocks = [b[mask] for b in block_grids]
            coef, cov_grid, min_G, max_G = spatial_robust_ols(y, X, blocks)
            min_df = min_G - 1

            contrast_vectors = [
                ('C2 − C1', 2, 1, (0., 1., 0.)),
                ('C3 − C1', 3, 1, (0., 0., 1.)),
                ('C3 − C2', 3, 2, (0., -1., 1.)),
            ]
            for labelcontrast, group_a, group_b, first_three in contrast_vectors:
                cvec = np.zeros(len(coef), dtype=float)
                cvec[:3] = first_three
                se_grid = np.sqrt(np.maximum(np.einsum('i,kij,j->k',
                                           cvec, cov_grid, cvec), 0.))

                se = float(se_grid.max())
                crit = float(t.ppf(.975, min_df))
                b = float(cvec @ coef)
                stat = b / max(se, SE_FLOOR)
                pval = float(2 * t.sf(abs(stat), min_df))
                records.append({
                    'group': group, 'variable': field, 'display': label,
                    'contrast': labelcontrast, 'comparison_cluster': f'C{group_a}',
                    'reference_cluster': f'C{group_b}',
                    'n_cities': int(len(y)), 'n_missing': int(len(hq) - len(y)),
                    'adj_diff_percentile_points': b,
                    'spatial_SE_max_over_5_shifts': se,
                    'spatial_SE_min_over_5_shifts': float(se_grid.min()),
                    'approx_95CI_lower': b - crit * se,
                    'approx_95CI_upper': b + crit * se,
                    'exploratory_p_two_sided': pval,
                    'min_spatial_blocks': int(min_G),
                    'max_spatial_blocks': int(max_G),
                    'climate_adjustment': 'linear_primary',
                    'n_climate_covariates': len(PREDICTOR_GROUPS['C']),
                    'n_design_parameters': len(design_cols),
                    'notes': 'Block-robust CI is approximate; not causal; city-level percentile ranks'
                })
    df = pd.DataFrame(records)
    df['exploratory_BH_q_all_33_contrasts'] = fdr_bh(df['exploratory_p_two_sided'])
    return df

def main():
    predictors = [field for rows in PREDICTOR_GROUPS.values() for field, _ in rows]
    hq = load_reference(predictors)
    if set(hq.cluster) != {1, 2, 3}:
        raise ValueError("Three reference classes required for these contrasts.")
    if hq[[field for field, _ in PREDICTOR_GROUPS["C"]]].isna().any().any():
        raise ValueError("Missing climate adjustment variables.")
    blocks, _ = assign_spatial_blocks(hq)
    OUT.mkdir(parents=True, exist_ok=True)
    robust_descriptive(hq).to_csv(OUT / "environmental_group_descriptives.csv", index=False)
    contrast_analysis(hq, blocks).to_csv(OUT / "climate_adjusted_group_contrasts.csv", index=False)

if __name__ == "__main__":
    main()
