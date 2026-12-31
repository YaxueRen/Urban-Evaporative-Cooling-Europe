import numpy as np
import pandas as pd
from scipy.linalg import null_space
from scipy.stats import t as tdist, f as fdist
from patsy import dmatrix, build_design_matrices
from pyproj import Transformer
from environmental_signatures import (load_reference, OUT, PREDICTOR_GROUPS, NONLINEAR_C, LOG1P_COLS,
                                       BLOCK_SIZE_M as BLOCK_M, BLOCK_OFFSETS as SHIFTS)

GROUPS = PREDICTOR_GROUPS
UNITS = {
    'IMD_mean': '%', 'ANBH_mean_built_m': 'm', 'albedo': 'fraction',
    'TCD_mean': '%', 'MODIS_LAI_JJA_mean': 'm²/m²',
    'grassland_cover': 'fraction', 'blue_space_cover': 'fraction',
    'UA9_SHDI': 'index', 'UA2018_green_general_AI50_pct': '%',
    'UA2018_water_LPI_pct_FUA': '% FUA',
    'UA2018_developed_landuse_AI50_pct': '%',
}
FOCALS = [(g, f, label) for g in ('U', 'V', 'L') for f, label in GROUPS[g]]
CLIMATE = [f for f, _ in GROUPS['C']]
ENV = [f for g, f, _ in FOCALS]
ALL_PREDICTORS = CLIMATE + ENV
RESPONSES = [
    ('ce_mean_signed', 'Mean signed CE'),
    ('ce_peak_pos_robust', 'Robust peak position'),
    ('ce_retention_ratio', 'Retention ratio'),
    ('ce_terminal_relative', 'Terminal relative'),
]

X_SPLINE_DF = 4
C_SPLINE_DF = 4
GRID_POINTS = 101

def prepare_data():
    hq = load_reference(ALL_PREDICTORS, [r for r, _ in RESPONSES])
    if hq[CLIMATE].isna().any().any():
        raise ValueError('Climate/geography predictors have missing values; stop for review')
    missing = hq[ENV].isna().sum()

    hq['environment_missing_any'] = hq[ENV].isna().any(axis=1).astype(float)
    missing_records = []
    for col in ALL_PREDICTORS:
        missing_records.append({'variable':col, 'n_missing':int(hq[col].isna().sum()),
                                'n_non_missing':int(hq[col].notna().sum())})
    for col in ENV:
        if hq[col].isna().any():
            hq[col] = hq[col].fillna(float(hq[col].median()))
    if hq[ALL_PREDICTORS].isna().any().any():
        raise ValueError('Unresolved predictor NA')
    if not np.isfinite(hq[ALL_PREDICTORS].to_numpy(float)).all():
        raise ValueError('Nonfinite predictors detected')
    return hq

def blocks_from_lonlat(df: pd.DataFrame):
    conv = Transformer.from_crs('EPSG:4326', 'EPSG:3035', always_xy=True)
    x, y = conv.transform(df.longitude.to_numpy(float), df.latitude.to_numpy(float))
    blocks, summary = [], []
    for idx, (dx, dy) in enumerate(SHIFTS, 1):
        xx = np.floor((x + dx*BLOCK_M)/BLOCK_M).astype(int)
        yy = np.floor((y + dy*BLOCK_M)/BLOCK_M).astype(int)
        unique_block_id = pd.factorize(pd.Series(list(zip(xx, yy))), sort=True)[0]
        blocks.append(unique_block_id)
        count = pd.Series(unique_block_id).value_counts()
        if len(count) < 40:
            raise ValueError(f'Shift {idx}: too few spatial blocks')
        summary.append({'shift': idx, 'x_shift': dx, 'y_shift': dy,
                        'n_blocks':len(count), 'min_n':count.min(),
                        'max_n':count.max(), 'mean_n':count.mean()})
    return blocks, pd.DataFrame(summary)

def transform_column(raw: np.ndarray, name: str):
    z = np.asarray(raw, float)
    if name in LOG1P_COLS:
        if np.any(z < 0):
            raise ValueError(f'{name}: negative value invalid for prespecified log1p')
        z = np.log1p(z)
    return z

def robust_standardize(raw: np.ndarray, name: str):
    x = transform_column(raw, name)
    q25, q75 = np.quantile(x, [.25, .75])
    iqr = q75 - q25
    if iqr < 1e-10:
        raise ValueError(f'{name}: degenerate predictor IQR')

    return (np.clip(x, *np.quantile(x, [.01, .99])) - np.median(x)) / iqr

def bs_basis(values, df=4):

    vals = np.asarray(values, float)
    lo, hi = float(vals.min()), float(vals.max())
    if not np.isfinite([lo, hi]).all() or hi - lo <= 1e-9:
        raise ValueError('Degenerate focal/climate spline range')

    expression = (f'bs(x, df={df}, degree=3, include_intercept=False, '
                  f'lower_bound={lo:.17g}, upper_bound={hi:.17g}) - 1')
    mat = dmatrix(expression, {'x': vals}, return_type='dataframe')
    return np.asarray(mat, float), mat.design_info

def spline_on_grid(info, grid):
    return np.asarray(build_design_matrices([info], {'x':np.asarray(grid,float)})[0], float)

def base_covariates(hq):

    vectors = [np.ones(len(hq)), hq.environment_missing_any.to_numpy(float)]

    linear_climate = [f for f in CLIMATE if f not in NONLINEAR_C]
    for col in linear_climate:
        vectors.append(robust_standardize(hq[col], col))
    names = ['Intercept', 'any_environmental_missing'] + linear_climate
    for col in NONLINEAR_C:
        values = robust_standardize(hq[col], col)
        B, _ = bs_basis(values, C_SPLINE_DF)
        for k in range(B.shape[1]):
            vectors.append(B[:,k])
            names.append(f'{col}_spline{k+1}')
    X = np.column_stack(vectors)
    if np.linalg.matrix_rank(X, tol=1e-9) < X.shape[1]:
        raise ValueError('Climate design is rank deficient')
    return X, names

def background_by_focal(hq, climate_X, focal):
    others = [f for f in ENV if f != focal]
    blocks = [robust_standardize(hq[col].to_numpy(float), col) for col in others]
    X = np.column_stack([climate_X] + blocks)
    if np.linalg.matrix_rank(X, tol=1e-9) < X.shape[1]:
        raise ValueError(f'Full adjustment rank deficient for {focal}')
    return X, others

def cluster_covariance(X, residual, inv_XTX, grids):
    n, p = X.shape
    result, Ns = [], []
    for labels in grids:
        unique, inv = np.unique(labels, return_inverse=True)
        G = len(unique)
        if G < 40:
            raise ValueError('Too few spatial blocks for cluster variance')
        scores = np.zeros((G,p), float)
        np.add.at(scores, inv, X * residual[:,None])
        cov = inv_XTX @ (scores.T @ scores) @ inv_XTX
        cov *= (G/(G-1)) * ((n-1)/(n-p))
        result.append((cov+cov.T)/2)
        Ns.append(G)
    return np.asarray(result), min(Ns)

def global_wald(coef, covs, R, G_min):

    q = R.shape[0]
    estimates = R @ coef
    pvals = []
    for cov in covs:
        cov_r = R @ cov @ R.T
        statistic = float(estimates.T @ np.linalg.pinv(cov_r, rcond=1e-9) @ estimates / q)
        pvals.append(float(fdist.sf(max(0., statistic), q, G_min-1)))
    return max(pvals), min(pvals)

def partial_spline_fit(y, X_bg, B, grid_B, med_B, blocks, x_for_linear):
    n, k = B.shape
    X = np.column_stack([X_bg, B])
    rank = np.linalg.matrix_rank(X, tol=1e-9)
    if rank != X.shape[1]:
        raise ValueError(f'Spline regression design rank deficient: {rank} / {X.shape[1]}')
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    inverse = np.linalg.pinv(X.T @ X, rcond=1e-11)
    covs, G_min = cluster_covariance(X, y-X@coef, inverse, blocks)
    beta = coef[-k:]
    diff_basis = grid_B - med_B[None,:]
    effect = diff_basis @ beta
    variance = np.einsum('gi,kij,gj->kg', diff_basis, covs[:,-k:,-k:], diff_basis)
    se = np.sqrt(np.maximum(0, variance)).max(axis=0)
    crit = tdist.ppf(.975, G_min-1)

    contrast = grid_B[-1] - grid_B[0]
    p90_minus_p10 = float(contrast @ beta)
    range_se = float(np.sqrt(np.maximum(0, np.einsum('i,kij,j->k',
                             contrast, covs[:,-k:,-k:], contrast))).max())
    low = p90_minus_p10-crit*range_se
    high = p90_minus_p10+crit*range_se

    R = np.zeros((k,len(coef)))
    R[:,-k:] = np.eye(k)
    p_all, p_best = global_wald(coef, covs, R, G_min)

    linear_design = np.column_stack([np.ones(n), B])
    rep = np.linalg.lstsq(linear_design, x_for_linear, rcond=None)[0]
    reproduced = linear_design @ rep
    if np.max(np.abs(reproduced-x_for_linear)) < 1e-6:
        N = null_space(rep[1:].reshape(1,-1))
        R_nl = np.zeros((N.shape[1], len(coef)))
        R_nl[:,-k:] = N.T
        p_nonlin, _ = global_wald(coef, covs, R_nl, G_min)
    else:
        p_nonlin = np.nan
    return {'effect':effect, 'lower':effect-crit*se, 'upper':effect+crit*se,
            'delta_p90_p10':p90_minus_p10,'delta_CI_low':low,'delta_CI_high':high,
            'SE_P90_P10':range_se,'p_global_max5':p_all,'p_global_min5':p_best,
            'p_nonlinear_max5':p_nonlin, 'fit_R2_description_only':
                1.0-float(np.dot(y-X@coef,y-X@coef)/np.sum((y-y.mean())**2))}

def fdr_bh(pvals):
    values = np.asarray(pvals,float)
    q = np.full(len(values),np.nan)
    ok = np.where(np.isfinite(values))[0]
    if len(ok):
        order = ok[np.argsort(values[ok])]
        ranked = np.minimum.accumulate((values[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1]
        q[order] = np.clip(ranked, 0, 1)
    return q

def run_analysis(hq, block_grids, selected_responses):
    climate_X, _ = base_covariates(hq)

    designed = {}
    diagnostics = []
    for group, focal, label in FOCALS:
        native = hq[focal].to_numpy(float)
        transformed = transform_column(native, focal)
        q10, med, q90 = np.quantile(native,[.1,.5,.9])
        if q90<=q10:
            raise ValueError(f'Predictor {focal} has no P10-P90 variation')
        x_med = np.median(transformed)
        x_iqr = np.quantile(transformed,.75)-np.quantile(transformed,.25)
        z = (transformed-x_med)/x_iqr
        B, info = bs_basis(z, X_SPLINE_DF)
        native_grid = np.linspace(q10,q90,GRID_POINTS)
        grid_z = (transform_column(native_grid, focal)-x_med)/x_iqr
        med_z = (transform_column(np.array([med]),focal)-x_med)/x_iqr
        grid_B = spline_on_grid(info, grid_z)
        med_B = spline_on_grid(info, med_z)[0]
        X_full_bg, others = background_by_focal(hq, climate_X, focal)

        target = z
        b = np.linalg.lstsq(X_full_bg, target, rcond=None)[0]
        v = float(np.sum((target-target.mean())**2))
        support_r2 = 1-float(np.sum((target-X_full_bg@b)**2))/v
        diagnostics.append({'group':group,'variable':focal,'display':label,
                            'native_p10':q10,'native_p50':med,'native_p90':q90,
                            'linear_predictability_from_other_controls_R2':support_r2,
                            'high_overlap_flag_R2_ge_0p8':support_r2>=.8,
                            'note':'High value implies limited conditional contrast support; not feature importance.'})
        designed[focal] = dict(group=group,label=label,x=z,B=B,grid_B=grid_B,
                               med_B=med_B,native_grid=native_grid,
                               climate_X=climate_X,full_X=X_full_bg,
                               q10=q10,q90=q90,median=med)
    results, curves = [], []
    n_total = len(FOCALS)*len(selected_responses)
    done = 0
    for response, response_label in selected_responses:
        y = hq[response].to_numpy(float)
        y_iqr = np.quantile(y,.75)-np.quantile(y,.25)
        if y_iqr<=0:
            raise ValueError(f'CE outcome {response} has zero IQR')
        for group, focal, label in FOCALS:
            d = designed[focal]
            for mode, X_bg in [('C_adjusted', d['climate_X']),
                               ('fully_adjusted',d['full_X'])]:
                fit = partial_spline_fit(y, X_bg, d['B'], d['grid_B'],
                                         d['med_B'], block_grids, d['x'])
                results.append({
                    'group':group,'variable':focal,'display':label,
                    'response':response,'response_display':response_label,
                    'adjustment':mode,'n_cities':len(hq), 'response_IQR':y_iqr,
                    'p10_native':d['q10'],'p50_native':d['median'], 'p90_native':d['q90'],
                    'delta_P90_minus_P10':fit['delta_p90_p10'],
                    'delta_95CI_lower':fit['delta_CI_low'],
                    'delta_95CI_upper':fit['delta_CI_high'],
                    'delta_in_response_IQR':fit['delta_p90_p10']/y_iqr,
                    'delta_CI_lower_in_IQR':fit['delta_CI_low']/y_iqr,
                    'delta_CI_upper_in_IQR':fit['delta_CI_high']/y_iqr,
                    'p_global_max5shifts':fit['p_global_max5'],
                    'p_global_min5shifts':fit['p_global_min5'],
                    'p_nonlinearity_max5shifts':fit['p_nonlinear_max5'],
                    'in_sample_R2_QC_ONLY':fit['fit_R2_description_only'],
                    'interval':'approx spatial 300km block cluster CI, maxSE across 5 shifted grids',
                })
                for j, xval in enumerate(d['native_grid']):
                    curves.append({'group':group,'variable':focal,'display':label,
                                   'response':response,'response_display':response_label,
                                   'adjustment':mode,'native_predictor_value':xval,
                                   'percentile_grid':j/(GRID_POINTS-1),
                                   'fitted_CE_difference_vs_focal_median':fit['effect'][j],
                                   'approx_95CI_lower':fit['lower'][j],
                                   'approx_95CI_upper':fit['upper'][j]})
            done +=1
            print(f'[{done:02d}/{n_total}] {response_label}: {label}', flush=True)
    stats = pd.DataFrame(results)
    curves = pd.DataFrame(curves)
    for mode in ('C_adjusted','fully_adjusted'):
        mask = stats.adjustment.eq(mode)
        stats.loc[mask,'BH_q_global_within_44_tests'] = fdr_bh(stats.loc[mask,'p_global_max5shifts'])
        stats.loc[mask,'BH_q_nonlinearity_within_44_tests'] = fdr_bh(stats.loc[mask,'p_nonlinearity_max5shifts'])
    return stats, curves, pd.DataFrame(diagnostics)

def main():
    hq = prepare_data()
    grids, _ = blocks_from_lonlat(hq)
    stats, curves, support = run_analysis(hq, grids, RESPONSES)
    OUT.mkdir(parents=True, exist_ok=True)
    stats.to_csv(OUT / "environmental_gradient_effects.csv", index=False)
    curves.to_csv(OUT / "environmental_gradient_curves.csv", index=False)
    support.to_csv(OUT / "environmental_gradient_support.csv", index=False)

if __name__ == "__main__":
    main()
