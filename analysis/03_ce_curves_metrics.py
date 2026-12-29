from pathlib import Path
import os
import numpy as np
import pandas as pd

YEAR = os.environ.get("ET_YEAR", "2018")
RUN_ROOT = Path(os.environ.get("ET_OUTPUT_ROOT", Path("reproduced") / YEAR))

MAX_ET_SPACING_REL_DEV = 1e-05
LOW_ET_MAX = 1.0 / 3.0
HIGH_ET_MIN = 2.0 / 3.0
END_ET_MIN = 0.9
ROBUST_PEAK_DOMAIN_MIN = 0.05
ROBUST_PEAK_DOMAIN_MAX = 0.95
ROBUST_PEAK_QUANTILE = 0.95
SAT_THRESHOLD_MAIN = 0.1
SAT_MIN_TAIL_WIDTH = 0.1
SAT_REQUIRED_WEAK_FRACTION = 0.9
EPS = 1e-08

def safe_trapezoid(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(y) & np.isfinite(x)
    y = y[mask]
    x = x[mask]
    if len(y) < 2:
        return np.nan
    order = np.argsort(x)
    y = y[order]
    x = x[order]
    dx = np.diff(x)
    if np.any(dx <= 0):
        return np.nan
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * dx))

def mean_over_interval(x, y, lower, upper):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return np.nan
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if upper <= lower or lower < np.nanmin(x) - EPS or upper > np.nanmax(x) + EPS:
        return np.nan
    interior = (x > lower) & (x < upper)
    x_sub = np.concatenate(([lower], x[interior], [upper]))
    y_sub = np.concatenate(([np.interp(lower, x, y)], y[interior], [np.interp(upper, x, y)]))
    integral = safe_trapezoid(y_sub, x_sub)
    if not np.isfinite(integral):
        return np.nan
    return float(integral / (upper - lower))

def positive_integral_and_width(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return (np.nan, np.nan)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if np.any(np.diff(x) <= 0):
        return (np.nan, np.nan)
    positive_area = 0.0
    positive_width = 0.0
    for i in range(len(x) - 1):
        x0 = x[i]
        x1 = x[i + 1]
        y0 = y[i]
        y1 = y[i + 1]
        dx = x1 - x0
        if y0 >= 0 and y1 > 0 or (y0 > 0 and y1 >= 0):
            positive_width += dx
            positive_area += 0.5 * (y0 + y1) * dx
            continue
        if y0 <= 0 and y1 <= 0:
            continue
        if abs(y1 - y0) <= EPS:
            continue
        frac = -y0 / (y1 - y0)
        frac = np.clip(frac, 0.0, 1.0)
        x_cross = x0 + frac * dx
        if y0 > 0:
            width = x_cross - x0
            positive_width += width
            positive_area += 0.5 * y0 * width
        elif y1 > 0:
            width = x1 - x_cross
            positive_width += width
            positive_area += 0.5 * y1 * width
    return (float(positive_area), float(positive_width))

def count_positive_runs(flag):
    flag = np.asarray(flag, dtype=bool)
    if len(flag) == 0:
        return 0
    starts = flag & np.r_[True, ~flag[:-1]]
    return int(starts.sum())

def count_sign_changes(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    signs = np.sign(x)
    signs = signs[signs != 0]
    if len(signs) < 2:
        return 0
    return int(np.sum(signs[1:] != signs[:-1]))

def get_robust_peak(et, et_norm, ce):
    et = np.asarray(et, dtype=float)
    et_norm = np.asarray(et_norm, dtype=float)
    ce = np.asarray(ce, dtype=float)
    mask = np.isfinite(et) & np.isfinite(et_norm) & np.isfinite(ce) & (et_norm >= ROBUST_PEAK_DOMAIN_MIN) & (et_norm <= ROBUST_PEAK_DOMAIN_MAX)
    if np.sum(mask) < 10:
        return {'ce_peak_robust': np.nan, 'ce_peak_pos_robust': np.nan, 'ce_peak_et_robust': np.nan, 'ce_peak_region_start': np.nan, 'ce_peak_region_end': np.nan, 'ce_peak_top_n': 0}
    e = et[mask]
    x = et_norm[mask]
    c = ce[mask]
    peak_value = float(np.quantile(c, ROBUST_PEAK_QUANTILE))
    if not np.isfinite(peak_value) or peak_value <= 0:
        return {'ce_peak_robust': np.nan, 'ce_peak_pos_robust': np.nan, 'ce_peak_et_robust': np.nan, 'ce_peak_region_start': np.nan, 'ce_peak_region_end': np.nan, 'ce_peak_top_n': 0}
    top = c >= peak_value
    if not np.any(top):
        return {'ce_peak_robust': peak_value, 'ce_peak_pos_robust': np.nan, 'ce_peak_et_robust': np.nan, 'ce_peak_region_start': np.nan, 'ce_peak_region_end': np.nan, 'ce_peak_top_n': 0}
    return {'ce_peak_robust': peak_value, 'ce_peak_pos_robust': float(np.median(x[top])), 'ce_peak_et_robust': float(np.median(e[top])), 'ce_peak_region_start': float(np.min(x[top])), 'ce_peak_region_end': float(np.max(x[top])), 'ce_peak_top_n': int(np.sum(top))}

def find_saturation(et_norm, ce, robust_peak, peak_region_end, threshold_frac):
    x = np.asarray(et_norm, dtype=float)
    c = np.asarray(ce, dtype=float)
    mask = np.isfinite(x) & np.isfinite(c)
    x = x[mask]
    c = c[mask]
    if len(c) < 10 or not np.isfinite(robust_peak) or robust_peak <= 0 or (not np.isfinite(peak_region_end)):
        return (np.nan, np.nan)
    order = np.argsort(x)
    x = x[order]
    c = c[order]
    threshold = threshold_frac * robust_peak
    candidate_indices = np.where(x > peak_region_end)[0]
    for i in candidate_indices:
        candidate_pos = float(x[i])
        if 1.0 - candidate_pos < SAT_MIN_TAIL_WIDTH:
            break
        tail_x = x[i:]
        tail_abs = np.abs(c[i:])
        if len(tail_abs) < 5:
            continue
        weak_fraction = float(np.mean(tail_abs <= threshold))
        if tail_x[-1] > tail_x[0]:
            mean_abs_tail = safe_trapezoid(tail_abs, tail_x) / (tail_x[-1] - tail_x[0])
        else:
            mean_abs_tail = np.nan
        if np.isfinite(mean_abs_tail) and weak_fraction >= SAT_REQUIRED_WEAK_FRACTION and (mean_abs_tail <= threshold):
            return (1, candidate_pos)
    return (0, np.nan)

def compute_metrics(ce_df, ce_col):
    df = ce_df.copy()
    et = df['ET'].to_numpy(dtype=float)
    x = df['ET_norm'].to_numpy(dtype=float)
    ce = df[ce_col].to_numpy(dtype=float)
    valid = np.isfinite(et) & np.isfinite(x) & np.isfinite(ce)
    et = et[valid]
    x = x[valid]
    ce = ce[valid]
    if len(ce) < 10:
        raise ValueError(f'Too few valid CE points for {ce_col}')
    order = np.argsort(et)
    et = et[order]
    x = x[order]
    ce = ce[order]
    et_range = np.max(et) - np.min(et)
    signed_integral = safe_trapezoid(ce, et)
    ce_mean_signed = signed_integral / et_range
    ce_median_signed = float(np.median(ce))
    positive_integral, positive_width_et = positive_integral_and_width(et, ce)
    if np.isfinite(positive_width_et) and positive_width_et > EPS:
        ce_mean_positive = positive_integral / positive_width_et
    else:
        ce_mean_positive = np.nan
    ce_positive_width = positive_width_et / et_range if np.isfinite(positive_width_et) else np.nan
    positive_values = ce[ce > 0]
    ce_median_positive = float(np.median(positive_values)) if len(positive_values) > 0 else np.nan
    peak = get_robust_peak(et, x, ce)
    robust_peak = peak['ce_peak_robust']
    if np.isfinite(robust_peak) and np.isfinite(ce_mean_signed) and (ce_mean_signed > EPS):
        peak_amplification = robust_peak / ce_mean_signed
    else:
        peak_amplification = np.nan
    ce_low = mean_over_interval(x, ce, 0.0, LOW_ET_MAX)
    ce_high = mean_over_interval(x, ce, HIGH_ET_MIN, 1.0)
    ce_end_mean = mean_over_interval(x, ce, END_ET_MIN, 1.0)
    if np.isfinite(ce_low) and np.isfinite(ce_high):
        ce_attenuation = ce_low - ce_high
    else:
        ce_attenuation = np.nan
    if np.isfinite(ce_low) and ce_low > EPS and np.isfinite(ce_high):
        ce_retention_ratio = ce_high / ce_low
    else:
        ce_retention_ratio = np.nan
    terminal_mean_abs = mean_over_interval(x, np.abs(ce), END_ET_MIN, 1.0)
    if np.isfinite(terminal_mean_abs) and np.isfinite(robust_peak) and (robust_peak > EPS):
        ce_terminal_relative = terminal_mean_abs / robust_peak
    else:
        ce_terminal_relative = np.nan
    ce_saturation, ce_saturation_pos = find_saturation(x, ce, robust_peak, peak['ce_peak_region_end'], SAT_THRESHOLD_MAIN)
    positive_flag = ce > 0
    ce_positive_runs = count_positive_runs(positive_flag)
    ce_sign_changes = count_sign_changes(ce)
    if len(positive_values) > 1 and np.isfinite(ce_mean_positive) and (abs(ce_mean_positive) > EPS):
        ce_cv_positive = np.std(positive_values, ddof=1) / ce_mean_positive
    else:
        ce_cv_positive = np.nan
    if len(ce) >= 5:
        ce_trend_slope = float(np.polyfit(x, ce, deg=1)[0])
    else:
        ce_trend_slope = np.nan
    return {'n_curve_points': int(len(ce)), 'ET_curve_min': float(np.min(et)), 'ET_curve_max': float(np.max(et)), 'ET_curve_range': float(et_range), 'ce_mean_signed': float(ce_mean_signed), 'ce_mean_positive': ce_mean_positive, 'ce_median_signed': ce_median_signed, 'ce_median_positive': ce_median_positive, 'ce_peak_robust': robust_peak, 'ce_peak_pos_robust': peak['ce_peak_pos_robust'], 'ce_peak_et_robust': peak['ce_peak_et_robust'], 'ce_peak_region_start': peak['ce_peak_region_start'], 'ce_peak_region_end': peak['ce_peak_region_end'], 'ce_peak_top_n': peak['ce_peak_top_n'], 'ce_peak_amplification': peak_amplification, 'ce_positive_integral': positive_integral, 'ce_positive_width': ce_positive_width, 'ce_positive_width_ET': positive_width_et, 'ce_low': ce_low, 'ce_high': ce_high, 'ce_attenuation': ce_attenuation, 'ce_retention_ratio': ce_retention_ratio, 'ce_end_mean': ce_end_mean, 'ce_terminal_relative': ce_terminal_relative, 'ce_saturation': ce_saturation, 'ce_saturation_pos': ce_saturation_pos, 'ce_positive_runs': ce_positive_runs, 'ce_sign_changes': ce_sign_changes, 'ce_cv_positive': ce_cv_positive, 'ce_trend_slope': ce_trend_slope}

def main():
    curves = pd.read_csv(RUN_ROOT / "GAM_curves.csv", dtype={"fua_code": str})
    quality = pd.read_csv(RUN_ROOT / "GAM_model_quality.csv", dtype={"fua_code": str})
    success = quality.loc[quality.status.eq("success")].copy()
    if quality.fua_code.duplicated().any() or set(success.fua_code) != set(curves.fua_code):
        raise ValueError("GAM curves and successful model IDs disagree.")
    curve_rows, metric_rows = [], []
    for code, df in curves.groupby("fua_code", sort=True):
        df = df.sort_values("ET").copy()
        et, fit = df.ET.to_numpy(float), df.fit.to_numpy(float)
        spacing = np.diff(et)
        if len(et) < 10 or not np.isfinite(np.column_stack([et, fit])).all() or (spacing <= 0).any():
            raise ValueError(f"{code}: invalid fitted response.")
        delta = np.median(spacing)
        if np.max(np.abs(spacing - delta)) / delta > MAX_ET_SPACING_REL_DEV:
            raise ValueError(f"{code}: non-uniform ET grid.")
        df["ET_norm"] = (et - et[0]) / (et[-1] - et[0])
        df["CE_raw"] = -np.gradient(fit, et, edge_order=2)
        curve_rows.append(df)
        metric_rows.append({"fua_code": code, **compute_metrics(df, "CE_raw")})
    metrics = pd.DataFrame(metric_rows).merge(success, on="fua_code", validate="one_to_one")
    pd.concat(curve_rows, ignore_index=True).to_csv(RUN_ROOT / "CE_curves.csv", index=False)
    metrics.to_csv(RUN_ROOT / "CE_metrics.csv", index=False)

if __name__ == "__main__":
    main()
