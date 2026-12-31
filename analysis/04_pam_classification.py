from pathlib import Path
import os
import numpy as np
import pandas as pd

YEAR = os.environ.get("ET_YEAR", "2018")
RUN_ROOT = Path(os.environ.get("ET_OUTPUT_ROOT", Path("reproduced") / YEAR))

import warnings
from scipy.spatial.distance import cdist

ID = "fua_code"
R2 = "r_sq"
FEATURES = ["ce_mean_signed", "ce_peak_pos_robust", "ce_retention_ratio", "ce_terminal_relative"]
R2_MIN = 0.5
FINAL_K = 3
MAX_SWAP_ITER = 100
PAM_IMPROVEMENT_TOL = 1e-10
EPS = 1e-12
INPUT = Path(os.environ.get("ET_CE_METRICS", RUN_ROOT / "CE_metrics.csv"))
OUT_DIR = RUN_ROOT / "classification"

def fit_robust_scaler(X):
    median = np.median(X, axis=0)
    q25 = np.quantile(X, 0.25, axis=0)
    q75 = np.quantile(X, 0.75, axis=0)
    iqr = q75 - q25
    if np.any(~np.isfinite(iqr)) or np.any(iqr <= 0):
        raise ValueError(f'Nonpositive / missing IQR(s): {iqr}')
    return (median, iqr, q25, q75)

def transform(X, median, iqr):
    return (X - median[None, :]) / iqr[None, :]

def assign_to_medoids(D_to_medoids):
    return np.argmin(D_to_medoids, axis=1).astype(int)

def pam_build_swap(D, k, max_swaps=MAX_SWAP_ITER, tol=PAM_IMPROVEMENT_TOL):
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    if D.ndim != 2 or D.shape != (n, n) or (not 2 <= k < n):
        raise ValueError(f'Invalid dissimilarities or k: {D.shape}, k={k}')
    if not np.isfinite(D).all() or (D < -1e-12).any():
        raise ValueError('Non-finite or negative distance encountered')
    medoids = [int(np.argmin(D.sum(axis=0)))]
    nearest = D[:, medoids[0]].copy()
    for _ in range(1, k):
        cost = np.minimum(D, nearest[:, None]).sum(axis=0)
        cost[medoids] = np.inf
        new_medoid = int(np.argmin(cost))
        medoids.append(new_medoid)
        nearest = np.minimum(nearest, D[:, new_medoid])
    swap_count = 0
    for _ in range(max_swaps):
        dm = D[:, medoids]
        nearest_pos = np.argmin(dm, axis=1)
        d1 = dm[np.arange(n), nearest_pos]
        d2 = np.partition(dm, 1, axis=1)[:, 1]
        candidates = np.setdiff1d(np.arange(n), medoids)
        dc = D[:, candidates]
        base = np.sum(np.minimum(dc, d1[:, None]) - d1[:, None], axis=0)
        best_gain = -tol
        best_out = None
        best_in = None
        for j in range(k):
            rows = np.flatnonzero(nearest_pos == j)
            dr = dc[rows, :]
            extra = np.sum(np.minimum(dr, d2[rows, None]) - np.minimum(dr, d1[rows, None]), axis=0)
            gains = base + extra
            hpos = int(np.argmin(gains))
            if gains[hpos] < best_gain:
                best_gain = float(gains[hpos])
                best_out = j
                best_in = int(candidates[hpos])
        if best_in is None:
            break
        medoids[best_out] = best_in
        swap_count += 1
    else:
        warnings.warn(f'PAM k={k}: swap iteration limit reached; inspect convergence')
    medoids = np.asarray(medoids, dtype=int)
    labels = assign_to_medoids(D[:, medoids])
    objective = float(D[np.arange(n), medoids[labels]].sum())
    return (medoids, labels, objective, swap_count)

def sort_clusters_by_peak_position(medoids, D, X_scaled):
    order = np.lexsort((X_scaled[medoids, 0], X_scaled[medoids, 1]))
    medoids_sorted = np.asarray(medoids)[order]
    labels_sorted = assign_to_medoids(D[:, medoids_sorted])
    return (medoids_sorted, labels_sorted)

def silhouette_per_city(D, labels):
    D = np.asarray(D, float)
    labels = np.asarray(labels, int)
    n = len(labels)
    if D.shape != (n, n):
        raise ValueError('Distance / label shape mismatch')
    a = np.zeros(n, dtype=float)
    b = np.full(n, np.inf, dtype=float)
    for c in np.unique(labels):
        ix = np.flatnonzero(labels == c)
        mean_to_c = D[:, ix].sum(axis=1)
        in_c = labels == c
        if len(ix) > 1:
            a[in_c] = mean_to_c[in_c] / (len(ix) - 1)
        b[~in_c] = np.minimum(b[~in_c], mean_to_c[~in_c] / len(ix))
    den = np.maximum(a, b)
    result = np.divide(b - a, den, out=np.zeros(n), where=den > 0)
    for c in np.unique(labels):
        if np.sum(labels == c) == 1:
            result[labels == c] = 0.0
    return result

def fit_pam(D, X_scaled, k):
    medoids, _, objective, swaps = pam_build_swap(D, k)
    medoids, labels = sort_clusters_by_peak_position(medoids, D, X_scaled)
    sil = silhouette_per_city(D, labels)
    sizes = np.bincount(labels, minlength=k)
    return {'k': k, 'medoids': medoids, 'labels': labels, 'objective': objective, 'n_swaps': swaps, 'silhouettes': sil, 'mean_silhouette': float(sil.mean()), 'fraction_negative_silhouette': float((sil < 0).mean()), 'min_cluster_size': int(sizes.min()), 'max_cluster_size': int(sizes.max()), 'sizes': sizes}

def display_order(fit, hq):

    labels = fit["labels"]
    keys = [(hq.loc[labels == c, FEATURES[1]].median(),
             hq.loc[labels == c, FEATURES[2]].median(),
             -hq.loc[labels == c, FEATURES[0]].median(), c)
            for c in range(fit["k"])]
    order = [x[-1] for x in sorted(keys)]
    mapping = {c: i + 1 for i, c in enumerate(order)}
    return order, mapping

def main():
    data = (pd.read_excel(INPUT, sheet_name="city_metrics", dtype={ID: str}) if INPUT.suffix.lower() == ".xlsx" else pd.read_csv(INPUT, dtype={ID: str})).sort_values(ID).reset_index(drop=True)
    if R2 not in data and "r_sq_DEM20" in data:
        data = data.rename(columns={"r_sq_DEM20": R2})
    if data[ID].duplicated().any() or data[ID].isna().any():
        raise ValueError("Invalid FUA IDs.")
    if "ce_method" in data and not data.ce_method.str.lower().eq("raw").all():
        raise ValueError("Input must contain primary CE metrics.")
    if not np.isfinite(data[[R2] + FEATURES].to_numpy(float)).all():
        raise ValueError("Non-finite classification inputs.")
    reference = data[R2] >= R2_MIN
    hq = data.loc[reference].reset_index(drop=True)
    med, iqr, q25, q75 = fit_robust_scaler(hq[FEATURES].to_numpy(float))
    X = transform(hq[FEATURES].to_numpy(float), med, iqr)
    fit = fit_pam(cdist(X, X, metric="cityblock"), X, FINAL_K)
    order, mapping = display_order(fit, hq)
    mids = fit["medoids"]
    scaled = transform(data[FEATURES].to_numpy(float), med, iqr)
    distances = cdist(scaled, X[mids], metric="cityblock")
    nearest = np.argmin(distances, axis=1)
    if not np.array_equal(nearest[reference.to_numpy()], fit["labels"]):
        raise ValueError("Fixed-medoid labels disagree with reference fit.")
    first, second = np.sort(distances, axis=1)[:, :2].T
    result = data.assign(cluster=[mapping[c] for c in nearest],
                         used_to_define_archetypes=reference,
                         distance_to_medoid=first, distance_to_second_medoid=second,
                         assignment_margin=second-first,
                         is_medoid=data[ID].isin(hq.iloc[mids][ID]))
    result["cluster_label"] = "C" + result.cluster.astype(str)
    for j, feature in enumerate(FEATURES):
        result[feature + "_robust_z"] = scaled[:, j]
    for c in range(FINAL_K):
        result[f"distance_to_C{mapping[c]}"] = distances[:, c]
    result["silhouette"] = result[ID].map(dict(zip(hq[ID], fit["silhouettes"])))
    medoids = hq.iloc[mids[order]][[ID, R2] + FEATURES].copy()
    medoids.insert(0, "cluster", range(1, FINAL_K + 1))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_DIR / "city_classification.csv", index=False)
    result.loc[reference].to_csv(OUT_DIR / "reference_cities.csv", index=False)
    medoids.to_csv(OUT_DIR / "medoids.csv", index=False)
    pd.DataFrame(dict(feature=FEATURES, median=med, IQR=iqr, q25=q25, q75=q75)).to_csv(
        OUT_DIR / "robust_scaling.csv", index=False)
    print(f"{len(result)} classified cities; {len(hq)} reference cities.")

if __name__ == "__main__":
    main()
