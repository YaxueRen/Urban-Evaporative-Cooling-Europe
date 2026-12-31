import warnings
import numpy as np
import pandas as pd
from patsy import dmatrix, build_design_matrices
from scipy.stats import t as student_t, f as f_distribution
from pyproj import Transformer
from environmental_signatures import (load_reference, OUT, PREDICTOR_GROUPS, NONLINEAR_C, LOG1P_COLS,
                                       BLOCK_SIZE_M as BLOCK_SIZE_METERS, BLOCK_OFFSETS as BLOCK_SHIFTS)

CLIMATE = [f for f, _ in PREDICTOR_GROUPS["C"]]
URBAN = [f for f, _ in PREDICTOR_GROUPS["U"]]
BLUE_GREEN = [f for f, _ in PREDICTOR_GROUPS["V"]]
OTHER_LANDSCAPE = [f for f, _ in PREDICTOR_GROUPS["L"] if f != "UA2018_green_general_AI50_pct"]
QUANTITY = 'UA2018_green_general_area_pct_FUA'
CONFIG = 'UA2018_green_general_AI50_pct'
QUANTITY_KM2 = 'UA2018_green_general_area_km2'
FUA_AREA_REF_KM2 = 'UA9_valid_classified_area_km2'
FUA_AREA_REF_FRACTION = 'UA9_valid_classified_fraction_FUA'
AUXILIARY_PATTERN_FIELDS = [
    ('UA2018_green_general_PD_patch_per_km2', 'Green patch density'),
    ('UA2018_green_general_ED_inner_km_per_km2', 'Green internal edge density'),
]
OUTCOMES = [
    ('ce_mean_signed', 'Mean signed CE'),
    ('ce_peak_pos_robust', 'Robust peak position'),
    ('ce_retention_ratio', 'Retention ratio'),
    ('ce_terminal_relative', 'Terminal relative'),
]
ALL_REQUIRED = CLIMATE + URBAN + BLUE_GREEN + OTHER_LANDSCAPE + [
    QUANTITY, CONFIG, QUANTITY_KM2, FUA_AREA_REF_KM2,
    FUA_AREA_REF_FRACTION,
] + [v for v, _ in AUXILIARY_PATTERN_FIELDS]
MODEL_DF = 4
COVER_STRATA = [('Low cover', .20), ('Medium cover', .50), ('High cover', .80)]
COVER_STRATUM_HALF_WIDTH = .125
SUPPORT_HALF_WIDTH = .14
SUPPORT_MIN_N = 12
PLOT_GRIDSIZE = 51

def prepare_data():
    hq = load_reference(ALL_REQUIRED, [r for r, _ in OUTCOMES])
    if hq[CLIMATE+URBAN+BLUE_GREEN+OTHER_LANDSCAPE+[QUANTITY,QUANTITY_KM2,
                                                    FUA_AREA_REF_KM2,
                                                    FUA_AREA_REF_FRACTION]].isna().sum().sum()>1:
        raise ValueError('Unexpected missing values in quantity and baseline controls')

    if (hq[QUANTITY].le(0)).any() or (hq[FUA_AREA_REF_FRACTION].le(0)).any():
        raise ValueError('Cannot reconstruct FUA area: nonpositive green share / valid-classified fraction')
    area_green = hq[QUANTITY_KM2] / (hq[QUANTITY]/100.0)
    area_ref = hq[FUA_AREA_REF_KM2] / hq[FUA_AREA_REF_FRACTION]
    rel_error = np.abs(area_green-area_ref) / area_ref
    if (rel_error > 0.001).any() or (area_green <= 0).any():
        raise ValueError('FUA area cross-check failed: source denominators disagree')
    hq['derived_FUA_area_km2'] = area_ref

    miss_cols = [CONFIG, 'UA2018_developed_landuse_AI50_pct'] + [col for col, _ in AUXILIARY_PATTERN_FIELDS]
    misscounts = hq[miss_cols].isna().sum()
    hq['primary_AI_missing'] = hq[miss_cols].isna().any(axis=1).astype(float)
    imputed = {}
    for col in miss_cols:
        if hq[col].isna().any():
            val = float(hq[col].median())
            hq[col] = hq[col].fillna(val)
            imputed[col] = val
    if hq[ALL_REQUIRED].isna().any().any():
        raise ValueError('Unresolved covariate missingness')
    if not np.isfinite(hq[ALL_REQUIRED+['derived_FUA_area_km2']].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite covariates found')
    return hq

def spatial_blocks(hq):
    trans = Transformer.from_crs('EPSG:4326','EPSG:3035',always_xy=True)
    x,y = trans.transform(hq.longitude.to_numpy(float),hq.latitude.to_numpy(float))
    blocks=[]; checks=[]
    for i,(dx,dy) in enumerate(BLOCK_SHIFTS,1):
        gx = np.floor((x+dx*BLOCK_SIZE_METERS)/BLOCK_SIZE_METERS).astype(int)
        gy = np.floor((y+dy*BLOCK_SIZE_METERS)/BLOCK_SIZE_METERS).astype(int)
        labels = pd.factorize(pd.Series(list(zip(gx,gy))),sort=True)[0]
        k = len(np.unique(labels))
        if k<40:
            raise ValueError('Too few 300 km spatial blocks for robust covariance')
        values=pd.Series(labels).value_counts()
        checks.append({'shift':i,'n_spatial_blocks':k, 'min_cities':values.min(),
                       'max_cities':values.max(), 'grid_shift_x':dx,'grid_shift_y':dy})
        blocks.append(labels)
    return blocks, pd.DataFrame(checks)

def transform_vector(a, name):
    v = np.asarray(a,float)
    if name in LOG1P_COLS or name=='derived_FUA_area_km2':
        if np.any(v<0):
            raise ValueError(f'log1p() variable is negative: {name}')
        return np.log1p(v)
    return v

def standardized(a, name):
    z=transform_vector(a,name)
    lo,med,hi = np.quantile(z,[.25,.5,.75])
    scale=hi-lo
    if scale<1e-10:
        raise ValueError(f'Degenerate predictor IQR: {name}')
    return (z-med)/scale, med, scale

def bs_basis(values, df=MODEL_DF):
    values=np.asarray(values,float)
    lo,hi=float(values.min()),float(values.max())
    if not np.isfinite([lo,hi]).all() or hi-lo<1e-10:
        raise ValueError('Cannot construct spline on constant variable')
    formula=(f'bs(x, df={df}, degree=3, include_intercept=False, '
             f'lower_bound={lo:.17g}, upper_bound={hi:.17g}) - 1')
    p=dmatrix(formula,{'x':values},return_type='dataframe')
    return np.asarray(p,float),p.design_info

def new_bs(info, values):
    return np.asarray(build_design_matrices([info],{'x':np.asarray(values,float)})[0],float)

def covariate_design(hq):
    n=len(hq)
    parts=[np.ones((n,1))]
    names=['intercept']

    if np.any(hq.primary_AI_missing.to_numpy(float)>0):
        parts.append(hq.primary_AI_missing.to_numpy(float)[:,None])
        names.append('any_original_pattern_missing')
    for col in CLIMATE:
        x,_,_=standardized(hq[col].to_numpy(float),col)
        if col in NONLINEAR_C:

            x=np.clip(x,*np.quantile(x,[.01,.99]))
            B,_=bs_basis(x,df=4)
            parts.append(B)
            names.extend([f'C:{col}:s{k}' for k in range(B.shape[1])])
        else:
            parts.append(x[:,None]);names.append(f'C:{col}')
    for col in URBAN+BLUE_GREEN+OTHER_LANDSCAPE+['derived_FUA_area_km2']:
        x,_,_=standardized(hq[col].to_numpy(float),col)

        parts.append(x[:,None]);names.append(col)
    X=np.column_stack(parts)
    if np.linalg.matrix_rank(X,tol=1e-9) != X.shape[1]:
        raise ValueError('Control matrix rank deficient')
    return X,names

def fit_model(hq, blocks):
    selected_responses=OUTCOMES
    config_name=CONFIG
    model_df=MODEL_DF
    include_interaction=True
    local=hq
    bks=blocks

    X0,names0=covariate_design(local)
    green=local[QUANTITY].to_numpy(float)
    ai=local[config_name].to_numpy(float)
    green_z,green_center,green_scale=standardized(green,QUANTITY)
    ai_z,ai_center,ai_scale=standardized(ai,config_name)
    bg,green_info=bs_basis(green_z,df=model_df)
    ba,ai_info=bs_basis(ai_z,df=model_df)
    interaction=green_z*ai_z
    X=np.column_stack([X0,bg,ba,interaction[:,None]] if include_interaction
                      else [X0,bg,ba])
    if np.linalg.matrix_rank(X,tol=1e-9)!=X.shape[1]:
        raise ValueError(f'Rank-deficient design for {config_name}, df={model_df}')
    k_ai=ba.shape[1]
    ix_ai=np.arange(X0.shape[1]+bg.shape[1],X0.shape[1]+bg.shape[1]+k_ai)
    ix_interaction=X.shape[1]-1 if include_interaction else None
    if include_interaction:
        ix_joint=np.r_[ix_ai,ix_interaction]
    else:
        ix_joint=ix_ai
    outcomes={}
    for response,_ in selected_responses:
        y=local[response].to_numpy(float)
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        resid=y-X@beta
        inv=np.linalg.pinv(X.T@X,rcond=1e-11)
        covs=[];n_blocks=[]
        for labels in bks:
            uniq,lab=np.unique(labels,return_inverse=True)
            G=len(uniq)
            scores=np.zeros((G,X.shape[1]),float)
            np.add.at(scores,lab,X*resid[:,None])
            cv=inv@(scores.T@scores)@inv
            cv*=G/(G-1)*(len(y)-1)/(len(y)-X.shape[1])
            covs.append((cv+cv.T)/2)
            n_blocks.append(G)
        covs=np.asarray(covs)
        q=float(np.quantile(y,.75)-np.quantile(y,.25))
        if q<1e-10:
            raise ValueError(f'Outcome with near-zero IQR: {response}')
        outcomes[response]={
            'beta':beta,'covs':covs,'y_iqr':q,
            'adjusted_R2_QC_only':1.0-(resid@resid)/np.sum((y-y.mean())**2),
        }
    return {
        'hq':local, 'n':len(local), 'blocks':bks,
        'X':X, 'name':config_name, 'df':model_df,
        'green_info':green_info, 'ai_info':ai_info,
        'green_center':green_center,'green_scale':green_scale,
        'ai_center':ai_center,'ai_scale':ai_scale,
        'AI_spline_idx':ix_ai,'AI_joint_idx':ix_joint,
        'interaction_idx':ix_interaction,'p':X.shape[1],
        'include_interaction':include_interaction,
        'tcrit':float(student_t.ppf(.975,min(n_blocks)-1)),
        'dof':int(min(n_blocks)-1),
        'outcomes':outcomes,
    }

def design_contrast(fit, green_value, ai_hi, ai_lo):
    z_g=(float(green_value)-fit['green_center'])/fit['green_scale']
    z_hi=(transform_vector(np.array([ai_hi]),fit['name'])[0]-fit['ai_center'])/fit['ai_scale']
    z_lo=(transform_vector(np.array([ai_lo]),fit['name'])[0]-fit['ai_center'])/fit['ai_scale']
    b_hi=new_bs(fit['ai_info'],[z_hi])[0]
    b_lo=new_bs(fit['ai_info'],[z_lo])[0]
    d=np.zeros(fit['p'],float)
    d[fit['AI_spline_idx']]=b_hi-b_lo
    if fit['include_interaction']:
        d[fit['interaction_idx']]=z_g*(z_hi-z_lo)
    return d

def contrast_estimate(fit,response,green_value,ai_hi,ai_lo):
    d=design_contrast(fit,green_value,ai_hi,ai_lo)
    m=fit['outcomes'][response]
    effect=float(d@m['beta'])
    err=np.sqrt(np.maximum(0,np.einsum('i,kij,j->k',d,m['covs'],d))).max()
    crit=fit['tcrit']
    return {'effect':effect,'SE_max5_shifts':float(err),
            'lower':effect-crit*err,'upper':effect+crit*err,
            'effect_IQR':effect/m['y_iqr'],
            'lower_IQR':(effect-crit*err)/m['y_iqr'],
            'upper_IQR':(effect+crit*err)/m['y_iqr']}

def wald_max_p(fit,response,indices):
    m=fit['outcomes'][response]
    beta=m['beta'][indices]
    q=len(indices)
    vals=[]
    for cov in m['covs']:
        sub=cov[np.ix_(indices,indices)]
        w=float(beta@np.linalg.pinv(sub,rcond=1e-9)@beta/q)
        vals.append(float(f_distribution.sf(max(0.,w),q,fit['dof'])))
    return max(vals), min(vals)

def bh_fdr(pvals):
    v=np.asarray(pvals,float);result=np.full(len(v),np.nan)
    finite=np.where(np.isfinite(v))[0]
    if len(finite):
        order=finite[np.argsort(v[finite])]
        temp=np.minimum.accumulate((v[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1]
        result[order]=np.clip(temp,0,1)
    return result

def cover_strata(hq, config_name=CONFIG):

    area=hq[QUANTITY].to_numpy(float)
    qarea=pd.Series(area).rank(method='average',pct=True).to_numpy(float)
    records=[]
    for name,p in COVER_STRATA:
        chosen=np.abs(qarea-p)<=COVER_STRATUM_HALF_WIDTH
        if np.count_nonzero(chosen)<65:
            raise ValueError(f'Too few real cities in cover stratum {name}')

        if config_name==CONFIG:
            chosen &= hq['primary_AI_missing'].to_numpy(float)==0
        subset=hq.loc[chosen]
        a0,a1=np.quantile(subset[config_name],[.25,.75])
        records.append({'stratum':name,'cover_percentile_target':p,
                        'n_support_cities':len(subset),
                        'fixed_green_cover_pct_FUA':float(np.quantile(area,p)),
                        'AI25_within_cover':float(a0),'AI75_within_cover':float(a1),
                        'AI_contrast_percentage_points':float(a1-a0),
                        'cover_window_quantiles':f'{p-COVER_STRATUM_HALF_WIDTH:.3f}-'
                                                 f'{p+COVER_STRATUM_HALF_WIDTH:.3f}'})
    return pd.DataFrame(records)

def primary_stats(fit,strata,selected_responses):
    records=[]
    for resp,label in selected_responses:
        for _,s in strata.iterrows():
            est=contrast_estimate(fit,resp,s.fixed_green_cover_pct_FUA,
                                  s.AI75_within_cover,s.AI25_within_cover)
            records.append({'response':resp,'response_label':label,
                            'stratum':s.stratum,'fixed_green_cover_pct_FUA':s.fixed_green_cover_pct_FUA,
                            'n_support_cities':int(s.n_support_cities),
                            'AI_low':s.AI25_within_cover,'AI_high':s.AI75_within_cover,
                            'AI_change_pct_points':s.AI_contrast_percentage_points,
                            **est})
    return pd.DataFrame(records)

def test_stats(fit,selected_responses):
    rec=[]
    for resp,label in selected_responses:
        pj,pjbest=wald_max_p(fit,resp,fit['AI_joint_idx'])
        pint,pintbest=wald_max_p(fit,resp,[fit['interaction_idx']]) if fit['include_interaction'] else (np.nan,np.nan)
        rec.append({'response':resp,'response_label':label,
                    'n_cities':fit['n'], 'n_model_parameters':fit['p'],
                    'joint_AI_and_interaction_p_max_shift':pj,
                    'interaction_p_max_shift':pint,
                    'joint_AI_p_min_shift_QC':pjbest,
                    'interaction_p_min_shift_QC':pintbest,
                    'in_sample_adjusted_R2_QC_not_inference':fit['outcomes'][resp]['adjusted_R2_QC_only'],
                    'note':'Exploratory Wald-F with spatial-cluster covariance; not causal; no predictive R2 claim'})
    df=pd.DataFrame(rec)
    df['joint_AI_and_interaction_BH_q_4_outcomes']=bh_fdr(df['joint_AI_and_interaction_p_max_shift'])
    df['interaction_BH_q_4_outcomes']=bh_fdr(df['interaction_p_max_shift'])
    return df

def empirical_rank(values, newvalues):
    v=np.sort(np.asarray(values,float))
    q=np.searchsorted(v,np.asarray(newvalues,float),side='right')/len(v)
    return q

def surface_grid(fit,response,gridsize=PLOT_GRIDSIZE):
    hq=fit['hq']
    area=hq[QUANTITY].to_numpy(float)
    ai=hq[fit['name']].to_numpy(float)
    ai_valid=hq['primary_AI_missing'].eq(0).to_numpy() if fit['name']==CONFIG else np.ones(len(hq),bool)
    area=area[ai_valid];ai=ai[ai_valid]
    qcover=np.quantile(area,[.1,.9]); qai=np.quantile(ai,[.1,.9])
    green_grid=np.linspace(*qcover,gridsize)
    ai_grid=np.linspace(*qai,gridsize)
    xrank=pd.Series(area).rank(pct=True).to_numpy(float)
    yrank=pd.Series(ai).rank(pct=True).to_numpy(float)
    raw_effect=np.full((gridsize,gridsize),np.nan)
    support=np.zeros((gridsize,gridsize),int)
    baseai=np.full(gridsize,np.nan)
    for i,x in enumerate(green_grid):
        xr=float(empirical_rank(area,[x])[0])
        local=np.abs(xrank-xr)<=COVER_STRATUM_HALF_WIDTH
        if local.sum()>=65:
            baseai[i]=float(np.median(ai[local]))
        for j,y in enumerate(ai_grid):
            yr=float(empirical_rank(ai,[y])[0])
            n=int(np.sum((np.abs(xrank-xr)<=SUPPORT_HALF_WIDTH)&
                         (np.abs(yrank-yr)<=SUPPORT_HALF_WIDTH)))
            support[j,i]=n
            if n>=SUPPORT_MIN_N and np.isfinite(baseai[i]):
                d=design_contrast(fit,x,y,baseai[i])
                raw_effect[j,i]=float(d@fit['outcomes'][response]['beta']) / fit['outcomes'][response]['y_iqr']
    records=[]
    for i,x in enumerate(green_grid):
        for j,y in enumerate(ai_grid):
            records.append({'response':response,'green_cover_pct_FUA':x,
                            'green_AI50_pct':y,'AI_reference_local_median_pct':baseai[i],
                            'n_2d_neighborhood':support[j,i],
                            'has_empirical_joint_support':np.isfinite(raw_effect[j,i]),
                            'conditional_CE_difference_in_outcome_IQR':raw_effect[j,i]})
    return green_grid,ai_grid,raw_effect,support,pd.DataFrame(records)

def main():
    hq = prepare_data()
    blocks, _ = spatial_blocks(hq)
    fit = fit_model(hq, blocks)
    strata = cover_strata(hq)
    OUT.mkdir(parents=True, exist_ok=True)
    primary_stats(fit, strata, OUTCOMES).to_csv(OUT / "green_configuration_contrasts.csv", index=False)
    test_stats(fit, OUTCOMES).to_csv(OUT / "green_configuration_tests.csv", index=False)
    pd.concat([surface_grid(fit, response)[-1] for response, _ in OUTCOMES], ignore_index=True).to_csv(
        OUT / "green_configuration_surfaces.csv", index=False)

if __name__ == "__main__":
    main()
