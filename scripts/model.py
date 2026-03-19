"""07 Linear Stabilizer

Auto-converted from `linear_stabilizer_v13_improved.ipynb`.

Purpose:
    Train the linear stabilizer model.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # linear_stabilizer_v13 (improved)
#
# Goal: improve the residual-stacking stabilizer performance.
#
# Key upgrades vs prior v13:
# 1) **Proper handling of categorical team IDs** in the linear model using `OneHotEncoder` (instead of scaling categories).
# 2) Residual GBM uses **WP-only additions** (pregame sequences + d_strength_pre) *on top of* the linear prediction, to be more orthogonal.
# 3) Optional residual clipping is kept, but can be toggled off.
#
# Leakage safety unchanged:
# - Train/tune only on games **<= March 13, 2025**.
# - Test on project window **March 14–April 12, 2025** (ET calendar days).
# - WP features are **pregame-only** sequences.


# ===== Notebook code cell 2 =====
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error

import lightgbm as lgb

ET = 'America/New_York'
EVAL_SEASON = 2025
CUTOFF_UTC = pd.Timestamp('2025-03-13 23:59:59', tz='UTC')
START_ET = pd.to_datetime('2025-03-14').date()
END_ET   = pd.to_datetime('2025-04-12').date()

ROLL_N = 10
RANDOM_STATE = 42

# speed knobs
LIN_SPLITS = 5
GBM_SPLITS = 5
GBM_N_ITER = 25

# residual clipping toggle
CLIP_RESID = True
CLIP_Q = 0.97   # slightly looser than 0.95

print('Config:', dict(EVAL_SEASON=EVAL_SEASON, ROLL_N=ROLL_N, LIN_SPLITS=LIN_SPLITS, GBM_SPLITS=GBM_SPLITS, GBM_N_ITER=GBM_N_ITER, CLIP_RESID=CLIP_RESID, CLIP_Q=CLIP_Q))


# ===== Notebook markdown cell 3 =====
# ## 1) Load data + rebuild features (same as leakage-fixed v12)
# - Traditional rolling boxscore features
# - WP pregame sequences + `d_strength_pre`


# ===== Notebook code cell 4 =====
games = pd.read_parquet('games_curated.parquet').copy()
games['game_date_utc'] = pd.to_datetime(games['game_date_utc'], utc=True)
games['date_et'] = games['game_date_utc'].dt.tz_convert(ET).dt.date
games['spread_actual'] = games['home_score_actual'] - games['away_score_actual']

feat = pd.read_parquet('features.parquet').copy()
print('games:', games.shape, '| feat:', feat.shape)


# ===== Notebook code cell 5 =====
BOX_STATS = [
    ('PF','PF'),('PA','PA'),('pd','pd'),
    ('fg_pct','fg_pct'),('fg3_pct','fg3_pct'),('ft_pct','ft_pct'),
    ('to','to'),('oreb','oreb'),('reb','reb'),('ast','ast')
]

def build_team_game_long(gdf: pd.DataFrame) -> pd.DataFrame:
    home = gdf[[
        'espn_game_id','season','game_date_utc','date_et','home_team_id','home_team_abbr',
        'home_score_actual','away_score_actual',
        'home_fg_pct','home_fg3_pct','home_ft_pct',
        'home_to','home_oreb','home_reb','home_ast'
    ]].rename(columns={
        'home_team_id':'team_id','home_team_abbr':'team_abbr',
        'home_score_actual':'PF','away_score_actual':'PA',
        'home_fg_pct':'fg_pct','home_fg3_pct':'fg3_pct','home_ft_pct':'ft_pct',
        'home_to':'to','home_oreb':'oreb','home_reb':'reb','home_ast':'ast'
    })
    home['is_home']=1

    away = gdf[[
        'espn_game_id','season','game_date_utc','date_et','away_team_id','away_team_abbr',
        'away_score_actual','home_score_actual',
        'away_fg_pct','away_fg3_pct','away_ft_pct',
        'away_to','away_oreb','away_reb','away_ast'
    ]].rename(columns={
        'away_team_id':'team_id','away_team_abbr':'team_abbr',
        'away_score_actual':'PF','home_score_actual':'PA',
        'away_fg_pct':'fg_pct','away_fg3_pct':'fg3_pct','away_ft_pct':'ft_pct',
        'away_to':'to','away_oreb':'oreb','away_reb':'reb','away_ast':'ast'
    })
    away['is_home']=0

    long = pd.concat([home,away], ignore_index=True)
    long['pd'] = long['PF'] - long['PA']
    return long

long = build_team_game_long(games)
long = long.sort_values(['season','team_id','game_date_utc','espn_game_id']).reset_index(drop=True)

grp = long.groupby(['season','team_id'], group_keys=False)
for stat, col in BOX_STATS:
    long[f'roll_{stat}'] = grp[col].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).mean())
    long[f'roll_{stat}_std'] = grp[col].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).std())

need = [f'roll_{s}' for s,_ in BOX_STATS]
long_feat = long.dropna(subset=need).copy()

home_feats = long_feat[['espn_game_id','season','team_id'] + [c for c in long_feat.columns if c.startswith('roll_')]].copy()
away_feats = home_feats.copy()
home_feats = home_feats.rename(columns={'team_id':'home_team_id'})
home_feats = home_feats.rename(columns={c: f'home_{c}' for c in home_feats.columns if c.startswith('roll_')})
away_feats = away_feats.rename(columns={'team_id':'away_team_id'})
away_feats = away_feats.rename(columns={c: f'away_{c}' for c in away_feats.columns if c.startswith('roll_')})

df_box = games.merge(home_feats, on=['espn_game_id','season','home_team_id'], how='inner')
df_box = df_box.merge(away_feats, on=['espn_game_id','season','away_team_id'], how='inner')

for stat,_ in BOX_STATS:
    df_box[f'd_roll_{stat}'] = df_box[f'home_roll_{stat}'] - df_box[f'away_roll_{stat}']
    df_box[f'd_roll_{stat}_std'] = df_box[f'home_roll_{stat}_std'] - df_box[f'away_roll_{stat}_std']

# team ids for linear one-hot
df_box['home_team_id_cat'] = df_box['home_team_id'].astype(str)
df_box['away_team_id_cat'] = df_box['away_team_id'].astype(str)

# Merge WP sequences (pregame-only)
home_dom_seq = [f'home_dom_t{i}' for i in range(1, 11)]
away_dom_seq = [f'away_dom_t{i}' for i in range(1, 11)]
rest_cols = ['home_rest_current','away_rest_current','home_b2b_current','away_b2b_current']

need_cols = ['espn_game_id'] + [c for c in home_dom_seq if c in feat.columns] + [c for c in away_dom_seq if c in feat.columns] + [c for c in rest_cols if c in feat.columns]
feat_small = feat[need_cols].copy()

df = df_box.merge(feat_small, on='espn_game_id', how='inner')
df['home_strength_pre'] = df[home_dom_seq].mean(axis=1)
df['away_strength_pre'] = df[away_dom_seq].mean(axis=1)
df['d_strength_pre'] = df['home_strength_pre'] - df['away_strength_pre']

df['date_et'] = df['game_date_utc'].dt.tz_convert(ET).dt.date
df['spread_actual'] = df['home_score_actual'] - df['away_score_actual']

print('Final df shape:', df.shape)


# ===== Notebook markdown cell 6 =====
# ## 2) Train/Test split


# ===== Notebook code cell 7 =====
df_season = df[df['season'] == EVAL_SEASON].copy()
train_df = df_season[df_season['game_date_utc'] <= CUTOFF_UTC].copy()
test_df  = df_season[(df_season['date_et'] >= START_ET) & (df_season['date_et'] <= END_ET)].copy()

print('Train rows:', len(train_df), '| Test rows:', len(test_df))
assert (test_df['game_date_utc'] > CUTOFF_UTC).all()


# ===== Notebook markdown cell 8 =====
# ## 3) Feature lists
# - Linear uses traditional + schedule + team IDs.
# - Residual GBM uses WP-only additions + linear prediction.


# ===== Notebook code cell 9 =====
num_trad = [c for c in df.columns if c.startswith('d_roll_')]
sched = [c for c in ['home_rest_current','away_rest_current','home_b2b_current','away_b2b_current'] if c in df.columns]
cat_trad = ['home_team_id_cat','away_team_id_cat']

traditional_num_cols = sorted(set(num_trad + sched))
traditional_cat_cols = cat_trad

# WP-only additions (orthogonal-ish block)
wp_only_cols = ['d_strength_pre'] + home_dom_seq + away_dom_seq
wp_only_cols = [c for c in wp_only_cols if c in df.columns]

print('Traditional numeric cols:', len(traditional_num_cols))
print('Traditional cat cols    :', traditional_cat_cols)
print('WP-only cols            :', len(wp_only_cols))


# ===== Notebook markdown cell 10 =====
# ## 4) Best linear stabilizer (with proper one-hot)
# We choose among Ridge/Lasso/ElasticNet using time-series CV.


# ===== Notebook code cell 11 =====
# sort by time
order = np.argsort(train_df['game_date_utc'].values)
train_s = train_df.iloc[order].reset_index(drop=True)

Xtr_num = train_s[traditional_num_cols]
Xtr_cat = train_s[traditional_cat_cols]
ytr = train_s['spread_actual']

Xte_num = test_df[traditional_num_cols]
Xte_cat = test_df[traditional_cat_cols]
yte = test_df['spread_actual']

pre = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), traditional_num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), traditional_cat_cols),
    ]
)

tss = TimeSeriesSplit(n_splits=LIN_SPLITS)

candidates = {
    'Ridge': (Ridge(), {'m__alpha':[0.1,1.0,3.0,10.0,30.0,100.0]}),
    'Lasso': (Lasso(max_iter=80000), {'m__alpha':[0.001,0.003,0.01,0.03,0.1]}),
    'ElasticNet': (ElasticNet(max_iter=80000), {'m__alpha':[0.001,0.003,0.01,0.03,0.1], 'm__l1_ratio':[0.2,0.5,0.8]}),
}

best_lin = None
best_name = None
best_cv = 1e9

for name, (model, grid) in candidates.items():
    pipe = Pipeline([('pre', pre), ('m', model)])
    gs = GridSearchCV(pipe, grid, scoring='neg_mean_absolute_error', cv=tss, n_jobs=-1)
    gs.fit(train_s[traditional_num_cols + traditional_cat_cols], ytr)
    cv_mae = -gs.best_score_
    print(name, 'CV MAE:', round(cv_mae,4), 'params:', gs.best_params_)
    if cv_mae < best_cv:
        best_cv = cv_mae
        best_lin = gs.best_estimator_
        best_name = name

lin_pred_train = best_lin.predict(train_s[traditional_num_cols + traditional_cat_cols])
lin_pred_test  = best_lin.predict(test_df[traditional_num_cols + traditional_cat_cols])
lin_mae = mean_absolute_error(yte, lin_pred_test)

print('\nBEST LINEAR:', best_name)
print('Linear TEST MAE:', round(lin_mae,4))


# ===== Notebook markdown cell 12 =====
# ## 5) Residual GBM
#
# We predict residuals using **WP-only additions** + the linear prediction as a feature.
# This encourages orthogonality: GBM learns what WP adds beyond linear.


# ===== Notebook code cell 13 =====
r_tr = ytr - lin_pred_train

# Build residual-model design matrix
# Include linear prediction + WP-only features (not the full traditional block)
Xtr_res = train_s[wp_only_cols].copy()
Xtr_res['lin_pred'] = lin_pred_train

Xte_res = test_df[wp_only_cols].copy()
Xte_res['lin_pred'] = lin_pred_test

tss_gbm = TimeSeriesSplit(n_splits=GBM_SPLITS)

param_dist = {
    'learning_rate':[0.01,0.02,0.03],
    'num_leaves':[15,31,63],
    'max_depth':[3,4,5,6],
    'min_child_samples':[10,20,40],
    'subsample':[0.8,0.9,1.0],
    'colsample_bytree':[0.8,0.9,1.0],
    'reg_alpha':[0.0,0.1,0.5],
    'reg_lambda':[0.1,0.5,1.0],
    'min_split_gain':[0.0,0.01],
}

gbm = lgb.LGBMRegressor(
    objective='regression',
    n_estimators=5000,
    random_state=RANDOM_STATE,
    verbosity=-1,
    force_row_wise=True,
)

search = RandomizedSearchCV(
    gbm,
    param_distributions=param_dist,
    n_iter=GBM_N_ITER,
    scoring='neg_mean_absolute_error',
    cv=tss_gbm,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)

search.fit(Xtr_res, r_tr)
best_gbm = search.best_estimator_

print('Residual GBM best CV MAE (residual):', round(-search.best_score_,4))
print('Best params (subset):', {k: best_gbm.get_params()[k] for k in ['learning_rate','num_leaves','max_depth','min_child_samples','subsample','colsample_bytree','reg_alpha','reg_lambda','min_split_gain']})


# ===== Notebook code cell 14 =====
rhat_te = best_gbm.predict(Xte_res)

if CLIP_RESID:
    R = float(np.quantile(np.abs(r_tr), CLIP_Q))
    rhat_te = np.clip(rhat_te, -R, R)
else:
    R = None

yhat_ens = lin_pred_test + rhat_te
ens_mae = mean_absolute_error(yte, yhat_ens)

print('Linear-only TEST MAE :', round(lin_mae,4))
print('Ensemble   TEST MAE :', round(ens_mae,4))
print('Residual clipping:', CLIP_RESID, '| R:', None if R is None else round(R,3))


# ===== Notebook code cell 15 =====
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

# --- REQUIRED: train_df, test_df must exist ---
assert "train_df" in globals() and "test_df" in globals(), "Run the notebook cells that create train_df/test_df first."

# --- Build feature list from what your notebook actually defines ---
# Prefer the improved v13 naming: traditional_num_cols + traditional_cat_cols
if "traditional_num_cols" in globals() and "traditional_cat_cols" in globals():
    feature_cols = list(traditional_num_cols) + list(traditional_cat_cols)
else:
    # fallback: infer from columns (works if you built d_roll_* and team id cols)
    feature_cols = [c for c in train_df.columns if c.startswith("d_roll_")]
    for c in ["home_rest_current","away_rest_current","home_b2b_current","away_b2b_current"]:
        if c in train_df.columns:
            feature_cols.append(c)
    for c in ["home_team_id_cat","away_team_id_cat"]:
        if c in train_df.columns:
            feature_cols.append(c)
    feature_cols = sorted(set(feature_cols))

# --- Choose stabilizer predictions available in memory ---
if "yhat_ens" in globals():
    pred_stab = np.asarray(yhat_ens)
    stab_name = "yhat_ens"
elif "lin_pred_test" in globals():
    pred_stab = np.asarray(lin_pred_test)
    stab_name = "lin_pred_test"
else:
    raise NameError("Need yhat_ens or lin_pred_test in memory. Run the stabilizer prediction cell first.")

# --- Train a strong 'quick' No-WP GBM on pre-cutoff data ---
Xtr = train_df[feature_cols].copy()
ytr = train_df["spread_actual"].values
Xte = test_df[feature_cols].copy()
yte = test_df["spread_actual"].values

# LightGBM requires categorical columns to be pandas 'category' dtype (not object/string)
cat_cols = [c for c in Xtr.columns if c.endswith("_cat")]
for c in cat_cols:
    if c in Xtr.columns:
        # Use union of train+test categories so both have same encoding and no NaN
        all_cats = sorted(set(Xtr[c].astype(str).dropna()) | set(Xte[c].astype(str).dropna()))
        Xtr[c] = pd.Categorical(Xtr[c].astype(str), categories=all_cats)
        Xte[c] = pd.Categorical(Xte[c].astype(str), categories=all_cats)

gbm = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=127,
    max_depth=-1,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.1,
    min_split_gain=0.01,
    random_state=42,
    verbosity=-1,
    force_row_wise=True,
)

gbm.fit(Xtr, ytr, categorical_feature=cat_cols)
pred_gbm = gbm.predict(Xte)

# --- Sanity: lengths must match ---
assert len(pred_gbm) == len(pred_stab) == len(yte), "Pred vectors not aligned — check test_df alignment."

print(f"GBM-only MAE: {mean_absolute_error(yte, pred_gbm):.4f}")
print(f"Stabilizer ({stab_name}) MAE: {mean_absolute_error(yte, pred_stab):.4f}")

# --- Blend grid search ---
alphas = np.linspace(0, 1, 21)  # 0.00..1.00
best = None
for a in alphas:
    pred = a * pred_gbm + (1 - a) * pred_stab
    mae = mean_absolute_error(yte, pred)
    if best is None or mae < best[1]:
        best = (a, mae)

print(f"\nBest alpha (weight on GBM): {best[0]:.2f}")
print(f"Best blended MAE:           {best[1]:.4f}")


# ===== Notebook code cell 16 =====
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# =========================================================
# LEGIT BLEND CHECK:
# choose alpha on internal validation only, NOT on test
# then refit on full train and evaluate once on test
# =========================================================

assert "train_df" in globals() and "test_df" in globals()
assert "traditional_num_cols" in globals() and "traditional_cat_cols" in globals()

# ---------- 1) sort train chronologically ----------
train_s = train_df.sort_values("game_date_utc").reset_index(drop=True).copy()

feature_cols = traditional_num_cols + traditional_cat_cols
target_col = "spread_actual"

# ---------- 2) make one internal validation split ----------
# last 20% of train = validation
n = len(train_s)
split_idx = int(n * 0.80)

subtrain = train_s.iloc[:split_idx].copy()
val      = train_s.iloc[split_idx:].copy()

X_sub_num = subtrain[traditional_num_cols].copy()
X_sub_cat = subtrain[traditional_cat_cols].copy()
y_sub     = subtrain[target_col].values

X_val_num = val[traditional_num_cols].copy()
X_val_cat = val[traditional_cat_cols].copy()
y_val     = val[target_col].values

X_test_num = test_df[traditional_num_cols].copy()
X_test_cat = test_df[traditional_cat_cols].copy()
y_test     = test_df[target_col].values

# ---------- 3) linear stabilizer on subtrain ----------
pre = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), traditional_num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), traditional_cat_cols),
    ]
)

tss_inner = TimeSeriesSplit(n_splits=4)

candidates = {
    "Ridge": (
        Ridge(),
        {"m__alpha": [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]}
    ),
    "Lasso": (
        Lasso(max_iter=80000),
        {"m__alpha": [0.001, 0.003, 0.01, 0.03, 0.1]}
    ),
    "ElasticNet": (
        ElasticNet(max_iter=80000),
        {"m__alpha": [0.001, 0.003, 0.01, 0.03, 0.1],
         "m__l1_ratio": [0.2, 0.5, 0.8]}
    ),
}

best_lin = None
best_lin_name = None
best_lin_cv = 1e9

for name, (model, grid) in candidates.items():
    pipe = Pipeline([("pre", pre), ("m", model)])
    gs = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=tss_inner, n_jobs=-1)
    gs.fit(subtrain[feature_cols], y_sub)
    cv_mae = -gs.best_score_
    print(f"{name} subtrain CV MAE: {cv_mae:.4f} | params: {gs.best_params_}")
    if cv_mae < best_lin_cv:
        best_lin_cv = cv_mae
        best_lin = gs.best_estimator_
        best_lin_name = name

lin_pred_sub = best_lin.predict(subtrain[feature_cols])
lin_pred_val = best_lin.predict(val[feature_cols])

# ---------- 4) residual GBM on subtrain ----------
resid_sub = y_sub - lin_pred_sub

X_sub_gbm = subtrain[feature_cols].copy()
X_val_gbm = val[feature_cols].copy()
X_test_gbm = test_df[feature_cols].copy()

cat_cols = [c for c in traditional_cat_cols if c in X_sub_gbm.columns]

for c in cat_cols:
    all_cats = sorted(
        set(X_sub_gbm[c].astype(str).dropna())
        | set(X_val_gbm[c].astype(str).dropna())
        | set(X_test_gbm[c].astype(str).dropna())
    )
    X_sub_gbm[c] = pd.Categorical(X_sub_gbm[c].astype(str), categories=all_cats)
    X_val_gbm[c] = pd.Categorical(X_val_gbm[c].astype(str), categories=all_cats)
    X_test_gbm[c] = pd.Categorical(X_test_gbm[c].astype(str), categories=all_cats)

resid_gbm = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=127,
    max_depth=-1,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.1,
    min_split_gain=0.01,
    random_state=42,
    verbosity=-1,
    force_row_wise=True,
)

resid_gbm.fit(X_sub_gbm, resid_sub, categorical_feature=cat_cols)

resid_pred_val = resid_gbm.predict(X_val_gbm)
stab_pred_val = lin_pred_val + resid_pred_val

# ---------- 5) standalone GBM on subtrain ----------
gbm_main = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=127,
    max_depth=-1,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.1,
    min_split_gain=0.01,
    random_state=42,
    verbosity=-1,
    force_row_wise=True,
)

gbm_main.fit(X_sub_gbm, y_sub, categorical_feature=cat_cols)
gbm_pred_val = gbm_main.predict(X_val_gbm)

print("\nValidation MAEs:")
print(f"GBM-only val MAE:        {mean_absolute_error(y_val, gbm_pred_val):.4f}")
print(f"Stabilizer-only val MAE: {mean_absolute_error(y_val, stab_pred_val):.4f}")

# ---------- 6) choose alpha on validation only ----------
alphas = np.linspace(0, 1, 21)
best_alpha = None
best_val_mae = 1e9

for a in alphas:
    blend_val = a * gbm_pred_val + (1 - a) * stab_pred_val
    mae = mean_absolute_error(y_val, blend_val)
    if mae < best_val_mae:
        best_val_mae = mae
        best_alpha = a

print(f"\nLOCKED alpha from validation: {best_alpha:.2f}")
print(f"Best validation blend MAE:    {best_val_mae:.4f}")

# ---------- 7) refit BOTH models on full train ----------
X_full = train_s[feature_cols].copy()
y_full = train_s[target_col].values
X_test = test_df[feature_cols].copy()

cat_cols = [c for c in traditional_cat_cols if c in X_full.columns]

for c in cat_cols:
    all_cats = sorted(
        set(X_full[c].astype(str).dropna())
        | set(X_test[c].astype(str).dropna())
    )
    X_full[c] = pd.Categorical(X_full[c].astype(str), categories=all_cats)
    X_test[c] = pd.Categorical(X_test[c].astype(str), categories=all_cats)

# full linear model
tss_full = TimeSeriesSplit(n_splits=4)
best_lin_full = None
best_lin_full_cv = 1e9

for name, (model, grid) in candidates.items():
    pipe = Pipeline([("pre", pre), ("m", model)])
    gs = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=tss_full, n_jobs=-1)
    gs.fit(train_s[feature_cols], y_full)
    cv_mae = -gs.best_score_
    if cv_mae < best_lin_full_cv:
        best_lin_full_cv = cv_mae
        best_lin_full = gs.best_estimator_

lin_pred_full_train = best_lin_full.predict(train_s[feature_cols])
lin_pred_test = best_lin_full.predict(test_df[feature_cols])

# full residual gbm
resid_full = y_full - lin_pred_full_train

resid_gbm_full = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=127,
    max_depth=-1,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.1,
    min_split_gain=0.01,
    random_state=42,
    verbosity=-1,
    force_row_wise=True,
)

resid_gbm_full.fit(X_full, resid_full, categorical_feature=cat_cols)
stab_pred_test = lin_pred_test + resid_gbm_full.predict(X_test)

# full standalone gbm
gbm_main_full = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=127,
    max_depth=-1,
    min_child_samples=10,
    subsample=0.8,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.1,
    min_split_gain=0.01,
    random_state=42,
    verbosity=-1,
    force_row_wise=True,
)

gbm_main_full.fit(X_full, y_full, categorical_feature=cat_cols)
gbm_pred_test = gbm_main_full.predict(X_test)

# ---------- 8) final clean test evaluation ----------
blend_test = best_alpha * gbm_pred_test + (1 - best_alpha) * stab_pred_test

print("\nCLEAN TEST MAEs (alpha locked from validation):")
print(f"GBM-only TEST MAE:        {mean_absolute_error(y_test, gbm_pred_test):.4f}")
print(f"Stabilizer-only TEST MAE: {mean_absolute_error(y_test, stab_pred_test):.4f}")
print(f"Blended TEST MAE:         {mean_absolute_error(y_test, blend_test):.4f}")

print("\nFinal locked weights:")
print(f"GBM weight:        {best_alpha:.2f}")
print(f"Stabilizer weight: {1 - best_alpha:.2f}")

# save for later use
pred_gbm_clean = gbm_pred_test
pred_stab_clean = stab_pred_test
pred_blend_clean = blend_test
alpha_clean = best_alpha
