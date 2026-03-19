"""06 Model V12 Boxscore Vs Wp

Auto-converted from `model_v12_boxscore_vs_wp_leakage_fixed.ipynb`.

Purpose:
    Compare WP-based modeling against traditional box score features using a leakage-fixed setup.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # model_v12_boxscore_vs_wp (LEAKAGE-FIXED)
#
# ## Purpose
# Leakage-safe ablation + tuning to test whether **WP-derived pregame strength** helps vs a strong **traditional (boxscore) LightGBM** model.
#
# ### Key leakage fix
# - We **DO NOT** use `home_dominance` / `away_dominance` (current-game WP AUC). Those are post-game.
# - WP features are **pregame-only**: `home_dom_t1..t10`, `away_dom_t1..t10` and a derived pregame strength gap `d_strength_pre`.
#
# ### Evaluation
# - Season: `season=2025` (2024–25).
# - Train/tune: games **<= March 13, 2025** (UTC).
# - Test: project window **March 14–April 12 inclusive** using **America/New_York** calendar days.
#
# ### Models
# 1) **No-WP Traditional**: rolling boxscore features (PF/PA/PD + shooting + TO/REB/AST), schedule (rest/b2b), team IDs.
# 2) **WP + Traditional**: same + WP pregame sequences + `d_strength_pre` (SOS context baked via opponent pregame strength).


# ===== Notebook code cell 2 =====
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

import lightgbm as lgb

ET = 'America/New_York'
EVAL_SEASON = 2025
CUTOFF_UTC = pd.Timestamp('2025-03-13 23:59:59', tz='UTC')
START_ET = pd.to_datetime('2025-03-14').date()
END_ET   = pd.to_datetime('2025-04-12').date()

ROLL_N = 10

# Tuning controls (adjust if slow)
RANDOM_STATE = 42
N_ITER = 25
N_SPLITS = 5

print('Config:', dict(EVAL_SEASON=EVAL_SEASON, ROLL_N=ROLL_N, N_ITER=N_ITER, N_SPLITS=N_SPLITS, START_ET=str(START_ET), END_ET=str(END_ET)))


# ===== Notebook markdown cell 3 =====
# ## 1) Load inputs
# - `games_curated.parquet`
# - `features.parquet` (WP sequences + rest/b2b sequences)


# ===== Notebook code cell 4 =====
games = pd.read_parquet('games_curated.parquet').copy()
games['game_date_utc'] = pd.to_datetime(games['game_date_utc'], utc=True)
games['date_et'] = games['game_date_utc'].dt.tz_convert(ET).dt.date
games['spread_actual'] = games['home_score_actual'] - games['away_score_actual']

feat = pd.read_parquet('features.parquet').copy()

print('games:', games.shape, '| feat:', feat.shape)
print(games.groupby('season')['game_date_utc'].agg(['min','max','count']).sort_index().tail(6))


# ===== Notebook markdown cell 5 =====
# ## 2) Build traditional rolling boxscore features (NO WP)
# Rolling mean/std over last `ROLL_N` games per team within season, shifted by 1 to prevent leakage.


# ===== Notebook code cell 6 =====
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
print('Team-game rows with full rolling history:', len(long_feat), 'of', len(long))

# Merge rolling features back to game rows
home_feats = long_feat[['espn_game_id','season','team_id'] + [c for c in long_feat.columns if c.startswith('roll_')]].copy()
away_feats = home_feats.copy()

home_feats = home_feats.rename(columns={'team_id':'home_team_id'})
home_feats = home_feats.rename(columns={c: f'home_{c}' for c in home_feats.columns if c.startswith('roll_')})
away_feats = away_feats.rename(columns={'team_id':'away_team_id'})
away_feats = away_feats.rename(columns={c: f'away_{c}' for c in away_feats.columns if c.startswith('roll_')})

df_box = games.merge(home_feats, on=['espn_game_id','season','home_team_id'], how='inner')
df_box = df_box.merge(away_feats, on=['espn_game_id','season','away_team_id'], how='inner')

# Matchup differences
for stat,_ in BOX_STATS:
    df_box[f'd_roll_{stat}'] = df_box[f'home_roll_{stat}'] - df_box[f'away_roll_{stat}']
    df_box[f'd_roll_{stat}_std'] = df_box[f'home_roll_{stat}_std'] - df_box[f'away_roll_{stat}_std']

# Team IDs as categorical
df_box['home_team_id_cat'] = df_box['home_team_id'].astype('category')
df_box['away_team_id_cat'] = df_box['away_team_id'].astype('category')

print('Games with boxscore rolling features:', df_box.shape)


# ===== Notebook markdown cell 7 =====
# ## 3) Merge WP pregame sequences + build SOS context (pregame-only)
#
# We ONLY use:
# - `home_dom_t1..t10`, `away_dom_t1..t10` (previous games)
# - pregame strength proxies: `home_strength_pre`, `away_strength_pre`
# - `d_strength_pre = home_strength_pre - away_strength_pre`
#
# **We do NOT use** `home_dominance` / `away_dominance` (current game).


# ===== Notebook code cell 8 =====
home_dom_seq = [f'home_dom_t{i}' for i in range(1, 11)]
away_dom_seq = [f'away_dom_t{i}' for i in range(1, 11)]
rest_cols = ['home_rest_current','away_rest_current','home_b2b_current','away_b2b_current']

need_cols = ['espn_game_id'] + [c for c in home_dom_seq if c in feat.columns] + [c for c in away_dom_seq if c in feat.columns] + [c for c in rest_cols if c in feat.columns]
feat_small = feat[need_cols].copy()

df = df_box.merge(feat_small, on='espn_game_id', how='inner')

# Pregame WP strength + SOS context (opponent pregame strength)
df['home_strength_pre'] = df[home_dom_seq].mean(axis=1)
df['away_strength_pre'] = df[away_dom_seq].mean(axis=1)
df['d_strength_pre'] = df['home_strength_pre'] - df['away_strength_pre']

df['date_et'] = df['game_date_utc'].dt.tz_convert(ET).dt.date
df['spread_actual'] = df['home_score_actual'] - df['away_score_actual']

print('Final modeling df:', df.shape)

# Sanity: ensure leaky columns are absent
for c in ['home_dominance','away_dominance','d_dom_adj','home_dom_adj','away_dom_adj']:
    if c in df.columns:
        print('WARNING: leaky column present:', c)


# ===== Notebook markdown cell 9 =====
# ## 4) Train/Test split (leakage-safe)
# - Train/tune: `game_date_utc <= March 13, 2025` (UTC)
# - Test: `date_et` in `[March 14, 2025, April 12, 2025]`


# ===== Notebook code cell 10 =====
df_season = df[df['season'] == EVAL_SEASON].copy()
train_df = df_season[df_season['game_date_utc'] <= CUTOFF_UTC].copy()
test_df  = df_season[(df_season['date_et'] >= START_ET) & (df_season['date_et'] <= END_ET)].copy()

print('Train rows:', len(train_df), '| Test rows:', len(test_df))
assert (test_df['game_date_utc'] > CUTOFF_UTC).all(), 'Leakage risk: test contains games not after cutoff'


# ===== Notebook markdown cell 11 =====
# ## 5) Feature sets
# Traditional tries to do as well as possible without WP.


# ===== Notebook code cell 12 =====
# Traditional (No-WP): all d_roll_* features + schedule + team IDs
traditional_cols = [c for c in df.columns if c.startswith('d_roll_')]
for c in ['home_rest_current','away_rest_current','home_b2b_current','away_b2b_current']:
    if c in df.columns:
        traditional_cols.append(c)
traditional_cols += ['home_team_id_cat','away_team_id_cat']
traditional_cols = sorted(set(traditional_cols))

# WP model adds only pregame WP sequences + pregame strength gap
wp_cols_model = sorted(set(traditional_cols + ['d_strength_pre'] + home_dom_seq + away_dom_seq))

print('No-WP feature count:', len(traditional_cols))
print('WP feature count   :', len(wp_cols_model))


# ===== Notebook markdown cell 13 =====
# ## 6) Tuning + evaluation (TimeSeriesSplit within pre-cutoff)
#
# We sort by date and use TimeSeriesSplit to avoid time shuffling.
#
# If runtime is too long:
# - set `N_ITER=10` and/or `N_SPLITS=3`.


# ===== Notebook code cell 14 =====
param_dist = {
    'learning_rate': [0.01, 0.02, 0.03, 0.05],
    'num_leaves': [31, 63, 127],
    'max_depth': [-1, 4, 5, 6],
    'min_child_samples': [5, 10, 20],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'reg_alpha': [0.0, 0.1, 0.5],
    'reg_lambda': [0.0, 0.1, 0.5],
    'min_split_gain': [0.0, 0.01],
}

def tune_and_eval(Xtr, ytr, Xte, yte, label):
    base = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=2500,
        random_state=RANDOM_STATE,
        verbosity=-1,
        force_row_wise=True,
    )

    order = np.argsort(train_df['game_date_utc'].values)
    Xtr_s = Xtr.iloc[order].reset_index(drop=True)
    ytr_s = ytr.iloc[order].reset_index(drop=True)

    tss = TimeSeriesSplit(n_splits=N_SPLITS)
    search = RandomizedSearchCV(
        base,
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring='neg_mean_absolute_error',
        cv=tss,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )

    cat_cols = [c for c in Xtr_s.columns if c.endswith('_cat')]
    search.fit(Xtr_s, ytr_s, categorical_feature=cat_cols)

    best = search.best_estimator_
    cv_mae = -search.best_score_
    pred = best.predict(Xte)
    test_mae = mean_absolute_error(yte, pred)

    print('\n====', label, '====')
    print('Best CV MAE:', round(cv_mae, 4))
    print('TEST MAE   :', round(test_mae, 4))
    print('Best params (subset):', {k: best.get_params()[k] for k in ['learning_rate','num_leaves','max_depth','min_child_samples','subsample','colsample_bytree','reg_alpha','reg_lambda','min_split_gain']})
    return best, cv_mae, test_mae

ytr = train_df['spread_actual']
yte = test_df['spread_actual']

Xtr_trad = train_df[traditional_cols].copy()
Xte_trad = test_df[traditional_cols].copy()

Xtr_wp = train_df[wp_cols_model].copy()
Xte_wp = test_df[wp_cols_model].copy()

print('Missingness mean (No-WP train/test):', float(Xtr_trad.isna().mean().mean()), float(Xte_trad.isna().mean().mean()))
print('Missingness mean (WP    train/test):', float(Xtr_wp.isna().mean().mean()), float(Xte_wp.isna().mean().mean()))


# ===== Notebook code cell 15 =====
best_trad, cv_mae_trad, test_mae_trad = tune_and_eval(Xtr_trad, ytr, Xte_trad, yte, label='No-WP (Traditional)')
best_wp, cv_mae_wp, test_mae_wp = tune_and_eval(Xtr_wp, ytr, Xte_wp, yte, label='WP (Pregame-only) + Traditional')

print('\n--- FINAL SUMMARY (Project window) ---')
print(f'No-WP MAE : {test_mae_trad:.4f}')
print(f'WP   MAE  : {test_mae_wp:.4f}')
print(f'Delta (No-WP - WP): {(test_mae_trad - test_mae_wp):.4f}  (positive => WP helps)')
