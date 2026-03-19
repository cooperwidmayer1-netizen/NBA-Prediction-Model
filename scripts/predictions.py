"""08 Model 14 Predictions

Auto-converted from `model_14_predictions.ipynb`.

Purpose:
    Run the ensemble / prediction pipeline and generate 2025-26 sanity-check outputs.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # model_14 — 2025–26 retuned sanity check
#
# This notebook uses the **same perfected model family** as the clean late-stage pipeline:
# - a tuned **No-WP LightGBM** on traditional rolling-difference features
# - a tuned **linear stabilizer** on the same traditional block
# - a tuned **residual LightGBM** on `lin_pred + WP pregame-only features`
# - a **validation-locked blend** of the standalone GBM and the stabilizer ensemble
#
# The goal here is not to invent a new model. It is to **retune the same model on 2025–26** and then test it on the held-out sanity-check window:
# - **Train / tune universe:** 2025–26 games strictly before **2026-02-20**
# - **Held-out test window:** ET dates **2026-02-20 through 2026-03-10 inclusive**
#
# Inputs expected in the same folder as this notebook:
# - `games_curated_2025_26.parquet`
# - `pbp_curated_2025_26.parquet`
# - `schedule_2025_26.csv`


# ===== Notebook code cell 2 =====
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

ET = 'America/New_York'
DATA_DIR = Path('.')

GAMES_PATH = DATA_DIR / 'games_curated_2025_26.parquet'
PBP_PATH = DATA_DIR / 'pbp_curated_2025_26.parquet'
SCHEDULE_PATH = DATA_DIR / 'schedule_2025_26.csv'

SEQ_LEN = 10
ROLL_N = 10
RANDOM_STATE = 42
VAL_FRAC = 0.20

TRAIN_END_ET = pd.Timestamp('2026-02-19').date()
TEST_START_ET = pd.Timestamp('2026-02-20').date()
TEST_END_ET = pd.Timestamp('2026-03-10').date()

# search sizes — raise if you want a heavier run
MAIN_GBM_N_ITER = 20
RESID_GBM_N_ITER = 12
MAIN_GBM_CV_SPLITS = 4
LIN_CV_SPLITS = 4
RESID_CV_SPLITS = 4

print({
    'TRAIN_END_ET': str(TRAIN_END_ET),
    'TEST_START_ET': str(TEST_START_ET),
    'TEST_END_ET': str(TEST_END_ET),
    'SEQ_LEN': SEQ_LEN,
    'ROLL_N': ROLL_N,
    'MAIN_GBM_N_ITER': MAIN_GBM_N_ITER,
    'RESID_GBM_N_ITER': RESID_GBM_N_ITER,
})


# ===== Notebook markdown cell 3 =====
# ## 1) Load the 2025–26 curated files


# ===== Notebook code cell 4 =====
assert GAMES_PATH.exists(), f'Missing file: {GAMES_PATH}'
assert PBP_PATH.exists(), f'Missing file: {PBP_PATH}'

games = pd.read_parquet(GAMES_PATH).copy()
pbp = pd.read_parquet(PBP_PATH, columns=['espn_game_id', 'sequence_num', 'home_wp']).copy()

if SCHEDULE_PATH.exists():
    schedule = pd.read_csv(SCHEDULE_PATH).copy()
    print('schedule:', schedule.shape)
else:
    schedule = pd.DataFrame()
    print('schedule_2025_26.csv not found — optional schedule section will be skipped.')

games['espn_game_id'] = games['espn_game_id'].astype(str)
pbp['espn_game_id'] = pbp['espn_game_id'].astype(str)

games['game_date_utc'] = pd.to_datetime(games['game_date_utc'], utc=True)
games['date_et'] = games['game_date_utc'].dt.tz_convert(ET).dt.date
games['game_date_et_ts'] = pd.to_datetime(games['date_et'])

games['spread_actual'] = games['home_score_actual'] - games['away_score_actual']
games['total_actual'] = games['home_score_actual'] + games['away_score_actual']
if 'combined_oreb_actual' in games.columns:
    games['oreb_actual'] = games['combined_oreb_actual']

print('games:', games.shape, '| pbp:', pbp.shape)
print('ET date range:', games['date_et'].min(), '->', games['date_et'].max())
if 'season_label' in games.columns:
    print('season_label:', sorted(games['season_label'].dropna().unique().tolist()))


# ===== Notebook markdown cell 5 =====
# ## 2) Recompute leakage-safe WP dominance from PBP


# ===== Notebook code cell 6 =====
def compute_dominance_for_group(group: pd.DataFrame) -> pd.Series:
    wp = group.sort_values('sequence_num')['home_wp'].dropna().values
    n = len(wp)
    if n < 2:
        return pd.Series({'home_dominance': np.nan, 'pbp_play_count': n})
    auc = float(np.trapz(wp, np.linspace(0, 1, n)))
    return pd.Series({'home_dominance': auc, 'pbp_play_count': n})

dominance = (
    pbp.groupby('espn_game_id', sort=False)
       .apply(compute_dominance_for_group)
       .reset_index()
)
dominance['away_dominance'] = 1.0 - dominance['home_dominance']

print('dominance rows:', len(dominance))
print('missing home_dominance:', int(dominance['home_dominance'].isna().sum()))
print(dominance[['home_dominance','away_dominance','pbp_play_count']].describe().round(4))


# ===== Notebook markdown cell 7 =====
# ## 3) Build WP sequence features (pregame-only)


# ===== Notebook code cell 8 =====
base = games.merge(dominance, on='espn_game_id', how='inner').copy()
base = base.dropna(subset=['home_dominance']).reset_index(drop=True)

home_rows = base[[
    'espn_game_id','season','game_date_utc','date_et','game_date_et_ts',
    'home_team_abbr','home_team_id','home_dominance'
]].rename(columns={
    'home_team_abbr':'team_abbr',
    'home_team_id':'team_id',
    'home_dominance':'team_dominance'
}).copy()
home_rows['was_home'] = 1

away_rows = base[[
    'espn_game_id','season','game_date_utc','date_et','game_date_et_ts',
    'away_team_abbr','away_team_id','away_dominance'
]].rename(columns={
    'away_team_abbr':'team_abbr',
    'away_team_id':'team_id',
    'away_dominance':'team_dominance'
}).copy()
away_rows['was_home'] = 0

team_log = (
    pd.concat([home_rows, away_rows], ignore_index=True)
      .sort_values(['season','team_id','game_date_utc','espn_game_id'])
      .reset_index(drop=True)
)
team_log['rest_days'] = team_log.groupby(['season','team_id'])['game_date_et_ts'].diff().dt.days.fillna(7)
team_log['rest_days'] = team_log['rest_days'].clip(lower=1, upper=14)
team_log['back_to_back'] = (team_log['rest_days'] == 1).astype(int)

team_groups = {
    team: grp.sort_values(['game_date_utc','espn_game_id']).reset_index(drop=True)
    for team, grp in team_log.groupby('team_abbr')
}

def get_last_n(team: str, before_date: pd.Timestamp, seq_len: int):
    if team not in team_groups:
        return np.full(seq_len, np.nan), np.full(seq_len, np.nan), np.zeros(seq_len), False
    past = team_groups[team]
    past = past[past['game_date_et_ts'] < before_date]
    recent = past.tail(seq_len)
    complete = len(recent) >= seq_len
    dom = recent['team_dominance'].values
    rest = recent['rest_days'].values
    b2b = recent['back_to_back'].values
    if len(dom) < seq_len:
        pad = seq_len - len(dom)
        dom = np.concatenate([np.full(pad, np.nan), dom])
        rest = np.concatenate([np.full(pad, np.nan), rest])
        b2b = np.concatenate([np.zeros(pad), b2b])
    return dom, rest, b2b, complete

def current_rest_and_b2b(team: str, before_date: pd.Timestamp):
    if team not in team_groups:
        return 7, 0
    past = team_groups[team]
    past = past[past['game_date_et_ts'] < before_date]
    if len(past) == 0:
        return 7, 0
    last_date = past['game_date_et_ts'].iloc[-1]
    rest = int((before_date - last_date).days)
    rest = min(max(rest, 1), 14)
    b2b = 1 if rest == 1 else 0
    return rest, b2b

seq_rows = []
for _, row in base.iterrows():
    before_date = row['game_date_et_ts']
    h_dom, h_rest, h_b2b, h_ok = get_last_n(row['home_team_abbr'], before_date, SEQ_LEN)
    a_dom, a_rest, a_b2b, a_ok = get_last_n(row['away_team_abbr'], before_date, SEQ_LEN)
    h_rest_cur, h_b2b_cur = current_rest_and_b2b(row['home_team_abbr'], before_date)
    a_rest_cur, a_b2b_cur = current_rest_and_b2b(row['away_team_abbr'], before_date)

    entry = {'espn_game_id': row['espn_game_id']}
    for t, idx in enumerate(range(SEQ_LEN - 1, -1, -1), start=1):
        entry[f'home_dom_t{t}'] = h_dom[idx]
        entry[f'home_rest_t{t}'] = h_rest[idx]
        entry[f'home_b2b_t{t}'] = h_b2b[idx]
        entry[f'away_dom_t{t}'] = a_dom[idx]
        entry[f'away_rest_t{t}'] = a_rest[idx]
        entry[f'away_b2b_t{t}'] = a_b2b[idx]
    entry['home_rest_current'] = h_rest_cur
    entry['away_rest_current'] = a_rest_cur
    entry['home_b2b_current'] = h_b2b_cur
    entry['away_b2b_current'] = a_b2b_cur
    entry['home_seq_complete'] = h_ok
    entry['away_seq_complete'] = a_ok
    seq_rows.append(entry)

feat_seq = pd.DataFrame(seq_rows)
print('feat_seq:', feat_seq.shape)
print('complete sequence rows:', int((feat_seq['home_seq_complete'] & feat_seq['away_seq_complete']).sum()))


# ===== Notebook markdown cell 9 =====
# ## 4) Build traditional rolling-difference features (same structure as v12/v13)


# ===== Notebook code cell 10 =====
BOX_STATS = [
    ('PF', 'PF'), ('PA', 'PA'), ('pd', 'pd'),
    ('fg_pct', 'fg_pct'), ('fg3_pct', 'fg3_pct'), ('ft_pct', 'ft_pct'),
    ('to', 'to'), ('oreb', 'oreb'), ('reb', 'reb'), ('ast', 'ast')
]

def build_team_game_long(gdf: pd.DataFrame) -> pd.DataFrame:
    home = gdf[[
        'espn_game_id','season','game_date_utc','date_et','game_date_et_ts','home_team_id','home_team_abbr',
        'home_score_actual','away_score_actual',
        'home_fg_pct','home_fg3_pct','home_ft_pct',
        'home_to','home_oreb','home_reb','home_ast'
    ]].rename(columns={
        'home_team_id':'team_id','home_team_abbr':'team_abbr',
        'home_score_actual':'PF','away_score_actual':'PA',
        'home_fg_pct':'fg_pct','home_fg3_pct':'fg3_pct','home_ft_pct':'ft_pct',
        'home_to':'to','home_oreb':'oreb','home_reb':'reb','home_ast':'ast'
    })
    home['is_home'] = 1

    away = gdf[[
        'espn_game_id','season','game_date_utc','date_et','game_date_et_ts','away_team_id','away_team_abbr',
        'away_score_actual','home_score_actual',
        'away_fg_pct','away_fg3_pct','away_ft_pct',
        'away_to','away_oreb','away_reb','away_ast'
    ]].rename(columns={
        'away_team_id':'team_id','away_team_abbr':'team_abbr',
        'away_score_actual':'PF','home_score_actual':'PA',
        'away_fg_pct':'fg_pct','away_fg3_pct':'fg3_pct','away_ft_pct':'ft_pct',
        'away_to':'to','away_oreb':'oreb','away_reb':'reb','away_ast':'ast'
    })
    away['is_home'] = 0

    long = pd.concat([home, away], ignore_index=True)
    long['pd'] = long['PF'] - long['PA']
    return long

long = build_team_game_long(base)
long = long.sort_values(['season','team_id','game_date_utc','espn_game_id']).reset_index(drop=True)
grp = long.groupby(['season','team_id'], group_keys=False)

for stat, col in BOX_STATS:
    long[f'roll_{stat}'] = grp[col].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).mean())
    long[f'roll_{stat}_std'] = grp[col].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).std())

need_roll = [f'roll_{s}' for s, _ in BOX_STATS]
long_feat = long.dropna(subset=need_roll).copy()

home_feats = long_feat[['espn_game_id', 'season', 'team_id'] + [c for c in long_feat.columns if c.startswith('roll_')]].copy()
away_feats = home_feats.copy()

home_feats = home_feats.rename(columns={'team_id':'home_team_id'})
home_feats = home_feats.rename(columns={c: f'home_{c}' for c in home_feats.columns if c.startswith('roll_')})
away_feats = away_feats.rename(columns={'team_id':'away_team_id'})
away_feats = away_feats.rename(columns={c: f'away_{c}' for c in away_feats.columns if c.startswith('roll_')})

df_box = base.merge(home_feats, on=['espn_game_id','season','home_team_id'], how='inner')
df_box = df_box.merge(away_feats, on=['espn_game_id','season','away_team_id'], how='inner')

for stat, _ in BOX_STATS:
    df_box[f'd_roll_{stat}'] = df_box[f'home_roll_{stat}'] - df_box[f'away_roll_{stat}']
    df_box[f'd_roll_{stat}_std'] = df_box[f'home_roll_{stat}_std'] - df_box[f'away_roll_{stat}_std']

df_box['home_team_id_cat'] = df_box['home_team_id'].astype('category')
df_box['away_team_id_cat'] = df_box['away_team_id'].astype('category')

print('df_box:', df_box.shape)
print('games with full rolling history:', len(df_box))


# ===== Notebook markdown cell 11 =====
# ## 5) Merge the two feature blocks and create the final modeling frame


# ===== Notebook code cell 12 =====
home_dom_seq = [f'home_dom_t{i}' for i in range(1, SEQ_LEN + 1)]
away_dom_seq = [f'away_dom_t{i}' for i in range(1, SEQ_LEN + 1)]
rest_cols = ['home_rest_current','away_rest_current','home_b2b_current','away_b2b_current']

need_cols = ['espn_game_id'] + home_dom_seq + away_dom_seq + rest_cols + ['home_seq_complete','away_seq_complete']
feat_small = feat_seq[need_cols].copy()

df = df_box.merge(feat_small, on='espn_game_id', how='inner').copy()
df = df[df['home_seq_complete'] & df['away_seq_complete']].copy()

df['home_strength_pre'] = df[home_dom_seq].mean(axis=1)
df['away_strength_pre'] = df[away_dom_seq].mean(axis=1)
df['d_strength_pre'] = df['home_strength_pre'] - df['away_strength_pre']

df['date_et'] = df['game_date_utc'].dt.tz_convert(ET).dt.date
df['game_date_et_ts'] = pd.to_datetime(df['date_et'])
df['spread_actual'] = df['home_score_actual'] - df['away_score_actual']

df = df.sort_values(['game_date_utc','espn_game_id']).reset_index(drop=True)

print('final df:', df.shape)
print('date range:', df['date_et'].min(), '->', df['date_et'].max())
print('rows after full-history filters:', len(df))

for c in ['home_dominance','away_dominance','home_dom_adj','away_dom_adj','d_dom_adj']:
    if c in df.columns:
        print('WARNING — leaky current-game column still present:', c)


# ===== Notebook code cell 13 =====
leaky_cols = [
    'home_dominance', 'away_dominance',
    'home_dom_adj', 'away_dom_adj', 'd_dom_adj'
]

drop_now = [c for c in leaky_cols if c in df.columns]
if drop_now:
    df = df.drop(columns=drop_now).copy()
    print("Dropped leaky current-game columns:", drop_now)
else:
    print("No leaky current-game columns found.")


# ===== Notebook code cell 14 =====
for c in ['home_dominance', 'away_dominance', 'home_dom_adj', 'away_dom_adj', 'd_dom_adj']:
    assert c not in df.columns, f"Leaky column still present: {c}"


# ===== Notebook markdown cell 15 =====
# ## 6) Train / test split for the 2025–26 sanity check


# ===== Notebook code cell 16 =====
train_df = df[df['date_et'] <= TRAIN_END_ET].copy()
test_df = df[(df['date_et'] >= TEST_START_ET) & (df['date_et'] <= TEST_END_ET)].copy()

print('train rows:', len(train_df))
print('test rows :', len(test_df))
print('train range:', train_df['date_et'].min(), '->', train_df['date_et'].max())
print('test range :', test_df['date_et'].min(), '->', test_df['date_et'].max())

assert len(train_df) > 0, 'No train rows found.'
assert len(test_df) > 0, 'No test rows found.'
assert train_df['date_et'].max() < test_df['date_et'].min(), 'Train/test leakage by date.'


# ===== Notebook markdown cell 17 =====
# ## 7) Primitive baseline for context


# ===== Notebook code cell 18 =====
team_hist = long.sort_values(['season','team_id','game_date_utc','espn_game_id']).copy()

# precompute cumulative pregame means for simple PF/PA baseline
team_hist['n_prev'] = team_hist.groupby(['season','team_id']).cumcount()
for stat in ['PF','PA']:
    csum = team_hist.groupby(['season','team_id'])[stat].cumsum() - team_hist[stat]
    team_hist[f'avg_{stat}_pre'] = np.where(team_hist['n_prev'] > 0, csum / team_hist['n_prev'], np.nan)

base_simple = team_hist[['espn_game_id','season','team_id','avg_PF_pre','avg_PA_pre']].copy()

home_simple = base_simple.rename(columns={'team_id':'home_team_id','avg_PF_pre':'home_avg_PF_pre','avg_PA_pre':'home_avg_PA_pre'})
away_simple = base_simple.rename(columns={'team_id':'away_team_id','avg_PF_pre':'away_avg_PF_pre','avg_PA_pre':'away_avg_PA_pre'})

baseline_df = df[['espn_game_id','home_team_id','away_team_id','spread_actual']].merge(home_simple, on=['espn_game_id','home_team_id'], how='left')
baseline_df = baseline_df.merge(away_simple, on=['espn_game_id','away_team_id'], how='left')
baseline_df['pred_spread_baseline'] = (
    (baseline_df['home_avg_PF_pre'] - baseline_df['away_avg_PA_pre'])
    - (baseline_df['away_avg_PF_pre'] - baseline_df['home_avg_PA_pre'])
)

baseline_test = baseline_df[baseline_df['espn_game_id'].isin(test_df['espn_game_id'])].dropna(subset=['pred_spread_baseline']).copy()
primitive_mae = mean_absolute_error(baseline_test['spread_actual'], baseline_test['pred_spread_baseline'])
print('Primitive baseline TEST MAE:', round(primitive_mae, 4))


# ===== Notebook markdown cell 19 =====
# ## 8) Feature blocks for the perfected model


# ===== Notebook code cell 20 =====
num_trad = [c for c in df.columns if c.startswith('d_roll_')]
sched_cols = [c for c in ['home_rest_current','away_rest_current','home_b2b_current','away_b2b_current'] if c in df.columns]
cat_trad = ['home_team_id_cat','away_team_id_cat']

traditional_num_cols = sorted(set(num_trad + sched_cols))
traditional_cat_cols = [c for c in cat_trad if c in df.columns]
wp_only_cols = [c for c in (['d_strength_pre'] + home_dom_seq + away_dom_seq) if c in df.columns]

print('traditional numeric:', len(traditional_num_cols))
print('traditional categorical:', traditional_cat_cols)
print('wp-only block:', len(wp_only_cols))


# ===== Notebook markdown cell 21 =====
# ## 9) Internal validation split inside the pre-2/20 training set


# ===== Notebook code cell 22 =====
train_s = train_df.sort_values(['game_date_utc','espn_game_id']).reset_index(drop=True).copy()

split_idx = int(len(train_s) * (1 - VAL_FRAC))
subtrain = train_s.iloc[:split_idx].copy()
val = train_s.iloc[split_idx:].copy()

print('subtrain rows:', len(subtrain))
print('val rows     :', len(val))
print('subtrain end :', subtrain['date_et'].max())
print('val range    :', val['date_et'].min(), '->', val['date_et'].max())


# ===== Notebook markdown cell 23 =====
# ## 10) Helper functions for tuning / fitting


# ===== Notebook code cell 24 =====
main_param_dist = {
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

resid_param_dist = {
    'learning_rate': [0.01, 0.02, 0.03],
    'num_leaves': [15, 31, 63],
    'max_depth': [3, 4, 5, 6],
    'min_child_samples': [10, 20, 40],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'reg_alpha': [0.0, 0.1, 0.5],
    'reg_lambda': [0.1, 0.5, 1.0],
    'min_split_gain': [0.0, 0.01],
}

def align_categoricals(Xtr: pd.DataFrame, Xother: pd.DataFrame, cat_cols):
    Xtr = Xtr.copy()
    Xother = Xother.copy()
    for c in cat_cols:
        if c in Xtr.columns:
            cats = sorted(set(Xtr[c].astype(str).dropna()) | set(Xother[c].astype(str).dropna()))
            Xtr[c] = pd.Categorical(Xtr[c].astype(str), categories=cats)
            Xother[c] = pd.Categorical(Xother[c].astype(str), categories=cats)
    return Xtr, Xother

def tune_main_gbm(train_part: pd.DataFrame, feature_num_cols, feature_cat_cols, n_iter=MAIN_GBM_N_ITER, cv_splits=MAIN_GBM_CV_SPLITS):
    X = train_part[feature_num_cols + feature_cat_cols].copy()
    y = train_part['spread_actual'].values
    for c in feature_cat_cols:
        if c in X.columns:
            X[c] = X[c].astype('category')
    base = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=3000,
        random_state=RANDOM_STATE,
        verbosity=-1,
        force_row_wise=True,
    )
    tss = TimeSeriesSplit(n_splits=cv_splits)
    search = RandomizedSearchCV(
        base,
        param_distributions=main_param_dist,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=tss,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X, y, categorical_feature=feature_cat_cols)
    return search.best_estimator_, -search.best_score_, search.best_params_

def tune_linear_model(train_part: pd.DataFrame, num_cols, cat_cols, cv_splits=LIN_CV_SPLITS):
    pre = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ])
    tss = TimeSeriesSplit(n_splits=cv_splits)
    candidates = {
        'Ridge': (Ridge(), {'m__alpha':[0.1,1.0,3.0,10.0,30.0,100.0]}),
        'Lasso': (Lasso(max_iter=80000), {'m__alpha':[0.001,0.003,0.01,0.03,0.1]}),
        'ElasticNet': (ElasticNet(max_iter=80000), {'m__alpha':[0.001,0.003,0.01,0.03,0.1], 'm__l1_ratio':[0.2,0.5,0.8]}),
    }
    best_name = None
    best_est = None
    best_cv = 1e9
    X = train_part[num_cols + cat_cols].copy()
    y = train_part['spread_actual'].values
    for name, (model, grid) in candidates.items():
        pipe = Pipeline([('pre', pre), ('m', model)])
        gs = GridSearchCV(pipe, grid, scoring='neg_mean_absolute_error', cv=tss, n_jobs=-1)
        gs.fit(X, y)
        cv_mae = -gs.best_score_
        print(name, 'CV MAE:', round(cv_mae, 4), '| params:', gs.best_params_)
        if cv_mae < best_cv:
            best_cv = cv_mae
            best_est = gs.best_estimator_
            best_name = name
    return best_name, best_est, best_cv

def tune_resid_gbm(train_part: pd.DataFrame, resid_target: np.ndarray, wp_cols, lin_pred_train: np.ndarray, n_iter=RESID_GBM_N_ITER, cv_splits=RESID_CV_SPLITS):
    X = train_part[wp_cols].copy()
    X['lin_pred'] = lin_pred_train
    y = resid_target
    gbm = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=5000,
        random_state=RANDOM_STATE,
        verbosity=-1,
        force_row_wise=True,
    )
    tss = TimeSeriesSplit(n_splits=cv_splits)
    search = RandomizedSearchCV(
        gbm,
        param_distributions=resid_param_dist,
        n_iter=n_iter,
        scoring='neg_mean_absolute_error',
        cv=tss,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X, y)
    return search.best_estimator_, -search.best_score_, search.best_params_


# ===== Notebook markdown cell 25 =====
# ## 11) Tune the perfected model on subtrain, lock alpha on validation


# ===== Notebook code cell 26 =====
# --- standalone No-WP GBM on subtrain ---
main_gbm_sub, main_cv_mae_sub, main_best_params_sub = tune_main_gbm(
    subtrain,
    traditional_num_cols,
    traditional_cat_cols,
)

X_sub_main = subtrain[traditional_num_cols + traditional_cat_cols].copy()
X_val_main = val[traditional_num_cols + traditional_cat_cols].copy()
X_sub_main, X_val_main = align_categoricals(X_sub_main, X_val_main, traditional_cat_cols)

y_sub = subtrain['spread_actual'].values
y_val = val['spread_actual'].values

main_gbm_sub.fit(X_sub_main, y_sub, categorical_feature=traditional_cat_cols)
pred_main_val = main_gbm_sub.predict(X_val_main)
main_val_mae = mean_absolute_error(y_val, pred_main_val)

print()
print('Subtrain standalone GBM CV MAE:', round(main_cv_mae_sub, 4))
print('Validation MAE (GBM only):', round(main_val_mae, 4))
print('Best params:', main_best_params_sub)


# ===== Notebook code cell 27 =====
# --- linear stabilizer on subtrain ---
lin_name_sub, lin_model_sub, lin_cv_mae_sub = tune_linear_model(
    subtrain,
    traditional_num_cols,
    traditional_cat_cols,
)

lin_pred_sub = lin_model_sub.predict(subtrain[traditional_num_cols + traditional_cat_cols])
lin_pred_val = lin_model_sub.predict(val[traditional_num_cols + traditional_cat_cols])
lin_val_mae = mean_absolute_error(y_val, lin_pred_val)

print()
print('Best linear model:', lin_name_sub)
print('Linear subtrain CV MAE:', round(lin_cv_mae_sub, 4))
print('Validation MAE (linear only):', round(lin_val_mae, 4))


# ===== Notebook code cell 28 =====
# --- residual GBM on subtrain ---
resid_sub = y_sub - lin_pred_sub
resid_gbm_sub, resid_cv_mae_sub, resid_best_params_sub = tune_resid_gbm(
    subtrain,
    resid_sub,
    wp_only_cols,
    lin_pred_sub,
)

X_val_res = val[wp_only_cols].copy()
X_val_res['lin_pred'] = lin_pred_val
resid_pred_val = resid_gbm_sub.predict(X_val_res)

pred_stab_val = lin_pred_val + resid_pred_val
stab_val_mae = mean_absolute_error(y_val, pred_stab_val)

print()
print('Residual GBM CV MAE (residual target):', round(resid_cv_mae_sub, 4))
print('Validation MAE (stabilizer):', round(stab_val_mae, 4))
print('Residual best params:', resid_best_params_sub)


# ===== Notebook code cell 29 =====
alphas = np.linspace(0, 1, 21)
blend_rows = []
best_alpha = None
best_blend_val_mae = 1e9

for a in alphas:
    pred = a * pred_main_val + (1 - a) * pred_stab_val
    mae = mean_absolute_error(y_val, pred)
    blend_rows.append({'alpha_gbm': a, 'alpha_stab': 1-a, 'val_mae': mae})
    if mae < best_blend_val_mae:
        best_blend_val_mae = mae
        best_alpha = a

blend_val_df = pd.DataFrame(blend_rows)
print('Locked alpha from validation:', round(best_alpha, 2))
print('Best validation blend MAE  :', round(best_blend_val_mae, 4))
display(blend_val_df.sort_values('val_mae').head(10))


# ===== Notebook markdown cell 30 =====
# ## 12) Refit the locked model family on full pre-2/20 train and evaluate once on the held-out 2/20–3/10 test window


# ===== Notebook code cell 31 =====
# --- retune / refit standalone GBM on full train ---
main_gbm_full, main_cv_mae_full, main_best_params_full = tune_main_gbm(
    train_s,
    traditional_num_cols,
    traditional_cat_cols,
)

X_train_main = train_s[traditional_num_cols + traditional_cat_cols].copy()
X_test_main = test_df[traditional_num_cols + traditional_cat_cols].copy()
X_train_main, X_test_main = align_categoricals(X_train_main, X_test_main, traditional_cat_cols)

y_train = train_s['spread_actual'].values
y_test = test_df['spread_actual'].values

main_gbm_full.fit(X_train_main, y_train, categorical_feature=traditional_cat_cols)
pred_main_test = main_gbm_full.predict(X_test_main)
main_test_mae = mean_absolute_error(y_test, pred_main_test)

# --- retune / refit linear stabilizer on full train ---
lin_name_full, lin_model_full, lin_cv_mae_full = tune_linear_model(
    train_s,
    traditional_num_cols,
    traditional_cat_cols,
)
lin_pred_train_full = lin_model_full.predict(train_s[traditional_num_cols + traditional_cat_cols])
lin_pred_test = lin_model_full.predict(test_df[traditional_num_cols + traditional_cat_cols])
lin_test_mae = mean_absolute_error(y_test, lin_pred_test)

# --- retune / refit residual GBM on full train ---
resid_full = y_train - lin_pred_train_full
resid_gbm_full, resid_cv_mae_full, resid_best_params_full = tune_resid_gbm(
    train_s,
    resid_full,
    wp_only_cols,
    lin_pred_train_full,
)

X_train_res_full = train_s[wp_only_cols].copy()
X_train_res_full['lin_pred'] = lin_pred_train_full
X_test_res = test_df[wp_only_cols].copy()
X_test_res['lin_pred'] = lin_pred_test

resid_gbm_full.fit(X_train_res_full, resid_full)
resid_pred_test = resid_gbm_full.predict(X_test_res)
pred_stab_test = lin_pred_test + resid_pred_test
stab_test_mae = mean_absolute_error(y_test, pred_stab_test)

# --- locked blend ---
pred_blend_test = best_alpha * pred_main_test + (1 - best_alpha) * pred_stab_test
blend_test_mae = mean_absolute_error(y_test, pred_blend_test)

results_summary = pd.DataFrame([
    {'model': 'primitive_baseline', 'test_mae': primitive_mae},
    {'model': 'no_wp_gbm_full', 'test_mae': main_test_mae},
    {'model': 'linear_only_full', 'test_mae': lin_test_mae},
    {'model': 'stabilizer_full', 'test_mae': stab_test_mae},
    {'model': 'locked_blend_full', 'test_mae': blend_test_mae},
]).sort_values('test_mae').reset_index(drop=True)

print('Locked blend weights:')
print({'gbm_weight': round(best_alpha, 2), 'stabilizer_weight': round(1 - best_alpha, 2)})
print()
print('Standalone GBM full-train CV MAE:', round(main_cv_mae_full, 4))
print('Linear full-train CV MAE       :', round(lin_cv_mae_full, 4))
print('Residual GBM CV MAE           :', round(resid_cv_mae_full, 4))
print()
print('Best params (main GBM):', main_best_params_full)
print('Best params (resid GBM):', resid_best_params_full)
print()
print('Held-out test MAEs:')
display(results_summary)

# keep these around for diagnostics / export
preds_test_df = test_df[['espn_game_id', 'date_et', 'home_team_abbr', 'away_team_abbr', 'spread_actual']].copy()
preds_test_df['pred_main_gbm'] = pred_main_test
preds_test_df['pred_stabilizer'] = pred_stab_test
preds_test_df['pred_locked_blend'] = pred_blend_test
preds_test_df['abs_err_locked_blend'] = (preds_test_df['spread_actual'] - preds_test_df['pred_locked_blend']).abs()

preds_test_df = preds_test_df.sort_values(['date_et', 'espn_game_id']).reset_index(drop=True)
preds_test_df.head()


# ===== Notebook markdown cell 32 =====
# ## 13) Save the sanity-check outputs


# ===== Notebook code cell 33 =====
results_summary.to_csv('model_14_2526_sanity_summary.csv', index=False)
preds_test_df.to_csv('model_14_2526_test_predictions.csv', index=False)

print('Saved: model_14_2526_sanity_summary.csv')
print('Saved: model_14_2526_test_predictions.csv')


# ===== Notebook markdown cell 34 =====
# ## 14) Optional: standardize the schedule file for later future-game inference


# ===== Notebook code cell 35 =====
if len(schedule) == 0:
    print('No schedule file loaded.')
else:
    sched = schedule.copy()
    if 'game_date' in sched.columns:
        sched['game_date'] = pd.to_datetime(sched['game_date'])
    elif 'date' in sched.columns:
        sched['game_date'] = pd.to_datetime(sched['date'].astype(str), format='%Y%m%d', errors='coerce')
    else:
        raise ValueError('schedule_2025_26.csv must contain either game_date or date.')

    needed = ['espn_game_id','home_team_abbr','away_team_abbr','game_date']
    missing = [c for c in needed if c not in sched.columns]
    if missing:
        raise ValueError(f'schedule_2025_26.csv missing required columns: {missing}')

    if 'neutral_site' not in sched.columns:
        sched['neutral_site'] = 0
    sched['neutral_site'] = sched['neutral_site'].fillna(0).astype(int)

    sched['game_date_et'] = sched['game_date'].dt.date
    print('standardized schedule rows:', len(sched))
    display(sched.sort_values(['game_date','espn_game_id']).head(20))

    # keep in memory for the next step if you want to generate future predictions later
    schedule_std = sched.copy()


# ===== Notebook markdown cell 36 =====
# ## 15) Refit on all available 2025–26 history and update the schedule CSV with predicted `spread`


# ===== Notebook code cell 37 =====

# This cell uses the locked model family from the sanity check, refits on ALL
# available 2025–26 historical games in `df`, builds leakage-safe features for
# future scheduled games from `schedule_std`, predicts spread, and writes an
# updated CSV with a new `spread` column.

assert 'schedule_std' in globals(), 'Run the schedule standardization cell first.'
assert 'df' in globals(), 'Historical modeling frame `df` not found.'
assert 'long' in globals(), 'Team-game long dataframe `long` not found.'
assert 'best_alpha' in globals(), 'Locked blend weight `best_alpha` not found.'
assert 'main_best_params_full' in globals(), 'Main GBM params from the sanity check not found.'
assert 'resid_best_params_full' in globals(), 'Residual GBM params from the sanity check not found.'
assert 'lin_name_full' in globals(), 'Best linear model name from the sanity check not found.'

# -----------------------------
# 1) Restrict to future scheduled games only
# -----------------------------
latest_hist_date = pd.to_datetime(df['date_et']).max().date()
sched_pred = schedule_std.copy()
sched_pred['game_date_et'] = pd.to_datetime(sched_pred['game_date']).dt.date
sched_pred = sched_pred[sched_pred['game_date_et'] > latest_hist_date].copy()

if len(sched_pred) == 0:
    print(f'No future scheduled games found after latest historical date: {latest_hist_date}')
else:
    print('Latest historical ET date:', latest_hist_date)
    print('Future schedule rows to predict:', len(sched_pred))

    # -----------------------------
    # 2) Team / ID lookup from historical games
    # -----------------------------
    home_lookup = games[['home_team_abbr', 'home_team_id']].rename(columns={'home_team_abbr':'team_abbr','home_team_id':'team_id'})
    away_lookup = games[['away_team_abbr', 'away_team_id']].rename(columns={'away_team_abbr':'team_abbr','away_team_id':'team_id'})
    team_lookup = pd.concat([home_lookup, away_lookup], ignore_index=True).dropna().drop_duplicates('team_abbr')
    team_id_map = dict(zip(team_lookup['team_abbr'], team_lookup['team_id']))

    sched_pred['home_team_id'] = sched_pred['home_team_abbr'].map(team_id_map)
    sched_pred['away_team_id'] = sched_pred['away_team_abbr'].map(team_id_map)

    if sched_pred[['home_team_id','away_team_id']].isna().any().any():
        missing_home = sched_pred.loc[sched_pred['home_team_id'].isna(), 'home_team_abbr'].unique().tolist()
        missing_away = sched_pred.loc[sched_pred['away_team_id'].isna(), 'away_team_abbr'].unique().tolist()
        raise ValueError(f'Missing team_id mapping. Home missing: {missing_home} | Away missing: {missing_away}')

    sched_pred['home_team_id'] = sched_pred['home_team_id'].astype(int)
    sched_pred['away_team_id'] = sched_pred['away_team_id'].astype(int)
    sched_pred['season'] = games['season'].mode().iloc[0]
    sched_pred['game_date_et_ts'] = pd.to_datetime(sched_pred['game_date_et'])
    # choose a stable UTC timestamp for ordering; ET noon avoids crossing dates
    sched_pred['game_date_utc'] = pd.to_datetime(sched_pred['game_date_et']).dt.tz_localize(ET) + pd.Timedelta(hours=12)

    # -----------------------------
    # 3) Build future WP sequence features from past games only
    # -----------------------------
    team_log_hist = long.sort_values(['season','team_id','game_date_utc','espn_game_id']).copy()
    if 'team_dominance' not in team_log_hist.columns:
        dom_map = base[['espn_game_id','home_team_abbr','away_team_abbr','home_dominance','away_dominance']].copy()
        home_dom = dom_map[['espn_game_id','home_team_abbr','home_dominance']].rename(columns={'home_team_abbr':'team_abbr','home_dominance':'team_dominance'})
        away_dom = dom_map[['espn_game_id','away_team_abbr','away_dominance']].rename(columns={'away_team_abbr':'team_abbr','away_dominance':'team_dominance'})
        dom_long = pd.concat([home_dom, away_dom], ignore_index=True)
        team_log_hist = team_log_hist.merge(dom_long, on=['espn_game_id','team_abbr'], how='left')

    team_log_hist = team_log_hist.sort_values(['season','team_id','game_date_utc','espn_game_id']).reset_index(drop=True)
    team_log_hist['rest_days'] = team_log_hist.groupby(['season','team_id'])['game_date_et_ts'].diff().dt.days.fillna(7)
    team_log_hist['rest_days'] = team_log_hist['rest_days'].clip(lower=1, upper=14)
    team_log_hist['back_to_back'] = (team_log_hist['rest_days'] == 1).astype(int)

    team_groups_pred = {
        team: grp.sort_values(['game_date_utc','espn_game_id']).reset_index(drop=True)
        for team, grp in team_log_hist.groupby('team_abbr')
    }

    def get_last_n_pred(team: str, before_date: pd.Timestamp, seq_len: int):
        if team not in team_groups_pred:
            return np.full(seq_len, np.nan), np.full(seq_len, np.nan), np.zeros(seq_len), False
        past = team_groups_pred[team]
        past = past[past['game_date_et_ts'] < before_date]
        recent = past.tail(seq_len)
        complete = len(recent) >= seq_len
        dom = recent['team_dominance'].values
        rest = recent['rest_days'].values
        b2b = recent['back_to_back'].values
        if len(dom) < seq_len:
            pad = seq_len - len(dom)
            dom = np.concatenate([np.full(pad, np.nan), dom])
            rest = np.concatenate([np.full(pad, np.nan), rest])
            b2b = np.concatenate([np.zeros(pad), b2b])
        return dom, rest, b2b, complete

    def current_rest_and_b2b_pred(team: str, before_date: pd.Timestamp):
        if team not in team_groups_pred:
            return 7, 0
        past = team_groups_pred[team]
        past = past[past['game_date_et_ts'] < before_date]
        if len(past) == 0:
            return 7, 0
        last_date = past['game_date_et_ts'].iloc[-1]
        rest = int((before_date - last_date).days)
        rest = min(max(rest, 1), 14)
        b2b = 1 if rest == 1 else 0
        return rest, b2b

    future_seq_rows = []
    for _, row in sched_pred.sort_values(['game_date_et','espn_game_id']).iterrows():
        before_date = pd.to_datetime(row['game_date_et'])
        h_dom, _, _, h_ok = get_last_n_pred(row['home_team_abbr'], before_date, SEQ_LEN)
        a_dom, _, _, a_ok = get_last_n_pred(row['away_team_abbr'], before_date, SEQ_LEN)
        h_rest_cur, h_b2b_cur = current_rest_and_b2b_pred(row['home_team_abbr'], before_date)
        a_rest_cur, a_b2b_cur = current_rest_and_b2b_pred(row['away_team_abbr'], before_date)

        entry = {'espn_game_id': row['espn_game_id']}
        for t, idx in enumerate(range(SEQ_LEN, 0, -1), start=1):
            entry[f'home_dom_t{t}'] = h_dom[-idx]
            entry[f'away_dom_t{t}'] = a_dom[-idx]
        entry['home_rest_current'] = h_rest_cur
        entry['away_rest_current'] = a_rest_cur
        entry['home_b2b_current'] = h_b2b_cur
        entry['away_b2b_current'] = a_b2b_cur
        entry['home_seq_complete'] = h_ok
        entry['away_seq_complete'] = a_ok
        future_seq_rows.append(entry)

    future_seq = pd.DataFrame(future_seq_rows)

    # -----------------------------
    # 4) Build future traditional rolling-difference features from past games only
    # -----------------------------
    long_hist = long.sort_values(['season','team_id','game_date_utc','espn_game_id']).copy()
    long_groups_pred = {
        team: grp.sort_values(['game_date_utc','espn_game_id']).reset_index(drop=True)
        for team, grp in long_hist.groupby('team_abbr')
    }

    def get_roll_stats_pred(team: str, before_date: pd.Timestamp, roll_n: int):
        if team not in long_groups_pred:
            return None
        past = long_groups_pred[team]
        past = past[past['game_date_et_ts'] < before_date]
        recent = past.tail(roll_n)
        if len(recent) < roll_n:
            return None
        out = {}
        for stat, _ in BOX_STATS:
            out[f'roll_{stat}'] = recent[stat].mean()
            out[f'roll_{stat}_std'] = recent[stat].std(ddof=1)
        return out

    future_box_rows = []
    for _, row in sched_pred.sort_values(['game_date_et','espn_game_id']).iterrows():
        before_date = pd.to_datetime(row['game_date_et'])
        h_roll = get_roll_stats_pred(row['home_team_abbr'], before_date, ROLL_N)
        a_roll = get_roll_stats_pred(row['away_team_abbr'], before_date, ROLL_N)
        if (h_roll is None) or (a_roll is None):
            continue
        entry = {
            'espn_game_id': row['espn_game_id'],
            'season': row['season'],
            'game_date_utc': row['game_date_utc'],
            'date_et': row['game_date_et'],
            'game_date_et_ts': before_date,
            'home_team_abbr': row['home_team_abbr'],
            'away_team_abbr': row['away_team_abbr'],
            'home_team_id': row['home_team_id'],
            'away_team_id': row['away_team_id'],
            'neutral_site': row.get('neutral_site', 0),
        }
        for stat, _ in BOX_STATS:
            entry[f'home_roll_{stat}'] = h_roll[f'roll_{stat}']
            entry[f'home_roll_{stat}_std'] = h_roll[f'roll_{stat}_std']
            entry[f'away_roll_{stat}'] = a_roll[f'roll_{stat}']
            entry[f'away_roll_{stat}_std'] = a_roll[f'roll_{stat}_std']
            entry[f'd_roll_{stat}'] = h_roll[f'roll_{stat}'] - a_roll[f'roll_{stat}']
            entry[f'd_roll_{stat}_std'] = h_roll[f'roll_{stat}_std'] - a_roll[f'roll_{stat}_std']
        future_box_rows.append(entry)

    future_box = pd.DataFrame(future_box_rows)
    future_df = future_box.merge(future_seq, on='espn_game_id', how='inner').copy()
    future_df = future_df[future_df['home_seq_complete'] & future_df['away_seq_complete']].copy()

    # match training columns
    future_df['home_strength_pre'] = future_df[home_dom_seq].mean(axis=1)
    future_df['away_strength_pre'] = future_df[away_dom_seq].mean(axis=1)
    future_df['d_strength_pre'] = future_df['home_strength_pre'] - future_df['away_strength_pre']
    future_df['home_team_id_cat'] = future_df['home_team_id'].astype(str)
    future_df['away_team_id_cat'] = future_df['away_team_id'].astype(str)

    print('Future rows after feature construction:', len(future_df))

    # -----------------------------
    # 5) Refit the locked model family on ALL available history
    # -----------------------------
    train_full = df.sort_values(['game_date_utc','espn_game_id']).reset_index(drop=True).copy()
    y_full = train_full['spread_actual'].values

    # main GBM using locked/best params from the sanity check full-train fit
    main_gbm_pred = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=3000,
        random_state=RANDOM_STATE,
        verbosity=-1,
        force_row_wise=True,
        **main_best_params_full,
    )
    X_full_main = train_full[traditional_num_cols + traditional_cat_cols].copy()
    X_future_main = future_df[traditional_num_cols + traditional_cat_cols].copy()
    X_full_main, X_future_main = align_categoricals(X_full_main, X_future_main, traditional_cat_cols)
    main_gbm_pred.fit(X_full_main, y_full, categorical_feature=traditional_cat_cols)
    pred_main_future = main_gbm_pred.predict(X_future_main)

    # linear model: refit the same family chosen in the sanity check
    pre_full = ColumnTransformer([
        ('num', StandardScaler(), traditional_num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), traditional_cat_cols),
    ])
    if lin_name_full == 'Ridge':
        lin_refit = Ridge(alpha=100.0)
    elif lin_name_full == 'Lasso':
        lin_refit = Lasso(alpha=0.1, max_iter=80000)
    elif lin_name_full == 'ElasticNet':
        lin_refit = ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=80000)
    else:
        raise ValueError(f'Unsupported lin_name_full: {lin_name_full}')
    lin_model_pred = Pipeline([('pre', pre_full), ('m', lin_refit)])
    lin_model_pred.fit(train_full[traditional_num_cols + traditional_cat_cols], y_full)
    lin_pred_train = lin_model_pred.predict(train_full[traditional_num_cols + traditional_cat_cols])
    lin_pred_future = lin_model_pred.predict(future_df[traditional_num_cols + traditional_cat_cols])

    # residual GBM using locked/best params from sanity-check refit
    resid_target_full = y_full - lin_pred_train
    resid_gbm_pred = lgb.LGBMRegressor(
        objective='regression',
        n_estimators=3000,
        random_state=RANDOM_STATE,
        verbosity=-1,
        force_row_wise=True,
        **resid_best_params_full,
    )
    X_full_res = train_full[wp_only_cols].copy()
    X_full_res['lin_pred'] = lin_pred_train
    X_future_res = future_df[wp_only_cols].copy()
    X_future_res['lin_pred'] = lin_pred_future
    resid_gbm_pred.fit(X_full_res, resid_target_full)
    resid_pred_future = resid_gbm_pred.predict(X_future_res)
    pred_stab_future = lin_pred_future + resid_pred_future

    # locked blend from validation
    pred_blend_future = best_alpha * pred_main_future + (1 - best_alpha) * pred_stab_future

    # -----------------------------
    # 6) Update the schedule CSV with a new `spread` column
    # -----------------------------
    pred_export = future_df[['espn_game_id']].copy()
    pred_export['spread'] = pred_blend_future

    schedule_with_spread = schedule_std.copy().merge(pred_export, on='espn_game_id', how='left')
    # if a spread column already exists, overwrite it with the new predictions where available
    if 'spread_x' in schedule_with_spread.columns or 'spread_y' in schedule_with_spread.columns:
        cols = schedule_with_spread.columns.tolist()
        if 'spread_x' in cols and 'spread_y' in cols:
            schedule_with_spread['spread'] = schedule_with_spread['spread_y'].combine_first(schedule_with_spread['spread_x'])
            schedule_with_spread = schedule_with_spread.drop(columns=['spread_x','spread_y'])
        elif 'spread_y' in cols:
            schedule_with_spread = schedule_with_spread.rename(columns={'spread_y':'spread'})
        elif 'spread_x' in cols:
            schedule_with_spread = schedule_with_spread.rename(columns={'spread_x':'spread'})

    out_name = 'schedule_2025_26_with_spread.csv'
    schedule_with_spread.to_csv(out_name, index=False)

    print('Saved:', out_name)
    print('Predicted future games:', pred_export['spread'].notna().sum())
    display(
        schedule_with_spread.loc[schedule_with_spread['espn_game_id'].isin(pred_export['espn_game_id'])]
        .sort_values(['game_date','espn_game_id'])
        .head(20)
    )
