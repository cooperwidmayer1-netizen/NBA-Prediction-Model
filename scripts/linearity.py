"""05 Linearity Testing

Auto-converted from `data_testing.ipynb`.

Purpose:
    Test linearity assumptions and build game-level leakage-safe features.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # data_testing.ipynb
#
# Linearity / regression-assumption diagnostics for **Spread** using **game-level data only** (no PBP / WP).
#
# This notebook is designed to be consistent with the rest of the pipeline decisions already made:
# - `season` is the **end-year** (so `season=2025` is **2024–25**).
# - Cutoff information date is **March 13, 2025**.
# - Evaluation window (project scoring) is **March 14–April 12 inclusive** using **America/New_York** calendar days.
#
# We will:
# 1. Build a leakage-safe, game-level feature table (rolling stats + rest/b2b).
# 2. Fit linear models (OLS/Ridge/Lasso).
# 3. Run diagnostics and nonlinearity tests (plots + RESET, BP, VIF).
# 4. Compare linear vs a simple nonlinear baseline (LightGBM optional) for evidence.


# ===== Notebook code cell 2 =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.diagnostic import linear_reset

ET = 'America/New_York'

SEASON = 2025  # 2024–25
CUTOFF_UTC = pd.Timestamp('2025-03-13 23:59:59', tz='UTC')
START_ET = pd.to_datetime('2025-03-14').date()
END_ET   = pd.to_datetime('2025-04-12').date()

ROLL_N = 10  # rolling window for form features

print('Config:', {'SEASON': SEASON, 'ROLL_N': ROLL_N, 'START_ET': str(START_ET), 'END_ET': str(END_ET)})


# ===== Notebook code cell 3 =====
# ---- Load games ----
g = pd.read_parquet('games_curated.parquet').copy()
g['game_date_utc'] = pd.to_datetime(g['game_date_utc'], utc=True)
g['date_et'] = g['game_date_utc'].dt.tz_convert(ET).dt.date

# Filter to the season of interest
df = g[g['season'] == SEASON].copy()

# Target
df['spread_actual'] = df['home_score_actual'] - df['away_score_actual']

print('Season rows:', len(df))
print(df[['game_date_utc']].agg(['min','max']))


# ===== Notebook markdown cell 4 =====
# ## Build leakage-safe game-level features (no PBP)
#
# We build a **team-game long table** from the boxscore final scores only, compute rolling features using **only prior games**, then merge back to home/away games.
#
# Features included:
# - rolling mean points for/against
# - rolling mean point differential
# - rolling std of point differential (volatility)
# - rest days and b2b flags (computed from ET calendar dates)
#
# All rolling values are shifted by 1 game so the current game does **not** leak into its own features.


# ===== Notebook code cell 5 =====
def build_team_game_long(games: pd.DataFrame) -> pd.DataFrame:
    """Create one row per team per game with PF/PA and date."""
    home = games[[
        'espn_game_id','season','game_date_utc','date_et','home_team_id','home_team_abbr','home_score_actual','away_score_actual'
    ]].rename(columns={
        'home_team_id':'team_id','home_team_abbr':'team_abbr',
        'home_score_actual':'PF','away_score_actual':'PA'
    })
    home['is_home'] = 1

    away = games[[
        'espn_game_id','season','game_date_utc','date_et','away_team_id','away_team_abbr','away_score_actual','home_score_actual'
    ]].rename(columns={
        'away_team_id':'team_id','away_team_abbr':'team_abbr',
        'away_score_actual':'PF','home_score_actual':'PA'
    })
    away['is_home'] = 0

    long = pd.concat([home, away], ignore_index=True)
    long['pd'] = long['PF'] - long['PA']
    return long

long = build_team_game_long(df)
long = long.sort_values(['team_id','game_date_utc','espn_game_id']).reset_index(drop=True)

# rest days: difference in ET dates between consecutive games
long['prev_date_et'] = long.groupby('team_id')['date_et'].shift(1)
long['rest_days'] = (pd.to_datetime(long['date_et']) - pd.to_datetime(long['prev_date_et'])).dt.days
long['rest_days'] = long['rest_days'].fillna(np.nan)
long['b2b'] = (long['rest_days'] == 1).astype(int)

# rolling features (shifted to prevent leakage)
grp = long.groupby('team_id', group_keys=False)
long['roll_pf'] = grp['PF'].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).mean())
long['roll_pa'] = grp['PA'].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).mean())
long['roll_pd'] = grp['pd'].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).mean())
long['roll_pd_std'] = grp['pd'].apply(lambda s: s.shift(1).rolling(ROLL_N, min_periods=ROLL_N).std())

# Keep only rows where we have a full history window
long_feat = long.dropna(subset=['roll_pf','roll_pa','roll_pd','roll_pd_std']).copy()
print('Team-game rows with full rolling history:', len(long_feat), 'of', len(long))
long_feat[['roll_pf','roll_pa','roll_pd','roll_pd_std']].describe().T


# ===== Notebook code cell 6 =====
# Merge team rolling features back into game rows for home and away
home_feats = long_feat[['espn_game_id','team_id','roll_pf','roll_pa','roll_pd','roll_pd_std','rest_days','b2b','is_home']].copy()
away_feats = home_feats.copy()

home_feats = home_feats.rename(columns={
    'team_id':'home_team_id',
    'roll_pf':'home_roll_pf','roll_pa':'home_roll_pa','roll_pd':'home_roll_pd','roll_pd_std':'home_roll_pd_std',
    'rest_days':'home_rest_days','b2b':'home_b2b'
})

away_feats = away_feats.rename(columns={
    'team_id':'away_team_id',
    'roll_pf':'away_roll_pf','roll_pa':'away_roll_pa','roll_pd':'away_roll_pd','roll_pd_std':'away_roll_pd_std',
    'rest_days':'away_rest_days','b2b':'away_b2b'
})

game_feat = df.merge(home_feats, on=['espn_game_id','home_team_id'], how='inner')
game_feat = game_feat.merge(away_feats, on=['espn_game_id','away_team_id'], how='inner')

# Differences are usually most predictive and align with spread definition
game_feat['d_roll_pd'] = game_feat['home_roll_pd'] - game_feat['away_roll_pd']
game_feat['d_roll_pf'] = game_feat['home_roll_pf'] - game_feat['away_roll_pf']
game_feat['d_roll_pa'] = game_feat['home_roll_pa'] - game_feat['away_roll_pa']
game_feat['d_rest'] = game_feat['home_rest_days'] - game_feat['away_rest_days']

# Fill rest NaNs conservatively (first game of season); these should be rare after rolling window drop
for c in ['home_rest_days','away_rest_days','d_rest']:
    if c in game_feat.columns:
        game_feat[c] = game_feat[c].fillna(3)  # neutral-ish

print('Games with full features:', len(game_feat))
game_feat[['spread_actual','d_roll_pd','d_rest','home_b2b','away_b2b']].head()


# ===== Notebook markdown cell 7 =====
# ## Train/test split consistent with project constraints
#
# - Train: games **≤ March 13, 2025**
# - Test: games **March 14–April 12, 2025 inclusive** (ET calendar days)


# ===== Notebook code cell 8 =====
train_games = game_feat[game_feat['game_date_utc'] <= CUTOFF_UTC].copy()
test_games = game_feat[(game_feat['date_et'] >= START_ET) & (game_feat['date_et'] <= END_ET)].copy()

print('Train games:', len(train_games))
print('Test games :', len(test_games))

feature_cols = [
    'd_roll_pd','d_roll_pf','d_roll_pa','d_rest','home_b2b','away_b2b',
    'home_roll_pd_std','away_roll_pd_std'
]

X_train = train_games[feature_cols].copy()
y_train = train_games['spread_actual'].copy()

X_test = test_games[feature_cols].copy()
y_test = test_games['spread_actual'].copy()

X_train.isna().mean(), X_test.isna().mean()


# ===== Notebook markdown cell 9 =====
# ## Fit linear models and compare MAE
#
# We fit:
# - OLS-style linear regression
# - Ridge (L2)
# - Lasso (L1)


# ===== Notebook code cell 10 =====
models = {
    'LinearRegression': Pipeline([('scaler', StandardScaler()), ('m', LinearRegression())]),
    'Ridge(alpha=1.0)': Pipeline([('scaler', StandardScaler()), ('m', Ridge(alpha=1.0))]),
    'Lasso(alpha=0.01)': Pipeline([('scaler', StandardScaler()), ('m', Lasso(alpha=0.01, max_iter=20000))]),
}

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    print(f'{name:18s}  MAE={mae:.3f}')


# ===== Notebook markdown cell 11 =====
# ## Regression diagnostics (assumptions + linearity)
#
# We use **statsmodels OLS** to:
# - visualize residual structure
# - test heteroskedasticity (Breusch–Pagan)
# - test functional-form misspecification (Ramsey RESET)
# - compute VIFs for multicollinearity


# ===== Notebook code cell 12 =====
# Fit OLS with intercept
X_sm = sm.add_constant(X_train)
ols = sm.OLS(y_train, X_sm).fit()
print(ols.summary())


# ===== Notebook code cell 13 =====
# Predict on test and compute residuals
X_test_sm = sm.add_constant(X_test, has_constant='add')
yhat = ols.predict(X_test_sm)
resid = y_test - yhat

print('OLS test MAE:', mean_absolute_error(y_test, yhat))


# ===== Notebook code cell 14 =====
# Residuals vs fitted (nonlinearity / heteroskedasticity check)
plt.figure()
plt.scatter(yhat, resid, s=10)
plt.axhline(0)
plt.xlabel('Fitted values (OLS)')
plt.ylabel('Residuals (actual - fitted)')
plt.title('Residuals vs Fitted')
plt.show()


# ===== Notebook code cell 15 =====
# QQ plot (normality-ish; not required for prediction, but useful for paper)
plt.figure()
sm.qqplot(resid, line='45', fit=True)
plt.title('QQ Plot of Test Residuals')
plt.show()


# ===== Notebook code cell 16 =====
# Breusch–Pagan test for heteroskedasticity (train residuals)
train_resid = ols.resid
bp = het_breuschpagan(train_resid, X_sm)
bp_names = ['LM stat','LM pvalue','F stat','F pvalue']
print(dict(zip(bp_names, bp)))

# Ramsey RESET for functional form misspecification
reset = linear_reset(ols, power=2, use_f=True)
print('RESET F-stat:', float(reset.fvalue), 'p-value:', float(reset.pvalue))


# ===== Notebook code cell 17 =====
# VIFs (multicollinearity)
X_vif = X_train.copy()
X_vif = X_vif.dropna()
X_vif_c = sm.add_constant(X_vif)
vifs = []
for i, col in enumerate(X_vif_c.columns):
    if col == 'const':
        continue
    vifs.append((col, variance_inflation_factor(X_vif_c.values, i)))
pd.DataFrame(vifs, columns=['feature','VIF']).sort_values('VIF', ascending=False)


# ===== Notebook markdown cell 18 =====
# ## Optional: quick nonlinear comparator (same features)
#
# If you want evidence that interactions/thresholds matter, you can compare against a small tree model.
# This is **not** your final model—just a diagnostic to justify nonlinearity.


# ===== Notebook code cell 19 =====
# Optional: LightGBM (only if installed)
try:
    import lightgbm as lgb
    lgbm = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    lgbm.fit(X_train, y_train)
    pred = lgbm.predict(X_test)
    print('LightGBM MAE:', mean_absolute_error(y_test, pred))
except Exception as e:
    print('LightGBM not available or failed to run:', repr(e))
