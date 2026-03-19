"""04 Primitive Baseline

Auto-converted from `primitive_model_v11_project_window.ipynb`.

Purpose:
    Fit the primitive baseline model to estimate baseline and ceiling MAE.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # primitive_model_v11 (project-window)
#
# Primitive ("barbarian") baseline for **Spread** using only information available as-of **March 13**.
#
# **Train window (within 2024–25 season):** games up to and including **March 13, 2025**.
#
# **Test window (matches project scoring window):** games from **March 14, 2025** through **April 12, 2025** (inclusive), using **America/New_York calendar dates**.
#
# Prediction (no fitted parameters):
# \[
# \widehat{Spread} = (PF_{home} - PA_{away}) - (PF_{away} - PA_{home})
# \]


# ===== Notebook code cell 2 =====
import pandas as pd
import numpy as np

# ---- Load game-level curated data ----
g = pd.read_parquet('games_curated.parquet').copy()
g['game_date_utc'] = pd.to_datetime(g['game_date_utc'], utc=True)

# ---- Season mapping in this dataset ----
# season=2025 corresponds to the 2024–25 NBA season (Oct 2024 -> Apr 2025)
SEASON = 2025

# ---- Define cutoff and project evaluation window ----
cutoff_utc = pd.Timestamp('2025-03-13 23:59:59', tz='UTC')

# Use ET (America/New_York) calendar days to match "March 14–April 12 inclusively"
ET = 'America/New_York'
start_et = pd.to_datetime('2025-03-14').date()
end_et   = pd.to_datetime('2025-04-12').date()

df = g[g['season'] == SEASON].copy()
df['date_et'] = df['game_date_utc'].dt.tz_convert(ET).dt.date

# ---- Train: <= March 13 (UTC cutoff, conservative) ----
train = df[df['game_date_utc'] <= cutoff_utc].copy()

# ---- Test: March 14–April 12 inclusive in ET ----
test = df[(df['date_et'] >= start_et) & (df['date_et'] <= end_et)].copy()

print(f'Season: {SEASON} (2024–25)')
print(f'Train games (<= cutoff UTC): {len(train)}')
print(f'Test games (ET window {start_et} to {end_et}): {len(test)}')

# ---- Compute season-to-date PF/PA through cutoff for each team ----
home = train[['home_team_id', 'home_score_actual', 'away_score_actual']].rename(
    columns={'home_team_id':'team_id', 'home_score_actual':'PF', 'away_score_actual':'PA'}
)
away = train[['away_team_id', 'away_score_actual', 'home_score_actual']].rename(
    columns={'away_team_id':'team_id', 'away_score_actual':'PF', 'home_score_actual':'PA'}
)
pfpa = pd.concat([home, away], ignore_index=True).groupby('team_id')[['PF','PA']].mean().reset_index()

# ---- Attach PF/PA to test games and predict spread ----
test = test.merge(
    pfpa.rename(columns={'team_id':'home_team_id','PF':'home_PF','PA':'home_PA'}),
    on='home_team_id', how='left'
)
test = test.merge(
    pfpa.rename(columns={'team_id':'away_team_id','PF':'away_PF','PA':'away_PA'}),
    on='away_team_id', how='left'
)

test['pred_spread_primitive'] = (test['home_PF'] - test['away_PA']) - (test['away_PF'] - test['home_PA'])
test['spread_actual'] = test['home_score_actual'] - test['away_score_actual']

mae = np.mean(np.abs(test['spread_actual'] - test['pred_spread_primitive']))
print(f'Primitive baseline MAE (project window): {mae:.3f} on N={len(test)} games')

# Preview
test[['espn_game_id','date_et','home_team_abbr','away_team_abbr','spread_actual','pred_spread_primitive']].head(10)
