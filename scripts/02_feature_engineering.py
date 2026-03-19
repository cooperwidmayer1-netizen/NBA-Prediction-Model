"""02 Feature Engineering

Auto-converted from `features_updated.ipynb`.

Purpose:
    Engineer leakage-safe features from curated games and play-by-play data.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # NBA LSTM — Feature Engineering
# ### Dominance Index (AUC-WP) + Rolling Team Sequences
#
# Converts raw game + PBP data into the feature matrix for the LSTM.
#
# **Pipeline:**
# 1. Load `games_curated.parquet` + `pbp_curated.parquet` (and 2025-26 equivalents if present)
# 2. Compute **Dominance Index** — AUC of `home_wp` via `numpy.trapz`
# 3. Build per-team chronological game log with rest days and back-to-back flags
# 4. Attach rolling look-back sequences (last N games per team) — **zero data leakage**
# 5. Add current-game context features
# 6. Save `features.parquet`
#
# **⚠️ Important:** Run `final_data.ipynb` first to generate the parquet files.
# This notebook must be run with **all seasons present at the same time** so that 2025-26 sequence lookbacks correctly draw on 2024-25 history.


# ===== Notebook markdown cell 2 =====
# ## Configuration


# ===== Notebook code cell 3 =====
from pathlib import Path

# ── ⚠️  CHANGE THIS if your parquet files are in a different folder ──────────
# ── Otherwise leave as Path(".") to use the same folder as this notebook ─────
DATA_DIR = Path(".")
OUT_DIR  = Path(".")

# ── LSTM look-back window (must match dataset.ipynb) ─────────────────────────
SEQ_LEN = 10

# ── Drop games where either team has < SEQ_LEN prior games ───────────────────
# ── Set False to keep those games (padded with NaN) — not recommended ─────────
REQUIRE_COMPLETE_SEQUENCES = True

print(f"DATA_DIR : {DATA_DIR.resolve()}")
print(f"OUT_DIR  : {OUT_DIR.resolve()}")
print(f"SEQ_LEN  : {SEQ_LEN}")


# ===== Notebook markdown cell 4 =====
# ## Step 0 — Imports


# ===== Notebook code cell 5 =====
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 180)

print(f"pandas {pd.__version__}  |  numpy {np.__version__}")
print("Imports OK.")


# ===== Notebook markdown cell 6 =====
# ## Step 1 — Load Raw Data
#
# Loads 2021-25 data, then appends 2025-26 if available.
# All seasons are combined before computing dominance and sequences so that
# 2025-26 lookbacks can draw on 2024-25 game history correctly.


# ===== Notebook code cell 7 =====
games = pd.read_parquet(DATA_DIR / "games_curated.parquet")
pbp   = pd.read_parquet(DATA_DIR / "pbp_curated.parquet",
                        columns=["espn_game_id","sequence_num","home_wp"])

print(f"2021-25  games: {games.shape}  |  pbp: {pbp.shape}")

# ── Append 2025-26 if it exists (run final_data.ipynb Step 5 first) ──────────
extra_games_path = DATA_DIR / "games_curated_2025_26.parquet"
extra_pbp_path   = DATA_DIR / "pbp_curated_2025_26.parquet"

if extra_games_path.exists() and extra_pbp_path.exists():
    g2526 = pd.read_parquet(extra_games_path)
    p2526 = pd.read_parquet(extra_pbp_path, columns=["espn_game_id","sequence_num","home_wp"])
    games = pd.concat([games, g2526], ignore_index=True)
    pbp   = pd.concat([pbp,   p2526], ignore_index=True)
    print(f"+ 2025-26  games: {g2526.shape}  |  pbp: {p2526.shape}")
    print(f"Combined   games: {games.shape}  |  pbp: {pbp.shape}")
else:
    print("No 2025-26 files found — running on 2021-25 only.")
    print("Run final_data.ipynb Step 5 to generate 2025-26 data.")

games["espn_game_id"] = games["espn_game_id"].astype(str)
pbp["espn_game_id"]   = pbp["espn_game_id"].astype(str)

print(f"\nSeasons present: {sorted(games['season_label'].unique())}")


# ===== Notebook markdown cell 8 =====
# ## Step 2 — Compute Dominance Index
#
# For each game: integrate the `home_wp` curve over normalised play time.
#
# $$\text{Dominance}_{\text{home}} = \int_0^1 \text{WP}(t)\,dt \approx \texttt{trapz}(\text{home\_wp},\, x \in [0,1])$$
#
# - Result is in **[0, 1]**. >0.5 = home team led on aggregate.
# - Garbage-time filter built in: a team that dominates 40 min then gives up a meaningless run still has a high AUC.
# - `away_dominance = 1 − home_dominance`


# ===== Notebook code cell 9 =====
def compute_dominance_for_group(group):
    wp = group.sort_values("sequence_num")["home_wp"].dropna().values
    n  = len(wp)
    if n < 2:
        return pd.Series({"home_dominance": np.nan, "pbp_play_count": n})
    auc = float(np.trapz(wp, np.linspace(0, 1, n)))
    return pd.Series({"home_dominance": auc, "pbp_play_count": n})

print("Computing Dominance Index (may take ~30 seconds)...")
dominance = (
    pbp.groupby("espn_game_id", sort=False)
       .apply(compute_dominance_for_group)
       .reset_index()
)
dominance["away_dominance"] = 1.0 - dominance["home_dominance"]

print(f"Dominance computed : {len(dominance):,} games")
print(f"Missing (< 2 plays): {dominance['home_dominance'].isna().sum()}")
dominance[["home_dominance","away_dominance"]].describe().round(4)


# ===== Notebook code cell 10 =====
# Free PBP — no longer needed after dominance is computed
del pbp
print("PBP freed from memory.")


# ===== Notebook markdown cell 11 =====
# ## Step 3 — Merge Dominance + Compute Targets


# ===== Notebook code cell 12 =====
df = games.merge(dominance, on="espn_game_id", how="inner")
df = df.dropna(subset=["home_dominance"]).reset_index(drop=True)

df["game_date"] = pd.to_datetime(df["game_date_int"].astype(str), format="%Y%m%d", errors="coerce")

# Targets (already computed in final_data.ipynb — guard against missing)
if "spread_actual" not in df.columns:
    df["spread_actual"] = df["home_score_actual"] - df["away_score_actual"]
if "total_actual" not in df.columns:
    df["total_actual"]  = df["home_score_actual"] + df["away_score_actual"]
if "oreb_actual" not in df.columns:
    df["oreb_actual"]   = df.get("combined_oreb_actual", np.nan)

# For 2025-26 future games, targets will be NaN — that is expected and correct
future_mask = df["season_label"] == "2025-26"
print(f"Games after merge : {len(df):,}")
print(f"Seasons           : {sorted(df['season_label'].unique())}")
print(f"2025-26 games     : {future_mask.sum()} (targets will be NaN — prediction set)")
df[["spread_actual","total_actual","oreb_actual"]].describe().round(2)


# ===== Notebook markdown cell 13 =====
# ## Step 4 — Build Per-Team Chronological Game Log


# ===== Notebook code cell 14 =====
home_rows = df[["espn_game_id","game_date","season","home_team_abbr","home_dominance"]].rename(
    columns={"home_team_abbr":"team","home_dominance":"team_dominance"}).copy()
home_rows["was_home"] = 1

away_rows = df[["espn_game_id","game_date","season","away_team_abbr","away_dominance"]].rename(
    columns={"away_team_abbr":"team","away_dominance":"team_dominance"}).copy()
away_rows["was_home"] = 0

team_log = (
    pd.concat([home_rows, away_rows], ignore_index=True)
      .sort_values(["team","game_date"])
      .reset_index(drop=True)
)

team_log["rest_days"] = (
    team_log.groupby("team")["game_date"]
            .diff().dt.days
            .fillna(7)          # season opener → 7 days default
)
team_log["rest_days"]    = team_log["rest_days"].clip(upper=14)
team_log["back_to_back"] = (team_log["rest_days"] == 1).astype(int)

print(f"Team-log shape : {team_log.shape}  |  Unique teams: {team_log['team'].nunique()}")
team_log.head(4)


# ===== Notebook markdown cell 15 =====
# ## Step 5 — Rolling Look-Back Sequences
#
# For every game, look up both teams' last `SEQ_LEN` games **strictly before this game's date** — no leakage.
#
# Per timestep (3 features per team):
# - `dom_t{i}` — dominance score i games ago (t1 = most recent)
# - `rest_t{i}` — rest days going into that game
# - `b2b_t{i}` — back-to-back flag


# ===== Notebook code cell 16 =====
# Pre-index by team for fast lookups
team_groups = {
    team: grp.reset_index(drop=True)
    for team, grp in team_log.sort_values(["team","game_date"]).groupby("team")
}

def get_last_n(team, before_date, seq_len):
    """Last seq_len games before before_date. Ordered oldest→most-recent. Left-padded with NaN if short."""
    if team not in team_groups:
        return np.full(seq_len, np.nan), np.full(seq_len, np.nan), np.zeros(seq_len), False
    past   = team_groups[team]
    past   = past[past["game_date"] < before_date]
    recent = past.tail(seq_len)
    complete = len(recent) >= seq_len
    dom  = recent["team_dominance"].values
    rest = recent["rest_days"].values
    b2b  = recent["back_to_back"].values
    if len(dom) < seq_len:
        pad  = seq_len - len(dom)
        dom  = np.concatenate([np.full(pad, np.nan), dom])
        rest = np.concatenate([np.full(pad, np.nan), rest])
        b2b  = np.concatenate([np.zeros(pad),        b2b])
    return dom, rest, b2b, complete

print(f"Building sequences for {len(df):,} games (seq_len={SEQ_LEN})...")
print("Typically takes 2-4 minutes.")

result_rows = []
for i, row in df.iterrows():
    h_dom, h_rest, h_b2b, h_ok = get_last_n(row["home_team_abbr"], row["game_date"], SEQ_LEN)
    a_dom, a_rest, a_b2b, a_ok = get_last_n(row["away_team_abbr"], row["game_date"], SEQ_LEN)
    entry = {}
    for t, idx in enumerate(range(SEQ_LEN-1, -1, -1), start=1):
        entry[f"home_dom_t{t}"]  = h_dom[idx]
        entry[f"home_rest_t{t}"] = h_rest[idx]
        entry[f"home_b2b_t{t}"]  = h_b2b[idx]
        entry[f"away_dom_t{t}"]  = a_dom[idx]
        entry[f"away_rest_t{t}"] = a_rest[idx]
        entry[f"away_b2b_t{t}"]  = a_b2b[idx]
    entry["home_seq_complete"] = h_ok
    entry["away_seq_complete"] = a_ok
    result_rows.append(entry)
    if (i+1) % 500 == 0:
        print(f"  {i+1:,} / {len(df):,}")

seq_df = pd.DataFrame(result_rows)
df     = pd.concat([df.reset_index(drop=True), seq_df.reset_index(drop=True)], axis=1)
print(f"Done. Shape: {df.shape}")


# ===== Notebook markdown cell 17 =====
# ## Step 6 — Current-Game Context Features


# ===== Notebook code cell 18 =====
current_home = (team_log[team_log["was_home"]==1][["espn_game_id","rest_days","back_to_back"]]
                .rename(columns={"rest_days":"home_rest_current","back_to_back":"home_b2b_current"}))
current_away = (team_log[team_log["was_home"]==0][["espn_game_id","rest_days","back_to_back"]]
                .rename(columns={"rest_days":"away_rest_current","back_to_back":"away_b2b_current"}))

df = df.merge(current_home, on="espn_game_id", how="left")
df = df.merge(current_away, on="espn_game_id", how="left")

if "neutral_site" in df.columns:
    df["neutral_site"] = df["neutral_site"].fillna(False).astype(int)
else:
    df["neutral_site"] = 0

print("Context features added.")
df[["home_rest_current","away_rest_current","home_b2b_current","away_b2b_current","neutral_site"]].describe().round(2)


# ===== Notebook markdown cell 19 =====
# ## Step 7 — Filter and Finalise


# ===== Notebook code cell 20 =====
print(f"Games before filter : {len(df):,}")

if REQUIRE_COMPLETE_SEQUENCES:
    df = df[df["home_seq_complete"] & df["away_seq_complete"]].reset_index(drop=True)
    print(f"Games after filter  : {len(df):,}  (dropped games lacking full {SEQ_LEN}-game history)")

df = df.sort_values(["game_date","espn_game_id"]).reset_index(drop=True)

print(f"Final shape : {df.shape}")
print(f"Seasons     : {sorted(df['season_label'].unique())}")
print(f"Date range  : {df['game_date'].min().date()} → {df['game_date'].max().date()}")

# Confirm 2025-26 rows are present and NaN targets are expected
n_2526 = (df["season_label"] == "2025-26").sum()
print(f"\n2025-26 games in output : {n_2526}")
if n_2526 > 0:
    print("  (spread_actual / total_actual / oreb_actual will be NaN for these — correct for prediction set)")


# ===== Notebook markdown cell 21 =====
# ## Step 8 — Sanity Checks


# ===== Notebook code cell 22 =====
print("="*50)
print("SANITY CHECKS")
print("="*50)

dom_cols = [f"home_dom_t{i}" for i in range(1, SEQ_LEN+1)] +            [f"away_dom_t{i}" for i in range(1, SEQ_LEN+1)]

print(f"\nDominance NaN rate (should be ~0 if REQUIRE_COMPLETE=True):")
print(df[dom_cols].isna().mean().round(4).to_string())

print(f"\nDominance range (should be 0-1):")
print(f"  min: {df[dom_cols].min().min():.4f}  max: {df[dom_cols].max().max():.4f}")

print(f"\nGames per season:")
print(df.groupby("season_label").size().rename("games").to_string())

# Column alignment check — critical: 2025-26 must have same feature columns as 2021-25
train_rows  = df[df["season_label"] != "2025-26"]
predict_rows = df[df["season_label"] == "2025-26"]
seq_ctx_cols = [c for c in df.columns if any(c.startswith(p) for p in
               ["home_dom_t","away_dom_t","home_rest_t","away_rest_t",
                "home_b2b_t","away_b2b_t","home_rest_current","away_rest_current",
                "home_b2b_current","away_b2b_current","neutral_site"])]
if predict_rows.empty:
    print("\nNo 2025-26 rows — column alignment check skipped.")
else:
    missing_in_pred = [c for c in seq_ctx_cols if predict_rows[c].isna().all()]
    if missing_in_pred:
        print(f"\nWARNING: these feature cols are all-NaN in 2025-26: {missing_in_pred}")
    else:
        print(f"\nColumn alignment check PASSED — all {len(seq_ctx_cols)} feature columns populated in 2025-26.")


# ===== Notebook markdown cell 23 =====
# ## Step 9 — Save


# ===== Notebook code cell 24 =====
OUT_DIR.mkdir(parents=True, exist_ok=True)
out_path = OUT_DIR / "features.parquet"
df.to_parquet(out_path, index=False)
size_mb = round(out_path.stat().st_size / 1e6, 2)
print(f"Saved: {out_path}  ({size_mb} MB)")
print(f"Shape : {df.shape}  |  {len(df.columns)} columns")
print(f"\nKey columns: {[c for c in df.columns[:8]]} ...")


# ===== Notebook markdown cell 25 =====
# ## Step 9b — Build Future Feature Rows From Schedule CSV (Optional)
#
# If `schedule_2025_26.csv` exists, this step builds **future game feature rows** with the **exact same sequence/context logic** used above.
#
# - Uses the combined `team_log` (including 2025-26 played games) for lookbacks.
# - Outputs `future_features_2025_26.parquet` for inference in `dataset.ipynb`.
#
# **Expected schedule columns:** `espn_game_id`, `game_date` (or `date`), `home_team_abbr`, `away_team_abbr`, optional `neutral_site`.


# ===== Notebook code cell 26 =====
schedule_path = DATA_DIR / "schedule_2025_26.csv"
future_out_parquet = OUT_DIR / "future_features_2025_26.parquet"
future_out_csv     = OUT_DIR / "future_features_2025_26.csv"

def current_rest_and_b2b(team, before_date):
    """Rest days & b2b going into before_date, based on last played game."""
    if team not in team_groups:
        return 7, 0
    past = team_groups[team]
    past = past[past["game_date"] < before_date]
    if len(past) == 0:
        return 7, 0
    last_date = past["game_date"].iloc[-1]
    rest = int((before_date - last_date).days)
    rest = min(rest, 14)
    b2b  = 1 if rest == 1 else 0
    return rest, b2b

if schedule_path.exists():
    sched = pd.read_csv(schedule_path)
    # Allow either `game_date` (YYYY-MM-DD) or `date` (YYYYMMDD int / str)
    if "game_date" in sched.columns:
        sched["game_date"] = pd.to_datetime(sched["game_date"])
    elif "date" in sched.columns:
        # date like 20260314 or '20260314'
        sched["game_date"] = pd.to_datetime(sched["date"].astype(str), format="%Y%m%d", errors="coerce")
    else:
        raise ValueError("schedule_2025_26.csv must include `game_date` or `date` column.")

    # Normalize required columns
    required = ["espn_game_id","home_team_abbr","away_team_abbr","game_date"]
    missing = [c for c in required if c not in sched.columns]
    if missing:
        raise ValueError(f"schedule_2025_26.csv missing columns: {missing}")

    if "neutral_site" not in sched.columns:
        sched["neutral_site"] = 0
    sched["neutral_site"] = sched["neutral_site"].fillna(0).astype(int)

    # Build future rows with the SAME seq feature mapping (t1 = most recent)
    future_rows = []
    for _, r in sched.iterrows():
        gd = r["game_date"]
        ht = r["home_team_abbr"]
        at = r["away_team_abbr"]

        h_dom, h_rest, h_b2b, h_ok = get_last_n(ht, gd, SEQ_LEN)
        a_dom, a_rest, a_b2b, a_ok = get_last_n(at, gd, SEQ_LEN)

        entry = {
            "espn_game_id": str(r["espn_game_id"]),
            "game_date": gd,
            "season_label": "2025-26",
            "home_team_abbr": ht,
            "away_team_abbr": at,
            "neutral_site": int(r["neutral_site"]),
            # Targets unknown for future games
            "spread_actual": np.nan,
            "total_actual": np.nan,
            "oreb_actual": np.nan,
        }

        for t, idx in enumerate(range(SEQ_LEN-1, -1, -1), start=1):
            entry[f"home_dom_t{t}"]  = h_dom[idx]
            entry[f"home_rest_t{t}"] = h_rest[idx]
            entry[f"home_b2b_t{t}"]  = h_b2b[idx]
            entry[f"away_dom_t{t}"]  = a_dom[idx]
            entry[f"away_rest_t{t}"] = a_rest[idx]
            entry[f"away_b2b_t{t}"]  = a_b2b[idx]

        # Current-game context from last played game (not in schedule)
        h_rest_cur, h_b2b_cur = current_rest_and_b2b(ht, gd)
        a_rest_cur, a_b2b_cur = current_rest_and_b2b(at, gd)
        entry["home_rest_current"] = h_rest_cur
        entry["away_rest_current"] = a_rest_cur
        entry["home_b2b_current"]  = h_b2b_cur
        entry["away_b2b_current"]  = a_b2b_cur

        # Completeness flags (optional)
        entry["home_seq_complete"] = h_ok
        entry["away_seq_complete"] = a_ok

        future_rows.append(entry)

    future_df = pd.DataFrame(future_rows).sort_values(["game_date","espn_game_id"]).reset_index(drop=True)

    # Optional: drop rows without full lookback (recommended for strict parity with training)
    if REQUIRE_COMPLETE_SEQUENCES:
        before = len(future_df)
        future_df = future_df[future_df["home_seq_complete"] & future_df["away_seq_complete"]].reset_index(drop=True)
        print(f"Dropped {before-len(future_df)} scheduled games lacking full {SEQ_LEN}-game history.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    future_df.to_parquet(future_out_parquet, index=False)
    future_df.to_csv(future_out_csv, index=False)
    print(f"Saved future features: {future_out_parquet.name}  |  rows={len(future_df):,}")
else:
    print(f"No schedule file found at {schedule_path}. Skipping future feature build.")


# ===== Notebook markdown cell 27 =====
# ## Done ✓
#
# **Output:** `features.parquet` — one row per game, all seasons combined.
#
# Key columns: `home_dom_t1..t10`, `away_dom_t1..t10`, `home_rest_t1..t10`, `away_rest_t1..t10`,
# `home_b2b_t1..t10`, `away_b2b_t1..t10`, `home_rest_current`, `away_rest_current`,
# `neutral_site`, `spread_actual`, `total_actual`, `oreb_actual`, `season_label`, `game_date`
#
# **Next:** Run `dataset.ipynb`
