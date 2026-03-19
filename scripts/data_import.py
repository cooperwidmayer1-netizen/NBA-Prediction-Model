"""01 Final Data Pipeline

Auto-converted from `final_data_updated.ipynb`.

Purpose:
    Collect raw ESPN data, build curated game/PBP datasets, and generate schedule files.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # NBA Data Pipeline
# ### Seasons: 2021-22 · 2022-23 · 2023-24 · 2024-25 · 2025-26 (Regular Season Only)
#
# Pulls, cleans, and saves NBA game + play-by-play data from the ESPN public API.
#
# **Run every cell top to bottom. No configuration needed.**
#
# **Outputs** (saved next to this notebook):
# - `games_curated.parquet/.csv` — one row per game (2021-25)
# - `pbp_curated.parquet/.csv` — one row per play (2021-25)
# - `games_curated_2025_26.parquet/.csv` — 2025-26 season (same schema)
# - `pbp_curated_2025_26.parquet/.csv` — 2025-26 PBP (same schema)
# - `pbp_validation_report.csv` / `pbp_validation_report_2025_26.csv`
#
# **Runtime:** ~15 min (game ID scan) + ~2 hrs (data fetch). Resume-safe — interrupted runs pick up where they left off.


# ===== Notebook markdown cell 2 =====
# ## Step 0 — Install Dependencies


# ===== Notebook code cell 3 =====
import subprocess, sys

for pkg in ["requests", "pandas", "numpy", "pyarrow"]:
    try:
        __import__(pkg)
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

print("All dependencies ready.")


# ===== Notebook markdown cell 4 =====
# ## Step 1 — Imports, Paths, Config, Helpers


# ===== Notebook code cell 5 =====
from __future__ import annotations
import json, random, time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 100)

# ── Output paths — all files land next to this notebook ───────────────────────
BASE_DIR       = Path(".")
RAW_JSON_DIR   = BASE_DIR / "raw_json"
RAW_JSON_DIR.mkdir(exist_ok=True)

GAME_ID_PATH         = BASE_DIR / "game_id_list.csv"
GAMES_PARQUET        = BASE_DIR / "games_curated.parquet"
GAMES_CSV            = BASE_DIR / "games_curated.csv"
PBP_PARQUET          = BASE_DIR / "pbp_curated.parquet"
PBP_CSV              = BASE_DIR / "pbp_curated.csv"
VALIDATION_CSV       = BASE_DIR / "pbp_validation_report.csv"

GAME_ID_2526_PATH    = BASE_DIR / "game_id_list_2025_26.csv"
GAMES_2526_PARQUET   = BASE_DIR / "games_curated_2025_26.parquet"
GAMES_2526_CSV       = BASE_DIR / "games_curated_2025_26.csv"
PBP_2526_PARQUET     = BASE_DIR / "pbp_curated_2025_26.parquet"
PBP_2526_CSV         = BASE_DIR / "pbp_curated_2025_26.csv"
VALIDATION_2526_CSV  = BASE_DIR / "pbp_validation_report_2025_26.csv"

# ── Season date ranges (regular season only — no play-in, no playoffs) ────────
SEASON_RANGES = {
    "2021-22": ("2021-10-19", "2022-04-10"),
    "2022-23": ("2022-10-18", "2023-04-09"),
    "2023-24": ("2023-10-24", "2024-04-14"),
    "2024-25": ("2024-10-22", "2025-04-13"),
    "2025-26": ("2025-10-28", date.today().isoformat()),  # completed games through today (update if running later)
}
SEASONS_2125 = ["2021-22", "2022-23", "2023-24", "2024-25"]
SEASONS_2526 = ["2025-26"]

# ── API ───────────────────────────────────────────────────────────────────────
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
SUMMARY_URL    = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
RETRIES        = 8
TIMEOUT        = 30
PER_DAY_DELAY  = 0.15
PER_GAME_DELAY = 0.35

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
    "Referer": "https://www.espn.com/",
    "Origin": "https://www.espn.com",
})

# ── Box score stat map ────────────────────────────────────────────────────────
BOX_SCORE_STAT_MAP = {
    "fieldGoalsMade-fieldGoalsAttempted":                     ("fgm", "fga"),
    "fieldGoalPct":                                           ("fg_pct",),
    "threePointFieldGoalsMade-threePointFieldGoalsAttempted": ("fg3m", "fg3a"),
    "threePointFieldGoalPct":                                 ("fg3_pct",),
    "freeThrowsMade-freeThrowsAttempted":                     ("ftm", "fta"),
    "freeThrowPct":                                           ("ft_pct",),
    "totalRebounds":                                          ("reb",),
    "offensiveRebounds":                                      ("oreb",),
    "defensiveRebounds":                                      ("dreb",),
    "assists":                                                ("ast",),
    "steals":                                                 ("stl",),
    "blocks":                                                 ("blk",),
    "turnovers":                                              ("to",),
    "teamTurnovers":                                          ("team_to",),
    "totalTurnovers":                                         ("total_to",),
    "technicalFouls":                                         ("tech_fouls",),
    "totalTechnicalFouls":                                    ("total_tech_fouls",),
    "flagrantFouls":                                          ("flagrant_fouls",),
    "turnoverPoints":                                         ("opp_points_off_to",),
    "fastBreakPoints":                                        ("fast_break_pts",),
    "pointsInPaint":                                          ("paint_pts",),
    "fouls":                                                  ("fouls",),
    "largestLead":                                            ("largest_lead",),
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_numeric(value):
    if value is None: return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)): return float(value)
    text = str(value).strip()
    if text == "": return np.nan
    try: return float(text)
    except ValueError: return np.nan

def parse_made_attempted(value):
    text = "" if value is None else str(value).strip()
    if "-" not in text: return np.nan, np.nan
    left, right = text.split("-", 1)
    return parse_numeric(left), parse_numeric(right)

def clock_to_seconds(value):
    if value is None: return np.nan
    text = str(value).strip()
    if text == "": return np.nan
    if ":" in text:
        left, right = text.split(":", 1)
        try: return float(left) * 60 + float(right)
        except ValueError: return np.nan
    try: return float(text)
    except ValueError: return np.nan

def game_seconds_elapsed(period, clock_display):
    sec_rem = clock_to_seconds(clock_display)
    if pd.isna(period) or pd.isna(sec_rem): return np.nan
    p = int(period)
    if p <= 4: return (p - 1) * 720 + (720 - sec_rem)
    return 2880 + (p - 5) * 300 + (300 - sec_rem)

def pct_missing(series): return round(series.isna().mean() * 100, 2)
def season_year_from_label(label): return int(label.split("-")[1]) + 2000

def get_json(url, params, retries=RETRIES, timeout=TIMEOUT, base_delay=0.35):
    for attempt in range(retries):
        try:
            time.sleep(base_delay + random.random() * 0.25)
            resp = SESSION.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 503):
                time.sleep(min(90, (2 ** attempt) + random.random() * 3)); continue
            if 500 <= resp.status_code < 600:
                time.sleep(min(60, (2 ** attempt) + random.random() * 2)); continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            time.sleep(min(60, (2 ** attempt) + random.random() * 2))
    return {}

print("Setup complete.")


# ===== Notebook markdown cell 6 =====
# ## Step 2 — Extraction Helpers (Game-Level + PBP)


# ===== Notebook code cell 7 =====
# ── Game ID fetching ──────────────────────────────────────────────────────────
def daterange(start, end):
    cur = start
    while cur <= end:
        yield cur; cur += timedelta(days=1)

def normalize_event_row(event, season_label):
    comps = event.get("competitions", [])
    if not comps: return None
    comp = comps[0]
    competitors = comp.get("competitors", [])
    if len(competitors) != 2: return None
    home = next((c for c in competitors if c.get("homeAway") == "home"), None)
    away = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if not home or not away: return None
    game_date = str(comp.get("date", ""))[:10].replace("-", "")
    return {
        "espn_game_id": str(event.get("id")),
        "date":         int(game_date) if game_date.isdigit() else pd.NA,
        "season":       season_year_from_label(season_label),
        "season_label": season_label,
        "home_team":    home.get("team", {}).get("abbreviation"),
        "away_team":    away.get("team", {}).get("abbreviation"),
        "home_team_id": pd.to_numeric(home.get("team", {}).get("id"), errors="coerce"),
        "away_team_id": pd.to_numeric(away.get("team", {}).get("id"), errors="coerce"),
    }

def fetch_game_ids(seasons):
    rows = []
    for season_label in seasons:
        start_str, end_str = SEASON_RANGES[season_label]
        start = date.fromisoformat(start_str)
        end   = date.fromisoformat(end_str)
        days  = list(daterange(start, end))
        print(f"{season_label}: scanning {len(days)} dates...")
        for idx, day in enumerate(days, 1):
            payload = get_json(SCOREBOARD_URL, {"dates": day.strftime("%Y%m%d"), "limit": 1000}, base_delay=PER_DAY_DELAY)
            for event in payload.get("events", []):
                row = normalize_event_row(event, season_label)
                if row: rows.append(row)
            if idx % 60 == 0: print(f"  {idx}/{len(days)} dates checked")
    if not rows: return pd.DataFrame()
    games = pd.DataFrame(rows)
    return games.drop_duplicates("espn_game_id").sort_values(["season","date","espn_game_id"]).reset_index(drop=True)

# ── Game-level extraction ─────────────────────────────────────────────────────
def get_competitor_pair(sj):
    comps = sj["header"]["competitions"][0]["competitors"]
    return next(c for c in comps if c["homeAway"]=="home"), next(c for c in comps if c["homeAway"]=="away")

def get_team_boxscore(sj, side):
    for tb in sj.get("boxscore",{}).get("teams",[]):
        if tb.get("homeAway") == side: return tb
    return {}

def extract_boxscore_stats(sj, side):
    out = {}
    for stat in get_team_boxscore(sj, side).get("statistics", []):
        name, val = stat.get("name"), stat.get("displayValue")
        if name not in BOX_SCORE_STAT_MAP: continue
        mapped = BOX_SCORE_STAT_MAP[name]
        if len(mapped) == 2:
            l, r = parse_made_attempted(val)
            out[f"{side}_{mapped[0]}"] = l; out[f"{side}_{mapped[1]}"] = r
        else:
            out[f"{side}_{mapped[0]}"] = parse_numeric(val)
    return out

def extract_pickcenter(sj, idx):
    out = {}
    pc = sj.get("pickcenter", [])
    if idx >= len(pc): return out
    block = pc[idx]; pfx = f"pickcenter_{idx}"
    ao = block.get("awayTeamOdds",{}); ho = block.get("homeTeamOdds",{})
    ar = ao.get("spreadRecord",{}); hr = ho.get("spreadRecord",{})
    out[f"{pfx}_provider"]           = block.get("provider",{}).get("name")
    out[f"{pfx}_spread"]             = parse_numeric(block.get("spread"))
    out[f"{pfx}_over_under"]         = parse_numeric(block.get("overUnder"))
    out[f"{pfx}_over_odds"]          = parse_numeric(block.get("overOdds"))
    out[f"{pfx}_under_odds"]         = parse_numeric(block.get("underOdds"))
    out[f"{pfx}_away_ml"]            = parse_numeric(ao.get("moneyLine"))
    out[f"{pfx}_home_ml"]            = parse_numeric(ho.get("moneyLine"))
    out[f"{pfx}_away_win_pct"]       = parse_numeric(ao.get("winPercentage"))
    out[f"{pfx}_home_win_pct"]       = parse_numeric(ho.get("winPercentage"))
    out[f"{pfx}_away_avg_score"]     = parse_numeric(ao.get("averageScore"))
    out[f"{pfx}_home_avg_score"]     = parse_numeric(ho.get("averageScore"))
    out[f"{pfx}_away_spread_wins"]   = parse_numeric(ar.get("wins"))
    out[f"{pfx}_away_spread_losses"] = parse_numeric(ar.get("losses"))
    out[f"{pfx}_away_spread_pushes"] = parse_numeric(ar.get("pushes"))
    out[f"{pfx}_home_spread_wins"]   = parse_numeric(hr.get("wins"))
    out[f"{pfx}_home_spread_losses"] = parse_numeric(hr.get("losses"))
    out[f"{pfx}_home_spread_pushes"] = parse_numeric(hr.get("pushes"))
    return out

def extract_game_row(sj, meta):
    comp = sj["header"]["competitions"][0]
    home, away = get_competitor_pair(sj)
    out = {
        "espn_game_id":        str(meta["espn_game_id"]),
        "season":              meta["season"],
        "season_label":        meta["season_label"],
        "game_date_int":       meta["date"],
        "game_date_utc":       comp.get("date"),
        "neutral_site":        comp.get("neutralSite"),
        "play_by_play_source": comp.get("playByPlaySource"),
        "boxscore_source":     comp.get("boxscoreSource"),
        "home_team_id":        str(home["team"]["id"]),
        "home_team_abbr":      home["team"].get("abbreviation"),
        "home_team_name":      home["team"].get("displayName"),
        "away_team_id":        str(away["team"]["id"]),
        "away_team_abbr":      away["team"].get("abbreviation"),
        "away_team_name":      away["team"].get("displayName"),
        "home_score_actual":   parse_numeric(home.get("score")),
        "away_score_actual":   parse_numeric(away.get("score")),
        "attendance":          parse_numeric(sj.get("gameInfo",{}).get("attendance")),
        "venue_full_name":     sj.get("gameInfo",{}).get("venue",{}).get("fullName"),
        "venue_city":          sj.get("gameInfo",{}).get("venue",{}).get("address",{}).get("city"),
        "venue_state":         sj.get("gameInfo",{}).get("venue",{}).get("address",{}).get("state"),
    }
    out["spread_actual"]         = out["home_score_actual"] - out["away_score_actual"]
    out["total_actual"]          = out["home_score_actual"] + out["away_score_actual"]
    out.update(extract_pickcenter(sj, 0))
    out.update(extract_pickcenter(sj, 1))
    out.update(extract_boxscore_stats(sj, "home"))
    out.update(extract_boxscore_stats(sj, "away"))
    out["combined_oreb_actual"]  = out.get("home_oreb", np.nan) + out.get("away_oreb", np.nan)
    out["market_spread_primary"] = out.get("pickcenter_0_spread", np.nan)
    out["market_total_primary"]  = out.get("pickcenter_0_over_under", np.nan)
    return out

# ── PBP extraction ────────────────────────────────────────────────────────────
def participant_id(participants, idx):
    try: return str(participants[idx]["athlete"]["id"])
    except: return None

def parse_pbp(sj, game_row):
    plays = sj.get("plays", [])
    if not plays: return pd.DataFrame()
    wp_lookup = {str(e.get("playId")): parse_numeric(e.get("homeWinPercentage")) for e in sj.get("winprobability",[])}
    rows = []
    for raw_idx, play in enumerate(plays):
        period  = play.get("period",{}).get("number")
        clock   = play.get("clock",{}).get("displayValue")
        parts   = play.get("participants",[])
        play_id = str(play.get("id")) if play.get("id") is not None else None
        hs      = parse_numeric(play.get("homeScore"))
        aws     = parse_numeric(play.get("awayScore"))
        rows.append({
            "espn_game_id":     game_row["espn_game_id"],
            "season":           game_row["season"],
            "season_label":     game_row["season_label"],
            "game_date_int":    game_row["game_date_int"],
            "home_team_id":     game_row["home_team_id"],
            "away_team_id":     game_row["away_team_id"],
            "play_id":          play_id,
            "raw_order":        raw_idx,
            "sequence_num":     pd.to_numeric(play.get("sequenceNumber"), errors="coerce"),
            "wallclock":        play.get("wallclock"),
            "period":           pd.to_numeric(period, errors="coerce"),
            "clock":            clock,
            "clock_sec_rem":    clock_to_seconds(clock),
            "game_sec_elapsed": game_seconds_elapsed(period, clock),
            "play_type_id":     pd.to_numeric(play.get("type",{}).get("id"), errors="coerce"),
            "play_type":        play.get("type",{}).get("text"),
            "play_text":        play.get("text"),
            "short_desc":       play.get("shortDescription"),
            "team_id":          str(play.get("team",{}).get("id")) if play.get("team",{}).get("id") is not None else None,
            "scoring_play":     int(bool(play.get("scoringPlay", False))),
            "score_value":      parse_numeric(play.get("scoreValue")),
            "points_attempted": parse_numeric(play.get("pointsAttempted")),
            "home_score":       hs,
            "away_score":       aws,
            "score_diff":       (hs - aws) if (not pd.isna(hs) and not pd.isna(aws)) else np.nan,
            "shooting_play":    int(bool(play.get("shootingPlay", False))),
            "x":                parse_numeric(play.get("coordinate",{}).get("x")),
            "y":                parse_numeric(play.get("coordinate",{}).get("y")),
            "p1_id":            participant_id(parts, 0),
            "p2_id":            participant_id(parts, 1),
            "p3_id":            participant_id(parts, 2),
            "num_participants": len(parts),
            "home_wp":          wp_lookup.get(play_id, np.nan),
        })
    df = pd.DataFrame(rows)
    # Forward-fill scores — non-scoring plays inherit last known score
    df["home_score"] = df["home_score"].ffill().fillna(0)
    df["away_score"] = df["away_score"].ffill().fillna(0)
    df["score_diff"] = df["home_score"] - df["away_score"]
    for col in ["x","y"]:
        df.loc[df[col].abs() > 1e6, col] = np.nan
    df = df.sort_values(["period","game_sec_elapsed","clock_sec_rem","sequence_num","raw_order"],
                        ascending=[True,True,False,True,True], na_position="last").reset_index(drop=True)
    df["play_order"]      = np.arange(1, len(df)+1)
    # Within-game diffs only — never bleeds across games
    df["home_score_diff"] = df.groupby("espn_game_id")["home_score"].diff().fillna(0)
    df["away_score_diff"] = df.groupby("espn_game_id")["away_score"].diff().fillna(0)
    df["is_offensive_rebound"] = (df["play_type"] == "Offensive Rebound").astype(int)
    df["is_defensive_rebound"] = (df["play_type"] == "Defensive Rebound").astype(int)
    df["is_turnover"]          = df["play_type"].astype(str).str.contains("Turnover", na=False).astype(int)
    df["is_timeout"]           = df["play_type"].astype(str).str.contains("Timeout",  na=False).astype(int)
    df["is_substitution"]      = (df["play_type"] == "Substitution").astype(int)
    return df

def validate_pbp_vs_header(game_row, pbp_df):
    if pbp_df.empty:
        return {"espn_game_id": game_row["espn_game_id"], "pbp_rows": 0,
                "pbp_home_final": np.nan, "pbp_away_final": np.nan,
                "header_home_final": game_row["home_score_actual"],
                "header_away_final": game_row["away_score_actual"],
                "final_match": False, "max_elapsed": np.nan, "end_game_rows": 0}
    end_rows  = pbp_df[pbp_df["play_type"] == "End Game"]
    final_row = end_rows.iloc[-1] if not end_rows.empty else pbp_df.sort_values(["period","game_sec_elapsed","play_order"]).iloc[-1]
    return {
        "espn_game_id":      game_row["espn_game_id"],
        "pbp_rows":          len(pbp_df),
        "pbp_home_final":    final_row["home_score"],
        "pbp_away_final":    final_row["away_score"],
        "header_home_final": game_row["home_score_actual"],
        "header_away_final": game_row["away_score_actual"],
        "final_match":       bool(final_row["home_score"] == game_row["home_score_actual"] and
                                  final_row["away_score"] == game_row["away_score_actual"]),
        "max_elapsed":       pbp_df["game_sec_elapsed"].max(),
        "end_game_rows":     int((pbp_df["play_type"] == "End Game").sum()),
    }

print("All helpers loaded.")


# ===== Notebook markdown cell 8 =====
# ## Step 3 — Shared Fetch + Build Function
#
# Single function used identically for both the 2021-25 training data and the 2025-26 prediction data.
# This guarantees identical schema and cleaning logic between both datasets.


# ===== Notebook code cell 9 =====
def fetch_and_build(seasons, game_id_path, games_parquet, games_csv,
                    pbp_parquet, pbp_csv, validation_csv, label=""):
    """
    Full pipeline for a set of seasons:
      1. Load or fetch game IDs
      2. Fetch / load raw JSON for each game
      3. Parse game rows + PBP
      4. Clean (drop cancelled, dedup, flag mismatches)
      5. Save parquet + csv
    Returns: (games_curated, pbp_curated, validation_df)
    """

    # ── Game IDs ──────────────────────────────────────────────────────────────
    if game_id_path.exists():
        game_ids = pd.read_csv(game_id_path)
        print(f"{label} Loaded {len(game_ids)} game IDs from {game_id_path.name}")
    else:
        game_ids = fetch_game_ids(seasons)
        game_ids.to_csv(game_id_path, index=False)
        print(f"{label} Saved {len(game_ids)} game IDs to {game_id_path.name}")

    game_ids["espn_game_id"] = game_ids["espn_game_id"].astype(str)
    print(game_ids.groupby("season_label").size().to_string())

    # ── Fetch + parse ─────────────────────────────────────────────────────────
    game_rows, pbp_frames, validation_rows, missing, bad = [], [], [], [], []
    total = len(game_ids)

    for idx, (_, meta) in enumerate(game_ids.iterrows(), 1):
        gid  = str(meta["espn_game_id"])
        path = RAW_JSON_DIR / f"{gid}.json"

        if not path.exists():
            payload = get_json(SUMMARY_URL, {"event": gid}, base_delay=PER_GAME_DELAY)
            if not payload:
                print(f"  [{idx}/{total}] FAILED: {gid}")
                missing.append(gid); continue
            path.write_text(json.dumps(payload))

        if idx % 500 == 0:
            print(f"  [{idx}/{total}] processed...")

        try:
            sj         = json.loads(path.read_text())
            game_row   = extract_game_row(sj, meta)
            pbp_df     = parse_pbp(sj, game_row)
            validation = validate_pbp_vs_header(game_row, pbp_df)
            game_rows.append(game_row)
            pbp_frames.append(pbp_df)
            validation_rows.append(validation)
        except Exception as exc:
            bad.append((gid, str(exc)))

    print(f"\n{label} Parsed: {len(game_rows)} games | Failed: {len(missing)} | Errors: {len(bad)}")
    if bad:
        for gid, err in bad[:5]: print(f"  {gid}: {err}")

    # ── Assemble ──────────────────────────────────────────────────────────────
    games = pd.DataFrame(game_rows).sort_values(["season","game_date_int","espn_game_id"]).reset_index(drop=True)
    pbp   = pd.concat(pbp_frames, ignore_index=True) if pbp_frames else pd.DataFrame()
    val   = pd.DataFrame(validation_rows).sort_values("espn_game_id").reset_index(drop=True)

    # ── Clean: drop cancelled / postponed (0 pbp rows, 0-0 scores) ───────────
    cancelled = val.loc[
        (val["pbp_rows"]==0) & (val["header_home_final"]==0) & (val["header_away_final"]==0),
        "espn_game_id"
    ].astype(str).tolist()
    games = games[~games["espn_game_id"].astype(str).isin(cancelled)].reset_index(drop=True)
    pbp   = pbp[~pbp["espn_game_id"].astype(str).isin(cancelled)].reset_index(drop=True) if not pbp.empty else pbp
    val   = val[~val["espn_game_id"].astype(str).isin(cancelled)].reset_index(drop=True)
    print(f"  Removed {len(cancelled)} cancelled/postponed games")

    # ── Clean: drop duplicate sequence_num rows ───────────────────────────────
    if not pbp.empty:
        before = len(pbp)
        pbp = pbp.drop_duplicates(subset=["espn_game_id","sequence_num"], keep="first").reset_index(drop=True)
        print(f"  Removed {before - len(pbp)} duplicate sequence_num rows")

    # ── Flag minor score mismatches (keep, mark) ──────────────────────────────
    mismatch_ids = val.loc[(~val["final_match"]) & (val["pbp_rows"]>0), "espn_game_id"].astype(str).tolist()
    games["score_mismatch_flag"] = games["espn_game_id"].astype(str).isin(mismatch_ids).astype(int)
    print(f"  Flagged {len(mismatch_ids)} score-mismatch games (kept)")

    # ── Save ──────────────────────────────────────────────────────────────────
    games.to_parquet(games_parquet, index=False)
    games.to_csv(games_csv, index=False)
    pbp.to_parquet(pbp_parquet, index=False)
    pbp.to_csv(pbp_csv, index=False)
    val.to_csv(validation_csv, index=False)

    print(f"\nFinal shapes:")
    print(f"  games : {games.shape}  →  {games_csv.name}")
    print(f"  pbp   : {pbp.shape}  →  {pbp_csv.name}")

    return games, pbp, val

print("fetch_and_build() defined.")


# ===== Notebook markdown cell 10 =====
# ## Step 4 — Fetch 2021-25 Training Data
#
# Runtime: ~15 min (IDs) + ~2 hrs (data). Fully resume-safe.


# ===== Notebook code cell 11 =====
games_curated, pbp_curated, validation_df = fetch_and_build(
    seasons       = SEASONS_2125,
    game_id_path  = GAME_ID_PATH,
    games_parquet = GAMES_PARQUET,
    games_csv     = GAMES_CSV,
    pbp_parquet   = PBP_PARQUET,
    pbp_csv       = PBP_CSV,
    validation_csv= VALIDATION_CSV,
    label         = "[2021-25]",
)


# ===== Notebook markdown cell 12 =====
# ## Step 5 — Fetch 2025-26 Prediction Data
#
# Uses the **exact same** `fetch_and_build()` function — identical parsing, cleaning, and schema.
# Output files have `_2025_26` suffix to keep them separate from training data.
#
# **Run this every time you want updated 2025-26 data.** Delete `game_id_list_2025_26.csv` first
# to re-scan for newly scheduled games, or leave it to skip straight to data fetching.


# ===== Notebook code cell 13 =====
games_2526, pbp_2526, validation_2526 = fetch_and_build(
    seasons       = SEASONS_2526,
    game_id_path  = GAME_ID_2526_PATH,
    games_parquet = GAMES_2526_PARQUET,
    games_csv     = GAMES_2526_CSV,
    pbp_parquet   = PBP_2526_PARQUET,
    pbp_csv       = PBP_2526_CSV,
    validation_csv= VALIDATION_2526_CSV,
    label         = "[2025-26]",
)


# ===== Notebook markdown cell 14 =====
# ## Step 6 — Health Check


# ===== Notebook code cell 15 =====
def health_check(games, pbp, val, label=""):
    print(f"{'='*55}")
    print(f"  HEALTH CHECK {label}")
    print(f"{'='*55}")
    print(f"  Games     : {games['espn_game_id'].nunique()}")
    print(games.groupby("season_label").size().rename("games").to_string())
    print(f"  PBP rows  : {len(pbp):,}")
    print(f"  Score match rate : {round(val['final_match'].mean()*100,2)}%")
    print(f"  home_wp missing  : {pct_missing(pbp['home_wp'])}%")
    print(f"  Mismatch flagged : {int(games['score_mismatch_flag'].sum())}")
    print()
    print(games[["spread_actual","total_actual","combined_oreb_actual"]].describe().round(2).to_string())
    print()

health_check(games_curated, pbp_curated, validation_df,   "[2021-25]")
health_check(games_2526,    pbp_2526,    validation_2526,  "[2025-26]")

# ── Column schema match check — critical for prediction integrity ─────────────
cols_2125 = set(games_curated.columns)
cols_2526 = set(games_2526.columns)
only_in_2125 = cols_2125 - cols_2526
only_in_2526 = cols_2526 - cols_2125

if only_in_2125:
    print(f"WARNING: columns in 2021-25 but NOT in 2025-26: {sorted(only_in_2125)}")
if only_in_2526:
    print(f"WARNING: columns in 2025-26 but NOT in 2021-25: {sorted(only_in_2526)}")
if not only_in_2125 and not only_in_2526:
    print("Schema check PASSED — games tables have identical columns.")


# ===== Notebook markdown cell 16 =====
# ## Done ✓
#
# **Key files produced:**
#
# | File | Description |
# |---|---|
# | `games_curated.parquet` | 2021-25 game-level data, one row per game |
# | `pbp_curated.parquet` | 2021-25 play-by-play, one row per play |
# | `games_curated_2025_26.parquet` | 2025-26 game-level data, identical schema |
# | `pbp_curated_2025_26.parquet` | 2025-26 play-by-play, identical schema |
#
# **Next:** Run `features.ipynb` — it loads both files automatically and produces a single `features.parquet` covering all seasons.


# ===== Notebook code cell 17 =====
# --- Build schedule_2025_26.csv for games AFTER March 13, 2026 (Mar 14 -> Apr 12) ---
# Uses ESPN's scoreboard JSON (no key). We request one day at a time (most reliable).
# NOTE: If you're not on Cooper's machine, CHANGE DATA_DIR to your project folder.

from pathlib import Path
import datetime as dt
import time
import requests
import pandas as pd

# ⚠️ CHANGE THIS if you're on a different machine / folder structure
DATA_DIR = Path("/Users/cdwid/Desktop/STOR 538/Playoff Project/")

OUT_PATH = DATA_DIR / "schedule_2025_26.csv"

START_DATE = dt.date(2026, 3, 14)
END_DATE   = dt.date(2026, 4, 12)

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"

rows = []
session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0"
})

d = START_DATE
while d <= END_DATE:
    dates_param = d.strftime("%Y%m%d")
    url = f"{BASE}?dates={dates_param}"
    r = session.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()

    events = data.get("events", []) or []
    for ev in events:
        game_id = ev.get("id")

        # ESPN structure: competitions[0].competitors contains home/away
        comp = (ev.get("competitions") or [{}])[0]
        competitors = comp.get("competitors", []) or []

        home_abbr = None
        away_abbr = None
        for c in competitors:
            team = c.get("team", {}) or {}
            abbr = team.get("abbreviation")
            if c.get("homeAway") == "home":
                home_abbr = abbr
            elif c.get("homeAway") == "away":
                away_abbr = abbr

        # Neutral site flag (best-effort; ESPN sometimes omits)
        neutral_site = bool(comp.get("neutralSite", False))

        # ISO start time if present
        start_time = comp.get("date") or ev.get("date")  # e.g. "2026-03-14T23:00Z"

        # Only keep rows that look like real scheduled games
        if game_id and home_abbr and away_abbr:
            rows.append({
                "espn_game_id": game_id,
                "game_date": d.isoformat(),          # local date bucket used for query
                "start_time_utc": start_time,        # ISO string from ESPN (usually UTC)
                "home_team_abbr": home_abbr,
                "away_team_abbr": away_abbr,
                "neutral_site": neutral_site
            })

    # be polite; avoid hammering
    time.sleep(0.15)
    d += dt.timedelta(days=1)

schedule_df = pd.DataFrame(rows).drop_duplicates(subset=["espn_game_id"]).sort_values(
    ["game_date", "start_time_utc", "home_team_abbr", "away_team_abbr"]
)

if schedule_df.empty:
    raise RuntimeError(
        "No games returned by ESPN for Mar 14–Apr 12, 2026. "
        "Double-check dates, internet, or ESPN endpoint availability."
    )

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
schedule_df.to_csv(OUT_PATH, index=False)

print(f"Saved {len(schedule_df)} games to: {OUT_PATH}")
print(schedule_df.head(10))
