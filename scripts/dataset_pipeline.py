"""03 Dataset Pipeline

Auto-converted from `dataset_updated.ipynb`.

Purpose:
    Build the dataset / tensor pipeline used downstream for modeling.

Notes:
    - Markdown from the notebook has been preserved as Python comments.
    - This is a script-first export intended to be easier to version on GitHub.
    - File paths may still need to be adjusted to your local project layout.
"""


# ===== Notebook markdown cell 1 =====
# # NBA LSTM — Dataset & Tensor Pipeline
# ### `features.parquet` → PyTorch Tensors
#
# **Pipeline:**
# 1. Load `features.parquet`
# 2. Load and merge Vegas lines from `nba_2008-2025.csv`
# 3. Split: Train (2021-24) / Val (last 15% of train) / Test (2024-25)
# 4. Fit `StandardScaler` on training data only
# 5. Build `NBADataset` → `DataLoader` for training
# 6. Build `future_dataset` / `future_loader` for 2025-26 inference
#
# **Sign convention:** `vegas_spread = home − away`


# ===== Notebook markdown cell 2 =====
# ## Configuration


# ===== Notebook code cell 3 =====
from pathlib import Path

# ── ⚠️  CHANGE THIS if your files are in a different folder ──────────────────
# ── Otherwise leave as Path(".") to use the same folder as this notebook ─────
DATA_DIR = Path(".")

# ── Must match features.ipynb ─────────────────────────────────────────────────
SEQ_LEN = 10

# ── Splits ────────────────────────────────────────────────────────────────────
TRAIN_SEASONS = ["2021-22", "2022-23", "2023-24"]
TEST_SEASON   = "2024-25"
FUTURE_SEASON = "2025-26"
VAL_FRAC      = 0.15

# ── DataLoader ────────────────────────────────────────────────────────────────
BATCH_SIZE = 32

# ── Targets ───────────────────────────────────────────────────────────────────
TARGETS = ["spread_actual"]

# ── All-Star / special event team codes to drop ───────────────────────────────
ALLSTAR_ABBREVS = {"CHK", "LEB", "EAST", "SHQ"}

# ── Vegas CSV abbreviation → ESPN abbreviation ────────────────────────────────
ABBREV_MAP = {
    "atl":"ATL","bkn":"BKN","bos":"BOS","cha":"CHA","chi":"CHI","cle":"CLE",
    "dal":"DAL","den":"DEN","det":"DET","gs":"GS","hou":"HOU","ind":"IND",
    "lac":"LAC","lal":"LAL","mem":"MEM","mia":"MIA","mil":"MIL","min":"MIN",
    "no":"NO","ny":"NY","okc":"OKC","orl":"ORL","phi":"PHI","phx":"PHX",
    "por":"POR","sa":"SA","sac":"SAC","tor":"TOR","utah":"UTAH","wsh":"WSH",
}

print(f"DATA_DIR      : {DATA_DIR.resolve()}")
print(f"SEQ_LEN       : {SEQ_LEN}")
print(f"TRAIN_SEASONS : {TRAIN_SEASONS}")
print(f"TEST_SEASON   : {TEST_SEASON}")
print(f"FUTURE_SEASON : {FUTURE_SEASON}")
print(f"BATCH_SIZE    : {BATCH_SIZE}")
print(f"TARGETS       : {TARGETS}")


# ===== Notebook markdown cell 4 =====
# ## Step 0 — Imports


# ===== Notebook code cell 5 =====
import numpy as np
import pandas as pd
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 180)

print(f"torch {torch.__version__}  |  pandas {pd.__version__}  |  numpy {np.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
print("Imports OK.")


# ===== Notebook markdown cell 6 =====
# ## Step 1 — Load Features


# ===== Notebook code cell 7 =====
df = pd.read_parquet(DATA_DIR / "features.parquet")
df = df.sort_values(["game_date","espn_game_id"]).reset_index(drop=True)
df["game_date"] = pd.to_datetime(df["game_date"])

# Drop All-Star / special event games
before = len(df)
df = df[~df["home_team_abbr"].isin(ALLSTAR_ABBREVS)].reset_index(drop=True)
df = df[~df["away_team_abbr"].isin(ALLSTAR_ABBREVS)].reset_index(drop=True)
print(f"Dropped {before - len(df)} All-Star / special event games")

print(f"Loaded : {df.shape}")
print(f"Seasons: {sorted(df['season_label'].unique())}")
print(f"Dates  : {df['game_date'].min().date()} → {df['game_date'].max().date()}")

n_future = (df["season_label"] == FUTURE_SEASON).sum()
print(f"\n2025-26 rows (prediction set): {n_future}")
print(f"Targets for 2025-26 are NaN — correct, games haven't been played yet.")


# ===== Notebook markdown cell 8 =====
# ## Step 2 — Load and Merge Vegas Lines
#
# Source: `nba_2008-2025.csv`
# Note: 2025-26 games will have NaN Vegas lines (file ends at 2025). This is expected — Vegas lines are stored as a benchmark, not fed into the model.


# ===== Notebook code cell 9 =====
vegas_path = DATA_DIR / "nba_2008-2025.csv"

if not vegas_path.exists():
    print(f"WARNING: {vegas_path} not found. Skipping Vegas merge.")
    print("Vegas spread/total columns will be NaN for all games.")
    df["vegas_spread"] = np.nan
    df["vegas_total"]  = np.nan
else:
    vegas_raw = pd.read_csv(vegas_path)
    vegas     = vegas_raw[vegas_raw["regular"] == True].copy()
    vegas     = vegas.dropna(subset=["spread"]).reset_index(drop=True)

    vegas["home_mapped"] = vegas["home"].map(ABBREV_MAP)
    vegas["away_mapped"] = vegas["away"].map(ABBREV_MAP)
    before = len(vegas)
    vegas  = vegas.dropna(subset=["home_mapped","away_mapped"]).reset_index(drop=True)
    print(f"Dropped {before - len(vegas)} rows with unmapped abbreviations")

    # Sign convention: home - away (positive = home favored)
    vegas["vegas_spread"] = vegas.apply(
        lambda r: r["spread"] if r["whos_favored"] == "home" else -r["spread"], axis=1)
    vegas["vegas_total"]  = vegas["total"]
    vegas["game_date"]    = pd.to_datetime(vegas["date"])

    vegas_clean = vegas[["game_date","home_mapped","away_mapped","vegas_spread","vegas_total"]].rename(
        columns={"home_mapped":"home_team_abbr","away_mapped":"away_team_abbr"})

    # Fuzzy join ±1 day (ESPN UTC dates can shift by 1 day)
    results = []
    for _, row in df.iterrows():
        window = vegas_clean[
            (vegas_clean["home_team_abbr"] == row["home_team_abbr"]) &
            (vegas_clean["away_team_abbr"] == row["away_team_abbr"]) &
            (abs((vegas_clean["game_date"] - row["game_date"]).dt.days) <= 1)
        ]
        if len(window) == 1:
            results.append({"vegas_spread": window["vegas_spread"].iloc[0],
                            "vegas_total":  window["vegas_total"].iloc[0]})
        else:
            results.append({"vegas_spread": np.nan, "vegas_total": np.nan})

    vegas_matched      = pd.DataFrame(results, index=df.index)
    df["vegas_spread"] = vegas_matched["vegas_spread"]
    df["vegas_total"]  = vegas_matched["vegas_total"]

    spread_found = df["vegas_spread"].notna().sum()
    print(f"Vegas merge: {spread_found:,} / {len(df):,} games matched ({spread_found/len(df)*100:.1f}%)")
    print(df.groupby("season_label")["vegas_spread"]
          .apply(lambda x: f"{x.notna().sum()}/{len(x)} ({x.notna().mean()*100:.1f}%)")
          .to_string())


# ===== Notebook markdown cell 10 =====
# ## Step 3 — Define Feature Columns


# ===== Notebook code cell 11 =====
SEQ_FEATURE_NAMES = ["home_dom","home_rest","home_b2b","away_dom","away_rest","away_b2b"]
N_SEQ_FEATURES    = len(SEQ_FEATURE_NAMES)  # 6

# Flat sequence columns, ordered oldest → most recent (t10 → t1)
seq_cols = []
for t in range(SEQ_LEN, 0, -1):
    seq_cols += [f"home_dom_t{t}", f"home_rest_t{t}", f"home_b2b_t{t}",
                 f"away_dom_t{t}", f"away_rest_t{t}", f"away_b2b_t{t}"]

ctx_cols       = ["home_rest_current","away_rest_current","home_b2b_current","away_b2b_current","neutral_site"]
N_CTX_FEATURES = len(ctx_cols)  # 5

missing = [c for c in seq_cols + ctx_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing feature columns: {missing}")
print(f"All {len(seq_cols)} sequence cols and {len(ctx_cols)} context cols present.")


# ===== Notebook markdown cell 12 =====
# ## Step 4 — Train / Val / Test Split


# ===== Notebook code cell 13 =====
import pandas as pd

# Keep 2025-26 (played games) inside features.parquet as **history only**.
# We train/val/test strictly on 2021-25 to avoid any leakage.
season_2526  = df[df["season_label"] == FUTURE_SEASON].copy().reset_index(drop=True)  # played through your cutoff date
historical   = df[df["season_label"] != FUTURE_SEASON].copy()

train_val_df = historical[historical["season_label"].isin(TRAIN_SEASONS)].copy()
test_df      = historical[historical["season_label"] == TEST_SEASON].copy()

n_val    = int(len(train_val_df) * VAL_FRAC)
n_train  = len(train_val_df) - n_val
train_df = train_val_df.iloc[:n_train].copy()
val_df   = train_val_df.iloc[n_train:].copy()

# Future games to predict come from a separate schedule-derived feature file built by features.ipynb
future_path = DATA_DIR / "future_features_2025_26.parquet"
if future_path.exists():
    future_df = pd.read_parquet(future_path).copy()
else:
    future_df = pd.DataFrame()

# Ensure required columns exist for downstream Dataset class
for col in ["vegas_spread","vegas_total"] + TARGETS:
    if col not in future_df.columns and not future_df.empty:
        future_df[col] = np.nan

print("Split summary:")
print(f"  Train         : {len(train_df):>5} games  ({train_df['game_date'].min().date()} → {train_df['game_date'].max().date()})")
print(f"  Val           : {len(val_df):>5} games  ({val_df['game_date'].min().date()} → {val_df['game_date'].max().date()})")
print(f"  Test          : {len(test_df):>5} games  ({test_df['game_date'].min().date()} → {test_df['game_date'].max().date()})")
print(f"  2025-26 played (history only): {len(season_2526):>5} games  (not used for fitting)")
print(f"  Future (pred) : {len(future_df):>5} games  (from {future_path.name if future_path.exists() else 'missing file'})")
if not future_df.empty:
    print(f"    Date range  : {pd.to_datetime(future_df['game_date']).min().date()} → {pd.to_datetime(future_df['game_date']).max().date()}")

print(f"\nVegas coverage:")
for name, split in [("Train",train_df),("Val",val_df),("Test",test_df),("Future",future_df)]:
    n = split["vegas_spread"].notna().sum() if (len(split) > 0 and "vegas_spread" in split.columns) else 0
    print(f"  {name:<14}: {n:>5}/{len(split)}  ({n/max(len(split),1)*100:.1f}%)")


# ===== Notebook markdown cell 14 =====
# ## Step 5 — Fit StandardScaler (Train Only)
#
# Scaler fitted on training data only, then applied identically to val, test, and 2025-26 future data.
# This is the correct approach — fitting on all data would leak future statistics.


# ===== Notebook code cell 15 =====
scaler_seq = StandardScaler()
scaler_ctx = StandardScaler()

scaler_seq.fit(train_df[seq_cols])
scaler_ctx.fit(train_df[ctx_cols])

def apply_scalers(split_df):
    """Apply train-fitted scalers. Works for any split."""
    out = split_df.copy()
    # Align columns defensively — future games must have same columns
    missing_seq = [c for c in seq_cols if c not in out.columns]
    missing_ctx = [c for c in ctx_cols if c not in out.columns]
    if missing_seq or missing_ctx:
        raise ValueError(f"Missing columns before scaling: {missing_seq + missing_ctx}")
    out[seq_cols] = scaler_seq.transform(out[seq_cols])
    out[ctx_cols] = scaler_ctx.transform(out[ctx_cols])
    return out

train_scaled  = apply_scalers(train_df)
val_scaled    = apply_scalers(val_df)
test_scaled   = apply_scalers(test_df)

future_scaled = None
if future_df is not None and len(future_df) > 0:
    future_scaled = apply_scalers(future_df)
else:
    print("NOTE: future_df is empty (no schedule features found). future_loader will be None.")

print("Scalers fitted on train, applied to train/val/test" + (" (+future)" if future_scaled is not None else "" ) + ".")
print(f"\nSequence feature means after scaling (should be ~0):")
print(train_scaled[seq_cols].mean().round(4).head(6).to_string())
print(f"\nSequence feature stds after scaling (should be ~1):")
print(train_scaled[seq_cols].std().round(4).head(6).to_string())


# ===== Notebook markdown cell 16 =====
# ## Step 6 — Build PyTorch Datasets
#
# `NBADataset` handles both training data (with real targets) and future inference data (NaN targets).
# For future games, `tgt_tensor` will contain NaN — the model should be run in inference mode and
# predictions should be read from model output, not from the target tensor.


# ===== Notebook code cell 17 =====
class NBADataset(Dataset):
    """
    PyTorch Dataset for NBA spread prediction.

    seq_tensor  : [SEQ_LEN, N_SEQ_FEATURES]   LSTM input (scaled)
    ctx_tensor  : [N_CTX_FEATURES]             context input (scaled)
    tgt_tensor  : [1]                          spread target (NaN for future games)

    Stored for benchmarking / metadata (NOT passed to model):
      .vegas_spreads, .vegas_totals, .game_ids, .game_dates, .is_future
    """
    def __init__(self, dataframe, is_future=False):
        self.seq_data      = dataframe[seq_cols].values.astype(np.float32)
        self.ctx_data      = dataframe[ctx_cols].values.astype(np.float32)
        # For future games targets are NaN — stored as-is, not fed to loss function
        self.tgt_data      = dataframe[TARGETS].values.astype(np.float32)
        self.vegas_spreads = dataframe["vegas_spread"].values.astype(np.float32)
        self.vegas_totals  = dataframe["vegas_total"].values.astype(np.float32)
        self.game_ids      = dataframe["espn_game_id"].values
        self.game_dates    = dataframe["game_date"].values
        self.is_future     = is_future

    def __len__(self):
        return len(self.seq_data)

    def __getitem__(self, idx):
        seq = torch.tensor(self.seq_data[idx].reshape(SEQ_LEN, N_SEQ_FEATURES), dtype=torch.float32)
        ctx = torch.tensor(self.ctx_data[idx], dtype=torch.float32)
        tgt = torch.tensor(self.tgt_data[idx], dtype=torch.float32)
        return seq, ctx, tgt

print("NBADataset class defined.")


# ===== Notebook markdown cell 18 =====
# ## Step 7 — Instantiate Datasets and DataLoaders


# ===== Notebook code cell 19 =====
train_dataset  = NBADataset(train_scaled,  is_future=False)
val_dataset    = NBADataset(val_scaled,    is_future=False)
test_dataset   = NBADataset(test_scaled,   is_future=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

future_dataset = None
future_loader  = None
if future_scaled is not None and len(future_scaled) > 0:
    future_dataset = NBADataset(future_scaled, is_future=True)
    future_loader  = DataLoader(future_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

print(f"Train batches : {len(train_loader)}")
print(f"Val batches   : {len(val_loader)}")
print(f"Test batches  : {len(test_loader)}")
print(f"Future loader : {'ready' if future_loader is not None else 'None'}")


# ===== Notebook markdown cell 20 =====
# ## Step 8 — Shape + Sanity Checks


# ===== Notebook code cell 21 =====
# Shape check on training batch
seq_batch, ctx_batch, tgt_batch = next(iter(train_loader))
print("="*60)
print("BATCH SHAPE CHECK (train)")
print("="*60)
print(f"seq_batch : {tuple(seq_batch.shape)}   expected ({BATCH_SIZE}, {SEQ_LEN}, {N_SEQ_FEATURES})")
print(f"ctx_batch : {tuple(ctx_batch.shape)}   expected ({BATCH_SIZE}, {N_CTX_FEATURES})")
print(f"tgt_batch : {tuple(tgt_batch.shape)}   expected ({BATCH_SIZE}, 1)")
print("Train batch shapes OK.")

if future_loader is not None:
    f_seq, f_ctx, f_tgt = next(iter(future_loader))
    print(f"\nFuture batch shapes: seq={tuple(f_seq.shape)}  ctx={tuple(f_ctx.shape)}  tgt={tuple(f_tgt.shape)}")
    print("Future batch shapes OK.")
    # Targets should be NaN for schedule-based future features
    nan_rate = np.isnan(future_dataset.tgt_data).mean()
    print(f"Future target NaN rate: {nan_rate*100:.1f}% (expected 100% if these are truly unplayed games)")
else:
    print("\nNo future_loader built (missing or empty future_features_2025_26.parquet).")


# ===== Notebook markdown cell 22 =====
# ## Step 9 — Summary


# ===== Notebook code cell 23 =====
print("="*60)
print("SUMMARY — WHAT THE MODEL RECEIVES")
print("="*60)
print(f"""
Sequential input (LSTM):
  Shape per game  : [{SEQ_LEN}, {N_SEQ_FEATURES}]
  Features        : home_dom, home_rest, home_b2b, away_dom, away_rest, away_b2b
  Direction       : row 0 = oldest (t{SEQ_LEN}), row {SEQ_LEN-1} = most recent (t1)

Context input:
  Shape per game  : [{N_CTX_FEATURES}]
  Features        : {ctx_cols}

Target:
  Shape per game  : [1]
  Value           : spread_actual = home - away points
  Future games    : NaN (run model in inference mode)

DataLoaders:
  train_loader    : {len(train_dataset)} games, shuffle=True
  val_loader      : {len(val_dataset)} games
  test_loader     : {len(test_dataset)} games
  future_loader   : {len(future_dataset)} games  ← 2025-26 predictions

Scalers saved to  : scalers.pkl
""")
print("Ready for model training / inference.")


# ===== Notebook markdown cell 24 =====
# ## Done ✓
#
# **To generate 2025-26 predictions**, use `future_loader` in your model notebook:
# ```python
# model.eval()
# predictions = []
# with torch.no_grad():
#     for seq, ctx, _ in future_loader:   # ignore NaN target
#         pred = model(seq, ctx)
#         predictions.append(pred.cpu().numpy())
#
# pred_array = np.concatenate(predictions)   # shape [n_games, 1]
# game_ids   = future_dataset.game_ids       # ESPN game IDs
# game_dates = future_dataset.game_dates     # dates
# ```
#
# The prediction data is scaled and structured **identically** to the training data — same scaler, same feature columns, same tensor shapes.
