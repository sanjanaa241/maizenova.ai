# =====================================================================
# merge_and_preprocess.py
# Step 1 — Merge Geno_data + Pheno_data and preprocess for XGBoost
# Run: python src/merge_and_preprocess.py
# =====================================================================

import pandas as pd
import numpy as np
import os

print("=" * 60)
print("   STEP 1 — MERGE & PREPROCESS REAL DRYAD DATASET")
print("=" * 60)

# ── PATHS ─────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, 'data')
GENO_PATH  = os.path.join(DATA_DIR, 'geno_data.csv')
PHENO_PATH = os.path.join(DATA_DIR, 'pheno_data.csv')
OUT_PATH   = os.path.join(DATA_DIR, 'merged_dataset.csv')
FEAT_PATH  = os.path.join(DATA_DIR, 'feature_names.txt')

# ── LOAD DATA ─────────────────────────────────────────────────────
print("\n[INFO] Loading Geno_data...")
geno  = pd.read_csv(GENO_PATH)
print(f"       Geno  shape : {geno.shape}")
print(f"       Columns (first 5): {list(geno.columns[:5])}")

print("\n[INFO] Loading Pheno_data...")
pheno = pd.read_csv(PHENO_PATH)
print(f"       Pheno shape : {pheno.shape}")
print(f"       Columns     : {list(pheno.columns)}")

# ── STANDARDIZE GID COLUMN ────────────────────────────────────────
# Make sure GID column name matches in both files
geno.rename(columns={geno.columns[0]: 'GID'}, inplace=True)
pheno.rename(columns={pheno.columns[0]: 'GID'}, inplace=True)

print(f"\n[INFO] Unique GIDs in Geno  : {geno['GID'].nunique()}")
print(f"[INFO] Unique GIDs in Pheno : {pheno['GID'].nunique()}")

# ── MERGE ON GID ──────────────────────────────────────────────────
print("\n[INFO] Merging datasets on GID...")
merged = pd.merge(pheno, geno, on='GID', how='inner')
print(f"[INFO] Merged shape : {merged.shape}")
print(f"[INFO] Rows matched : {len(merged)}")

# ── SELECT TARGET VARIABLE ────────────────────────────────────────
# Target = GY_Optimum (Grain Yield under optimal conditions)
TARGET = 'GY_Optimum'

if TARGET not in merged.columns:
    # Try alternative column names
    yield_cols = [c for c in merged.columns if 'GY' in c or 'Yield' in c or 'yield' in c]
    print(f"\n[WARN] '{TARGET}' not found. Available yield columns: {yield_cols}")
    TARGET = yield_cols[0]
    print(f"[INFO] Using '{TARGET}' as target variable")

print(f"\n[INFO] Target variable : {TARGET}")
print(f"[INFO] Target stats    : min={merged[TARGET].min():.2f}, "
      f"max={merged[TARGET].max():.2f}, mean={merged[TARGET].mean():.2f}")

# ── DROP NON-FEATURE COLUMNS ──────────────────────────────────────
# Keep only SNP markers as features
drop_cols = ['GID', 'Year',
             'GY_Optimum', 'GY_Optimal', 'GY_Drought',
             'PH_Optimum', 'PH_Optimal', 'PH_Drought',
             'AD_Optimum', 'AD_Optimal', 'AD_Drought']
drop_cols = [c for c in drop_cols if c in merged.columns]

feature_cols = [c for c in merged.columns if c not in drop_cols]

print(f"\n[INFO] Total SNP marker features : {len(feature_cols)}")
print(f"[INFO] Sample feature names      : {feature_cols[:5]}")

# ── HANDLE MISSING VALUES ─────────────────────────────────────────
print("\n[INFO] Checking missing values...")
missing_before = merged[feature_cols].isnull().sum().sum()
print(f"       Missing values in features : {missing_before}")

# Fill missing SNP values with most frequent value (mode)
for col in feature_cols:
    if merged[col].isnull().sum() > 0:
        merged[col].fillna(merged[col].mode()[0], inplace=True)

# Drop rows where target is missing
merged.dropna(subset=[TARGET], inplace=True)
print(f"       Rows after cleaning        : {len(merged)}")

# ── SELECT TOP SNP FEATURES ───────────────────────────────────────
# If too many features, select top features by variance
# (removes SNPs with no variation = useless for prediction)
print("\n[INFO] Selecting informative SNP features...")
variances      = merged[feature_cols].var()
useful_features = variances[variances > 0].index.tolist()
print(f"       Features with variance > 0 : {len(useful_features)}")

# Limit to top 100 features for efficiency (can increase)
if len(useful_features) > 100:
    top_features = variances[useful_features].nlargest(100).index.tolist()
    print(f"       Selected top 100 features by variance")
else:
    top_features = useful_features
    print(f"       Using all {len(top_features)} informative features")

# ── CREATE FINAL DATASET ──────────────────────────────────────────
final_df = merged[top_features + [TARGET]].copy()
final_df.rename(columns={TARGET: 'Yield'}, inplace=True)

print(f"\n[INFO] Final dataset shape : {final_df.shape}")
print(f"[INFO] Yield statistics    :")
print(f"       Min  = {float(final_df['Yield'].min()):.4f}")
print(f"       Max  = {float(final_df['Yield'].max()):.4f}")
print(f"       Mean = {float(final_df['Yield'].mean()):.4f}")
print(f"       Std  = {float(final_df['Yield'].std()):.4f}")

# ── SAVE ──────────────────────────────────────────────────────────
final_df.to_csv(OUT_PATH, index=False)
print(f"\n[INFO] Merged dataset saved → {OUT_PATH}")

# Save feature names for use in app
with open(FEAT_PATH, 'w') as f:
    f.write('\n'.join(top_features))
print(f"[INFO] Feature names saved → {FEAT_PATH}")

print("\n" + "=" * 60)
print("   ✅ MERGE & PREPROCESS COMPLETE!")
print("   Next step: python src/train_xgboost.py")
print("=" * 60)
