# =====================================================================
# train_xgboost.py
# Step 2 — Train XGBoost model on real Dryad maize dataset
# Run: python src/train_xgboost.py
# =====================================================================

import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import matplotlib.pyplot as plt

print("=" * 60)
print("   STEP 2 — TRAIN XGBOOST MODEL")
print("=" * 60)

# ── PATHS ─────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, 'data')
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

MERGED_PATH = os.path.join(DATA_DIR, 'merged_dataset.csv')
FEAT_PATH   = os.path.join(DATA_DIR, 'feature_names.txt')
MODEL_PATH  = os.path.join(MODEL_DIR, 'xgboost_model.json')
PKL_PATH    = os.path.join(MODEL_DIR, 'trained_model.pkl')
META_PATH   = os.path.join(MODEL_DIR, 'model_meta.json')

# ── LOAD DATA ─────────────────────────────────────────────────────
print("\n[INFO] Loading merged dataset...")
df = pd.read_csv(MERGED_PATH)
print(f"       Shape  : {df.shape}")
print(f"       Target : Yield column")

# Load feature names
with open(FEAT_PATH, 'r') as f:
    feature_names = [line.strip() for line in f.readlines()]

print(f"       Features : {len(feature_names)} SNP markers")

# ── PREPARE X AND Y ───────────────────────────────────────────────
X = df[feature_names].values
y = df['Yield'].values

print(f"\n[INFO] X shape : {X.shape}")
print(f"[INFO] y shape : {y.shape}")
print(f"[INFO] y range : {y.min():.4f} — {y.max():.4f}")

# ── TRAIN TEST SPLIT ──────────────────────────────────────────────
print("\n[INFO] Splitting data → 80% train / 20% test...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"       Train samples : {len(X_train)}")
print(f"       Test  samples : {len(X_test)}")

# ── XGBOOST MODEL ─────────────────────────────────────────────────
print("\n[INFO] Building XGBoost model...")

model = xgb.XGBRegressor(
    n_estimators      = 300,    # Number of trees
    learning_rate     = 0.05,   # Step size shrinkage
    max_depth         = 6,      # Maximum tree depth
    min_child_weight  = 3,      # Minimum samples per leaf
    subsample         = 0.8,    # Row sampling per tree
    colsample_bytree  = 0.8,    # Column sampling per tree
    gamma             = 0.1,    # Minimum loss reduction
    reg_alpha         = 0.1,    # L1 regularization
    reg_lambda        = 1.0,    # L2 regularization
    random_state      = 42,
    eval_metric       = 'rmse',
    early_stopping_rounds = 20,
    verbosity         = 0
)

# ── TRAIN WITH EARLY STOPPING ─────────────────────────────────────
print("[INFO] Training XGBoost model...")
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)
print(f"[INFO] Best iteration : {model.best_iteration}")

# ── EVALUATE ──────────────────────────────────────────────────────
y_pred_train = model.predict(X_train)
y_pred_test  = model.predict(X_test)

r2_train  = r2_score(y_train, y_pred_train)
r2_test   = r2_score(y_test,  y_pred_test)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test  = np.sqrt(mean_squared_error(y_test,  y_pred_test))

print("\n" + "=" * 50)
print("   MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"   Train R²   : {r2_train:.4f}  ({r2_train*100:.2f}%)")
print(f"   Test  R²   : {r2_test:.4f}  ({r2_test*100:.2f}%)")
print(f"   Train RMSE : {rmse_train:.4f}")
print(f"   Test  RMSE : {rmse_test:.4f}")
print("=" * 50)

# Grade the model
if r2_test >= 0.90:
    grade = "⭐ EXCELLENT"
elif r2_test >= 0.75:
    grade = "✅ GOOD"
elif r2_test >= 0.50:
    grade = "⚠️ AVERAGE"
else:
    grade = "❌ NEEDS IMPROVEMENT"
print(f"   Model Grade : {grade}")
print("=" * 50)

# ── CROSS VALIDATION ──────────────────────────────────────────────
print("\n[INFO] Running 5-Fold Cross Validation...")
cv_model = xgb.XGBRegressor(
    n_estimators     = model.best_iteration,
    learning_rate    = 0.05,
    max_depth        = 6,
    min_child_weight = 3,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    gamma            = 0.1,
    reg_alpha        = 0.1,
    reg_lambda       = 1.0,
    random_state     = 42,
    verbosity        = 0
)
cv_scores = cross_val_score(cv_model, X, y, cv=5, scoring='r2')
print(f"       CV R² scores : {[round(s,4) for s in cv_scores]}")
print(f"       Mean CV R²   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── FEATURE IMPORTANCE ────────────────────────────────────────────
print("\n[INFO] Calculating feature importance...")
importance   = model.feature_importances_
feat_imp_df  = pd.DataFrame({
    'Feature':    feature_names,
    'Importance': importance
}).sort_values('Importance', ascending=False)

print(f"\n   Top 10 Most Important SNP Markers:")
print(f"   {'Rank':<6} {'Marker':<20} {'Importance':<12}")
print(f"   {'-'*40}")
for i, row in feat_imp_df.head(10).iterrows():
    rank = feat_imp_df.index.get_loc(i) + 1
    print(f"   {rank:<6} {row['Feature']:<20} {row['Importance']:.6f}")

# Save feature importance chart
fig, ax = plt.subplots(figsize=(10, 6))
top15 = feat_imp_df.head(15)
colors = ['#1b5e20' if i == 0 else '#43a047' if i < 3 else '#81c784'
          for i in range(len(top15))]
ax.barh(top15['Feature'][::-1], top15['Importance'][::-1],
        color=colors[::-1], height=0.6)
ax.set_xlabel('Feature Importance Score', fontsize=10)
ax.set_title('Top 15 Most Important SNP Markers\n(XGBoost Feature Importance)',
             fontsize=12, fontweight='bold', color='#1b5e20')
ax.spines[['top','right','left']].set_visible(False)
plt.tight_layout()
chart_path = os.path.join(MODEL_DIR, 'feature_importance.png')
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n[INFO] Feature importance chart saved → {chart_path}")

# ── SAVE MODEL ────────────────────────────────────────────────────
print("\n[INFO] Saving XGBoost model...")
model.save_model(MODEL_PATH)
joblib.dump(model, PKL_PATH)
print(f"       XGBoost JSON → {MODEL_PATH}")
print(f"       Pickle file  → {PKL_PATH}")

# Save metadata
meta = {
    'model_type'      : 'XGBoost Regressor',
    'n_features'      : len(feature_names),
    'feature_names'   : feature_names,
    'best_iteration'  : int(model.best_iteration),
    'train_r2'        : round(r2_train, 4),
    'test_r2'         : round(r2_test, 4),
    'train_rmse'      : round(rmse_train, 4),
    'test_rmse'       : round(rmse_test, 4),
    'cv_mean_r2'      : round(cv_scores.mean(), 4),
    'cv_std_r2'       : round(cv_scores.std(), 4),
    'top_markers'     : feat_imp_df.head(10)['Feature'].tolist(),
    'target'          : 'GY_Optimum (Grain Yield)',
    'dataset'         : 'Dryad Real Maize Dataset',
    'n_samples_train' : len(X_train),
    'n_samples_test'  : len(X_test),
}
with open(META_PATH, 'w') as f:
    json.dump(meta, f, indent=2)
print(f"       Metadata     → {META_PATH}")

print("\n" + "=" * 60)
print("   ✅ XGBOOST TRAINING COMPLETE!")
print(f"   Test R² Score : {r2_test:.4f} ({r2_test*100:.2f}% accurate)")
print(f"   Test RMSE     : {rmse_test:.4f} t/ha")
print("   Next step: python -m streamlit run streamlit_app.py")
print("=" * 60)
