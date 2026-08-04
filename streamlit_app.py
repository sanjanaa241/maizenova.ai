# =====================================================================
# streamlit_app.py — Updated for Real Dryad Dataset + XGBoost
# Run: python -m streamlit run streamlit_app.py
# =====================================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import io
import json
import matplotlib.pyplot as plt

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ── PAGE CONFIG ───────────────────────────────────────────────────
st.set_page_config(
    page_title="🌽 AI Crop Predictor — Real Genomic Data",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
    .stApp { background: linear-gradient(160deg, #f0faf0 0%, #e8f5e9 50%, #f9fbe7 100%); }
    #MainMenu, footer, header { visibility: hidden; }
    .hero {
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 50%, #388e3c 100%);
        border-radius: 20px; padding: 40px 48px; margin-bottom: 32px;
        color: white; position: relative; overflow: hidden;
    }
    .hero::before {
        content: '🌽'; position: absolute; right: 40px; top: 50%;
        transform: translateY(-50%); font-size: 6rem; opacity: 0.15;
    }
    .hero h1 { font-size: 2.2rem; font-weight: 800; margin: 0 0 8px 0; color: white !important; }
    .hero p  { font-size: 0.95rem; opacity: 0.85; margin: 0; color: white !important; }
    .section-card {
        background: white; border-radius: 16px; padding: 28px;
        margin-bottom: 20px; box-shadow: 0 2px 16px rgba(0,0,0,0.07);
        border: 1px solid #e8f5e9;
    }
    .section-title    { font-size: 1.1rem; font-weight: 700; color: #1b5e20; margin-bottom: 6px; }
    .section-subtitle { font-size: 0.82rem; color: #888; margin-bottom: 18px; }
    .metric-row { display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }
    .metric-card {
        flex: 1; min-width: 140px;
        background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
        border-radius: 12px; padding: 16px 20px;
        border-left: 4px solid #2e7d32; text-align: center;
    }
    .metric-value { font-size: 1.8rem; font-weight: 800; color: #1b5e20; }
    .metric-label { font-size: 0.75rem; color: #666; margin-top: 2px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
    .info-box    { background: #e3f2fd; border-left: 4px solid #1565c0; border-radius: 8px; padding: 12px 16px; font-size: 0.83rem; color: #0d47a1; margin: 12px 0; }
    .warn-box    { background: #fff8e1; border-left: 4px solid #f9a825; border-radius: 8px; padding: 12px 16px; font-size: 0.83rem; color: #e65100; margin: 12px 0; }
    .success-box { background: #e8f5e9; border-left: 4px solid #2e7d32; border-radius: 8px; padding: 12px 16px; font-size: 0.83rem; color: #1b5e20; margin: 12px 0; }
    .stButton > button {
        background: linear-gradient(135deg, #2e7d32, #1b5e20) !important;
        color: white !important; font-weight: 700 !important; font-size: 1rem !important;
        padding: 14px 32px !important; border-radius: 12px !important;
        border: none !important; width: 100% !important;
    }
    .stButton > button:hover { transform: translateY(-1px) !important; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1b5e20, #2e7d32) !important; }
    [data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)

# ── CONSTANTS ─────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
DATA_DIR   = os.path.join(BASE_DIR, 'data')
FEAT_PATH  = os.path.join(DATA_DIR, 'feature_names.txt')
META_PATH  = os.path.join(MODEL_DIR, 'model_meta.json')
MODEL_PATH = os.path.join(MODEL_DIR, 'xgboost_model.json')
PKL_PATH   = os.path.join(MODEL_DIR, 'trained_model.pkl')

# ── SESSION STATE ─────────────────────────────────────────────────
if 'df_result' not in st.session_state: st.session_state.df_result = None
if 'X_result'  not in st.session_state: st.session_state.X_result  = None
if 'sv_result' not in st.session_state: st.session_state.sv_result = None
if 'predicted' not in st.session_state: st.session_state.predicted = False
if 'feat_names' not in st.session_state: st.session_state.feat_names = None

# ── LOAD MODEL ────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_features():
    # Load feature names
    if not os.path.exists(FEAT_PATH):
        return None, None, None, "Feature names file not found! Run merge_and_preprocess.py first."
    with open(FEAT_PATH, 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]

    # Load metadata
    meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH, 'r') as f:
            meta = json.load(f)

    # Load XGBoost model
    if XGB_AVAILABLE and os.path.exists(MODEL_PATH):
        model = xgb.XGBRegressor()
        model.load_model(MODEL_PATH)
        return model, feature_names, meta, None

    # Fallback to pickle
    if os.path.exists(PKL_PATH):
        model = joblib.load(PKL_PATH)
        return model, feature_names, meta, None

    return None, feature_names, meta, "Model not found! Run train_xgboost.py first."

@st.cache_resource
def load_explainer(_model, _feature_names):
    if not SHAP_AVAILABLE or _model is None:
        return None
    try:
        merged_path = os.path.join(DATA_DIR, 'merged_dataset.csv')
        if os.path.exists(merged_path):
            bg = pd.read_csv(merged_path)[_feature_names].sample(
                min(100, len(pd.read_csv(merged_path))), random_state=42
            )
            return shap.TreeExplainer(_model, bg)
        return shap.TreeExplainer(_model)
    except Exception:
        return None

def make_shap_bar(sv, feature_names, top_n=15):
    mean_shap = np.abs(sv.values).mean(axis=0)
    feat_df   = pd.Series(mean_shap, index=feature_names).nlargest(top_n).sort_values()
    fig, ax   = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor('#fafafa')
    ax.set_facecolor('#fafafa')
    colors = ['#1b5e20' if i >= len(feat_df)-3 else '#43a047' for i in range(len(feat_df))]
    bars   = ax.barh(feat_df.index, feat_df.values, color=colors, height=0.55, edgecolor='white')
    for bar, val in zip(bars, feat_df.values):
        ax.text(val + 0.0001, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', ha='left', fontsize=8, fontweight='600', color='#333')
    ax.set_xlabel('Mean |SHAP Value|', fontsize=9, color='#555')
    ax.set_title(f'Top {top_n} Most Important SNP Markers (SHAP)', fontsize=11,
                 fontweight='800', color='#1b5e20')
    ax.spines[['top','right','left']].set_visible(False)
    plt.tight_layout()
    return fig

def make_individual_shap(shap_vals, feature_names, sample_id, top_n=10):
    pairs  = sorted(zip(feature_names, shap_vals), key=lambda x: abs(x[1]), reverse=True)[:top_n]
    pairs  = sorted(pairs, key=lambda x: x[1])
    labels = [p[0] for p in pairs]
    values = [p[1] for p in pairs]
    colors = ['#ef5350' if v < 0 else '#43a047' for v in values]
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('white')
    ax.barh(labels, values, color=colors, height=0.5, edgecolor='white')
    for i, (label, val) in enumerate(zip(labels, values)):
        x_pos = val + (0.0001 if val >= 0 else -0.0001)
        ha    = 'left' if val >= 0 else 'right'
        ax.text(x_pos, i, f'{val:+.4f}', va='center', ha=ha,
                fontsize=8, fontweight='600',
                color='#2e7d32' if val >= 0 else '#c62828')
    ax.axvline(0, color='#999', linewidth=1, linestyle='--')
    ax.set_xlabel('SHAP Value (impact on yield)', fontsize=8.5, color='#666')
    ax.set_title(f'Top {top_n} SNP Contributions — {sample_id}',
                 fontsize=10, fontweight='700', color='#1b5e20')
    ax.spines[['top','right','left']].set_visible(False)
    plt.tight_layout()
    return fig

# ── SIDEBAR ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌽 AI Crop Predictor")
    st.markdown("---")
    st.markdown("### 📖 How It Works")
    st.markdown("""
1. Upload **Geno_data CSV** from your lab
2. System maps GIDs to SNP features
3. **XGBoost** predicts yield instantly
4. **SHAP** explains which markers matter
    """)
    st.markdown("---")
    st.markdown("### 📋 CSV Format")
    st.markdown("""
Your file must have:
- `GID` column (sample IDs)
- SNP marker columns (0/1 values)
    """)
    st.markdown("---")
    st.markdown("### 🧬 SNP Encoding")
    st.markdown("""
| Value | Meaning |
|-------|---------|
| 0 | Homozygous ref |
| 1 | Heterozygous |
    """)

# ── MAIN PAGE ─────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🌽 AI Crop Predictor</h1>
    <p>Real Genomic Data · XGBoost Model · SHAP Explainability · Dryad Dataset</p>
</div>
""", unsafe_allow_html=True)

# Load model
model, feature_names, meta, error = load_model_and_features()

if error:
    st.error(f"⚠️ {error}")
    st.stop()

st.session_state.feat_names = feature_names
model_type = meta.get('model_type', 'XGBoost') if meta else 'XGBoost'

# Model metrics banner
if meta:
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-value">✅ Ready</div>
            <div class="metric-label">Model Status</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{meta.get('test_r2', 'N/A')}</div>
            <div class="metric-label">Test R² Score</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{meta.get('test_rmse', 'N/A')}</div>
            <div class="metric-label">RMSE (t/ha)</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{meta.get('n_features', len(feature_names))}</div>
            <div class="metric-label">SNP Markers</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{meta.get('n_samples_train', 'N/A')}</div>
            <div class="metric-label">Training Samples</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── STEP 1 — UPLOAD ───────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📂 Step 1 — Upload Genomic Data (Geno_data CSV)</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Upload your Geno_data CSV file. Must contain GID column and SNP marker columns with 0/1 values.</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose Geno_data CSV file", type=["csv"],
    help="Must have GID column and SNP marker columns"
)
if uploaded_file:
    st.markdown('<div class="success-box">✅ File uploaded! Set climate conditions below and click Predict.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="info-box">💡 Upload your Geno_data CSV file from the Dryad dataset.</div>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── STEP 2 — CLIMATE CONDITIONS ───────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🌦️ Step 2 — Set Climate Conditions</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">These climate values will be recorded alongside your genomic predictions.</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    temperature = st.slider("🌡️ Temperature (°C)", min_value=15.0, max_value=45.0, value=28.0, step=0.5)
    st.caption(f"Selected: **{temperature}°C**")
with col2:
    rainfall = st.slider("🌧️ Rainfall (mm)", min_value=200, max_value=900, value=500, step=10)
    st.caption(f"Selected: **{rainfall} mm**")

st.markdown(f"""
<div class="metric-row">
    <div class="metric-card"><div class="metric-value">{temperature}°C</div><div class="metric-label">Temperature</div></div>
    <div class="metric-card"><div class="metric-value">{rainfall}mm</div><div class="metric-label">Rainfall</div></div>
    <div class="metric-card"><div class="metric-value">{'🔴 High' if temperature > 32 else '🟡 Moderate' if temperature > 28 else '🟢 Optimal'}</div><div class="metric-label">Heat Stress</div></div>
    <div class="metric-card"><div class="metric-value">{'🟢 Good' if rainfall > 500 else '🟡 Low' if rainfall > 350 else '🔴 Dry'}</div><div class="metric-label">Water Availability</div></div>
</div>
""", unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── STEP 3 — PREDICT ──────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🔍 Step 3 — Predict Yield</div>', unsafe_allow_html=True)
predict_clicked = st.button("🌽 Predict Yield for All Samples", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if predict_clicked:
    if uploaded_file is None:
        st.error("⚠️ Please upload a CSV file first!")
    else:
        with st.spinner("🔄 Processing genomic data and predicting yields..."):
            try:
                uploaded_file.seek(0)
                df = pd.read_csv(io.StringIO(uploaded_file.read().decode("utf-8")))

                # Standardize GID column
                df.rename(columns={df.columns[0]: 'GID'}, inplace=True)

                # Check which features are available
                available = [f for f in feature_names if f in df.columns]
                missing   = [f for f in feature_names if f not in df.columns]

                if len(available) == 0:
                    st.error("❌ No matching SNP marker columns found! Make sure you upload Geno_data CSV.")
                    st.stop()

                if len(missing) > 0:
                    st.warning(f"⚠️ {len(missing)} features missing — filling with 0. {len(available)} features matched.")
                    for col in missing:
                        df[col] = 0

                X = df[feature_names].fillna(0).values
                predictions = model.predict(X)
                df['Predicted_Yield'] = predictions.round(4)

                st.session_state.df_result = df.copy()
                st.session_state.X_result  = pd.DataFrame(X, columns=feature_names)
                st.session_state.predicted = True

                # SHAP values
                if SHAP_AVAILABLE:
                    explainer = load_explainer(model, feature_names)
                    if explainer:
                        X_df = pd.DataFrame(X, columns=feature_names)
                        st.session_state.sv_result = explainer(X_df)

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.exception(e)

# ── RESULTS ───────────────────────────────────────────────────────
if st.session_state.predicted and st.session_state.df_result is not None:
    df = st.session_state.df_result
    X  = st.session_state.X_result
    sv = st.session_state.sv_result

    # ── STEP 3: RESULTS TABLE ─────────────────────────────────────
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📊 Step 3 — Prediction Results</div>', unsafe_allow_html=True)

    avg_yield = df['Predicted_Yield'].mean()
    max_yield = df['Predicted_Yield'].max()
    min_yield = df['Predicted_Yield'].min()
    best_gid  = df.loc[df['Predicted_Yield'].idxmax(), 'GID']

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card"><div class="metric-value">{avg_yield:.4f}</div><div class="metric-label">Avg Yield (t/ha)</div></div>
        <div class="metric-card"><div class="metric-value" style="color:#1b5e20">{max_yield:.4f}</div><div class="metric-label">Best Yield (t/ha)</div></div>
        <div class="metric-card"><div class="metric-value" style="color:#c62828">{min_yield:.4f}</div><div class="metric-label">Lowest Yield (t/ha)</div></div>
        <div class="metric-card"><div class="metric-value" style="font-size:1rem">{best_gid}</div><div class="metric-label">Best GID</div></div>
        <div class="metric-card"><div class="metric-value">{len(df)}</div><div class="metric-label">Samples Predicted</div></div>
    </div>
    """, unsafe_allow_html=True)

    df['Temperature'] = temperature
    df['Rainfall'] = rainfall
    display_df = df[['GID', 'Temperature', 'Rainfall', 'Predicted_Yield']].copy()
    display_df.columns = ['GID', 'Temperature (°C)', 'Rainfall (mm)', 'Yield (t/ha)']
    st.dataframe(
        display_df.style.background_gradient(subset=['Yield (t/ha)'], cmap='Greens')
                        .format({'Yield (t/ha)': '{:.4f}'}),
        use_container_width=True,
        height=min(400, 60 + len(df) * 38)
    )

    csv_out = display_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Results as CSV", data=csv_out,
                       file_name="yield_predictions.csv", mime="text/csv")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── STEP 4: SHAP ──────────────────────────────────────────────
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧠 Step 4 — SHAP Feature Explanation</div>', unsafe_allow_html=True)

    if not SHAP_AVAILABLE:
        st.warning("⚠️ Install SHAP: pip install shap")
    elif sv is None:
        st.warning("SHAP values could not be computed.")
    else:
        tab1, tab2 = st.tabs(["📊 Overall Marker Importance", "🔍 Per-Sample Analysis"])

        with tab1:
            st.markdown("**Top 15 most important SNP markers across all samples:**")
            fig = make_shap_bar(sv, feature_names)
            st.pyplot(fig, use_container_width=True)
            plt.close()

            # Top marker
            mean_shap  = np.abs(sv.values).mean(axis=0)
            top_idx    = np.argmax(mean_shap)
            top_marker = feature_names[top_idx]
            top_val    = mean_shap[top_idx]

            top5 = pd.Series(mean_shap, index=feature_names).nlargest(5)
            ranking = '  ›  '.join([f"<strong>{f}</strong> ({v:.4f})" for f,v in top5.items()])

            st.markdown(f"""
            <div class="success-box">
            🏆 <strong>Most Influential SNP Marker: {top_marker}</strong><br>
            Mean |SHAP| = <strong>{top_val:.4f}</strong><br><br>
            📊 <strong>Top 5 Marker Ranking:</strong><br>{ranking}
            </div>
            """, unsafe_allow_html=True)

        with tab2:
            st.markdown("**Select a sample to see its individual SNP contributions:**")
            gid_list = df['GID'].astype(str).tolist()
            selected = st.selectbox("Choose GID", gid_list, key="shap_sample")
            idx      = gid_list.index(selected)

            shap_vals = sv.values[idx]
            fig_ind   = make_individual_shap(shap_vals, feature_names, selected)
            st.pyplot(fig_ind, use_container_width=True)
            plt.close()

            # Top 10 breakdown table
            top_pairs = sorted(zip(feature_names, shap_vals),
                               key=lambda x: abs(x[1]), reverse=True)[:10]
            breakdown = pd.DataFrame({
                'SNP Marker': [p[0] for p in top_pairs],
                'SHAP Value': [f"{'+' if p[1]>0 else ''}{p[1]:.4f}" for p in top_pairs],
                'Effect':     ['▲ Increases yield' if p[1]>0.0001
                               else '▼ Decreases yield' if p[1]<-0.0001
                               else '≈ Neutral' for p in top_pairs]
            })
            st.dataframe(breakdown, use_container_width=True, hide_index=True)

            best_marker = max(zip(feature_names, shap_vals), key=lambda x: x[1])
            if best_marker[1] > 0:
                st.markdown(f"""
                <div class="success-box">
                ⭐ <strong>Best SNP Marker for {selected}: {best_marker[0]}</strong><br>
                This marker increases yield by <strong>+{best_marker[1]:.4f} t/ha</strong>
                </div>
                """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

else:
    if not st.session_state.predicted:
        st.markdown("""
        <div class="info-box">
        👆 Upload your <strong>Geno_data CSV</strong> and click <strong>Predict Yield</strong> to see results.
        </div>
        """, unsafe_allow_html=True)
