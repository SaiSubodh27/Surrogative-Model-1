import streamlit as st
import sys
import math
import os
import json
import joblib
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings('ignore')

from pymatgen.core import Structure
from tempfile import NamedTemporaryFile

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / 'final_models' / 'pretrained_models'
FEATURE_COLUMNS_FILE = ROOT_DIR / 'configs' / 'temp_required_cols.json'

try:
    from matminer.featurizers.composition import ElementProperty
    from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
except ImportError:
    st.error('WARNING: matminer is missing. Please install matminer.')

# Setup Streamlit Page
st.set_page_config(page_title="Ionic Conductivity Predictor", layout="wide", page_icon="⚡")

# Cache the model loading to make the app fast
@st.cache_resource
def load_models():
    base_models = joblib.load(MODELS_DIR / 'v5_base_models.pkl')
    model_A = joblib.load(MODELS_DIR / 'v5_model2_A.pkl')
    meta_Ea = joblib.load(MODELS_DIR / 'v5_meta_model.pkl')
    mlp_models = joblib.load(MODELS_DIR / 'v5_mlp_models.pkl')
    qt_transformer = joblib.load(MODELS_DIR / 'v5_quantile_transformer.pkl')
    return base_models, model_A, meta_Ea, mlp_models, qt_transformer


@st.cache_data
def load_feature_columns():
    with open(FEATURE_COLUMNS_FILE, encoding='utf-8') as jsf:
        return json.load(jsf)

st.title("🔋 Ionic Conductivity Predictor Dashboard")
st.markdown("Upload a CIF file for single prediction or a CSV for batch prediction using the 434-feature schema.")

# Sidebar for controls
with st.sidebar:
    st.header("⚙️ Configuration")
    temperature_mode = st.radio("Select Temperature Mode:", ["Room Temperature (298.15 K)", "Custom Temperature"])
    
    if temperature_mode == "Room Temperature (298.15 K)":
        temp_k = 298.15
    else:
        temp_k = st.slider("Temperature (K)", min_value=100.0, max_value=1500.0, value=300.0, step=10.0)

    st.info("Single CIF upload supports one structure at a time. CSV upload supports either pre-extracted 434-feature rows or CIF references.")

feature_columns = load_feature_columns()

# File Uploaders
uploaded_cif = st.file_uploader("Upload CIF file", type=["cif"], key="single_cif")
uploaded_csv = st.file_uploader("Upload CSV file", type=["csv"], key="batch_csv")

def get_magpie_features(comp):
    feats = {}
    try:
        ep = ElementProperty.from_preset('magpie')
        for l, v in zip(ep.feature_labels(), ep.featurize(comp)):
            feats['magpie_' + l] = v
    except Exception as e:
        pass
    return feats

def resolve_cif_path(cif_path):
    path = Path(cif_path)
    if path.is_absolute():
        return path if path.exists() else None

    candidates = [
        ROOT_DIR / path,
        ROOT_DIR / 'cifs' / path.name,
        ROOT_DIR / 'cif_files' / path.name,
        Path(path.name),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def extract_features(cif_path):
    resolved_path = resolve_cif_path(cif_path)
    if resolved_path is None:
        raise FileNotFoundError(f'Could not locate CIF input: {cif_path}')
    st_mat = Structure.from_file(str(resolved_path))
    comp = st_mat.composition
    feats = {}

    feats['comp_li_fraction'] = comp.get_atomic_fraction('Li')
    feats['comp_n_elements'] = len(comp.elements)
    feats['comp_n_sites_ratio'] = comp.num_atoms / max(len(comp.elements), 1)
    feats.update(get_magpie_features(comp))
    
    feats['cif_lat_a'] = st_mat.lattice.a
    feats['cif_lat_b'] = st_mat.lattice.b
    feats['cif_lat_c'] = st_mat.lattice.c
    feats['cif_lat_alpha'] = st_mat.lattice.alpha
    feats['cif_lat_beta'] = st_mat.lattice.beta
    feats['cif_lat_gamma'] = st_mat.lattice.gamma
    feats['cif_lat_vol'] = st_mat.lattice.volume

    try:
        df_feat = DensityFeatures()
        for name, val in zip(df_feat.feature_labels(), df_feat.featurize(st_mat)):
            feats['cif_dens_' + name] = val
    except: pass
    
    try:
        gs = GlobalSymmetryFeatures()
        for name, val in zip(gs.feature_labels(), gs.featurize(st_mat)):
            feats['cif_sym_' + name] = val
    except: pass
    return st_mat, feats


def align_feature_frame(feats):
    df = pd.DataFrame([feats])
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0.0
    return df[feature_columns].astype(float)


def align_model_frame(df_source, expected_columns):
    df_aligned = pd.DataFrame(columns=expected_columns)
    for col in expected_columns:
        col_mod = col.replace(' ', '_')
        if col in df_source.columns:
            df_aligned[col] = df_source[col]
        elif col_mod in df_source.columns:
            df_aligned[col] = df_source[col_mod]
        else:
            df_aligned[col] = 0.0
    return df_aligned.astype(float)


def predict_from_features(feats, temp_k, base_models, model_A, meta_Ea, mlp_models, qt_transformer):
    df_source = align_feature_frame(feats)

    expected_cols_A = getattr(model_A, 'feature_name_', feature_columns)
    df_A = align_model_frame(df_source, expected_cols_A)
    pred_A = model_A.predict(df_A)[0]

    total_branches = len(base_models) + len(mlp_models)
    base_preds = np.zeros((1, total_branches))
    idx = 0

    for name, model in base_models.items():
        if hasattr(model, 'feature_names_in_'):
            expected = model.feature_names_in_
        elif hasattr(model, 'get_booster'):
            expected = model.get_booster().feature_names
        elif hasattr(model, 'feature_names_'):
            expected = model.feature_names_
        elif hasattr(model, 'feature_name_'):
            expected = model.feature_name_
        else:
            expected = list(df_source.columns)

        df_curr = align_model_frame(df_source, expected)
        base_preds[:, idx] = model.predict(df_curr)[0]
        idx += 1

    if hasattr(qt_transformer, 'feature_names_in_'):
        qt_expected = qt_transformer.feature_names_in_
    else:
        qt_expected = list(df_source.columns)

    df_qt = align_model_frame(df_source, qt_expected)
    X_qt = qt_transformer.transform(df_qt)

    for name, model in mlp_models.items():
        base_preds[:, idx] = model.predict(X_qt)[0]
        idx += 1

    log_pred = meta_Ea.predict(base_preds)[0]
    pred_Ea = np.clip(np.expm1(log_pred) / 10.0, 0.005, 5.0)

    k_B = 8.617e-5
    cond = (10 ** pred_A) * math.exp(-pred_Ea / (k_B * temp_k))

    return pred_A, pred_Ea, cond


def find_cif_for_row(row):
    path_columns = ['cif_path', 'cif_file', 'path', 'file_path']
    for col in path_columns:
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            candidate = Path(str(row[col]).strip())
            if candidate.exists():
                return candidate

    if 'material_id' in row.index and pd.notna(row['material_id']):
        material_id = str(row['material_id']).strip()
        for folder in ['cif_files', 'cifs']:
            candidate = ROOT_DIR / folder / f'{material_id}.cif'
            if candidate.exists():
                return candidate

    return None


def row_has_feature_schema(row):
    matches = sum(1 for col in feature_columns if col in row.index and pd.notna(row[col]))
    return matches >= 20


def batch_predict(csv_df, temp_k, input_mode, base_models, model_A, meta_Ea, mlp_models, qt_transformer):
    results = []
    progress = st.progress(0.0)
    status = st.empty()

    for i, (_, row) in enumerate(csv_df.iterrows(), start=1):
        status.write(f'Processing row {i}/{len(csv_df)}')
        try:
            if input_mode == 'Pre-extracted 434-feature table' and row_has_feature_schema(row):
                feats = {col: row[col] if col in row.index and pd.notna(row[col]) else 0.0 for col in feature_columns}
                pred_A, pred_Ea, cond = predict_from_features(feats, temp_k, base_models, model_A, meta_Ea, mlp_models, qt_transformer)
                result = row.to_dict()
                result.update({
                    'pred_log10_A': float(pred_A),
                    'pred_ea_eV': float(pred_Ea),
                    'pred_conductivity_S_cm': float(cond),
                    'prediction_status': 'success',
                })
            else:
                cif_path = find_cif_for_row(row)
                if cif_path is None:
                    raise ValueError('Could not resolve a CIF path from material_id or path columns')
                st_mat, feats = extract_features(str(cif_path))
                pred_A, pred_Ea, cond = predict_from_features(feats, temp_k, base_models, model_A, meta_Ea, mlp_models, qt_transformer)
                result = row.to_dict()
                result.update({
                    'resolved_cif_path': str(cif_path),
                    'formula': st_mat.composition.reduced_formula,
                    'space_group': st_mat.get_space_group_info()[0],
                    'pred_log10_A': float(pred_A),
                    'pred_ea_eV': float(pred_Ea),
                    'pred_conductivity_S_cm': float(cond),
                    'prediction_status': 'success',
                })
            results.append(result)
        except Exception as e:
            result = row.to_dict()
            result.update({
                'prediction_status': 'error',
                'error': str(e),
            })
            results.append(result)

        progress.progress(i / len(csv_df))

    progress.empty()
    status.empty()
    return pd.DataFrame(results)


base_models, model_A, meta_Ea, mlp_models, qt_transformer = load_models()

if uploaded_cif is not None:
    with st.spinner("Extracting structure features and predicting conductivity..."):
        with NamedTemporaryFile(delete=False, suffix=".cif") as tmp:
            tmp.write(uploaded_cif.getbuffer())
            tmp_path = tmp.name

        try:
            st_mat, feats = extract_features(tmp_path)
            formula = st_mat.composition.reduced_formula
            sg_num = st_mat.get_space_group_info()[1]
            sg_sym = st_mat.get_space_group_info()[0]

            st.subheader(f"🧪 Material Structure: `{formula}`")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Space Group", f"{sg_sym} ({sg_num})")
            with col2:
                st.metric("Volume (Å³)", f"{st_mat.lattice.volume:.2f}")
            with col3:
                st.metric("Density (g/cm³)", f"{st_mat.density:.2f}")

            pred_A, pred_Ea, cond = predict_from_features(feats, temp_k, base_models, model_A, meta_Ea, mlp_models, qt_transformer)

            st.divider()
            st.subheader(f"📈 Predictions at {temp_k} K")
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                st.metric("Ionic Conductivity (S/cm)", f"{cond:.4e}")
            with pcol2:
                st.metric("Activation Energy (Ea)", f"{pred_Ea:.4f} eV")

            st.subheader("🧩 Additional Material Properties")
            st.info("The 434-feature schema is padded from the extracted structure features so the prediction pipeline stays aligned with the trained models.")
            with st.expander("Show Structural Details"):
                st.write(f"**Lattice Parameters (a, b, c):** {st_mat.lattice.a:.2f}, {st_mat.lattice.b:.2f}, {st_mat.lattice.c:.2f} (Å)")
                st.write(f"**Lattice Angles (α, β, γ):** {st_mat.lattice.alpha:.2f}°, {st_mat.lattice.beta:.2f}°, {st_mat.lattice.gamma:.2f}°")
                st.write(f"**Number of sites:** {st_mat.num_sites}")

        except Exception as e:
            st.error(f"Error processing the CIF file: {e}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

st.divider()
st.subheader("Batch CSV Prediction")
csv_input_mode = st.radio(
    "CSV input type",
    ["Pre-extracted 434-feature table", "CSV with CIF references"],
    horizontal=True,
)

if uploaded_csv is not None:
    try:
        csv_df = pd.read_csv(uploaded_csv)
        st.write(f"Loaded {len(csv_df)} rows × {len(csv_df.columns)} columns")

        if st.button("Run CSV predictions", type="primary"):
            with st.spinner("Running batch predictions..."):
                results_df = batch_predict(csv_df, temp_k, csv_input_mode, base_models, model_A, meta_Ea, mlp_models, qt_transformer)
                st.dataframe(results_df, use_container_width=True)

                st.download_button(
                    label="Download predictions as CSV",
                    data=results_df.to_csv(index=False).encode('utf-8'),
                    file_name='ionic_conductivity_predictions.csv',
                    mime='text/csv',
                )
    except Exception as e:
        st.error(f"Could not read the uploaded CSV: {e}")
