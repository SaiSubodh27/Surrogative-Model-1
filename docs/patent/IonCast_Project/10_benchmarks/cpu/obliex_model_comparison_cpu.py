"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        OBLIEX MODEL COMPARISON — CPU VERSION (Self-Contained)               ║
║        Ionic Conductivity Prediction via Arrhenius Temperature Sweep        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT THIS SCRIPT DOES                                                      ║
║  ─────────────────────                                                      ║
║  1. Auto-installs all required Python packages                              ║
║  2. Extracts Matminer + M3GNet embeddings entirely on CPU                  ║
║  3. Loads two pre-trained models:                                           ║
║       Model 1 → predicts activation energy Ea (eV)                        ║
║       Model 2 → predicts pre-exponential factor A                          ║
║  4. Runs Arrhenius temperature sweep 300K → 750K (step 25K)               ║
║  5. For each material picks the temperature whose σ(T) has the MINIMUM     ║
║     |log10(σ_pred) − log10(σ_true)| — exactly the "nearest matching"       ║
║     strategy you described                                                  ║
║  6. Compares Old Model (fixed A=100) vs New Model (predicted A)            ║
║  7. Saves results CSV + comparison plots                                    ║
║                                                                              ║
║  HOW TO RUN (for outsiders / first-timers)                                  ║
║  ─────────────────────────────────────────                                  ║
║  Step 1.  Install Python 3.10 or 3.11  (NOT 3.13 — DGL doesn't support it)║
║           Download from: https://www.python.org/downloads/                 ║
║                                                                              ║
║  Step 2.  Open a terminal / command prompt in the folder that contains:    ║
║             • this script                                                   ║
║             • Obliex.csv                                                    ║
║             • obliex_predictions_comparison.csv                             ║
║             • pretrained_models/ folder with the .pkl model files           ║
║             • data/cifs/                             (your CIF files)       ║
║                                                                              ║
║  Step 3.  Run:  python obliex_model_comparison_cpu.py                       ║
║           The script installs packages automatically on first run.          ║
║                                                                              ║
║  OUTPUTS                                                                     ║
║  ───────                                                                     ║
║    outputs/obliex_results_cpu.csv               ← per-material results     ║
║    outputs/obliex_comparison_cpu.png            ← 6-panel comparison chart ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
# STEP 0 ── Auto-install required packages (runs silently on first use)
# ─────────────────────────────────────────────────────────────────────────────
import subprocess, sys, importlib

REQUIRED = [
    ("numpy",       "numpy"),
    ("pandas",      "pandas"),
    ("joblib",      "joblib"),
    ("sklearn",     "scikit-learn"),
    ("matplotlib",  "matplotlib"),
    ("pymatgen",    "pymatgen"),
    ("matminer",    "matminer"),
    ("lightgbm",    "lightgbm"),
    ("xgboost",     "xgboost"),
    ("catboost",    "catboost"),
]

def _install(pkg_name: str) -> None:
    print(f"  📦 Installing {pkg_name} ...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", pkg_name, "-q"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

print("🔍 Checking dependencies ...")
for import_name, pip_name in REQUIRED:
    try:
        importlib.import_module(import_name)
    except ModuleNotFoundError:
        _install(pip_name)

# M3GNet via matgl — CPU-only install (torch CPU wheel, no CUDA required)
try:
    import matgl  # noqa: F401
except ModuleNotFoundError:
    print("  📦 Installing torch (CPU) + matgl ...")
    # Install CPU-only PyTorch first so matgl doesn't pull in a CUDA build
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install",
         "torch", "--index-url", "https://download.pytorch.org/whl/cpu", "-q"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "matgl", "-q"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

print("✅ All dependencies ready.\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 ── Standard imports
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")
import os
import pathlib
import traceback

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — works everywhere
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 ── Locate workspace
# ─────────────────────────────────────────────────────────────────────────────
# IMPORTANT: Updated paths to match new clean directory structure
SCRIPT_DIR = pathlib.Path(__file__).parent.absolute()
PIPELINE_ROOT = SCRIPT_DIR.parent
WORKSPACE = PIPELINE_ROOT.parent

OUT_DIR   = PIPELINE_ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True, parents=True)

CIF_DIR   = PIPELINE_ROOT / "data" / "cifs"

OBLIEX_CSV     = PIPELINE_ROOT / "data" / "Obliex.csv"
OLD_RESULTS_CSV = PIPELINE_ROOT / "data" / "obliex_predictions_comparison.csv"

# Model files inside pretrained_models/
MODELS_DIR    = PIPELINE_ROOT / "pretrained_models"
MODEL1_META   = MODELS_DIR / "v5_meta_model.pkl"
MODEL1_BASE   = MODELS_DIR / "v5_base_models.pkl"
MODEL1_MLP    = MODELS_DIR / "v5_mlp_models.pkl"
MODEL1_QT     = MODELS_DIR / "v5_quantile_transformer.pkl"
MODEL2_FILE   = MODELS_DIR / "v5_model2_A.pkl"

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 ── Physics helpers
# ─────────────────────────────────────────────────────────────────────────────
KB = 8.617333262145e-5   # eV K⁻¹

def arrhenius_log10(log10_A: float, Ea_ev: float, T_K: float) -> float:
    """Returns log10(σ) = log10(A/T) − Ea / (ln10 · kB · T)"""
    return log10_A - np.log10(T_K) - Ea_ev / (np.log(10) * KB * T_K)

def arrhenius_sigma(A: float, Ea_ev: float, T_K: float) -> float:
    """σ = (A / T) · exp(−Ea / kB T)"""
    return (A / T_K) * np.exp(-Ea_ev / (KB * T_K))

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 ── Load CSV data
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    if not OBLIEX_CSV.exists():
        raise FileNotFoundError(
            f"❌  Cannot find '{OBLIEX_CSV}'.\n"
            "    Place Obliex.csv in Ionic_Conductivity_Pipeline/data/"
        )
    if not OLD_RESULTS_CSV.exists():
        raise FileNotFoundError(
            f"❌  Cannot find '{OLD_RESULTS_CSV}'.\n"
            "    Place obliex_predictions_comparison.csv in Ionic_Conductivity_Pipeline/data/"
        )

    obliex     = pd.read_csv(OBLIEX_CSV)
    old_results = pd.read_csv(OLD_RESULTS_CSV)

    print(f"✅ Obliex dataset loaded    : {obliex.shape[0]} materials")
    print(f"✅ Old model results loaded : {old_results.shape[0]} materials\n")
    return obliex, old_results

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 ── M3GNet embedding (CPU-safe, no DGL required)
# ─────────────────────────────────────────────────────────────────────────────
def get_m3gnet_embedding(structure, m3gnet_model) -> np.ndarray:
    import torch
    try:
        import matgl
        from matgl.ext.pymatgen import Structure2Graph, get_element_list
        from matgl.utils.io import load_model

        atoms = get_element_list([structure])
        converter = Structure2Graph(element_types=atoms, cutoff=5.0)
        graph, lat, state = converter.get_graph(structure)

        # Force everything to CPU
        device = torch.device("cpu")
        with torch.no_grad():
            g = graph.to(device)
            model = m3gnet_model.to(device)
            node_feats = model(g, lat.to(device), state)
            if isinstance(node_feats, tuple):
                node_feats = node_feats[0]
            emb = node_feats.mean(dim=0).cpu().numpy()
        return emb
    except Exception:
        return np.zeros(64)

def load_m3gnet_cpu():
    try:
        import torch
        import matgl
        from matgl.utils.io import load_model as matgl_load

        os.environ.setdefault("MATGL_DEVICE", "cpu")

        model = matgl_load("M3GNet-MP-2021.2.8-PES")
        model.eval()
        for p in model.parameters():
            p.data = p.data.cpu()
        print("✅ M3GNet model loaded on CPU.\n")
        return model, True
    except Exception as exc:
        print(f"⚠️  M3GNet unavailable ({exc}).")
        print("   Falling back to composition-only features (no graph embeddings).\n")
        return None, False

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 ── Feature extraction
# ─────────────────────────────────────────────────────────────────────────────
def build_featurizers():
    from matminer.featurizers.composition import (
        ElementProperty, Stoichiometry, ValenceOrbital, IonProperty,
    )
    from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures

    stoich = Stoichiometry()
    ep     = ElementProperty.from_preset("magpie")
    vo     = ValenceOrbital()
    ip     = IonProperty()
    df     = DensityFeatures()
    gs     = GlobalSymmetryFeatures()
    return stoich, ep, vo, ip, df, gs

def extract_features_for_id(mat_id, cif_dir, featurizers, m3gnet_model, use_m3g):
    from pymatgen.core import Structure, Composition

    stoich_f, ep_f, vo_f, ip_f, df_f, gs_f = featurizers

    cif_path = cif_dir / f"{mat_id}.cif"
    if not cif_path.exists():
        raise FileNotFoundError(f"CIF not found: {cif_path}")

    structure = Structure.from_file(str(cif_path))
    comp      = structure.composition
    formula   = comp.reduced_formula

    feats = {"formula": formula}

    try:
        vals = stoich_f.featurize(comp)
        feats.update({f"stoich_{n}": v for n, v in zip(stoich_f.feature_labels(), vals)})
    except Exception: pass
    try:
        vals = ep_f.featurize(comp)
        for label, val in zip(ep_f.feature_labels(), vals):
            if any(s in label for s in ["mean", "range", "std_dev"]):
                feats[f"ep_{label}"] = val
    except Exception: pass
    try:
        vals = df_f.featurize(structure)
        feats.update({f"dens_{n}": v for n, v in zip(df_f.feature_labels(), vals)})
    except Exception: pass
    try:
        lat = structure.lattice
        feats["lat_a"]        = lat.a
        feats["lat_vol"]      = lat.volume
        feats["vol_per_atom"] = lat.volume / max(structure.num_sites, 1)
    except Exception: pass

    if use_m3g and m3gnet_model is not None:
        emb = get_m3gnet_embedding(structure, m3gnet_model)
        for k, v in enumerate(emb):
            feats[f"m3g_{k:03d}"] = float(v)

    return feats

def extract_all_features(mat_ids, cif_dir, featurizers, m3gnet_model, use_m3g):
    print(f"🔬 Extracting features for {len(mat_ids)} materials ...")
    feat_dict   = {}
    n_ok, n_bad = 0, 0

    for i, mat_id in enumerate(mat_ids, 1):
        if i % 50 == 0 or i == len(mat_ids):
            print(f"   {i}/{len(mat_ids)} processed  "
                  f"(✅ {n_ok}  ⚠️ {n_bad})", end="\r")
        try:
            feat_dict[mat_id] = extract_features_for_id(
                mat_id, cif_dir, featurizers, m3gnet_model, use_m3g
            )
            n_ok += 1
        except Exception:
            n_bad += 1

    print(f"\n✅ Feature extraction done: {n_ok} success / {n_bad} failed\n")

    X = (pd.DataFrame.from_dict(feat_dict, orient="index")
           .rename_axis("material_id")
           .select_dtypes(include=[np.number])
           .dropna(axis=1, how="all"))
    X = X.fillna(X.median(numeric_only=True))
    print(f"📊 Feature matrix shape: {X.shape}\n")
    return X

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 ── Load pre-trained models
# ─────────────────────────────────────────────────────────────────────────────
def load_models():
    missing = [p for p in [MODEL1_META, MODEL1_BASE, MODEL1_MLP,
                            MODEL1_QT, MODEL2_FILE] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "❌  Missing model files:\n" +
            "\n".join(f"   {p}" for p in missing) +
            "\n\n    Place models in Ionic_Conductivity_Pipeline/pretrained_models/"
        )

    print("Loading Model 1 (Activation Energy / Barrier predictor) ...")
    meta        = joblib.load(MODEL1_META)
    base_models = joblib.load(MODEL1_BASE)
    mlp_models  = joblib.load(MODEL1_MLP)
    qt          = joblib.load(MODEL1_QT)
    print(f"  ✅ Model 1 loaded  ({len(base_models)} base + {len(mlp_models)} MLP sub-models)\n")

    print("Loading Model 2 (Pre-exponential factor A predictor) ...")
    model_A = joblib.load(MODEL2_FILE)
    print("  ✅ Model 2 loaded\n")

    return meta, base_models, mlp_models, qt, model_A

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 ── Predict Ea and log10(A)
# ─────────────────────────────────────────────────────────────────────────────
def predict_ea_and_A(X_all, meta, base_models, mlp_models, qt, model_A):
    expected_343 = qt.feature_names_in_
    X_343 = X_all.reindex(columns=expected_343, fill_value=0)
    X_qt  = qt.transform(X_343)

    n = len(X_343)
    full_base = np.zeros((n, len(base_models) + len(mlp_models)))
    for j, m in enumerate(base_models.values()):
        full_base[:, j] = m.predict(X_343)
    for j, m in enumerate(mlp_models.values()):
        full_base[:, len(base_models) + j] = m.predict(X_qt)

    log_pred     = meta.predict(full_base)
    barrier_pred = np.clip((np.expm1(log_pred)) / 10, 0.005, 5.0)

    expected_312 = model_A.feature_name_
    X_312        = X_all.reindex(columns=expected_312, fill_value=0)
    log10_A_pred = model_A.predict(X_312)

    return barrier_pred, log10_A_pred

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 ── Temperature sweep + nearest-match minimum-error selection
# ─────────────────────────────────────────────────────────────────────────────
TEMP_RANGE = list(range(300, 775, 25))

def temperature_sweep(valid_ids, barrier_pred, log10_A_pred,
                      target_cond, old_results_df):
    print(f"🌡️  Running temperature sweep  ({min(TEMP_RANGE)}K → {max(TEMP_RANGE)}K, "
          f"step {TEMP_RANGE[1]-TEMP_RANGE[0]}K)  ...")
    print(f"   {len(valid_ids)} materials × {len(TEMP_RANGE)} temperatures "
          f"= {len(valid_ids)*len(TEMP_RANGE):,} evaluations\n")

    rows = []
    for i, mat_id in enumerate(valid_ids):
        true_cond = float(target_cond.loc[mat_id])
        sigma_old = float(old_results_df.loc[mat_id, "Pred_Conductivity"])
        Ea_i      = barrier_pred[i]
        log10_A_i = log10_A_pred[i]

        best_sigma = None
        best_err   = np.inf
        best_T     = None
        all_T_preds = {}

        for T in TEMP_RANGE:
            try:
                log10_sig = log10_A_i - np.log10(T) - Ea_i / (np.log(10) * KB * T)
                sigma_T   = 10.0 ** log10_sig
            except: sigma_T = np.nan

            all_T_preds[T] = sigma_T

            if true_cond > 0 and np.isfinite(sigma_T) and sigma_T > 0:
                err = abs(np.log10(sigma_T) - np.log10(true_cond))
                if err < best_err:
                    best_err   = err
                    best_sigma = sigma_T
                    best_T     = T

        old_err = abs(np.log10(sigma_old) - np.log10(true_cond)) if (true_cond > 0 and sigma_old > 0) else np.inf
        s300 = all_T_preds.get(300, np.nan)
        s600 = all_T_preds.get(600, np.nan)

        rows.append({
            "ID":                   mat_id,
            "True_Conductivity":    true_cond,
            "Ea_pred_eV":           round(Ea_i, 6),
            "A_pred":               round(10 ** log10_A_i, 4),
            "Old_Pred":             sigma_old,
            "New_Pred_BestT":       best_sigma,
            "Best_Temp_K":          best_T,
            "New_LogError_BestT":   round(best_err, 6),
            "Old_LogError":         round(old_err, 6),
            "Sigma_300K":           s300,
            "Sigma_600K":           s600,
            "LogErr_300K":          abs(np.log10(s300) - np.log10(true_cond)) if (s300 and s300 > 0 and true_cond > 0) else np.nan,
            "LogErr_600K":          abs(np.log10(s600) - np.log10(true_cond)) if (s600 and s600 > 0 and true_cond > 0) else np.nan,
        })

    df = pd.DataFrame(rows)
    print(f"✅ Sweep complete: {len(df)} materials evaluated.\n")
    return df

# ─────────────────────────────────────────────────────────────────────────────
# STEP 10 ── Print summary table
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(results_df: pd.DataFrame) -> None:
    sep = "=" * 72
    print(sep)
    print("MODEL PERFORMANCE COMPARISON")
    print(sep)

    old_e  = results_df["Old_LogError"].replace([np.inf, -np.inf], np.nan).dropna()
    new_e  = results_df["New_LogError_BestT"].replace([np.inf, -np.inf], np.nan).dropna()

    print(f"\n{'OLD MODEL  (Constant A = 100, fixed T)':}")
    print(f"  Mean  log10 error : {old_e.mean():.4f}")
    print(f"  Std   log10 error : {old_e.std():.4f}")

    print(f"\n{'NEW MODEL  (Predicted A, best-match temperature)':}")
    print(f"  Mean  log10 error : {new_e.mean():.4f}")
    print(f"  Std   log10 error : {new_e.std():.4f}")

    delta = old_e.mean() - new_e.mean()
    pct   = delta / old_e.mean() * 100 if old_e.mean() != 0 else 0
    print(f"\nIMPROVEMENT:")
    if delta > 0: print(f"  ✅  New model BETTER by {delta:.4f} ({pct:.1f}%)")
    else:         print(f"  ⚠️   New model WORSE  by {abs(delta):.4f} ({abs(pct):.1f}%)")

    print(f"\n{'─'*72}")
    print("SAMPLE: Per-material conductivity at selected temperatures")
    print(f"{'ID':<15} {'Ea(eV)':<8} {'A':<10} {'σ@300K':>10} {'σ@600K':>10} "
          f"{'σ@bestT':>12} {'BestT':>7} {'Err@bestT':>10}")
    print(f"{'─'*72}")
    for _, row in results_df.head(10).iterrows():
        def _fmt(v): return "   N/A   " if v is None or not np.isfinite(float(v)) else f"{v:.4e}"
        print(f"{str(row['ID']):<15} {row['Ea_pred_eV']:<8.4f} {row['A_pred']:<10.3f} "
              f"{_fmt(row['Sigma_300K']):>10} {_fmt(row['Sigma_600K']):>10} "
              f"{_fmt(row['New_Pred_BestT']):>12} "
              f"{int(row['Best_Temp_K']) if row['Best_Temp_K'] else 'N/A':>7} "
              f"{row['New_LogError_BestT']:>10.4f}")
    print(f"{'─'*72}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 11 ── Visualisation (6-panel)
# ─────────────────────────────────────────────────────────────────────────────
def make_plots(results_df: pd.DataFrame, out_path: pathlib.Path) -> None:
    old_e = results_df["Old_LogError"].values
    new_e = results_df["New_LogError_BestT"].values
    true  = results_df["True_Conductivity"].values
    old_p = results_df["Old_Pred"].values
    new_p = results_df["New_Pred_BestT"].values
    temps = results_df["Best_Temp_K"].values

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Obliex Model Comparison — CPU Run", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    x = np.arange(len(results_df))
    ax.bar(x - 0.2, old_e, 0.4, label="Old (A=100)", alpha=0.7, color="coral")
    ax.bar(x + 0.2, new_e, 0.4, label="New (pred A, best T)", alpha=0.7, color="steelblue")
    ax.set_ylabel("Log₁₀ Error"); ax.set_title("Per-Material Error Comparison")
    ax.legend(); ax.set_xticks([]); ax.grid(axis="y", alpha=0.3)

    ax = axes[0, 1]
    ax.hist(old_e[np.isfinite(old_e)], bins=20, alpha=0.6, label="Old", color="coral", edgecolor="black")
    ax.hist(new_e[np.isfinite(new_e)], bins=20, alpha=0.6, label="New", color="steelblue", edgecolor="black")
    ax.set_xlabel("Log₁₀ Error"); ax.set_title("Error Distribution")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    valid_t = temps[~pd.isnull(temps)]
    ax.hist(valid_t, bins=len(TEMP_RANGE), color="mediumseagreen", edgecolor="black", alpha=0.8)
    ax.set_xlabel("Best-Match Temperature (K)"); ax.set_title("Best-Match Temperatures")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    mask = (true > 0) & (old_p > 0)
    ax.scatter(true[mask], old_p[mask], alpha=0.6, s=60, color="coral")
    if len(true[mask]) > 0:
        lo, hi = true[mask].min(), true[mask].max()
        ax.plot([lo, hi], [lo, hi], "k--", lw=2, label="Perfect")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("True σ (S/cm)"); ax.set_ylabel("Predicted σ (S/cm)")
    ax.set_title("Old Model: Pred vs True"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    mask2 = (true > 0) & np.array([v is not None and np.isfinite(v) and v > 0 for v in new_p])
    ax.scatter(true[mask2], np.array(new_p, dtype=float)[mask2], alpha=0.6, s=60, color="steelblue")
    if len(true[mask]) > 0: ax.plot([lo, hi], [lo, hi], "k--", lw=2, label="Perfect")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("True σ (S/cm)"); ax.set_ylabel("Predicted σ (S/cm)")
    ax.set_title("New Model (Best T): Pred vs True"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    improvement = np.array(old_e, dtype=float) - np.array(new_e, dtype=float)
    colors = ["green" if v > 0 else "red" for v in improvement]
    ax.scatter(range(len(improvement)), improvement, alpha=0.5, s=25, c=colors)
    ax.axhline(0, color="black", lw=1, linestyle="--")
    ax.set_xlabel("Material Index"); ax.set_ylabel("Error Reduction (Old − New)")
    ax.set_title("Per-Material Improvement\n(green = improved, red = worse)"); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"✅ Plot saved → {out_path}\n")

def main():
    print("=" * 72)
    print("  OBLIEX MODEL COMPARISON — CPU VERSION")
    print("=" * 72 + "\n")
    obliex, old_results = load_data()
    meta, base_models, mlp_models, qt, model_A = load_models()
    m3gnet_model, use_m3g = load_m3gnet_cpu()
    featurizers = build_featurizers()
    
    all_mat_ids = old_results["ID"].values.tolist()
    X_all = extract_all_features(all_mat_ids, CIF_DIR, featurizers, m3gnet_model, use_m3g)

    old_results_df = old_results.set_index("ID")
    valid_ids      = X_all.index.intersection(old_results_df.index).tolist()
    X_all          = X_all.loc[valid_ids]
    target_cond    = old_results_df.loc[valid_ids, "True_Conductivity"]

    print(f"📌 Evaluating {len(valid_ids)} materials (intersection of features & targets)\n")
    print("🤖 Running model predictions ...")
    barrier_pred, log10_A_pred = predict_ea_and_A(X_all, meta, base_models, mlp_models, qt, model_A)
    
    results_df = temperature_sweep(valid_ids, barrier_pred, log10_A_pred, target_cond, old_results_df)
    print_summary(results_df)

    csv_out = OUT_DIR / "obliex_results_cpu.csv"
    results_df.to_csv(csv_out, index=False)
    print(f"💾 Results saved → {csv_out}\n")

    plot_out = OUT_DIR / "obliex_comparison_cpu.png"
    make_plots(results_df, plot_out)
    print("=" * 72); print("  ALL DONE ✅"); print("=" * 72)

if __name__ == "__main__":
    main()
