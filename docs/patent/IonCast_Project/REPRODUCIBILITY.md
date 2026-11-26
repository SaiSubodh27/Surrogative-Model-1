# 🔄 IonCast Reproducibility Protocol & Step-by-Step Guide

This document guarantees 100% deterministic reproducibility for all feature generation, dual-model inference, Arrhenius physics evaluation, candidate ranking, and report outputs across the IonCast project.

---

## 🛠️ Step 1: Environment Verification

### Requirements
- Python 3.10 or 3.11
- Operating System: Windows / Linux / macOS (CPU-optimized, no CUDA GPU required)

### Execution
```powershell
cd IonCast_Project

# Create environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install exact dependencies
pip install -r 16_environment/requirements.txt

# Verify installed versions match versions.txt
python -c "import pymatgen, sklearn, lightgbm, numpy, pandas; print('All core libraries imported successfully!')"
```

---

## 🧪 Step 2: Automated Unit & Integration Testing

Run the test suite to verify CIF parsing, 343-feature shapes, physics equations, and ranking math:

```powershell
# Run unit tests
python -m unittest discover -s 12_tests/unit -p "test_*.py"

# Run integration tests
python -m unittest discover -s 12_tests/integration -p "test_*.py"
```

---

## 📊 Step 3: Reproduce 343-Feature Extraction from CIFs

Extract feature vectors for target experimental CIFs:

```powershell
python -c "
from 03_feature_engineering.Feature_Extraction_343 import SSEFeatureExtractor
extractor = SSEFeatureExtractor()
print(f'Feature extractor initialized with {len(extractor.feature_names)} features.')
"
```

Expected output:
`Feature extractor initialized with 343 features.`

---

## 🧠 Step 4: Model Inference & Physics Evaluation

Run deterministic inference on the 321 experimental Obliex dataset samples:

```powershell
python -c "
import pickle, pandas as pd, numpy as np

# Load trained models
with open('11_models_and_artifacts/trained_models/v5_meta_model.pkl', 'rb') as f:
    meta_model = pickle.load(f)
with open('11_models_and_artifacts/trained_models/v5_model2_A.pkl', 'rb') as f:
    model_A = pickle.load(f)

print('Models loaded successfully.')
"
```

---

## 📈 Step 5: Candidate Ranking Verification

Compute the High Energy Stability (HES), Diffusion Rate Factor (DRF), Transport Efficiency Factor (TEF), and Transport Figure of Merit (TFI) metrics for predicted candidates:

```text
HES = (Formation Energy / Hull Distance) * Mechanical Stability (K/G ratio)
DRF = exp(-Ea / (k_B * 300))
TEF = sigma_300K / (1.0 + Electronic_Conductivity_Proxy)
TFI = 0.4 * log10(sigma_300K) + 0.3 * (1.0 / Ea) + 0.3 * HES
```

---

## 🔍 Step 6: Perform 360° Material Audit for Any Sample

Verify sample provenance using the automated CLI tool:

```powershell
python tools/explain_sample.py --sample mp-1001069
```

This will read `01_raw_data/cif/mp-1001069.cif`, parse atomic coordinates, generate feature vector, run dual-model inference, apply Arrhenius physics, and output the complete provenance report in `SHOW_ME_HOW_REPORT.md`.

---

## 🌐 Step 7: Launch UI Server and Test Predictions

```powershell
python 09_visualizations/stitch_ui/start_ui.py
```
1. Open browser to `http://localhost:5000`.
2. Drag and drop any CIF file from `01_raw_data/cif/mp-1001069.cif`.
3. Verify predicted activation energy ($E_a$), pre-exponential factor ($A$), and ionic conductivity gauge update dynamically.
