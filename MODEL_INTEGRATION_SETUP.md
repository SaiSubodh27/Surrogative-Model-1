# Model Integration with Stitch UI - Setup Guide

## Overview

Your trained models (v5 and v6 ensemble) are now fully integrated with the Stitch UI design system. The integration includes:

- **Backend API**: Flask server (`server.py`) exposing your models via REST endpoint
- **Frontend UI**: Beautiful Stitch UI dashboard with real-time predictions
- **Live Updates**: Temperature slider updates predictions dynamically
- **File Upload**: CIF file upload with drag-and-drop support

## Architecture

```
stitch_ui/
├── Property Prediction Dashboard/
│   └── index.html (Stitch UI with integrated file upload)
├── model_integration.js (Client-side logic)
├── Advanced Insights & Roadmap/
├── Discovery Engine - Home/
└── Materials Input & Pipeline/

final_models/pretrained_models/
├── v5_base_models.pkl
├── v5_meta_model.pkl
├── v5_mlp_models.pkl
├── v5_model2_A.pkl
├── v5_quantile_transformer.pkl
└── v6_corrector_model.pkl

server.py (Flask API)
start_ui.py (Startup script)
```

## Quick Start

### Method 1: Using Start Script (Recommended)

```bash
# Navigate to project directory
cd "c:\Users\saisu\OneDrive\Desktop\Surroggative modesl"

# Activate virtual environment (if not already active)
.\.venv\Scripts\Activate.ps1

# Run start script
python start_ui.py
```

This will:

1. ✓ Start Flask API on http://localhost:5000
2. ✓ Open the Stitch UI in your browser
3. ✓ Ready for CIF file uploads and predictions

### Method 2: Manual Start

```bash
# Terminal 1: Start API
python server.py

# Terminal 2: Open UI
# Navigate to: file:///c:/Users/saisu/OneDrive/Desktop/Surroggative modesl/stitch_ui/Property Prediction Dashboard/index.html
```

## Usage

1. **Upload CIF File**
   - Drag & drop a `.cif` file into the upload zone
   - Or click to browse for a file
   - Maximum file size: 10 MB

2. **Predict Properties**
   - Click "Predict" button
   - Model will extract features and run ensemble prediction
   - Results display includes:
     - Ionic Conductivity (mS/cm)
     - Activation Energy (eV)
     - Pre-exponential Factor (log₁₀(A))
     - Confidence indicators

3. **Adjust Temperature**
   - Use the temperature slider (200-600 K)
   - Conductivity values update in real-time via Arrhenius equation
   - Changes reflect instantly in the gauge visualization

## Features

### Real-Time Updates

- Temperature slider dynamically recalculates conductivity
- Gauge needle rotates to show predicted values
- All values update within milliseconds

### Material Insights

- Formula and space group identification
- Volume and density calculations
- Baseline comparisons

### Visual Design

- Dark theme with cyan/teal accents (Material Design 3)
- Glass-morphic panels
- Smooth animations and transitions
- Responsive layout (desktop & tablet)

## API Endpoint

### POST `/predict`

**Request:**

```javascript
FormData {
  file: <CIF file>,
  temperature: <float> // Optional, default 298.15 K
}
```

**Response:**

```json
{
  "status": "success",
  "formula": "Li7La3Zr2O12",
  "space_group": "Ia-3d",
  "volume": 1234.5,
  "density": 4.23,
  "ea": 0.31,
  "conductivity": 0.00124,
  "temp": 298
}
```

## Model Details

### Ensemble Architecture

- **Base Models**: 7 LightGBM models for Ea prediction
- **Meta Learner**: Gradient boosting meta-model
- **MLP Models**: Neural network components
- **Quantile Transformer**: Feature preprocessing

### Features Extracted

- Composition features (Li fraction, element count)
- Lattice parameters (a, b, c, angles, volume)
- Density features from structure
- Symmetry features (space group info)
- MAGPIE elemental properties

### Output

- **Activation Energy (Ea)**: 0.005 - 5.0 eV range
- **Pre-exponential Factor (A)**: Calculated from conductivity
- **Ionic Conductivity**: Via Arrhenius equation: σ = A·exp(-Ea/kT)

## Troubleshooting

### "Cannot reach server" Error

- ✓ Verify Flask server is running
- ✓ Check http://localhost:5000 in browser
- ✓ Ensure no firewall blocking port 5000

### Large File Upload Timeout

- ✓ Reduce CIF file size if > 10 MB
- ✓ Check internet connection
- ✓ Try uploading in Chrome/Edge

### No Results After Prediction

- ✓ Check browser console (F12) for errors
- ✓ Verify CIF file is valid pymatgen format
- ✓ Check server.py output for feature extraction errors

### Temperature Slider Not Updating

- ✓ Ensure JavaScript is enabled
- ✓ Check browser console for errors
- ✓ Clear browser cache (Ctrl+Shift+Delete)

## File Locations

```
C:\Users\saisu\OneDrive\Desktop\Surroggative modesl\
├── stitch_ui/
│   ├── Property Prediction Dashboard/index.html
│   └── model_integration.js
├── final_models/pretrained_models/
│   └── *.pkl (model files)
├── server.py (Flask API)
├── start_ui.py (Startup script)
└── app.py (Alternative Streamlit version)
```

## Next Steps

1. **Test with Sample CIF**: Use files from `cif_files/` folder
2. **Deploy**: Modify `start_ui.py` for production settings
3. **Customize UI**: Edit Tailwind classes in `index.html` for branding
4. **Add Endpoints**: Extend `server.py` with new functionality (batch processing, etc.)

## Notes

- Models trained on ionic conductor materials (Li-based systems)
- Predictions best for room temperature (~298 K) as baseline
- Temperature range validated: 200-600 K
- CIF files should be valid pymatgen-compatible structures

---

For model performance details, see: `_Archive_Old_Files/implementation_plan.md`
