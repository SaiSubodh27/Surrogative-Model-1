# Code-to-Patent Mapping

This file maps the main implementation modules to the patent concepts.

## Core modules

### [../../Feature_Extraction_343.py](../../Feature_Extraction_343.py)

Purpose: 343-feature extractor for material composition and properties.

Patent alignment:

- Claim 1 / 5: descriptor generation from crystallographic/compositional input.
- Claim 6: feature engineering and refinement-oriented feature space.
- Claim 14: training-time descriptor generation.

### [../../feature_extractor.py](../../feature_extractor.py)

Purpose: active feature extraction path for V5-style inference.

Patent alignment:

- Claim 2: CIF input parsing via pymatgen.
- Claim 3: normalization and structural descriptor generation.
- Claim 13: preservation of occupancy-related information in features.

### [../../app.py](../../app.py)

Purpose: UI-driven inference workflow for single and batch predictions.

Patent alignment:

- Claim 1: screening workflow and output interface.
- Claim 7: Arrhenius temperature-dependent conductivity.
- Claim 11: method-like inference pipeline.

### [../../run_inference_cif.py](../../run_inference_cif.py)

Purpose: command-line inference for a single CIF file.

Patent alignment:

- Claim 1 / 11: end-to-end prediction for a single candidate material.
- Claim 7: conductivity engine combined from Ea and A.
- Claim 14: model inference pipeline tied to trained artifacts.

### [../../build_v5_dataset.py](../../build_v5_dataset.py)

Purpose: builds a feature-cache dataset from CIF files.

Patent alignment:

- Claim 14: training-corpus preparation and descriptor generation.
