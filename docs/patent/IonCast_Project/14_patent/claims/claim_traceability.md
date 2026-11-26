# Patent Claim Traceability

This document maps the claims in the uploaded IonCast patent PDF to the repository implementation.

## Claim 1 — system for screening crystalline materials

Status: Implemented

Evidence:

- [../../app.py](../../app.py) loads CIF input and constructs a feature frame for inference.
- [../../run_inference_cif.py](../../run_inference_cif.py) parses crystallographic structure data from CIF files, builds descriptors, and predicts conductivity-related outputs.
- [../../Feature_Extraction_343.py](../../Feature_Extraction_343.py) provides the 343-feature extraction path used for descriptive encoding.

## Claim 2 — CIF / machine-readable crystal structure input

Status: Implemented

Evidence:

- [../../app.py](../../app.py) accepts CIF files via the Streamlit UI.
- [../../run_inference_cif.py](../../run_inference_cif.py) uses pymatgen Structure.from_file() to read the input structure.

## Claim 3 — preprocessing operations

Status: Implemented

Evidence:

- [../../feature_extractor.py](../../feature_extractor.py) preserves lattice, composition, symmetry, density and occupancy-related features.
- [../../app.py](../../app.py) normalizes feature columns before model prediction.

## Claim 4 — periodic graph representation

Status: Partially verified

Evidence:

- The repository does not appear to implement a dedicated periodic graph object with node/edge attributes as described in the claim.
- The current code uses a flat feature vector constructed from structure/composition properties.

## Claim 5 — descriptor set comprising structural, compositional, and transport correlated descriptors

Status: Implemented

Evidence:

- [../../Feature_Extraction_343.py](../../Feature_Extraction_343.py) generates a broad descriptor set from composition and estimated properties.
- [../../feature_extractor.py](../../feature_extractor.py) derives structural and compositional descriptors using Magpie, density and symmetry featurizers.

## Claim 6 — feature refinement with variance filtering and correlation removal

Status: Partially verified

Evidence:

- The repository contains feature engineering and feature-selection artifacts, but no explicit end-to-end implementation of the claimed refinement engine was found in the main inference path.
- The existing code relies on hand-built feature vectors rather than a dedicated refinement pipeline.

## Claim 7 — Arrhenius-style temperature-dependent conductivity

Status: Implemented

Evidence:

- [../../run_inference_cif.py](../../run_inference_cif.py) computes conductivity using an Arrhenius-style expression with activation energy and prefactor.
- [../../app.py](../../app.py) performs the same physics-constrained conductivity computation.

## Claim 8 — uncertainty indicator from ensemble disagreement or conformal prediction

Status: Partially verified

Evidence:

- The code uses a stacked ensemble structure and prediction aggregation, but the patent’s specific uncertainty mechanisms such as conformal prediction or latent-space distance are not clearly implemented in the inspected paths.

## Claim 9 — ranking using conductivity and stability/robustness/dopant-response

Status: Partially verified

Evidence:

- The screening workflow outputs a conductivity score, but the additional ranking logic described in the claim is not directly implemented in the active inference scripts.

## Claim 10 — non-compensatory decision rule

Status: Not verified

Evidence:

- No dedicated thresholding or non-compensatory decision logic was found in the inspected inference path.

## Claim 11 — method for screening crystalline materials

Status: Implemented

Evidence:

- [../../run_inference_cif.py](../../run_inference_cif.py) follows the same basic steps: receive CIF input, parse structure, derive features, predict transport parameters, compute conductivity, and print results.

## Claim 12 — filtering based on temperature, uncertainty, domain, stability, or constraints

Status: Partially verified

Evidence:

- The app includes temperature handling and feature alignment, but explicit filtering by uncertainty or applicability-domain thresholds is not clearly implemented.

## Claim 13 — partial occupancy preservation

Status: Implemented

Evidence:

- [../../feature_extractor.py](../../feature_extractor.py) and [../../app.py](../../app.py) include composition and symmetry-based structure processing that preserves occupancy-related information in the feature representation.

## Claim 14 — training predictor from structure-label pairs

Status: Implemented

Evidence:

- [../../build_v5_dataset.py](../../build_v5_dataset.py) constructs a dataset from CIF files and labels, and [../../Feature_Extraction_343.py](../../Feature_Extraction_343.py) provides the feature generation step.

## Claim 15 — training labels for migration barrier

Status: Partially verified

Evidence:

- The repository contains model artifacts and training pipelines, but the specific label-source logic from computational migration barriers is not fully surfaced in the inspected files.

## Claim 16 — labels for second transport parameter derived from conductivity relation

Status: Partially verified

Evidence:

- The current code predicts log10(A) and Ea and then composes conductivity from them, which aligns with the concept but the exact inverted-label training approach is not explicitly visible in the main scripts.

## Claim 17 — family-stratified leakage-controlled splits

Status: Partially verified

Evidence:

- The repository includes leakage-focused tests and model validation files, but no explicit family-stratified split implementation was found in the active training scripts.

## Claim 18 — use in synthesis and electrochemical characterisation

Status: Implemented at a high level

Evidence:

- The app and inference scripts are designed for candidate screening and ranking of materials for ionic-conductivity use.
