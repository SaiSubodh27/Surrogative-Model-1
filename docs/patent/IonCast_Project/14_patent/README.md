# IonCast Patent Traceability Package

This folder contains a patent-to-code evidence map for the uploaded IonCast patent document.

## Contents

- [claims/claim_traceability.md](claims/claim_traceability.md) — claim-by-claim mapping between the patent claims and the repository implementation.
- [code_mapping/code_traceability.md](code_mapping/code_traceability.md) — code-module view that connects the main implementation files to the patent concepts.
- [patent_document/IonCast (2).pdf](<patent_document/IonCast%20(2).pdf>) — copied PDF source document.

## Key finding

The main implementation for the 343-feature extraction path is [../../Feature_Extraction_343.py](../../Feature_Extraction_343.py). The runtime inference path for dual-parameter prediction and Arrhenius conductivity is implemented in [../../run_inference_cif.py](../../run_inference_cif.py) and [../../app.py](../../app.py).

## Traceability status legend

- Implemented: direct executable evidence was found in the repository.
- Partially verified: a concept is present, but the implementation is incomplete or conditionally executed.
- Not verified: no matching executable implementation was found in the inspected project files.
