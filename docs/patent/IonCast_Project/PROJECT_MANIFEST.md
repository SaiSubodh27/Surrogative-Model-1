# 📋 IonCast Project Manifest

| File / Component | Type | Purpose | Input | Output | Used By | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_raw_data/csv/lithium_dataset_full_cleaned.csv` | Dataset | Primary computational dataset (9,956 materials) | Raw DFT calculations | Parsed structure metrics | `v5_base_models` training | Verified |
| `01_raw_data/csv/Obliex.csv` | Dataset | Target experimental dataset (321 solid electrolytes) | Experimental lab measurements | Target chemical compositions & properties | Model evaluation & fine-tuning | Verified |
| `01_raw_data/cif/` | Structural Files | CIF crystal structures | ICSD / Materials Project | `pymatgen` Structure objects | `Feature_Extraction_343.py` | Verified |
| `02_data_processing/parsing/CIF_PARSING.md` | Documentation | Exact CIF parsing protocol & fail-safe specification | Raw CIF syntax | Structure / Lattice objects | Developers / Auditors | Verified |
| `03_feature_engineering/Feature_Extraction_343.py` | Python Engine | Standalone 343-feature extraction engine | CIF / Composition formula | 343-dim Feature Vector | ML inference & model training | Verified |
| `04_feature_reduction/final_features/` | Cache | Pre-calculated 343 feature matrices | `Feature_Extraction_343.py` | Serialized feature pickles / CSVs | Fast offline inference | Verified |
| `05_models/ensembles/v5_base_models.pkl` | Model Stack | 7 Base ML models for $E_a$ prediction | 343 Normalized features | Base model $E_a$ predictions | Meta-model regressor | Verified |
| `05_models/ensembles/v5_meta_model.pkl` | Model Stack | Meta-regressor blending 7 base predictions | 7 Base predictions | Ensembled Activation Energy $E_a$ [eV] | Arrhenius physics layer | Verified |
| `05_models/pre_exponential_factor/v5_model2_A.pkl` | Model Weights | LightGBM regressor predicting $\log_{10}(A)$ | 343 Features | Pre-exponential factor $A$ [S·K/cm] | Arrhenius physics layer | Verified |
| `05_models/ensembles/v6_corrector_model.pkl` | Model Weights | Residual error corrector for experimental domain shift | Baseline predictions | Corrected $E_a$ and $A$ estimates | Fine-tuned inference engine | Verified |
| `06_physics/arrhenius/` | Python Physics | Evaluates temperature-dependent conductivity $\sigma(T)$ | $E_a, A, T$ [K] | Conductivity $\sigma$ [S/cm] | Candidate ranking engine | Verified |
| `07_ranking/candidate_ranking/` | Python Ranker | Evaluates HES, DRF, TEF, TFI candidate scores | $\sigma(T), E_a, K, G$ | Multi-objective rank | Discovery dashboard & reports | Verified |
| `08_predictions/final_results/` | CSV Export | Comprehensive predictions for 321 Obliex materials | Model inference | $E_a, A, \sigma_{300K}$, rank | Web UI & patent documentation | Verified |
| `09_visualizations/stitch_ui/` | Web App | 4-Page Material Design 3 UI Dashboard | User CIF upload | Real-time prediction & plots | End users / Researchers | Verified |
| `09_visualizations/stitch_ui/server.py` | Flask API | Production REST API server (`/predict` endpoint) | HTTP POST with CIF | JSON prediction payload | Web frontend | Verified |
| `10_benchmarks/cpu/` | Script | CPU runtime benchmark & memory profiling | Feature extraction | Execution timing logs | System engineers | Verified |
| `11_models_and_artifacts/trained_models/` | Artifact Store | Primary directory for model weight pickles | Training pipeline | Pickled binaries | Model loaders | Verified |
| `12_tests/` | Test Suite | Unit and integration test suite | Synthetic & reference CIFs | Test pass/fail assertions | CI/CD pipeline | Verified |
| `13_logs/` | Log Directory | Execution logs, feature extraction logs, errors | Runtime operations | Timestamped log lines | System auditors | Verified |
| `14_patent/` | Documentation | Claim-to-code traceability matrix | Patent specifications | Code location mappings | Legal & IP reviewers | Verified |
| `15_mattergen/` | Documentation | Comparative analysis vs MatterGen diffusion model | Benchmark results | Capability comparison | Research leaders | Verified |
| `16_environment/requirements.txt` | Environment | Exact Python dependencies and version constraints | Python ecosystem | Reproducible environment | Installation | Verified |
| `17_documentation/` | User Manuals | Customer, developer, user, and technical reference guides | Technical knowledgebase | Markdown documentation | All user personas | Verified |
| `tools/explain_sample.py` | CLI Audit Tool | Generates 360° `SHOW_ME_HOW_REPORT.md` for any sample ID | Sample ID / CIF path | Full provenance report | Technical auditors | Verified |
| `tools/extract_feature_dictionary.py` | Tool | Parses `Feature_Extraction_343.py` into CSV dictionary | Source python code | `FEATURE_DICTIONARY.csv` | Documentation maintainers | Verified |
