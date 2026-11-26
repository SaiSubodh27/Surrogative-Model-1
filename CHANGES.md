# Changes made to `material_property_pipeline_standalone.ipynb`

Every edited line carries a `# [CHANGED #n]` comment. Cell numbers are 0-based in the FIXED notebook (a note cell was inserted at index 1).

| # | What changed | Cell | Function | Lines |
|---|---|---|---|---|
| 1 | Log why DGL/ALIGNN is unavailable | 9 | `module level` | 28 |
| 2 | Silent `except` blocks replaced by `alignn_predict()` + config flags | 9 | `module level` | 44, 49 |
| 2 | Silent `except` blocks replaced by `alignn_predict()` + config flags | 9 | `alignn_predict` | 62 |
| 2 | Silent `except` blocks replaced by `alignn_predict()` + config flags | 9 | `predict_formation_energy_and_hull` | 189 |
| 2 | Silent `except` blocks replaced by `alignn_predict()` + config flags | 9 | `predict_elastic_properties` | 252, 273 |
| 2 | Silent `except` blocks replaced by `alignn_predict()` + config flags | 9 | `predict_band_gap_and_electronic` | 304 |
| 3 | Band-gap heuristic made opt-in (was producing all 50 gaps); metal threshold | 9 | `predict_band_gap_and_electronic` | 308, 334 |
| 4 | Fake Ehull proxy removed; real MP-phase-diagram Ehull; N/A instead of 1526.8 C | 5 | `module level` | 7 |
| 4 | Fake Ehull proxy removed; real MP-phase-diagram Ehull; N/A instead of 1526.8 C | 9 | `module level` | 50 |
| 4 | Fake Ehull proxy removed; real MP-phase-diagram Ehull; N/A instead of 1526.8 C | 9 | `_chgnet_total_energy` | 156 |
| 4 | Fake Ehull proxy removed; real MP-phase-diagram Ehull; N/A instead of 1526.8 C | 9 | `ehull_from_mp_phase_diagram` | 162 |
| 4 | Fake Ehull proxy removed; real MP-phase-diagram Ehull; N/A instead of 1526.8 C | 9 | `predict_formation_energy_and_hull` | 209 |
| 4 | Fake Ehull proxy removed; real MP-phase-diagram Ehull; N/A instead of 1526.8 C | 9 | `run_li_diffusion_and_thermal_md` | 406 |
| 5 | Fracture-toughness gamma_s bug (always clamped at 0.1 J/m2) | 9 | `module level` | 52 |
| 5 | Fracture-toughness gamma_s bug (always clamped at 0.1 J/m2) | 9 | `fracture_toughness_from_moduli` | 233 |
| 5 | Fracture-toughness gamma_s bug (always clamped at 0.1 J/m2) | 9 | `predict_elastic_properties` | 285 |
| 6 | Li-diffusion 1e-12 floor removed; "not resolved" reporting | 9 | `module level` | 51, 53 |
| 6 | Li-diffusion 1e-12 floor removed; "not resolved" reporting | 9 | `run_li_diffusion_and_thermal_md` | 472 |
| 7 | Labels/docstrings (window source, volume-change docstring) | 9 | `predict_electrochemical_window` | 386 |
| 8 | Output: new Ehull column + `_src_*` path columns | 11 | `evaluate_cif_pipeline` | 52, 64 |
| 8 | Output: new Ehull column + `_src_*` path columns | 13 | `module level` | 16 |
| 7 | Labels/docstrings (window source, volume-change docstring) | 9 | `relax_and_volume_change` | 391 |

## Caveats
- Tested offline with stubbed CHGNet and a mocked Materials Project client. Real CHGNet, ALIGNN and the live MP API were not run.
- Energy above hull now needs `MP_API_KEY` (or working ALIGNN); otherwise it is reported as N/A and thermal stability is N/A too.
- Band gap and conductivity are N/A until ALIGNN/DGL works, unless `ALLOW_HEURISTIC_FALLBACK = True` (low accuracy).
- Fracture toughness uses an empirical scaling gamma_s = 0.069 * G (anchored to the LLZO value in your original comment), not a computed surface energy.
- The 300 K diffusion value still assumes one fixed Ea (0.32 eV) for every material.
