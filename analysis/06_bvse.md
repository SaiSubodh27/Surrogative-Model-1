# Phase 6: Why Our Model Beats BVSE

NOT COMPUTABLE — The BVSE (bond-valence site-energy) screening baseline is completely absent from this repository. There is no code, threshold file, or output CSV containing BVSE values to compare against.

However, based on the general methodology differences:
1. **Quantitative vs Qualitative**: IonCast outputs a precise $E_a$ and $\sigma(T)$, whereas BVSE typically outputs a qualitative activation barrier via a rigid 3D grid.
2. **Applicability**: BVSE requires empirical bond-valence parameters which are missing for many mixed-anion or novel chemistries. IonCast's descriptors (Magpie + structural) are universal.
3. **Limitation of IonCast**: BVSE requires zero training data (it is an empirical physical model). IonCast heavily relies on its training distribution.
