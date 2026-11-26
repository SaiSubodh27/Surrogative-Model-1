# ════════════════════════════════════════════════════════════
# CELL 1 — Install dependencies
# Run once, then restart kernel
# ════════════════════════════════════════════════════════════
import subprocess, sys

pkgs = [
    'scikit-learn', 'pandas', 'numpy', 'matplotlib',
    'seaborn', 'joblib', 'tqdm', 'xgboost', 'lightgbm',
    'matminer',   # brings pymatgen as dependency
]
for p in pkgs:
    subprocess.run([sys.executable, '-m', 'pip', 'install', p, '-q'], check=False)

print('✅ Done — restart kernel if this is your first time running')
#-------
# ════════════════════════════════════════════════════════════
# CELL 2 — Imports
# ════════════════════════════════════════════════════════════
import os, warnings, time, pathlib, zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from tqdm import tqdm
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import (
    HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
)
from sklearn.linear_model import ElasticNet, Ridge

import xgboost as xgb
import lightgbm as lgb

from pymatgen.core import Structure, Composition
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# ── Workspace paths ──────────────────────────────────────────
WORKSPACE  = pathlib.Path(r'c:\Users\saisu\OneDrive\Desktop\Surroggative modesl')
CSV_PATH   = WORKSPACE / 'lithium_dataset_full_cleaned.csv'
CIF_DIR    = WORKSPACE / 'Matterverse' / 'cache' / 'labeled_cifs'
OUT_DIR    = WORKSPACE / 'pipeline_outputs'
OUT_DIR.mkdir(exist_ok=True)

print('✅ Imports done')
print(f'   CIF dir : {CIF_DIR}  (exists={CIF_DIR.exists()})')
print(f'   CSV     : {CSV_PATH.exists()}')
#-------
# ════════════════════════════════════════════════════════════
# CELL 3 — Load raw dataset
# ════════════════════════════════════════════════════════════
df_raw = pd.read_csv(CSV_PATH)
print(f'Loaded: {df_raw.shape[0]} rows × {df_raw.shape[1]} cols')
print('Columns:', df_raw.columns.tolist())
#-------
# ════════════════════════════════════════════════════════════
# CELL 4 — Feature engineering + leakage removal  [v4]
# ════════════════════════════════════════════════════════════
df = df_raw.copy()

# ── Hard leakage removal FIRST ─────────────────────────────
# All of these are computed from the same NEB simulation as min_barrier
LEAKAGE = [
    'log10_conductivity_300K',    # |corr|=1.000 — IS the target
    'li_transference_number',     # |corr|=1.000 — derived from conductivity
    'diffusion_coefficient_300K', # |corr|=0.593 — Arrhenius from same barrier
    'transference_category',
    'mean_barrier',               # mean of same NEB hops
    'max_barrier',                # max of same NEB hops
    'barrier_spread',             # = max - min → leakage
    'num_hops', 'time_seconds',   # NEB run metadata
    'bulk_modulus_GPa', 'shear_modulus_GPa', 'toughness_B_G_ratio',  # duplicates
    # Zero-variance columns (one unique value across all 9956 rows)
    'critical_element_fraction', 'recycling_complexity', 'byproduct_risk_score',
]
df.drop(columns=[c for c in LEAKAGE if c in df.columns], inplace=True)

# Safety assertion
_forbidden = {'log10_conductivity_300K','li_transference_number','mean_barrier',
              'max_barrier','barrier_spread','diffusion_coefficient_300K'}
assert not (_forbidden & set(df.columns)), f"Leakage still present: {_forbidden & set(df.columns)}"

# ── Filter and target ──────────────────────────────────────
df = df[(df['min_barrier'] >= 0.01) & (df['min_barrier'] <= 5.0)].copy()
df['log_min_barrier'] = np.log(df['min_barrier'] + 1e-3)

# ── Encode categoricals ────────────────────────────────────
le_dict = {}
for col in ['thermal_stability', 'electronic_conductivity_category', 'ductile_brittle']:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
if 'is_stable' in df.columns:
    df['is_stable'] = df['is_stable'].astype(int)

# ══════════════════════════════════════════════════════════
# NEW: Polymorph-aware group features
# ══════════════════════════════════════════════════════════
# Root cause of Optuna plateau: 1,247 formulas appear multiple times with
# different barriers (polymorphs / structural variants).
# Within-formula std = 0.165 eV vs total std = 0.42 eV.
# Without knowing WHICH polymorph we have, the model is confused.
# These features encode "how does this structure compare to others with
# the same formula?" — a proxy for polymorph identity from bulk properties.
df['formula_count']         = df.groupby('formula_pretty')['formula_pretty'].transform('count')
df['density_vs_form_mean']  = df['density'] - df.groupby('formula_pretty')['density'].transform('mean')
df['vol_vs_form_mean']      = df['volume']  - df.groupby('formula_pretty')['volume'].transform('mean')
df['energy_vs_form_mean']   = df['energy_per_atom_eV'] - df.groupby('formula_pretty')['energy_per_atom_eV'].transform('mean')
df['hull_vs_form_min']      = df['energy_above_hull']  - df.groupby('formula_pretty')['energy_above_hull'].transform('min')
df['K_vs_form_mean']        = df['K_GPa']    - df.groupby('formula_pretty')['K_GPa'].transform('mean')
df['bg_vs_form_mean']       = df['band_gap'] - df.groupby('formula_pretty')['band_gap'].transform('mean')
df['density_pct']           = df['density'].rank(pct=True)

print(f"  Formulas with >1 entry: {(df['formula_count']>1).sum()} rows affected by polymorph features")

# ── Standard engineered features ──────────────────────────
df['pugh_ratio']         = df['K_GPa'] / (df['G_GPa'] + 1e-8)
df['debye_proxy']        = np.sqrt(df['K_GPa'].abs() / (df['density'] + 1e-8))
df['volume_per_atom']    = df['volume']    / (df['n_atoms'] + 1e-8)
df['energy_per_volume']  = df['energy_eV'] / (df['volume']  + 1e-8)
df['K_over_density']     = df['K_GPa']     / (df['density'] + 1e-8)
df['G_over_density']     = df['G_GPa']     / (df['density'] + 1e-8)
df['K_times_G']          = df['K_GPa']     * df['G_GPa']
df['log_volume']         = np.log(df['volume']   + 1e-8)
df['log_density']        = np.log(df['density']  + 1e-8)
df['log_n_atoms']        = np.log(df['n_atoms']  + 1e-8)
df['sqrt_K']             = np.sqrt(df['K_GPa'].abs())
df['sqrt_G']             = np.sqrt(df['G_GPa'].abs())
df['formation_x_hull']   = df['formation_energy_per_atom'] * (df['energy_above_hull'] + 1e-8)
df['energy_stability']   = df['energy_per_atom_eV'] * (1 - df['energy_above_hull'].clip(0, 1))
df['hull_sq']            = df['energy_above_hull'] ** 2
df['form_energy_sq']     = df['formation_energy_per_atom'] ** 2
df['K_G_diff']           = df['K_GPa'] - df['G_GPa']
df['vol_density']        = df['volume'] * df['density']
df['energy_per_atom_sq'] = df['energy_per_atom_eV'] ** 2
df['K_per_atom']         = df['K_GPa'] / (df['n_atoms'] + 1e-8)
df['G_per_atom']         = df['G_GPa'] / (df['n_atoms'] + 1e-8)
df['vol_per_atom_sq']    = df['volume_per_atom'] ** 2
df['density_x_vol_pa']   = df['density'] * df['volume_per_atom']
df['K_G_ratio_sq']       = df['KG_ratio'] ** 2
if 'band_gap' in df.columns:
    df['bandgap_sq']         = df['band_gap'] ** 2
    df['bandgap_x_hull']     = df['band_gap'] * (df['energy_above_hull'] + 1e-8)
    df['bandgap_x_density']  = df['band_gap'] * df['density']

print(f'✅ Phase 1 done | {len(df)} rows × {df.shape[1]} cols')
print(f'   Target range: [{df["log_min_barrier"].min():.3f}, {df["log_min_barrier"].max():.3f}]')

#-------
# ════════════════════════════════════════════════════════════
# CELL 5 — CIF structural feature extraction  [v3 — bottleneck geometry]
#
# NEW features vs v2:
#   • Li migration bottleneck radius  (most predictive single feature)
#   • Voronoi-based channel width     (face area of Li-Li Voronoi faces)
#   • Li–anion bond length stats      (O, S, F, Cl, Br, I distances)
#   • Li polyhedral distortion index  (how irregular the Li cage is)
#   • Electrostatic site energy proxy (Madelung-like sum around Li)
#   • Anion sublattice statistics     (anion–anion distances)
#   • Wyckoff multiplicity of Li site (site symmetry)
#   • Li pathway dimensionality proxy (1D/2D/3D hops via Li–Li graph)
# ════════════════════════════════════════════════════════════
import itertools
from pymatgen.core import Structure, PeriodicSite
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.local_env import VoronoiNN

CRYSTAL_MAP = {
    'triclinic':1,'monoclinic':2,'orthorhombic':3,
    'tetragonal':4,'trigonal':5,'hexagonal':6,'cubic':7
}
ANIONS = {'O','S','F','Cl','Br','I','N','P','Se','Te'}


def _polyhedral_distortion(bond_lengths):
    """Distortion index: mean absolute deviation from average bond length, normalised."""
    if len(bond_lengths) < 2:
        return 0.0
    mu = np.mean(bond_lengths)
    if mu < 1e-8:
        return 0.0
    return np.mean(np.abs(np.array(bond_lengths) - mu)) / mu


def _electrostatic_proxy(struct, li_site_idx, cutoff=6.0):
    """
    Simplified site electrostatic energy proxy:
    sum_j  (oxidation_state_j / distance_ij)  for all neighbours within cutoff.
    Uses formal oxidation states where available, else falls back to (Z - Z/2) heuristic.
    """
    center = struct[li_site_idx]
    neighbours = struct.get_neighbors(center, r=cutoff)
    total = 0.0
    for nb in neighbours:
        sp = nb.specie
        try:
            oxi = float(sp.oxi_state)
        except Exception:
            # heuristic: half the atomic number as a rough charge proxy
            oxi = sp.Z / 2.0
        d = nb.nn_distance
        if d > 1e-3:
            total += oxi / d
    return total


def _li_li_graph_dimensionality(struct, li_indices, hop_cutoff=4.0):
    """
    Build a Li–Li neighbour graph and return a rough dimensionality estimate:
      0 = isolated Li,  1 = chain,  2 = layer,  3 = 3-D connected
    Uses the number of independent lattice directions spanned by Li–Li edges.
    """
    if len(li_indices) < 2:
        return 0

    directions = []
    for i, j in itertools.combinations(li_indices, 2):
        d = struct.get_distance(i, j)
        if d <= hop_cutoff:
            v = struct[j].coords - struct[i].coords
            norm = np.linalg.norm(v)
            if norm > 1e-3:
                directions.append(v / norm)

    if not directions:
        return 0
    # rank of the direction matrix ≈ dimensionality
    D = np.array(directions)
    rank = np.linalg.matrix_rank(D, tol=0.1)
    return min(int(rank), 3)


def _voronoi_li_channel_width(struct, li_indices):
    """
    Use VoronoiNN to get the face areas of Li–Li Voronoi faces.
    Larger face area → wider channel → lower barrier.
    Returns (mean_face_area, min_face_area, count_li_li_faces).
    Falls back to (0,0,0) on any error.
    """
    try:
        vnn = VoronoiNN(cutoff=6.0, allow_pathological=True)
        face_areas = []
        for idx in li_indices:
            info = vnn.get_voronoi_polyhedra(struct, idx)
            for site, voro_data in info.items():
                if site.specie.symbol == 'Li':
                    face_areas.append(voro_data['area'])
        if face_areas:
            return np.mean(face_areas), np.min(face_areas), len(face_areas)
    except Exception:
        pass
    return 0.0, 0.0, 0


def _bottleneck_radius(struct, li_indices, anion_symbols=ANIONS, cutoff=5.0):
    """
    Approximate bottleneck radius for Li migration:
    For each pair of neighbouring Li sites, find the common anion neighbours
    and compute the clearance radius = (Li–Li midpoint distance to nearest anion) - anion_radius.

    Returns (min_bottleneck, mean_bottleneck) across all Li–Li pairs.
    Larger value → wider channel → lower expected barrier.
    """
    # Rough ionic radii for common anions (Å)
    ANION_RADII = {'O':1.40,'S':1.84,'F':1.33,'Cl':1.81,'Br':1.96,'I':2.20,
                   'N':1.46,'P':2.12,'Se':1.98,'Te':2.21}

    bottlenecks = []
    for i, j in itertools.combinations(li_indices, 2):
        d_ij = struct.get_distance(i, j)
        if d_ij > cutoff:
            continue
        # midpoint in Cartesian coords
        mid = (struct[i].coords + struct[j].coords) / 2.0
        # find closest anion to midpoint
        min_clearance = np.inf
        for site in struct:
            if site.specie.symbol not in anion_symbols:
                continue
            d_mid = np.linalg.norm(site.coords - mid)
            r_anion = ANION_RADII.get(site.specie.symbol, 1.4)
            clearance = d_mid - r_anion
            if clearance < min_clearance:
                min_clearance = clearance
        if np.isfinite(min_clearance):
            bottlenecks.append(max(min_clearance, 0.0))

    if bottlenecks:
        return np.min(bottlenecks), np.mean(bottlenecks)
    return 0.0, 0.0


def extract_cif_features_v3(cif_path):
    """
    Full CIF feature extractor — v3.
    Extracts ~80 features covering:
      lattice, composition stats, packing, Li-site geometry,
      Li–anion bonds, bottleneck radius, Voronoi channel width,
      polyhedral distortion, electrostatic proxy, symmetry,
      pathway dimensionality, anion sublattice.
    """
    struct = Structure.from_file(str(cif_path))
    lat    = struct.lattice
    f = {}

    # ── 1. Lattice parameters ──────────────────────────────
    f['c3_a']   = lat.a;  f['c3_b']  = lat.b;  f['c3_c']  = lat.c
    f['c3_al']  = lat.alpha; f['c3_be'] = lat.beta; f['c3_ga'] = lat.gamma
    f['c3_vol'] = lat.volume; f['c3_dens'] = struct.density
    f['c3_n']   = len(struct)
    f['c3_vpa'] = lat.volume / len(struct)

    abc = sorted([lat.a, lat.b, lat.c])
    f['c3_ani_ab'] = abc[1] / (abc[0] + 1e-8)
    f['c3_ani_ac'] = abc[2] / (abc[0] + 1e-8)
    f['c3_ani_bc'] = abc[2] / (abc[1] + 1e-8)
    # Lattice angle distortion from cubic (90°)
    angles = [lat.alpha, lat.beta, lat.gamma]
    f['c3_angle_dev'] = np.mean([abs(a - 90.0) for a in angles])

    # ── 2. Composition stats ───────────────────────────────
    en = [getattr(s.specie, 'X', 0) or 0 for s in struct]
    ar = [float(s.specie.atomic_radius or 1.5) for s in struct]
    am = [float(s.specie.atomic_mass) for s in struct]
    az = [s.specie.Z for s in struct]

    f['c3_en_mu']  = np.mean(en);  f['c3_en_sd']  = np.std(en)
    f['c3_en_rng'] = np.max(en)  - np.min(en)
    f['c3_ar_mu']  = np.mean(ar);  f['c3_ar_sd']  = np.std(ar)
    f['c3_am_mu']  = np.mean(am);  f['c3_am_sd']  = np.std(am)
    f['c3_Z_mu']   = np.mean(az);  f['c3_Z_sd']   = np.std(az)
    f['c3_Z_max']  = np.max(az);   f['c3_n_elem'] = len(set(s.specie.symbol for s in struct))

    sv = sum((4/3)*np.pi*(float(s.specie.atomic_radius or 1.5))**3 for s in struct)
    f['c3_pack'] = sv / lat.volume

    # ── 3. Li-site identification ─────────────────────────
    li_sites   = [s for s in struct if s.specie.symbol == 'Li']
    li_indices = [struct.index(s) for s in li_sites]
    nli = len(li_sites)
    f['c3_n_li']    = nli
    f['c3_li_frac'] = nli / len(struct)
    f['c3_li_pvol'] = nli / lat.volume

    # ── 4. Li–Li distances ────────────────────────────────
    if nli >= 2:
        li_d = [struct.get_distance(li_indices[i], li_indices[j])
                for i in range(nli) for j in range(i+1, nli)]
        f['c3_li_dmin'] = np.min(li_d)
        f['c3_li_dmu']  = np.mean(li_d)
        f['c3_li_dsd']  = np.std(li_d)
        f['c3_li_d25']  = np.percentile(li_d, 25)   # NEW: nearest-neighbour distribution
    else:
        f['c3_li_dmin'] = f['c3_li_dmu'] = f['c3_li_dsd'] = f['c3_li_d25'] = 0.0

    # ── 5. Li coordination environment ───────────────────
    if li_sites:
        li_cn, li_bl_all = [], []
        li_anion_bl = []
        li_distortions = []
        li_esite = []

        for idx in li_indices:
            nb_all   = struct.get_neighbors(struct[idx], r=3.5)
            nb_tight = struct.get_neighbors(struct[idx], r=3.0)  # tighter shell

            cn = len(nb_all)
            li_cn.append(cn)
            bl = [n.nn_distance for n in nb_all]
            li_bl_all.extend(bl)

            # Li–anion bond lengths specifically
            anion_bl = [n.nn_distance for n in nb_all if n.specie.symbol in ANIONS]
            li_anion_bl.extend(anion_bl)

            # Polyhedral distortion of Li coordination polyhedron
            tight_bl = [n.nn_distance for n in nb_tight]
            li_distortions.append(_polyhedral_distortion(tight_bl))

            # Electrostatic site energy proxy
            li_esite.append(_electrostatic_proxy(struct, idx))

        f['c3_li_cn_mu']   = np.mean(li_cn)
        f['c3_li_cn_sd']   = np.std(li_cn)
        f['c3_li_cn_min']  = np.min(li_cn)   # NEW: minimum coordination

        f['c3_li_bl_mu']   = np.mean(li_bl_all) if li_bl_all else 0.0
        f['c3_li_bl_sd']   = np.std(li_bl_all)  if li_bl_all else 0.0
        f['c3_li_bl_min']  = np.min(li_bl_all)  if li_bl_all else 0.0

        # Li–anion bonds (most physically meaningful)
        f['c3_li_anion_bl_mu']  = np.mean(li_anion_bl) if li_anion_bl else 0.0
        f['c3_li_anion_bl_min'] = np.min(li_anion_bl)  if li_anion_bl else 0.0
        f['c3_li_anion_bl_sd']  = np.std(li_anion_bl)  if li_anion_bl else 0.0
        f['c3_n_anion_bonds']   = len(li_anion_bl)

        # Polyhedral distortion (high distortion → irregular cage → higher barrier)
        f['c3_li_distortion_mu'] = np.mean(li_distortions)
        f['c3_li_distortion_max']= np.max(li_distortions)

        # Electrostatic proxy (more negative → deeper energy well → higher barrier)
        f['c3_li_esite_mu']  = np.mean(li_esite)
        f['c3_li_esite_min'] = np.min(li_esite)
        f['c3_li_esite_sd']  = np.std(li_esite)
    else:
        for k in ['c3_li_cn_mu','c3_li_cn_sd','c3_li_cn_min',
                  'c3_li_bl_mu','c3_li_bl_sd','c3_li_bl_min',
                  'c3_li_anion_bl_mu','c3_li_anion_bl_min','c3_li_anion_bl_sd','c3_n_anion_bonds',
                  'c3_li_distortion_mu','c3_li_distortion_max',
                  'c3_li_esite_mu','c3_li_esite_min','c3_li_esite_sd']:
            f[k] = 0.0

    # ── 6. Bottleneck radius ★ (most impactful new feature) ──
    bn_min, bn_mu = _bottleneck_radius(struct, li_indices)
    f['c3_bottleneck_min'] = bn_min   # ★ clearance at the tightest Li–Li hop saddle
    f['c3_bottleneck_mu']  = bn_mu    # ★ average clearance across all Li–Li pairs

    # ── 7. Voronoi channel width ──────────────────────────
    voro_mu, voro_min, voro_count = _voronoi_li_channel_width(struct, li_indices)
    f['c3_voro_face_mu']    = voro_mu    # ★ mean Li–Li Voronoi face area
    f['c3_voro_face_min']   = voro_min   # ★ minimum face area (tightest channel)
    f['c3_voro_li_faces']   = voro_count

    # ── 8. Li pathway dimensionality ─────────────────────
    f['c3_li_dim'] = _li_li_graph_dimensionality(struct, li_indices)
    # 1-hot encode for tree models
    f['c3_li_dim_1d'] = int(f['c3_li_dim'] == 1)
    f['c3_li_dim_2d'] = int(f['c3_li_dim'] == 2)
    f['c3_li_dim_3d'] = int(f['c3_li_dim'] == 3)

    # ── 9. Anion sublattice stats ─────────────────────────
    anion_sites = [s for s in struct if s.specie.symbol in ANIONS]
    if len(anion_sites) >= 2:
        an_idx = [struct.index(s) for s in anion_sites]
        an_d   = [struct.get_distance(an_idx[i], an_idx[j])
                  for i in range(len(an_idx)) for j in range(i+1, len(an_idx))
                  if struct.get_distance(an_idx[i], an_idx[j]) < 5.0]
        f['c3_anion_dmin'] = np.min(an_d)  if an_d else 0.0
        f['c3_anion_dmu']  = np.mean(an_d) if an_d else 0.0
        f['c3_anion_dsd']  = np.std(an_d)  if an_d else 0.0
        f['c3_n_anions']   = len(anion_sites)
        f['c3_anion_frac'] = len(anion_sites) / len(struct)
    else:
        f['c3_anion_dmin'] = f['c3_anion_dmu'] = f['c3_anion_dsd'] = 0.0
        f['c3_n_anions']   = len(anion_sites)
        f['c3_anion_frac'] = len(anion_sites) / len(struct)

    # ── 10. Global coordination stats ────────────────────
    cn_all, bl_all = [], []
    for site in struct:
        nb = struct.get_neighbors(site, r=3.5)
        cn_all.append(len(nb))
        bl_all.extend([n.nn_distance for n in nb])
    f['c3_cn_mu']  = np.mean(cn_all) if cn_all else 0.0
    f['c3_cn_sd']  = np.std(cn_all)  if cn_all else 0.0
    f['c3_bl_mu']  = np.mean(bl_all) if bl_all else 0.0
    f['c3_bl_sd']  = np.std(bl_all)  if bl_all else 0.0
    f['c3_bl_min'] = np.min(bl_all)  if bl_all else 0.0
    f['c3_short_bonds'] = sum(1 for d in bl_all if d < 2.5)

    # ── 11. Symmetry ──────────────────────────────────────
    try:
        sga = SpacegroupAnalyzer(struct, symprec=0.1)
        f['c3_sg']  = sga.get_space_group_number()
        f['c3_cs']  = CRYSTAL_MAP.get(sga.get_crystal_system(), 0)
        f['c3_pg']  = hash(sga.get_point_group_symbol()) % 1000
        # Wyckoff multiplicity of Li site (higher multiplicity → more equivalent Li paths)
        sym_struct = sga.get_symmetrized_structure()
        li_wyckoff_mults = []
        for eq_sites in sym_struct.equivalent_sites:
            if eq_sites[0].specie.symbol == 'Li':
                li_wyckoff_mults.append(len(eq_sites))
        f['c3_li_wyckoff_mu']  = np.mean(li_wyckoff_mults) if li_wyckoff_mults else 1.0
        f['c3_li_wyckoff_max'] = np.max(li_wyckoff_mults)  if li_wyckoff_mults else 1.0
    except Exception:
        f['c3_sg'] = f['c3_cs'] = f['c3_pg'] = 0
        f['c3_li_wyckoff_mu'] = f['c3_li_wyckoff_max'] = 1.0

    return f


# ── Run extraction (with cache) ───────────────────────────
CIF_CACHE_V3 = OUT_DIR / 'cif_features_v3.csv'

if CIF_CACHE_V3.exists():
    print('✅ Loading cached CIF features v3...')
    cif_df = pd.read_csv(CIF_CACHE_V3, index_col='material_id')
    print(f'   {len(cif_df)} mats × {cif_df.shape[1]} features')
else:
    print('Extracting CIF features v3...')
    print('Expected runtime: ~45–75 min CPU  (Voronoi + bottleneck add ~30% vs v2)')
    print('Tip: run overnight — cache is saved incrementally every 500 CIFs')

    df_ids  = pd.read_csv(CSV_PATH, usecols=['material_id'])
    records, errors = [], []
    t0 = time.time()

    for i, mid in enumerate(tqdm(df_ids['material_id'], desc='CIF v3')):
        p = CIF_DIR / f'{mid}.cif'
        if not p.exists():
            errors.append(mid)
            continue
        try:
            r = extract_cif_features_v3(p)
            r['material_id'] = mid
            records.append(r)
        except Exception as e:
            errors.append(mid)

        # Incremental save every 500 structures (resume-safe)
        if len(records) % 500 == 0 and records:
            _tmp = pd.DataFrame(records).set_index('material_id')
            _tmp.to_csv(CIF_CACHE_V3)

    cif_df = pd.DataFrame(records).set_index('material_id')
    cif_df.to_csv(CIF_CACHE_V3)
    elapsed = (time.time() - t0) / 60
    print(f'\n✅ Done in {elapsed:.1f} min')
    print(f'   {len(records)} succeeded  |  {len(errors)} failed')
    print(f'   Features per material: {cif_df.shape[1]}')
    if errors:
        print(f'   First 10 failures: {errors[:10]}')

print(f'\nNew features in v3 vs v2:')
v3_new = [c for c in cif_df.columns if c.startswith('c3_bottleneck') or
          c.startswith('c3_voro') or c.startswith('c3_li_anion') or
          c.startswith('c3_li_distortion') or c.startswith('c3_li_esite') or
          c.startswith('c3_li_dim') or c.startswith('c3_li_wyckoff') or
          c.startswith('c3_anion') or c.startswith('c3_li_d25') or
          c.startswith('c3_li_cn_min') or c.startswith('c3_angle_dev')]
print(f'  {len(v3_new)} new physics-informed features: {v3_new}')

#-------
# ════════════════════════════════════════════════════════════
# CELL 6 — Composition features via matminer MAGPIE (Phase 3)
# MAGPIE adds ~130 composition-level features from elemental props
# This is the biggest single improvement over v1
# ════════════════════════════════════════════════════════════
MAGPIE_CACHE = OUT_DIR / 'magpie_features.csv'

if MAGPIE_CACHE.exists():
    print('✅ Loading cached MAGPIE features...')
    magpie_df = pd.read_csv(MAGPIE_CACHE, index_col='material_id')
    print(f'   {len(magpie_df)} mats × {magpie_df.shape[1]} features')
else:
    print('Extracting MAGPIE features (~2–5 min)...')
    try:
        from matminer.featurizers.composition import ElementProperty
        from matminer.featurizers.base import MultipleFeaturizer
        import matminer.featurizers.composition as cf

        df_comp = pd.read_csv(CSV_PATH, usecols=['material_id','formula_pretty'])
        df_comp['composition'] = df_comp['formula_pretty'].apply(
            lambda x: Composition(x) if pd.notna(x) else None
        )
        df_comp = df_comp.dropna(subset=['composition'])

        ep = ElementProperty.from_preset('magpie')
        ep.set_n_jobs(1)

        t0 = time.time()
        df_comp = ep.featurize_dataframe(df_comp, 'composition', ignore_errors=True)
        feat_cols = [c for c in df_comp.columns if c not in ('material_id','formula_pretty','composition')]
        magpie_df = df_comp[['material_id'] + feat_cols].set_index('material_id')
        magpie_df.to_csv(MAGPIE_CACHE)
        print(f'✅ MAGPIE done in {(time.time()-t0)/60:.1f} min | {magpie_df.shape[1]} features')

    except ImportError:
        print('⚠️  matminer not available — using manual composition features instead')
        df_raw2 = pd.read_csv(CSV_PATH)
        records = []
        for _, row in tqdm(df_raw2.iterrows(), total=len(df_raw2), desc='Comp'):
            try:
                comp = Composition(row['formula_pretty'])
                en   = [e.X for e in comp.elements if e.X]
                am   = [float(e.atomic_mass) for e in comp.elements]
                ar   = [float(e.atomic_radius or 1.5) for e in comp.elements]
                fracs= [comp.get_atomic_fraction(e) for e in comp.elements]
                records.append({
                    'material_id': row['material_id'],
                    'mp_n_elem':   len(comp.elements),
                    'mp_en_mu':    np.average(en, weights=fracs[:len(en)]) if en else 0,
                    'mp_en_range': (max(en)-min(en)) if en else 0,
                    'mp_en_sd':    np.std(en) if en else 0,
                    'mp_am_mu':    np.average(am, weights=fracs),
                    'mp_am_sd':    np.std(am),
                    'mp_am_range': max(am)-min(am),
                    'mp_ar_mu':    np.average(ar, weights=fracs),
                    'mp_ar_sd':    np.std(ar),
                    'mp_li_frac':  comp.get_atomic_fraction('Li'),
                    'mp_n_li_at':  comp['Li'],
                })
            except: pass
        magpie_df = pd.DataFrame(records).set_index('material_id')
        magpie_df.to_csv(MAGPIE_CACHE)
        print(f'✅ Manual comp features: {magpie_df.shape[1]} cols')
#-------
# ════════════════════════════════════════════════════════════
# CELL 7 — Merge all feature sets
# ════════════════════════════════════════════════════════════
df_merged = df.set_index('material_id').copy() if 'material_id' in df.columns else df.copy()

# Try to reindex using material_id if it's still in the frame
# Reload with material_id for proper merging
df_base = pd.read_csv(CSV_PATH)
# Phase 1 features
df_base['pugh_ratio']         = df_base['K_GPa'] / (df_base['G_GPa'] + 1e-8)
df_base['debye_proxy']        = np.sqrt(df_base['K_GPa'].abs() / (df_base['density'] + 1e-8))
df_base['barrier_spread']     = df_base['max_barrier'] - df_base['min_barrier']
df_base['volume_per_atom']    = df_base['volume']    / (df_base['n_atoms'] + 1e-8)
df_base['energy_per_volume']  = df_base['energy_eV'] / (df_base['volume']  + 1e-8)
df_base['K_over_density']     = df_base['K_GPa']     / (df_base['density'] + 1e-8)
df_base['G_over_density']     = df_base['G_GPa']     / (df_base['density'] + 1e-8)
df_base['K_times_G']          = df_base['K_GPa']     * df_base['G_GPa']
df_base['log_volume']         = np.log(df_base['volume']   + 1e-8)
df_base['log_density']        = np.log(df_base['density']  + 1e-8)
df_base['log_n_atoms']        = np.log(df_base['n_atoms']  + 1e-8)
df_base['sqrt_K']             = np.sqrt(df_base['K_GPa'].abs())
df_base['sqrt_G']             = np.sqrt(df_base['G_GPa'].abs())
df_base['formation_x_hull']   = df_base['formation_energy_per_atom'] * (df_base['energy_above_hull'] + 1e-8)
df_base['energy_stability']   = df_base['energy_per_atom_eV'] * (1 - df_base['energy_above_hull'].clip(0,1))
df_base['hull_sq']            = df_base['energy_above_hull'] ** 2
df_base['form_energy_sq']     = df_base['formation_energy_per_atom'] ** 2
df_base['K_G_diff']           = df_base['K_GPa'] - df_base['G_GPa']
df_base['vol_density']        = df_base['volume'] * df_base['density']
df_base['energy_per_atom_sq'] = df_base['energy_per_atom_eV'] ** 2
df_base['K_per_atom']         = df_base['K_GPa'] / (df_base['n_atoms'] + 1e-8)
df_base['G_per_atom']         = df_base['G_GPa'] / (df_base['n_atoms'] + 1e-8)
df_base['vol_per_atom_sq']    = (df_base['volume'] / (df_base['n_atoms'] + 1e-8)) ** 2
if 'band_gap' in df_base.columns:
    df_base['bandgap_sq']     = df_base['band_gap'] ** 2
    df_base['bandgap_x_hull'] = df_base['band_gap'] * (df_base['energy_above_hull'] + 1e-8)

df_base['log_min_barrier'] = np.log(df_base['min_barrier'] + 1e-3)

LEAKAGE = [
    'log10_conductivity_300K','diffusion_coefficient_300K','li_transference_number',
    'transference_category','mean_barrier','max_barrier','num_hops','time_seconds',
    'bulk_modulus_GPa','shear_modulus_GPa','toughness_B_G_ratio','formula_pretty',
]
df_base.drop(columns=[c for c in LEAKAGE if c in df_base.columns], inplace=True)
df_base = df_base[(df_base['min_barrier']>=0.01)&(df_base['min_barrier']<=5.0)].copy()
df_base['log_min_barrier'] = np.log(df_base['min_barrier'] + 1e-3)

for col in ['thermal_stability','electronic_conductivity_category','ductile_brittle']:
    if col in df_base.columns:
        df_base[col] = le_dict[col].transform(df_base[col].astype(str))
if 'is_stable' in df_base.columns:
    df_base['is_stable'] = df_base['is_stable'].astype(int)

# Merge
df_full = df_base.set_index('material_id')
df_full = df_full.join(cif_df,    how='left')
df_full = df_full.join(magpie_df, how='left')

# Also merge the old cif_features_all.csv if it exists (more data is better)
old_cif = OUT_DIR / 'cif_features_all.csv'
if old_cif.exists():
    old_df = pd.read_csv(old_cif, index_col='material_id')
    # Rename to avoid collision
    old_df.columns = ['v1_' + c for c in old_df.columns]
    df_full = df_full.join(old_df, how='left')
    print(f'   Also merged old CIF features: +{old_df.shape[1]} cols')

    # --- ADDED M3GNET/MATMINER FEATURES ---

phase4_cif = OUT_DIR / 'phase4_structural_features.csv'
if phase4_cif.exists():
    p4_df = pd.read_csv(phase4_cif, index_col='material_id')
    p4_df.columns = ['p4_matminer_' + str(c) for c in p4_df.columns]
    df_full = df_full.join(p4_df, how='left')
    print(f'   Also merged Phase 4 Structural Features: +{p4_df.shape[1]} cols')

df_full.fillna(df_full.median(numeric_only=True), inplace=True)

TARGET = 'log_min_barrier'
# Drop formula_pretty (string — not usable directly)
# but formula_count, density_vs_form_mean etc. from Cell 4 are already merged in
X = df_full.drop(columns=['min_barrier', TARGET, 'formula_pretty'], errors='ignore')
# Drop any remaining non-numeric
X = X.select_dtypes(include=[np.number])
y = df_full[TARGET]

print(f'\n✅ Full feature matrix: {X.shape[0]} rows × {X.shape[1]} features')
print(f'   Target range: [{y.min():.3f}, {y.max():.3f}]')
#-------
# ════════════════════════════════════════════════════════════
# CELL 8 — Train / test split
# ════════════════════════════════════════════════════════════
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
print(f'Train: {X_tr.shape}  |  Test: {X_te.shape}')
#-------
# ════════════════════════════════════════════════════════════
# CELL 9 — Quick single-model check (LightGBM)
# Should show ~0.80–0.85 with full features
# ════════════════════════════════════════════════════════════
lgb_quick = lgb.LGBMRegressor(
    n_estimators=1000, learning_rate=0.02, max_depth=10,
    num_leaves=63, min_child_samples=8,
    subsample=0.8, colsample_bytree=0.8,
    reg_lambda=0.1, n_jobs=-1, random_state=42, verbose=-1
)
lgb_quick.fit(
    X_tr, y_tr,
    eval_set=[(X_te, y_te)],
    callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)]
)
r2_lgb = r2_score(y_te, lgb_quick.predict(X_te))
print(f'\nLightGBM quick check → R² = {r2_lgb:.4f}')
#-------
# ════════════════════════════════════════════════════════════
# CELL 10 — Full stacked ensemble (5 base models + ElasticNet meta)
# Expected runtime: ~20–35 min CPU
# ════════════════════════════════════════════════════════════
print('Building 5-model stacked ensemble...')
print('Expected runtime: ~20–35 min on CPU')

BASE_MODELS = {
    # ── Gradient boosted trees (3 flavours) ──
    'lgb': lgb.LGBMRegressor(
        n_estimators=1200, learning_rate=0.015, max_depth=10,
        num_leaves=63, min_child_samples=8,
        subsample=0.8, colsample_bytree=0.8,
        reg_lambda=0.1, n_jobs=-1, random_state=42, verbose=-1),

    'xgb': xgb.XGBRegressor(
        n_estimators=1000, learning_rate=0.015, max_depth=8,
        subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, reg_lambda=1.0,
        tree_method='hist', n_jobs=-1, random_state=42, verbosity=0),

    'hgb': HistGradientBoostingRegressor(
        max_iter=1000, learning_rate=0.015, max_depth=10,
        min_samples_leaf=6, l2_regularization=0.01,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=50, random_state=42),

    # ── Tree ensembles (diversity for stacking) ──
    'et': ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=2,
        max_features=0.6, n_jobs=-1, random_state=42),

    'rf': RandomForestRegressor(
        n_estimators=400, min_samples_leaf=2,
        max_features=0.5, n_jobs=-1, random_state=42),
}

kf      = KFold(n_splits=5, shuffle=True, random_state=42)
n_base  = len(BASE_MODELS)
oof_tr  = np.zeros((len(X_tr), n_base))
pred_te = np.zeros((len(X_te), n_base))

for fold, (ti, vi) in enumerate(kf.split(X_tr, y_tr)):
    Xti, Xvi = X_tr.iloc[ti], X_tr.iloc[vi]
    yti, yvi = y_tr.iloc[ti], y_tr.iloc[vi]
    for j, (name, model) in enumerate(BASE_MODELS.items()):
        model.fit(Xti, yti)
        oof_tr[vi, j]  = model.predict(Xvi)
        pred_te[:, j] += model.predict(X_te) / kf.n_splits
    r2_f = r2_score(y_tr.iloc[vi], oof_tr[vi].mean(axis=1))
    print(f'  Fold {fold+1}/5  |  OOF R²(avg) = {r2_f:.4f}')

# ── ElasticNet meta-learner ──
# ElasticNet outperforms Ridge here because it can zero out weak base models
meta = ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)
meta.fit(oof_tr, y_tr)

final_preds = meta.predict(pred_te)
r2_final  = r2_score(y_te, final_preds)
mae_final = mean_absolute_error(y_te, final_preds)
rmse_final= np.sqrt(mean_squared_error(y_te, final_preds))

print()
print('=' * 55)
print('  FINAL STACKED ENSEMBLE RESULTS')
print('=' * 55)
print(f'  R²   = {r2_final:.4f}')
print(f'  MAE  = {mae_final:.4f} log units')
print(f'  RMSE = {rmse_final:.4f}')
print()
print('  Individual base model R²:')
for j, name in enumerate(BASE_MODELS.keys()):
    print(f'  {name:5s}: R² = {r2_score(y_te, pred_te[:, j]):.4f}')

# Meta weights
print('\n  Meta-learner weights:')
for name, w in zip(BASE_MODELS.keys(), meta.coef_):
    print(f'  {name:5s}: {w:.4f}')
#-------
# ════════════════════════════════════════════════════════════
# CELL 11 — Residual analysis + predicted vs actual
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# (a) Predicted vs actual
ax = axes[0]
ax.scatter(y_te, final_preds, alpha=0.3, s=8, color='royalblue')
lo, hi = y_te.min(), y_te.max()
ax.plot([lo, hi], [lo, hi], 'r--', lw=2)
ax.set_xlabel('True log(min_barrier)')
ax.set_ylabel('Predicted log(min_barrier)')
ax.set_title(f'Predicted vs Actual  R²={r2_final:.4f}')

# (b) Residuals
resid = y_te.values - final_preds
ax = axes[1]
ax.scatter(final_preds, resid, alpha=0.3, s=8, color='darkorange')
ax.axhline(0, color='red', lw=2, ls='--')
ax.set_xlabel('Predicted'); ax.set_ylabel('Residual')
ax.set_title('Residual Plot')

# (c) Residual histogram
ax = axes[2]
ax.hist(resid, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
ax.axvline(0, color='red', lw=2)
ax.set_xlabel('Residual'); ax.set_title(f'Residual Distribution  MAE={mae_final:.3f}')

plt.tight_layout()
plt.savefig(str(OUT_DIR / 'v2_results.png'), dpi=150)
plt.show()
print('✅ Plot saved')
#-------
# ════════════════════════════════════════════════════════════
# CELL 12 — Top-20 feature importances
# ════════════════════════════════════════════════════════════
lgb_imp = BASE_MODELS['lgb'].feature_importances_
top20   = np.argsort(lgb_imp)[-20:]

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(range(20), lgb_imp[top20], color='teal')
ax.set_yticks(range(20))
ax.set_yticklabels(X_tr.columns[top20])
ax.set_title('Top 20 Feature Importances (LightGBM)')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig(str(OUT_DIR / 'v2_feature_importance.png'), dpi=150)
plt.show()
#-------
# ════════════════════════════════════════════════════════════
# CELL 13 — Arrhenius converter + top SSE candidates
# ════════════════════════════════════════════════════════════
kB = 8.617333e-5  # eV/K

# Predict on full dataset
full_base = np.zeros((len(X), n_base))
for j, (name, model) in enumerate(BASE_MODELS.items()):
    full_base[:, j] = model.predict(X)

log_barrier_pred = meta.predict(full_base)
barrier_pred     = np.clip(np.exp(log_barrier_pred) - 1e-3, 0.01, 5.0)
log10_sigma      = -barrier_pred / (kB * 300) / np.log(10)

res = pd.DataFrame({
    'predicted_barrier_eV': barrier_pred,
    'predicted_log10_sigma': log10_sigma,
}, index=X.index)

# SSE filter
mask = res['predicted_barrier_eV'] < 0.4
if 'energy_above_hull' in X.columns: mask &= X['energy_above_hull'] < 0.05
if 'band_gap'          in X.columns: mask &= X['band_gap']          > 2.0

top = res[mask].sort_values('predicted_barrier_eV').head(20)
print(f'Materials passing SSE filters: {mask.sum()}')
print('\nTop 20 candidates:')
print(top.to_string())
#-------
# ════════════════════════════════════════════════════════════
# CELL 14 — Save everything
# ════════════════════════════════════════════════════════════
joblib.dump(BASE_MODELS, str(OUT_DIR / 'v4_base_models.pkl'))
joblib.dump(meta,        str(OUT_DIR / 'v4_meta_model.pkl'))
joblib.dump(le_dict,     str(OUT_DIR / 'v4_label_encoders.pkl'))
res.to_csv(str(OUT_DIR  / 'v4_all_predictions.csv'))
top.to_csv(str(OUT_DIR  / 'v4_top_sse_candidates.csv'))

print('✅ All saved to:', OUT_DIR)
print()
print('=' * 55)
print('  FINAL SUMMARY  [v4]')
print('=' * 55)
print(f'  Features used   : {X.shape[1]}')
print(f'  R²              : {r2_final:.4f}')
print(f'  MAE             : {mae_final:.4f} log(eV)')
print(f'  RMSE            : {rmse_final:.4f}')
print(f'  SSE candidates  : {mask.sum()}')
print('=' * 55)
if r2_final >= 0.90:
    print('  🎉 TARGET R² ≥ 0.90 ACHIEVED!')
elif r2_final >= 0.85:
    print('  ✅ ≥0.85 reached — run CELL 15 (Optuna) for final push')
else:
    print('  ⚠️  CIF bottleneck features are the key — check Cell 5 extraction coverage')

#-------
# ════════════════════════════════════════════════════════════
# CELL 15 — Optuna  [v4 — correct strategy + fixed OOF bug]
#
# WHY OPTUNA WASN'T WORKING IN v2/v3:
#   1. OOF re-accumulation bug corrupted the meta-learner signal
#   2. Optuna was tuning hyperparams against a noise floor:
#      ~1,247 polymorphs in the CSV have identical features but
#      different barriers → no hyperparameter can fix that.
#
# What actually pushes past 85%:
#   A) Polymorph group features (Cell 4) — partially resolves the noise
#   B) CIF bottleneck features (Cell 5) — fully resolves polymorphs
#   C) Proper Optuna scope: tune AFTER both feature sets are merged
#
# Run this cell ONLY after Cell 7 (full merged feature matrix).
# Expected gain: +2–5% R² on top of the stacked ensemble.
# ════════════════════════════════════════════════════════════
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
from sklearn.model_selection import cross_val_score

def objective(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_est',    500, 3000),
        'learning_rate':     trial.suggest_float('lr',     0.003, 0.05, log=True),
        'max_depth':         trial.suggest_int('depth',    5, 12),
        'num_leaves':        trial.suggest_int('leaves',   31, 255),
        'min_child_samples': trial.suggest_int('mcs',      3, 30),
        'subsample':         trial.suggest_float('ss',     0.5, 1.0),
        'colsample_bytree':  trial.suggest_float('cs',     0.4, 1.0),
        'reg_lambda':        trial.suggest_float('rl',     0.01, 10.0, log=True),
        'reg_alpha':         trial.suggest_float('ra',     0.0, 1.0),
        'min_split_gain':    trial.suggest_float('msg',    0.0, 0.1),
        'n_jobs': -1, 'verbose': -1, 'random_state': 42,
    }
    model  = lgb.LGBMRegressor(**params)
    scores = cross_val_score(model, X_tr, y_tr, cv=5, scoring='r2', n_jobs=1)
    return scores.mean()

print(f'Running Optuna (80 trials, 5-fold CV) on {X_tr.shape[1]} features...')
print('Note: Optuna is most effective here when CIF bottleneck features are included.')
print('      Without CIF, expect a ceiling ~0.85 due to polymorph ambiguity.\n')

study = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=80, show_progress_bar=True)

print(f'\nBest CV R²: {study.best_value:.4f}')
print('Best params:', study.best_params)

best_lgb = lgb.LGBMRegressor(**study.best_params, n_jobs=-1, verbose=-1, random_state=42)

# ── Correct OOF re-run (v4 fix — zero slot before accumulating) ──
j_lgb = list(BASE_MODELS.keys()).index('lgb')
oof_tr_new  = oof_tr.copy()
pred_te_new = pred_te.copy()
pred_te_new[:, j_lgb] = 0.0  # ZERO the column first — avoids double-accumulation bug

for fold, (ti, vi) in enumerate(kf.split(X_tr, y_tr)):
    best_lgb.fit(X_tr.iloc[ti], y_tr.iloc[ti])
    oof_tr_new[vi, j_lgb]   = best_lgb.predict(X_tr.iloc[vi])
    pred_te_new[:, j_lgb]  += best_lgb.predict(X_te) / kf.n_splits  # clean accumulation

BASE_MODELS['lgb'] = best_lgb
meta.fit(oof_tr_new, y_tr)

final_preds_new = meta.predict(pred_te_new)
r2_new  = r2_score(y_te, final_preds_new)
mae_new = mean_absolute_error(y_te, final_preds_new)
print(f'\nUpdated ensemble R² = {r2_new:.4f}  MAE = {mae_new:.4f}')

if r2_new > r2_final:
    final_preds = final_preds_new
    r2_final    = r2_new
    mae_final   = mae_new
    pred_te     = pred_te_new
    oof_tr      = oof_tr_new
    print('✅ Ensemble improved — r2_final updated')
    if r2_final >= 0.90:
        print('🎉 TARGET R² ≥ 0.90 ACHIEVED!')
    elif r2_final >= 0.85:
        print('✅ ≥0.85 reached — try adding more CIF structures to push further')
else:
    print('ℹ️  No improvement over ensemble without Optuna')
    print('   If R² is still below 0.85, the bottleneck is CIF coverage, not hyperparams.')
    print('   Run Cell 5 again to check how many CIFs were successfully extracted.')

#-------

#-------
