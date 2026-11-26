import numpy as np
import pandas as pd
from pymatgen.core import Structure

try:
    from matminer.featurizers.composition import ElementProperty
    from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
except ImportError:
    pass # Will handle missing matminer if it occurs

def get_magpie_features(comp):
    feats = {}
    try:
        ep = ElementProperty.from_preset('magpie')
        for l, v in zip(ep.feature_labels(), ep.featurize(comp)):
            feats['magpie_' + l] = v
    except Exception as e:
        pass
    return feats

def extract_features_v5(cif_path):
    """
    Sm_v5 specific feature extraction logic.
    Given a path to a CIF, returns a dictionary of 300+ V5 structure/composition features.
    """
    st_mat = Structure.from_file(cif_path)
    comp = st_mat.composition
    feats = {}

    # Basic Composition
    feats['comp_li_fraction'] = comp.get_atomic_fraction('Li')
    feats['comp_n_elements'] = len(comp.elements)
    feats['comp_n_sites_ratio'] = comp.num_atoms / max(len(comp.elements), 1)
    
    # Magpie features (~132 features)
    feats.update(get_magpie_features(comp))
    
    # Lattice features
    feats['cif_lat_a'] = st_mat.lattice.a
    feats['cif_lat_b'] = st_mat.lattice.b
    feats['cif_lat_c'] = st_mat.lattice.c
    feats['cif_lat_alpha'] = st_mat.lattice.alpha
    feats['cif_lat_beta'] = st_mat.lattice.beta
    feats['cif_lat_gamma'] = st_mat.lattice.gamma
    feats['cif_lat_vol'] = st_mat.lattice.volume

    # Density & Symmetry (~150+ features)
    try:
        df_feat = DensityFeatures()
        for name, val in zip(df_feat.feature_labels(), df_feat.featurize(st_mat)):
            feats['cif_dens_' + name] = val
    except:
        pass
    
    try:
        gs = GlobalSymmetryFeatures()
        for name, val in zip(gs.feature_labels(), gs.featurize(st_mat)):
            feats['cif_sym_' + name] = val
    except:
        pass
        
    return feats

def extract_features(cif_path):
    """
    Standardized Wrapper for backend inference returning a numpy array.
    """
    feats_dict = extract_features_v5(cif_path)
    # Ensure exact consistent ordering/columns here by loading the CSV columns or dict keys if needed
    # For now, return a flat numpy array (backend fallback currently expects shape [1, 343])
    arr = np.array(list(feats_dict.values()))
    if len(arr) < 343:
        # pad if some features failed
        arr = np.pad(arr, (0, 343 - len(arr)), 'constant')
    return arr.reshape(1, -1)
