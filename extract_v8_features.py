#!/usr/bin/env python3
import os
import math
import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from pymatgen.core import Structure
try:
    from pymatgen.core.local_env import CrystalNN
except ImportError:
    from pymatgen.analysis.local_env import CrystalNN
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

try:
    from pymatgen.analysis.dimensionality import get_dimensionality_larsen
    from pymatgen.analysis.graphs import StructureGraph
    HAVE_DIMENSIONALITY = True
except Exception:
    HAVE_DIMENSIONALITY = False

# Copying the good extraction logic from predict_ionic_conductivity.py

def _bond_geometry_stats(structure: Structure, angle_site_cap: int = 60, anion_pair_cap: int = 200) -> dict:
    if not structure.is_ordered:
        return {}
    try:
        cnn = CrystalNN()
    except Exception:
        cnn = None

    is_li = [site.specie.symbol == "Li" for site in structure]

    def is_anion_site(site) -> bool:
        sp = site.specie
        x = getattr(sp, "X", float("nan"))
        return sp.symbol not in ("Li", "H") and x == x and x >= 2.0

    all_cn, all_bl, li_cn, li_bl, li_anion_bl, angle_devs = [], [], [], [], [], []
    n_short = n_long = 0
    SHORT_FACTOR, LONG_CUTOFF = 0.6, 3.5

    for i, site in enumerate(structure):
        nbs = None
        if cnn is not None:
            try:
                nbs = cnn.get_nn_info(structure, i)
            except Exception:
                nbs = None
        if not nbs:
            try:
                nbs = [{"site": nb} for nb in structure.get_neighbors(site, 3.5)]
            except Exception:
                continue
        cn = len(nbs)
        if cn == 0:
            continue
        all_cn.append(cn)
        for nb in nbs:
            nb_site = nb["site"]
            d = float(np.linalg.norm(np.array(site.coords) - np.array(nb_site.coords)))
            all_bl.append(d)
            r1 = getattr(site.specie, "atomic_radius", None) or 1.0
            r2 = getattr(nb_site.specie, "atomic_radius", None) or 1.0
            if d < SHORT_FACTOR * (r1 + r2):
                n_short += 1
            if d > LONG_CUTOFF:
                n_long += 1
            if is_li[i]:
                li_bl.append(d)
                x = getattr(nb_site.specie, "X", float("nan"))
                if nb_site.specie.symbol not in ("Li", "H") and x == x and x >= 2.0:
                    li_anion_bl.append(d)
        if is_li[i]:
            li_cn.append(cn)

    def mu_sd(vals):
        if not vals:
            return float("nan"), float("nan")
        a = np.array(vals, float)
        return float(a.mean()), float(a.std())

    out = {}
    cn_mu, cn_sd = mu_sd(all_cn)
    bl_mu, bl_sd = mu_sd(all_bl)
    out.update({"cn_mu": cn_mu, "cn_sd": cn_sd, "bl_mu": bl_mu, "bl_sd": bl_sd,
                "short_bonds": float(n_short), "long_bonds": float(n_long)})
    if li_cn:
        lm, ls = mu_sd(li_cn)
        out.update({"li_cn_mu": lm, "li_cn_sd": ls, "li_cn_min": float(min(li_cn))})
    if li_bl:
        lbm, lbs = mu_sd(li_bl)
        out.update({"li_bl_mu": lbm, "li_bl_sd": lbs})
        if lbm:
            out["li_distortion_mu"] = lbs / lbm
            out["li_distortion_max"] = (max(li_bl) - lbm) / lbm
    if li_anion_bl:
        lam, las = mu_sd(li_anion_bl)
        out.update({"li_anion_bl_mu": lam, "li_anion_bl_sd": las})

    anion_idx = [i for i, s in enumerate(structure) if is_anion_site(s)]
    n_anions = len(anion_idx)
    out["n_anions"] = float(n_anions)
    out["anion_frac"] = n_anions / max(structure.num_sites, 1)

    return {k: v for k, v in out.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}

def _wyckoff_stats(structure: Structure) -> dict:
    if not structure.is_ordered:
        return {}
    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        dataset = sga.get_symmetry_dataset()
        equiv = dataset.equivalent_atoms if hasattr(dataset, "equivalent_atoms") else dataset["equivalent_atoms"]
    except Exception:
        return {}
    mult = {}
    for eq in equiv:
        mult[int(eq)] = mult.get(int(eq), 0) + 1
    li_mults = [float(mult[int(equiv[i])]) for i, site in enumerate(structure) if site.specie.symbol == "Li"]
    if not li_mults:
        return {}
    return {"li_wyckoff_mu": float(np.mean(li_mults)), "li_wyckoff_max": float(max(li_mults))}

def _li_dimensionality(structure: Structure, cutoff: float = 4.0) -> dict:
    if not HAVE_DIMENSIONALITY or not structure.is_ordered:
        return {}
    li_indices = [i for i, s in enumerate(structure) if s.specie.symbol == "Li"]
    if len(li_indices) < 2:
        return {}
    try:
        sub = Structure.from_sites([structure[i] for i in li_indices])
        sg = StructureGraph.from_empty_graph(sub, name="li-net")
        for i in range(len(sub)):
            for nb in sub.get_neighbors(sub[i], cutoff):
                j = nb.index
                if j <= i: continue
                sg.add_edge(i, j, to_jimage=nb.image, warn_duplicates=False)
        dim = int(get_dimensionality_larsen(sg))
    except Exception:
        return {}
    dim = max(0, min(3, dim))
    return {"li_dim": float(dim), "li_dim_1d": float(dim == 1),
            "li_dim_2d": float(dim == 2), "li_dim_3d": float(dim == 3)}

def process_cif(cif_path):
    try:
        struct = Structure.from_file(cif_path)
        feats = {}
        feats.update(_bond_geometry_stats(struct))
        feats.update(_wyckoff_stats(struct))
        feats.update(_li_dimensionality(struct))
        feats['material_id'] = Path(cif_path).stem
        return feats
    except Exception as e:
        return {'material_id': Path(cif_path).stem, 'error': str(e)}

def main():
    print("Loading dataset...")
    df = pd.read_csv('datasets/v5_merged_training_dataset.csv')
    mat_ids = set(df['material_id'].dropna().astype(str))

    search_dirs = [
        'cif_files', 'cifs', 
        r'Ionic_Conductivity_Pipeline\data\cifs', 
        r'docs\patent\IonCast_Project\01_raw_data\cif', 
        r'_Archive_Old_Files\Matterverse\cif_all'
    ]

    print("Locating CIFs...")
    cif_paths = []
    found = set()
    for d in search_dirs:
        if not os.path.exists(d): continue
        for f in os.listdir(d):
            if f.endswith('.cif'):
                m_id = f.replace('.cif', '')
                if m_id in mat_ids and m_id not in found:
                    found.add(m_id)
                    cif_paths.append(os.path.join(d, f))

    print(f"Found {len(cif_paths)} CIFs. Extracting features...")
    
    with Pool(processes=os.cpu_count()) as pool:
        results = list(tqdm(pool.imap(process_cif, cif_paths), total=len(cif_paths)))

    feats_df = pd.DataFrame(results)
    if 'error' in feats_df.columns:
        print(f"Failed extractions: {feats_df['error'].notna().sum()}")
        feats_df = feats_df.drop(columns=['error'])
    
    # Merge with original
    final_df = df.merge(feats_df, on='material_id', how='left')
    out_path = 'datasets/v8_training_dataset.csv'
    final_df.to_csv(out_path, index=False)
    print(f"Saved merged dataset to {out_path} with {final_df.shape[1]} columns.")

if __name__ == "__main__":
    main()
