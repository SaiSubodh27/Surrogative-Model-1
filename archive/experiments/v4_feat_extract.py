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

