# ════════════════════════════════════════════════════════════
# CELL 12 — Phase 4: Rich structural features
# Captures ~40 physics-informed features per material
# CPU-only, no matgl/DGL required.
# ════════════════════════════════════════════════════════════

FEAT_CSV = str(OUTPUT_DIR / 'phase4_structural_features.csv')

CRYSTAL_SYSTEM_MAP = {
    'triclinic':1,'monoclinic':2,'orthorhombic':3,
    'tetragonal':4,'trigonal':5,'hexagonal':6,'cubic':7
}

def extract_rich_features(cif_path):
    struct = Structure.from_file(cif_path)
    lat    = struct.lattice
    feats  = {}

    feats['r4_lat_a']      = lat.a
    feats['r4_lat_b']      = lat.b
    feats['r4_lat_c']      = lat.c
    feats['r4_lat_alpha']  = lat.alpha
    feats['r4_lat_beta']   = lat.beta
    feats['r4_lat_gamma']  = lat.gamma
    feats['r4_lat_vol']    = lat.volume
    feats['r4_density']    = struct.density
    feats['r4_n_sites']    = len(struct)
    feats['r4_vol_per_site'] = lat.volume / len(struct)

    abc = sorted([lat.a, lat.b, lat.c])
    feats['r4_aniso_ab']   = abc[1] / (abc[0] + 1e-8)
    feats['r4_aniso_ac']   = abc[2] / (abc[0] + 1e-8)
    feats['r4_aniso_bc']   = abc[2] / (abc[1] + 1e-8)

    en_vals = [getattr(s.specie, 'X', 0) or 0 for s in struct]
    ar_vals = [float(s.specie.atomic_radius or 1.5) for s in struct]
    am_vals = [float(s.specie.atomic_mass) for s in struct]
    an_vals = [s.specie.Z for s in struct]

    feats['r4_en_mean']    = float(np.mean(en_vals))
    feats['r4_en_std']     = float(np.std(en_vals))
    feats['r4_en_max']     = float(np.max(en_vals))
    feats['r4_en_min']     = float(np.min(en_vals))
    feats['r4_en_range']   = feats['r4_en_max'] - feats['r4_en_min']

    feats['r4_radius_mean']= float(np.mean(ar_vals))
    feats['r4_radius_std'] = float(np.std(ar_vals))

    feats['r4_mass_mean']  = float(np.mean(am_vals))
    feats['r4_mass_std']   = float(np.std(am_vals))

    feats['r4_Z_mean']     = float(np.mean(an_vals))
    feats['r4_Z_std']      = float(np.std(an_vals))
    feats['r4_Z_max']      = float(np.max(an_vals))
    feats['r4_n_elements'] = len(set(s.specie.symbol for s in struct))

    sphere_vol = sum((4/3)*np.pi*(float(s.specie.atomic_radius or 1.5))**3 for s in struct)
    feats['r4_packing']    = sphere_vol / lat.volume

    # Li-specific descriptors
    li_sites  = [s for s in struct if s.specie.symbol == 'Li']
    n_li      = len(li_sites)
    feats['r4_n_li']       = n_li
    feats['r4_li_frac']    = n_li / len(struct)
    feats['r4_li_per_vol'] = n_li / lat.volume

    if n_li >= 2:
        li_dists = []
        for i, s1 in enumerate(li_sites):
            for s2 in li_sites[i+1:]:
                d = struct.get_distance(struct.index(s1), struct.index(s2))
                li_dists.append(d)
        feats['r4_li_dist_min']  = float(np.min(li_dists))
        feats['r4_li_dist_mean'] = float(np.mean(li_dists))
        feats['r4_li_dist_std']  = float(np.std(li_dists))
    else:
        feats['r4_li_dist_min']  = 0.0
        feats['r4_li_dist_mean'] = 0.0
        feats['r4_li_dist_std']  = 0.0

    if li_sites:
        li_cn_vals = []
        li_bl_vals = []
        for s in li_sites:
            idx = struct.index(s)
            nb  = struct.get_neighbors(struct[idx], r=3.5)
            li_cn_vals.append(len(nb))
            li_bl_vals.extend([n.nn_distance for n in nb])
        feats['r4_li_cn_mean']   = float(np.mean(li_cn_vals))
        feats['r4_li_cn_std']    = float(np.std(li_cn_vals))
        feats['r4_li_bl_mean']   = float(np.mean(li_bl_vals)) if li_bl_vals else 0.0
        feats['r4_li_bl_std']    = float(np.std(li_bl_vals))  if li_bl_vals else 0.0
    else:
        feats['r4_li_cn_mean']   = 0.0
        feats['r4_li_cn_std']    = 0.0
        feats['r4_li_bl_mean']   = 0.0
        feats['r4_li_bl_std']    = 0.0

    cn_all, bl_all = [], []
    for i, site in enumerate(struct):
        nb = struct.get_neighbors(site, r=3.5)
        cn_all.append(len(nb))
        bl_all.extend([n.nn_distance for n in nb])

    feats['r4_cn_mean']    = float(np.mean(cn_all))  if cn_all else 0.0
    feats['r4_cn_std']     = float(np.std(cn_all))   if cn_all else 0.0
    feats['r4_cn_max']     = float(np.max(cn_all))   if cn_all else 0.0
    feats['r4_bl_mean']    = float(np.mean(bl_all))  if bl_all else 0.0
    feats['r4_bl_std']     = float(np.std(bl_all))   if bl_all else 0.0
    feats['r4_bl_min']     = float(np.min(bl_all))   if bl_all else 0.0

    try:
        sga = SpacegroupAnalyzer(struct)
        feats['r4_spacegroup']   = sga.get_space_group_number()
        feats['r4_crystal_sys']  = CRYSTAL_SYSTEM_MAP.get(sga.get_crystal_system(), 0)
        feats['r4_point_group']  = hash(sga.get_point_group_symbol()) % 1000
    except:
        feats['r4_spacegroup']   = 0
        feats['r4_crystal_sys']  = 0
        feats['r4_point_group']  = 0

    return feats

if os.path.exists(FEAT_CSV):
    print('✅ Loading cached Phase 4 features...')
    feat_df = pd.read_csv(FEAT_CSV, index_col='material_id')
    print(f'   Loaded {len(feat_df)} materials × {feat_df.shape[1]} features')
else:
    print('Extracting rich structural features...')
    print('Expected time: ~30-60 min on CPU')

    df_ids = pd.read_csv(CSV_PATH, usecols=['material_id'])
    records, errors = [], []
    t0 = time.time()

    for i, mid in enumerate(df_ids['material_id']):
        cif_path = os.path.join(CIF_DIR, f'{mid}.cif')
        if not os.path.exists(cif_path):
            errors.append(mid)
            continue
        try:
            f = extract_rich_features(cif_path)
            f['material_id'] = mid
            records.append(f)
        except Exception as e:
            errors.append(mid)
            
        if (i+1) % 500 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i+1) * (len(df_ids) - i - 1)
            print(f'  [{i+1}/{len(df_ids)}] Errors: {len(errors)} | ETA: {eta/60:.1f} min')

    feat_df = pd.DataFrame(records).set_index('material_id')
    feat_df.to_csv(FEAT_CSV)
    print(f'✅ Done in {(time.time() - t0)/60:.1f} min')

# Merge with Phase 3 data
df_merged_p4 = df_merged_p3.join(feat_df, how='left')
df_merged_p4.fillna(df_merged_p4.median(numeric_only=True), inplace=True)

X_m3g = df_merged_p4.drop(columns=['min_barrier', TARGET], errors='ignore')
y_m3g = df_merged_p4[TARGET]

X_tr4, X_te4, y_tr4, y_te4 = train_test_split(X_m3g, y_m3g, test_size=0.2, random_state=42)

m4 = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.02, max_depth=10, min_samples_leaf=8, l2_regularization=0.02, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50, random_state=42)
m4.fit(X_tr4, y_tr4)
r2_p4 = r2_score(y_te4, m4.predict(X_te4))
print(f'Phase 4 (+Rich structural features) → R² = {r2_p4:.4f}')