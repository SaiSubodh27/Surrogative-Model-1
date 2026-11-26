# ════════════════════════════════════════════════════════════
# CELL 5 — CIF structural feature extraction (Phase 2)
# Uses cache if already run
# ════════════════════════════════════════════════════════════
CRYSTAL_MAP = {
    'triclinic':1,'monoclinic':2,'orthorhombic':3,
    'tetragonal':4,'trigonal':5,'hexagonal':6,'cubic':7
}

def extract_cif_features_v2(cif_path):
    """Extended CIF extractor — 50+ features including Li-site descriptors."""
    struct = Structure.from_file(str(cif_path))
    lat    = struct.lattice
    f = {}

    # Lattice
    f['c2_a']   = lat.a;  f['c2_b']  = lat.b;  f['c2_c']  = lat.c
    f['c2_al']  = lat.alpha; f['c2_be'] = lat.beta; f['c2_ga'] = lat.gamma
    f['c2_vol'] = lat.volume; f['c2_dens'] = struct.density
    f['c2_n']   = len(struct)
    f['c2_vpa'] = lat.volume / len(struct)

    # Anisotropy
    abc = sorted([lat.a, lat.b, lat.c])
    f['c2_ani_ab'] = abc[1]/(abc[0]+1e-8)
    f['c2_ani_ac'] = abc[2]/(abc[0]+1e-8)
    f['c2_ani_bc'] = abc[2]/(abc[1]+1e-8)

    # Composition stats
    en = [getattr(s.specie,'X',0) or 0 for s in struct]
    ar = [float(s.specie.atomic_radius or 1.5) for s in struct]
    am = [float(s.specie.atomic_mass) for s in struct]
    az = [s.specie.Z for s in struct]

    f['c2_en_mu']  = np.mean(en); f['c2_en_sd']  = np.std(en)
    f['c2_en_max'] = np.max(en);  f['c2_en_min']  = np.min(en)
    f['c2_en_rng'] = f['c2_en_max'] - f['c2_en_min']
    f['c2_ar_mu']  = np.mean(ar); f['c2_ar_sd']  = np.std(ar)
    f['c2_am_mu']  = np.mean(am); f['c2_am_sd']  = np.std(am)
    f['c2_Z_mu']   = np.mean(az); f['c2_Z_sd']   = np.std(az)
    f['c2_Z_max']  = np.max(az);  f['c2_n_elem'] = len(set(s.specie.symbol for s in struct))

    # Packing
    sv = sum((4/3)*np.pi*(float(s.specie.atomic_radius or 1.5))**3 for s in struct)
    f['c2_pack']   = sv / lat.volume

    # Li-specific
    li  = [s for s in struct if s.specie.symbol == 'Li']
    nli = len(li)
    f['c2_n_li']     = nli
    f['c2_li_frac']  = nli / len(struct)
    f['c2_li_pvol']  = nli / lat.volume

    if nli >= 2:
        li_d = [struct.get_distance(struct.index(a), struct.index(b))
                for i,a in enumerate(li) for b in li[i+1:]]
        f['c2_li_dmin'] = np.min(li_d)
        f['c2_li_dmu']  = np.mean(li_d)
        f['c2_li_dsd']  = np.std(li_d)
    else:
        f['c2_li_dmin'] = f['c2_li_dmu'] = f['c2_li_dsd'] = 0.0

    if li:
        li_cn, li_bl = [], []
        for s in li:
            nb = struct.get_neighbors(struct[struct.index(s)], r=3.5)
            li_cn.append(len(nb))
            li_bl.extend([n.nn_distance for n in nb])
        f['c2_li_cn_mu']  = np.mean(li_cn)
        f['c2_li_cn_sd']  = np.std(li_cn)
        f['c2_li_bl_mu']  = np.mean(li_bl) if li_bl else 0.0
        f['c2_li_bl_sd']  = np.std(li_bl)  if li_bl else 0.0
        f['c2_li_bl_min'] = np.min(li_bl)  if li_bl else 0.0
    else:
        f['c2_li_cn_mu'] = f['c2_li_cn_sd'] = 0.0
        f['c2_li_bl_mu'] = f['c2_li_bl_sd'] = f['c2_li_bl_min'] = 0.0

    # Global coordination
    cn_all, bl_all = [], []
    for site in struct:
        nb = struct.get_neighbors(site, r=3.5)
        cn_all.append(len(nb))
        bl_all.extend([n.nn_distance for n in nb])
    f['c2_cn_mu']  = np.mean(cn_all) if cn_all else 0.0
    f['c2_cn_sd']  = np.std(cn_all)  if cn_all else 0.0
    f['c2_cn_max'] = np.max(cn_all)  if cn_all else 0.0
    f['c2_bl_mu']  = np.mean(bl_all) if bl_all else 0.0
    f['c2_bl_sd']  = np.std(bl_all)  if bl_all else 0.0
    f['c2_bl_min'] = np.min(bl_all)  if bl_all else 0.0

    # NEW: short bond count (< 2.5 Å) as proxy for strong bonds / bottlenecks
    f['c2_short_bonds'] = sum(1 for d in bl_all if d < 2.5)
    f['c2_long_bonds']  = sum(1 for d in bl_all if d > 3.0)

    # Symmetry
    try:
        sga = SpacegroupAnalyzer(struct)
        f['c2_sg']  = sga.get_space_group_number()
        f['c2_cs']  = CRYSTAL_MAP.get(sga.get_crystal_system(), 0)
        f['c2_pg']  = hash(sga.get_point_group_symbol()) % 1000
    except:
        f['c2_sg'] = f['c2_cs'] = f['c2_pg'] = 0

    return f


CIF_CACHE = OUT_DIR / 'cif_features_v2.csv'

if CIF_CACHE.exists():
    print('✅ Loading cached CIF features v2...')
    cif_df = pd.read_csv(CIF_CACHE, index_col='material_id')
    print(f'   {len(cif_df)} mats × {cif_df.shape[1]} features')
else:
    print('Extracting CIF features... (~30–50 min on CPU)')
    df_ids = pd.read_csv(CSV_PATH, usecols=['material_id'])
    records, errors = [], []
    t0 = time.time()
    for mid in tqdm(df_ids['material_id'], desc='CIF'):
        p = CIF_DIR / f'{mid}.cif'
        if not p.exists(): errors.append(mid); continue
        try:
            r = extract_cif_features_v2(p)
            r['material_id'] = mid
            records.append(r)
        except: errors.append(mid)
    cif_df = pd.DataFrame(records).set_index('material_id')
    cif_df.to_csv(CIF_CACHE)
    print(f'\n✅ Done in {(time.time()-t0)/60:.1f} min | {len(records)} ok / {len(errors)} failed')