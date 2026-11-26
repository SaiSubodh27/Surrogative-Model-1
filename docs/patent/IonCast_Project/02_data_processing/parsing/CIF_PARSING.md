# 🔬 IonCast CIF Parsing Protocol

This document specifies the **exact** CIF parsing workflow used in the IonCast production inference pipeline.

> [!IMPORTANT]
> All steps in this document are verified against the actual source code in `10_benchmarks/cpu/obliex_model_comparison_cpu.py`.

---

## 1. Overview

```
CIF file (e.g., mp-1001069.cif)
        │
        ▼ pymatgen.core.Structure.from_file()
        │
Structure object
        │
        ├── composition → ElementProperty (MAGPIE), Stoichiometry, IonProperty
        │
        └── structure → DensityFeatures, GlobalSymmetryFeatures, lattice.a/volume
```

---

## 2. Loading the CIF File

**Library**: `pymatgen` (Python Materials Genomics)  
**Class**: `pymatgen.core.Structure`  
**Method**: `Structure.from_file(filepath)`

**Code** (`obliex_model_comparison_cpu.py`, lines 232–242):
```python
from pymatgen.core import Structure, Composition

cif_path = cif_dir / f"{mat_id}.cif"
if not cif_path.exists():
    raise FileNotFoundError(f"CIF not found: {cif_path}")

structure = Structure.from_file(str(cif_path))
comp      = structure.composition
formula   = comp.reduced_formula
```

---

## 3. What is Extracted from the Structure Object

### 3a. Stoichiometry Features

**Featurizer**: `matminer.featurizers.composition.Stoichiometry()`  
**Input**: `comp` (pymatgen Composition object)  
**Output columns**: `stoich_*` (~4 features)  
**Code** (lines 246–249):
```python
stoich = Stoichiometry()
vals = stoich_f.featurize(comp)
feats.update({f"stoich_{n}": v for n, v in zip(stoich_f.feature_labels(), vals)})
```

---

### 3b. ElementProperty Features (MAGPIE Preset)

**Featurizer**: `matminer.featurizers.composition.ElementProperty.from_preset("magpie")`  
**Input**: `comp` (pymatgen Composition object)  
**Output**: Filtered subset — only features with `"mean"`, `"range"`, or `"std_dev"` in name  
**Output columns**: `ep_*` (~30 features)  
**Code** (lines 250–255):
```python
ep = ElementProperty.from_preset("magpie")
vals = ep_f.featurize(comp)
for label, val in zip(ep_f.feature_labels(), vals):
    if any(s in label for s in ["mean", "range", "std_dev"]):
        feats[f"ep_{label}"] = val
```

**MAGPIE properties included**: Atomic mass, van der Waals radius, covalent radius, Mendeleev number, melting point, electronegativity, first ionization energy, number of valence electrons, number of unfilled valence orbitals, GSvolume_pa, GSbandgap, SpaceGroupNumber

---

### 3c. Density Features

**Featurizer**: `matminer.featurizers.structure.DensityFeatures()`  
**Input**: `structure` (pymatgen Structure object)  
**Output columns**: `dens_*` (~3 features: density, packing fraction, vpa)  
**Code** (lines 256–258):
```python
df = DensityFeatures()
vals = df_f.featurize(structure)
feats.update({f"dens_{n}": v for n, v in zip(df_f.feature_labels(), vals)})
```

---

### 3d. Lattice Parameters (Direct Access)

**Source**: `structure.lattice` object  
**Code** (lines 261–264):
```python
lat = structure.lattice
feats["lat_a"]        = lat.a
feats["lat_vol"]      = lat.volume
feats["vol_per_atom"] = lat.volume / max(structure.num_sites, 1)
```

| Feature | Formula | Unit |
|---------|---------|------|
| `lat_a` | First lattice parameter | Å |
| `lat_vol` | Unit cell volume | Å³ |
| `vol_per_atom` | `volume / num_sites` | Å³/atom |

---

### 3e. M3GNet Graph Embedding (Conditional)

**Library**: `matgl` (loaded conditionally)  
**Model**: `"M3GNet-MP-2021.2.8-PES"` (Materials Project force-field)  
**Graph converter**: `matgl.ext.pymatgen.Structure2Graph(cutoff=5.0)`  
**Output**: Mean-pooled node feature vector → 64-dimensional  
**Output columns**: `m3g_000` through `m3g_063`

**Code** (`get_m3gnet_embedding()`, lines 171–193):
```python
atoms = get_element_list([structure])
converter = Structure2Graph(element_types=atoms, cutoff=5.0)
graph, lat, state = converter.get_graph(structure)

with torch.no_grad():
    g = graph.to(device)
    node_feats = model(g, lat.to(device), state)
    emb = node_feats.mean(dim=0).cpu().numpy()   # Shape: (64,)
```

**Fallback**: `return np.zeros(64)` if M3GNet fails (line 192)

---

## 4. What Happens if CIF Parsing Fails

| Failure Type | Handler | Code Line | Impact |
|-------------|---------|-----------|--------|
| CIF file not found | `raise FileNotFoundError(...)` | 238 | Material excluded (n_bad++) |
| Featurizer exception | `except Exception: pass` | 246–265 (per block) | Partial features; material still included |
| Complete failure | `except Exception: n_bad += 1` | 287–289 | Material excluded silently |
| M3GNet failure | `return np.zeros(64)` | 192–193 | Zero embedding substituted |

---

## 5. CIF Format Requirements

- **Standard**: Crystallographic Information File (CIF) — International Union of Crystallography standard
- **Minimum required fields**: `_cell_*` (lattice parameters), `_atom_site_*` (atomic positions), `_symmetry_*` (space group)
- **pymatgen compatibility**: pymatgen supports CIF files from Materials Project, ICSD, COD, and most standard crystallographic databases

---

## 6. CIF Sources in this Project

| Dataset | CIF Source | Count | Location |
|---------|-----------|-------|----------|
| Training set | Materials Project (mp-*) | ~9,956 | Not stored locally (referenced by mp-id) |
| Obliex experimental | Various (ICSD, experimental) | 321 | `01_raw_data/cif/` |
| Target material | Custom / uploaded | 1 | `target_material.cif` (workspace root) |

---

## 7. Post-Parsing NaN Handling

After all materials are processed, the feature matrix is cleaned (lines 293–297):
```python
X = (pd.DataFrame.from_dict(feat_dict, orient="index")
       .rename_axis("material_id")
       .select_dtypes(include=[np.number])   # Keep numeric columns only
       .dropna(axis=1, how="all"))            # Drop entirely-NaN columns
X = X.fillna(X.median(numeric_only=True))   # Fill remaining NaN with column median
```
