#!/usr/bin/env python3
"""
ioncast_audit.py - one-shot audit of the IonCast evaluation.

Runs whichever checks your inputs allow:

  A. Unit conversions   : Ea error (eV) -> log10(sigma) error; Ea <-> sigma thresholds
  B. OBLiEx overlap     : are "external" materials also in the 9,956 training set?
  C. OBLiEx metrics     : baselines, bias vs MAE consistency, refit offset / sigma0,
                          bootstrap CI, per-family MAE
  D. CV honesty         : random vs grouped-by-chemical-system CV, and an Ea-feature
                          leakage ablation
  E. CIF triage (S1)    : disorder, Li occupancy, oxidation states, rare elements

Example:
  python ioncast_audit.py \
      --train train.csv --formula-col formula --target-col ea_eV \
      --ext oblex.csv --ext-formula-col formula \
      --true-col log_sigma_exp --raw-col log_sigma_raw --corr-col log_sigma_corr \
      --family-col family --cif tb_compound.cif

Every column name is a flag, so nothing needs renaming. Checks are skipped (not
failed) when their inputs are missing.
"""
import argparse
import re
import sys
from functools import reduce
from math import gcd

import numpy as np
import pandas as pd

KB = 8.617333e-5          # eV/K
LN10 = np.log(10.0)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def hdr(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def flag(level, msg):
    print(f"  [{level}] {msg}")


def comp_dict(s):
    """Element -> amount. Uses pymatgen if present, else a simple parser."""
    try:
        from pymatgen.core import Composition
        return dict(Composition(str(s)).get_el_amt_dict())
    except Exception:
        d = {}
        for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", str(s)):
            d[el] = d.get(el, 0.0) + (float(n) if n else 1.0)
        return d


def norm_formula(s):
    """Reduced formula string, identical logic for every row."""
    d = comp_dict(s)
    if not d:
        return str(s).strip()
    vals = {k: int(round(v * 1000)) for k, v in d.items()}
    g = reduce(gcd, vals.values()) or 1
    return "".join(f"{k}{vals[k] // g}" for k in sorted(vals))


def chemsys(s):
    return "-".join(sorted(comp_dict(s)))


def sigma_from_ea(ea, sigma0, T):
    return np.log10(sigma0 / T) - np.asarray(ea) / (KB * T * LN10)


def ea_from_logsigma(logs, sigma0, T):
    return (np.log10(sigma0 / T) - logs) * KB * T * LN10


def boot_ci(abs_err, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    abs_err = np.asarray(abs_err)
    means = [rng.choice(abs_err, len(abs_err)).mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


# ----------------------------------------------------------------------------
# A. unit conversions
# ----------------------------------------------------------------------------
def check_units(args):
    hdr("A. UNIT CONVERSIONS (why eV errors become huge sigma errors)")
    T, s0 = args.T, args.sigma0
    ev_per_log = KB * T * LN10
    print(f"  T = {T:.0f} K, sigma0 = {s0:.2e} S*K/cm")
    print(f"  1 log10 unit of sigma  =  {ev_per_log:.4f} eV of Ea")
    print(f"  Ea MAE {args.ea_mae:.3f} eV  ->  {args.ea_mae / ev_per_log:.2f} "
          f"log10 units of sigma ({10 ** (args.ea_mae / ev_per_log):,.0f}x)")
    print("\n  Ea (eV) -> sigma (S/cm) under your prefactor:")
    for ea in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        print(f"    {ea:.2f} eV -> {10 ** sigma_from_ea(ea, s0, T):.2e}")
    ea_1e4 = ea_from_logsigma(-4.0, s0, T)
    print(f"\n  sigma = 1e-4 S/cm corresponds to Ea = {ea_1e4:.3f} eV")
    if abs(ea_1e4 - args.ea_cutoff) > 0.05:
        flag("WARN", f"your classifier cutoff is {args.ea_cutoff:.2f} eV but a "
                     f"1e-4 S/cm target implies {ea_1e4:.2f} eV. Pick one definition.")


# ----------------------------------------------------------------------------
# B. overlap
# ----------------------------------------------------------------------------
def check_overlap(train, ext, args):
    hdr("B. OBLiEx vs TRAINING OVERLAP (is the external test really external?)")
    tr_f = train[args.formula_col].map(norm_formula)
    ex_f = ext[args.ext_formula_col].map(norm_formula)
    overlap = ex_f.isin(set(tr_f))
    n_ov = int(overlap.sum())
    print(f"  exact reduced-formula matches: {n_ov} / {len(ext)} "
          f"({100 * n_ov / len(ext):.1f}%)")

    tr_s = set(train[args.formula_col].map(chemsys))
    sys_ov = ext[args.ext_formula_col].map(chemsys).isin(tr_s)
    print(f"  same chemical system present in training: {int(sys_ov.sum())} / {len(ext)}")

    if n_ov > 0:
        flag("WARN", "overlap found. Re-report MAE on the non-overlapping subset "
                     "(written to ext_non_overlap.csv).")
        ext.loc[~overlap.values].to_csv("ext_non_overlap.csv", index=False)
    else:
        flag("OK", "no exact formula overlap.")
    return overlap.values


# ----------------------------------------------------------------------------
# C. external metrics
# ----------------------------------------------------------------------------
def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def check_external(ext, overlap, args):
    hdr("C. OBLiEx METRICS (baselines, bias, offset, prefactor, per family)")
    y = ext[args.true_col].to_numpy(float)
    raw = ext[args.raw_col].to_numpy(float) if args.raw_col else None
    cor = ext[args.corr_col].to_numpy(float) if args.corr_col else None
    n = len(y)
    print(f"  N = {n}   std(true log sigma) = {y.std():.2f}")

    loo_mean = (y.sum() - y) / (n - 1)
    base = mae(y, loo_mean)
    print(f"  baseline  predict-mean (leave-one-out) MAE = {base:.2f}")

    if raw is not None:
        bias = float(np.mean(raw - y))
        m_raw = mae(raw, y)
        print(f"  raw       MAE = {m_raw:.2f}   mean signed bias (pred - true) = {bias:+.2f}")
        if m_raw + 1e-9 < abs(bias):
            flag("ERR", "impossible: MAE < |bias|. Check column definitions.")
        shift = float(np.median(y - raw))
        m_shift = mae(raw + shift, y)
        print(f"  best constant shift (median)      = {shift:+.3f}  -> MAE {m_shift:.2f}")
        implied = args.sigma0 * 10 ** shift
        print(f"  implied sigma0 if shift is only a prefactor error = {implied:.2e} S*K/cm")
        d = args.declared_offset
        m_decl = mae(raw + d, y)
        print(f"  declared offset {d:+.3f}            -> MAE {m_decl:.2f}")
        if m_raw < abs(d) - 0.3:
            flag("WARN", f"raw MAE ({m_raw:.2f}) < |declared offset| ({abs(d):.2f}). A pure "
                         f"constant shift of {d} cannot come from this data. "
                         "Document where the offset was fitted.")
        if abs(shift - d) > 0.5:
            flag("WARN", f"data-fitted shift ({shift:+.2f}) differs from declared "
                         f"({d:+.2f}) by >0.5.")

    if cor is not None:
        e = np.abs(cor - y)
        lo, hi = boot_ci(e)
        r = np.corrcoef(cor, y)[0, 1]
        rs = np.corrcoef(pd.Series(cor).rank(), pd.Series(y).rank())[0, 1]
        print(f"  corrected MAE = {e.mean():.2f}  (95% CI {lo:.2f}-{hi:.2f})   "
              f"pearson {r:.2f}  spearman {rs:.2f}")
        print(f"  corrected MAE vs baseline MAE: {e.mean():.2f} vs {base:.2f} "
              f"-> skill = {1 - e.mean() / base:.0%}")
        if overlap is not None and overlap.any():
            ne = e[~overlap]
            print(f"  corrected MAE on NON-overlapping subset (n={len(ne)}): {ne.mean():.2f}")

        if args.family_col:
            print("\n  per-family corrected MAE:")
            for fam, g in ext.assign(_e=e).groupby(args.family_col):
                if len(g) >= 3:
                    lo, hi = boot_ci(g["_e"].to_numpy())
                    print(f"    {str(fam):<14} n={len(g):<4} MAE {g['_e'].mean():.2f} "
                          f"(CI {lo:.2f}-{hi:.2f})")
                else:
                    print(f"    {str(fam):<14} n={len(g):<4} (too few for a stable MAE)")


# ----------------------------------------------------------------------------
# D. CV honesty + leakage ablation
# ----------------------------------------------------------------------------
def check_cv(train, args):
    hdr("D. CV HONESTY (random vs grouped split) + Ea-LEAKAGE ABLATION")
    if args.skip_cv:
        flag("SKIP", "Cross-validation check skipped via --skip-cv.")
        return

    try:
        from sklearn.ensemble import ExtraTreesRegressor
        from sklearn.metrics import mean_absolute_error, r2_score
        from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
    except ImportError:
        flag("SKIP", "scikit-learn not installed.")
        return

    excl = {args.target_col, args.formula_col, *args.exclude}
    feats = [c for c in train.columns
             if c not in excl and pd.api.types.is_numeric_dtype(train[c])]
    X = train[feats].fillna(train[feats].median())
    y = train[args.target_col].to_numpy(float)
    groups = train[args.formula_col].map(chemsys).to_numpy()
    print(f"  {len(feats)} numeric features, {len(train)} rows, "
          f"{len(set(groups))} chemical systems", flush=True)

    def run(cols, splitter, grp=None):
        m = ExtraTreesRegressor(n_estimators=args.n_trees, n_jobs=args.n_jobs, random_state=0)
        p = cross_val_predict(m, X[cols], y, cv=splitter, groups=grp, n_jobs=args.n_jobs)
        return r2_score(y, p), mean_absolute_error(y, p)

    k = 5
    print("  Running 5-fold random CV...", flush=True)
    r2a, ma = run(feats, KFold(k, shuffle=True, random_state=0))
    print("  Running 5-fold grouped CV...", flush=True)
    r2b, mb = run(feats, GroupKFold(k), groups)
    print(f"  random KFold        R2 {r2a:.3f}  MAE {ma:.3f} eV", flush=True)
    print(f"  chem-system groups  R2 {r2b:.3f}  MAE {mb:.3f} eV", flush=True)
    if r2a - r2b > 0.05:
        flag("WARN", f"R2 drops {r2a - r2b:.2f} under grouped CV: the headline number "
                     "is inflated by near-duplicate chemistry.")

    if args.leak_regex:
        keep = [c for c in feats if not re.search(args.leak_regex, c, re.I)]
        dropped = len(feats) - len(keep)
        if dropped == 0:
            flag("SKIP", f"no feature names match --leak-regex '{args.leak_regex}'.")
        else:
            r2c, mc = run(keep, GroupKFold(k), groups)
            print(f"  without {dropped} Ea-like features (grouped CV): "
                  f"R2 {r2c:.3f}  MAE {mc:.3f} eV")
            if r2b - r2c > 0.15:
                flag("WARN", "large drop: the model leans heavily on Ea-derived "
                             "features, so the label is partly being read, not predicted.")


# ----------------------------------------------------------------------------
# E. CIF triage (S1)
# ----------------------------------------------------------------------------
def triage_cif(path, train, args):
    hdr(f"E. CIF TRIAGE: {path}")
    try:
        from pymatgen.core import Structure
    except ImportError:
        flag("SKIP", "pymatgen not installed (pip install pymatgen).")
        return
    s = Structure.from_file(path)
    print(f"  formula {s.composition.reduced_formula}   sites {len(s)}   "
          f"volume {s.volume:.1f} A^3")

    li_occ = [occ for site in s for sp, occ in site.species.items()
              if sp.symbol == "Li"]
    print(f"  ordered: {s.is_ordered}")
    if li_occ:
        print(f"  Li sites: {len(li_occ)}   occupancies: {sorted(set(round(o, 3) for o in li_occ))}")
        n_cm3 = sum(li_occ) / (s.volume * 1e-24)
        print(f"  Li density (occupancy-weighted): {n_cm3:.2e} per cm^3")
        if any(o < 0.999 for o in li_occ):
            flag("WARN", "partial Li occupancy. If your pipeline rounded this to "
                         "0/1 or kept the majority species, the Li network was "
                         "mis-represented (likely cause of a false 'insulator').")
    else:
        flag("WARN", "no Li found in this structure.")

    if s.is_ordered:
        try:
            from pymatgen.analysis.bond_valence import BVAnalyzer
            print(f"  BVAnalyzer valences: {BVAnalyzer().get_valences(s)}")
        except Exception as ex:
            flag("WARN", f"oxidation states could not be assigned ({ex}).")
    else:
        flag("INFO", "disordered: oxidation states skipped; enumerate ordered cells first.")

    rare = []
    els = sorted({sp.symbol for site in s for sp in site.species})
    print(f"  elements: {els}")
    if train is not None:
        counts = {e: 0 for e in els}
        for f in train[args.formula_col]:
            for e in comp_dict(f):
                if e in counts:
                    counts[e] += 1
        print(f"  training-set counts: {counts}")
        rare = [e for e, c in counts.items() if c < args.min_count]
    if rare:
        flag("WARN", f"rare/unseen in training (<{args.min_count}): {rare}. "
                     "Prediction is out-of-distribution; route to MD, never 'insulator'.")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train"); p.add_argument("--ext"); p.add_argument("--cif")
    p.add_argument("--formula-col", default="formula")
    p.add_argument("--ext-formula-col", default="formula")
    p.add_argument("--target-col", default="ea_eV", help="training Ea column (eV)")
    p.add_argument("--exclude", nargs="*", default=[], help="non-feature columns")
    p.add_argument("--leak-regex", default=r"(^|_)(ea|barrier|e_a)(_|$)",
                   help="regex for Ea-derived feature names")
    p.add_argument("--true-col"); p.add_argument("--raw-col"); p.add_argument("--corr-col")
    p.add_argument("--family-col")
    p.add_argument("--T", type=float, default=300.0)
    p.add_argument("--sigma0", type=float, default=1e7)
    p.add_argument("--ea-mae", type=float, default=0.187)
    p.add_argument("--ea-cutoff", type=float, default=0.40)
    p.add_argument("--declared-offset", type=float, default=-3.585)
    p.add_argument("--n-trees", type=int, default=200)
    p.add_argument("--n-jobs", type=int, default=2)
    p.add_argument("--skip-cv", action="store_true", help="Skip the lengthy CV training step")
    p.add_argument("--min-count", type=int, default=5)
    args = p.parse_args()

    train = pd.read_csv(args.train) if args.train else None
    ext = pd.read_csv(args.ext) if args.ext else None

    check_units(args)
    overlap = None
    if train is not None and ext is not None:
        overlap = check_overlap(train, ext, args)
    if ext is not None and args.true_col:
        check_external(ext, overlap, args)
    elif ext is not None:
        flag("SKIP", "C needs --true-col (and --raw-col / --corr-col).")
    if train is not None:
        check_cv(train, args)
    if args.cif:
        triage_cif(args.cif, train, args)


if __name__ == "__main__":
    sys.exit(main())
