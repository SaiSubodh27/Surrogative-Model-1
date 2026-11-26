#!/usr/bin/env python3
"""
corrector_v7.py - a corrector built to transfer to UNSEEN chemical families.

Why this differs from V6
  V6 : tree model that can memorise "garnet -> this offset" (fails on new families)
  V7 : small regularised linear model on continuous physical descriptors that exist
       for ANY formula (anion electronegativity / period, Li content, cation
       electronegativity, mixing entropy, ...). No family labels are used as inputs.

It evaluates every candidate under the two honest protocols
  * GroupKFold by formula      (new composition, known family)
  * Leave-One-Family-Out       (new family)  <- the screening use case
then fits the best LOFO model on all data and saves it.

Usage
  python corrector_v7.py --csv datasets/obliex_audit_ready.csv \
      --formula-col formula --true-col True_Log_Cond \
      --base-col Base_Log_Cond --family-col Family --out-dir v7_out
  python corrector_v7.py ... --predict Li7La3Zr2O12 Li6PS5Cl
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ANIONS = {"O", "S", "Se", "Te", "N", "F", "Cl", "Br", "I", "H"}
PHYS = ["anion_X", "anion_row", "li_frac", "li_per_anion", "cation_X",
        "delta_X", "n_cation_species", "mix_entropy"]


# ---------------------------------------------------------------- features
def featurize_one(formula):
    """Descriptors computable from the formula alone (no family label)."""
    try:
        comp = Composition(str(formula)).fractional_composition
    except Exception:
        return {}
    amt = {e.symbol: float(a) for e, a in comp.items()}
    an = {k: v for k, v in amt.items() if k in ANIONS}
    ca = {k: v for k, v in amt.items() if k not in ANIONS and k != "Li"}
    t_an, t_ca = sum(an.values()), sum(ca.values())
    p = np.array(list(amt.values()))
    f = {"li_frac": amt.get("Li", 0.0),
         "li_per_anion": amt.get("Li", 0.0) / t_an if t_an else np.nan,
         "n_cation_species": float(len(ca)),
         "mix_entropy": float(-(p * np.log(p)).sum())}
    if t_an:
        f["anion_X"] = sum(Element(k).X * v for k, v in an.items()) / t_an
        f["anion_row"] = sum(Element(k).row * v for k, v in an.items()) / t_an
    if t_ca:
        f["cation_X"] = sum(Element(k).X * v for k, v in ca.items()) / t_ca
    if "anion_X" in f and "cation_X" in f:
        f["delta_X"] = f["anion_X"] - f["cation_X"]
    return f


def featurize(formulas):
    return pd.DataFrame([featurize_one(f) for f in formulas]).reindex(columns=PHYS)


# ------------------------------------------------------------------ models
def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-2, 3, 30)))


def shallow_trees():
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesRegressor(300, max_depth=4, min_samples_leaf=5,
                                             n_jobs=-1, random_state=0))


def make_candidates(use_base):
    cands = {"mean baseline": (lambda: DummyRegressor(strategy="mean"), PHYS),
             "ridge (phys)": (ridge, PHYS),
             "shallow trees (phys)": (shallow_trees, PHYS)}
    if use_base:
        cands["ridge (phys+Base)"] = (ridge, PHYS + ["Base"])
    return cands


# -------------------------------------------------------------- evaluation
def oof_predict(make, X, y, groups, splitter):
    p = np.full(len(y), np.nan)
    for tr, te in splitter.split(X, y, groups):
        m = make()
        m.fit(X.iloc[tr], y[tr])
        p[te] = m.predict(X.iloc[te])
    return p


def summarize(y, p, fam):
    e = np.abs(p - y)
    macro = pd.Series(e).groupby(fam.values).mean().mean()
    r = np.corrcoef(p, y)[0, 1] if np.std(p) > 0 else np.nan
    return e.mean(), macro, r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--formula-col", default="formula")
    ap.add_argument("--true-col", default="True_Log_Cond")
    ap.add_argument("--base-col", default=None, help="Tier-1 log sigma column (optional)")
    ap.add_argument("--family-col", default="Family")
    ap.add_argument("--out-dir", default="v7_out")
    ap.add_argument("--predict", nargs="*", default=[])
    a = ap.parse_args()

    d = pd.read_csv(a.csv).dropna(subset=[a.true_col, a.formula_col]).reset_index(drop=True)
    y = d[a.true_col].to_numpy(float)
    fam = d[a.family_col].astype(str)
    X = featurize(d[a.formula_col])
    use_base = bool(a.base_col)
    if use_base:
        X["Base"] = d[a.base_col].to_numpy(float)
    print(f"N={len(d)}  families={fam.nunique()}  formulas={d[a.formula_col].nunique()}")
    print(f"descriptor coverage: {X[PHYS].notna().mean().round(2).to_dict()}")

    protocols = {
        "GroupKFold by formula": (GroupKFold(5), d[a.formula_col].astype(str)),
        "Leave-One-Family-Out":  (LeaveOneGroupOut(), fam),
    }
    results, store = [], {}
    for pname, (split, groups) in protocols.items():
        for mname, (make, cols) in make_candidates(use_base).items():
            p = oof_predict(make, X[cols], y, groups, split)
            mae, macro, r = summarize(y, p, fam)
            results.append(dict(protocol=pname, model=mname, MAE=mae, macroMAE=macro, r=r))
            store[(pname, mname)] = p

    res = pd.DataFrame(results)
    print("\n" + res.round(3).to_string(index=False))

    lofo = res[(res.protocol == "Leave-One-Family-Out") & (res.model != "mean baseline")]
    best = lofo.sort_values("MAE").iloc[0]["model"]
    base_mae = res[(res.protocol == "Leave-One-Family-Out") &
                   (res.model == "mean baseline")]["MAE"].iloc[0]
    print(f"\nbest LOFO model: {best}  (MAE {lofo.MAE.min():.2f} vs mean baseline {base_mae:.2f})")
    if lofo.MAE.min() >= base_mae:
        print("  [WARN] no model beats the mean baseline on unseen families: "
              "descriptors are not transferring yet.")

    # per-family LOFO error for the best model
    p = store[("Leave-One-Family-Out", best)]
    per = (pd.DataFrame({"family": fam, "err": np.abs(p - y)})
           .groupby("family")["err"].agg(["count", "mean"]).sort_values("mean"))
    print("\nper-family LOFO MAE (best model):\n" + per.round(2).to_string())

    # fit on everything and save
    os.makedirs(a.out_dir, exist_ok=True)
    make, cols = make_candidates(use_base)[best]
    final = make().fit(X[cols], y)
    joblib.dump({"model": final, "cols": cols, "uses_base": "Base" in cols},
                os.path.join(a.out_dir, "corrector_v7.joblib"))
    d.assign(lofo_pred=p, lofo_abs_err=np.abs(p - y)).to_csv(
        os.path.join(a.out_dir, "oof_predictions.csv"), index=False)
    res.to_csv(os.path.join(a.out_dir, "benchmark.csv"), index=False)
    with open(os.path.join(a.out_dir, "summary.json"), "w") as fh:
        json.dump({"best": best, "lofo_mae": float(lofo.MAE.min()),
                   "lofo_baseline_mae": float(base_mae)}, fh, indent=2)
    print(f"\nsaved model + reports to {a.out_dir}/")

    if a.predict:
        Xp = featurize(a.predict)
        if "Base" in cols:
            print("  (model needs --base-col values; skipping --predict)")
        else:
            out = final.predict(Xp[cols])
            print("\npredictions (log10 sigma, pellet-like), typical unseen-family error "
                  f"+/- {lofo.MAE.min():.1f}:")
            for f, v in zip(a.predict, out):
                print(f"  {f:<20} {v:+.2f}")


if __name__ == "__main__":
    sys.exit(main())
