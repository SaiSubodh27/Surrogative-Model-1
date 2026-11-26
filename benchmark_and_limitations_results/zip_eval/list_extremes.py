import pandas as pd
df = pd.read_csv('benchmark_and_limitations_results/zip_eval/piml_v3_hybrid_results.csv')

def get_chem_family(formula):
    from pymatgen.core import Composition
    c = Composition(formula)
    el = set(e.symbol for e in c.elements)
    if 'S' in el and 'O' not in el: return 'Sulfide'
    if any(x in el for x in ['Cl', 'Br', 'I', 'F']) and 'O' not in el and 'S' not in el: return 'Halide'
    if 'O' in el and 'S' not in el: return 'Oxide'
    if 'O' in el and 'S' in el: return 'Oxysulfide'
    return 'Other'

print("### TOP SUPERIONIC CONDUCTORS")
top = df.sort_values('log_new_value', ascending=False).head(15)
for idx, r in top.iterrows():
    f = r['material_formula']
    fam = get_chem_family(f)
    exp = 10.0**r['log_new_value']
    pred = 10.0**r['PIML_v3_Hybrid_Log_Sigma']
    ion = "Na+" if "Na" in f else "Li+"
    print(f"| `{f}` | {ion} | {fam} | {exp:.2e} S/cm | {pred:.2e} S/cm | {r['log_new_value']:.2f} |")

print("\n### BOTTOM POOR CONDUCTORS")
bot = df.sort_values('log_new_value', ascending=True).head(15)
for idx, r in bot.iterrows():
    f = r['material_formula']
    fam = get_chem_family(f)
    exp = 10.0**r['log_new_value']
    pred = 10.0**r['PIML_v3_Hybrid_Log_Sigma']
    ion = "Na+" if "Na" in f else "Li+"
    print(f"| `{f}` | {ion} | {fam} | {exp:.2e} S/cm | {pred:.2e} S/cm | {r['log_new_value']:.2f} |")
