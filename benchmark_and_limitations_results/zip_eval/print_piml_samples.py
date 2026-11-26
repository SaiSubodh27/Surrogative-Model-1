import pandas as pd
df = pd.read_csv('benchmark_and_limitations_results/zip_eval/advanced_cif_free_piml_results.csv')

def show(sub, title):
    print(f"\n### {title}")
    print("| Formula | Experimental (S/cm) | Advanced CIF-Free PIML (S/cm) | Error (log units) | Predicted Ea |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for idx, r in sub.iterrows():
        exp = f"{10.0**r['log_new_value']:.2e}"
        pred = f"{r['Advanced_PIML_Sigma_S_cm']:.2e}"
        err = f"{r['Error_log_units']:.2f}"
        ea = f"{r['Predicted_Ea_eV']:.3f} eV"
        print(f"| `{r['material_formula']}` | {exp} S/cm | {pred} S/cm | {err} | {ea} |")

show(df.sort_values('log_new_value', ascending=False).head(8), "Top Fast-Ion Superionic Conductors")
show(df[df['log_new_value'].between(-3.5, -2.0)].sample(8, random_state=42), "Standard Solid Electrolytes (Garnets, Sulfides, Halides)")
show(df.sort_values('log_new_value', ascending=True).head(6), "Low-Conductivity and Insulating Materials")
