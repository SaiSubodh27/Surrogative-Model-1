import pandas as pd
df = pd.read_csv('benchmark_and_limitations_results/zip_eval/zip_benchmark_results.csv')

def print_table(sub_df, title):
    print(f"\n### {title}")
    print("| Material Formula | Mobile Ion | Family | Experimental (S/cm) | Nernst-Einstein (No CIF) | V8 + NE Hybrid | Model 2 (V6) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for idx, r in sub_df.iterrows():
        f = r['Material_Formula']
        ion = r['Mobile_Ion']
        fam = r['Family']
        exp = f"{r['True_Sigma_S_cm']:.2e}"
        ne = f"{r['NE_Sigma_S_cm']:.2e}"
        v8 = f"{r['V8_Hybrid_Sigma_S_cm']:.2e}"
        v6 = f"{r['V6_Sigma_S_cm']:.2e}"
        print(f"| `{f}` | {ion}+ | {fam} | {exp} S/cm | {ne} S/cm | {v8} S/cm | {v6} S/cm |")

# Top Li
print_table(df[df['Mobile_Ion']=='Li'].sort_values('True_Log_Sigma', ascending=False).head(6), "Top Performing Lithium Conductors (Fastest Diffusion)")
# Top Na
print_table(df[df['Mobile_Ion']=='Na'].sort_values('True_Log_Sigma', ascending=False).head(6), "Top Performing Sodium Conductors (NASICON & Sulfides)")
# Representative Superionic Solid Electrolytes
print_table(df[df['True_Log_Sigma'].between(-3.5, -2.0)].sample(8, random_state=42), "Representative Solid Electrolytes (Garnets, Sulfides, Halides)")
# Insulators / Poor Conductors
print_table(df.sort_values('True_Log_Sigma', ascending=True).head(6), "Low-Conductivity & Insulating Materials")
