#!/usr/bin/env python3
import pandas as pd

md_path = 'benchmark_and_limitations_results/COMPREHENSIVE_VALIDATION_REPORT.md'
csv_path = 'benchmark_and_limitations_results/comprehensive_three_model_validation.csv'

with open(md_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

df = pd.read_csv(csv_path)

new_lines = []
for line in lines:
    if '|' in line and ('RE-' in line or 'ION-' in line or 'RND-' in line):
        parts = line.split('|')
        id_str = parts[1].replace('**', '').strip()
        row = df[df['ID'] == id_str]
        
        if not row.empty:
            row = row.iloc[0]
            
            def sci(val):
                s = f'{val:.2e}'
                mantissa, exp = s.split('e')
                return f"${mantissa} \\times 10^{{{int(exp)}}}$"
            
            v6_sig_str = sci(row['M2_v6_Sigma_S_cm'])
            pref_sig = sci(row['Main_Preferred_Sigma_S_cm'])
            pref_src = row['Main_Preferred_Source'].split()[0]
            
            parts[7] = f' {v6_sig_str} '
            parts[9] = f' **{pref_sig} ({pref_src})** '
            new_lines.append('|'.join(parts))
        else:
            new_lines.append(line)
    else:
        new_lines.append(line)

with open(md_path, 'w', encoding='utf-8') as f:
    f.writelines(new_lines)
print('Fixed Markdown formatting successfully!')
