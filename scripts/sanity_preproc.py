import pandas as pd
import numpy as np

# Load data
path = 'data/secondary_data.csv'
df = pd.read_csv(path, sep=';')

print('Rows before:', len(df))
print('Unique habitat before:', sorted(df['habitat'].dropna().unique().tolist()))

# Apply preprocessing rules
cols_to_drop = ['stem-root', 'stem-surface', 'veil-type', 'veil-color', 'spore-print-color']
existing_drop = [c for c in cols_to_drop if c in df.columns]
df = df.drop(columns=existing_drop)

for c in ['gill-attachment', 'gill-spacing', 'ring-type']:
    if c in df.columns:
        df[c] = df[c].fillna('?')

# Rebalance habitat: keep all h,l,m,p,u,w; cap d,g to 1000
if 'habitat' not in df.columns:
    raise RuntimeError("Column 'habitat' not found after preprocessing")

keep_all = {'h','l','m','p','u','w'}
cap_1000 = {'d','g'}
frames = []
for lbl in keep_all:
    frames.append(df[df['habitat'] == lbl])
for lbl in cap_1000:
    sub = df[df['habitat'] == lbl]
    if len(sub) > 1000:
        sub = sub.sample(n=1000, random_state=42, replace=False)
    frames.append(sub)

df_bal = pd.concat(frames, axis=0)
df_bal = df_bal.sample(frac=1.0, random_state=42).reset_index(drop=True)

print('Rows after rebalance:', len(df_bal))
vc = df_bal['habitat'].value_counts().sort_index()
print('Counts per habitat after rebalance:')
for k, v in vc.items():
    print(f'  {k}: {v}')

# Assertions
for k in keep_all:
    assert (df_bal['habitat'] == k).sum() == (df['habitat'] == k).sum(), f"Count changed for {k}"
for k in cap_1000:
    assert (df_bal['habitat'] == k).sum() <= 1000, f"Cap exceeded for {k}"

print('Sanity checks passed.')
