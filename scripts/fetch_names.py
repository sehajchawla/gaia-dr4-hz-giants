"""Catalogue names for HZ hosts from the Gaia archive's DR3 best-neighbour cross-matches (Hipparcos-2, Tycho-2).
DR4 source_ids are inherited from DR3 for these stars. Writes data/catalog_names.csv. Network step.
(SIMBAD was unreachable at the time of writing; scripts/fetch_simbad.py is kept as an alternative.)"""
import pandas as pd, subprocess, io
h = pd.read_csv('results/hz_targets.csv'); ids = ','.join(str(s) for s in h.source_id)
def tap(q, out):
    subprocess.run(['bash', 'scripts/tap.sh', q, out], check=True); return pd.read_csv(out)
hip = tap(f"SELECT source_id, original_ext_source_id AS hip FROM gaiadr3.hipparcos2_best_neighbour WHERE source_id IN ({ids})", 'data/_hip.csv')
tyc = tap(f"SELECT source_id, original_ext_source_id AS tyc FROM gaiadr3.tycho2tdsc_merge_best_neighbour WHERE source_id IN ({ids})", 'data/_tyc.csv')
n = h[['source_id']].merge(hip, how='left').merge(tyc, how='left')
n['cat_name'] = n.hip.map(lambda x: f'HIP {int(x)}' if pd.notna(x) else None)
n['cat_name'] = n.cat_name.fillna(n.tyc.map(lambda x: f'TYC {x}' if pd.notna(x) else None))
n = n.drop_duplicates('source_id'); n[['source_id', 'hip', 'tyc', 'cat_name']].to_csv('data/catalog_names.csv', index=False)
print('HIP:', n.hip.notna().sum(), 'TYC:', n.tyc.notna().sum(), 'named:', n.cat_name.notna().sum(), 'of', len(n))
