"""Look up SIMBAD main identifiers for HZ hosts via their Gaia DR3 identifiers (DR4 source_ids are inherited
from DR3 for nearly all bright stars). Writes data/simbad_names.csv. Network step."""
import pandas as pd, requests, io, sys
h = pd.read_csv('results/hz_targets.csv')
ids = "','".join(f'Gaia DR3 {s}' for s in h.source_id)
q = f"SELECT i.id AS gaia_id, b.main_id, b.sp_type FROM ident AS i JOIN basic AS b ON i.oidref = b.oid WHERE i.id IN ('{ids}')"
for host in ['https://simbad.cds.unistra.fr/simbad/sim-tap/sync', 'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync']:
    try:
        r = requests.post(host, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q), timeout=180)
        r.raise_for_status(); t = pd.read_csv(io.StringIO(r.text)); break
    except Exception as ex:
        print(host, 'failed:', ex, file=sys.stderr); t = None
if t is None: sys.exit(1)
t['source_id'] = t.gaia_id.str.replace('Gaia DR3 ', '').astype('int64')
t[['source_id', 'main_id', 'sp_type']].to_csv('data/simbad_names.csv', index=False)
print(len(t), 'of', len(h), 'HZ hosts matched in SIMBAD')
