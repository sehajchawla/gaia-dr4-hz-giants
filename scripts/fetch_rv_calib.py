"""Known RV giant planets (M sin i of 1-13 M_J, 100-2000 d, period measured rather than a limit) within 100 pc, with Gaia DR3 IDs, for an empirical check of DR4
recovery efficiency. Writes data/rv_giants_100pc.csv. Network step."""
import pandas as pd, requests, io
q = ("select pl_name,hostname,gaia_dr3_id,sy_dist,pl_orbper,pl_orbperlim,pl_orbeccen,pl_bmassj,pl_bmassprov,pl_msinij,st_mass,st_teff,discoverymethod "
     "from pscomppars where pl_msinij between 1 and 13 and pl_orbper between 100 and 2000 and pl_orbperlim = 0 and sy_dist < 100 "
     "and discoverymethod = 'Radial Velocity'")
r = requests.get('https://exoplanetarchive.ipac.caltech.edu/TAP/sync', params=dict(query=q, format='csv'), timeout=300)
r.raise_for_status(); t = pd.read_csv(io.StringIO(r.text)); t.to_csv('data/rv_giants_100pc.csv', index=False)
print(len(t), 'RV giants;', t.gaia_dr3_id.notna().sum(), 'with Gaia DR3 id')
