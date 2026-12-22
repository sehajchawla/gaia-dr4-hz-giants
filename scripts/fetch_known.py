"""Download NASA Exoplanet Archive (pscomppars) parameters for every DR4 candidate host flagged as a known system.
Writes data/nasa_known_all.csv. Network step; run once (scripts/fetch.sh calls it)."""
import pandas as pd, requests, io, re
c = pd.read_csv('data/candidates.csv')
names = sorted(set(c.known_system.dropna()))
def variants(n):
    # archive host names carry spaces that the DR4 names drop: HD10697 -> HD 10697, 47UMa -> 47 UMa, BD-1763 -> BD-17 63
    n = n.strip(); v = {n, re.sub(r'^([A-Za-z]+)(\d)', r'\1 \2', n), re.sub(r'^(\d+)([A-Za-z])', r'\1 \2', n)}
    m = re.match(r'^(BD)([+-]\d{2})(\d+)$', n)
    if m: v.add(f'{m.group(1)}{m.group(2)} {m.group(3)}')
    return v
cands = sorted(set().union(*[variants(n) for n in names]))
rows = []
for i in range(0, len(cands), 150):
    chunk = "','".join(x.replace("'", "''") for x in cands[i:i + 150])
    q = ("select hostname,pl_name,pl_orbper,pl_orbpererr1,pl_orbeccen,pl_orbeccenerr1,pl_bmassj,pl_bmassprov,pl_bmassj_reflink,"
         f"pl_orbsmax,discoverymethod,sy_dist from pscomppars where hostname in ('{chunk}')")
    r = requests.get('https://exoplanetarchive.ipac.caltech.edu/TAP/sync', params=dict(query=q, format='csv'), timeout=300)
    r.raise_for_status(); rows.append(pd.read_csv(io.StringIO(r.text)))
pd.concat(rows).to_csv('data/nasa_known_all.csv', index=False)
print(len(names), 'known-system names ->', sum(len(x) for x in rows), 'archive planets')
