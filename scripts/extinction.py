"""Line-of-sight extinction for every candidate host from the 3D dust map of Vergely et al. (2022, A&A 664, A174).
Network step (VizieR, Harvard mirror); writes data/extinction_vergely.csv, which the analysis reads.

The map is served as the table J/A+A/664/A174/cube_ext: extinction density at 550 nm (nmag/pc) on a 5-pc grid with
X, Y in [-3000, 3000] pc and Z in [-400, 400] pc, heliocentric Galactic axes (X towards the Galactic centre), rows
ordered with X fastest: recno = 1 + ix + 1201 * (iy + 1201 * iz). We sum the density of the nearest voxel at 1-pc steps
from the Sun to the star. Sight lines that leave the cube (|Z| > 400 pc) are truncated at its edge; above the dust
layer the remaining extinction is small. The result is A0, the monochromatic extinction at 550 nm (mag).
"""
import numpy as np, pandas as pd, io, requests, time
from astropy.coordinates import SkyCoord
import astropy.units as u
URL = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
NX, STEP, X0, Z0, NZ = 1201, 5.0, -3000.0, -400.0, 161

o = pd.concat([pd.read_csv('data/orbits.csv'), pd.read_csv('data/orbits_supp.csv')], ignore_index=True)
o = o[o.parallax > 0].sort_values('source_id', kind='stable').drop_duplicates('source_id')
gal = SkyCoord(ra=o.ra.values * u.deg, dec=o.dec.values * u.deg).galactic
l, b, dist = gal.l.rad, gal.b.rad, 1000.0 / o.parallax.values
ux, uy, uz = np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)

def voxel(s, k):                       # recno of the voxel nearest to the point at distance s along sight line k
    x, y, z = s * ux[k], s * uy[k], s * uz[k]
    ix, iy, iz = np.rint((x - X0) / STEP).astype(int), np.rint((y - X0) / STEP).astype(int), np.rint((z - Z0) / STEP).astype(int)
    ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NX) & (iz >= 0) & (iz < NZ)
    return np.where(ok, 1 + ix + NX * (iy + NX * iz), -1)

paths = []
for k in range(len(o)):
    s = np.arange(0.5, dist[k], 1.0)                   # 1-pc steps
    paths.append(voxel(s, k))
need = np.unique(np.concatenate(paths)); need = need[need > 0]
print(len(o), 'sight lines,', len(need), 'voxels')

from concurrent.futures import ThreadPoolExecutor
def fetch(chunk):                       # the service accepts up to a few hundred recno values per request
    for attempt in range(6):
        try:
            r = requests.post(URL, data={'-source': 'J/A+A/664/A174/cube_ext', '-out': 'recno,Exti', '-out.max': 'unlimited',
                                         'recno': ','.join(map(str, chunk))}, timeout=180)
            r.raise_for_status()
            lines = [x for x in r.text.splitlines() if x and not x.startswith('#')][3:]
            t = pd.read_csv(io.StringIO('\n'.join(lines)), sep='\t', header=None, names=['recno', 'exti'])
            if len(t) == len(chunk): return dict(zip(t.recno.astype(int), t.exti.astype(float)))
        except Exception as e:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError('VizieR query failed')
chunks = [need[i:i + 200] for i in range(0, len(need), 200)]
vals = {}
with ThreadPoolExecutor(3) as ex:
    for i, v in enumerate(ex.map(fetch, chunks)):
        vals.update(v)
        if i % 200 == 0: print(i, 'of', len(chunks), flush=True)
a0 = np.array([np.sum([vals.get(int(v), 0.0) for v in p if v > 0]) * 1e-9 for p in paths])   # nmag/pc * 1 pc -> mag
inside = np.array([np.all(p > 0) for p in paths])
pd.DataFrame({'source_id': o.source_id.values, 'a0_vergely': a0, 'los_inside_cube': inside}).to_csv('data/extinction_vergely.csv', index=False)
print('median A0', np.median(a0), '90%', np.percentile(a0, 90), 'inside cube', inside.mean())
