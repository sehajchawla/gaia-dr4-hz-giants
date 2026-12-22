"""Search Gaia DR4 for wide, co-moving companions of the HZ hosts.
Network step: for each host, a cone search in gaiadr4.gaia_source out to a projected separation of 20 000 au
(data/wide_neighbours.csv, fetched once; hosts already searched are listed in data/wide_hosts_done.csv).
Following El-Badry, Rix & Heintz (2021, Sect. 2), a neighbour within 10 000 au is a companion if
  - both parallaxes have parallax_over_error > 5 and agree within b sigma (their Eq. 2), with b = 6 for separations
    below 4 arcsec, where Gaia parallax errors are underestimated, and b = 3 otherwise, and
  - the proper-motion difference is below the maximum for a bound circular orbit of 5 Msun total mass,
    Delta mu < 0.44 mas/yr (varpi/mas)^1.5 (theta/arcsec)^-0.5, plus twice its uncertainty (their Eq. 5; the host's
    proper-motion errors are not in our extract and are neglected, as they are smaller than the neighbour's).
For each companion we also bound the astrometric acceleration it imposes on the host: the displacement from uniform motion
over half the 66-month DR4 baseline, 0.5 G M_c / s^2 (T/2)^2, for M_c = 1 Msun at the projected separation s (an upper
limit for companions of 1 Msun or less, since s is a lower limit to the true separation), in mas.
Hosts whose gaia_source entry lacks a five-parameter solution use the parallax and proper motion of their orbit solution.
Writes results/wide_companions.csv.
"""
import numpy as np, pandas as pd, os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
RAW = 'data/wide_neighbours.csv'
hz = pd.read_csv('results/hz_targets.csv')
o = pd.concat([pd.read_csv('data/orbits.csv'), pd.read_csv('data/orbits_supp.csv')]).drop_duplicates('source_id')
g = pd.read_csv('data/gsource.csv').drop_duplicates('source_id')
h = hz[['source_id', 'gaia_candidate_id', 'reliability', 'ra', 'dec']].merge(
    g[['source_id', 'parallax', 'parallax_error', 'pmra', 'pmdec']], on='source_id', how='left').merge(
    o[['source_id', 'parallax', 'parallax_error', 'pmra_orb', 'pmdec_orb']].rename(columns={'parallax': 'plx_o', 'parallax_error': 'plx_o_err'}), on='source_id', how='left')
miss = h.parallax.isna()
h.loc[miss, 'parallax'] = h.plx_o[miss]; h.loc[miss, 'parallax_error'] = h.plx_o_err[miss]
h['pmra'] = h.pmra.fillna(h.pmra_orb); h['pmdec'] = h.pmdec.fillna(h.pmdec_orb)
SMAX = 20000.0                                              # au
h['rad_deg'] = SMAX * h.parallax / 1000.0 / 3600.0          # s[au] = sep[arcsec] * 1000 / plx[mas]

def cone(r):
    q = (f"SELECT {r.source_id} AS host_id, g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, g.pmra_error, "
         f"g.pmdec, g.pmdec_error, g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.radial_velocity, g.radial_velocity_error, "
         f"DISTANCE(POINT({r.ra},{r.dec}), POINT(g.ra,g.dec))*3600 AS sep_arcsec FROM gaiadr4.gaia_source AS g "
         f"WHERE 1=CONTAINS(POINT(g.ra,g.dec), CIRCLE({r.ra},{r.dec},{r.rad_deg:.6f})) AND g.source_id != {r.source_id} "
         f"AND g.parallax > {r.parallax / 2:.4f}")
    fd, out = tempfile.mkstemp(suffix='.csv'); os.close(fd)
    for _ in range(4):
        if subprocess.run(['bash', 'scripts/tap.sh', q, out], capture_output=True).returncode == 0:
            t = pd.read_csv(out); os.remove(out); return t
    raise RuntimeError(f'TAP failed for {r.source_id}')
# cache: hosts already searched are listed in data/wide_hosts_done.csv (a host may have no neighbours at all)
DONE = 'data/wide_hosts_done.csv'
done = set(pd.read_csv(DONE).source_id) if os.path.exists(DONE) else set()
todo = [r for r in h.itertuples() if r.source_id not in done]
if todo:
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(cone, todo))
    old = [pd.read_csv(RAW)] if os.path.exists(RAW) else []
    pd.concat(old + parts, ignore_index=True).drop_duplicates(['host_id', 'source_id']).sort_values(['host_id', 'source_id']).to_csv(RAW, index=False)
    pd.DataFrame({'source_id': sorted(done | {r.source_id for r in todo})}).to_csv(DONE, index=False)

nb = pd.read_csv(RAW).merge(h.rename(columns={'source_id': 'host_id', 'parallax': 'h_plx', 'parallax_error': 'h_plx_err',
                                              'pmra': 'h_pmra', 'pmdec': 'h_pmdec', 'ra': 'h_ra', 'dec': 'h_dec'}), on='host_id')
dplx = (nb.parallax - nb.h_plx).abs()
bfac = np.where(nb.sep_arcsec < 4, 6.0, 3.0)
nb['plx_ok'] = (dplx < bfac * np.hypot(nb.parallax_error, nb.h_plx_err)) & (nb.parallax / nb.parallax_error > 5) & (nb.h_plx / nb.h_plx_err > 5)
nb['s_au'] = nb.sep_arcsec * 1000.0 / nb.h_plx
dra, dde = nb.pmra - nb.h_pmra, nb.pmdec - nb.h_pmdec
dpm = np.hypot(dra, dde)                                                                 # mas/yr
sig_dpm = np.sqrt((dra ** 2 * nb.pmra_error.fillna(np.inf) ** 2 + dde ** 2 * nb.pmdec_error.fillna(np.inf) ** 2) / dpm ** 2)  # Eq. 5
nb['dvtan_kms'] = 4.74047 * dpm / nb.h_plx
nb['pm_ok'] = dpm < 0.44 * nb.h_plx ** 1.5 * nb.sep_arcsec ** -0.5 + 2 * sig_dpm
nb['dv_max_kms'] = 4.74047 * (0.44 * nb.h_plx ** 1.5 * nb.sep_arcsec ** -0.5) / nb.h_plx
comp = nb[nb.plx_ok & nb.pm_ok & (nb.s_au < 10000)].copy()
T_HALF = 66 / 12 / 2                                                                     # yr
comp['acc_disp_mas_1msun'] = 0.5 * 4 * np.pi ** 2 / comp.s_au ** 2 * T_HALF ** 2 * comp.h_plx   # au -> mas via parallax
comp = comp[['host_id', 'gaia_candidate_id', 'reliability', 'source_id', 'sep_arcsec', 's_au', 'parallax', 'h_plx', 'dvtan_kms',
             'dv_max_kms', 'acc_disp_mas_1msun', 'phot_g_mean_mag', 'bp_rp', 'radial_velocity']].rename(columns={'source_id': 'companion_id'})
comp.sort_values(['host_id', 's_au']).to_csv('results/wide_companions.csv', index=False)
print(len(h), 'hosts;', comp.host_id.nunique(), 'with a co-moving companion within 10 000 au;',
      (comp.s_au < 1000).sum(), 'companions inside 1000 au')
