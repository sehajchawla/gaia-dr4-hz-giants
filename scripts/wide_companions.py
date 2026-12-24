"""Search Gaia DR4 for wide, co-moving companions of the HZ hosts.
Network step: for each host, a cone search in gaiadr4.gaia_source out to a projected separation of 20 000 au
(data/wide_neighbours.csv, fetched once; hosts already searched are listed in data/wide_hosts_done.csv).
Following El-Badry, Rix & Heintz (2021, Sect. 2), a neighbour within 10 000 au is a companion if
  - both parallaxes have parallax_over_error > 5 and agree within b sigma (their Eq. 2), with b = 6 for separations
    below 4 arcsec, where Gaia parallax errors are underestimated, and b = 3 otherwise, and
  - the proper-motion difference is below the maximum for a bound circular orbit of 5 Msun total mass,
    Delta mu < 0.44 mas/yr (varpi/mas)^1.5 (theta/arcsec)^-0.5, plus twice its uncertainty (their Eq. 3; the host's
    proper-motion errors are not in our extract and are neglected, as they are smaller than the neighbour's).
For each companion we also bound the astrometric acceleration it imposes on the host: the displacement from uniform motion
over half the 66-month DR4 baseline, 0.5 G M_c / s^2 (T/2)^2, for M_c = 1 Msun at the projected separation s (an upper
limit for companions of 1 Msun or less, since s is a lower limit to the true separation), in mas.
Hosts whose gaia_source entry lacks a five-parameter solution use the parallax and proper motion of their orbit solution.
Writes results/wide_companions.csv.
"""
import numpy as np, pandas as pd, os, subprocess, tempfile, json, time, shutil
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

def cone(r, ddec=0.0):
    dec = r.dec + ddec
    q = (f"SELECT {r.source_id} AS host_id, g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, g.pmra_error, "
         f"g.pmdec, g.pmdec_error, g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.radial_velocity, g.radial_velocity_error, "
         f"DISTANCE(POINT({r.ra},{dec}), POINT(g.ra,g.dec))*3600 AS sep_arcsec FROM gaiadr4.gaia_source AS g "
         f"WHERE 1=CONTAINS(POINT(g.ra,g.dec), CIRCLE({r.ra},{dec},{r.rad_deg:.6f})) AND g.source_id != {r.source_id} "
         f"AND g.parallax > {r.parallax / 2:.4f}")
    fd, out = tempfile.mkstemp(suffix='.csv'); os.close(fd)
    for k in range(8):
        if subprocess.run(['bash', 'scripts/tap.sh', q, out], capture_output=True).returncode == 0:
            t = pd.read_csv(out); os.remove(out); return t
        time.sleep(15 * (k + 1))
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

# chance alignments (El-Badry et al. 2021, Sect. 3): the same cone search around a position shifted by 0.5 deg in declination
# (away from the pole), with the host's parallax and proper motion; every "companion" found there is a chance alignment
RAW_SH = 'data/wide_neighbours_shifted.csv'
if not os.path.exists(RAW_SH):
    PART = 'data/wide_shifted_parts'; os.makedirs(PART, exist_ok=True)     # per-host cache, removed once complete
    def _sh(r):
        fn = f'{PART}/{r.source_id}.csv'
        if not os.path.exists(fn): cone(r, -0.5 if r.dec > 0 else 0.5).to_csv(fn, index=False)
        return pd.read_csv(fn)
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(_sh, list(h.itertuples())))
    pd.concat(parts, ignore_index=True).sort_values(['host_id', 'source_id']).to_csv(RAW_SH, index=False)
    shutil.rmtree(PART)

HCOLS = {'source_id': 'host_id', 'parallax': 'h_plx', 'parallax_error': 'h_plx_err', 'pmra': 'h_pmra', 'pmdec': 'h_pmdec', 'ra': 'h_ra', 'dec': 'h_dec'}
def select(raw):
    nb = raw.merge(h.rename(columns=HCOLS), on='host_id')
    dplx = (nb.parallax - nb.h_plx).abs()
    bfac = np.where(nb.sep_arcsec < 4, 6.0, 3.0)
    nb['plx_ok'] = (dplx < bfac * np.hypot(nb.parallax_error, nb.h_plx_err)) & (nb.parallax / nb.parallax_error > 5) & (nb.h_plx / nb.h_plx_err > 5)
    nb['s_au'] = nb.sep_arcsec * 1000.0 / nb.h_plx
    dra, dde = nb.pmra - nb.h_pmra, nb.pmdec - nb.h_pmdec
    dpm = np.hypot(dra, dde)                                                             # mas/yr
    sig_dpm = np.sqrt((dra ** 2 * nb.pmra_error.fillna(np.inf) ** 2 + dde ** 2 * nb.pmdec_error.fillna(np.inf) ** 2) / dpm ** 2)
    nb['dvtan_kms'] = 4.74047 * dpm / nb.h_plx
    nb['pm_ok'] = dpm < 0.44 * nb.h_plx ** 1.5 * nb.sep_arcsec ** -0.5 + 2 * sig_dpm      # their Eq. 3
    nb['dv_max_kms'] = 4.74047 * (0.44 * nb.h_plx ** 1.5 * nb.sep_arcsec ** -0.5) / nb.h_plx
    return nb
nb = select(pd.read_csv(RAW))
sh = select(pd.read_csv(RAW_SH))
CH = dict(n_hosts=int(len(h)), n_chance_10k=int((sh.plx_ok & sh.pm_ok & (sh.s_au < 10000)).sum()),
          n_chance_hosts_10k=int(sh[sh.plx_ok & sh.pm_ok & (sh.s_au < 10000)].host_id.nunique()),
          n_chance_20k=int((sh.plx_ok & sh.pm_ok & (sh.s_au < 20000)).sum()))
# companions between 10 000 and 20 000 au (the cone searches reach 20 000 au)
far = nb[nb.plx_ok & nb.pm_ok & (nb.s_au >= 10000) & (nb.s_au < 20000)]
CH['n_hosts_10k_20k'] = int(far.host_id.nunique()); CH['n_hosts_10k_20k_only'] = 0
# neighbours brighter than the host within 10 arcsec, whatever their parallax and proper motion (among the cone results,
# which require parallax > half the host's): they can disturb the host's astrometry even when they fail the tests
hg = hz.set_index('source_id').phot_g_mean_mag
br = nb[(nb.sep_arcsec < 10) & (nb.phot_g_mean_mag < nb.host_id.map(hg))]
comp = nb[nb.plx_ok & nb.pm_ok & (nb.s_au < 10000)].copy()
CH['n_hosts_10k_20k_only'] = int(len(set(far.host_id) - set(comp.host_id)))
CH['far_only'] = sorted(hz.set_index('source_id').gaia_candidate_id.reindex(sorted(set(far.host_id) - set(comp.host_id))).tolist())
CH['bright_neighbour_10as'] = [dict(host=hz.set_index('source_id').gaia_candidate_id[r.host_id], sep_arcsec=float(r.sep_arcsec),
                                    G=float(r.phot_g_mean_mag), G_host=float(hg[r.host_id]), ruwe=float(r.ruwe),
                                    plx=float(r.parallax), plx_host=float(r.h_plx), plx_ok=bool(r.plx_ok), pm_ok=bool(r.pm_ok))
                               for r in br.itertuples()]
T_HALF = 66 / 12 / 2                                                                     # yr
comp['acc_disp_mas_1msun'] = 0.5 * 4 * np.pi ** 2 / comp.s_au ** 2 * T_HALF ** 2 * comp.h_plx   # au -> mas via parallax

# ---- exploratory: sense of the planet's orbit on the sky against that of the wide pair (cf. Dubey et al. 2026), and the
# von Zeipel-Lidov-Kozai timescale of the companion acting on the planet
# planet: i < 90 deg means the position angle increases (counterclockwise on the sky); wide pair: sign of d(PA)/dt of the
# companion relative to the host, L = dN * dmu_E - dE * dmu_N (east = RA direction), significance from the companion's
# proper-motion errors (the host's are neglected)
oo = o.set_index('source_id')
dE = (comp.ra - comp.h_ra) * np.cos(np.radians(comp.h_dec)) * 3600.0; dN = (comp.dec - comp.h_dec) * 3600.0   # arcsec
dmE, dmN = comp.pmra - comp.h_pmra, comp.pmdec - comp.h_pmdec
Lz = dN * dmE - dE * dmN
sLz = np.sqrt(dN ** 2 * comp.pmra_error ** 2 + dE ** 2 * comp.pmdec_error ** 2)
comp['wide_sense'] = np.sign(Lz); comp['wide_sense_snr'] = (Lz / sLz).abs()
comp['incl'] = comp.host_id.map(hz.set_index('source_id').inclination)   # adopted solution
_oi = o.merge(hz[['source_id', 'period']], on='source_id')   # error of the adopted solution, matched by period
comp['incl_err'] = comp.host_id.map(_oi[(_oi.period_x / _oi.period_y - 1).abs() < 1e-6].set_index('source_id').inclination_error)
comp['planet_sense'] = np.where(comp.incl < 90, 1.0, -1.0)
good = (comp.wide_sense_snr > 3) & ((comp.incl - 90).abs() > 2 * comp.incl_err.fillna(10.0))
# closest companion per host only
first = comp.sort_values('s_au').drop_duplicates('host_id')
gf = first[good.reindex(first.index).values]
from scipy.stats import binomtest
CH['sense'] = dict(n_measured=int(len(gf)), n_same=int((gf.wide_sense == gf.planet_sense).sum()),
                   p_binom=float(binomtest(int((gf.wide_sense == gf.planet_sense).sum()), int(len(gf)), 0.5).pvalue) if len(gf) else None)
# ZLK timescale (e.g. Naoz 2016): t = (2/(3 pi)) P_out^2 / P_in (M_tot / M_c) (1 - e_out^2)^1.5, with a_out = projected s, e_out = 0;
# companion mass from its absolute G magnitude (L ~ 10^(-0.4 (M_G - 4.67)), L = M^4 or 0.23 M^2.3); GR apsidal precession
# period 2 pi / [3 (G M)^1.5 / (c^2 a^2.5 (1 - e^2))] for the planet
hzi = hz.set_index('source_id')
MGc = comp.phot_g_mean_mag + 5 * np.log10(comp.h_plx / 100.0); Lc = 10 ** (-0.4 * (MGc - 4.67))
comp['m_comp'] = np.where(Lc > 0.43 ** 4, Lc ** 0.25, (Lc / 0.23) ** (1 / 2.3)).clip(0.08, 3.0)
m1 = comp.host_id.map(hzi.m1_use); m2 = comp.host_id.map(hzi.m2_mj) * 9.547919e-4; ain = comp.host_id.map(hzi.a_au)
Pin = np.sqrt(ain ** 3 / (m1 + m2)); Mt = m1 + m2 + comp.m_comp; Pout = np.sqrt(comp.s_au ** 3 / Mt)
comp['t_zlk_yr'] = 2 / (3 * np.pi) * Pout ** 2 / Pin * Mt / comp.m_comp
GM = 4 * np.pi ** 2 * m1; c_au_yr = 63241.077
ein = comp.host_id.map(hzi.eccentricity).clip(upper=0.9)
comp['t_gr_yr'] = 2 * np.pi / (3 * GM ** 1.5 / (c_au_yr ** 2 * ain ** 2.5 * (1 - ein ** 2)))
age = comp.host_id.map(hzi.age_flame).fillna(4.5) * 1e9
first = comp.sort_values('s_au').drop_duplicates('host_id')
f_age = first.t_zlk_yr < first.host_id.map(hzi.age_flame).fillna(4.5) * 1e9
CH['zlk'] = dict(n_hosts=int(len(first)), n_tzlk_lt_age=int(f_age.sum()),
                 n_tzlk_lt_age_and_tgr=int((f_age & (first.t_zlk_yr < first.t_gr_yr)).sum()),
                 median_tzlk_myr=float(first.t_zlk_yr.median() / 1e6))
json.dump(CH, open('results/wide_summary.json', 'w'), indent=1)
comp = comp[['host_id', 'gaia_candidate_id', 'reliability', 'source_id', 'sep_arcsec', 's_au', 'parallax', 'h_plx', 'dvtan_kms',
             'dv_max_kms', 'acc_disp_mas_1msun', 'phot_g_mean_mag', 'bp_rp', 'radial_velocity', 'ruwe', 'm_comp', 'wide_sense',
             'wide_sense_snr', 'planet_sense', 't_zlk_yr', 't_gr_yr']].rename(columns={'source_id': 'companion_id'})
comp.sort_values(['host_id', 's_au']).to_csv('results/wide_companions.csv', index=False)
print(len(h), 'hosts;', comp.host_id.nunique(), 'with a co-moving companion within 10 000 au;',
      (comp.s_au < 1000).sum(), 'companions inside 1000 au'); print(json.dumps(CH, indent=1))
