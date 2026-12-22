"""Compare archival HARPS radial velocities (the HARPS RV database of Trifonov et al. 2020, in its update by Perdelwitz et
al. 2024, VizieR J/A+A/683/A125, spectra to January 2022) with the RV curves predicted by the DR4 astrometric orbits of
the HZ planets. Network step (fetched once, incremental): data/harps_list.tsv and data/harps_rvs.csv.
Writes results/archival_rv.csv.

For a dark companion the star's RV semi-amplitude follows from the astrometry alone,
    K = 2 pi a0 sin i / (varpi P sqrt(1 - e^2)),
and the RV curve is v = K [cos(nu + omega) + e cos(omega)] + gamma. Astrometry cannot tell omega from omega + 180 deg,
so the sign of K is free. HARPS RVs before and after the 2015 fibre upgrade get separate offsets (RVBank zero points are
computed separately for the two). Errors are inflated by a 5 m/s jitter term. For each star we fit
  (0) offsets only, (1) offsets + the DR4 curve with K fixed at its astrometric value (better of the two signs) and
  (2) offsets + the DR4 curve shape with K free (linear least squares), and
  (3) offsets + a Keplerian with the DR4 period and eccentricity only (phase, omega and K free; grid in phase), which
      asks whether the RVs show a signal at the DR4 period at all,
and report the chi-square of each and the fitted K against the predicted one. The predicted K is propagated by Monte
Carlo from the DR4 errors of a0, parallax, inclination, e and P (independent Gaussians); a planet is 'consistent' if the
RVs show a signal at the DR4 period (test 3) whose K lies inside the central 95% of the predicted K.
Hosts with fewer than 5 RVs are listed with verdict 'too few RVs'.
"""
import numpy as np, pandas as pd, os, io, requests
VZ = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
J2017_5 = 2457936.875                       # BJD of the DR4 reference epoch; t_periastron is in days from it
UPGRADE = 2457174.5                         # HARPS fibre upgrade, 2015 May 29
JIT = 5.0                                   # m/s
def vz(params):
    r = requests.get(VZ, params=params, timeout=300); r.raise_for_status()
    lines = [l for l in r.text.splitlines() if l and not l.startswith('#')]
    return pd.read_csv(io.StringIO('\n'.join([lines[0]] + lines[3:])), sep='\t', dtype=str)
if not os.path.exists('data/harps_list.tsv'):
    vz({'-source': 'J/A+A/683/A125/table1', '-out': 'Target,RAJ2000,DEJ2000', '-out.max': 'unlimited'}).to_csv('data/harps_list.tsv', sep='\t', index=False)
lst = pd.read_csv('data/harps_list.tsv', sep='\t', dtype=str)
lst['Name'] = lst.Target.str.strip()
from astropy.coordinates import SkyCoord
import astropy.units as u
c = SkyCoord(pd.to_numeric(lst.RAJ2000).values * u.deg, pd.to_numeric(lst.DEJ2000).values * u.deg)
hz = pd.read_csv('results/hz_targets.csv')
# the list positions are J2000 for most stars but of later epochs for some (e.g. GJ 876), so match along the proper-motion
# path between 2000 and 2017.5, and keep
# every database name within 3 arcsec (a star can appear under two names, e.g. HD 221420 and GJ 4340)
names = {}
for ep in np.arange(2000.0, 2017.6, 0.5):
    dt = ep - 2017.5
    ra0 = hz.ra + hz.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(hz.dec)); de0 = hz.dec + hz.pmdec.fillna(0) * dt / 3.6e6
    h = SkyCoord(ra0.values * u.deg, de0.values * u.deg)
    ih, il, _, _ = c.search_around_sky(h, 3 * u.arcsec)
    for a_, b_ in zip(ih, il): names.setdefault(hz.source_id.iloc[a_], set()).add(lst.Name.iloc[b_])
hz['rvbank_name'] = hz.source_id.map(lambda sid: '+'.join(sorted(names[sid])) if sid in names else None)
m = hz[hz.rvbank_name.notna()].copy()
have = set(pd.read_csv('data/harps_rvs.csv').Name.str.strip()) if os.path.exists('data/harps_rvs.csv') else set()
new = sorted({n for g in m.rvbank_name for n in g.split('+')} - have)          # fetch only stars not yet cached
if new:
    parts = [pd.read_csv('data/harps_rvs.csv', dtype=str)] if have else []
    for n in new:
        x = vz({'-source': 'J/A+A/683/A125/table4', 'Target': n, '-out': 'Target,BJD,DRVmlcnzp,e_DRVmlcnzp', '-out.max': 'unlimited'})
        parts.append(x.rename(columns={'Target': 'Name'}) if len(x) else pd.DataFrame({'Name': [n], 'BJD': [None], 'DRVmlcnzp': [None], 'e_DRVmlcnzp': [None]}))
    pd.concat(parts).to_csv('data/harps_rvs.csv', index=False)
rv = pd.read_csv('data/harps_rvs.csv')
rv['Name'] = rv.Name.str.strip()
for col in ['BJD', 'DRVmlcnzp', 'e_DRVmlcnzp']: rv[col] = pd.to_numeric(rv[col], errors='coerce')
rv = rv.dropna(subset=['BJD', 'DRVmlcnzp', 'e_DRVmlcnzp'])

def kepler_E(M, e):
    E = M + e * np.sin(M)
    for _ in range(60): E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E
def shape(t, P, e, w, tp):                  # RV curve for K = 1 without the constant
    M = 2 * np.pi * (t - (J2017_5 + tp)) / P
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(kepler_E(M, e) / 2), np.sqrt(1 - e) * np.cos(kepler_E(M, e) / 2))
    return np.cos(nu + w) + e * np.cos(w)
o = pd.concat([pd.read_csv('data/orbits.csv'), pd.read_csv('data/orbits_supp.csv')])
rows, few = [], []
rng = np.random.default_rng(7)
for r in m.itertuples():
    x = rv[rv.Name.isin(r.rvbank_name.split('+'))].sort_values('BJD')
    _rsd = 1.4826 * np.median(np.abs(x.DRVmlcnzp - x.DRVmlcnzp.median()))
    x = x[np.abs(x.DRVmlcnzp - x.DRVmlcnzp.median()) < max(10 * _rsd, 1000.0)]   # drop gross outliers (km/s level)
    if len(x) < 5:
        few.append(dict(source_id=r.source_id, gaia_candidate_id=r.gaia_candidate_id, rvbank_name=r.rvbank_name, reliability=r.reliability,
                        known_system=r.known_system, n_rv=len(x), verdict='too few RVs')); continue
    oo = o[(o.source_id == r.source_id) & (o.solution_type == r.sol_type)].iloc[0]
    t, y = x.BJD.values, x.DRVmlcnzp.values; s = np.sqrt(x.e_DRVmlcnzp.values ** 2 + JIT ** 2)
    pre = (t < UPGRADE)            # one zero point per database name and per side of the fibre upgrade
    D = np.column_stack([((x.Name.values == n) & (pre == side)).astype(float) for n in sorted(set(x.Name)) for side in (True, False)])
    D = D[:, D.sum(0) > 0]
    e = min(oo.eccentricity, 0.97); w = np.radians(oo.arg_periastron)
    a1_au = oo.semi_major_axis / oo.parallax
    Kpred = 29784.7 * a1_au * np.sin(np.radians(oo.inclination)) / (oo.period / 365.25 * np.sqrt(1 - e ** 2))
    def dr(v, sv, n=4000):   # Gaussian draws; a missing or placeholder (>= 1e5) error means the value was not fitted
        sv = sv if np.isfinite(sv) and sv < 1e5 else 0.0
        return v + sv * rng.standard_normal(n)
    ie = oo.inclination_error
    _a0, _pl = np.clip(dr(oo.semi_major_axis, oo.semi_major_axis_error), 1e-4, None), np.clip(dr(oo.parallax, oo.parallax_error), 1e-3, None)
    _i = dr(oo.inclination, ie); _P = np.clip(dr(oo.period, oo.period_error), 1, None)
    _e = np.clip(dr(e, oo.eccentricity_error if oo.eccentricity_error < 1 else np.nan), 0, 0.97)
    Ks = 29784.7 * _a0 / _pl * np.abs(np.sin(np.radians(_i))) / (_P / 365.25 * np.sqrt(1 - _e ** 2))
    Klo, Khi = np.percentile(Ks, [2.5, 97.5])
    f = shape(t, oo.period, e, w, oo.t_periastron)
    def chi2(X, yy):
        Xw, yw = X / s[:, None], yy / s
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None); return float(np.sum((yw - Xw @ beta) ** 2)), beta
    c0, _ = chi2(D, y)
    c1 = min(chi2(D, y - Kpred * f)[0], chi2(D, y + Kpred * f)[0])
    c2, beta = chi2(np.column_stack([D, f]), y)
    Xw = np.column_stack([D, f]) / s[:, None]; cov = np.linalg.inv(Xw.T @ Xw)
    c3, K3 = np.inf, np.nan
    for tp in np.linspace(0, oo.period, 400, endpoint=False):
        M = 2 * np.pi * (t - (J2017_5 + tp)) / oo.period; Ek = kepler_E(M, e)
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(Ek / 2), np.sqrt(1 - e) * np.cos(Ek / 2))
        cc, bb = chi2(np.column_stack([D, np.cos(nu) + e, np.sin(nu)]), y)
        if cc < c3: c3, K3 = cc, float(np.hypot(bb[-2], bb[-1]))
    rows.append(dict(source_id=r.source_id, gaia_candidate_id=r.gaia_candidate_id, rvbank_name=r.rvbank_name, reliability=r.reliability,
                     known_system=r.known_system, n_rv=len(x), span_d=t.max() - t.min(), rms=np.std(y - D @ chi2(D, y)[1]),
                     period=oo.period, K_pred=Kpred, K_fit=abs(beta[-1]), K_fit_err=np.sqrt(cov[-1, -1]),
                     chi2_const=c0, chi2_dr4_fixedK=c1, chi2_dr4_freeK=c2, chi2_dr4_period=c3, K_period=K3, K_pred_lo95=Klo, K_pred_hi95=Khi, dof_const=len(x) - D.shape[1]))
res = pd.DataFrame(rows)
res['ratio_K'] = res.K_fit / res.K_pred
res['dr4_curve_preferred'] = res.chi2_dr4_fixedK < res.chi2_const - 9        # >3 sigma improvement with no free parameter
# verdict. The test uses the full DR4 orbit (period, eccentricity, omega and periastron time) with K free (fit 2): the RVs
# must prefer it over a constant by chi2 > 25, and its K must lie inside the central 95% of the predicted K. Where the
# prediction spans more than a factor of 10 (weak astrometric orbits) the amplitude test is void: 'unconstrained'.
# Fit 3 (DR4 P and e, free phase) is kept as a diagnostic. GJ 876 (inner planets at 30 and 61 d) and HD 169830
# (planet b, 226 d, K ~ 80 m/s) are not tested: their RVs are dominated by planets a single Keplerian does not model.
res['signal_at_P'] = res.chi2_const - res.chi2_dr4_period > 25
res['dr4_orbit_signal'] = res.chi2_const - res.chi2_dr4_freeK > 25
res['K_agrees'] = (res.K_fit >= res.K_pred_lo95) & (res.K_fit <= res.K_pred_hi95)
res['K_pred_span'] = res.K_pred_hi95 / res.K_pred_lo95
res['verdict'] = np.where(res.dr4_orbit_signal & res.K_agrees, 'consistent', 'inconsistent')
res.loc[res.K_pred_span > 10, 'verdict'] = 'unconstrained'
res.loc[res.rvbank_name.str.contains('GJ876|HD169830'), 'verdict'] = 'multi-planet'
res = pd.concat([res, pd.DataFrame(few)], ignore_index=True)
res.to_csv('results/archival_rv.csv', index=False)
print(len(m), 'HZ hosts in the HARPS RV database;', int((res.verdict != 'too few RVs').sum()), 'with >= 5 RVs')
print(res[['gaia_candidate_id', 'rvbank_name', 'n_rv', 'span_d', 'rms', 'period', 'K_pred', 'K_fit', 'K_fit_err', 'chi2_const', 'chi2_dr4_fixedK', 'chi2_dr4_freeK', 'chi2_dr4_period', 'K_period', 'K_pred_lo95', 'K_pred_hi95', 'verdict']].round(1).to_string())
