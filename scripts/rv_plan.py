"""Radial-velocity follow-up plan for the HZ candidates and a test of the luminous-companion case with the DR4 RVS
time-series statistics. Deterministic, offline (inputs: results/hz_targets.csv, results/detectability.csv, results/sample.csv,
data/orbits*.csv, data/rvs_stats.csv). Writes results/rv_plan.csv, results/rvs_test.csv and results/rv_plan.json.

(1) Observing plan. For every HZ planet: the predicted semi-amplitude K (detectability.py), G, the months in which the host
    is opposite the Sun (best visibility), whether it is reachable from a northern (La Palma, +28.8 deg) or southern
    (La Silla, -29.3 deg) site (|dec - latitude| < 60 deg, i.e. airmass < 2 at transit), and the dates of the first RV maximum and minimum
    after 2027 January 1 from the DR4 period, eccentricity, omega and periastron time (t_periastron in days from J2017.5).
    Astrometry cannot tell omega from omega + 180 deg, so which extremum is the maximum is unknown; observing near both
    measures K either way. The phase uncertainty at 2027.5 is sigma_P x (cycles since J2017.5) (sigma_Tp is small).
(2) Luminous-companion test. A stellar companion (>= 80 M_J) on the DR4 orbit would move the host by K_80 = K(80 M_J), several
    km/s for most hosts, which the DR4 RVS time series would show as excess scatter. From the robust RV standard deviation s,
    and the number of transits N, a conservative 95% upper limit on the rms of an orbital signal is
    s_max^2 = (N - 1) s^2 / chi2_{0.05}(N - 1), attributing all the scatter to the orbit, and K_max = s_max / r(e, omega), where r is the rms over time of
    cos(nu + omega) + e cos(omega). The companion mass that K_max allows (DR4 inclination) is M2_max. M2_max < 80 M_J
    excludes a stellar companion unless its lines blend with the host's (a near-twin, which would instead make the host
    overluminous; that case is what DPAC's p_dark tests). The same test is applied, as a control, to DR4 companions whose
    dark-companion mass already exceeds 100 M_J (certainly stellar)."""
import numpy as np, pandas as pd, json
from scipy.stats import chi2
G = 6.674e-11; MSUN = 1.989e30; MJ = 9.547919e-4; DAY = 86400.0
J2017_5 = 2457936.875; J2027 = 2461406.5; J2029 = 2462137.5      # BJD of 2017.5, 2027 Jan 1, 2029 Jan 1

def kepler_E(M, e):
    E = M + e * np.sin(M)
    for _ in range(60): E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E
def shape(t, P, e, w, tp):
    """cos(nu + omega) + e cos(omega) at BJD t."""
    E = kepler_E(2 * np.pi * (t - (J2017_5 + tp)) / P, e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return np.cos(nu + w) + e * np.cos(w)
NU_EFF = 0.37
def rms_factor(e, w, n=4000):
    """rms over time of the RV shape (mean removed)."""
    M = np.linspace(0, 2 * np.pi, n, endpoint=False); E = kepler_E(M, e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    v = np.cos(nu + w) + e * np.cos(w); return float(v.std())
def Kfun(m2_msun, m1, P_d, e, sini):
    return (2 * np.pi * G / (P_d * DAY)) ** (1 / 3) * m2_msun * MSUN * sini / ((m1 + m2_msun) * MSUN) ** (2 / 3) / np.sqrt(1 - e ** 2)
def m2_from_K(K, m1, P_d, e, sini):
    lo, hi = 1e-5, 10.0
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if Kfun(mid, m1, P_d, e, sini) < K: lo = mid
        else: hi = mid
    return mid

orb = pd.concat([pd.read_csv('data/orbits.csv'), pd.read_csv('data/orbits_supp.csv')], ignore_index=True)
def attach_orbit(df):
    """omega, t_periastron and errors of the adopted solution (matched on source and period)."""
    m = df.merge(orb[['source_id', 'period', 'period_error', 'arg_periastron', 't_periastron', 'inclination']].rename(
        columns={'period': 'P_o', 'inclination': 'inc_o'}), on='source_id', how='left')
    m = m[(m.P_o / m.period - 1).abs() < 1e-6].drop_duplicates('source_id')
    return df.merge(m[['source_id', 'period_error', 'arg_periastron', 't_periastron']], on='source_id', how='left')

h = attach_orbit(pd.read_csv('results/hz_targets.csv'))
h = h.merge(pd.read_csv('results/detectability.csv')[['source_id', 'K_planet_ms']], on='source_id')
h['rank_all'] = np.arange(1, len(h) + 1)
# ---- (1) observing plan
opp = ((h.ra.values / 360.0) + 0.5 + 79.0 / 365.25) % 1.0          # fraction of the year at which the Sun is at RA + 180 deg
h['opposition_month'] = (np.floor(opp * 12) % 12 + 1).astype(int)   # 1 = January
h['north_ok'] = (h.dec - 28.8).abs() < 60; h['south_ok'] = (h.dec + 29.3).abs() < 60
ext1, ext2, sph = [], [], []
for r in h.itertuples():
    if not np.isfinite(r.t_periastron): ext1.append(np.nan); ext2.append(np.nan); sph.append(np.nan); continue
    # first local maximum and first local minimum of the predicted curve after 2027 January 1 (window of 1.1 periods)
    tt = np.linspace(J2027, J2027 + 1.1 * r.period, 20000)
    v = shape(tt, r.period, min(r.eccentricity, 0.97), np.radians(r.arg_periastron), r.t_periastron)
    imax = np.where((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]))[0] + 1; imin = np.where((v[1:-1] <= v[:-2]) & (v[1:-1] < v[2:]))[0] + 1
    ext1.append(tt[imax[0]]); ext2.append(tt[imin[0]])
    sph.append(float(np.nan_to_num(r.period_error)) * (J2027 + 182.6 - J2017_5) / r.period)
h['rv_extremum_a_bjd'] = ext1; h['rv_extremum_b_bjd'] = ext2; h['phase_unc_2027p5_d'] = sph
h['new'] = h.known_system.isna(); h['AB'] = h.reliability.isin(['A_gold', 'B_strict'])
plan_cols = ['rank_all', 'gaia_candidate_id', 'source_id', 'reliability', 'new', 'phot_g_mean_mag', 'dec', 'dist_pc', 'm2_mj', 'period',
             'eccentricity', 'K_planet_ms', 'opposition_month', 'north_ok', 'south_ok', 'rv_extremum_a_bjd', 'rv_extremum_b_bjd',
             'phase_unc_2027p5_d', 'score']
h[plan_cols].to_csv('results/rv_plan.csv', index=False)
nab = h[h.new & h.AB]
res = dict(n_new_AB=int(len(nab)), n_new_AB_G12_K30=int(((nab.phot_g_mean_mag < 12) & (nab.K_planet_ms > 30)).sum()),
           median_K_new_AB=float(nab.K_planet_ms.median()),
           n_new_AB_phase_unc_lt_P10=int((nab.phase_unc_2027p5_d < nab.period / 10).sum()))

# ---- (2) RVS test
rv = pd.read_csv('data/rvs_stats.csv').drop_duplicates('source_id')
def rvs_test(df, label):
    t = df.drop(columns=[c for c in df.columns if c in rv.columns and c != 'source_id']).merge(rv, on='source_id', how='inner')
    t = t[t.rv_nb_stat_transits_robust.fillna(0) >= 5].copy()
    N = t.rv_nb_stat_transits_robust.values; s = t.rv_std_dev_robust.values; sig = t.rv_mean_of_errors_robust.values
    # conservative: all of the observed scatter is attributed to the orbit (no noise is subtracted), because the per-transit
    # errors of bright stars can be overestimated, which would make a noise-subtracted limit too tight. The DR4 standard
    # deviation is a robust (quantile-based) estimate, whose sampling distribution is wider than that of the classical one:
    # we use chi^2 with an effective NU_EFF (N - 1) degrees of freedom, the efficiency of an interquartile-range estimator for
    # Gaussian data (calibrated by the injection test below).
    nu = np.maximum(NU_EFF * (N - 1), 1.0)
    t['s_max_kms'] = s * np.sqrt(nu / chi2.ppf(0.05, nu))
    t['excess_kms'] = np.sqrt(np.clip(s ** 2 - sig ** 2, 0, None))
    sini = np.abs(np.sin(np.radians(t.inclination.values)))
    rf = np.array([rms_factor(min(e, 0.97), np.radians(w)) if np.isfinite(w) else np.sqrt(0.5)
                   for e, w in zip(t.eccentricity, t.arg_periastron)])
    t['K_max_kms'] = t.s_max_kms / rf
    e_ = t.eccentricity.clip(upper=0.97).values
    t['K80_kms'] = Kfun(80 * MJ, t.m1_use.values, t.period.values, e_, sini) / 1e3
    t['m2_max_mj'] = [m2_from_K(k * 1e3, m1, p, e, si) / MJ if k > 0 else 0.0
                      for k, m1, p, e, si in zip(t.K_max_kms, t.m1_use, t.period, e_, sini)]
    t['star_excluded'] = t.m2_max_mj < 80
    t['blend_flag'] = (t.fraction_double_lined.fillna(0) > 0) | (t.rv_assumed_sb2.astype(str).str.lower() == 'true')
    t['label'] = label
    return t
hzr = rvs_test(h, 'hz')
# injection test at the threshold: for every excluded host, an 80 MJ companion on the DR4 orbit (DR4 P, e, omega, sini),
# observed at N random epochs over the 66-month span with Gaussian errors equal to the mean RVS error, analysed exactly as
# the data (interquartile-range standard deviation, same limit). The false-exclusion rate is how often it would be excluded.
rng = np.random.default_rng(3)
fx = []
for r in hzr[hzr.star_excluded].itertuples():
    n = int(r.rv_nb_stat_transits_robust); ee = min(r.eccentricity, 0.97); om = np.radians(r.arg_periastron) if np.isfinite(r.arg_periastron) else 0.0
    nu_ = max(NU_EFF * (n - 1), 1.0); fac = np.sqrt(nu_ / chi2.ppf(0.05, nu_)) / (rms_factor(ee, om) if np.isfinite(r.arg_periastron) else np.sqrt(0.5))
    sini_ = abs(np.sin(np.radians(r.inclination))); K80 = r.K80_kms
    tt = rng.uniform(0, 2018, (300, n)); tp = rng.uniform(0, r.period, (300, 1))
    v = np.array([K80 * shape(tt[i], r.period, ee, om, tp[i, 0]) for i in range(300)]) + rng.normal(0, r.rv_mean_of_errors_robust, (300, n))
    q75, q25 = np.percentile(v, [75, 25], axis=1); srob = (q75 - q25) / 1.349
    m2 = np.array([m2_from_K(k * 1e3, r.m1_use, r.period, ee, sini_) / MJ for k in srob * fac])
    fx.append(float((m2 < 80).mean()))
hzr.loc[hzr.star_excluded, 'false_excl_rate'] = fx
res['inj_mean_false_excl'] = float(np.mean(fx)); res['inj_n_gt5pct'] = int((np.array(fx) > 0.05).sum()); res['inj_n'] = len(fx)
res['n_hz_star_excluded_nominal'] = int(hzr.star_excluded.sum())
# a stellar companion counts as excluded only where the injected 80 MJ companion is falsely excluded in at most 5% of trials
hzr['star_excluded_nominal'] = hzr.star_excluded
hzr['star_excluded'] = hzr.star_excluded & (hzr.false_excl_rate.fillna(1) <= 0.05)
res['median_K80_excluded_kms'] = float(hzr[hzr.star_excluded].K80_kms.median())
res['n_excl_K80_lt_2sig'] = int((hzr.star_excluded & (hzr.K80_kms < 2 * hzr.rv_mean_of_errors_robust)).sum())
# control: DR4 'Orbital' solutions within 50 pc with 300 < P < 2000 d whose dark-companion mass function a1^3/P^2 exceeds
# 0.003 Msun (data/rvs_control_*.csv; the first 1500 such orbits returned by the archive), i.e. M2 > ~0.17 Msun for a
# 1 Msun host: certainly stellar companions. Host mass 1 Msun is assumed.
co = pd.read_csv('data/rvs_control_orbits.csv')
co['fm'] = (co.semi_major_axis / co.parallax) ** 3 / (co.period / 365.25) ** 2
co = co[co.fm > 0.003].copy(); co['m1_use'] = 1.0
_m = (co.fm.values * 1.0) ** (1 / 3)
for _ in range(40): _m = (co.fm.values * (1.0 + _m) ** 2) ** (1 / 3)
co['m2_mj'] = _m / MJ; co['gaia_candidate_id'] = ''; co['reliability'] = 'control'; co['p_dark'] = np.nan
rv_ctl = pd.read_csv('data/rvs_control_rvs.csv').drop_duplicates('source_id')
_rv = rv; rv = rv_ctl; ctl = rvs_test(co, 'control_stellar'); rv = _rv
ctl['rv_chisq_pvalue'] = np.nan
# known HZ planets confirmed by period match: the test must not exclude their own (planetary) mass
vk = pd.read_csv('results/validation_known.csv')
kn = hzr[hzr.source_id.isin(vk.source_id)]
res.update(n_hz=int(len(h)), n_hz_rvs=int(len(hzr)), n_hz_star_excluded=int(hzr.star_excluded.sum()),
           n_hz_star_excluded_AB=int((hzr.star_excluded & hzr.reliability.isin(['A_gold', 'B_strict'])).sum()),
           n_hz_rvs_AB=int(hzr.reliability.isin(['A_gold', 'B_strict']).sum()),
           n_hz_star_excluded_C=int((hzr.star_excluded & (hzr.reliability == 'C_other')).sum()),
           n_hz_rvs_C=int((hzr.reliability == 'C_other').sum()),
           n_hz_star_excluded_new=int((hzr.star_excluded & hzr.new).sum()), n_hz_rvs_new=int(hzr.new.sum()),
           n_hz_blend=int(hzr.blend_flag.sum()), n_hz_excess_gt_K80=int((hzr.excess_kms > hzr.K80_kms / np.sqrt(2)).sum()),
           median_K80_kms=float(hzr.K80_kms.median()), median_sigma_kms=float(hzr.rv_mean_of_errors_robust.median()),
           median_m2max_mj=float(hzr.m2_max_mj.median()), median_N=float(hzr.rv_nb_stat_transits_robust.median()),
           n_known_validated_rvs=int(len(kn)), n_known_validated_not_excluded=int((kn.m2_max_mj >= kn.m2_mj).sum()),
           n_control=int(len(ctl)), n_control_not_excluded=int((ctl.m2_max_mj >= 80).sum()),
           n_control_consistent_own_mass=int((ctl.m2_max_mj >= 0.8 * ctl.m2_mj).sum()), median_control_m2_mj=float(ctl.m2_mj.median()),
           n_tierB_pdark_lt05_rvs=int(((hzr.reliability == 'B_strict') & (hzr.p_dark < 0.5)).sum()),
           n_tierB_pdark_lt05_excluded=int(((hzr.reliability == 'B_strict') & (hzr.p_dark < 0.5) & hzr.star_excluded).sum()),
           n_known_pdark=int(h[h.known_system.notna()].p_dark.notna().sum()),
           n_known_pdark_lt0p1=int((h[h.known_system.notna()].p_dark < 0.1).sum()),
           n_val_pdark=int(h[h.source_id.isin(vk.source_id)].p_dark.notna().sum()),
           n_val_pdark_lt0p1=int((h[h.source_id.isin(vk.source_id)].p_dark < 0.1).sum()))
hzr['rv_variable'] = hzr.rv_chisq_pvalue < 1e-3          # DPAC constancy test
res['by_tier'] = {k: dict(n=int(len(g)), excluded=int(g.star_excluded.sum()), variable=int(g.rv_variable.sum()),
                          n_pvalue=int(g.rv_chisq_pvalue.notna().sum())) for k, g in hzr.groupby('reliability')}
res['n_hz_rv_variable'] = int(hzr.rv_variable.sum()); res['n_hz_pvalue'] = int(hzr.rv_chisq_pvalue.notna().sum())
res['n_hz_variable_and_excluded'] = int((hzr.rv_variable & hzr.star_excluded).sum())
res['variable_and_excluded'] = list(hzr[hzr.rv_variable & hzr.star_excluded].gaia_candidate_id)
res['n_hz_rv_variable_new_AB'] = int((hzr.rv_variable & hzr.new & hzr.reliability.isin(['A_gold', 'B_strict'])).sum())
cols = ['source_id', 'gaia_candidate_id', 'reliability', 'p_dark', 'rv_nb_stat_transits_robust', 'rv_std_dev_robust',
        'rv_mean_of_errors_robust', 'excess_kms', 's_max_kms', 'K_max_kms', 'K80_kms', 'm2_max_mj', 'star_excluded', 'blend_flag', 'rv_chisq_pvalue', 'rv_variable', 'false_excl_rate', 'label']
ctl['rv_variable'] = np.nan; ctl['false_excl_rate'] = np.nan
pd.concat([hzr[cols], ctl[cols]]).to_csv('results/rvs_test.csv', index=False)
json.dump(res, open('results/rv_plan.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
