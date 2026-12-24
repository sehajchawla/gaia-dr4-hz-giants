"""Habitable exomoon & Trojan target analysis of Gaia DR4 astrometric giant-planet candidates.

Inputs (data/): candidates.csv, orbits.csv, masses.csv, gsource.csv, apxp.csv  (from scripts/fetch.sh)
Outputs (results/): sample.csv (all astrometric candidates with derived quantities),
                    hz_targets.csv (HZ sample, ranked), summary.json
Run: python3 scripts/analysis.py [--nmc 2000] [--seed 1]
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--nmc', type=int, default=2000)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--include-poorly-constrained', action='store_true')
ap.add_argument('--tag', default='baseline', help="output label; 'baseline' writes to results/, others to results/variants/<tag>/")
ap.add_argument('--ecc-mode', default='gaia', choices=['gaia', 'rvknown', 'debias', 'lucysweeney'],
                help='gaia: DR4 e; rvknown: literature e where a known planet matches; debias: subtract median DR4-literature offset')
ap.add_argument('--qk2', type=float, default=1e5 / 0.51, help='planet Q/k2')
ap.add_argument('--moon-e', type=float, default=0.001)
ap.add_argument('--moon-k2q', type=float, default=0.003, help='moon k2/Q')
ap.add_argument('--albedo', type=float, default=0.3)
ap.add_argument('--frg', type=float, default=295.0, help='runaway-greenhouse flux limit for the moon [W/m^2]')
ap.add_argument('--lum-src', default='phot', choices=['phot', 'flame'])
ap.add_argument('--lum-shift-dex', type=float, default=0.0, help='add this many dex to every photometric luminosity')
ap.add_argument('--no-write-sample', action='store_true')
ap.add_argument('--exclude-evolved', action='store_true', help='drop hosts with FLAME evolstage > 360 (subgiants and beyond)')
ap.add_argument('--no-extinction', action='store_true', help='ignore interstellar extinction (Vergely et al. 2022 map)')
ap.add_argument('--ext-scale', type=float, default=1.0, help='multiply the 3D-map A_0 by this factor')
ap.add_argument('--no-corr', action='store_true', help='ignore the DR4 correlations between parallax, a0, e and P')
ap.add_argument('--acrit-scale', type=float, default=1.0, help='multiply the prograde moon stability limit')
ap.add_argument('--acrit-model', default='rosario', choices=['rosario', 'domingos'],
                help='prograde moon limit: Rosario-Franco et al. (2020) 0.4061(1-1.1257e) R_H, or Domingos et al. (2006) 0.4895(1-1.0305e) R_H')
ap.add_argument('--period-model', default='gaia', choices=['gaia', 'empirical'],
                help="'empirical': for DR4 periods above 1400 d, draw P = P_DR4 x r with r from the ratios P_lit/P_DR4 of known planets")
args = ap.parse_args()
import os
OUT = 'results' if args.tag == 'baseline' else f'results/variants/{args.tag}'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(args.seed)

# ---------------- constants (SI) ----------------
G = 6.674e-11; MSUN = 1.989e30; MEARTH = 5.972e24
AU = 1.496e11; RJUP = 7.1492e7; REARTH = 6.371e6; YR = 3.15576e7; S0 = 1361.0
MJ_MS = 9.547919e-4; MJUP = MJ_MS * MSUN      # same Jupiter/Sun mass ratio as the N-body scripts

# Kopparapu et al. (2014) HZ coefficients (1 M_Earth): Seff_sun, a, b, c, d
from hz_limits import KOPP, seff   # Kopparapu et al. (2014) limits

# Exomoon physics parameters (stated in paper; vary in sensitivity tests)
QP_OVER_K2 = args.qk2     # Jupiter-like planet tidal Q / Love number (Barnes & O'Brien 2002 style)
F_RG = args.frg               # W/m^2 runaway-greenhouse limit, Earth-mass moon (Heller & Barnes 2013)
ALBEDO = args.albedo
MOON_E = args.moon_e             # assumed free moon eccentricity for tidal-heating edge (illustrative)
K2Q_MOON = args.moon_k2q   # Earth-like moon k2/Q (0.3/100)

def planet_radius(mp_mj):
    """Giant-planet radius (Jupiter radii): ~1 RJ for 0.3-13 MJ (Chen & Kipping 2017 plateau)."""
    return np.where(mp_mj < 0.3, (mp_mj/0.3)**0.5 * 0.9, 1.0)

# ---------------- load & select ----------------
# every table is sorted by source_id (stable) and de-duplicated so that results do not depend on download order
N_ENTRIES = len(pd.read_csv('data/candidates.csv'))
c = pd.read_csv('data/candidates.csv').sort_values(['source_id', 'gaia_candidate_id'], kind='stable').drop_duplicates('source_id')
# main + supplementary (_supp) NSS tables; the supp tables hold solutions not repeated in the main ones
o = pd.concat([pd.read_csv('data/orbits.csv').assign(supp=False), pd.read_csv('data/orbits_supp.csv').assign(supp=True)],
              ignore_index=True).rename(columns={'solution_type': 'solution_type_orb'})
m = pd.concat([pd.read_csv('data/masses.csv'), pd.read_csv('data/masses_supp.csv')], ignore_index=True)
g = pd.read_csv('data/gsource.csv').sort_values('source_id', kind='stable').drop_duplicates('source_id')
a = pd.read_csv('data/apxp.csv').sort_values('source_id', kind='stable').drop_duplicates('source_id')

bad = c.comments.fillna('').str.contains('REJECTED|SPURIOUS|SB2|SB1|SIB|DIB')
c['rejected_flag'] = bad
okt = ['Orbital', 'OrbitalAlternative'] + (['OrbitalPoorlyConstrained'] if args.include_poorly_constrained else [])
o = o[o.solution_type_orb.isin(okt) & (o.semi_major_axis > 0) & (o.parallax > 0)].copy()
# one orbit per source: prefer 'Orbital' over alternative, then highest significance
o['pref'] = (o.solution_type_orb != 'Orbital').astype(int)
o = o.sort_values(['source_id', 'pref', 'significance', 'solution_id'], ascending=[True, True, False, True], kind='stable').drop_duplicates('source_id')

# host mass: nss_masses ORBITAL_M1 m1 (DPAC isochrone), fallback FLAME
# solution_id labels the processing run, not the individual solution, so a mass row cannot be tied to a specific orbit.
# We take the main-table row (lowest solution_id). Only 87 candidates have two ORBITAL mass rows, one of them in the HZ
# sample, where the two host masses agree to 0.004%.
mm = m[m.combination_method.str.startswith('ORBITAL')].copy()
mm['own'] = mm.solution_id.isin(o.solution_id)
mm = mm.sort_values(['source_id', 'own', 'solution_id'], ascending=[True, False, True], kind='stable').drop_duplicates('source_id')
mm = mm[['source_id', 'm1', 'm1_lower', 'm1_upper', 'm2', 'm2_lower', 'm2_upper', 'flag', 'exoplanet_candidate_hrd_proba', 'lowmass_candidate_hrd_proba']]
mm = mm.rename(columns={'exoplanet_candidate_hrd_proba': 'p_exo_dpac', 'lowmass_candidate_hrd_proba': 'p_lowmass_dpac', 'm2': 'm2_dpac', 'm2_lower': 'm2_dpac_lower', 'm2_upper': 'm2_dpac_upper', 'flag': 'mass_flag'})

d = (c.merge(o, on='source_id', suffixes=('', '_orb'))
      .merge(mm, on='source_id', how='left')
      .merge(g.drop(columns=['ra', 'dec', 'parallax', 'parallax_error']), on='source_id', how='left')
      .merge(a, on='source_id', how='left'))
d = d[~d.rejected_flag].copy()
N_ORBIT = len(d)                              # not rejected, with an Orbital/OrbitalAlternative solution
val = pd.read_csv('data/validation.csv').sort_values('gold_sample', ascending=False).drop_duplicates('source_id')
d = (d.merge(val, on='source_id', how='left')
      .merge(pd.read_csv('data/spurious.csv').drop_duplicates('source_id'), on='source_id', how='left')
      .merge(pd.read_csv('data/ipd.csv').drop_duplicates('source_id'), on='source_id', how='left'))
for col in ['gold_sample', 'strict_sample', 'white_dwarf_candidate']:
    d[col] = d[col].astype(str).str.lower().eq('true')
d['spurious_flag'] = (d.ipd_frac_multi_peak > 10) | ((d.astro_scanangle_ampl35_over_error > 5) & (d.period < 365.25))
d['ruwe_flag'] = d.ruwe > 1.4  # informational only (orbits inflate RUWE)
d['reliability'] = np.select([d.gold_sample, d.strict_sample | (d.p_dark > 0.5)], ['A_gold', 'B_strict'], 'C_other')
d['tierB_pdark_only'] = ~d.gold_sample & ~d.strict_sample & (d.p_dark > 0.5)   # in tier B only through p_dark
d['lum_comp_pref'] = d.p_dark < 0.1          # informational: p_dark is not discriminating for F-G hosts (Segransan+2026)
d.loc[d.spurious_flag | d.white_dwarf_candidate | (d.dbic_k1_hp < 0), 'reliability'] = 'D_flagged'
if args.exclude_evolved:
    d = d[~(d.evolstage_flame > 360)].copy()
d['m1_use'] = d.m1.fillna(d.mass_flame)
N_M1 = int(d.m1_use.notna().sum())
d = d[d.m1_use.between(0.08, 1.6)].copy()
d['m1_err'] = ((d.m1_upper - d.m1_lower) / 2).fillna(0.1 * d.m1_use).clip(lower=0.03 * d.m1_use)
# --- Host Teff & luminosity, robust to GSP-Phot Teff/extinction degeneracy failures ---
# colour->Teff: empirical median relation calibrated on all candidate hosts within 100 pc (negligible reddening),
# using sigma-clipped medians of GSP-Phot Teff in 0.05-mag BP-RP bins.
# --- Interstellar extinction: A0 integrated along the sight line through the 3D map of Vergely et al. (2022)
# (scripts/extinction.py), converted to the Gaia bands with Eq. (1) and Table 1 of Gaia Collaboration, Babusiaux et al. (2018).
BAB = {'G': (0.9761, -0.1704, 0.0086, 0.0011, -0.0438, 0.0013, 0.0099),
       'BP': (1.1517, -0.0871, -0.0333, 0.0173, -0.0230, 0.0006, 0.0043),
       'RP': (0.6104, -0.0170, -0.0026, -0.0017, -0.0078, 0.00005, 0.0006)}
def kband(band, x, a0):
    c1, c2, c3, c4, c5, c6, c7 = BAB[band]
    return c1 + c2 * x + c3 * x**2 + c4 * x**3 + c5 * a0 + c6 * a0**2 + c7 * x * a0
def deredden(bp_rp, a0):
    x = np.asarray(bp_rp, float).copy()
    for _ in range(5):                                         # iterate on the intrinsic colour
        x = bp_rp - (kband('BP', x, a0) - kband('RP', x, a0)) * a0
    return x, kband('G', x, a0) * a0
ext = pd.read_csv('data/extinction_vergely.csv')[['source_id', 'a0_vergely']]
g = g.merge(ext, on='source_id', how='left'); g['a0_vergely'] = 0.0 if args.no_extinction else g.a0_vergely.fillna(0.0) * args.ext_scale
g['bp_rp0'], g['ag_vergely'] = deredden(g.bp_rp.values, g.a0_vergely.values)
d = d.merge(g[['source_id', 'a0_vergely', 'bp_rp0', 'ag_vergely']], on='source_id', how='left')
d['a0_vergely'] = d.a0_vergely.fillna(0.0); d['ag_vergely'] = d.ag_vergely.fillna(0.0); d['bp_rp0'] = d.bp_rp0.fillna(d.bp_rp)
cal = g.merge(a[['source_id', 'teff_gspphot']], on='source_id')
cal = cal[(cal.parallax > 3) & cal.teff_gspphot.notna() & cal.bp_rp0.between(0.1, 3.5)]
edges = np.arange(0.1, 3.55, 0.05); ctr, tmed = [], []
for lo in edges[:-1]:
    inb = (cal.bp_rp0 >= lo) & (cal.bp_rp0 < lo + 0.05)
    # hosts within 100 pc (negligible extinction); for the bluest colours, where these are too few (bp_rp0 < 0.5 mostly),
    # hosts within 333 pc, whose colours are dereddened with the 3D map
    t = cal.teff_gspphot[inb & (cal.parallax > 10)].values
    if len(t) < 8: t = cal.teff_gspphot[inb].values
    if len(t) < 8: continue
    for _ in range(5):
        mu, sd = np.median(t), 1.4826 * np.median(np.abs(t - np.median(t)))
        t = t[np.abs(t - mu) < 3 * max(sd, 50)]
    ctr.append(lo + 0.025); tmed.append(np.median(t))
ctr, tmed = np.array(ctr), np.maximum.accumulate(np.array(tmed)[::-1])[::-1]   # enforce monotonic decrease
d['teff_color'] = np.interp(d.bp_rp0, ctr, tmed)              # from the dereddened colour
TCOL_MAX, BPRP_BLUE = float(tmed.max()), float(ctr.min())   # the relation is flat beyond its bluest bin
# GSP-Phot is rejected if it differs from the colour temperature by > 500 K, except for hosts bluer than the bluest
# calibration bin, where the colour relation saturates and a hotter GSP-Phot value is expected
d['teff_gsp_bad'] = ((d.teff_gspphot - d.teff_color).abs() > 500) & ~((d.bp_rp0 < BPRP_BLUE) & (d.teff_gspphot > d.teff_color))
d['teff_use'] = np.where(d.teff_gspphot.notna() & ~d.teff_gsp_bad, d.teff_gspphot, d.teff_color)
def bc_g(t):  # Andrae et al. (2018) G-band bolometric correction
    x = t - 5772.0
    hi = 6.000e-02 + 6.731e-05*x - 6.647e-08*x**2 + 2.859e-11*x**3 - 7.197e-15*x**4
    lo = 1.749 + 1.977e-03*x + 3.737e-07*x**2 - 8.966e-11*x**3 - 4.183e-14*x**4
    return np.where(t >= 4000, hi, lo)      # callers clip Teff to the 3300-8000 K range of the fit
d['MG'] = d.phot_g_mean_mag - d.ag_vergely + 5 * np.log10(d.parallax / 100.0)
d['lum_phot'] = 10 ** (-0.4 * (d.MG + bc_g(np.clip(d.teff_use, 3300, 8000)) - 4.74))
d['lum_src'] = 'MG+BC'
d['lum_use'] = d.lum_phot * 10 ** args.lum_shift_dex
if args.lum_src == 'flame':
    d['lum_use'] = d.lum_flame.fillna(d.lum_phot); d['lum_src'] = np.where(d.lum_flame.notna(), 'FLAME', 'MG+BC')
    d['teff_use'] = d.teff_gspphot.fillna(d.teff_use)
d['teff_err'] = np.where(d.teff_use == d.teff_gspphot, 100.0, 150.0)   # GSP-Phot vs colour relation
d = d.sort_values('source_id', kind='stable').reset_index(drop=True)
d['dist_pc'] = 1000 / d.parallax
# luminosity calibration error (Sect. 2.2): scatter of log(L_phot/L_FLAME) for hosts within 200 pc with a reliable
# GSP-Phot temperature. FLAME is ~0.2 dex brighter for M dwarfs even when the temperatures agree, so the statistic
# is taken from hosts at >= 4500 K (all but a handful of the HZ hosts); floor 0.02 dex = the 0.05 mag BC_G systematic.
_c = d[(~d.teff_gsp_bad) & d.lum_flame.notna() & (d.dist_pc < 200)]
_r = np.log10(d.loc[_c.index, 'lum_phot'] / _c.lum_flame)
LUMCAL = {}
for _k, _m in [('hot', _c.teff_use >= 4500), ('cool', _c.teff_use < 4500)]:
    _x = _r[_m]; LUMCAL[_k] = dict(n=int(len(_x)), median=float(_x.median()), sigma=float(1.4826 * (_x - _x.median()).abs().median()))
d['lum_err_dex'] = max(LUMCAL['hot']['sigma'], 0.02)
d['ecc_gaia'] = d.eccentricity
# e not fitted: exactly circular (fixed or at the boundary), no sigma_e (bit_index 8155: omega and e absent from the
# covariance), or the DR4 placeholder sigma_e = 1e10 used when e is fixed. These keep their listed e, with no scatter.
d['ecc_fixed'] = (d.eccentricity == 0) | d.eccentricity_error.isna() | (d.eccentricity_error >= 1)
d.loc[d.eccentricity_error >= 1, 'eccentricity_error'] = np.nan
if args.ecc_mode != 'gaia':
    kv = pd.read_csv('results/validation_known.csv')          # produced by scripts/validate_known.py
    if args.ecc_mode == 'rvknown':
        lit = kv.dropna(subset=['pl_orbeccen']).set_index('source_id').pl_orbeccen
        hit = d.source_id.isin(lit.index)
        d.loc[hit, 'eccentricity'] = d.loc[hit, 'source_id'].map(lit).values
        d.loc[hit, 'eccentricity_error'] = np.nan                     # literature value held fixed in the draws
    elif args.ecc_mode == 'debias':
        bias = float(json.load(open('results/validation_summary.json'))['median_de'])
        d['eccentricity'] = (d.eccentricity - bias).clip(lower=0)
    else:   # Lucy & Sweeney (1971): eccentricities below 2.45 sigma are set to zero
        _ls = d.eccentricity < 2.45 * d.eccentricity_error
        d.loc[_ls, 'eccentricity'] = 0.0; d.loc[_ls, 'eccentricity_error'] = np.nan   # circular, held fixed in the draws
d['year_alias'] = (d.period / 365.25).between(0.9, 1.1)
# Scanning-law coincidence (Holl et al. 2023; Ramirez Delgado et al. 2026, arXiv:2612.27324):
# f_mn = 5.8 m + n  [1/yr], small integers; flag if the fitted period is within 2% of 1/f_mn
# (the 1-2% rejection window of Janssens et al. 2026, quoted in Ramirez Delgado et al.).
f_mn = np.array(sorted({5.8 * m + n for m in range(0, 3) for n in range(-3, 4) if 5.8 * m + n > 0.05}))
P_mn = 365.25 / f_mn                                    # days
d['scanlaw_alias'] = [bool(np.any(np.abs(p / P_mn - 1) < 0.02)) for p in d.period]
# DPAC fit comparison: dbic_k1_hp < 0 means a scan-angle (harmonic) model is preferred over the Keplerian
d['scanangle_pref'] = d.dbic_k1_hp < 0

# ---------------- Monte Carlo ----------------
N = args.nmc
def mc(col, err):
    v = d[col].values[:, None] + d[err].fillna(0).values[:, None] * rng.standard_normal((len(d), N))
    return v
# Parallax, a0, e and P are drawn jointly from the DR4 correlation matrix of the adopted solution. Positions in the
# 'correlations' vector (column-major upper triangle): Orbital/OrbitalPoorlyConstrained (12 parameters; Arenou et al.
# 2026, Table D.2) ra, dec, plx, pmra, pmdec, a0, omega, Omega, i, e, P, tP; OrbitalAlternative (17; Sahlmann et al.
# 2026) ra, dec, plx, pmra, pmdec, A, B, F, G, e, P, tP, a0, omega, Omega, i, jitter. Verified in scripts/check_corr.py.
CORR_IDX = {'Orbital': (12, [2, 5, 9, 10]), 'OrbitalPoorlyConstrained': (12, [2, 5, 9, 10]),
            'OrbitalAlternative': (17, [2, 12, 9, 10])}
def corr_block(vec, kind):
    n, idx = CORR_IDX[kind]
    c = np.array([float(x) if x.strip() not in ('', 'null', 'nan', 'None') else np.nan for x in str(vec).strip('()[]{}').split(',')])
    if len(c) != n * (n - 1) // 2: return np.eye(4)
    M = np.eye(n); k = 0
    for j in range(n):
        for i in range(j): M[i, j] = M[j, i] = c[k]; k += 1
    B = np.nan_to_num(M[np.ix_(idx, idx)], nan=0.0); np.fill_diagonal(B, 1.0)
    w, V = np.linalg.eigh(B); B = (V * np.clip(w, 1e-9, None)) @ V.T          # nearest positive-definite
    dd = np.sqrt(np.diag(B)); return B / np.outer(dd, dd)
oc = pd.concat([pd.read_csv('data/orbits_corr.csv'), pd.read_csv('data/orbits_corr_supp.csv')], ignore_index=True)
oc = oc.drop_duplicates(['source_id', 'solution_type']).set_index(['source_id', 'solution_type']).correlations
cols = [('parallax', 'parallax_error'), ('semi_major_axis', 'semi_major_axis_error'), ('eccentricity', 'eccentricity_error'), ('period', 'period_error')]
mu = np.stack([d[c].values for c, _ in cols], 1); sd = np.stack([d[e].fillna(0).values for _, e in cols], 1)
Z = rng.standard_normal((len(d), N, 4))
d['corr_used'] = False
if not args.no_corr:
    for j, (sid, st) in enumerate(zip(d.source_id, d.solution_type_orb)):
        if (sid, st) in oc.index and st in CORR_IDX:
            Z[j] = Z[j] @ np.linalg.cholesky(corr_block(oc.loc[(sid, st)], st)).T; d.loc[d.index[j], 'corr_used'] = True
X = mu[:, None, :] + sd[:, None, :] * Z
if args.period_model == 'empirical':
    # P_lit / P_DR4 of the closest known planet for DR4 solutions above 1400 d (validate_known.py, baseline run)
    _r = np.array(json.load(open('results/validation_summary.json'))['unconditional']['ratio_lit_over_dr4_long'])
    _lp = d.period.values > 1400
    X[_lp, :, 3] = d.period.values[_lp, None] * rng.choice(_r, size=(_lp.sum(), N))
PLX = np.clip(X[..., 0], 1e-3, None)                                             # mas
A0 = np.clip(X[..., 1], 1e-4, None)                                              # mas (photocentre)
E = np.clip(X[..., 2], 0, 0.97)
P = np.clip(X[..., 3], 1, None) / 365.25                                         # yr
M1 = np.clip(mc('m1_use', 'm1_err'), 0.07, None)
# luminosity: calibration scatter (lum_err_dex, computed above), plus the parallax error (L scales as parallax^-2 at fixed flux)
L = (d.lum_use.values[:, None] * (d.parallax.values[:, None] / PLX) ** 2
     * 10 ** (d.lum_err_dex.values[:, None] * rng.standard_normal((len(d), N))))
TEFF = d.teff_use.values[:, None] + d.teff_err.values[:, None] * rng.standard_normal((len(d), N))

a1 = A0 / PLX                                                                   # AU, star's orbit about barycentre
# solve a1 = a * M2/(M1+M2), a^3 = P^2 (M1+M2)  ->  M2^3 / (M1+M2)^2 = a1^3 / P^2  (mass function, dark companion)
fM = a1**3 / P**2
M2 = (fM * M1**2)**(1/3)
for _ in range(30):
    M2 = (fM * (M1 + M2)**2)**(1/3)
arel = (P**2 * (M1 + M2))**(1/3)
Savg = L / (arel**2 * np.sqrt(1 - E**2))                                         # orbit-averaged insolation (S_earth)
S_peri_ = L / (arel * (1 - E))**2
Sapo = L / (arel * (1 + E))**2
S_in, S_out = seff('runaway_gh', TEFF), seff('max_greenhouse', TEFF)            # conservative HZ
S_in_opt, S_out_opt = seff('recent_venus', TEFF), seff('early_mars', TEFF)      # optimistic HZ
in_chz = (Savg <= S_in) & (Savg >= S_out)
in_chz_small = (Savg <= seff('runaway_gh_0p1', TEFF)) & (Savg >= S_out)   # Mars-ish (0.1 M_E) moon
in_ohz = (Savg <= S_in_opt) & (Savg >= S_out_opt)
whole_orbit_ohz = (S_peri_ <= S_in_opt) & (Sapo >= S_out_opt)
is_planet = M2 < 13 * MJ_MS

# Moon stability (Rosario-Franco et al. 2020, prograde, 1e5 yr, 20 moon phases; Domingos et al. 2006 as a variant);
# Hill radius with the semi-major axis (both fits carry the e_p dependence, no (1-e) factor)
RH = arel * (M2 / (3 * M1))**(1/3)   # AU
ACRIT = {'rosario': (0.4061, 1.1257), 'domingos': (0.4895, 1.0305)}[args.acrit_model]
f_pro = args.acrit_scale * np.clip(ACRIT[0] * (1 - ACRIT[1] * E), 0, None)
f_ret = np.clip(0.9309 * (1 - 1.0764 * E), 0, None)
amax_pro = f_pro * RH
Rp = planet_radius(M2 / MJ_MS) * RJUP
# Barnes & O'Brien (2002) max moon mass surviving tidal migration for time T
T = np.where(d.age_flame.notna(), d.age_flame.values, 4.5)[:, None] * 1e9 * YR
Mp_kg = M2 * MSUN
amax_m = amax_pro * AU
Mmoon_max = (2/13) * amax_m**6.5 * QP_OVER_K2 * Mp_kg / (3 * T * np.sqrt(G * Mp_kg) * Rp**5) / MEARTH  # Earth masses
# Inner habitable edge (Heller & Barnes 2013 style): stellar absorbed + tidal heating = F_RG for an Earth-twin moon
F_star = Savg * S0 * (1 - ALBEDO) / 4
F_left = F_RG - F_star
Rm = REARTH
# tidal surface flux of moon: (21/2) k2/Q G Mp^2 Rm^5 n e^2 / a^6 / (4 pi Rm^2), n = sqrt(G Mp / a^3)
coef = 10.5 * K2Q_MOON * G * Mp_kg**2 * Rm**5 * MOON_E**2 * np.sqrt(G * Mp_kg) / (4 * np.pi * Rm**2)
with np.errstate(invalid='ignore', divide='ignore'):
    a_edge = np.where(F_left > 0, (coef / F_left)**(1/7.5), np.inf) / AU      # AU ; flux ~ a^-7.5
    rho_p = Mp_kg / (4 / 3 * np.pi * Rp ** 3)
    a_edge = np.maximum(a_edge, 2.44 * Rp * (rho_p / 5514.0) ** (1 / 3) / AU)    # fluid Roche limit, Earth-density moon
window = amax_pro > a_edge
trojan_ok = (M2 / (M1 + M2) < 0.0385)   # Gascheau/Routh mass criterion; eccentricity tested with N-body (scripts/trojan_nbody.py)

def frac(x): return np.nanmean(x, axis=1)
def med(x): return np.nanmedian(x, axis=1)
def q(x, p): return np.nanpercentile(x, p, axis=1)

out = d[['source_id', 'gaia_candidate_id', 'gaia_confirmed_id', 'known_system', 'origin', 'comments',
         'ra', 'dec', 'l', 'b', 'dist_pc', 'phot_g_mean_mag', 'bp_rp', 'bp_rp0', 'a0_vergely', 'ag_vergely', 'ruwe', 'teff_use', 'm1_use', 'lum_use', 'lum_src',
         'age_flame', 'evolstage_flame', 'teff_gspphot', 'teff_color', 'teff_gsp_bad', 'lum_flame', 'MG', 'period', 'eccentricity', 'ecc_gaia', 'inclination', 'semi_major_axis', 'significance',
         'eccentricity_error', 'supp', 'lum_comp_pref', 'ecc_fixed', 'm2_dpac', 'm2_dpac_lower', 'm2_dpac_upper', 'mass_flag', 'year_alias', 'scanlaw_alias', 'scanangle_pref', 'dbic_k1_hp', 'reliability', 'gold_sample', 'strict_sample', 'p_dark', 'c_bright', 'm2_dark', 'spurious_flag', 'ruwe_flag', 'ipd_frac_multi_peak', 'p_exo_dpac', 'p_lowmass_dpac', 'tierB_pdark_only']].copy()
out['sol_type'] = d['solution_type_orb'].values
out['corr_used'] = d['corr_used'].values
out['m2_mj'] = med(M2) / MJ_MS; out['m2_mj_lo'] = q(M2, 16) / MJ_MS; out['m2_mj_hi'] = q(M2, 84) / MJ_MS
out['a_au'] = med(arel); out['S_avg'] = med(Savg); out['S_avg_lo'] = q(Savg, 16); out['S_avg_hi'] = q(Savg, 84)
out['S_peri'] = med(S_peri_); out['S_apo'] = med(Sapo)
out['p_planet'] = frac(is_planet)
out['p_chz'] = frac(in_chz & is_planet); out['p_ohz'] = frac(in_ohz & is_planet); out['p_chz_0p1'] = frac(in_chz_small & is_planet)
out['p_whole_orbit_ohz'] = frac(whole_orbit_ohz & is_planet)
out['rhill_au'] = med(RH); out['amax_moon_pro_au'] = med(amax_pro); out['amax_moon_pro_rp'] = med(amax_pro * AU / Rp)
out['a_hab_edge_au'] = med(a_edge); out['p_moon_window'] = frac(window & in_ohz & is_planet)
out['mmoon_max_earth'] = np.minimum(med(Mmoon_max), 1e3)  # capped: >1e3 means not tidally limited
out['mmoon_cw_earth'] = 1e-4 * out.m2_mj * MJUP / MEARTH    # Canup & Ward (2006) total satellite mass scaling
out['p_trojan_stable'] = frac(trojan_ok & is_planet)
out['sep_mas'] = out.a_au / out.dist_pc * 1000          # projected max star-planet separation (mas)
eps = np.radians(23.4393); ra_, de_ = np.radians(out.ra), np.radians(out.dec)
out['ecl_lat'] = np.degrees(np.arcsin(np.sin(de_) * np.cos(eps) - np.cos(de_) * np.sin(eps) * np.sin(ra_)))
out['in_etz'] = out.ecl_lat.abs() < 0.264

if not args.no_write_sample: out.to_csv(f'{OUT}/sample.csv', index=False)
hz = out[(out.p_ohz > 0.5) & (out.p_planet > 0.5)].copy()
# ranking score: habitability probability x moon-window probability x proximity x ability to keep >= Mars-mass moon
hz['p_window_given_hz'] = hz.p_moon_window / hz.p_ohz
hz['score'] = (hz.p_ohz * (0.5 + 0.5 * hz.p_window_given_hz) * (0.5 + 0.5 * hz.p_whole_orbit_ohz)
               * np.exp(-hz.dist_pc / 100) * np.where(hz.year_alias | hz.scanlaw_alias, 0.5, 1.0)
               * np.where(hz.period > 1400, 0.5, 1.0)                     # DR4 periods above 1400 d are often wrong
               * hz.reliability.map({'A_gold': 1.0, 'B_strict': 0.7, 'C_other': 0.4, 'D_flagged': 0.1}))
hz = hz.sort_values('score', ascending=False)
hz.to_csv(f'{OUT}/hz_targets.csv', index=False)

summ = {
    'n_candidate_entries': int(N_ENTRIES), 'n_candidates_total': int(len(c)), 'n_rejected_flagged': int(bad.sum()),
    'n_astrometric_with_host_mass': int(len(out)), 'n_with_orbit': int(N_ORBIT), 'n_with_m1': N_M1,
    'n_planet_p>0.5': int((out.p_planet > 0.5).sum()),
    'n_ohz_p>0.5': int(len(hz)), 'n_chz_p>0.5': int(((out.p_chz > 0.5) & (out.p_planet > 0.5)).sum()),
    'n_ohz_within_100pc': int((hz.dist_pc < 100).sum()), 'n_ohz_within_50pc': int((hz.dist_pc < 50).sum()),
    'n_ohz_whole_orbit': int((hz.p_whole_orbit_ohz > 0.5).sum()),
    'n_ohz_moon_window': int((hz.p_moon_window > 0.5).sum()),
    'n_ohz_can_keep_earth_mass_moon': int((hz.mmoon_max_earth >= 1).sum()),
    'n_chz_0p1_p>0.5': int(((out.p_chz_0p1 > 0.5) & (out.p_planet > 0.5)).sum()),
    'n_ohz_trojan_mass_criterion_ok': int((hz.p_trojan_stable > 0.5).sum()),
    'n_ohz_year_alias': int(hz.year_alias.sum()),
    'n_ohz_scanlaw_alias': int(hz.scanlaw_alias.sum()),
    'n_all_scanlaw_alias': int(out.scanlaw_alias.sum()),
    'n_ohz_in_etz': int(hz.in_etz.sum()), 'n_ohz_new_systems': int(hz.known_system.isna().sum()),
    'n_ohz_by_reliability': hz.reliability.value_counts().to_dict(),
    'n_ohz_gold_within_100pc': int(((hz.reliability == 'A_gold') & (hz.dist_pc < 100)).sum()),
    'n_ohz_mars_mass_moon_ok': int((hz.mmoon_max_earth >= 0.107).sum()),
    'lum_source_counts_hz': hz.lum_src.value_counts().to_dict(),
    'nmc': N, 'seed': args.seed, 'args': vars(args),
    'n_ohz_chz_gold_strict': int((hz.reliability.isin(['A_gold', 'B_strict'])).sum()),
    'median_e_hz': float(hz.eccentricity.median()), 'median_m2_hz': float(hz.m2_mj.median()),
    'sum_p_ohz_planets': float((out.p_ohz).sum()), 'sum_p_ohz_A': float(out.p_ohz[out.reliability == 'A_gold'].sum()),
    'n_ohz_near_threshold': int(((out.p_ohz > 0.4) & (out.p_ohz < 0.6) & (out.p_planet > 0.5)).sum()),
    'n_ohz_supp': int(hz.supp.sum()), 'n_ohz_alternative': int((hz.sol_type == 'OrbitalAlternative').sum()),
    'n_ohz_evolved': int((hz.evolstage_flame > 360).sum()),
    'n_ohz_not_evolved': int((~(hz.evolstage_flame > 360)).sum()),
    'n_ohz_mmoon_capped': int((hz.mmoon_max_earth >= 1e3).sum()),
    'n_ohz_cw_mars': int((hz.mmoon_cw_earth >= 0.107).sum()),
    'median_e_over_sig_hz': float((hz.eccentricity / hz.eccentricity_error).median()),
    'frac_e_lt_2sig_hz': float((hz.eccentricity < 2 * hz.eccentricity_error).mean()),
    'n_ohz_no_ecc_err': int(hz.eccentricity_error.isna().sum()),
    'n_ohz_lum_comp_pref': int(hz.lum_comp_pref.sum()),
    'n_ohz_tierC_no_validation': int(((hz.reliability == 'C_other') & hz.p_dark.isna()).sum()),
    'n_ohz_age_default': int(hz.age_flame.isna().sum()),
    'n_ohz_dist_gt200': int((hz.dist_pc > 200).sum()),
    'n_ohz_ecc_fixed': int(hz.ecc_fixed.sum()), 'n_ohz_e_gt_0p5': int((hz.eccentricity > 0.5).sum()),
    'median_sig_e_hz': float(hz.eccentricity_error.median()),
    'n_ohz_e_lt_ls': int((hz.eccentricity < 2.45 * hz.eccentricity_error).sum()),
    'n_ohz_S_above_runaway_moon': int((hz.S_avg > F_RG / (S0 * (1 - ALBEDO) / 4)).sum()),
    'S_moon_runaway': float(F_RG / (S0 * (1 - ALBEDO) / 4)),
    'lum_calibration': LUMCAL, 'lum_err_dex': float(d.lum_err_dex.iloc[0]),
    'sd_sum_p_ohz_planets': float(np.sqrt((out.p_ohz * (1 - out.p_ohz)).sum())),
    'n_window_given_hz': int((hz.p_window_given_hz > 0.5).sum()),
    'n_window_peri_above_runaway': int(((hz.p_moon_window > 0.5) & (hz.S_peri > F_RG / (S0 * (1 - ALBEDO) / 4))).sum()),
    'n_ohz_teff_lt4500': int((hz.teff_use < 4500).sum()),
    'median_dist_by_tier': hz.groupby('reliability').dist_pc.median().to_dict(),
    'n_ohz_pexo': {'ge05': int((hz.p_exo_dpac >= 0.5).sum()), 'lt05': int((hz.p_exo_dpac < 0.5).sum()),
                   'none': int(hz.p_exo_dpac.isna().sum()),
                   'ge05_AB': int(((hz.p_exo_dpac >= 0.5) & hz.reliability.isin(['A_gold', 'B_strict'])).sum())},
    'n_ohz_m2upper_lt30': int((hz.m2_dpac_upper / MJ_MS < 30).sum()), 'n_ohz_m2upper_gt80': int((hz.m2_dpac_upper / MJ_MS > 80).sum()),
    'n_ohz_m2upper_known': int(hz.m2_dpac_upper.notna().sum()),
    'n_ohz_pdark_lt0p1': int((hz.p_dark < 0.1).sum()),
    'n_ohz_sig_lt5': int((hz.significance < 5).sum()), 'n_ohz_sig_lt3': int((hz.significance < 3).sum()),
    'n_ohz_sig_lt5_alt': int(((hz.significance < 5) & (hz.sol_type == 'OrbitalAlternative')).sum()),
    'n_ohz_P_gt1400': int((hz.period > 1400).sum()),
    'n_ohz_P_gt1400_new': int(((hz.period > 1400) & hz.known_system.isna()).sum()),
    'max_teff_tierA': float(hz.teff_use[hz.reliability == 'A_gold'].max()),
    'median_teff_by_tier': hz.groupby('reliability').teff_use.median().to_dict(),
    'n_ohz_dist_gt200_orbital': int(((hz.dist_pc > 200) & (hz.sol_type == 'Orbital')).sum()),
    'teff_color_max': TCOL_MAX, 'bprp0_bluest_bin': BPRP_BLUE,
    'n_ohz_teff_gt7200': int((hz.teff_use > 7200).sum()), 'max_teff_hz': float(hz.teff_use.max()),
    'n_ohz_gsp_gt7200': int((hz.teff_gspphot > 7200).sum()),
    'n_ohz_tcol_sat': int(((hz.bp_rp0 < BPRP_BLUE) & (hz.teff_use == hz.teff_color)).sum()),
    'sum_pexo_hz': float(hz.p_exo_dpac.sum()), 'n_pexo_hz': int(hz.p_exo_dpac.notna().sum()),
    'n_ohz_m2upper_gt80_AB': int(((hz.m2_dpac_upper / MJ_MS > 80) & hz.reliability.isin(['A_gold', 'B_strict'])).sum()),
    'n_ohz_m2upper_known_AB': int((hz.m2_dpac_upper.notna() & hz.reliability.isin(['A_gold', 'B_strict'])).sum()),
    'n_ohz_tierB_pdark_only': int((hz.tierB_pdark_only & (hz.reliability == 'B_strict')).sum()),
    'n_ohz_tierB_pdark_lt05': int(((hz.reliability == 'B_strict') & (hz.p_dark < 0.5)).sum()),
    'n_ohz_tierB_pdark_only_hot': int((hz.tierB_pdark_only & (hz.reliability == 'B_strict') & (hz.teff_use > 6000)).sum()),
    'n_ohz_P_gt1400_AB': int(((hz.period > 1400) & hz.reliability.isin(['A_gold', 'B_strict'])).sum()),
    'acrit_model': args.acrit_model, 'period_model': args.period_model,
    'median_a_edge_rp': float((hz.a_hab_edge_au[np.isfinite(hz.a_hab_edge_au)] * AU / RJUP).median()),
}
json.dump(summ, open(f'{OUT}/summary.json', 'w'), indent=1)
print(json.dumps(summ, indent=1))
# validation: our M2 vs DPAC m2
v = out.dropna(subset=['m2_dpac'])
print('M2 check (ours/DPAC) median ratio, 16-84%:', np.round(np.nanpercentile(v.m2_mj * MJ_MS / v.m2_dpac, [16, 50, 84]), 3), 'N=', len(v))
pd.set_option('display.width', 250)
print(hz[['gaia_candidate_id', 'dist_pc', 'm1_use', 'teff_use', 'm2_mj', 'period', 'a_au', 'eccentricity', 'S_avg', 'p_ohz',
          'p_chz', 'amax_moon_pro_rp', 'mmoon_max_earth', 'p_moon_window', 'p_trojan_stable', 'reliability', 'score']].head(25).round(3).to_string())
