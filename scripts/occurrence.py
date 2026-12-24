"""Approximate, completeness-corrected occurrence rate of giant planets in the optimistic HZ of stars within 100 pc
(Sect. 3.7 and 5.2 of the paper). Deterministic (fixed seeds).

Detection model, calibrated on DR4 itself (nothing below is typed in by hand):
  * a DR4 'Orbital' solution needs significance a0/sigma_a0 >= THR, the smallest value among candidate hosts;
  * sigma_a0 = rho * sigma_parallax, where sigma_parallax is the parallax error of the parent catalog (gaia_source) and
    rho is drawn, for each injected planet, from the empirical distribution of sigma_a0/sigma_parallax of the 'Orbital'
    solutions of candidate hosts in the parent sample, in bins of orbital period;
  * P <= 2000 d (the DR4 baseline is ~66 months).
Injected planets: dN/dlnM proportional to M^slope (slope -0.31 of Cumming et al. 2008 by default, so that the RV comparison
uses one mass function on both sides; log-uniform and M^-1 as variants) in [1, 13] M_J, log-uniform in P across
each star's optimistic HZ, circular orbits, N_INJ per star. C_i = detected fraction; eta = N_obs / sum_i C_i / eff.
eff is the empirical recovery efficiency of DR4 for known RV giants that the model predicts to be detectable; its binomial
uncertainty is propagated by Monte Carlo together with the Poisson uncertainty of N_obs."""
import numpy as np, pandas as pd, json
from scipy.stats import poisson
N_INJ = 400
SLOPE = -0.31                       # Cumming et al. (2008) dN/dlnM ~ M^-0.31
MJ = 9.547919e-4
PBINS = np.array([0, 500, 1000, 1500, 2000.0])

# ---- parent sample: query cuts in fetch.sh (parallax > 10 mas, parallax/error > 10, 0.4 < BP-RP < 2.0,
# M_G > 3 BP-RP + 0.5 removes giants but keeps subgiants); here we also remove stars below the main sequence
# (M_G > 3.5 BP-RP + 4: white dwarfs, subdwarfs) and keep colour temperatures 3900-7200 K.
p = pd.read_csv('data/parent_100pc.csv').sort_values('source_id', kind='stable').drop_duplicates('source_id')
p['MG'] = p.phot_g_mean_mag + 5 * np.log10(p.parallax / 100)
p = p[p.MG < 3.5 * p.bp_rp + 4.0].copy()

# ---- detection-model constants from the DR4 'Orbital' solutions of candidate hosts (main + supp tables)
cand = pd.read_csv('data/candidates.csv')
orb = pd.concat([pd.read_csv('data/orbits.csv'), pd.read_csv('data/orbits_supp.csv')], ignore_index=True)
orb = orb[orb.source_id.isin(cand.source_id) & (orb.solution_type == 'Orbital')]
orb = orb.sort_values(['source_id', 'solution_id'], kind='stable').drop_duplicates('source_id')
THR = float(np.floor(orb.significance.min() * 100) / 100)
cal = orb.merge(p[['source_id', 'parallax_error']].rename(columns={'parallax_error': 'plx_err_5p'}), on='source_id')
cal = cal[cal.period <= 2000].copy()
cal['rho'] = cal.semi_major_axis_error / cal.plx_err_5p
RHO_BINS = [np.sort(cal.rho[(cal.period >= lo) & (cal.period < hi)].values) for lo, hi in zip(PBINS[:-1], PBINS[1:])]
RHO_MED = float(cal.rho.median())
# For sources with an orbit, gaia_source.parallax_error is the orbit-solution error, larger at fixed G than the
# five-parameter error of single stars to which rho is applied: ratio of the calibration hosts' errors to the median parent
# error in 0.5 mag bins of G (a variant below multiplies rho by this ratio, i.e. lowers the injected S/N)
_gb = np.floor(p.phot_g_mean_mag / 0.5); _med = p.groupby(_gb).parallax_error.median()
_cg = cal.merge(p[['source_id', 'phot_g_mean_mag']], on='source_id')
NSS_ERR_RATIO = float(np.median(_cg.plx_err_5p.values / _med.reindex(np.floor(_cg.phot_g_mean_mag / 0.5)).values))

import sys; sys.path.insert(0, 'scripts')
from hz_limits import seff                          # same Kopparapu et al. (2014) limits as analysis.py
src = open('scripts/analysis.py').read()           # reuse BC_G from analysis.py verbatim
ns = {'np': np, 'pd': pd, 'seff': seff}
exec(src[src.index('def bc_g'):src.index("d['MG'] =")], ns)
# the color-temperature relation is defined on dereddened colors; within 100 pc reddening is negligible, so the
# parent stars' observed colors (and G magnitudes) are used directly
tc = pd.read_csv('results/sample.csv')[['bp_rp0', 'teff_color']].dropna().sort_values('bp_rp0')
p['teff'] = np.interp(p.bp_rp, tc.bp_rp0, tc.teff_color)
p = p[(p.teff >= 3900) & (p.teff <= 7200)].copy()
p['L'] = 10 ** (-0.4 * (p.MG + ns['bc_g'](p.teff.values) - 4.74))
# main-sequence mass-luminosity relation: L = M^4 above 0.43 Msun (L > 0.034), L = 0.23 M^2.3 below
# (the lower branch is irrelevant here: the 3900 K cut removes stars below ~0.55 Msun)
p['M1'] = np.where(p.L > 0.43 ** 4, p.L ** 0.25, (p.L / 0.23) ** (1 / 2.3))
a_in = np.sqrt(p.L / ns['seff']('recent_venus', p.teff.values)).values
a_out = np.sqrt(p.L / ns['seff']('early_mars', p.teff.values)).values
plx, eplx, M1, teff = p.parallax.values, p.parallax_error.values, p.M1.values, p.teff.values

def draw_rho(r, P_d):
    """rho for each injected planet, drawn from the calibration set in the planet's period bin."""
    k = np.clip(np.searchsorted(PBINS, P_d, side='right') - 1, 0, len(RHO_BINS) - 1)
    u = r.uniform(size=len(P_d)); out = np.empty(len(P_d))
    for j, arr in enumerate(RHO_BINS):
        m = k == j
        out[m] = arr[np.minimum((u[m] * len(arr)).astype(int), len(arr) - 1)]
    return out

def draw_mass(r, mlo, mhi, slope, n):
    # dN/dlnM proportional to M^slope between mlo and mhi (slope 0: log-uniform)
    u = r.uniform(size=n)
    if slope == 0:
        return mlo * (mhi / mlo) ** u
    return (mlo ** slope + u * (mhi ** slope - mlo ** slope)) ** (1 / slope)

def completeness(thr=THR, rho=None, mlo=1.0, mhi=13.0, slope=SLOPE, box=None, seed=1, pmax=2000.0, slices=None, rho_scale=1.0):
    """Fraction of injected planets detected around each parent star. rho=None draws rho per planet; a number fixes it.
    box=(Pmin, Pmax): log-uniform periods in that range instead of across the HZ.
    slices=[(lo, hi), ...]: also return, for each period slice, the fraction of injections that are detected in that slice."""
    r = np.random.default_rng(seed); C = np.zeros(len(p))
    CS = None if slices is None else np.zeros((len(slices), len(p)))
    for _ in range(N_INJ):
        mp = draw_mass(r, mlo, mhi, slope, len(p)) * MJ
        if box is None:
            a = np.exp(r.uniform(np.log(a_in), np.log(a_out)))
            P_d = 365.25 * np.sqrt(a ** 3 / (M1 + mp))
        else:
            P_d = np.exp(r.uniform(np.log(box[0]), np.log(box[1]), len(p)))
            a = ((P_d / 365.25) ** 2 * (M1 + mp)) ** (1 / 3)
        rh = (draw_rho(r, P_d) if rho is None else rho) * rho_scale
        alpha = a * mp / (M1 + mp) * plx
        ok = (alpha / (rh * eplx) >= thr) & (P_d <= pmax)
        C += ok
        if slices is not None:
            for j, (lo, hi) in enumerate(slices):
                CS[j] += ok & (P_d >= lo) & (P_d < hi)
    return (C / N_INJ, CS / N_INJ) if slices is not None else C / N_INJ

# ---- detected planets, counted with the same definition as the injections
s = pd.read_csv('results/sample.csv')
in_p = s.source_id.isin(p.source_id)
det = s[(s.p_ohz > 0.5) & (s.p_planet > 0.5) & (s.m2_mj >= 1) & (s.period <= 2000) & (s.reliability != 'D_flagged')
        & (s.significance >= THR) & in_p].copy()
det['teff_parent'] = pd.Series(teff, index=p.source_id.values).reindex(det.source_id.values).values
# remove (i) planets that the DR4 RV-constrained solutions place outside the HZ (Section 4.1) and (ii) planets whose DR4
# period lies outside the HZ that the injection model gives their host, which the denominator could not contain
_rvc = pd.read_csv('results/rv_constrained.csv'); _out_rvc = det.source_id.isin(set(_rvc[~_rvc.in_ohz_rvc.astype(bool)].source_id))
_pin = pd.Series(365.25 * np.sqrt(a_in ** 3 / M1), index=p.source_id.values).reindex(det.source_id.values).values
_pout = pd.Series(365.25 * np.sqrt(a_out ** 3 / M1), index=p.source_id.values).reindex(det.source_id.values).values
_in_model = (det.period.values >= _pin) & (det.period.values <= _pout)
N_DET_RAW, N_EXCL_RVC, N_EXCL_MODEL = len(det), int(_out_rvc.sum()), int((~_in_model & ~_out_rvc.values).sum())
det = det[~_out_rvc.values & _in_model].copy()
det_AB = det[det.reliability.isin(['A_gold', 'B_strict'])]

# ---- empirical recovery efficiency from known RV giants (M sin i 1-13 M_J, 100-2000 d, < 100 pc).
# The astrometric signature uses M sin i, so it is a lower bound and the predicted set is conservative.
rv = pd.read_csv('data/rv_giants_100pc.csv').dropna(subset=['gaia_dr3_id', 'st_mass', 'pl_msinij'])
rv['source_id'] = rv.gaia_dr3_id.str.replace('Gaia DR3 ', '').astype('int64')
rv = rv.merge(p[['source_id', 'parallax', 'parallax_error']], on='source_id', how='inner').sort_values(['source_id', 'pl_orbper'], kind='stable')
rv = rv.reset_index(drop=True)
mp = rv.pl_msinij * MJ
a = ((rv.pl_orbper / 365.25) ** 2 * (rv.st_mass + mp)) ** (1 / 3)
rv['alpha_mas'] = a * mp / (rv.st_mass + mp) * rv.parallax
k = np.clip(np.searchsorted(PBINS, rv.pl_orbper.values, side='right') - 1, 0, len(RHO_BINS) - 1)
rv['rho_bin_median'] = [float(np.median(RHO_BINS[j])) for j in k]
rv['snr_pred'] = rv.alpha_mas / (rv.rho_bin_median * rv.parallax_error)
# recovered: any non-flagged DR4 astrometric solution of the host (a companion reclassified above 13 M_J counts),
# with period within 15% of the RV value and significance above the threshold
good = s[(s.reliability != 'D_flagged') & (s.significance >= THR)][['source_id', 'period', 'p_planet']]
mm = rv[['source_id', 'pl_orbper']].reset_index().merge(good, on='source_id')
hit = mm[(mm.period / mm.pl_orbper - 1).abs() < 0.15]
rv['recovered'] = rv.index.isin(set(hit['index']))
rv['recovered_as_planet'] = rv.index.isin(set(hit[hit.p_planet > 0.5]['index']))
rv['in_dr4_catalogue'] = rv.source_id.isin(cand.source_id)
pred = rv[(rv.snr_pred >= THR) & (rv.pl_orbper <= 2000)]
n_pred, n_rec = len(pred), int(pred.recovered.sum())
eff = n_rec / n_pred

def eta_of(C, n=None):
    n = len(det) if n is None else n
    return n / C.sum() / eff

res = dict(threshold=THR, rho_median=RHO_MED, n_rho_calibration=int(len(cal)),
           rho_median_by_period={f'{int(lo)}-{int(hi)}': float(np.median(b)) for lo, hi, b in zip(PBINS[:-1], PBINS[1:], RHO_BINS)},
           n_rho_by_period=[int(len(b)) for b in RHO_BINS],
           n_parent=int(len(p)), n_inj_per_star=N_INJ, median_parent_teff=float(np.median(teff)), median_parent_m1=float(np.median(M1)),
           median_det_teff=float(det.teff_parent.median()), n_det_in_parent=int(len(det)), n_det_AB=int(len(det_AB)),
           n_det_evolved=int((det.evolstage_flame > 360).sum()), n_det_tierC=int((det.reliability == 'C_other').sum()),
           n_rv_pred=n_pred, n_rv_recovered=n_rec, n_rv_recovered_as_planet=int(pred.recovered_as_planet.sum()),
           n_rv_in_catalogue=int(pred.in_dr4_catalogue.sum()), eff=eff,
           n_det_before_cuts=N_DET_RAW, n_det_excl_rvc=N_EXCL_RVC, n_det_excl_outside_model_hz=N_EXCL_MODEL, nss_err_ratio=NSS_ERR_RATIO)

# ---- nominal rate, 1-13 M_J, Cumming et al. mass slope
C = completeness(); res['mean_C'] = float(C.mean()); res['eta_raw'] = len(det) / C.sum()
res['eta'] = eta_of(C); res['eta_AB'] = eta_of(C, len(det_AB))
r2 = np.random.default_rng(3)
draw = r2.poisson(len(det), 100000) / C.sum() / r2.beta(n_rec + 1, n_pred - n_rec + 1, 100000)
res['eta_p16'], res['eta_p84'] = (float(x) for x in np.percentile(draw, [16, 84]))

# ---- mass function: rates in mass bins, and other slopes of dN/dlnM
bins = {}
for lo, hi in [(1, 3), (3, 6), (6, 13)]:
    Cm = completeness(mlo=lo, mhi=hi); nd = int(((det.m2_mj >= lo) & (det.m2_mj < hi)).sum())
    bins[f'{lo}-{hi}'] = dict(n_det=nd, mean_C=float(Cm.mean()), eta=nd / Cm.sum() / eff, eta_err=np.sqrt(nd) / Cm.sum() / eff)
res['eta_by_mass'] = bins
res['eta_binned_sum'] = float(sum(b['eta'] for b in bins.values()))
res['eta_binned_sum_err'] = float(np.sqrt(sum(b['eta_err'] ** 2 for b in bins.values())))
C313 = completeness(mlo=3, mhi=13); n313 = int((det.m2_mj >= 3).sum())
d313 = r2.poisson(n313, 100000) / C313.sum() / r2.beta(n_rec + 1, n_pred - n_rec + 1, 100000)
res['eta_3_13'] = dict(n_det=n313, mean_C=float(C313.mean()), eta=n313 / C313.sum() / eff,
                       p16=float(np.percentile(d313, 16)), p84=float(np.percentile(d313, 84)))
res['eta_slope'] = {str(sl): float(eta_of(completeness(slope=sl))) for sl in [0.0, -1.0]}

# ---- other model choices
res['eta_rho_median'] = float(eta_of(completeness(rho=RHO_MED)))
C7 = completeness(thr=7.0); res['mean_C_thr7'] = float(C7.mean())
res['eta_thr7'] = float(int((det.significance >= 7).sum()) / C7.sum() / eff)
syst = [res['eta'], res['eta_rho_median'], res['eta_thr7'], res['eta_slope']['0.0'], res['eta_binned_sum']]
res['eta_syst_lo'], res['eta_syst_hi'] = float(min(syst)), float(max(syst))

# ---- host temperature: is one rate consistent with every type?
types = {}
for nm, lo, hi in [('K', 3900, 5300), ('G', 5300, 6000), ('F', 6000, 7200.1)]:
    sel = (teff >= lo) & (teff < hi); nd = int(((det.teff_parent >= lo) & (det.teff_parent < hi)).sum())
    exp_ = len(det) * C[sel].sum() / C.sum()
    types[nm] = dict(n_parent=int(sel.sum()), mean_C=float(C[sel].mean()), n_det=nd, n_expected_const_eta=float(exp_),
                     p_le_obs=float(poisson.cdf(nd, exp_)), p_ge_obs=float(poisson.sf(nd - 1, exp_)),
                     eta=nd / C[sel].sum() / eff, eta_err=np.sqrt(nd) / C[sel].sum() / eff)
res['eta_by_type'] = types
# RV recovery efficiency against period, for the discussion of the K-dwarf deficit
res['eff_by_period'] = {kk: dict(n=int(len(x)), k=int(x.recovered.sum())) for kk, x in
                        [('lt800', pred[pred.pl_orbper < 800]), ('ge800', pred[pred.pl_orbper >= 800])]}

# ---- the box of Sozzetti et al. (2026, Sect. 11): 1-20 M_J, 365-3000 d, 0.65 < M_1 < 1.4 Msun, counted from sample.csv
# (which is not cut at 13 M_J); rho for 2000-3000 d is drawn from the longest calibration bin. Their rate halves the parent sample for stellar multiplicity (per single
# star); ours is per star. No recovery-efficiency correction here, to match their definition.
Cb = completeness(mlo=1.0, mhi=20.0, box=(365.25, 3000.0), pmax=3000.0)
inb = (M1 > 0.65) & (M1 < 1.4)
m1s = pd.Series(M1, index=p.source_id.values)
db = s[(s.m2_mj >= 1) & (s.m2_mj < 20) & (s.period >= 365.25) & (s.period <= 3000) & (s.reliability != 'D_flagged')
       & (s.significance >= THR) & in_p]
mb = m1s.reindex(db.source_id.values).values; db = db[(mb > 0.65) & (mb < 1.4)]
res['sozzetti_box'] = dict(n_det_orbital=int((db.sol_type == 'Orbital').sum()), sozzetti_n_det=246, sozzetti_n_ref=60766,
                           sozzetti_C=0.387, n_parent=int(inb.sum()), mean_C=float(Cb[inb].mean()), n_det=int(len(db)),
                           eta_raw=len(db) / Cb[inb].sum(), eta_with_eff=len(db) / Cb[inb].sum() / eff,
                           sozzetti_per_star=0.0208 / 2)

# ---- expectation from the RV mass-period distribution of Cumming et al. (2008):
# dN = C M^-0.31 P^0.26 dlnM dlnP, normalised to 10.5% of stars with 0.3-10 M_J and 2-2000 d
al, be = -0.31, 0.26
def I(x0, x1, kk): return (x1 ** kk - x0 ** kk) / kk
Cn = 0.105 / (I(0.3, 10, al) * I(2, 2000, be))
P_in = 365.25 * np.sqrt(a_in ** 3 / M1); P_out = 365.25 * np.sqrt(a_out ** 3 / M1)
res['eta_cumming08'] = float(np.mean(Cn * I(1, 13, al) * (P_out ** be - P_in ** be) / be))
res['eta_cumming08_3_13'] = float(np.mean(Cn * I(3, 13, al) * (P_out ** be - P_in ** be) / be))
# ---- where the model fails: expected (constant rate) and observed detections in period slices, and the rate per unit
# ln P in each slice. W_i = ln(P_out/P_in) is the width of star i's HZ in ln P; injections are uniform in ln a, hence in ln P,
# so sum_i W_i * CS_i is the effective (completeness-weighted) ln P range searched in the slice.
SL = [(0, 400), (400, 800), (800, 2000.01)]
_, CS = completeness(slices=SL)
CS31 = CS
P_in = 365.25 * np.sqrt(a_in ** 3 / M1); P_out = 365.25 * np.sqrt(a_out ** 3 / M1); W = np.log(P_out / P_in)
eff_long = res['eff_by_period']['ge800']['k'] / res['eff_by_period']['ge800']['n']
al, be = -0.31, 0.26
def I(x0, x1, kk): return (x1 ** kk - x0 ** kk) / kk
Cn = 0.105 / (I(0.3, 10, al) * I(2, 2000, be))
slices = {}
for (lo, hi), cs, cs31 in zip(SL, CS, CS31):
    nd = int(((det.period >= lo) & (det.period < hi)).sum())
    pc = np.sqrt(max(lo, 50.0) * hi)                    # representative period for the Cumming density in the slice
    gam_c = Cn * I(1, 13, al) * pc ** be                # Cumming et al. planets per star per unit ln P, 1-13 M_J
    slices[f'{int(lo)}-{int(hi)}'] = dict(
        n_det=nd, n_expected_const_eta=float(len(det) * cs.sum() / C.sum()),
        n_expected_cumming=float(eff * gam_c * (W * cs31).sum()),
        frac_injected_detected=float(cs.sum() / C.sum()))
res['period_slices'] = slices
res['median_period_det'] = float(det.period.median())
# rate per unit ln P for 800-2000 d, where the RV calibration set lies (efficiency of that slice)
nl = slices['800-2000']['n_det']; Wl = (W * CS[2]).sum()
nk_l, nn_l = res['eff_by_period']['ge800']['k'], res['eff_by_period']['ge800']['n']
dl = r2.poisson(nl, 100000) / Wl / r2.beta(nk_l + 1, nn_l - nk_l + 1, 100000)
L_sun_teff = 5772.0
W_sun = 1.5 * np.log(np.sqrt(ns['seff']('recent_venus', np.array([L_sun_teff])) / ns['seff']('early_mars', np.array([L_sun_teff])))[0])
res['gamma_long'] = dict(n_det=nl, eff=eff_long, gamma=nl / Wl / eff_long, p16=float(np.percentile(dl, 16)), p84=float(np.percentile(dl, 84)),
                         W_sun=float(W_sun), eta_sun_equiv=float(nl / Wl / eff_long * W_sun),
                         gamma_cumming=float(Cn * I(1, 13, al) * (2000 ** be - 800 ** be) / be / np.log(2000 / 800)),
                         n_stars_reaching=int((P_out > 800).sum()))
res['eta_cumming08_sun'] = float(res['gamma_long']['gamma_cumming'] * W_sun)
# who the 800-2000 d rate refers to: completeness-weighted host mass and temperature; Cumming et al. scaled linearly with
# stellar mass (Johnson et al. 2010) to that mass
_wg = W * CS[2]
res['gamma_long']['m1_eff'] = float((_wg * M1).sum() / _wg.sum()); res['gamma_long']['teff_eff'] = float((_wg * teff).sum() / _wg.sum())
res['gamma_long']['frac_weight_teff_gt6000'] = float(_wg[teff > 6000].sum() / _wg.sum())
res['gamma_long']['gamma_cumming_mass_scaled'] = float(res['gamma_long']['gamma_cumming'] * res['gamma_long']['m1_eff'])
def _gam(nd, Wsum):
    dd = r2.poisson(nd, 100000) / Wsum / r2.beta(nk_l + 1, nn_l - nk_l + 1, 100000)
    return dict(n_det=int(nd), gamma=float(nd / Wsum / eff_long), p16=float(np.percentile(dd, 16)), p84=float(np.percentile(dd, 84)))
_l = (det.period >= 800) & (det.period < 2000.01)
res['gamma_long_AB'] = _gam(int((_l & det.reliability.isin(['A_gold', 'B_strict'])).sum()), Wl)
_, CSs = completeness(slices=[(800, 1400), (1400, 2000.01)])
res['gamma_800_1400'] = _gam(int(((det.period >= 800) & (det.period < 1400)).sum()), (W * CSs[0]).sum())
res['gamma_1400_2000'] = _gam(int(((det.period >= 1400) & (det.period < 2000.01)).sum()), (W * CSs[1]).sum())
_, CSr = completeness(slices=SL, rho_scale=NSS_ERR_RATIO)   # injected sigma_a0 as for an orbit solution
res['gamma_long_rho_rescaled'] = _gam(nl, (W * CSr[2]).sum())
# the same rate for other mass functions (log-uniform and M^-1), and without the planets already known from RVs
res['gamma_long_slope'] = {}
for sl in [0.0, -1.0]:
    _, CSx = completeness(slope=sl, slices=SL); res['gamma_long_slope'][str(sl)] = _gam(nl, (W * CSx[2]).sum())
_kn = det.source_id.isin(set(s.source_id[s.known_system.notna()]))
res['gamma_long_known'] = int((_l & _kn).sum())
res['gamma_long_noknown'] = _gam(int((_l & ~_kn).sum()), Wl)

# F and G hosts together; efficiency against host temperature; conditional (binomial) test of the K-dwarf deficit
from scipy.stats import binom
fg = teff >= 5300; nfg = int((det.teff_parent >= 5300).sum())
dfg = r2.poisson(nfg, 100000) / C[fg].sum() / r2.beta(n_rec + 1, n_pred - n_rec + 1, 100000)
res['eta_FG'] = dict(n_det=nfg, n_parent=int(fg.sum()), eta=nfg / C[fg].sum() / eff,
                     p16=float(np.percentile(dfg, 16)), p84=float(np.percentile(dfg, 84)))
pt = pred.merge(rv[['st_teff']], left_index=True, right_index=True, how='left') if 'st_teff' not in pred else pred
res['eff_by_teff'] = {kk: dict(n=int(len(x)), k=int(x.recovered.sum())) for kk, x in
                      [('lt5300', pt[pt.st_teff < 5300]), ('ge5300', pt[pt.st_teff >= 5300])]}
fK = C[teff < 5300].sum() / C.sum()
res['eta_by_type']['K']['p_binom_le_obs'] = float(binom.cdf(res['eta_by_type']['K']['n_det'], len(det), fK))
res['n_det_G_evolved'] = int(((det.teff_parent >= 5300) & (det.teff_parent < 6000) & (det.evolstage_flame > 360)).sum())
# Poisson x Beta 68% intervals for the mass bins (the efficiency uncertainty is common to all bins)
for kk, (lo, hi) in zip(res['eta_by_mass'], [(1, 3), (3, 6), (6, 13)]):
    b_ = res['eta_by_mass'][kk]; Cm_sum = b_['n_det'] / b_['eta'] / eff if b_['eta'] > 0 else np.nan
    dd = r2.poisson(b_['n_det'], 100000) / Cm_sum / r2.beta(n_rec + 1, n_pred - n_rec + 1, 100000)
    b_['p16'], b_['p84'] = float(np.percentile(dd, 16)), float(np.percentile(dd, 84))
# variants not in the 'syst' list above: only 'Orbital' solutions not entered through the KnownOrbit channel (numerator and
# efficiency); periods up to 1400 d only; and the window fraction of the counted planets
orb_only = (det.sol_type == 'Orbital') & ~det.origin.fillna('').str.contains('KnownOrbit')
ko = set(s.source_id[s.origin.fillna('').str.contains('KnownOrbit')])
n_rec_noko = int((pred.recovered & ~pred.source_id.isin(ko)).sum())
res['eta_orbital_only'] = dict(n_det=int(orb_only.sum()), eff=n_rec_noko / n_pred, eta=float(orb_only.sum() / C.sum() / (n_rec_noko / n_pred)))
C1400 = completeness(pmax=1400.0); n1400 = int((det.period <= 1400).sum())
res['eta_P_le_1400'] = dict(n_det=n1400, eta=float(n1400 / C1400.sum() / eff))
res['eta_AB_effAB'] = float(len(det_AB) / C.sum() / (int((pred.recovered & pred.source_id.isin(s.source_id[s.reliability.isin(['A_gold', 'B_strict'])])).sum()) / n_pred))
res['frac_window_det'] = float((det.p_moon_window > 0.5).mean())
allv = dict(baseline=res['eta'], rho_median=res['eta_rho_median'], thr7=res['eta_thr7'], slope_0=res['eta_slope']['0.0'],
            slope_m1=res['eta_slope']['-1.0'], binned=res['eta_binned_sum'], AB=res['eta_AB'], orbital_only=res['eta_orbital_only']['eta'],
            P_le_1400=res['eta_P_le_1400']['eta'])
res['eta_all_variants'] = {k: float(v) for k, v in allv.items()}
res['eta_all_lo'], res['eta_all_hi'] = float(min(allv.values())), float(max(allv.values()))

# completeness map in the mass-period plane (mean over the parent sample, no HZ restriction), for the figure
gm = np.exp(np.linspace(np.log(0.5), np.log(20), 16)); gp = np.exp(np.linspace(np.log(30), np.log(3000), 20))
rg = np.random.default_rng(5); rows = []
for P0 in gp:
    for m0 in gm:
        mp0 = m0 * MJ; a0 = ((P0 / 365.25) ** 2 * (M1 + mp0)) ** (1 / 3)
        rh = draw_rho(rg, np.full(len(p), P0))
        rows.append(dict(period=P0, mass=m0, C=float(((a0 * mp0 / (M1 + mp0) * plx / (rh * eplx) >= THR) & (P0 <= 2000)).mean())))
pd.DataFrame(rows).to_csv('results/completeness_grid.csv', index=False)
det[['source_id', 'period', 'm2_mj', 'teff_parent', 'reliability', 'sol_type']].to_csv('results/occurrence_detections.csv', index=False)

json.dump(res, open('results/occurrence.json', 'w'), indent=1)
rv.to_csv('results/rv_recovery.csv', index=False)
print(json.dumps(res, indent=1))
