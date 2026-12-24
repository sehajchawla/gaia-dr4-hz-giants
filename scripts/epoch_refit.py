"""Refit of the DR4 epoch astrometry of the long-period HZ candidates (DR4 period above 1400 d), to replace the Gaussian
period errors, which are unreliable near the 66-month baseline, with a period posterior.

Data: per-CCD along-scan (AL) positions from the Gaia archive data server (RETRIEVAL_TYPE=EPOCH_ASTROMETRY, DR4), cached in
data/epoch_astrometry/<source_id>.csv (network on first run only). centroid_pos_al is the AL position in mas relative to the
reference position (ra0, dec0) and includes parallax and proper motion; obs_time_tcb is in ns from J2010.0. Per field-of-view
transit we keep the CCDs with used_by_agis_al and take their inverse-variance weighted mean (as Yahalomi et al. 2026 do).

Model (e.g. Lindegren & Bastian 2022; Holl et al. 2023): w = da* sin psi + dd cos psi + plx Pi_AL + (mu_a* sin psi + mu_d cos psi) t
       + (B X + G Y) sin psi + (A X + F Y) cos psi,  X = cos E - e, Y = sqrt(1 - e^2) sin E,
linear in the 9 parameters (da*, dd, plx, mu_a*, mu_d, A, B, F, G) at fixed (P, e, T_p). We solve the weighted least squares on a
grid of P (log-uniform, 100-10 000 d), e (0-0.8) and periastron phase, add a jitter in quadrature so that the best fit has
reduced chi^2 = 1, and form the posterior over the grid with flat priors in ln P, e and phase (likelihood exp(-chi^2/2), profiled over the 9 linear
parameters), restricted to grid points whose fitted orbit implies a substellar companion (< 80 MJ; < 13 MJ for the HZ-planet
probability, as for p_OHZ). Also reported: the profile-likelihood lower limit on P (delta chi^2 = 4), which needs no prior.
For each star: the posterior median and 16-84% range of P, the probability that P lies within 10% of the DR4 value, and the
probability that the orbit lies in the optimistic HZ (median L and T_eff of the analysis, host mass m1_use, planet mass
neglected in a), compared with the same calculation restricted to P within 10% of the DR4 value.
Validation: the same fit for the matched known planets with DR4 P > 1400 d, whose literature periods are known.
Writes results/epoch_refit.csv and results/epoch_refit.json."""
import numpy as np, pandas as pd, os, subprocess, json, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'scripts')
from hz_limits import seff
CACHE = 'data/epoch_astrometry'; os.makedirs(CACHE, exist_ok=True)
URL = 'https://gea.esac.esa.int/data-server/data?RETRIEVAL_TYPE=EPOCH_ASTROMETRY&ID={}&DATA_STRUCTURE=DATAMODEL_STANDARD&RELEASE=Gaia+DR4&FORMAT=csv'

def fetch(sid):
    fn = f'{CACHE}/{sid}.csv'
    if os.path.exists(fn) and os.path.getsize(fn) > 1000: return fn
    for k in range(10):
        r = subprocess.run(['curl', '-sS', '--fail', '-m', '300', URL.format(sid), '-o', fn + '.tmp'], capture_output=True)
        if r.returncode == 0 and open(fn + '.tmp').read(13) == 'solution_id,s':
            os.replace(fn + '.tmp', fn); return fn
        time.sleep(10 * (k + 1))
    raise RuntimeError(f'epoch astrometry download failed for {sid}')

def tup(x):
    return np.array([np.nan if v.strip() in ('NaN', 'nan', '') else (1.0 if v.strip() == 'true' else 0.0 if v.strip() == 'false' else float(v))
                     for v in str(x).strip('()').split(',')])
def load(fn):
    d = pd.read_csv(fn); rows = []
    for r in d.itertuples():
        t = tup(r.obs_time_tcb); w = tup(r.centroid_pos_al); s = tup(r.centroid_pos_error_al); u = tup(r.used_by_agis_al)
        psi = tup(r.scan_pos_angle)
        m = (u > 0) & np.isfinite(w) & np.isfinite(s) & (s > 0)
        if m.sum() == 0: continue
        wt = 1 / s[m] ** 2
        rows.append((np.mean(t[m]) / 1e9 / 86400 / 365.25 + 2010.0, np.sum(w[m] * wt) / wt.sum(), wt.sum() ** -0.5,
                     np.angle(np.mean(np.exp(1j * np.radians(psi[m])))), r.parallax_factor_al))
    a = np.array(sorted(rows)); return a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]

PG = np.exp(np.linspace(np.log(100.0), np.log(10000.0), 500)); EG = np.arange(0.0, 0.91, 0.1); NPH = 24
def kepler_E(M, e):
    E = M + 0.85 * e * np.sign(np.sin(M))                       # Danby (1987) starting value, robust at high e
    for _ in range(40): E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E

def chi2_grid(t, w, s, psi, pf):
    dt = t - 2017.5; sp, cp = np.sin(psi), np.cos(psi)
    base = np.column_stack([sp, cp, pf, sp * dt, cp * dt])                     # (N, 5)
    ph = np.arange(NPH) / NPH
    out = np.empty((len(PG), len(EG), NPH)); aph = np.empty_like(out)
    for i, P in enumerate(PG):
        M = 2 * np.pi * (dt[None, None, :] * 365.25 / P - ph[None, :, None])     # (1, NPH, N)
        for j, e in enumerate(EG):
            E = kepler_E(M[0], e)                                                # (NPH, N)
            X = np.cos(E) - e; Y = np.sqrt(1 - e * e) * np.sin(E)
            A = np.concatenate([np.broadcast_to(base, (NPH,) + base.shape),
                                np.stack([X * cp, X * sp, Y * cp, Y * sp], -1)], -1)   # (NPH, N, 9): A, B, F, G
            Aw = A / s[None, :, None]; bw = w / s
            N_ = np.einsum('kni,knj->kij', Aw, Aw); r_ = np.einsum('kni,n->ki', Aw, bw)
            x = np.linalg.solve(N_ + 1e-12 * np.eye(9), r_[..., None])[..., 0]
            res = bw[None, :] - np.einsum('kni,ki->kn', Aw, x)
            out[i, j] = (res ** 2).sum(1)
            # photocentre semimajor axis in au from the Thiele-Innes constants and the fitted parallax
            u = 0.5 * (x[:, 5:] ** 2).sum(1); v = x[:, 5] * x[:, 8] - x[:, 6] * x[:, 7]
            a0 = np.sqrt(u + np.sqrt(np.maximum(u * u - v * v, 0))); aph[i, j] = a0 / np.maximum(x[:, 2], 1e-3)
    return out, aph

def fit(sid):
    t, w, s, psi, pf = load(fetch(sid))
    c0, aph = chi2_grid(t, w, s, psi, pf); n = len(t)
    # jitter so that the best fit has reduced chi^2 = 1 (one iteration is enough for a grid estimate)
    jit = 0.0
    if c0.min() / (n - 12) > 1:
        lo, hi = 0.0, 10 * np.median(s)
        for _ in range(40):
            jit = 0.5 * (lo + hi); c = chi2_grid_fast(t, w, s, psi, pf, jit, c0)
            if c / (n - 12) > 1: lo = jit
            else: hi = jit
        c0, aph = chi2_grid(t, w, np.sqrt(s ** 2 + jit ** 2), psi, pf)
    return dict(source_id=sid, n_epochs=n, jitter_mas=float(jit), chi2=c0, aph=aph)

def chi2_grid_fast(t, w, s, psi, pf, jit, c0):
    """chi^2 of the best grid point of c0 recomputed with jitter (used only to solve for the jitter)."""
    i, j, k = np.unravel_index(np.argmin(c0), c0.shape)
    se = np.sqrt(s ** 2 + jit ** 2); dt = t - 2017.5; sp, cp = np.sin(psi), np.cos(psi)
    E = kepler_E(2 * np.pi * (dt * 365.25 / PG[i] - k / NPH), EG[j]); X = np.cos(E) - EG[j]; Y = np.sqrt(1 - EG[j] ** 2) * np.sin(E)
    A = np.column_stack([sp, cp, pf, sp * dt, cp * dt, X * cp, X * sp, Y * cp, Y * sp]) / se[:, None]
    x, *_ = np.linalg.lstsq(A, w / se, rcond=None); return float(((w / se - A @ x) ** 2).sum())

MJ_MSUN = 9.547919e-4
def aph_of_mass(m2, m1, P_d):
    """photocentre orbit (au) of a dark companion of mass m2 (Msun): a_tot M2 / (M1 + M2), a_tot from Kepler's law"""
    return (m1 + m2) ** (1 / 3) * (P_d / 365.25) ** (2 / 3) * m2 / (m1 + m2)

def summarize(r, row):
    c = r['chi2']; L0 = np.exp(-0.5 * (c - c.min()))
    # physical prior: the companion implied by each grid point's fitted orbit must be substellar (< 80 MJ) for the period
    # posterior, and below 13 MJ for the HZ-planet probability, as in p_OHZ. Without it the posterior above the ~1900 d time
    # span follows the prior volume up to the grid edge, because the free Thiele-Innes terms absorb any long-period curvature.
    a80 = aph_of_mass(80 * MJ_MSUN, row.m1_use, PG)[:, None, None]; a13 = aph_of_mass(13 * MJ_MSUN, row.m1_use, PG)[:, None, None]
    L = L0 * (r['aph'] < a80); L13 = L0 * (r['aph'] < a13)
    if L.sum() == 0: L = L0
    # profile-likelihood lower limit on P (delta chi^2 = 4, no prior); the upper side is generally not constrained by DR4 alone
    prof = c.min((1, 2)) - c.min(); P_lo = float(PG[np.argmax(prof < 4)])
    P_hi_open = bool(prof[-1] < 4)
    pP = L.sum((1, 2)); pP /= pP.sum(); cdf = np.cumsum(pP)
    q = lambda x: float(np.interp(x, cdf, PG))
    pe = L.sum(2)                                                     # (P, e) posterior
    pe /= pe.sum()
    # HZ probability on the (P, e) grid: a from P and host mass, insolation from the median L, edges at the median T_eff
    a = (PG[:, None] / 365.25) ** (2 / 3) * row.m1_use ** (1 / 3)
    S = row.lum_use / a ** 2 / np.sqrt(1 - EG[None, :] ** 2)
    inhz = (S <= seff('recent_venus', np.array([row.teff_use]))[0]) & (S >= seff('early_mars', np.array([row.teff_use]))[0])
    near = (np.abs(PG / row.period - 1) < 0.1)[:, None]
    w13 = L13.sum(2); wall = L.sum(2)
    p_hz = float((w13 * inhz).sum() / wall.sum())                    # P(in HZ and M2 < 13 MJ | data, M2 < 80 MJ)
    cut = PG <= 5000
    p_hz_5000 = float((w13[cut] * inhz[cut]).sum() / wall[cut].sum())
    L00 = L0.sum(2); p_hz_noprior = float((L00 * inhz).sum() / L00.sum())
    p_hz_near = float((pe * inhz * near).sum() / max((pe * near).sum(), 1e-300))
    out = dict(source_id=r['source_id'], gaia_candidate_id=row.gaia_candidate_id, reliability=row.reliability, P_dr4=row.period,
               n_epochs=r['n_epochs'], jitter_mas=r['jitter_mas'], P_map=float(PG[np.argmax(pP)]), P16=q(0.16), P50=q(0.5), P84=q(0.84),
               p_within10=float(pP[np.abs(PG / row.period - 1) < 0.1].sum()), p_gt2000=float(pP[PG > 2000].sum()),
               p_ohz_refit=p_hz, p_ohz_refit_pmax5000=p_hz_5000, p_ohz_refit_noprior=p_hz_noprior, P_lo_prof=P_lo, P_hi_open=P_hi_open, p_ohz_at_dr4P=p_hz_near, p_ohz_mc=row.p_ohz,
               dchi2_dr4P=float(c[np.abs(PG / row.period - 1) < 0.1].min() - c.min()))
    return out

if __name__ == '__main__':
    h = pd.read_csv('results/hz_targets.csv')
    tgt = h[h.period > 1400].copy()
    vk = pd.read_csv('results/validation_known.csv')
    s_all = pd.read_csv('results/sample.csv')
    # validation: matched known planets with DR4 P > 1400 d (any HZ status), with their literature periods
    # and HZ planets with DR4 RV-constrained solutions (Section 4.2), whose RV-constrained period is the reference
    rvc = pd.read_csv('results/rv_constrained.csv').dropna(subset=['P_rvc'])
    rvc = rvc[rvc.period > 1400]
    val = s_all[s_all.source_id.isin(set(vk[vk.period > 1400].source_id) | set(rvc.source_id))].copy()
    todo = pd.concat([tgt, val[~val.source_id.isin(tgt.source_id)]], ignore_index=True)
    with ThreadPoolExecutor(6) as ex: list(ex.map(fetch, todo.source_id))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex: fits = list(ex.map(fit, todo.source_id))
    t = pd.DataFrame([summarize(r, row) for r, row in zip(fits, todo.itertuples())])
    t['P_lit'] = t.source_id.map(vk.set_index('source_id').pl_orbper)
    t['P_rvc'] = t.source_id.map(rvc.set_index('source_id').P_rvc)
    t['P_ref'] = t.P_rvc.fillna(t.P_lit)                       # RV-constrained period where available, else literature
    t['in_hz_sample'] = t.source_id.isin(tgt.source_id)
    v = t[t.P_ref.notna()]
    cover = (v.P_ref >= v.P16) & (v.P_ref <= v.P84)
    t['ref_in_68'] = t.P_ref.notna() & (t.P_ref >= t.P16) & (t.P_ref <= t.P84)
    t.to_csv('results/epoch_refit.csv', index=False)
    hz = t[t.in_hz_sample]
    res = dict(n_targets=int(len(hz)), n_AB=int(hz.reliability.isin(['A_gold', 'B_strict']).sum()),
               median_p_within10=float(hz.p_within10.median()), n_p_within10_gt05=int((hz.p_within10 > 0.5).sum()),
               n_refit_hz_gt05=int((hz.p_ohz_refit > 0.5).sum()), sum_p_ohz_refit=float(hz.p_ohz_refit.sum()),
               n_mc_hz=int(len(hz)), n_refit_hz_gt05_AB=int(((hz.p_ohz_refit > 0.5) & hz.reliability.isin(['A_gold', 'B_strict'])).sum()),
               sum_p_ohz_refit_pmax5000=float(hz.p_ohz_refit_pmax5000.sum()), sum_p_ohz_refit_noprior=float(hz.p_ohz_refit_noprior.sum()),
               n_refit_hz_gt05_pmax5000=int((hz.p_ohz_refit_pmax5000 > 0.5).sum()), n_P_hi_open=int(hz.P_hi_open.sum()),
               n_Plo_below_dr4=int((hz.P_lo_prof <= hz.P_dr4).sum()), median_Plo_over_dr4=float((hz.P_lo_prof / hz.P_dr4).median()),
               n_validation_ref_above_Plo=int((v.P_ref >= v.P_lo_prof).sum()),
               median_ratio_P50_dr4=float((hz.P50 / hz.P_dr4).median()), median_jitter=float(hz.jitter_mas.median()),
               n_validation=int(len(v)), n_validation_lit_in_68=int(cover.sum()),
               n_validation_dr4_in_68=int(((v.P_dr4 >= v.P16) & (v.P_dr4 <= v.P84)).sum()),
               n_validation_ref_closer=int(((v.P50 / v.P_ref - 1).abs() < (v.P_dr4 / v.P_ref - 1).abs()).sum()),
               validation=[dict(name=str(vk.set_index('source_id').pl_name.get(x.source_id, x.gaia_candidate_id)), P_dr4=x.P_dr4, P_ref=x.P_ref,
                                P16=x.P16, P50=x.P50, P84=x.P84) for x in v.itertuples()])
    json.dump(res, open('results/epoch_refit.json', 'w'), indent=1); print(json.dumps(res, indent=1))
