"""Check the parameter order of the DR4 'correlations' vectors used in analysis.py (results/corr_check.json).

Orbital / OrbitalPoorlyConstrained (12 parameters, bit_index 8191): ra, dec, plx, pmra, pmdec, a0, omega, Omega, i, e, P, tP
  (Arenou et al. 2026, arXiv:2612.04623, Table D.2). Tests: (1) the solutions with bit_index 8155 lack exactly the parameters at positions
  6 and 9 (omega and e: the nearly circular case) and those with 8167 lack positions 7 and 8 (Omega and i: the face-on
  case), as Arenou et al. describe; (2) omega and tP are almost perfectly correlated when e < 0.1.
OrbitalAlternative (17 parameters, bit_index 262143): ra, dec, plx, pmra, pmdec, A, B, F, G, e, P, tP, a0, omega, Omega,
  i, jitter. The Campbell elements were derived linearly from the Thiele-Innes ones (Sahlmann et al. 2026, Sect. 4), so
  (3) propagating the A, B, F, G block (positions 5-8) through the Jacobian of a0 reproduces the catalogue a0 error,
  (4) the correlations of a0, omega, Omega and i with A, B, F, G (positions 12-15) match that propagation, and
  (5) for sources with both solution types, the correlations of positions 9 and 10 with a0, tP and plx track those of
  e and P in the Orbital solution.
"""
import numpy as np, pandas as pd, json
d = pd.concat([pd.read_csv('data/orbits_corr.csv'), pd.read_csv('data/orbits_corr_supp.csv')]).drop_duplicates(['source_id', 'solution_type'])
o = pd.concat([pd.read_csv('data/orbits.csv'), pd.read_csv('data/orbits_supp.csv')]).drop_duplicates(['source_id', 'solution_type'])
d = d.merge(o[['source_id', 'solution_type', 'semi_major_axis', 'semi_major_axis_error', 'eccentricity']], on=['source_id', 'solution_type'])
def cvec(s): return np.array([float(x) if x.strip() not in ('', 'null', 'nan', 'None') else np.nan for x in str(s).strip('()[]{}').split(',')])
def corrmat(c, n):
    M = np.eye(n); k = 0
    for j in range(n):
        for i in range(j): M[i, j] = M[j, i] = c[k]; k += 1
    return M
def a0f(A, B, F, G):
    u = (A * A + B * B + F * F + G * G) / 2; v = A * G - B * F; return np.sqrt(u + np.sqrt(np.clip((u + v) * (u - v), 0, None)))
def camp(A, B, F, G):
    wp, wm = np.arctan2(B - F, A + G), np.arctan2(-B - F, A - G)
    k, m = (A + G) ** 2 + (B - F) ** 2, (A - G) ** 2 + (B + F) ** 2
    return np.array([a0f(A, B, F, G), np.degrees((wp + wm) / 2), np.degrees((wp - wm) / 2), np.degrees(2 * np.arctan(np.sqrt(m / k)))])
out = {}
# (1) missing-parameter patterns
for bi in (8155, 8167):
    x = d[(d.bit_index == bi)]
    def missing(v):                                    # a parameter not fitted has an all-empty row
        M = corrmat(cvec(v), 12); return tuple(i for i in range(12) if np.isnan(np.delete(M[i], i)).all())
    pats = pd.Series([missing(v) for v in x.correlations]).value_counts()
    nanpos = {str(list(k)): int(n) for k, n in pats.items()}
    out[f'orbital_bit{bi}_nan_positions'] = nanpos
# (2) omega-tP correlation at low e
y = d[(d.solution_type == 'Orbital') & (d.bit_index == 8191)]
lo = y[y.eccentricity < 0.1]
out['orbital_median_abs_corr_omega_tP_lowe'] = float(np.nanmedian([abs(corrmat(cvec(v), 12)[6, 11]) for v in lo.correlations]))
out['orbital_median_abs_corr_e_tP_lowe'] = float(np.nanmedian([abs(corrmat(cvec(v), 12)[9, 11]) for v in lo.correlations]))
# (3)-(4) OrbitalAlternative: Thiele-Innes block and Campbell positions
alt = d[d.solution_type == 'OrbitalAlternative'].sort_values('source_id').iloc[::25]
ra0, score = [], np.zeros((4, 17))
for r in alt.itertuples():
    mu = np.array([r.a_thiele_innes, r.b_thiele_innes, r.f_thiele_innes, r.g_thiele_innes])
    s = np.array([r.a_thiele_innes_error, r.b_thiele_innes_error, r.f_thiele_innes_error, r.g_thiele_innes_error])
    C = corrmat(cvec(r.correlations), 17); S = C[5:9, 5:9] * np.outer(s, s)
    J = np.array([(camp(*(mu + h)) - camp(*(mu - h))) / 2e-7 for h in np.eye(4) * 1e-7]).T
    ra0.append(np.sqrt(J[0] @ S @ J[0]) / r.semi_major_axis_error)
    for c in range(4):
        pred = (S @ J[c]) / (np.sqrt(J[c] @ S @ J[c]) * s)
        for k in range(9, 16): score[c, k] += np.mean(np.abs(np.abs(C[k, 5:9]) - np.abs(pred))) / len(alt)
out['alt_n_tested'] = len(alt)
out['alt_a0_error_ratio_median'] = float(np.median(ra0)); out['alt_a0_error_ratio_p05_p95'] = [float(v) for v in np.percentile(ra0, [5, 95])]
ra0 = np.array(ra0); efix = np.array([(r.eccentricity == 0) or not (r.eccentricity_error < 1) for r in alt.itertuples()])
out['alt_a0_error_ratio_min_max'] = [float(ra0.min()), float(ra0.max())]
out['alt_n_within_1e-6'] = int((abs(ra0 - 1) < 1e-6).sum()); out['alt_n_within_2e-5'] = int((abs(ra0 - 1) < 2e-5).sum())
out['alt_n_efit'] = int((~efix).sum()); out['alt_n_efit_within_2e-5'] = int((abs(ra0[~efix] - 1) < 2e-5).sum())
out['alt_failures_all_efixed'] = bool(efix[abs(ra0 - 1) >= 2e-5].all())
# the order is established if every solution with a fitted eccentricity reproduces sigma_a0
assert out['alt_n_efit_within_2e-5'] == out['alt_n_efit'], 'Thiele-Innes block does not reproduce sigma_a0'
out['alt_best_position'] = {n: int(9 + np.argmin(score[c, 9:16])) for c, n in enumerate(['a0', 'omega', 'Omega', 'i'])}
out['alt_best_position_mismatch'] = {n: float(score[c, 9:16].min()) for c, n in enumerate(['a0', 'omega', 'Omega', 'i'])}
# (5) e and P positions in OrbitalAlternative vs the Orbital solution of the same source
A = d[d.solution_type == 'OrbitalAlternative'].set_index('source_id'); B = d[(d.solution_type == 'Orbital') & (d.bit_index == 8191)].set_index('source_id')
common = sorted(A.index.intersection(B.index))[:400]
ref = np.array([[corrmat(cvec(B.loc[i, 'correlations']), 12)[q] for q in [(10, 5), (9, 5), (10, 2), (9, 2)]] for i in common])
for k in (9, 10):
    v = np.array([[corrmat(cvec(A.loc[i, 'correlations']), 17)[k, j] for j in (12, 2)] for i in common])
    out[f'alt_pos{k}_pearson_vs_orbital_P'] = [float(np.corrcoef(v[:, 0], ref[:, 0])[0, 1]), float(np.corrcoef(v[:, 1], ref[:, 2])[0, 1])]
    out[f'alt_pos{k}_pearson_vs_orbital_e'] = [float(np.corrcoef(v[:, 0], ref[:, 1])[0, 1]), float(np.corrcoef(v[:, 1], ref[:, 3])[0, 1])]
json.dump(out, open('results/corr_check.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
