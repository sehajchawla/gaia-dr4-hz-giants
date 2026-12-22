"""Re-evaluate the HZ planets that also have a DR4 RV-constrained solution (gaiadr4.rv_constrained_single_systems and
rv_constrained_multiple_systems; Sozzetti et al. 2026), in which the astrometry was refitted with the period,
eccentricity and phase of the published RV orbit. Inputs data/rv_constrained_{single,multiple}.csv (fetch.sh).

For each HZ host with such a solution we take, among its solutions, the one with the lowest BIC (for multi-planet
solutions, the companion whose RV period is closest to the DR4 period), and recompute the orbit-averaged insolation
with our host luminosity, temperature and mass and the RV-constrained period, eccentricity and mass. The mass is solved
from the RV-constrained photocentre semimajor axis, parallax and period for a dark companion and our host mass, exactly
as in analysis.py (the catalog's m2_lower is a lower bound and is kept only for reference). The planet is counted as in the optimistic HZ if that insolation lies between the Kopparapu et
al. (2014) recent-Venus and early-Mars limits. Writes results/rv_constrained.csv.
"""
import numpy as np, pandas as pd
from hz_limits import seff
MJ_MS = 9.547919e-4
hz = pd.read_csv('results/hz_targets.csv')
s = pd.read_csv('data/rv_constrained_single.csv')
s = s.sort_values(['source_id', 'fit_bic'], kind='stable').drop_duplicates('source_id')
s = s[['source_id', 'solution_type', 'source_name', 'param_ids', 'period', 'eccentricity', 'semi_major_axis', 'parallax', 'm2_lower', 'p_rv', 'm_plan_rv', 'm_plan_rv_prov']]
mu = pd.read_csv('data/rv_constrained_multiple.csv').sort_values(['source_id', 'fit_bic'], kind='stable').drop_duplicates('source_id')
rows = []
for r in mu.itertuples():
    if r.source_id in set(s.source_id): continue
    P_dr4 = hz.loc[hz.source_id == r.source_id, 'period']
    if P_dr4.empty: continue
    d1, d2 = (abs(v - P_dr4.iloc[0]) if np.isfinite(v) else np.inf for v in (r.period1, r.period2))
    k = 1 if d1 <= d2 else 2
    m2 = r.m2_lower if k == 1 else r.m3_lower
    rows.append(dict(source_id=r.source_id, solution_type=r.solution_type, source_name=r.source_name, param_ids=getattr(r, f'param_ids{k}'),
                     period=getattr(r, f'period{k}'), eccentricity=getattr(r, f'eccentricity{k}'), semi_major_axis=getattr(r, f'semi_major_axis{k}'), parallax=r.parallax, m2_lower=m2,
                     p_rv=getattr(r, f'p_rv{k}'), m_plan_rv=getattr(r, f'm_plan_rv{k}'), m_plan_rv_prov=getattr(r, f'm_plan_rv_prov{k}')))
s = pd.concat([s, pd.DataFrame(rows)], ignore_index=True)
x = hz[['source_id', 'gaia_candidate_id', 'reliability', 'teff_use', 'lum_use', 'm1_use', 'period', 'eccentricity', 'm2_mj', 'S_avg', 'p_ohz']].merge(
    s.rename(columns={'period': 'P_rvc', 'eccentricity': 'e_rvc', 'm2_lower': 'm2_rvc_lower'}), on='source_id')
a1 = x.semi_major_axis / x.parallax                                  # au, photocentre = star for a dark companion
m2 = np.full(len(x), 1e-3)
for _ in range(200):                                                  # M2^3 / (M1 + M2)^2 = a1^3 / P^2 (Msun, au, yr)
    m2 = (a1 ** 3 / (x.P_rvc / 365.25) ** 2 * (x.m1_use + m2) ** 2) ** (1 / 3)
x['m2_rvc'] = m2 / MJ_MS
a = ((x.P_rvc / 365.25) ** 2 * (x.m1_use + x.m2_rvc * MJ_MS)) ** (1 / 3)
x['S_rvc'] = x.lum_use / (a ** 2 * np.sqrt(1 - x.e_rvc.clip(upper=0.97) ** 2))
x['in_ohz_rvc'] = (x.S_rvc <= seff('recent_venus', x.teff_use)) & (x.S_rvc >= seff('early_mars', x.teff_use))
x['dP_frac'] = x.period / x.P_rvc - 1
x.sort_values('P_rvc').to_csv('results/rv_constrained.csv', index=False)
print(len(x), 'HZ planets with an RV-constrained solution;', int(x.in_ohz_rvc.sum()), 'remain in the optimistic HZ')
print(x[['gaia_candidate_id', 'source_name', 'period', 'P_rvc', 'eccentricity', 'e_rvc', 'm2_mj', 'm2_rvc', 'S_avg', 'S_rvc', 'p_ohz', 'in_ohz_rvc']].round(2).to_string())
