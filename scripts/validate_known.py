"""Compare DR4 orbits with literature (NASA Exoplanet Archive) for candidates in known systems.
Input: results/sample.csv (baseline run with --ecc-mode gaia), data/nasa_known_all.csv
Output: results/validation_known.csv, results/validation_summary.json. Deterministic, offline."""
import pandas as pd, numpy as np, json, re
s = pd.read_csv('results/sample.csv'); e = pd.read_csv('data/nasa_known_all.csv')
def norm(n): return re.sub(r'[\s_]+', '', str(n)).lower()   # spaces and case ignored: 47UMa = 47 UMa
k = s[s.known_system.notna()].copy(); k['host'] = k.known_system.map(norm)
e['host'] = e.hostname.map(norm)
m = k.merge(e, on='host', how='inner')
m['pdiff'] = (m.pl_orbper / m.period - 1).abs()
m = m.sort_values('pdiff').drop_duplicates('source_id')
# without the period cut: every DR4 solution with p_planet > 0.5 on an archive host, against the closest known planet below
# 13 MJ; binned by DR4 period, with the number whose closest literature period is more than 10% longer
u = k[k.p_planet > 0.5].merge(e[~(e.pl_bmassj > 13)], on='host').assign(pdiff=lambda x: (x.pl_orbper / x.period - 1).abs())
u = u.sort_values('pdiff').drop_duplicates('source_id')
UNC = dict(n=int(len(u)), n_within10=int((u.pdiff < 0.1).sum()), median_abs_dP_all=float(u.pdiff.median()), bins={})
for lo, hi in [(0, 1000), (1000, 1400), (1400, 1e9)]:
    b = u[(u.period >= lo) & (u.period < hi)]
    UNC['bins'][f'{lo}-{int(min(hi, 99999))}'] = dict(n=int(len(b)), n_within10=int((b.pdiff < 0.1).sum()),
                                                       n_lit_longer=int((b.pl_orbper > 1.1 * b.period).sum()))
# empirical period model for DR4 periods above 1400 d (analysis.py --period-model empirical): P_lit / P_DR4 of the closest
# known planet below 13 MJ, for every such solution on an archive host
u[['source_id', 'gaia_candidate_id', 'known_system', 'pl_name', 'period', 'pl_orbper', 'pdiff', 'p_ohz']].to_csv('results/validation_unconditional.csv', index=False)
UNC['ratio_lit_over_dr4_long'] = sorted(float(x) for x in (u.pl_orbper / u.period)[u.period >= 1400])
mis = u[(u.pdiff >= 0.1) & (u.p_ohz > 0.5)]
UNC['hz_unmatched'] = [dict(name=n, P_dr4=float(a), P_lit=float(b_), lit_mass=float(c_) if pd.notna(c_) else None)
                       for n, a, b_, c_ in zip(mis.known_system, mis.period, mis.pl_orbper, mis.pl_bmassj)]
# the same, for hosts whose closest literature companion of any mass is longer than the DR4 period by >10% (e.g. a brown dwarf)
ua = k[(k.p_planet > 0.5) & (k.p_ohz > 0.5)].merge(e, on='host').assign(pdiff=lambda x: (x.pl_orbper / x.period - 1).abs())
ua = ua.sort_values('pdiff').drop_duplicates('source_id')
UNC['hz_known_unmatched_any_mass'] = sorted(set(ua.known_system[ua.pdiff >= 0.1]))
n_match20 = int(((m.pdiff < 0.2) & ~(m.pl_bmassj > 13) & (m.p_planet > 0.5)).sum())
# same planet: periods within 10%, literature mass below 13 MJ, and a DR4 solution that is itself a planet
# (p_planet > 0.5; this removes e.g. a 1300 MJ DR4 companion that happens to share the period of WASP-55 b)
m = m[(m.pdiff < 0.1) & ~(m.pl_bmassj > 13) & (m.p_planet > 0.5)]
ecc_col = 'ecc_gaia' if 'ecc_gaia' in m else 'eccentricity'
m['de'] = m[ecc_col] - m.pl_orbeccen
# archive source of the true mass; studies that fit Hipparcos-Gaia or Gaia astrometry (checked by hand against the papers)
GAIA_REFS = ['XIAO_ET_AL__2023', 'LI_ET_AL__2021', 'FENG_ET_AL__2022', 'PHILIPOT_ET_AL_2023', 'WINN_2022',
             'GAIA_COLLABORATION_ET_AL_2026', 'BARBATO_ET_AL_2026', 'BARDALEZ_GAGLIUFFI_ET_AL_2025']
m['mass_ref'] = m.pl_bmassj_reflink.astype(str).str.extract(r'refstr=(\S+)')[0] if 'pl_bmassj_reflink' in m else None
m['mass_uses_gaia'] = m.mass_ref.isin(GAIA_REFS)
cols = ['source_id', 'gaia_candidate_id', 'pl_name', 'discoverymethod', 'period', 'pl_orbper', ecc_col, 'pl_orbeccen', 'de',
        'm2_mj', 'pl_bmassj', 'pl_bmassprov', 'mass_ref', 'mass_uses_gaia', 'reliability', 'p_ohz']
m[cols].rename(columns={ecc_col: 'ecc_dr4'}).to_csv('results/validation_known.csv', index=False)
me = m.dropna(subset=['pl_orbeccen'])
tm = m[m.pl_bmassprov == 'Mass']
summ = dict(n_matched=int(len(m)), n_with_lit_ecc=int(len(me)),
            median_abs_dP_over_P=float(m.pdiff.median()),
            median_de=float(me.de.median()), mean_de=float(me.de.mean()),
            frac_dr4_e_higher=float((me.de > 0).mean()), n_dr4_e_higher=int((me.de > 0).sum()),
            median_abs_de=float(me.de.abs().median()),
            n_true_mass=int(len(tm)), median_mass_ratio_truemass=float((tm.m2_mj / tm.pl_bmassj).median()),
            n_hz_matched=int((m.p_ohz > 0.5).sum()), n_match_20pct=n_match20, n_known_hosts_no_archive_host=len(set(k.host) - set(e.host)))
r = (tm.m2_mj / tm.pl_bmassj)
summ['mass_ratio_outliers'] = [dict(pl_name=n, ratio=float(x), p_ohz=float(q)) for n, x, q in
                               zip(tm.pl_name, r, tm.p_ohz) if abs(x - 1) > 0.6]
summ['unconditional'] = UNC
summ['n_truemass_uses_gaia'] = int(tm.mass_uses_gaia.sum())
rng = np.random.default_rng(7); de = me.de.values
boot = np.median(rng.choice(de, (10000, len(de))), axis=1)
summ['median_de_ci95'] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
from scipy.stats import binomtest
summ['sign_test_p'] = float(binomtest(int((de > 0).sum()), int((de != 0).sum())).pvalue)
summ['sign_test_p_onesided'] = float(binomtest(int((de > 0).sum()), int((de != 0).sum()), alternative='greater').pvalue)
from scipy.stats import wilcoxon
summ['wilcoxon_p'] = float(wilcoxon(de[de != 0]).pvalue)
summ['mass_ratio_truemass_16_84'] = [float(x) for x in np.percentile(tm.m2_mj / tm.pl_bmassj, [16, 84])] if len(tm) else None
json.dump(summ, open('results/validation_summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))
