"""Generate the paper's tables from results/: LaTeX in paper/, a plain-text top-20 list and the AAS machine-readable table in results/."""
import pandas as pd, numpy as np, json, os
h = pd.read_csv('results/hz_targets.csv')
det = pd.read_csv('results/detectability.csv')
names = pd.read_csv('data/catalog_names.csv') if os.path.exists('data/catalog_names.csv') else pd.DataFrame(columns=['source_id', 'cat_name'])
h = h.merge(det.drop(columns=['gaia_candidate_id']), on='source_id', how='left').merge(names[['source_id', 'cat_name']], on='source_id', how='left')
def nm(r):
    if isinstance(r.known_system, str): return r.known_system.replace('HD', 'HD~') if r.known_system.startswith('HD') else r.known_system
    return r.cat_name.replace(' ', '~') if isinstance(r.cat_name, str) else '\\nodata$^{f}$'
def tier(r): return {'A_gold': 'A', 'B_strict': 'B', 'C_other': 'C', 'D_flagged': 'D'}[r.reliability]
os.makedirs('paper', exist_ok=True)

# known systems in the HZ sample whose DR4 period differs from every literature period by more than 10%
UNMATCHED = set(json.load(open('results/validation_summary.json'))['unconditional']['hz_known_unmatched_any_mass'])
# HARPS-N follow-up status (Sozzetti et al. 2026, Table A.1), archival-RV verdicts, RV-constrained periods, wide companions
HN = pd.read_csv('data/harpsn_sozzetti2026.csv').set_index('source_id').harpsn_status
HNVAL = set(HN[HN == 'Validated'].index)
ARV = pd.read_csv('results/archival_rv.csv').set_index('source_id').verdict
RVC = pd.read_csv('results/rv_constrained.csv').set_index('source_id').P_rvc
_wc = pd.read_csv('results/wide_companions.csv').sort_values('s_au')
WC = _wc.groupby('host_id').companion_id.first(); WCS = _wc.groupby('host_id').s_au.min()
_wca = _wc.merge(h[['source_id', 'semi_major_axis']].rename(columns={'source_id': 'host_id'}), on='host_id')
ACC = set(_wca[_wca.acc_disp_mas_1msun > _wca.semi_major_axis].host_id)     # a 1 Msun companion could mimic the orbit
_rt = pd.read_csv('results/rvs_test.csv'); VAR = set(_rt[(_rt.label == 'hz') & (_rt.rv_variable == True)].source_id)
BRIGHT = {b_['host'] for b_ in json.load(open('results/wide_summary.json'))['bright_neighbour_10as']}
# ---- Table: top 20 tier A/B targets
t = h[h.reliability.isin(['A_gold', 'B_strict'])].head(20)
rows, NONAME = [], []
for i, (_, r) in enumerate(t.iterrows(), 1):
    alias = '$^{a}$' if (r.year_alias or r.scanlaw_alias) else ''
    alias += '$^{b}$' if r.ecc_fixed else ''
    known = ('$^{d}$' if r.known_system in UNMATCHED else '$^{c}$') if isinstance(r.known_system, str) else ''
    known += '$^{e}$' if r.source_id in HNVAL else ''
    alias += '$^{g}$' if r.source_id in ACC else ''
    alias += '$^{h}$' if (r.tierB_pdark_only and r.reliability == 'B_strict') else ''
    alias += '$^{i}$' if r.gaia_candidate_id in BRIGHT else ''
    alias += '$^{j}$' if r.source_id in VAR else ''
    if not isinstance(r.known_system, str) and not isinstance(r.cat_name, str): NONAME.append(str(r.source_id))
    pexo = '\\nodata' if not np.isfinite(r.p_exo_dpac) else f'{r.p_exo_dpac:.2f}'
    esig = '\\nodata' if r.ecc_fixed or not np.isfinite(r.eccentricity_error) else f'{r.eccentricity_error:.2f}'
    rows.append(' & '.join([str(i), r.gaia_candidate_id.replace('Gaia-ASOI-', '') + alias, nm(r) + known, f'{r.dist_pc:.1f}', f'{r.m1_use:.2f}',
                            f'{r.teff_use:.0f}', f'${r.m2_mj:.1f}_{{-{r.m2_mj - r.m2_mj_lo:.1f}}}^{{+{r.m2_mj_hi - r.m2_mj:.1f}}}$',
                            f'{r.period:.0f}', f'{r.eccentricity:.2f}', esig, f'{r.S_avg:.2f}', f'{r.p_ohz:.2f}', f'{r.p_chz:.2f}', pexo, f'{r.significance:.1f}',
                            f'{r.amax_moon_pro_rp:.0f}', f'{r.trojan_nbody_frac:.2f}', f'{r.theta_moon_max_mas:.2f}', f'{r.K_planet_ms:.0f}', tier(r)]) + r' \\')
tex = r"""\begin{longrotatetable}
\begin{deluxetable*}{rllrrrcrrrrrrrrrrrrc}
\tablecaption{The twenty highest-ranked tier A and B habitable-zone giant-planet candidates.\label{tab:top}}
\tablewidth{0pt}\tabletypesize{\scriptsize}
\tablehead{\colhead{Rank} & \colhead{ASOI} & \colhead{Name} & \colhead{$d$} & \colhead{$M_1$} & \colhead{$T_{\rm eff}$} &
\colhead{$M_2$} & \colhead{$P$} & \colhead{$e$} & \colhead{$\sigma_e$} & \colhead{$\langle S\rangle$} & \colhead{$p_{\rm OHZ}$} & \colhead{$p_{\rm CHZ}$} & \colhead{$P_{\rm exo}$} & \colhead{$a_0/\sigma_{a_0}$} &
\colhead{$a_{\rm crit}$} & \colhead{$f_{\rm Troj}$} & \colhead{$\theta_m$} & \colhead{$K$} & \colhead{Tier} \\
\colhead{} & \colhead{} & \colhead{} & \colhead{(pc)} & \colhead{($M_\odot$)} & \colhead{(K)} & \colhead{($M_{\rm J}$)} & \colhead{(d)} &
\colhead{} & \colhead{} & \colhead{($S_\oplus$)} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{($R_p$)} & \colhead{} & \colhead{(mas)} & \colhead{(m\,s$^{-1}$)} & \colhead{}}
\startdata
""" + '\n'.join(rows) + r"""
\enddata
\tablecomments{ASOI is the \textit{Gaia} DR4 candidate number (Gaia-ASOI-NNNNN). Names are the known-system designation from the DR4
catalog or, otherwise, the Hipparcos or Tycho-2 counterpart from the \textit{Gaia} DR3 best-neighbor tables. $M_2$ is the median and
16th--84th percentile range of the Monte Carlo companion mass. $p_{\rm OHZ}$ and $p_{\rm CHZ}$ are the probabilities of lying in the
optimistic and conservative habitable zones, $P_{\rm exo}$ the DPAC exoplanet probability and $a_0/\sigma_{a_0}$ the significance of the orbit. $a_{\rm crit}$ is the prograde satellite stability limit, $f_{\rm Troj}$ the fraction
of $L_4$/$L_5$ test particles that remain co-orbital for $10^4$ orbits, $\theta_m$ the angular size of $a_{\rm crit}$, and $K$ the stellar RV semi-amplitude implied
by the DR4 orbit. $^{a}$Period within 10\% of one year or within 2\% of a scanning-law frequency (Section~\ref{sec:vetting}).
$^{b}$DR4 eccentricity not fitted (exactly zero, or without an uncertainty). $^{c}$Planet known before DR4. """ + (r'$^{d}$Known system in which no literature companion has a period within 10\% of the DR4 value. ' if any('$^{d}$' in x for x in rows) else '') + r"""$^{e}$HARPS-N velocities compatible with the DR4 orbit (``validated'' by \citealt{Sozzetti2026}, pending full confirmation). $^{f}$No Hipparcos, Tycho-2 or literature name; \textit{Gaia} DR3 """ + ', '.join(NONAME) + r""".
""" + (r'$^{g}$A co-moving companion close enough that its pull could exceed the DR4 orbit (Section~\ref{sec:vetting}).' + '\n' if set(t.source_id) & ACC else '') + (
r'$^{h}$In tier B only through $p_{\rm dark}>0.5$, not in the DPAC strict sample.' + '\n' if (t.tierB_pdark_only.astype(bool) & (t.reliability == 'B_strict')).any() else '') + (
r'$^{i}$A star brighter than the host within 10\arcsec\ (Section~\ref{sec:vetting}).' + '\n' if t.gaia_candidate_id.isin(BRIGHT).any() else '') + (
r'$^{j}$RVS velocities variable ($p<10^{-3}$ of constancy; Section~\ref{sec:rvcheck}).' + '\n' if t.source_id.isin(VAR).any() else '') + r"""Ranks are within tiers A and B; the machine-readable table ranks all tiers.}
\end{deluxetable*}
\end{longrotatetable}
"""
# letter the conditional notes g, h, i consecutively in the order in which they appear
_used = [c for c in 'ghij' if '$^{' + c + '}$' in tex.split('\\tablecomments')[0]]
for _c in 'ghij': tex = tex.replace('$^{' + _c + '}$', '$^{@' + _c + '}$')
for _new, _c in zip('ghij', _used): tex = tex.replace('$^{@' + _c + '}$', '$^{' + _new + '}$')
open('paper/table_top.tex', 'w').write(tex)

# ---- Table: archival HARPS RVs against the DR4 orbits (results/archival_rv.csv)
ar = pd.read_csv('results/archival_rv.csv').merge(h[['source_id', 'known_system']].rename(columns={'known_system': 'ks'}), on='source_id', how='left')
ar = ar[ar.verdict != 'too few RVs'].copy()
ar['nm'] = ar.ks.fillna(ar.rvbank_name).str.replace(r'^(HD|GJ)\s*', r'\1~', regex=True)
ar['key'] = ar.nm.str.extract(r'(\d+)')[0].astype(int)
ar['vk'] = ar.verdict.map({'consistent': 0, 'inconsistent': 1, 'unconstrained': 2, 'multi-planet': 3})
ar = ar.sort_values(['vk', 'key'])
TIER = {'A_gold': 'A', 'B_strict': 'B', 'C_other': 'C', 'D_flagged': 'D'}
rws = []
for r in ar.itertuples():
    rws.append(' & '.join([r.nm, r.gaia_candidate_id.replace('Gaia-ASOI-', ''), TIER[r.reliability], str(int(r.n_rv)), f'{r.span_d / 365.25:.1f}',
                           f'{r.period:.0f}', f'{r.K_pred:.0f}', f'{r.K_pred_lo95:.0f}--{r.K_pred_hi95:.0f}', f'${r.K_fit:.0f}\\pm{r.K_fit_err:.0f}$',
                           f'{r.chi2_const - r.chi2_dr4_freeK:.0f}', r.verdict]) + r' \\')
tex4 = r'''\begin{deluxetable*}{llcrrrrrrrl}
\tablecaption{Archival HARPS velocities compared with the DR4 orbits of HZ candidates.\label{tab:rv}}
\tablewidth{0pt}\tabletypesize{\footnotesize}
\tablehead{\colhead{Name} & \colhead{ASOI} & \colhead{Tier} & \colhead{$N_{\rm RV}$} & \colhead{Span} & \colhead{$P_{\rm DR4}$} & \colhead{$K_{\rm pred}$} &
\colhead{95\% range} & \colhead{$K_{\rm fit}$} & \colhead{$\Delta\chi^2$} & \colhead{Verdict} \\
\colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{(yr)} & \colhead{(d)} & \colhead{(m\,s$^{-1}$)} & \colhead{(m\,s$^{-1}$)} & \colhead{(m\,s$^{-1}$)} & \colhead{} & \colhead{}}
\startdata
''' + '\n'.join(rws) + r'''
\enddata
\tablecomments{Velocities from the HARPS database of \citet{Trifonov2020} as updated by \citet{Perdelwitz2024}. $K_{\rm pred}$ is the
semi-amplitude implied by the DR4 orbit, with its central 95\% range from the DR4 uncertainties. $K_{\rm fit}$ is fitted to the velocities
with every other element of the DR4 orbit (period, eccentricity, argument and time of periastron) held fixed, and $\Delta\chi^2$ is its
improvement over a constant velocity. ``Consistent'': $\Delta\chi^2>25$ and $K_{\rm fit}$ lies within the 95\% range of $K_{\rm pred}$; ``inconsistent'': either condition fails; ``unconstrained'': the 95\% range of $K_{\rm pred}$ spans more than a factor of ten; ``multi-planet'': the velocities are dominated by other planets that a single Keplerian does not model.}
\end{deluxetable*}
'''
open('paper/table_rv.tex', 'w').write(tex4)

# ---- Table: archival HARPS RVs against the DR4 orbits (results/archival_rv.csv)
ar = pd.read_csv('results/archival_rv.csv').merge(h[['source_id', 'known_system']].rename(columns={'known_system': 'ks'}), on='source_id', how='left')
ar = ar[ar.verdict != 'too few RVs'].copy()
ar['nm'] = ar.ks.fillna(ar.rvbank_name).str.replace(r'^(HD|GJ)\s*', r'\1~', regex=True)
ar['key'] = ar.nm.str.extract(r'(\d+)')[0].astype(int)
ar = ar.sort_values(['verdict', 'key'], key=lambda c: c.map({'consistent': 0, 'inconsistent': 1, 'unconstrained': 2, 'multi-planet': 3}) if c.name == 'verdict' else c)
rws = []
for r in ar.itertuples():
    rws.append(' & '.join([r.nm, r.gaia_candidate_id.replace('Gaia-ASOI-', ''), tier(pd.Series({'reliability': r.reliability})), str(int(r.n_rv)), f'{r.span_d / 365.25:.1f}',
                           f'{r.period:.0f}', f'{r.K_pred:.0f}', f'{r.K_pred_lo95:.0f}--{r.K_pred_hi95:.0f}', f'${r.K_fit:.0f}\\pm{r.K_fit_err:.0f}$',
                           f'{r.chi2_const - r.chi2_dr4_freeK:.0f}', r.verdict]) + r' \\')
tex4 = r'''\begin{deluxetable*}{llcrrrrrrrl}
\tablecaption{Archival HARPS velocities compared with the DR4 orbits of HZ candidates.\label{tab:rv}}
\tablewidth{0pt}\tabletypesize{\footnotesize}
\tablehead{\colhead{Name} & \colhead{ASOI} & \colhead{Tier} & \colhead{$N_{\rm RV}$} & \colhead{Span} & \colhead{$P_{\rm DR4}$} & \colhead{$K_{\rm pred}$} &
\colhead{95\% range} & \colhead{$K_{\rm fit}$} & \colhead{$\Delta\chi^2$} & \colhead{Verdict} \\
\colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{(yr)} & \colhead{(d)} & \colhead{(m\,s$^{-1}$)} & \colhead{(m\,s$^{-1}$)} & \colhead{(m\,s$^{-1}$)} & \colhead{} & \colhead{}}
\startdata
''' + '\n'.join(rws) + r'''
\enddata
\tablecomments{Velocities from the HARPS database of \citet{Trifonov2020} as updated by \citet{Perdelwitz2024}. $K_{\rm pred}$ is the
semi-amplitude implied by the DR4 orbit, with its central 95\% range from the DR4 uncertainties. $K_{\rm fit}$ is fitted to the velocities
with every other element of the DR4 orbit (period, eccentricity, argument and time of periastron) held fixed, and $\Delta\chi^2$ is its
improvement over a constant velocity. ``Consistent'': $\Delta\chi^2>25$ and $K_{\rm fit}$ lies within the 95\% range of $K_{\rm pred}$; ``inconsistent'': either condition fails; ``unconstrained'': the 95\% range of $K_{\rm pred}$ spans more than a factor of ten; ``multi-planet'': the velocities are dominated by other planets that a single Keplerian does not model.}
\end{deluxetable*}
'''
open('paper/table_rv.tex', 'w').write(tex4)

# ---- Table: sample construction (counts from summary.json)
S = json.load(open('results/summary.json'))
sel = [(r'Entries in \texttt{gaia\_exoplanet\_candidates}', S['n_candidate_entries']),
       ('Unique sources', S['n_candidates_total']),
       (r'\quad unflagged, with an orbit$^{a}$', S['n_with_orbit']),
       (r'\quad with a host mass', S['n_with_m1']),
       (r'\quad with $0.08<M_1<1.6\,M_\odot$', S['n_astrometric_with_host_mass']),
       (r'\quad with $p_{\rm planet}>0.5$', S['n_planet_p>0.5']),
       (r'\quad with $p_{\rm OHZ}>0.5$ (HZ sample)', S['n_ohz_p>0.5']),
       (r'\quad with $p_{\rm CHZ}>0.5$', S['n_chz_p>0.5'])]
rb = S['n_ohz_by_reliability']
tex = r'''\begin{deluxetable}{lr}
\tablecaption{Construction of the habitable-zone sample.\label{tab:selection}}
\tablewidth{\columnwidth}
\tablehead{\colhead{Selection step} & \colhead{Number}}
\startdata
''' + '\n'.join(a + ' & ' + f'{b:,}'.replace(',', '{,}') + ' \\\\' for a, b in sel) + r'''
\cutinhead{HZ sample by tier}
A (gold sample) & ''' + str(rb.get('A_gold', 0)) + r''' \\
B (strict or $p_{\rm dark}>0.5$) & ''' + str(rb.get('B_strict', 0)) + r''' \\
C (other) & ''' + str(rb.get('C_other', 0)) + r''' \\
D (flagged) & ''' + str(rb.get('D_flagged', 0)) + r''' \\
\enddata
\tablecomments{Each indented row is a subset of the row above. $p_{\rm planet}$, $p_{\rm OHZ}$ and $p_{\rm CHZ}$ are defined in Sections~\ref{sec:mass} and \ref{sec:hz}, and the tiers and $p_{\rm dark}$ in Section~\ref{sec:vetting}. $^{a}$\texttt{Orbital} or \texttt{OrbitalAlternative}
solution with positive $a_0$ and parallax, from the main or supplementary orbit table; entries flagged as rejected,
spurious or binary in the catalog comments are removed.}
\end{deluxetable}
'''
open('paper/table_selection.tex', 'w').write(tex)

# ---- Table: RV follow-up plan, the fifteen highest-ranked new tier A/B candidates
rp = pd.read_csv('results/rv_plan.csv')
rp = rp[rp.reliability.isin(['A_gold', 'B_strict'])].copy(); rp['rank_ab'] = np.arange(1, len(rp) + 1)   # rank within tiers A and B, as in Table 2
rp = rp[rp.new & rp.reliability.isin(['A_gold', 'B_strict'])].head(15)
from astropy.time import Time
MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
def _d(j): return Time(j, format='jd').strftime('%Y %b %d') if np.isfinite(j) else '\\nodata'
rows = []
for r in rp.itertuples():
    site = 'N,S' if (r.north_ok and r.south_ok) else ('N' if r.north_ok else 'S')
    ex = sorted([r.rv_extremum_a_bjd, r.rv_extremum_b_bjd])
    rows.append(' & '.join([str(int(r.rank_ab)), r.gaia_candidate_id.replace('Gaia-ASOI-', '') + ('$^{a}$' if r.source_id in VAR else ''), f'{r.phot_g_mean_mag:.1f}', f'{r.dec:+.0f}'.replace('-', '$-$'),
                            f'{r.period:.0f}', f'{r.K_planet_ms:.0f}', MON[int(r.opposition_month) - 1], site, _d(ex[0]), _d(ex[1]),
                            f'{r.phase_unc_2027p5_d:.0f}']) + r' \\')
tex = r"""\begin{deluxetable*}{rlrrrrlllll}
\tablecaption{Radial-velocity follow-up of the fifteen highest-ranked new tier A and B candidates.\label{tab:rvplan}}
\tablewidth{0pt}\tabletypesize{\footnotesize}
\tablehead{\colhead{Rank} & \colhead{ASOI} & \colhead{$G$} & \colhead{Dec} & \colhead{$P$} & \colhead{$K$} & \colhead{Opp.} & \colhead{Site} &
\colhead{RV extremum 1} & \colhead{RV extremum 2} & \colhead{$\sigma_\phi$} \\
\colhead{} & \colhead{} & \colhead{(mag)} & \colhead{(deg)} & \colhead{(d)} & \colhead{(m\,s$^{-1}$)} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{(d)}}
\startdata
""" + '\n'.join(rows) + r"""
\enddata
\tablecomments{Rank is within tiers A and B, as in Table~\ref{tab:top}. $K$ is the semi-amplitude predicted from the DR4 orbit for a dark companion. Opp.\ is the month in which the host is opposite the Sun, and Site gives whether it rises above airmass 2 at a northern (N, La Palma) or southern (S, La Silla) site. The two RV extrema are the first maximum and minimum of the predicted curve after 2027 January 1; astrometry does not fix the sign of the curve, so either may be the maximum. $\sigma_\phi$ is the timing uncertainty in mid-2027 from the DR4 period error, a lower bound because the DR4 period errors are underestimated at long periods (Section~\ref{sec:epoch}). A stellar companion would instead give an amplitude of about 1\,km\,s$^{-1}$ or more, or a second set of lines. $^{a}$RVS velocities variable (Section~\ref{sec:rvcheck}). The full list is in the repository (\texttt{results/rv\_plan.csv}).}
\end{deluxetable*}
"""
open('paper/table_rvplan.tex', 'w').write(tex)

# ---- Table: sensitivity
s = pd.read_csv('results/sensitivity.csv')
lab = {'baseline': 'Baseline', 'lum_flame': r'FLAME luminosities and GSP-Phot $T_{\rm eff}$',
       'lum_up': r'$L$ raised by 0.1\,dex', 'lum_down': r'$L$ lowered by 0.1\,dex',
       'lum_up_s': r'$L$ raised by 0.025\,dex', 'lum_down_s': r'$L$ lowered by 0.025\,dex',
       'no_extinction': r'No extinction correction', 'no_corr': r'Orbital elements drawn independently',
       'no_evolved': r'Exclude evolved hosts (FLAME stage $>360$)',
       'ecc_ls': r'Lucy--Sweeney: $e=0$ if $e<2.45\sigma_e$', 'ecc_rvknown': r'Literature $e$ for known planets',
       'poorly_constrained': r'Include \texttt{OrbitalPoorlyConstrained}',
       'albedo_0.1': r'Moon Bond albedo 0.1', 'albedo_0.5': r'Moon Bond albedo 0.5', 'frg_270': r'Runaway limit 270\,W\,m$^{-2}$',
       'frg_320': r'Runaway limit 320\,W\,m$^{-2}$', 'moone_0.01': r'Moon eccentricity $e_m=0.01$', 'moone_0.0001': r'Moon eccentricity $e_m=10^{-4}$',
       'moonk2q_low': r'Moon $k_2/Q$ lowered tenfold', 'moonk2q_high': r'Moon $k_2/Q$ raised tenfold',
       'acrit_domingos': r'Moon limit of \citet{Domingos2006}', 'period_empirical': r'Empirical periods above 1400\,d',
       'ext_x2': r'Extinction doubled', 'seed2': r'Different random seed'}
groups = {'lum_flame': r'Stellar parameters', 'ecc_ls': r'Orbits and sample definition', 'albedo_0.1': r'Moon parameters',
          'seed2': 'Monte Carlo noise'}
rows = []
for r in s.itertuples():
    if r.variant in groups: rows.append(r'\cutinhead{' + groups[r.variant] + '}')
    rows.append(f"{lab[r.variant]} & {r.n_ohz} & {r.n_chz} & {r.n_AB} & {r.n_100pc} & {r.n_whole} & {r.n_window} & {r.med_e:.2f} \\\\")
tex = r"""\begin{deluxetable*}{lrrrrrrr}
\tablecaption{Sensitivity of the main counts to the adopted assumptions.\label{tab:sens}}
\tablehead{\colhead{Variant} & \colhead{$N_{\rm OHZ}$} & \colhead{$N_{\rm CHZ}$} & \colhead{$N_{\rm A+B}$} & \colhead{$N_{<100\,{\rm pc}}$} &
\colhead{$N_{\rm whole\,orbit}$} & \colhead{$N_{\rm moon\,window}$} & \colhead{median $e$}}
\startdata
""" + '\n'.join(rows) + r"""
\enddata
\tablecomments{$N_{\rm OHZ}$ and $N_{\rm CHZ}$ count candidates with probability $>0.5$ of lying in the optimistic and conservative HZ; $N_{\rm A+B}$ counts the HZ candidates in tiers A and B, and $N_{<100\,{\rm pc}}$ those within 100\,pc. The median $e$ is over the HZ sample.
$N_{\rm whole\,orbit}$ counts planets that stay in the optimistic HZ at pericenter and apocenter; $N_{\rm moon\,window}$ counts
planets with $p_{\rm win}>0.5$, that is, with $a_{\rm crit}>a_{\rm heat}$ (Section~\ref{sec:moons}).}
\end{deluxetable*}
"""
open('paper/table_sens.tex', 'w').write(tex)

# ---- Machine-readable table (AAS MRT format): every DR4 planet candidate with p_planet > 0.5. The detectability
# and ranking columns are filled only for the HZ sample (p_OHZ > 0.5); they are blank otherwise.
from astropy.table import Table, MaskedColumn
import astropy.units as u
smp = pd.read_csv('results/sample.csv')
smp = smp[smp.p_planet > 0.5].merge(det.drop(columns=['gaia_candidate_id']), on='source_id', how='left')
smp = smp.merge(names[['source_id', 'cat_name']], on='source_id', how='left')
extra = [c for c in h.columns if c not in smp.columns and c not in det.columns and c != 'cat_name']
smp = smp.merge(h[['source_id'] + extra], on='source_id', how='left')
rank = {sid: i for i, sid in enumerate(h.source_id, 1)}
smp['hz_rank'] = smp.source_id.map(rank)
smp['tier'] = smp.reliability.map({'A_gold': 'A', 'B_strict': 'B', 'C_other': 'C', 'D_flagged': 'D'})
smp['alias'] = (smp.year_alias.astype(bool) | smp.scanlaw_alias.astype(bool)).astype(int)
smp['supp'] = smp.supp.astype(bool).astype(int); smp['ecc_fixed'] = smp.ecc_fixed.astype(bool).astype(int)
smp['e_lt_ls'] = (smp.eccentricity < 2.45 * smp.eccentricity_error).astype(int)
smp['mmoon_max_earth'] = smp.mmoon_max_earth.where(smp.mmoon_max_earth < 1e3)   # blank = not tidally limited
smp['eccentricity_error'] = smp.eccentricity_error.where(smp.ecc_fixed == 0)   # DR4 uses a huge placeholder when e is fixed
smp['m2_upper_mj'] = smp.m2_dpac_upper / 9.547919e-4
smp['f_longP'] = (smp.period > 1400).astype(int)
smp['f_Pmis'] = smp.known_system.isin(UNMATCHED).astype(int)
smp['hn_status'] = smp.source_id.map(HN)
smp['arv_verdict'] = smp.source_id.map(ARV)
smp['P_rvc'] = smp.source_id.map(RVC)
smp['wide_comp'] = smp.source_id.map(WC).map(lambda v: str(int(v)) if pd.notna(v) else None)   # 19-digit id as text (A19 in the MRT)
smp['wide_s_au'] = smp.source_id.map(WCS)
smp['acc_flag'] = smp.source_id.isin(ACC).astype(int)
_known_ok = smp.known_system.notna() & ~smp.known_system.isin(UNMATCHED)
smp['confirmed'] = (_known_ok | smp.source_id.isin(HNVAL)).astype(int)
_rt = pd.read_csv('results/rvs_test.csv'); _rt = _rt[_rt.label == 'hz'].set_index('source_id')
smp['m2_max_rvs'] = smp.source_id.map(_rt.m2_max_mj)
smp['rv_variable'] = smp.source_id.map(_rt.rv_chisq_pvalue < 1e-3).astype(float)
smp['rv_variable'] = smp.rv_variable.where(smp.source_id.isin(_rt.index))
_ws = json.load(open('results/wide_summary.json'))
_bn = {b_['host'] for b_ in _ws['bright_neighbour_10as']}
smp['bright_nb'] = smp.gaia_candidate_id.isin(_bn).astype(int)
_er = pd.read_csv('results/epoch_refit.csv').set_index('source_id') if os.path.exists('results/epoch_refit.csv') else None
smp['Plo_refit'] = smp.source_id.map(_er.P_lo_prof) if _er is not None else np.nan
smp['p_ohz_refit'] = smp.source_id.map(_er.p_ohz_refit) if _er is not None else np.nan
smp['tierB_pdark_only'] = (smp.tierB_pdark_only.astype(bool) & (smp.reliability == 'B_strict')).astype(int)
smp = smp.sort_values(['hz_rank', 'source_id'], na_position='last', kind='stable')
for c_ in ['hz_rank', 'teff_use', 'rv_variable']:
    smp[c_] = smp[c_].round().astype('Int64')
MRT = [  # column, output name, unit, description, format
 ('hz_rank', 'Rank', None, 'Rank in the HZ target list, all tiers (blank: not in the HZ sample)', None),
 ('gaia_candidate_id', 'ASOI', None, 'Gaia DR4 exoplanet candidate identifier', None),
 ('source_id', 'GaiaDR4', None, 'Gaia source_id', None),
 ('known_system', 'Known', None, 'Known planetary system (DPAC cross-match)', None),
 ('cat_name', 'Name', None, 'HD/HIP/TYC/Gliese designation', None),
 ('tier', 'Tier', None, 'Validation tier (A, B, C, D; Section 2.3)', None),
 ('ra', 'RAdeg', u.deg, 'Right ascension (ICRS, epoch J2017.5)', '{:.6f}'),
 ('dec', 'DEdeg', u.deg, 'Declination (ICRS, epoch J2017.5)', '{:.6f}'),
 ('dist_pc', 'Dist', u.pc, 'Distance (inverse parallax)', '{:.2f}'),
 ('phot_g_mean_mag', 'Gmag', u.mag, 'Gaia G magnitude', '{:.3f}'),
 ('teff_use', 'Teff', u.K, 'Adopted stellar effective temperature', None),
 ('lum_use', 'Lum', u.Lsun, 'Adopted stellar luminosity', '{:.3e}'),
 ('m1_use', 'M1', u.Msun, 'Adopted stellar mass', '{:.3f}'),
 ('m2_mj', 'Mp', u.UnrecognizedUnit('Mjup'), 'Companion mass, median of Monte Carlo draws', '{:.2f}'),
 ('m2_mj_lo', 'b_Mp', u.UnrecognizedUnit('Mjup'), '16th percentile of companion mass', '{:.2f}'),
 ('m2_mj_hi', 'B_Mp', u.UnrecognizedUnit('Mjup'), '84th percentile of companion mass', '{:.2f}'),
 ('sol_type', 'Sol', None, 'DR4 solution type', None),
 ('significance', 'Sig', None, 'Significance of the orbit (a0 / sigma_a0)', '{:.1f}'),
 ('period', 'Per', u.d, 'Orbital period', '{:.2f}'),
 ('eccentricity', 'e', None, 'DR4 eccentricity', '{:.3f}'),
 ('eccentricity_error', 'e_e', None, 'Uncertainty of DR4 eccentricity', '{:.3f}'),
 ('e_lt_ls', 'f_e', None, '1 if e < 2.45 e_e (not significant; Lucy & Sweeney 1971)', None),
 ('ecc_fixed', 'efix', None, '1 if DR4 eccentricity not fitted (exactly zero, or no uncertainty given); held fixed in the Monte Carlo', None),
 ('a_au', 'a', u.AU, 'Orbital semimajor axis', '{:.3f}'),
 ('S_avg', 'S', None, 'Orbit-averaged insolation (Earth units)', '{:.3e}'),
 ('inclination', 'i', u.deg, 'DR4 orbital inclination', '{:.1f}'),
 ('f_longP', 'fLongP', None, '1 if P > 1400 d (DR4 periods there often shorter than literature; Section 4)', None),
 ('f_Pmis', 'fPmis', None, '1 if known system with no literature period within 10% of the DR4 value', None),
 ('hn_status', 'HNstat', None, 'HARPS-N status from Sozzetti et al. (2026, Table A.1): Validated (2 or more spectra compatible with the DR4 orbit) or Single (one spectrum, single-lined CCF) (blank: not observed)', None),
 ('arv_verdict', 'RVchk', None, 'Archival HARPS RV check (Section 4.1): consistent, inconsistent or multi-planet (blank: no data in the Trifonov et al. 2020 database)', None),
 ('P_rvc', 'Prvc', u.d, 'Period of the DR4 astrometry+RV solution, if one exists (blank: none)', '{:.1f}'),
 ('wide_comp', 'WComp', None, 'Gaia source_id of nearest common-proper-motion companion within 10000 au (blank: none)', None),
 ('wide_s_au', 'WSep', u.AU, 'Projected separation of that companion', '{:.0f}'),
 ('acc_flag', 'fAcc', None, '1 if a 1 Msun companion at that separation could displace the host by more than a0 over half the DR4 baseline', None),
 ('confirmed', 'Conf', None, '1 if a known planet with a literature period within 10% of the DR4 value, or HARPS-N validated', None),
 ('tierB_pdark_only', 'fPdk', None, '1 if in tier B only through p_dark > 0.5 (not in the DPAC strict sample)', None),
 ('m2_max_rvs', 'MmaxRVS', u.UnrecognizedUnit('Mjup'), 'Conservative 95% upper limit on the companion mass from the scatter of the DR4 RVS velocities (blank: no RVS data)', '{:.1f}'),
 ('rv_variable', 'RVvar', None, '1 if the DR4 RVS velocities are variable (DPAC constancy p-value < 0.001)', None),
 ('bright_nb', 'fBright', None, '1 if a star brighter than the host lies within 10 arcsec (Section 2.3)', None),
 ('Plo_refit', 'Plorefit', u.d, 'Lower limit on the period (delta chi2 = 4) from our refit of the DR4 epoch astrometry (P > 1400 d only)', '{:.0f}'),
 ('p_ohz_refit', 'pOHZrefit', None, 'Optimistic-HZ probability from the epoch-astrometry refit, substellar companions only (P > 1400 d only; prior dependent)', '{:.3f}'),
 ('p_exo_dpac', 'Pexo', None, 'DPAC exoplanet probability (blank: not given)', '{:.3f}'),
 ('p_lowmass_dpac', 'Plow', None, 'DPAC low-mass companion probability (blank: not given)', '{:.3f}'),
 ('p_dark', 'pDark', None, 'DPAC probability that the companion is dark (blank: not given)', '{:.3f}'),
 ('m2_upper_mj', 'Mup', u.UnrecognizedUnit('Mjup'), 'DPAC upper companion mass allowing for companion light', '{:.2f}'),
 ('p_planet', 'pPl', None, 'Probability that the companion mass is below 13 Jupiter masses', '{:.3f}'),
 ('p_ohz', 'pOHZ', None, 'Probability of lying in the optimistic HZ', '{:.3f}'),
 ('p_chz', 'pCHZ', None, 'Probability of lying in the conservative HZ', '{:.3f}'),
 ('p_whole_orbit_ohz', 'pWhole', None, 'Probability that the whole orbit lies in the optimistic HZ', '{:.3f}'),
 ('p_moon_window', 'pWin', None, 'Joint probability of a moon window and an optimistic-HZ orbit', '{:.3f}'),
 ('amax_moon_pro_rp', 'acrit', None, 'Prograde moon stability limit (planet radii)', '{:.1f}'),
 ('mmoon_max_earth', 'Mmoon', u.Unit('Mgeo', parse_strict='silent'), 'Maximum tidally surviving moon mass (blank: above 1000)', '{:.3g}'),
 ('trojan_nbody_frac', 'fTroj', None, 'Fraction of L4/L5 test particles surviving 1e4 orbits (blank: not in the HZ sample)', '{:.2f}'),
 ('K_planet_ms', 'K', u.m / u.s, 'Stellar RV semi-amplitude (blank: not in the HZ sample)', '{:.1f}'),
 ('theta_a_mas', 'theta', u.mas, 'Angular semimajor axis of the planet orbit (blank: not in the HZ sample)', '{:.1f}'),
 ('theta_moon_max_mas', 'thetaM', u.mas, 'Angular size of the moon stability limit (blank: not in the HZ sample)', '{:.3f}'),
 ('trojan10_offset_mas', 'dTroj', u.mas, 'Sky offset of planet from reflex orbit for a 10 Earth-mass Trojan (blank: not in the HZ sample)', '{:.4f}'),
 ('bl_min_eirp_W', 'EIRP', u.W, 'Breakthrough Listen minimum detectable EIRP (blank: not observed)', '{:.3g}'),
 ('alias', 'Alias', None, '1 if period is near the 1-yr or a scanning-law alias', None),
 ('supp', 'Supp', None, '1 if orbit is from the supplementary DR4 table', None),
 ('score', 'Score', None, 'Ranking score (Section 3.6) (blank: not in the HZ sample)', '{:.4f}'),
]
tab = Table()
for c, n, un, desc, fmt in MRT:
    if smp[c].dtype == object:
        tab[n] = MaskedColumn(smp[c].fillna('').astype(str).values.astype('U'), mask=smp[c].isna().values)
    elif str(smp[c].dtype) == 'Int64':
        tab[n] = MaskedColumn(smp[c].fillna(0).astype(int).values, mask=smp[c].isna().values)
    else:
        tab[n] = MaskedColumn(smp[c].values, mask=smp[c].isna().values)
    if un is not None: tab[n].unit = un
    tab[n].description = desc
    if fmt: tab[n].format = fmt
tab.meta['comments'] = []
tab.meta['title'] = 'Habitable-zone giant-planet candidates with astrometric masses from Gaia DR4: targets for exomoon and Trojan searches'
tab.meta['authors'] = 'Chawla S.H., Dubey D.'
tab.write('results/table_mrt.txt', format='ascii.mrt', overwrite=True)
txt = open('results/table_mrt.txt').read().replace('Title:', 'Title: ' + tab.meta['title'], 1).replace('Authors:', 'Authors: ' + tab.meta['authors'], 1)
txt = txt.replace('Table:', 'Table: Gaia DR4 planet candidates with p_planet > 0.5, ranked HZ sample first', 1)
open('results/table_mrt.txt', 'w').write(txt)
# read the MRT back: a wrong byte-by-byte header (e.g. a column wider than declared) fails here
_chk = Table.read('results/table_mrt.txt', format='ascii.mrt')
assert len(_chk) == len(tab) and all(str(a) == str(b) for a, b in zip(_chk['GaiaDR4'], tab['GaiaDR4'])), 'MRT read-back failed'
assert np.allclose(np.ma.filled(_chk['Score'], np.nan), np.ma.filled(tab['Score'], np.nan), equal_nan=True, rtol=1e-3, atol=6e-5), 'MRT Score misaligned'
open('results/table_top20.txt', 'w').write(t[['gaia_candidate_id', 'known_system', 'cat_name', 'dist_pc', 'm2_mj', 'period', 'eccentricity',
                                              'p_ohz', 'reliability']].to_string(index=False))
print('tables written')
