"""Write paper/numbers.tex: the numbers derived from our results that the paper quotes, as LaTeX macros computed from
results/. Literature values (e.g. the rates of Sozzetti et al. 2026) and fixed model parameters are typed in the text.
Rerun this after any change to the pipeline."""
import json, numpy as np, pandas as pd, os
R = 'results'
S = json.load(open(f'{R}/summary.json'))
V = json.load(open(f'{R}/validation_summary.json'))
O = json.load(open(f'{R}/occurrence.json'))
samp = pd.read_csv(f'{R}/sample.csv')
hz = pd.read_csv(f'{R}/hz_targets.csv')
det = pd.read_csv(f'{R}/detectability.csv')
sens = pd.read_csv(f'{R}/sensitivity.csv').set_index('variant')
M = {}
def put(k, v, fmt=None):
    assert k.isalpha(), k
    if fmt: v = format(v, fmt)
    M[k] = str(v)
def comma(n): return f'{int(n):,}'.replace(',', '{,}')
_W = {0: 'no', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine'}
def word(n): n = int(n); return _W.get(n, str(n))

# --- sample construction
put('Nentries', comma(S['n_candidate_entries'])); put('Ncand', comma(S['n_candidates_total'])); put('Nrej', S['n_rejected_flagged'])
put('Nastro', comma(S['n_astrometric_with_host_mass'])); put('Nplanet', comma(S['n_planet_p>0.5']))
put('Nohz', S['n_ohz_p>0.5']); put('Nchz', S['n_chz_p>0.5']); put('Nchzsmall', S['n_chz_0p1_p>0.5'])
rb = S['n_ohz_by_reliability']
put('NA', rb.get('A_gold', 0)); put('NB', rb.get('B_strict', 0)); put('NC', rb.get('C_other', 0)); put('ND', rb.get('D_flagged', 0))
put('NAB', rb.get('A_gold', 0) + rb.get('B_strict', 0))
put('Nnew', S['n_ohz_new_systems']); put('Nknownhz', S['n_ohz_p>0.5'] - S['n_ohz_new_systems'])
put('Nhundred', S['n_ohz_within_100pc']); put('Nfifty', S['n_ohz_within_50pc']); put('Ngoldhundred', S['n_ohz_gold_within_100pc'])
put('Nwhole', S['n_ohz_whole_orbit']); put('Nyearalias', S['n_ohz_year_alias']); put('Nscanalias', S['n_ohz_scanlaw_alias'])
put('Nscanaliasall', S['n_all_scanlaw_alias']); put('Netz', S['n_ohz_in_etz']); put('etzPhrase', 'none of the hosts' if S['n_ohz_in_etz'] == 0 else f"{S['n_ohz_in_etz']} of the hosts")
put('Nscanpref', int(samp.scanangle_pref.sum()))
put('NDhz', int((hz.reliability == 'D_flagged').sum()))
put('medEhz', S['median_e_hz'], '.2f')
put('sumPohz', int(round(S['sum_p_ohz_planets']))); put('sdSumPohz', int(round(S['sd_sum_p_ohz_planets']))); put('sumPohzA', f"{S['sum_p_ohz_A']:.0f}"); put('Nnear', S['n_ohz_near_threshold'])
put('Nsupp', S['n_ohz_supp']); put('Nalt', S['n_ohz_alternative']); put('Nevolved', S['n_ohz_evolved']); put('Nnotevolved', S['n_ohz_not_evolved'])
put('Ncapped', S['n_ohz_mmoon_capped']); put('Ncw', S['n_ohz_cw_mars']); put('medEsig', f"{S['median_e_over_sig_hz']:.1f}")
put('pctElowsig', int(round(100 * S['frac_e_lt_2sig_hz']))); put('NlowPdark', S['n_ohz_lum_comp_pref']); put('NCnoval', S['n_ohz_tierC_no_validation'])
put('Nfar', S['n_ohz_dist_gt200']); put('Nagedefault', S['n_ohz_age_default']); put('Nchzsmallb', S['n_chz_0p1_p>0.5'])
put('Ntot', len(samp)); put('NwinGivenHz', S['n_window_given_hz']); put('NwinPeri', S['n_window_peri_above_runaway']);
mdt = S['median_dist_by_tier']; put('medDistC', int(round(mdt['C_other']))); put('medDistAB', int(round(np.median(hz[hz.reliability.isin(['A_gold', 'B_strict'])].dist_pc)))); put('Necfixed', S['n_ohz_ecc_fixed']); put('NEhalf', S['n_ohz_e_gt_0p5'])
put('medSigE', f"{S['median_sig_e_hz']:.2f}"); put('NEls', S['n_ohz_e_lt_ls'])
_nfit = int((~hz.ecc_fixed.astype(bool)).sum()); put('NeFit', _nfit); put('pctElsHz', int(round(100 * S['n_ohz_e_lt_ls'] / _nfit)))
put('NecZero', int((hz.eccentricity == 0).sum())); put('NecNoSig', int((hz.ecc_fixed.astype(bool) & (hz.eccentricity > 0)).sum()))
put('NecZeroAlt', int(((hz.eccentricity == 0) & (hz.sol_type == 'OrbitalAlternative')).sum()))
put('Srunaway', f"{S['S_moon_runaway']:.2f}"); put('NSrunaway', S['n_ohz_S_above_runaway_moon']); put('medAedge', f"{S['median_a_edge_rp']:.0f}")
put('noiseMedE', f"{S['median_sig_e_hz'] * np.sqrt(2 * np.log(2)):.2f}"); put('medMhz', S['median_m2_hz'], '.1f')
put('fracEhigh', int(round(100 * (hz.eccentricity > 0.3).mean())))
# --- stellar parameters
put('pctTeffBad', round(100 * samp.teff_gsp_bad.mean(), 1))
lc = S['lum_calibration']; sg = lambda x, f: format(x, f).replace('-', '$-$')
put('NLumHot', comma(lc['hot']['n'])); put('dLumMedHot', sg(lc['hot']['median'], '+.3f')); put('dLumSigHot', f"{lc['hot']['sigma']:.3f}")
put('NLumCool', comma(lc['cool']['n'])); put('dLumMedCool', sg(lc['cool']['median'], '+.2f')); put('lumErr', f"{S['lum_err_dex']:.3f}")
put('nmc', comma(S['nmc']))
v = samp.dropna(subset=['m2_dpac'])
MJ_MS = 9.547919e-4
put('mtwoRatio', f'{np.median(v.m2_mj * MJ_MS / v.m2_dpac):.3f}'); put('NmtwoCmp', comma(len(v)))
# --- moons
put('Nwindow', S['n_ohz_moon_window']); put('pctWindow', int(round(100 * S['n_ohz_moon_window'] / S['n_ohz_p>0.5'])))
put('Nearthmoon', S['n_ohz_can_keep_earth_mass_moon']); put('Nnotearthmoon', S['n_ohz_p>0.5'] - S['n_ohz_can_keep_earth_mass_moon'])
put('medAcritRp', int(round(hz.amax_moon_pro_rp.median())))
put('NbelowCallisto', int((hz.amax_moon_pro_rp < 26.3).sum()))
# --- Trojans
put('Ntrojan', int((hz.trojan_nbody_frac >= 0.5).sum()))
tr = hz[hz.trojan_nbody_frac >= 0.5]
put('maxEtrojan', f'{tr.eccentricity.max():.2f}');
if 'trojan_lagrange_ok' in hz:
    lg = hz[hz.trojan_lagrange_ok.astype(bool)]; put('NtrojLag', len(lg)); put('maxELag', f'{lg.eccentricity.max():.2f}'); put('NtrojAny', int(hz.trojan_any.astype(bool).sum()))
put('NtrojanAB', int(tr.reliability.isin(['A_gold', 'B_strict']).sum()))
put('NtrojanA', int((tr.reliability == 'A_gold').sum())); put('NtrojanFixed', int(tr.ecc_fixed.sum()))
for lo, hi, name in [(0, .1, 'One'), (.1, .2, 'Two'), (.2, .3, 'Three'), (.3, 1.01, 'Four')]:
    sel = hz[(hz.eccentricity >= lo) & (hz.eccentricity < hi)]
    put(f'trojSurv{name}', f'{sel.trojan_nbody_frac.mean():.2f}'); put(f'trojN{name}', len(sel))
if os.path.exists(f'{R}/nbody_long.csv'):
    L = pd.read_csv(f'{R}/nbody_long.csv'); put('Nlongrun', len(L)); put('Nlongsurv', int((L.trojan_1e5_frac >= 0.5).sum()))
if os.path.exists(f'{R}/nbody_multi.csv'):
    Mu = pd.read_csv(f'{R}/nbody_multi.csv'); put('Nmulti', len(Mu)); put('Nmultisurv', int((Mu.trojan_multi_frac >= 0.5).sum()))
from scipy.stats import spearmanr as _spr
Mo = pd.read_csv(f'{R}/nbody_moons.csv')
Mo['edge'] = np.where(Mo.moon_edge_nbody < 0.6, Mo.moon_edge_nbody + 0.01, Mo.moon_edge_nbody)   # midway to the first lost orbit
Mo['ratio'] = Mo.edge / Mo.moon_edge_rosario
M4 = Mo[Mo.norb == 10000]; M5 = Mo[Mo.norb == 100000]
_msys = M4.groupby('source_id').agg(edge=('edge', 'mean'), ros=('moon_edge_rosario', 'first'), dom=('moon_edge_domingos', 'first'), e=('eccentricity', 'first'))
_msys['ratio'] = _msys.edge / _msys.ros
put('Nmoonsim', len(_msys)); put('Nmoonphase', M4.phase_set.nunique())
put('moonEdgeRatio', f'{_msys.ratio.median():.2f}'); put('moonEdgeRatioLo', f'{_msys.ratio.min():.2f}'); put('moonEdgeRatioHi', f'{_msys.ratio.max():.2f}')
put('moonEdgeRatioDom', f'{(_msys.edge / _msys.dom).median():.2f}')
_byph = M4.groupby('phase_set').ratio.median(); put('moonPhaseLo', f'{_byph.min():.2f}'); put('moonPhaseHi', f'{_byph.max():.2f}')
_rho = [_spr(g.eccentricity, g.ratio)[0] for _, g in M4.groupby('phase_set')]
put('moonRhoLo', sg(min(_rho[1:]), '+.2f')); put('moonRhoHi', sg(max(_rho[1:]), '+.2f')); put('moonRhoFixed', sg(_rho[0], '+.2f')); put('moonRhoMean', sg(_spr(_msys.e, _msys.ratio)[0], '+.2f'))
_l = M5.set_index('source_id').edge / M4[M4.phase_set == 0].set_index('source_id').edge
put('moonLongRatio', f'{_l.median():.2f}'); put('moonLongMin', f'{_l.min():.2f}'); put('NmoonLongShrink', int((_l < 1).sum()))
put('moonPhaseScatter', f'{M4.groupby("source_id").edge.std().median():.3f}')
for tag in ['ecc_rvknown', 'ecc_ls']:
    p = f'{R}/variants/{tag}/hz_targets.csv'
    if os.path.exists(p):
        t = pd.read_csv(p)
        if 'trojan_nbody_frac' in t: put('Ntrojan' + tag.split('_')[1], int((t.trojan_nbody_frac >= 0.5).sum()))
# --- SETI / BL
bl = hz[hz.bl_target.notna()]
put('NBL', len(bl)); put('NBLprimary', int(hz.bl_primary_target.astype(str).str.lower().eq('true').sum())); put('NIsaacson', int((hz.isaacson2017.fillna('') != '').sum()))
put('NBLfifty', int((bl.dist_pc < 50).sum())); put('Nunobservedfifty', int(((hz.dist_pc < 50) & hz.bl_target.isna()).sum()))
put('minEIRP', f'{bl.bl_min_eirp_W.min():.1e}'.replace('e+', r'\times10^{') + '}')
# --- validation
put('Nval', V['n_matched']); put('valdP', f'{100 * V["median_abs_dP_over_P"]:.1f}'); put('valdE', f'{V["median_de"]:+.2f}'.replace('-', '$-$'))
put('valMeanDE', f'{V["mean_de"]:+.2f}'.replace('-', '$-$')); put('valAbsDE', f'{V["median_abs_de"]:.2f}')
put('valNEhigh', V['n_dr4_e_higher']); put('valNTrue', V['n_true_mass']); put('valMassRatio', f'{V["median_mass_ratio_truemass"]:.2f}')
put('valNhz', V['n_hz_matched']); put('valNtwenty', V['n_match_20pct'])
put('valBiasLo', f"{V['median_de_ci95'][0]:+.2f}".replace('-', '$-$')); put('valBiasHi', f"{V['median_de_ci95'][1]:+.2f}".replace('-', '$-$')); put('valSignP', f"{V['sign_test_p']:.2f}")
put('valMassLo', f"{V['mass_ratio_truemass_16_84'][0]:.2f}"); put('valMassHi', f"{V['mass_ratio_truemass_16_84'][1]:.2f}")
# --- detectability
put('medKplanet', int(round(det.K_planet_ms.median())))
put('medThetaA', f'{det.theta_a_mas.median():.0f}'); put('medContrast', f'{det.contrast_quad.median():.0e}'.replace('e-0', r'\times10^{-') + '}')
put('NwithinTwelve', int(det.within_hwo_eclipse_range.sum()))
put('medTrojOff', f'{det.trojan10_offset_mas.median():.2f}'); put('maxTrojOff', f'{det.trojan10_offset_mas.max():.1f}')
put('medThetaMoon', f'{det.theta_moon_max_mas.median():.2f}')
near = hz.loc[det.within_hwo_eclipse_range.values] if len(det) == len(hz) else hz[hz.dist_pc < 12]
import re as _re
put('NearName', ', '.join(_re.sub(r'^([A-Za-z]+)(\d)', r'\1~\2', n) for n in near.known_system.fillna(near.gaia_candidate_id).astype(str)))
put('minK', int(np.floor(det.K_planet_ms.min()))); put('NKlow', int((det.K_planet_ms < 30).sum()))
put('maxG', f'{hz.phot_g_mean_mag.max():.1f}'); put('pctGbright', int(round(100 * (hz.phot_g_mean_mag < 10).mean())))
qm = hz.m2_mj.quantile([0.05, 0.95]); put('mfive', f'{qm.iloc[0]:.1f}'); put('mninetyfive', f'{qm.iloc[1]:.1f}')
import sys as _sys; _sys.path.insert(0, 'scripts'); from hz_limits import seff as _seff; _ns = {'seff': _seff}
_i = _ns['seff']('recent_venus', hz.teff_use); _o = _ns['seff']('early_mars', hz.teff_use)
_x = (np.log(_i) - np.log(hz.S_avg)) / (np.log(_i) - np.log(_o))      # 0 = inner edge, 1 = outer edge (log S)
put('NouterHZ', int((_x > 0.6).sum())); put('Ncool', int((hz.teff_use < 4500).sum()))
put('medMC', f"{hz[hz.reliability == 'C_other'].m2_mj.median():.1f}"); put('medMAB', f"{hz[hz.reliability.isin(['A_gold', 'B_strict'])].m2_mj.median():.1f}")
put('NetzExp', f"{len(hz) * np.sin(np.radians(0.264)):.1f}")
put('maxThetaMoon', f'{det.theta_moon_max_mas.max():.1f}')
# --- occurrence
pc = lambda x: f'{100 * x:.1f}'; pcc = lambda x: f'{100 * x:.2f}'
put('Nparent', comma(O['n_parent'])); put('NdetParent', O['n_det_in_parent']); put('NdetAB', O['n_det_AB'])
put('NdetEvol', O['n_det_evolved']); put('NdetC', O['n_det_tierC'])
put('medTeffParent', int(round(O['median_parent_teff'], -1))); put('medMParent', f"{O['median_parent_m1']:.2f}"); put('medTeffDet', int(round(O['median_det_teff'], -1)))
put('meanCompl', f"{O['mean_C']:.2f}"); put('rhoMed', f"{O['rho_median']:.2f}"); put('NrhoCal', O['n_rho_calibration'])
rb_ = O['rho_median_by_period']; put('rhoShort', f"{list(rb_.values())[0]:.1f}"); put('rhoLong', f"{list(rb_.values())[-1]:.1f}")
put('thrSig', f"{O['threshold']:.0f}")
put('etaRaw', pcc(O['eta_raw']))
put('NrvPred', O['n_rv_pred']); put('NrvRec', O['n_rv_recovered']); put('NrvRecPl', O['n_rv_recovered_as_planet']); put('NrvRecCat', O['n_rv_in_catalogue'])
put('effRecov', int(round(100 * O['eff'])))
put('etaCorr', pcc(O['eta'])); put('etaPlo', pcc(O['eta_p16'])); put('etaPhi', pcc(O['eta_p84'])); put('etaAB', pcc(O['eta_AB']))
put('etaSysLo', pcc(O['eta_syst_lo'])); put('etaSysHi', pcc(O['eta_syst_hi']))
put('etaRhoMed', pcc(O['eta_rho_median'])); put('etaThrSeven', pcc(O['eta_thr7'])); put('ComplThrSeven', f"{O['mean_C_thr7']:.2f}")
put('etaSlopeZero', pcc(O['eta_slope']['0.0'])); put('etaSlopeOne', pcc(O['eta_slope']['-1.0']))
put('etaBinned', pcc(O['eta_binned_sum'])); put('etaBinnedErr', pcc(O['eta_binned_sum_err']))
for k_, nm_ in [('1-3', 'One'), ('3-6', 'Two'), ('6-13', 'Three')]:
    b_ = O['eta_by_mass'][k_]
    put('Compl' + nm_, f"{b_['mean_C']:.2f}"); put('Ndet' + nm_, b_['n_det']); put('etaM' + nm_, pcc(b_['eta'])); put('etaM' + nm_ + 'Err', pcc(b_['eta_err']))
e3 = O['eta_3_13']; put('etaHeavy', pcc(e3['eta'])); put('etaHeavyLo', pcc(e3['p16'])); put('etaHeavyHi', pcc(e3['p84'])); put('NdetHeavy', e3['n_det'])
for t_ in ['K', 'G', 'F']:
    x_ = O['eta_by_type'][t_]
    put('Npar' + t_, comma(x_['n_parent'])); put('Ndet' + t_, x_['n_det']); put('Nexp' + t_, f"{x_['n_expected_const_eta']:.0f}")
    put('eta' + t_, pcc(x_['eta'])); put('eta' + t_ + 'Err', pcc(x_['eta_err'])); put('Compl' + t_, f"{x_['mean_C']:.2f}")
pk = O['eta_by_type']['K']['p_le_obs']; put('pK', f'{pk:.0e}'.replace('e-0', r'\times10^{-').replace('e-', r'\times10^{-') + '}')
ep = O['eff_by_period']; put('effShortN', ep['lt800']['n']); put('effShortK', ep['lt800']['k']); put('effLongN', ep['ge800']['n']); put('effLongK', ep['ge800']['k'])
sb = O['sozzetti_box']; put('sozC', f"{sb['mean_C']:.2f}"); put('sozN', sb['n_det']); put('sozEta', pcc(sb['eta_raw'])); put('sozEtaEff', pcc(sb['eta_with_eff']))
put('sozPerStar', pcc(sb['sozzetti_per_star']))
put('etaCumming', pcc(O['eta_cumming08'])); put('etaCummingHeavy', pcc(O['eta_cumming08_3_13']))
# --- sensitivity
put('NohzPoor', sens.loc['poorly_constrained', 'n_ohz']); put('NohzSeedTwo', sens.loc['seed2', 'n_ohz'])
put('NwinAlbLo', sens.loc['albedo_0.1', 'n_window']); put('NwinAlbHi', sens.loc['albedo_0.5', 'n_window'])
put('NwinEmHi', sens.loc['moone_0.01', 'n_window']); put('NwinKqLo', sens.loc['moonk2q_low', 'n_window']); put('NwinKqHi', sens.loc['moonk2q_high', 'n_window'])
put('NwinFrgLo', sens.loc['frg_270', 'n_window']); put('NwinFrgHi', sens.loc['frg_320', 'n_window']); put('NohzLS', sens.loc['ecc_ls', 'n_ohz'])
put('NwholeLS', sens.loc['ecc_ls', 'n_whole']); put('medELS', f"{sens.loc['ecc_ls', 'med_e']:.2f}")
put('NwinDom', sens.loc['acrit_domingos', 'n_window']); put('NohzPemp', sens.loc['period_empirical', 'n_ohz']); put('NohzExtTwo', sens.loc['ext_x2', 'n_ohz']); put('NohzEvol', sens.loc['no_evolved', 'n_ohz'])
put('NohzLumUp', sens.loc['lum_up', 'n_ohz']); put('NohzLumDown', sens.loc['lum_down', 'n_ohz'])
fl = pd.read_csv('results/variants/lum_flame/hz_targets.csv'); gain = samp[samp.source_id.isin(set(fl.source_id) - set(hz.source_id))]
put('NFlameBadT', int(gain.teff_gsp_bad.sum())); put('NFlameNew', len(gain))
put('NFlameGain', int(sens.loc['lum_flame', 'n_ohz'] - sens.loc['baseline', 'n_ohz']))
put('valBias', f'{V["median_de"]:.2f}')
_d = V['median_de']; put('pctSbias', f"{100 * ((1 - 0.5 ** 2) ** -0.5 / (1 - (0.5 - _d) ** 2) ** -0.5 - 1):.0f}")
_d = V['mean_de']; put('pctSbiasMean', f"{100 * ((1 - 0.5 ** 2) ** -0.5 / (1 - (0.5 - _d) ** 2) ** -0.5 - 1):.0f}")
ol = {o_['pl_name']: o_ for o_ in V.get('mass_ratio_outliers', [])}
if 'ups And d' in ol: put('upsAndRatio', f"{ol['ups And d']['ratio']:.2f}")
put('valNout', len(ol))
# --- top target
t = hz.iloc[0]; dd = det.set_index('source_id').loc[t.source_id]
put('TopName', t.gaia_candidate_id); put('TopDist', f'{t.dist_pc:.1f}'); put('TopMone', f'{t.m1_use:.2f}'); put('TopTeff', f'{t.teff_use:.0f}')
put('TopMtwo', f'{t.m2_mj:.1f}'); put('TopMtwoLo', f'{t.m2_mj - t.m2_mj_lo:.1f}'); put('TopMtwoHi', f'{t.m2_mj_hi - t.m2_mj:.1f}')
put('TopP', f'{t.period:.0f}'); put('TopE', f'{t.eccentricity:.2f}'); put('TopA', f'{t.a_au:.2f}'); put('TopS', f'{t.S_avg:.2f}')
put('TopPohz', f'{t.p_ohz:.2f}'); put('TopPchz', f'{t.p_chz:.2f}'); put('TopAcrit', f'{t.amax_moon_pro_rp:.0f}')
put('TopTheta', f'{dd.theta_a_mas:.0f}'); put('TopThetaApo', f'{dd.theta_apo_mas:.0f}'); put('TopK', f'{dd.K_planet_ms:.0f}')
vk = pd.read_csv(f'{R}/validation_known.csv').set_index('source_id')
if t.source_id in vk.index: put('TopLitMass', f"{vk.loc[t.source_id, 'pl_bmassj']:.1f}"); put('TopLitName', vk.loc[t.source_id, 'pl_name'].replace(' ', '~', 1))
ab = hz[hz.reliability.isin(['A_gold', 'B_strict'])]; abn = ab[ab.known_system.isna()]
put('NABnew', len(abn)); put('NABnewHundred', int((abn.dist_pc < 100).sum()))
tn = abn.iloc[0]; put('TopNewName', tn.gaia_candidate_id); put('TopNewDist', f'{tn.dist_pc:.1f}'); put('TopNewM', f'{tn.m2_mj:.1f}')
put('TopNewRank', int(list(ab.source_id).index(tn.source_id) + 1))
put('TopKnown', _re.sub(r'^([A-Za-z]+)(\d)', r'\1~\2', t.known_system) if isinstance(t.known_system, str) else t.gaia_candidate_id)

# --- DPAC probabilities and related quantities: DPAC probabilities, significance, long periods, seeds, Trojan prior, period slices, validation
px = S['n_ohz_pexo']; put('NpexoHi', px['ge05']); put('NpexoLo', px['lt05']); put('NpexoNone', px['none']); put('NpexoHiAB', px['ge05_AB'])
put('NmupLow', S['n_ohz_m2upper_lt30']); put('NmupHigh', S['n_ohz_m2upper_gt80']); put('NmupKnown', S['n_ohz_m2upper_known'])
put('NpdarkLow', S['n_ohz_pdark_lt0p1'])
put('NsigLow', S['n_ohz_sig_lt5']); put('NsigVeryLow', S['n_ohz_sig_lt3']); put('NsigLowAlt', S['n_ohz_sig_lt5_alt'])
put('NlongP', S['n_ohz_P_gt1400']); put('NlongPnew', S['n_ohz_P_gt1400_new']); put('NshortP', S['n_ohz_p>0.5'] - S['n_ohz_P_gt1400'])
put('NlongPAB', int(((hz.period > 1400) & hz.reliability.isin(['A_gold', 'B_strict'])).sum()))
put('maxTeffA', int(np.ceil(S['max_teff_tierA'] / 10) * 10)); mtt = S['median_teff_by_tier']
put('medTeffA', int(round(mtt['A_gold'], -1))); put('medTeffB', int(round(mtt['B_strict'], -1))); put('medTeffC', int(round(mtt['C_other'], -1)))
put('NfarOrbital', S['n_ohz_dist_gt200_orbital'])
put('NorbOhz', int((hz.sol_type == 'Orbital').sum()))
sdj = json.load(open(f'{R}/seeds.json')); put('NseedMin', sdj['min']); put('NseedMax', sdj['max']); put('NseedSd', f"{sdj['sd']:.0f}"); put('NseedMean', f"{np.mean(list(sdj['n_ohz_by_seed'].values())):.0f}")
put('Nseeds', len(sdj['n_ohz_by_seed'])); put('NseedChange', sdj['n_changing'])
put('NohzLumUpS', sens.loc['lum_up_s', 'n_ohz']); put('NohzLumDownS', sens.loc['lum_down_s', 'n_ohz'])
tp = json.load(open(f'{R}/trojan_prior.json')); put('NtrojanPrior', f"{tp['bowler']['expected']:.0f}"); put('NtrojanPriorSd', f"{tp['bowler']['sd']:.0f}")
put('NtrojanFlat', f"{tp['flat']['expected']:.0f}"); put('medEpost', f"{tp['bowler']['median_posterior_mean_e']:.2f}")
for k_, nm_ in zip(tp['by_mu_e_lt_0p2'], ['One', 'Two', 'Three', 'Four']):
    put('trojMuN' + nm_, tp['by_mu_e_lt_0p2'][k_]['n']); put('trojMuF' + nm_, f"{tp['by_mu_e_lt_0p2'][k_]['mean_f']:.2f}")
put('trojMuCorr', sg(tp['corr_mu_f_e_lt_0p2'], '.2f'))
ps_ = O['period_slices']
for k_, nm_ in zip(ps_, ['One', 'Two', 'Three']):
    put('sliceObs' + nm_, ps_[k_]['n_det']); put('sliceExp' + nm_, f"{ps_[k_]['n_expected_const_eta']:.0f}")
    put('sliceCum' + nm_, f"{ps_[k_]['n_expected_cumming']:.0f}")
put('medPdet', int(round(O['median_period_det'])))
gl = O['gamma_long']; put('gamLong', f"{100 * gl['gamma']:.1f}"); put('gamLongLo', f"{100 * gl['p16']:.1f}"); put('gamLongHi', f"{100 * gl['p84']:.1f}")
put('gamCum', f"{100 * gl['gamma_cumming']:.1f}"); put('NstarsLong', comma(gl['n_stars_reaching']))
put('gamCumMass', f"{100 * gl['gamma_cumming_mass_scaled']:.1f}"); put('mEffLong', f"{gl['m1_eff']:.1f}"); put('teffEffLong', int(round(gl['teff_eff'], -2)))
put('pctWeightF', int(round(100 * gl['frac_weight_teff_gt6000'])))
for _k, _n in [('gamma_long_AB', 'gamLongAB'), ('gamma_800_1400', 'gamShortP'), ('gamma_1400_2000', 'gamLongP'), ('gamma_long_rho_rescaled', 'gamRho')]:
    put(_n, f"{100 * O[_k]['gamma']:.1f}"); put(_n + 'Lo', f"{100 * O[_k]['p16']:.1f}"); put(_n + 'Hi', f"{100 * O[_k]['p84']:.1f}"); put(_n + 'N', O[_k]['n_det'])
put('NdetRaw', O['n_det_before_cuts']); put('NdetExclRvc', O['n_det_excl_rvc']); put('NdetExclModel', O['n_det_excl_outside_model_hz'])
put('NdetExclRvcW', word(O['n_det_excl_rvc'])); put('NdetExclModelW', word(O['n_det_excl_outside_model_hz']))
put('nssErrRatio', f"{O['nss_err_ratio']:.2f}")
fg = O['eta_FG']; put('etaFG', pcc(fg['eta'])); put('etaFGlo', pcc(fg['p16'])); put('etaFGhi', pcc(fg['p84'])); put('NdetFG', fg['n_det'])
et = O['eff_by_teff']; put('effCoolN', et['lt5300']['n']); put('effCoolK', et['lt5300']['k']); put('effHotN', et['ge5300']['n']); put('effHotK', et['ge5300']['k'])
pb = O['eta_by_type']['K']['p_binom_le_obs']; put('pKbinom', f'{pb:.0e}'.replace('e-', r'\times10^{-') + '}')
put('NdetGevol', O['n_det_G_evolved'])
for k_, nm_ in [('1-3', 'One'), ('3-6', 'Two'), ('6-13', 'Three')]:
    b_ = O['eta_by_mass'][k_]; put('etaM' + nm_ + 'Lo', pcc(b_['p16'])); put('etaM' + nm_ + 'Hi', pcc(b_['p84']))
eo = O['eta_orbital_only']; put('etaOrb', pcc(eo['eta'])); put('NdetOrb', eo['n_det']); put('effOrb', int(round(100 * eo['eff'])))
put('etaShortP', pcc(O['eta_P_le_1400']['eta'])); put('etaABeffAB', pcc(O['eta_AB_effAB']))
put('etaAllLo', pcc(O['eta_all_lo'])); put('etaAllHi', pcc(O['eta_all_hi']))
put('pctWinDet', int(round(100 * O['frac_window_det'])))
put('oneInWin', int(round(1 / (O['eta'] * O['frac_window_det']), -1)))
put('oneInWinFG', int(round(1 / (O['eta_FG']['eta'] * O['frac_window_det']), -1)))
put('sozNorb', sb['n_det_orbital']); put('sozTheirN', sb['sozzetti_n_det']); put('sozTheirRef', comma(sb['sozzetti_n_ref'])); put('sozTheirC', f"{sb['sozzetti_C']:.2f}")
put('sozNpar', comma(sb['n_parent']))
uc = V['unconditional']; put('valNall', uc['n']); put('valNallTen', uc['n_within10']); put('valdPall', f"{100 * uc['median_abs_dP_all']:.1f}")
bl_ = list(uc['bins'].values())
put('valShortN', bl_[0]['n']); put('valShortK', bl_[0]['n_within10']); put('valMidN', bl_[1]['n']); put('valMidK', bl_[1]['n_within10'])
put('valBelowN', bl_[0]['n'] + bl_[1]['n']); put('valBelowK', bl_[0]['n_within10'] + bl_[1]['n_within10'])
put('valLongN', bl_[2]['n']); put('valLongK', bl_[2]['n_within10']); put('valLongLonger', bl_[2]['n_lit_longer']); put('valLongDisagree', bl_[2]['n'] - bl_[2]['n_within10'])
put('valNhzUnmatched', len(uc['hz_known_unmatched_any_mass']))
put('valHzUnmatchedNames', ', '.join(sorted((_re.sub(r'^HD(\d)', r'HD~\1', n_) for n_ in uc['hz_known_unmatched_any_mass']), key=lambda x: (_re.sub(r'[\d~ ]', '', x), int(_re.sub(r'\D', '', x) or 0)))))
put('valNgaia', V['n_truemass_uses_gaia']); put('valSignPone', f"{V['sign_test_p_onesided']:.2f}"); put('valWilcoxP', f"{V['wilcoxon_p']:.2f}")
put('NohzPexoHi', px['ge05'])

put('TopNewSig', f'{tn.significance:.1f}')
put('minEIRPname', _re.sub(r'^([A-Za-z]+)(\d)', r'\1~\2', str(bl.loc[bl.bl_min_eirp_W.idxmin()].known_system or bl.loc[bl.bl_min_eirp_W.idxmin()].gaia_candidate_id)))
put('minEIRPtier', {'A_gold': 'A', 'B_strict': 'B', 'C_other': 'C', 'D_flagged': 'D'}[bl.loc[bl.bl_min_eirp_W.idxmin()].reliability])
put('NmoonEhigh', int((_msys.e > 0.5).sum()))
tmax = samp.teff_color.max(); put('NtcolSat', int((np.isclose(hz.teff_use, tmax)).sum())); put('tcolMax', int(round(tmax, -1)))
put('NteffHot', int((hz.teff_use > 7200).sum())); put('teffHotPhrase', 'no HZ host is' if (hz.teff_use > 7200).sum() == 0 else f'{int((hz.teff_use > 7200).sum())} HZ hosts are')
put('rhoMid', f"{list(rb_.values())[1]:.1f}")
os.makedirs('paper', exist_ok=True)
# --- orbit-element correlations and extinction
put('NcorrUsed', int(hz.corr_used.sum())); put('NohzNoCorr', sens.loc['no_corr', 'n_ohz']); put('NohzNoExt', sens.loc['no_extinction', 'n_ohz'])
CC = json.load(open(f'{R}/corr_check.json'))
put('corrOmTp', f"{CC['orbital_median_abs_corr_omega_tP_lowe']:.3f}")
put('altNtested', CC['alt_n_tested']); put('altNwithinOne', CC['alt_n_within_1e-6']); put('altNwithinTwo', CC['alt_n_within_2e-5'])
put('altNefixed', CC['alt_n_tested'] - CC['alt_n_efit']); assert CC['alt_failures_all_efixed'] and CC['alt_n_efit_within_2e-5'] == CC['alt_n_efit']
put('altRhoMin', f"{min(CC['alt_pos9_pearson_vs_orbital_e'] + CC['alt_pos10_pearson_vs_orbital_P']):.2f}")   # e at 9, P at 10
import importlib.util as _ilu, sys as _sys
_ocx = pd.concat([pd.read_csv('data/orbits_corr.csv'), pd.read_csv('data/orbits_corr_supp.csv')], ignore_index=True)
_ocx = _ocx.drop_duplicates(['source_id', 'solution_type']).set_index(['source_id', 'solution_type']).correlations
_CI = {'Orbital': (12, [2, 5, 9, 10]), 'OrbitalPoorlyConstrained': (12, [2, 5, 9, 10]), 'OrbitalAlternative': (17, [2, 12, 9, 10])}
def _blk(vec, kind):   # same parsing as analysis.py corr_block, without the positive-definite repair
    n, idx = _CI[kind]
    c = np.array([float(x) if x.strip() not in ('', 'null', 'nan', 'None') else np.nan for x in str(vec).strip('()[]{}').split(',')])
    if len(c) != n * (n - 1) // 2: return None
    M = np.eye(n); k = 0
    for j in range(n):
        for i in range(j): M[i, j] = M[j, i] = c[k]; k += 1
    return M[np.ix_(idx, idx)]
_pairs = {}; _names = ['varpi', 'a_0', 'e', 'P']
for sid, st in zip(hz.source_id, hz.sol_type):
    if (sid, st) in _ocx.index and st in _CI:
        B = _blk(_ocx.loc[(sid, st)], st)
        if B is None: continue
        for i in range(4):
            for j in range(i + 1, 4): _pairs.setdefault((i, j), []).append(abs(B[i, j]))
_allc = np.concatenate([np.array(v) for v in _pairs.values()]); _allc = _allc[np.isfinite(_allc)]
put('medAbsCorr', f'{np.median(_allc):.2f}')
_pm = {k: np.nanmedian(v) for k, v in _pairs.items()}; _k = max(_pm, key=_pm.get)
_nmz = [n.replace('varpi', '\\varpi') for n in _names]; put('maxCorrPair', f"${_nmz[_k[0]]}$ and ${_nmz[_k[1]]}$"); put('maxCorrVal', f'{_pm[_k]:.2f}')
_ev = pd.read_csv('data/extinction_vergely.csv'); _ev = _ev[_ev.source_id.isin(hz.source_id)]
put('pctInCube', f'{100 * _ev.los_inside_cube.mean():.0f}')
put('medAzero', f'{hz.a0_vergely.median():.3f}'); put('pNineAzero', f'{hz.a0_vergely.quantile(0.9):.2f}'); put('maxAzero', f'{hz.a0_vergely.max():.2f}')
put('medAzeroFar', f"{hz[hz.dist_pc > 200].a0_vergely.median():.2f}")
put('medAG', f'{hz.ag_vergely.median():.3f}')
gx = pd.read_csv('data/extinction.csv'); gx = gx[gx.source_id.isin(hz.source_id)]
put('medAgGsp', f'{gx.ag.median():.2f}')
_ne = pd.read_csv(f'{R}/variants/no_extinction/hz_targets.csv')[['source_id', 'lum_use']].rename(columns={'lum_use': 'L_ne'})
_bl = hz[['source_id', 'lum_use']].merge(_ne, on='source_id')                 # planets in the HZ sample with and without the correction
put('medDlogLext', f'{np.median(np.log10(_bl.lum_use / _bl.L_ne)):.3f}')   # median change of L from the extinction correction
_only = hz[~hz.source_id.isin(_ne.source_id)]; put('NextOnly', len(_only)); put('maxAGhz', f'{hz.ag_vergely.max():.2f}')
put('pctExtOnlyC', int(round(100 * (_only.reliability == 'C_other').mean())))
# --- RV-constrained DR4 solutions, archival HARPS RVs, HARPS-N verification (Sozzetti et al. 2026), wide companions
import re as _re
from scipy.stats import binom as _binom
def _numkey(x): return (_re.sub(r'[\d~ ]', '', x), int(_re.sub(r'\D', '', x) or 0))   # HD~23079 before HD~221420
def _nm(x): return _re.sub(r'^(HD|GJ|HIP)\s*', r'\1~', str(x))
def _list(xs): return ', '.join(sorted(xs, key=_numkey))
rvc = pd.read_csv(f'{R}/rv_constrained.csv')
put('NrvcHZ', len(rvc)); put('NrvcStay', int(rvc.in_ohz_rvc.sum())); put('NrvcLeave', int((~rvc.in_ohz_rvc).sum())); put('NrvcLeaveW', word((~rvc.in_ohz_rvc).sum()))
put('rvcLeaveNames', _list(rvc[~rvc.in_ohz_rvc].source_name.str.replace(' ', '~')))
put('rvcMedRatio', f'{np.median(rvc.m2_mj / rvc.m2_rvc):.2f}')
_lv = rvc[~rvc.in_ohz_rvc]; _rr = _lv.P_rvc / _lv.period; put('rvcLeaveRmin', f'{_rr.min():.1f}'); put('rvcLeaveRmax', f'{_rr.max():.1f}')
put('rvcLeavePmin', comma(round(_lv.P_rvc.min()))); put('rvcLeavePmax', comma(round(_lv.P_rvc.max())))
_mx = _lv.loc[_lv.m2_rvc.idxmax()]; put('rvcMaxName', _nm(_mx.source_name)); put('rvcMaxMass', f'{_mx.m2_rvc:.0f}')
_st = rvc[rvc.in_ohz_rvc]; _de = _st.eccentricity - _st.e_rvc
put('rvcDeMed', f'{_de.median():+.2f}'.replace('+', '+')); put('rvcDeN', int((_de > 0).sum())); put('rvcDeTot', len(_st))
put('rvcDeP', f'{2 * _binom.sf(int((_de > 0).sum()) - 1, len(_st), 0.5):.2f}')
put('pctSbiasRvc', int(round(100 * (1 / np.sqrt(1 - 0.5 ** 2) / (1 / np.sqrt(1 - (0.5 - _de.median()) ** 2)) - 1))))
ar = pd.read_csv(f'{R}/archival_rv.csv'); art = ar[ar.verdict != 'too few RVs']
put('NarchHZ', len(art)); put('NarchCons', int((ar.verdict == 'consistent').sum())); put('NarchIncons', int((ar.verdict == 'inconsistent').sum()))
put('NarchUnc', int((ar.verdict == 'unconstrained').sum())); put('NarchMulti', int((ar.verdict == 'multi-planet').sum()))
put('NarchTestable', int(ar.verdict.isin(['consistent', 'inconsistent']).sum()))
put('NarchNew', int(art.known_system.isna().sum())); put('NarchAll', len(ar)); assert int(art.known_system.isna().sum()) == 0   # text: archive tests no new candidate
_few = ar[ar.verdict == 'too few RVs']; put('NarchFew', len(_few))
put('archFewNames', _list(_nm(x) for x in _few.rvbank_name)); put('archFewNRV', ', '.join(str(int(v)) for v in _few.n_rv))
put('archFewNew', int(_few.known_system.isna().sum()))
put('archMinRV', int(art.n_rv.min())); put('archMedRV', int(art.n_rv.median())); put('archMedSpan', f'{art.span_d.median() / 365.25:.0f}')
for _v, _m in [('consistent', 'archConsNames'), ('inconsistent', 'archInconsNames'), ('multi-planet', 'archMultiNames'), ('unconstrained', 'archUncNames')]:
    put(_m, _list(_nm(x) for x in ar[ar.verdict == _v].known_system))
put('archFreePhaseAll', 'all' if bool(art.signal_at_P.all()) else str(int(art.signal_at_P.sum())))
hn = pd.read_csv('data/harpsn_sozzetti2026.csv'); hv = hn[hn.harpsn_status == 'Validated']
put('NhnObs', len(hn)); put('NhnCand', int(hn.source_id.isin(pd.read_csv('data/candidates.csv').source_id).sum()))
put('NhnVal', len(hv)); put('NhnValSample', int(hv.source_id.isin(samp.source_id).sum()))
put('hnValSamplePhrase', 'all of which are' if hv.source_id.isin(samp.source_id).all() else f'{int(hv.source_id.isin(samp.source_id).sum())} of which are')
hvz = hz[hz.source_id.isin(hv.source_id)].sort_values('gaia_candidate_id')
put('NhnHZ', len(hvz)); put('NhnHZW', word(len(hvz)).capitalize()); put('hnNames', ', '.join(hvz.gaia_candidate_id.str.replace('Gaia-ASOI-', '')))
put('NhnHZab', int(hvz.reliability.isin(['A_gold', 'B_strict']).sum()))
put('hnHZabPhrase', 'all in tiers A or B' if hvz.reliability.isin(['A_gold', 'B_strict']).all() else f"{int(hvz.reliability.isin(['A_gold', 'B_strict']).sum())} in tiers A or B")
_hzo = hn[hn.source_id.isin(hz.source_id)]; put('NhnHZnonval', int((_hzo.harpsn_status != 'Validated').sum()))
_hv2 = hvz[hvz.p_planet < 0.7]
put('hnLowPpl', ', '.join(f"Gaia-ASOI-{x.gaia_candidate_id[-5:]} ($p_{{\\rm planet}}={x.p_planet:.2f}$)" for x in _hv2.itertuples()) or 'none')
wc = pd.read_csv(f'{R}/wide_companions.csv')
wc = wc.merge(hz[['source_id', 'semi_major_axis', 'period']].rename(columns={'source_id': 'host_id'}), on='host_id', how='left')
put('NruweNull', int(hz.ruwe.isna().sum())); put('NwideHosts', wc.host_id.nunique()); put('NwideClose', int(wc[wc.s_au < 1000].host_id.nunique()))
put('NwideTwoAs', int(wc[wc.sep_arcsec < 2].host_id.nunique())); put('NwideTwoAsW', word(wc[wc.sep_arcsec < 2].host_id.nunique()))
put('wideMinAU', f'{wc.s_au.min():.0f}'); put('NwideHostsAB', wc[wc.reliability.isin(['A_gold', 'B_strict'])].host_id.nunique())
_acc = wc[wc.acc_disp_mas_1msun > wc.semi_major_axis]
put('NaccFlag', _acc.host_id.nunique()); put('NaccFlagW', word(_acc.host_id.nunique()))
put('accFlagNames', ', '.join(sorted(_acc.gaia_candidate_id.str.replace('Gaia-ASOI-', '').unique())))
_accl = _acc[_acc.period > 1400]; put('accLongNames', ', '.join('Gaia-ASOI-' + x for x in sorted(_accl.gaia_candidate_id.str.replace('Gaia-ASOI-', '').unique())))
put('NaccLongW', word(_accl.host_id.nunique()))
put('accMaxSep', f'{_acc.s_au.max():.0f}')
_det = pd.read_csv(f'{R}/occurrence_detections.csv'); _dl = _det[(_det.period >= 800) & (_det.period <= 2000)]
assert len(_dl) == O['gamma_long']['n_det']
_k = int(_dl.source_id.isin(_acc.host_id).sum()); put('NaccInGamma', _k); put('NaccInGammaW', word(_k))
put('gamNoAcc', f"{100 * O['gamma_long']['gamma'] * (len(_dl) - _k) / len(_dl):.1f}")   # Gamma is proportional to the count
_w = wc[wc.gaia_candidate_id == 'Gaia-ASOI-00160']
if len(_w):
    _w = _w.iloc[0]
    put('wideOneSixtyDv', f'{_w.dvtan_kms:.1f}')
    put('wideOneSixtySep', f'{_w.sep_arcsec:.0f}'); put('wideOneSixtyAU', comma(round(_w.s_au)))
    put('wideOneSixtyPlxHost', f'{_w.h_plx:.1f}'); put('wideOneSixtyPlxComp', f'{_w.parallax:.1f}')
    _gs = pd.read_csv('data/gsource.csv').set_index('source_id')
    _rvh = float(_gs.loc[_w.host_id, 'radial_velocity']); put('wideOneSixtyRVhost', f'{_rvh:.1f}'); put('wideOneSixtyRVcomp', f'{_w.radial_velocity:.1f}')
    # SB9 systemic velocities of tau1 Hya (Pourbaix et al. 2004, Seq 2549): 10.85 km/s (1991A&A...248..485D), 10.48 km/s (2012MNRAS.422...14H)
    _v0 = np.mean([10.85, 10.48]); put('wideOneSixtyDvThree', f'{np.hypot(_w.dvtan_kms, _rvh - _v0):.1f}')
# --- further quantities: expected planet number, Teff, tiers, occurrence variants, RV plan, epoch refit, aliases, wide pairs
put('sumPexo', f"{S['sum_pexo_hz']:.0f}"); put('NpexoHz', S['n_pexo_hz'])
put('NmupHighAB', S['n_ohz_m2upper_gt80_AB']); put('NmupKnownAB', S['n_ohz_m2upper_known_AB'])
put('NteffHotGsp', S['n_ohz_gsp_gt7200']); put('maxTeffHz', int(round(S['max_teff_hz'], -1))); put('bprpBlue', f"{S['bprp0_bluest_bin']:.2f}")
put('NpdOnly', S['n_ohz_tierB_pdark_only']); put('NpdOnlyHot', S['n_ohz_tierB_pdark_only_hot']); put('NBpdLow', S['n_ohz_tierB_pdark_lt05'])
put('NlongPABw', S['n_ohz_P_gt1400_AB'])
put('sumPohzAll', f"{S['sum_p_ohz_planets']:.0f}")
gs = O['gamma_long_slope']
put('gamFlat', f"{100 * gs['0.0']['gamma']:.1f}"); put('gamSteep', f"{100 * gs['-1.0']['gamma']:.1f}")
gnk = O['gamma_long_noknown']; put('gamNoKnown', f"{100 * gnk['gamma']:.1f}"); put('gamNoKnownLo', f"{100 * gnk['p16']:.1f}"); put('gamNoKnownHi', f"{100 * gnk['p84']:.1f}")
put('NgamKnown', O['gamma_long_known']); put('NgamNoKnown', gnk['n_det'])
put('etaCumRatio', f"{O['eta_cumming08'] / O['eta']:.1f}")
# Trojan prior range
put('trojRangeLo', f"{tp['range_lo']:.0f}"); put('trojRangeHi', f"{tp['range_hi']:.0f}")
put('trojSdLo', f"{tp['range_sd_only'][0]:.0f}"); put('trojSdHi', f"{tp['range_sd_only'][1]:.0f}"); put('trojSdNarrow', f"{tp['expected_sd0p1']:.0f}")
put('trojMeanLo', f"{tp['range_mean_only'][0]:.0f}"); put('trojMeanHi', f"{tp['range_mean_only'][1]:.0f}")
put('trojPlowLight', f"{tp['prior_p_e_lt_0p15']['0.38_0.2']:.2f}"); put('trojPlowHeavy', f"{tp['prior_p_e_lt_0p15']['0.47_0.2']:.2f}")
# acceleration solutions among the HZ hosts
_acc2 = pd.concat([pd.read_csv('data/accel.csv'), pd.read_csv('data/accel_supp.csv')])
put('NaccSol', int(hz.source_id.isin(_acc2.source_id).sum())); put('NaccSolAB', int(hz[hz.reliability.isin(['A_gold', 'B_strict'])].source_id.isin(_acc2.source_id).sum()))
# HARPS-N RV counts of the validated HZ planets
put('hnRVmin', int(hn[hn.source_id.isin(hvz.source_id)].n_rv.min())); put('hnRVmax', int(hn[hn.source_id.isin(hvz.source_id)].n_rv.max()))
# RV plan and RVS luminous-companion test
RP = json.load(open(f'{R}/rv_plan.json'))
put('NrvNewAB', RP['n_new_AB']); put('NrvEasy', RP['n_new_AB_G12_K30']); put('medKnewAB', int(round(RP['median_K_new_AB'])))
put('NrvPhase', RP['n_new_AB_phase_unc_lt_P10'])
put('NrvsExclNom', RP['n_hz_star_excluded_nominal']); put('injFalseExcl', int(round(100 * RP['inj_mean_false_excl']))); put('injNgt', RP['inj_n_gt5pct'])
put('medKeightyExcl', f"{RP['median_K80_excluded_kms']:.1f}"); put('NrvsVarExcl', word(RP['n_hz_variable_and_excluded']))
put('rvsVarExclNames', ', '.join(x.replace('Gaia-ASOI-', '') for x in RP['variable_and_excluded']))
put('NrvsBlend', word(RP['n_hz_blend'])); put('NrvsHz', RP['n_hz_rvs']); put('NrvsExcl', RP['n_hz_star_excluded']); put('NrvsExclNew', RP['n_hz_star_excluded_new']); put('NrvsNew', RP['n_hz_rvs_new'])
bt = RP['by_tier']
for t_, n_ in [('A_gold', 'A'), ('B_strict', 'B'), ('C_other', 'C'), ('D_flagged', 'D')]:
    put('NrvsExcl' + n_, bt[t_]['excluded']); put('NrvsN' + n_, bt[t_]['n']); put('NrvsVar' + n_, bt[t_]['variable'])
    put('pctRvsExcl' + n_, int(round(100 * bt[t_]['excluded'] / bt[t_]['n'])))
put('NrvsVar', RP['n_hz_rv_variable']); put('NrvsVarNewAB', RP['n_hz_rv_variable_new_AB'])
put('NrvsKnown', RP['n_known_validated_rvs']); put('NrvsKnownOK', RP['n_known_validated_not_excluded'])
put('NrvsCtl', RP['n_control']); put('NrvsCtlOK', RP['n_control_not_excluded']); put('NrvsCtlCons', RP['n_control_consistent_own_mass'])
put('medCtlMass', int(round(RP['median_control_m2_mj'], -1)))
put('NrvsBlowPd', RP['n_tierB_pdark_lt05_rvs']); put('NrvsBlowPdExcl', RP['n_tierB_pdark_lt05_excluded'])
put('NknownPd', RP['n_known_pdark']); put('NknownPdLow', RP['n_known_pdark_lt0p1'])
put('medKeighty', f"{RP['median_K80_kms']:.1f}"); put('medSigRVS', f"{RP['median_sigma_kms']:.1f}"); put('medNRVS', int(RP['median_N']))
put('medMmaxRVS', int(round(RP['median_m2max_mj'], -1)))
_rp = pd.read_csv(f'{R}/rv_plan.csv').set_index('gaia_candidate_id')
put('KoneSixty', int(round(_rp.loc['Gaia-ASOI-00160', 'K_planet_ms'])))
# epoch-astrometry refit (P > 1400 d)
ER = json.load(open(f'{R}/epoch_refit.json'))
for k_, n_ in [('n_targets', 'NrefitHz'), ('n_AB', 'NrefitAB'), ('n_p_within10_gt05', 'NrefitConsist'), ('n_refit_hz_gt05', 'NrefitHzStay'),
               ('n_refit_hz_gt05_AB', 'NrefitHzStayAB'), ('n_validation', 'NrefitVal'), ('n_validation_lit_in_68', 'NrefitValIn'),
               ('n_validation_dr4_in_68', 'NrefitValDR'), ('n_validation_ref_closer', 'NrefitValCloser')]:
    put(n_, ER[k_])
_ert = pd.read_csv(f'{R}/epoch_refit.csv'); _ert = _ert[_ert.in_hz_sample]; _lv2 = _ert[_ert.p_ohz_refit <= 0.5]
put('NrefitLeave', len(_lv2)); put('NrefitLeaveC', int((_lv2.reliability == 'C_other').sum()))
put('refitSumP', f"{ER['sum_p_ohz_refit']:.0f}"); put('refitMedRatio', f"{ER['median_ratio_P50_dr4']:.2f}"); put('refitJit', f"{ER['median_jitter']:.3f}")
put('refitMedWithin', f"{ER['median_p_within10']:.2f}")
_all = pd.read_csv(f'{R}/epoch_refit.csv'); _val = _all[_all.P_ref.notna()]
put('NrefitOpen', ER['n_P_hi_open']); put('NrefitDrFour', int((_ert.dchi2_dr4P < 4).sum())); put('NrefitDrOne', int((_ert.dchi2_dr4P < 1).sum()))
put('refitPloRatio', f"{ER['median_Plo_over_dr4']:.2f}"); put('NrefitValAbove', ER['n_validation_ref_above_Plo'])
put('NrefitValLonger', int((_val.P_ref > _val.P_dr4).sum()))
_st = [ER['n_refit_hz_gt05'], ER['n_refit_hz_gt05_pmax5000'], int((_ert.p_ohz_refit_noprior > 0.5).sum())]
put('NrefitStayLo', min(_st)); put('NrefitStayHi', max(_st))
_sm = [ER['sum_p_ohz_refit'], ER['sum_p_ohz_refit_pmax5000'], ER['sum_p_ohz_refit_noprior']]
put('refitSumLo', f"{min(_sm):.0f}"); put('refitSumHi', f"{max(_sm):.0f}"); put('refitSumDR', f"{_ert.p_ohz_at_dr4P.sum():.0f}")
_ab2 = _ert[_ert.reliability.isin(['A_gold', 'B_strict'])]
_sab = [int((_ab2.p_ohz_refit > 0.5).sum()), int((_ab2.p_ohz_refit_pmax5000 > 0.5).sum()), int((_ab2.p_ohz_refit_noprior > 0.5).sum())]
put('NrefitStayABLo', min(_sab)); put('NrefitStayABHi', max(_sab))
# per-source spectral windows
AW = json.load(open(f'{R}/alias_window.json'))
put('NawFlag', AW['n_flag']); put('NawFlagAB', AW['n_flag_AB']); put('NawNew', AW['n_flag_new']); put('NawExp', f"{AW['expected_chance_flags']:.0f}")
put('NawKnown', AW['n_known_matched']); put('NawKnownFlag', AW['n_known_matched_flag']); put('pctAwCover', int(round(100 * AW['mean_chance_cover'])))
put('NawStrong', AW['n_flag_strong']); put('NawKnownStrong', AW['n_known_matched_flag_strong']); put('NawStrongExp', f"{AW['expected_chance_strong']:.0f}")
put('NawTopFlag', len(AW['top20_AB_flagged'])); put('awTopNames', ', '.join(x.replace('Gaia-ASOI-', '') for x in AW['top20_AB_flagged']) or 'none')
# wide companions: chance alignments, wider pairs, orbital sense, ZLK
WS = json.load(open(f'{R}/wide_summary.json'))
put('wideChance', WS['n_chance_10k']); put('wideChanceHosts', WS['n_chance_hosts_10k']); put('wideChanceTwenty', WS['n_chance_20k'])
_c1, _c2 = WS['n_chance_10k'], WS['n_chance_20k']
put('wideChancePhrase', 'no chance alignment within 20{,}000\\,au' if _c2 == 0 else f'{_c1} chance alignments within 10{{,}}000\\,au and {_c2} within 20{{,}}000\\,au')
put('wideFar', WS['n_hosts_10k_20k']); put('wideFarOnly', WS['n_hosts_10k_20k_only'])
put('wideFarNames', ', '.join(x.replace('Gaia-ASOI-', '') for x in WS['far_only']))
put('wideSenseN', WS['sense']['n_measured']); put('wideSenseSame', WS['sense']['n_same']); put('wideSenseP', f"{WS['sense']['p_binom']:.1g}")
put('wideZlkN', WS['zlk']['n_hosts']); put('wideZlkAge', WS['zlk']['n_tzlk_lt_age']); put('wideZlkGR', WS['zlk']['n_tzlk_lt_age_and_tgr'])
put('wideZlkMed', f"{WS['zlk']['median_tzlk_myr'] / 1e3:.1f}")
_bn = WS['bright_neighbour_10as']; put('NbrightNb', len({b_['host'] for b_ in _bn}))
put('brightNbNames', ', '.join(sorted({b_['host'].replace('Gaia-ASOI-', '') for b_ in _bn})))
_x = [b_ for b_ in _bn if b_['host'] == 'Gaia-ASOI-00996']
if _x:
    _x = _x[0]; put('nbNineSep', f"{_x['sep_arcsec']:.1f}"); put('nbNineAU', comma(round(_x['sep_arcsec'] * 1000 / _x['plx_host'])))
    put('nbNineRuwe', f"{_x['ruwe']:.1f}"); put('nbNineG', f"{_x['G']:.1f}"); put('nbNineGhost', f"{_x['G_host']:.1f}")
_wcB = wc[(wc.reliability == 'B_strict')]; _pdk = hz.set_index('source_id').p_dark
put('NwideBpdLow', int((_wcB.host_id.map(_pdk) < 0.5).groupby(_wcB.host_id).first().sum()))
# --- phrases and single values used in the text
put('NecZeroAltPhrase', 'all of them' if int((hz.eccentricity == 0).sum()) == int(((hz.eccentricity == 0) & (hz.sol_type == 'OrbitalAlternative')).sum()) else f"{int(((hz.eccentricity == 0) & (hz.sol_type == 'OrbitalAlternative')).sum())} of them")
_nms = int((Mu.trojan_multi_frac >= 0.5).sum()); put('NmultisurvPhrase', f"{_nms} remain{'s' if _nms == 1 else ''}")
_nw2 = wc[wc.sep_arcsec < 2].host_id.nunique(); put('NwideTwoAsWcap', word(_nw2).capitalize())
_nv, _ns = len(hv), int(hv.source_id.isin(samp.source_id).sum())
put('hnValSampleSentence', f'All {_nv} are in our sample.' if _nv == _ns else f'{word(_ns).capitalize()} of the {_nv} are in our sample.')
_k = hz.set_index('gaia_candidate_id')
put('dbicOneSixty', f"{_k.loc['Gaia-ASOI-00160', 'dbic_k1_hp']:.1f}")
_abl = list(ab.gaia_candidate_id); put('rankNine', _abl.index('Gaia-ASOI-00996') + 1)
put('rankHot', _abl.index('Gaia-ASOI-04758') + 1); put('teffHot', int(round(_k.loc['Gaia-ASOI-04758', 'teff_use'], -1)))
_rtk = pd.read_csv('results/rvs_test.csv').set_index('gaia_candidate_id'); put('mmaxHot', int(round(_rtk.loc['Gaia-ASOI-04758', 'm2_max_mj'], -1)))
if _x: put('nbNineDG', f"{_x['G_host'] - _x['G']:.1f}")
_o = _k.loc['Gaia-ASOI-00065']; put('hdOSMass', f'{_o.m2_mj:.1f}'); put('hdOSP', f'{_o.period:.0f}')
_kn = pd.read_csv('data/nasa_known_all.csv'); put('hdOSPlit', f"{_kn[_kn.pl_name == 'HD 175167 b'].pl_orbper.iloc[0]:.0f}")
put('NteffHotW', word((hz.teff_use > 7200).sum()).capitalize() if (hz.teff_use > 7200).sum() < 10 else {10: 'Ten', 11: 'Eleven', 12: 'Twelve'}.get(int((hz.teff_use > 7200).sum()), str(int((hz.teff_use > 7200).sum()))))
put('NecZeroW', word((hz.eccentricity == 0).sum())); put('NecNoSigW', word((hz.ecc_fixed.astype(bool) & (hz.eccentricity > 0)).sum()))
put('NawKnownStrongW', 'none' if AW['n_known_matched_flag_strong'] == 0 else AW['n_known_matched_flag_strong'])
put('sumPohzPpl', f"{(samp.p_ohz * samp.p_planet).sum():.0f}")
# ---- moon distance criterion, Delta BIC context, refit and RVS calibration
_kp = hz[hz.known_system.notna() & hz.p_exo_dpac.notna()]
put('NpexoKnown', len(_kp)); put('sumPexoKnown', f"{_kp.p_exo_dpac.sum():.1f}")
_e = hz.eccentricity.clip(upper=0.85)
put('medAcritDomRp', int(round((hz.amax_moon_pro_rp * 0.4895 * (1 - 1.0305 * _e) / (0.4061 * (1 - 1.1257 * _e))).median(), -1)))
_mr = [((0.4061 * (1 - 1.1257 * x)) / (0.4895 * (1 - 1.0305 * x))) ** 6.5 for x in (0.5, 0.0)]
put('mmaxRedLo', int(round(100 * _mr[0]))); put('mmaxRedHi', int(round(100 * _mr[1])))
_vu = pd.read_csv('results/validation_unconditional.csv'); _vk = samp[samp.source_id.isin(_vu[_vu.pdiff.abs() < 0.1].source_id) & samp.dbic_k1_hp.notna()]
put('NdbicKnown', len(_vk)); put('dbicKnownMed', f"{_vk.dbic_k1_hp.median():.1f}"); put('NdbicKnownLow', int((_vk.dbic_k1_hp < 5).sum()))
put('dbicHzMed', f"{hz.dbic_k1_hp.median():.1f}"); put('NdbicTopLow', int((ab.head(20).dbic_k1_hp < 5).sum()))
_od = pd.read_csv('results/occurrence_detections.csv').merge(samp[['source_id', 'p_exo_dpac']], how='left')
_od = _od[(_od.period >= 800) & (_od.period < 2000)]
put('NgamPexo', int(_od.p_exo_dpac.notna().sum())); put('sumGamPexo', f"{_od.p_exo_dpac.sum():.0f}")
_wcb_ids = pd.Index(_wcB.host_id.unique()); _low = [x for x in _wcb_ids if _pdk.get(x, 1) < 0.5]
_rt = pd.read_csv('results/rvs_test.csv')
put('NwideB', len(_wcb_ids)); put('NwideBpdLowExcl', int(_rt[_rt.source_id.isin(_low)].star_excluded.sum()))
put('pctWideHosts', int(round(100 * wc.host_id.nunique() / len(hz))))
_md = pd.read_csv(f'{R}/nbody_moons_dist.csv')
put('NmoonDistSets', word(_md.phase_set.nunique())); put('NmoonDistRuns', len(_md)); put('NmoonDistSame', int((_md.edge_osc == _md.edge_dist).sum()))
put('moonMaxE', f"{_msys.e[_msys.ratio.idxmax()]:.2f}"); put('moonMaxName', hz.set_index('source_id').gaia_candidate_id[_msys.ratio.idxmax()])
_le = _msys[_msys.e <= 0.5]; put('moonRatioLoLe', f"{_le.ratio.min():.2f}"); put('moonRatioHiLe', f"{_le.ratio.max():.2f}")
_tp = [int((pd.read_csv(f'{R}/trojan_phase_{k}.csv').trojan_nbody_frac >= 0.5).sum()) for k in (1, 2)]
put('NtrojPhaseLo', min(_tp)); put('NtrojPhaseHi', max(_tp))
# ---- refit-based sample size, moon-edge consistency, Trojan grid
_ER2 = pd.read_csv(f'{R}/epoch_refit.csv'); _hz2 = _ER2[_ER2.in_hz_sample]; _ab2r = _hz2.reliability.isin(['A_gold', 'B_strict'])
_st2 = [int((_hz2.p_ohz_refit > 0.5).sum()), int((_hz2.p_ohz_refit_pmax5000 > 0.5).sum())]
put('NrefitStayLo', min(_st2)); put('NrefitStayHi', max(_st2)); put('NrefitStayNoMass', int((_hz2.p_ohz_refit_noprior > 0.5).sum()))
_sab2 = [int((_hz2[_ab2r].p_ohz_refit > 0.5).sum()), int((_hz2[_ab2r].p_ohz_refit_pmax5000 > 0.5).sum())]
put('NrefitStayABLo', min(_sab2)); put('NrefitStayABHi', max(_sab2)); put('NrefitDRcount', int((_hz2.p_ohz_at_dr4P > 0.5).sum()))
_mm = hz.merge(_hz2[['source_id', 'p_ohz_refit']], how='left'); _keep = _mm.p_ohz_refit.isna() | (_mm.p_ohz_refit > 0.5)
put('NohzRefit', int(_keep.sum())); put('NABrefit', int((_keep & _mm.reliability.isin(['A_gold', 'B_strict'])).sum()))
put('NrefitDrop', int((~_keep).sum())); put('NrefitDropC', int(((~_keep) & (_mm.reliability == 'C_other')).sum()))
_mn = M4.groupby('source_id').agg(mn=('edge', 'min'), ros=('moon_edge_rosario', 'first'))
_mnr = _mn.mn / _mn.ros; put('moonMinRatio', f"{_mnr.median():.2f}"); put('moonMinRatioLo', f"{_mnr.min():.2f}"); put('moonMinRatioHi', f"{_mnr.max():.2f}")
_M0 = M4[M4.phase_set == 0]; put('moonRhoDomFixed', sg(_spr(_M0.eccentricity, _M0.edge / _M0.moon_edge_domingos)[0], '+.2f'))
put('moonDomFixed', f"{(_M0.edge / _M0.moon_edge_domingos).median():.2f}")
put('NdbicHz', int(hz.dbic_k1_hp.notna().sum()))
_TPj = json.load(open(f'{R}/trojan_prior.json')); _gall = [g['expected'] for g in _TPj['grid'] if np.isfinite(g['expected'])]
put('trojWideLo', f"{min(_gall):.0f}"); put('trojWideHi', f"{max(_gall):.0f}")
put('trojGridMeanLo', f"{min(g['dmean'] for g in _TPj['grid']):+.2f}".replace('-', '$-$')); put('trojGridSdLo', f"{min(g['sd'] for g in _TPj['grid']):.2f}")
put('NrefitStayABPhrase', str(min(_sab2)) if min(_sab2) == max(_sab2) else f'{min(_sab2)}--{max(_sab2)}')
put('NrefitStayPhrase', str(min(_st2)) if min(_st2) == max(_st2) else f'{min(_st2)}--{max(_st2)}')
_t160 = hz.set_index('gaia_candidate_id').loc['Gaia-ASOI-00160']
put('pexoOneSixty', f"{_t160.p_exo_dpac:.1f}"); put('mupOneSixty', f"{_t160.m2_dpac_upper / 9.547919e-4:.1f}")
put('refitSumLo', f"{_hz2.p_ohz_refit.sum():.0f}"); put('refitSumHi', f"{_hz2.p_ohz_refit_pmax5000.sum():.0f}")
_smp = pd.read_csv(f'{R}/sample.csv'); put('NplAll', f"{int((_smp.p_planet > 0.5).sum()):,}")
with open('paper/numbers.tex', 'w') as f:
    f.write('% AUTO-GENERATED by scripts/make_numbers.py -- do not edit by hand\n')
    for k, v in M.items(): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(len(M), 'macros written')
