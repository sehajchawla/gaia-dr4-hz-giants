"""Per-source spectral-window check for period aliases (Ramirez Delgado et al. 2026, arXiv:2612.27324).

The fixed tests of Section 2.4 (P within 10% of one year, or within 1/(2T) of a scanning-law frequency) miss combination
aliases |f0 +/- f_s|, which depend on each source's own sampling. Following their recommendation we compute for every HZ planet
the spectral window of its DR4 field-of-view transits (epoch astrometry, cached by scripts/epoch_refit.py):
    W_k(f) = |sum_i exp(i (2 pi f t_i + k psi_i))| / N,   k = 0, 1, 2,
where psi is the scan angle; k = 0 is the time sampling alone and k = 1, 2 the scan-angle-modulated windows through which an
along-scan signal (or a calibration error that varies as sin psi or sin 2 psi) is sampled. Main sidelobes are local maxima with
W_k >= 0.3 at frequencies 1/(10 000 d) < f < 1/(50 d), outside the central peak (f > 1/T). A planet is flagged if its DR4
frequency 1/P lies within 1/(2T) of (i) a sidelobe f_w, or (ii) |1/yr - f_w| or 1/yr + f_w (the sidelobe as an alias of the
parallax signal at one year). T is the time span of the source's transits. Writes results/alias_window.csv and .json."""
import numpy as np, pandas as pd, json, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'scripts')
from epoch_refit import fetch, load
THR = 0.3; YR = 1 / 365.25

def sidelobes(t_yr, psi):
    t = (t_yr - t_yr.mean()) * 365.25; T = t.max() - t.min()
    f = np.arange(1 / 10000, 1 / 50, 1 / (20 * T))
    out = []
    for k in (0, 1, 2):
        W = np.abs(np.exp(1j * (2 * np.pi * f[:, None] * t[None, :] + k * psi[None, :])).sum(1)) / len(t)
        pk = (W[1:-1] > W[:-2]) & (W[1:-1] >= W[2:]) & (W[1:-1] >= THR) & (f[1:-1] > 1 / T)
        out += [(k, float(f[1:-1][i]), float(W[1:-1][i])) for i in np.where(pk)[0]]
    return T, out

def check(row):
    t, w, s, psi, pf = load(fetch(row.source_id))
    T, sl = sidelobes(t, psi); fp = 1 / row.period; tol = 1 / (2 * T)
    hits = []; fa_all = []
    for k, fw, W in sl:
        fa_all += [fw, abs(YR - fw), YR + fw]
        for kind, fa in (('sidelobe', fw), ('yr-minus', abs(YR - fw)), ('yr-plus', YR + fw)):
            if abs(fp - fa) <= tol: hits.append(f'{kind}:k{k}:{1 / fw:.0f}d:W{W:.2f}')
    # chance rate: fraction of the periods of the whole HZ sample that would be flagged with this source's window (the null
    # keeps the sample's own period distribution, which is not uniform in frequency)
    fg = FG
    cover = float(np.mean(np.min(np.abs(fg[:, None] - np.array(fa_all or [1e9])[None, :]), 1) <= tol))
    return dict(source_id=row.source_id, gaia_candidate_id=row.gaia_candidate_id, reliability=row.reliability, period=row.period,
                T_d=T, n_transits=len(t), n_sidelobes=len(sl), window_alias=bool(hits), window_hits=';'.join(hits), chance_cover=cover,
                fixed_alias=bool(row.year_alias or row.scanlaw_alias))

if __name__ == '__main__':
    h = pd.read_csv('results/hz_targets.csv'); FG = 1 / h.period.values
    with ThreadPoolExecutor(6) as ex: list(ex.map(fetch, h.source_id))
    t = pd.DataFrame([check(r) for r in h.itertuples()])
    THR = 0.5                                                   # stricter: only strong sidelobes
    t2 = pd.DataFrame([check(r) for r in h.itertuples()])
    t['window_alias_strong'] = t2.window_alias.values; t['chance_cover_strong'] = t2.chance_cover.values
    t.to_csv('results/alias_window.csv', index=False)
    ab = t.reliability.isin(['A_gold', 'B_strict'])
    vk = pd.read_csv('results/validation_known.csv')
    ok = vk[(vk.period / vk.pl_orbper - 1).abs() < 0.1].source_id          # known planets whose DR4 period matches the literature
    kn = t.source_id.isin(ok)
    res = dict(n=int(len(t)), n_known_matched=int(kn.sum()), n_known_matched_flag=int((t.window_alias & kn).sum()),
               mean_chance_cover=float(t.chance_cover.mean()), expected_chance_flags=float(t.chance_cover.sum()), n_flag=int(t.window_alias.sum()), n_flag_AB=int((t.window_alias & ab).sum()),
               n_flag_new=int((t.window_alias & ~t.fixed_alias).sum()), n_fixed=int(t.fixed_alias.sum()),
               n_fixed_also=int((t.window_alias & t.fixed_alias).sum()), median_n_sidelobes=float(t.n_sidelobes.median()),
               median_T_d=float(t.T_d.median()), n_flag_strong=int(t.window_alias_strong.sum()),
               expected_chance_strong=float(t.chance_cover_strong.sum()), n_known_matched_flag_strong=int((t.window_alias_strong & kn).sum()), top20_AB_flagged=list(t[ab].head(20)[t[ab].head(20).window_alias].gaia_candidate_id))
    json.dump(res, open('results/alias_window.json', 'w'), indent=1); print(json.dumps(res, indent=1))
