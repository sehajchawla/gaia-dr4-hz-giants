"""Run the analysis under alternative assumptions and tabulate key counts. Deterministic (fixed seed)."""
import subprocess, json, shutil, numpy as np, pandas as pd
# grouped as in Table 3: stellar inputs, orbit and eccentricity, sample definition, moon parameters, Monte Carlo
V = [('baseline', []),
     ('lum_flame', ['--lum-src', 'flame']), ('lum_up', ['--lum-shift-dex', '0.1']), ('lum_down', ['--lum-shift-dex', '-0.1']),
     ('lum_up_s', ['--lum-shift-dex', '0.025']), ('lum_down_s', ['--lum-shift-dex', '-0.025']),
     ('no_extinction', ['--no-extinction']), ('no_evolved', ['--exclude-evolved']),
     ('no_corr', ['--no-corr']), ('ecc_ls', ['--ecc-mode', 'lucysweeney']), ('ecc_rvknown', ['--ecc-mode', 'rvknown']),
     ('poorly_constrained', ['--include-poorly-constrained']),
     ('albedo_0.1', ['--albedo', '0.1']), ('albedo_0.5', ['--albedo', '0.5']),
     ('frg_270', ['--frg', '270']), ('frg_320', ['--frg', '320']),
     ('moone_0.01', ['--moon-e', '0.01']), ('moone_0.0001', ['--moon-e', '0.0001']),
     ('moonk2q_low', ['--moon-k2q', '0.0003']), ('moonk2q_high', ['--moon-k2q', '0.03'])]
# alternative moon-stability limit, empirical long periods, doubled extinction, inserted in their groups
def _ins(after, item):
    V.insert([k for k, _ in V].index(after) + 1, item)
_ins('no_extinction', ('ext_x2', ['--ext-scale', '2']))
_ins('ecc_rvknown', ('period_empirical', ['--period-model', 'empirical']))
_ins('moonk2q_high', ('acrit_domingos', ['--acrit-model', 'domingos']))
V.append(('seed2', ['--seed', '2']))
rows = []
for tag, extra in V:
    if tag != 'baseline':
        subprocess.run(['python3', '-W', 'ignore', 'scripts/analysis.py', '--nmc', '2000', '--tag', tag, '--no-write-sample'] + extra,
                       check=True, capture_output=True)
    path = 'results/summary.json' if tag == 'baseline' else f'results/variants/{tag}/summary.json'
    s = json.load(open(path))
    rows.append(dict(variant=tag, n_planet=s['n_planet_p>0.5'], n_ohz=s['n_ohz_p>0.5'], n_chz=s['n_chz_p>0.5'],
                     n_AB=s['n_ohz_chz_gold_strict'], n_100pc=s['n_ohz_within_100pc'], n_whole=s['n_ohz_whole_orbit'],
                     n_window=s['n_ohz_moon_window'], n_earthmoon=s['n_ohz_can_keep_earth_mass_moon'], med_e=round(s['median_e_hz'], 3)))
t = pd.DataFrame(rows); t.to_csv('results/sensitivity.csv', index=False); print(t.to_string(index=False))

# Monte Carlo noise in the HZ count: seeds 3-9 in addition to the baseline (seed 1) and seed2; only the counts are kept
seeds = {1: json.load(open('results/summary.json'))['n_ohz_p>0.5'], 2: json.load(open('results/variants/seed2/summary.json'))['n_ohz_p>0.5']}
members = [set(pd.read_csv(f).source_id) for f in ['results/hz_targets.csv', 'results/variants/seed2/hz_targets.csv']]
for sd in range(3, 10):
    subprocess.run(['python3', '-W', 'ignore', 'scripts/analysis.py', '--nmc', '2000', '--tag', f'seed{sd}', '--no-write-sample',
                    '--seed', str(sd)], check=True, capture_output=True)
    seeds[sd] = json.load(open(f'results/variants/seed{sd}/summary.json'))['n_ohz_p>0.5']
    members.append(set(pd.read_csv(f'results/variants/seed{sd}/hz_targets.csv').source_id))
    shutil.rmtree(f'results/variants/seed{sd}')
v = np.array(list(seeds.values()))
json.dump(dict(n_ohz_by_seed=seeds, min=int(v.min()), max=int(v.max()), sd=float(v.std(ddof=1)),
               n_changing=int(len(set.union(*members) - set.intersection(*members)))), open('results/seeds.json', 'w'), indent=1)
