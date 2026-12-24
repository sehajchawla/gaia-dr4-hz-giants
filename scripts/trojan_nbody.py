"""N-body test of L4/L5 Trojan (co-orbital) stability for HZ giant-planet candidates.
Star + planet (DR4 median M1, M2, P, e) + test particles seeded at the elliptic L4/L5 points (same a, e and mean
anomaly as the planet, apsidal line rotated by +/-50, 60, 70 deg; periods offset by -1.5, 0, +1.5 per cent, i.e. semimajor
axes offset by about -1, 0, +1 per cent, with an extra inward shift of ~mu/3 because the massless particles orbit the star
alone). WHFast, dt = P/200, 10^4 planet orbits. A particle is lost if, at one of 1000 checks, it is no longer co-orbital
(|a_tp/a_p - 1| >= 0.2) or lies within 1 Hill radius of the planet.
Output columns: trojan_nbody_frac (fraction of the 18 particles surviving), trojan_lagrange_ok (both particles started at
the L4 and L5 points survive) and trojan_any (at least one particle survives)."""
import numpy as np, pandas as pd, rebound, sys
from concurrent.futures import ProcessPoolExecutor
NORB = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
INP = sys.argv[2] if len(sys.argv) > 2 else 'results/hz_targets.csv'
# optional third argument: starting-phase seed k. k = 0 (default) starts the planet and all particles at mean anomaly 0
# (pericenter); k >= 1 draws a common starting mean anomaly M0 per system (seed k + row index), and writes the result to
# results/trojan_phase_<k>.csv instead of updating the input file.
PHASE = int(sys.argv[3]) if len(sys.argv) > 3 else 0
MJ = 9.547919e-4
def run(row):
    m1, m2, P, e = row['m1_use'], row['m2_mj'] * MJ, row['period'] / 365.25, row['eccentricity']
    sim = rebound.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=m1)
    M0 = 0.0 if PHASE == 0 else float(np.random.default_rng(PHASE * 100000 + int(row['_i'])).uniform(0, 2 * np.pi))
    sim.add(m=m2, P=P, e=e, omega=0.0, l=M0)
    seeds = [(s * np.radians(60 + dl), da) for s in (1, -1) for dl in (-10, 0, 10) for da in (-0.01, 0, 0.01)]
    for dl, da in seeds:
        # elliptic L4/L5: same e and mean anomaly as the planet, apsidal line rotated by the seed angle
        sim.add(m=0, P=P * (1 + da) ** 1.5, e=e, omega=dl, l=dl + M0, primary=sim.particles[0])
    sim.N_active = 2; sim.integrator = 'whfast'; sim.dt = P / 200; sim.move_to_com()
    ap = sim.particles[1].orbit(primary=sim.particles[0]).a; rh = ap * (m2 / (3 * m1)) ** (1 / 3)
    alive = np.ones(len(seeds), bool)
    for t in np.linspace(0, NORB * P, 1001)[1:]:         # checked every NORB/1000 orbits
        sim.integrate(t, exact_finish_time=0)
        pp = sim.particles[1]
        for k in range(len(seeds)):
            if not alive[k]: continue
            q = sim.particles[2 + k]
            try: a = q.orbit(primary=sim.particles[0]).a
            except Exception: alive[k] = False; continue
            dx = ((q.x - pp.x) ** 2 + (q.y - pp.y) ** 2 + (q.z - pp.z) ** 2) ** 0.5
            if not (abs(a / ap - 1) < 0.2) or dx < rh: alive[k] = False
    i4, i5 = seeds.index((np.radians(60), 0)), seeds.index((-np.radians(60), 0))
    return row['source_id'], alive.mean(), bool(alive[i4] and alive[i5]), bool(alive.any())
if __name__ == '__main__':
    hz = pd.read_csv(INP); hz['_i'] = np.arange(len(hz))
    if PHASE > 0: hz = hz[hz.trojan_nbody_frac >= 0.5]          # phase test: the Trojan-stable systems only
    rows = [r for _, r in hz.iterrows()]
    with ProcessPoolExecutor() as ex: res = list(ex.map(run, rows, chunksize=4))
    t = pd.DataFrame(res, columns=['source_id', 'trojan_nbody_frac', 'trojan_lagrange_ok', 'trojan_any'])
    if PHASE > 0:
        t.to_csv(f'results/trojan_phase_{PHASE}.csv', index=False)
        print('phase seed', PHASE, ': Trojan-stable', int((t.trojan_nbody_frac >= 0.5).sum()), 'of', len(t)); sys.exit()
    hz = hz.drop(columns=['_i'])
    hz = hz.drop(columns=['trojan_nbody_frac', 'trojan_lagrange_ok', 'trojan_any'], errors='ignore').merge(t, on='source_id', how='left')
    hz.to_csv(INP, index=False)
    print('N orbits:', NORB, '| HZ planets with >=50% Trojan survivors:', (hz.trojan_nbody_frac >= 0.5).sum(), 'of', len(hz))
    print(hz.groupby(pd.cut(hz.eccentricity, [0, .1, .2, .3, .4, .5, .7, 1])).trojan_nbody_frac.agg(['count', 'mean']).round(2))
