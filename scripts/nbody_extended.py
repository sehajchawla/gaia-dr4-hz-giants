"""Extended N-body checks (REBOUND, WHFast; deterministic).

(1) multi:  Trojan stability for HZ planets in systems with other known planets (NASA Exoplanet Archive; planets within
            25% of the DR4 period are the same planet, planets with P < P_HZ/20 are merged with the star;
            archive masses, i.e. M sin i unless a true mass is known; coplanar), 10^4 orbits of the HZ planet.
(2) long:   Trojan stability over 10^5 orbits for systems that survived 10^4 orbits in the baseline run.
(3) moons:  prograde test-particle moons on circular orbits at a_m/R_H = 0.10, 0.12, ... 0.60 around the top-20
            tier-A/B targets, 10^4 planet orbits; outermost surviving ratio compared with Domingos et al. (2006).
Usage: python3 scripts/nbody_extended.py [multi|long|moons|all]
"""
import numpy as np, pandas as pd, rebound, sys, re, json, warnings
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore')
MJ = 9.547919e-4
MODE = sys.argv[1] if len(sys.argv) > 1 else 'all'


def trojan_sim(m1, m2, P, e, others, norb, nsnap=400):
    """Return surviving fraction of 18 L4/L5 test particles (same scheme as trojan_nbody.py)."""
    sim = rebound.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=m1)
    sim.add(m=m2, P=P, e=e, omega=0.0, l=0.0, primary=sim.particles[0])
    for (mo, Po, eo, lo) in others:
        sim.add(m=mo, P=Po, e=eo, l=lo, primary=sim.particles[0])
    nact = sim.N
    seeds = [(s * np.radians(60 + dl), da) for s in (1, -1) for dl in (-10, 0, 10) for da in (-0.01, 0, 0.01)]
    for dl, da in seeds:
        # elliptic L4/L5: same e and mean anomaly as the planet, apsidal line rotated by the seed angle
        sim.add(m=0, P=P * (1 + da) ** 1.5, e=e, omega=dl, l=dl, primary=sim.particles[0])
    sim.N_active = nact; sim.integrator = 'whfast'
    Pmin = min([P] + [o[1] for o in others]); sim.dt = Pmin / 200; sim.move_to_com()
    ap = sim.particles[1].orbit(primary=sim.particles[0]).a; rh = ap * (m2 / (3 * m1)) ** (1 / 3)
    alive = np.ones(len(seeds), bool)
    for t in np.linspace(0, norb * P, nsnap)[1:]:
        sim.integrate(t, exact_finish_time=0)
        pp = sim.particles[1]
        for k in range(len(seeds)):
            if not alive[k]: continue
            q = sim.particles[nact + k]
            try: a = q.orbit(primary=sim.particles[0]).a
            except Exception: alive[k] = False; continue
            dx = ((q.x - pp.x) ** 2 + (q.y - pp.y) ** 2 + (q.z - pp.z) ** 2) ** 0.5
            if not (abs(a / ap - 1) < 0.2) or dx < rh: alive[k] = False
    return float(alive.mean())


def run_multi(job):
    sid, m1, m2, P, e, others = job
    return sid, trojan_sim(m1, m2, P, e, others, 10000)


def run_long(job):
    sid, m1, m2, P, e = job
    return sid, trojan_sim(m1, m2, P, e, [], 100000, nsnap=1000)


def run_moons(job):
    sid, m1, m2, P, e = job
    ratios = np.round(np.arange(0.10, 0.601, 0.02), 2)
    sim = rebound.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=m1)
    sim.add(m=m2, P=P, e=e, l=0.0, primary=sim.particles[0])
    a_p = sim.particles[1].a; RH = a_p * (m2 / (3 * m1)) ** (1 / 3)
    for r in ratios:   # prograde circular moons, staggered phases
        sim.add(m=0, a=r * RH, e=0.0, primary=sim.particles[1], l=float(r) * 7.0)
    sim.N_active = 2; sim.integrator = 'whfast'
    Pm_min = 2 * np.pi * np.sqrt((ratios[0] * RH) ** 3 / (sim.G * m2))
    sim.dt = Pm_min / 30; sim.move_to_com()
    alive = np.ones(len(ratios), bool)
    for t in np.linspace(0, 10000 * P, 500)[1:]:
        sim.integrate(t, exact_finish_time=0)
        for k in range(len(ratios)):
            if not alive[k]: continue
            q = sim.particles[2 + k]
            try: o = q.orbit(primary=sim.particles[1])
            except Exception: alive[k] = False; continue
            if not (o.e < 1 and o.a < RH and o.a > 0): alive[k] = False
    # outermost ratio such that it and all inner ones survived
    last, first_fail = 0.0, np.nan
    for r, ok in zip(ratios, alive):
        if ok: last = float(r)
        else: first_fail = float(r); break
    return sid, last, first_fail, 0.4895 * (1 - 1.0305 * e)


if __name__ == '__main__':
    h = pd.read_csv('results/hz_targets.csv')
    out = {}
    if MODE in ('multi', 'all'):
        kn = pd.read_csv('data/nasa_known_all.csv'); val = pd.read_csv('results/validation_known.csv')
        def norm(n): return re.sub(r'[\s_]+', '', str(n)).lower()
        jobs = []
        for _, r in h[h.known_system.notna()].iterrows():
            host = norm(r.known_system)
            sysp = kn[kn.hostname.map(norm) == host].dropna(subset=['pl_orbper', 'pl_bmassj'])
            match = val[val.source_id == r.source_id]
            # only systems in which the DR4 planet matches a known planet: the HZ planet then takes the literature period
            # (and eccentricity, where given) with the DR4 mass, so that all orbits come from one consistent set
            if not len(match): continue
            this = match.pl_name.iloc[0]
            P_hz = float(match.pl_orbper.iloc[0]); e_hz = float(match.pl_orbeccen.iloc[0]) if pd.notna(match.pl_orbeccen.iloc[0]) else r.eccentricity
            # a known planet within 25% of the DR4 period is taken to be the DR4 planet itself
            sysp = sysp[(sysp.pl_name != this) & ((sysp.pl_orbper / P_hz - 1).abs() > 0.25)]
            # planets with P < P_HZ/20 are dynamically decoupled: their mass is added to the star
            inner = sysp[sysp.pl_orbper < P_hz / 20]; sysp = sysp[sysp.pl_orbper >= P_hz / 20]
            m1 = r.m1_use + float(inner.pl_bmassj.sum()) * MJ
            others = [(float(o.pl_bmassj) * MJ, float(o.pl_orbper) / 365.25, float(np.nan_to_num(o.pl_orbeccen)), 1.0 + i)
                      for i, (_, o) in enumerate(sysp.iterrows())]
            if others:
                jobs.append((r.source_id, m1, r.m2_mj * MJ, P_hz / 365.25, e_hz, others))
        with ProcessPoolExecutor() as ex: res = list(ex.map(run_multi, jobs))
        t = pd.DataFrame(res, columns=['source_id', 'trojan_multi_frac'])
        t['n_other_planets'] = [len(j[5]) for j in jobs]
        t.to_csv('results/nbody_multi.csv', index=False); out['multi'] = len(t)
        print(t.merge(h[['source_id', 'gaia_candidate_id', 'known_system', 'trojan_nbody_frac']]).to_string())
    if MODE in ('long', 'all'):
        s = h[h.trojan_nbody_frac >= 0.5]
        jobs = [(r.source_id, r.m1_use, r.m2_mj * MJ, r.period / 365.25, r.eccentricity) for _, r in s.iterrows()]
        with ProcessPoolExecutor() as ex: res = list(ex.map(run_long, jobs))
        t = pd.DataFrame(res, columns=['source_id', 'trojan_1e5_frac']); t.to_csv('results/nbody_long.csv', index=False)
        print('long: survivors>=0.5 after 1e5 orbits:', (t.trojan_1e5_frac >= 0.5).sum(), 'of', len(t))
    if MODE in ('moons', 'all'):
        s = h[h.reliability.isin(['A_gold', 'B_strict'])].head(20)
        jobs = [(r.source_id, r.m1_use, r.m2_mj * MJ, r.period / 365.25, r.eccentricity) for _, r in s.iterrows()]
        with ProcessPoolExecutor() as ex: res = list(ex.map(run_moons, jobs))
        t = pd.DataFrame(res, columns=['source_id', 'moon_edge_nbody', 'moon_first_unstable', 'moon_edge_domingos'])
        t = t.merge(h[['source_id', 'gaia_candidate_id', 'eccentricity']])
        t.to_csv('results/nbody_moons.csv', index=False); print(t.to_string())
