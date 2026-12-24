"""Extended N-body checks (REBOUND, WHFast; deterministic).

(1) multi:  Trojan stability for HZ planets in systems with other known planets (NASA Exoplanet Archive; planets within
            25% of the DR4 period are the same planet, planets with P < P_HZ/20 are merged with the star;
            archive masses, i.e. M sin i unless a true mass is known; coplanar), 10^4 orbits of the HZ planet.
(2) long:   Trojan stability over 10^5 orbits for systems that survived 10^4 orbits in the baseline run.
(3) moons:  prograde test-particle moons on circular orbits at a_m/R_H = 0.10, 0.12, ... 0.60 around the top-20
            tier-A/B targets, 8 sets of starting phases for 10^4 planet orbits and one for 10^5; outermost surviving ratio
            compared with Rosario-Franco et al. (2020) and Domingos et al. (2006).
Usage: python3 scripts/nbody_extended.py [multi|long|moons|moonsdist|all]
"""
import numpy as np, pandas as pd, rebound, sys, re, json, warnings, os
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
    """Prograde circular test moons at a_m/R_H = 0.10, 0.12, ... 0.60 for norb planet orbits. Phase set k = 0 is the original
    configuration (planet at pericentre, moon phases staggered by 7 rad per step in a_m/R_H); k >= 1 draws the planet's mean
    anomaly and every moon's phase at random (seed k). A moon is lost when its osculating orbit about the planet becomes
    unbound (e >= 1) or its osculating semimajor axis exceeds R_H. Returns the outermost a_m/R_H that survives together with
    all smaller ones, and the survival flag of every moon."""
    sid, m1, m2, P, e, k, norb = job
    ratios = np.round(np.arange(0.10, 0.601, 0.02), 2)
    rng = np.random.default_rng(k)
    lp = 0.0 if k == 0 else float(rng.uniform(0, 2 * np.pi))
    sim = rebound.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=m1)
    sim.add(m=m2, P=P, e=e, l=lp, primary=sim.particles[0])
    a_p = sim.particles[1].a; RH = a_p * (m2 / (3 * m1)) ** (1 / 3)
    for r in ratios:
        lm = float(r) * 7.0 if k == 0 else float(rng.uniform(0, 2 * np.pi))
        sim.add(m=0, a=r * RH, e=0.0, primary=sim.particles[1], l=lm)
    sim.N_active = 2; sim.integrator = 'whfast'
    Pm_min = 2 * np.pi * np.sqrt((ratios[0] * RH) ** 3 / (sim.G * m2))
    sim.dt = Pm_min / 30; sim.move_to_com()
    alive = np.ones(len(ratios), bool)
    for t in np.linspace(0, norb * P, 500)[1:]:
        sim.integrate(t, exact_finish_time=0)
        for j in range(len(ratios)):
            if not alive[j]: continue
            q = sim.particles[2 + j]
            try: o = q.orbit(primary=sim.particles[1])
            except Exception: alive[j] = False; continue
            if not (o.e < 1 and o.a < RH and o.a > 0): alive[j] = False
    last = 0.0
    for r, ok in zip(ratios, alive):
        if ok: last = float(r)
        else: break
    return sid, k, norb, last, ''.join('1' if x else '0' for x in alive)


def run_moons_dist(job):
    """As run_moons, but tracks two loss criteria in the same integration and checks 4x as often (2000 times): the osculating
    one of run_moons, and a distance criterion under which a moon is lost once its distance from the planet exceeds the
    planet's Hill radius at the planet's current distance from the star, r_p (M_p / 3 M_*)^(1/3). Returns both edges."""
    sid, m1, m2, P, e, k, norb = job
    ratios = np.round(np.arange(0.10, 0.601, 0.02), 2)
    rng = np.random.default_rng(k)
    lp = 0.0 if k == 0 else float(rng.uniform(0, 2 * np.pi))
    sim = rebound.Simulation(); sim.units = ('yr', 'AU', 'Msun'); sim.add(m=m1)
    sim.add(m=m2, P=P, e=e, l=lp, primary=sim.particles[0])
    a_p = sim.particles[1].a; RH = a_p * (m2 / (3 * m1)) ** (1 / 3)
    for r in ratios:
        lm = float(r) * 7.0 if k == 0 else float(rng.uniform(0, 2 * np.pi))
        sim.add(m=0, a=r * RH, e=0.0, primary=sim.particles[1], l=lm)
    sim.N_active = 2; sim.integrator = 'whfast'
    Pm_min = 2 * np.pi * np.sqrt((ratios[0] * RH) ** 3 / (sim.G * m2))
    sim.dt = Pm_min / 30; sim.move_to_com()
    osc = np.ones(len(ratios), bool); dist = np.ones(len(ratios), bool)
    for t in np.linspace(0, norb * P, 2000)[1:]:
        sim.integrate(t, exact_finish_time=0)
        s0, pl = sim.particles[0], sim.particles[1]
        rp = np.sqrt((pl.x - s0.x) ** 2 + (pl.y - s0.y) ** 2 + (pl.z - s0.z) ** 2); RHnow = rp * (m2 / (3 * m1)) ** (1 / 3)
        for j in range(len(ratios)):
            q = sim.particles[2 + j]
            if dist[j] and np.sqrt((q.x - pl.x) ** 2 + (q.y - pl.y) ** 2 + (q.z - pl.z) ** 2) > RHnow: dist[j] = False
            if osc[j]:
                try: o = q.orbit(primary=pl)
                except Exception: osc[j] = False; continue
                if not (o.e < 1 and o.a < RH and o.a > 0): osc[j] = False
    def edge(al):
        last = 0.0
        for r, ok in zip(ratios, al):
            if ok: last = float(r)
            else: break
        return last
    return sid, k, norb, edge(osc), edge(dist), ''.join('1' if x else '0' for x in dist)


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
    if MODE == 'moonsdist':
        # loss-criterion comparison: phase sets 0-3 at 1e4 orbits, osculating and distance criteria in the same runs (~1 h)
        s = h[h.reliability.isin(['A_gold', 'B_strict'])].head(20)
        base = [(r.source_id, r.m1_use, r.m2_mj * MJ, r.period / 365.25, r.eccentricity) for _, r in s.iterrows()]
        jobs = [b + (k, 10000) for k in range(4) for b in base]      # the first 4 of the 8 phase sets
        with ProcessPoolExecutor() as ex: res = list(ex.map(run_moons_dist, jobs))
        t = pd.DataFrame(res, columns=['source_id', 'phase_set', 'norb', 'edge_osc', 'edge_dist', 'alive_dist'])
        t['moon_edge_rosario'] = t.source_id.map(dict((b[0], 0.4061 * (1 - 1.1257 * b[4])) for b in base))
        t = t.merge(h[['source_id', 'gaia_candidate_id', 'eccentricity']]).sort_values(['source_id', 'phase_set'])
        t.to_csv('results/nbody_moons_dist.csv', index=False); print(t.to_string())
    if MODE in ('moons', 'all'):
        # top-20 tier-A/B targets: 8 phase sets for 1e4 orbits, and phase set 0 for 1e5 orbits
        NPH = 8
        s = h[h.reliability.isin(['A_gold', 'B_strict'])].head(20)
        base = [(r.source_id, r.m1_use, r.m2_mj * MJ, r.period / 365.25, r.eccentricity) for _, r in s.iterrows()]
        jobs = [b + (k, 10000) for k in range(NPH) for b in base] + [b + (0, 100000) for b in base]
        jobs = sorted(jobs, key=lambda j: -j[6])                   # longest first
        # the integrations are deterministic: reuse an earlier output if it was made for exactly these inputs (~2.5 h to redo)
        key = sorted(f'{j[0]}|{j[1]:.6f}|{j[2]:.9f}|{j[3]:.6f}|{j[4]:.6f}|{j[5]}|{j[6]}' for j in jobs)
        kf = 'results/nbody_moons_inputs.json'
        if os.path.exists(kf) and json.load(open(kf)) == key and os.path.exists('results/nbody_moons.csv'):
            res = pd.read_csv('results/nbody_moons.csv')[['source_id', 'phase_set', 'norb', 'moon_edge_nbody', 'alive']].values.tolist()
        else:
            with ProcessPoolExecutor() as ex: res = list(ex.map(run_moons, jobs))
            json.dump(key, open(kf, 'w'))
        t = pd.DataFrame(res, columns=['source_id', 'phase_set', 'norb', 'moon_edge_nbody', 'alive'])
        t['moon_edge_rosario'] = t.source_id.map(dict((b[0], 0.4061 * (1 - 1.1257 * b[4])) for b in base))
        t['moon_edge_domingos'] = t.source_id.map(dict((b[0], 0.4895 * (1 - 1.0305 * b[4])) for b in base))
        t = t.merge(h[['source_id', 'gaia_candidate_id', 'eccentricity']]).sort_values(['norb', 'source_id', 'phase_set'])
        t.to_csv('results/nbody_moons.csv', index=False); print(t.to_string())
