"""Expected number of HZ systems in which at least half the Trojan test particles survive, when each planet's eccentricity
is drawn from its posterior under a population prior (Section 5.4). Deterministic; uses no new N-body integrations.

1. The N-body results (trojan_nbody.py) for the baseline eccentricities and for the Lucy-Sweeney variant (insignificant
   eccentricities set to zero) give, for each system, the outcome f_Troj >= 0.5 at one or two eccentricities. A logistic
   model in e and the mass ratio mu = M2/(M1+M2) is fitted to all of these outcomes.
2. Population prior: Bowler et al. (2026) find a selection-corrected mean eccentricity of 0.38 for DR4 companions below
   4 M_J and about 0.47-0.52 above. We use Beta distributions with means 0.38 (M2 < 4 M_J) and 0.47 (M2 >= 4 M_J) and a
   standard deviation of 0.20 (an assumption). The likelihood is a Gaussian N(e_DR4, sigma_e), flat when DR4 fixed e = 0.
3. For each planet, P(stable) = integral of posterior(e) * logistic(e, mu) de; the expected count is the sum.
The same calculation with a flat prior is given for comparison."""
import numpy as np, pandas as pd, json
from scipy.optimize import minimize
from scipy.stats import beta as B

MJ = 9.547919e-4
h = pd.read_csv('results/hz_targets.csv')
ls = pd.read_csv('results/variants/ecc_ls/hz_targets.csv')[['source_id', 'eccentricity', 'trojan_nbody_frac']]
h['mu'] = h.m2_mj * MJ / (h.m1_use + h.m2_mj * MJ)

fit = pd.concat([h[['eccentricity', 'mu', 'trojan_nbody_frac']],
                 ls.merge(h[['source_id', 'mu']], on='source_id')[['eccentricity', 'mu', 'trojan_nbody_frac']]], ignore_index=True)
fit = fit.dropna()
X = np.column_stack([np.ones(len(fit)), fit.eccentricity, fit.mu * 100])
y = (fit.trojan_nbody_frac >= 0.5).astype(float).values

def nll(b):
    z = X @ b
    return np.sum(np.logaddexp(0, z) - y * z)
b = minimize(nll, np.zeros(3), method='BFGS').x
def p_stable(e, mu): return 1 / (1 + np.exp(-(b[0] + b[1] * e + b[2] * mu * 100)))

eg = np.linspace(0, 0.97, 971)
def expected(prior):
    ps, emean = [], []
    for r in h.itertuples():
        if prior == 'bowler':
            m = 0.38 if r.m2_mj < 4 else 0.47; sd = 0.20
            k = m * (1 - m) / sd ** 2 - 1
            pr = B.pdf(eg, m * k, (1 - m) * k)
        else:
            pr = np.ones_like(eg)
        if r.ecc_fixed or not np.isfinite(r.eccentricity_error):
            lk = np.ones_like(eg)
        else:
            lk = np.exp(-0.5 * ((eg - r.eccentricity) / r.eccentricity_error) ** 2)
        post = pr * lk; post /= post.sum()
        ps.append(float((post * p_stable(eg, r.mu)).sum())); emean.append(float((post * eg).sum()))
    return np.array(ps), np.array(emean)

out = dict(logistic_coef=b.tolist(), n_fit=int(len(fit)), n_systems=int(len(h)),
           n_observed_baseline=int((h.trojan_nbody_frac >= 0.5).sum()))
for pri in ['bowler', 'flat']:
    ps, em = expected(pri)
    out[pri] = dict(expected=float(ps.sum()), sd=float(np.sqrt((ps * (1 - ps)).sum())), median_posterior_mean_e=float(np.median(em)))
    if pri == 'bowler':
        h['p_trojan_bowler'] = ps
# mass-ratio dependence of the survival fraction for e < 0.2 (baseline eccentricities)
lo = h[h.eccentricity < 0.2]
out['by_mu_e_lt_0p2'] = {f'{a}-{c}': dict(n=int(((lo.mu >= a / 1e3) & (lo.mu < c / 1e3)).sum()),
                                           mean_f=float(lo.trojan_nbody_frac[(lo.mu >= a / 1e3) & (lo.mu < c / 1e3)].mean()))
                         for a, c in [(0, 4), (4, 8), (8, 12), (12, 100)]}
out['corr_mu_f_e_lt_0p2'] = float(np.corrcoef(lo.mu, lo.trojan_nbody_frac)[0, 1])
json.dump(out, open('results/trojan_prior.json', 'w'), indent=1)
h[['source_id', 'p_trojan_bowler']].to_csv('results/trojan_prior.csv', index=False)
print(json.dumps(out, indent=1))
