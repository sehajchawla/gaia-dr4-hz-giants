"""Fetch the DR4 tables used by scripts/rv_plan.py and the acceleration count (network; run once, outputs committed):
  data/rvs_stats.csv          all_source_rvs statistics of the candidate hosts
  data/accel.csv, accel_supp.csv  nss_acceleration_astro(_supp) solutions of the candidate hosts
  data/rvs_control_orbits.csv  control sample of stellar binaries: Orbital solutions with parallax > 20 mas and 300 < P < 2000 d
  data/rvs_control_rvs.csv     all_source_rvs statistics of the control sample
Joins of these tables with the candidate table fail on the archive (HTTP 500), so we query by source_id in batches of 100."""
import pandas as pd, subprocess, io, time, os
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'

def q(adql):
    for k in range(5):
        r = subprocess.run(['curl', '-sS', '--fail', '-m', '600', TAP, '--data-urlencode', 'REQUEST=doQuery', '--data-urlencode', 'LANG=ADQL',
                            '--data-urlencode', 'FORMAT=csv', '--data-urlencode', f'QUERY={adql}'], capture_output=True, text=True)
        if r.returncode == 0 and not r.stdout.lstrip().startswith('<'): return pd.read_csv(io.StringIO(r.stdout))
        time.sleep(10 * (k + 1))
    raise RuntimeError(f'TAP query failed: {adql[:120]}')

def by_ids(cols, table, ids):
    ids = sorted(set(int(i) for i in ids)); out = []
    for i in range(0, len(ids), 100):
        out.append(q(f"SELECT {cols} FROM {table} WHERE source_id IN ({','.join(map(str, ids[i:i + 100]))})"))
    return pd.concat(out, ignore_index=True)

RVC = ('source_id, rv_nb_transits, rv_nb_stat_transits_robust, rv_time_duration, rv_std_dev_robust, rv_mean_of_errors_robust, '
       'rv_amplitude_robust, rv_chisq_pvalue, rv_renormalised_gof, rv_uwe_robust, fraction_double_lined, rv_assumed_sb2, grvs_mag, '
       'rv_template_teff, vbroad, radial_velocity_single, radial_velocity_single_error, radial_velocity_sys, has_systemic_rv')
ACC = 'source_id, solution_type, significance, acceleration_ra, acceleration_ra_error, acceleration_dec, acceleration_dec_error, parallax, flags'
if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..')
    ids = pd.read_csv('data/candidates.csv').source_id
    by_ids(RVC, 'gaiadr4.all_source_rvs', ids).to_csv('data/rvs_stats.csv', index=False)
    by_ids(ACC, 'gaiadr4.nss_acceleration_astro', ids).to_csv('data/accel.csv', index=False)
    by_ids(ACC, 'gaiadr4.nss_acceleration_astro_supp', ids).to_csv('data/accel_supp.csv', index=False)
    co = q("SELECT TOP 1500 source_id, period, period_error, eccentricity, inclination, arg_periastron, t_periastron, semi_major_axis, "
           "parallax, mass_function FROM gaiadr4.nss_two_body_orbit WHERE solution_type = 'Orbital' AND parallax > 20 "
           "AND period > 300 AND period < 2000")
    co.to_csv('data/rvs_control_orbits.csv', index=False)
    fm = (co.semi_major_axis / co.parallax) ** 3 / (co.period / 365.25) ** 2
    by_ids('source_id, rv_nb_stat_transits_robust, rv_std_dev_robust, rv_mean_of_errors_robust, fraction_double_lined, rv_assumed_sb2, grvs_mag',
           'gaiadr4.all_source_rvs', co[fm > 0.003].source_id).to_csv('data/rvs_control_rvs.csv', index=False)
