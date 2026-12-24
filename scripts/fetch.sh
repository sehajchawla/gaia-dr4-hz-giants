#!/bin/bash
# Download all inputs. Gaia DR4 via ESA TAP; BL catalogues via VizieR (Harvard mirror; swap to vizier.cds.unistra.fr if preferred).
set -e; T=scripts/tap.sh; J="JOIN gaiadr4.gaia_exoplanet_candidates AS e ON"
$T "SELECT * FROM gaiadr4.gaia_exoplanet_candidates" data/candidates.csv
$T "SELECT o.source_id, o.solution_id, o.solution_type, o.significance, o.period, o.period_error, o.eccentricity, o.eccentricity_error, o.inclination, o.inclination_error, o.semi_major_axis, o.semi_major_axis_error, o.t_periastron, o.arg_periastron, o.pos_ascending_node, o.parallax, o.parallax_error, o.pmra AS pmra_orb, o.pmdec AS pmdec_orb, o.ra, o.dec, o.flags, o.gof, o.astrometric_n_good_obs_al, o.mass_function FROM gaiadr4.nss_two_body_orbit AS o $J o.source_id=e.source_id" data/orbits.csv
$T "SELECT m.* FROM gaiadr4.nss_masses AS m $J m.source_id=e.source_id" data/masses.csv
# Solutions for some (mostly bright) sources were published only in the *_supp tables (DR4 known issues)
$T "SELECT o.source_id, o.solution_id, o.solution_type, o.significance, o.period, o.period_error, o.eccentricity, o.eccentricity_error, o.inclination, o.inclination_error, o.semi_major_axis, o.semi_major_axis_error, o.t_periastron, o.arg_periastron, o.pos_ascending_node, o.parallax, o.parallax_error, o.pmra AS pmra_orb, o.pmdec AS pmdec_orb, o.ra, o.dec, o.flags, o.gof, o.astrometric_n_good_obs_al, o.mass_function FROM gaiadr4.nss_two_body_orbit_supp AS o $J o.source_id=e.source_id" data/orbits_supp.csv
$T "SELECT m.* FROM gaiadr4.nss_masses_supp AS m $J m.source_id=e.source_id" data/masses_supp.csv
$T "SELECT g.source_id, g.ra, g.dec, g.l, g.b, g.parallax, g.parallax_error, g.pmra, g.pmdec, g.ruwe, g.phot_g_mean_mag, g.bp_rp, g.radial_velocity, g.teff, g.logg, g.mh FROM gaiadr4.gaia_source AS g $J g.source_id=e.source_id" data/gsource.csv
$T "SELECT a.source_id, a.teff_gspphot, a.logg_gspphot, a.mh_gspphot, a.radius_flame, a.lum_flame, a.lum_flame_lower, a.lum_flame_upper, a.mass_flame, a.age_flame, a.age_flame_lower, a.age_flame_upper, a.evolstage_flame, a.flags_flame FROM gaiadr4.ap_xp AS a $J a.source_id=e.source_id" data/apxp.csv
$T "SELECT v.source_id, v.strict_sample, v.gold_sample, v.tier, v.p_dark, v.c_bright, v.m2_dark, v.dbic_k1_hp, v.white_dwarf_candidate, v.m1_origin FROM gaiadr4.nss_orbital_alternative_validation_criteria_k1_a0 AS v $J v.source_id=e.source_id" data/validation.csv
$T "SELECT s.source_id, s.astro_scanangle_ampl35_over_error FROM gaiadr4.spurious_signal AS s $J s.source_id=e.source_id" data/spurious.csv
$T "SELECT g.source_id, g.ipd_frac_multi_peak FROM gaiadr4.gaia_source AS g $J g.source_id=e.source_id" data/ipd.csv
V=https://vizier.cfa.harvard.edu/viz-bin/asu-tsv
curl -s "$V?-source=J/MNRAS/498/5720&-out.max=unlimited&-out=GaiaDR2,RA_ICRS,DE_ICRS,Plx,Gmag,Target,InstT,Offset-arcmin,min-detec-EIRP,Price-target?" -o data/bl_wlodarczyk2020.tsv
curl -s "$V?-source=J/PASP/129/E4501&-out.max=unlimited&-out.all" -o data/bl_isaacson2017.tsv
# parent sample for the occurrence-rate estimate (FGK-colour stars within 100 pc above a lower main-sequence bound)
$T "SELECT source_id, phot_g_mean_mag, bp_rp, parallax, parallax_error FROM gaiadr4.gaia_source WHERE parallax > 10 AND parallax_over_error > 10 AND bp_rp BETWEEN 0.40 AND 2.0 AND phot_g_mean_mag + 5*LOG10(parallax/100) > 3*bp_rp + 0.5" data/parent_100pc.csv
python3 scripts/fetch_known.py
python3 scripts/fetch_rv_calib.py
# orbit correlation vectors and Thiele-Innes elements (used for correlated Monte Carlo draws; see scripts/check_corr.py)
Q="o.source_id, o.solution_id, o.solution_type, o.bit_index, o.correlations, o.ra_error, o.dec_error, o.parallax_error, o.pmra_error, o.pmdec_error, o.a_thiele_innes, o.a_thiele_innes_error, o.b_thiele_innes, o.b_thiele_innes_error, o.f_thiele_innes, o.f_thiele_innes_error, o.g_thiele_innes, o.g_thiele_innes_error, o.eccentricity_error, o.period_error, o.t_periastron_error, o.astrometric_jitter, o.rv_used, o.original_solution_types"
$T "SELECT $Q FROM gaiadr4.nss_two_body_orbit AS o $J o.source_id=e.source_id" data/orbits_corr.csv
$T "SELECT $Q FROM gaiadr4.nss_two_body_orbit_supp AS o $J o.source_id=e.source_id" data/orbits_corr_supp.csv
# DR4 adopted extinctions (GSP-Phot), for comparison with the 3D map only
$T "SELECT g.source_id, g.ag, g.ebpminrp, g.extinction_origin FROM gaiadr4.gaia_source AS g $J g.source_id=e.source_id" data/extinction.csv
# DR4 solutions refitted with published RV orbits (Sozzetti et al. 2026)
$T "SELECT r.* FROM gaiadr4.rv_constrained_single_systems AS r" data/rv_constrained_single.csv
$T "SELECT r.* FROM gaiadr4.rv_constrained_multiple_systems AS r" data/rv_constrained_multiple.csv
# 3D-map extinctions (Vergely et al. 2022, VizieR); HARPS RVs (Perdelwitz et al. 2024 database) and Gaia cone searches are fetched by
# scripts/archival_rv.py and scripts/wide_companions.py on their first run
python3 scripts/extinction.py
# data/harpsn_sozzetti2026.csv is transcribed by hand from Table A.1 of Sozzetti et al. (2026)
# RVS statistics, acceleration solutions and the RVS control sample (batched by source_id; see the script)
python3 scripts/fetch_rvs.py
# epoch astrometry of the HZ planets is fetched by scripts/epoch_refit.py and scripts/alias_window.py on their first run
