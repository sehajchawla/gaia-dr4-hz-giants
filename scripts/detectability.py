"""Observational figures of merit for each HZ candidate. Reads results/hz_targets.csv, writes results/detectability.csv.
All quantities use the median DR4 solution. Assumptions are stated inline and in the paper (Sect. 3.5)."""
import numpy as np, pandas as pd
G = 6.674e-11; MSUN = 1.989e30; MJUP = 9.547919e-4 * 1.989e30; MEARTH = 5.972e24; AU = 1.496e11; RJUP = 7.1492e7
h = pd.read_csv('results/hz_targets.csv')
P = h.period.values * 86400; M1 = h.m1_use.values * MSUN; M2 = h.m2_mj.values * MJUP; e = h.eccentricity.values
inc = np.radians(h.inclination.values); sini = np.abs(np.sin(inc))
d = h.dist_pc.values; a = h.a_au.values
out = pd.DataFrame({'source_id': h.source_id, 'gaia_candidate_id': h.gaia_candidate_id})
out['theta_a_mas'] = a / d * 1e3                                   # angular size of the relative semi-major axis (not a projected separation)
out['theta_apo_mas'] = a * (1 + e) / d * 1e3
# reflected-light contrast at quadrature: geometric albedo 0.5, Lambert phase function value 1/pi at alpha=90 deg, R_p = 1 R_J
Ag = 0.5
out['contrast_quad'] = Ag * (RJUP / (a * AU))**2 / np.pi
# stellar RV semi-amplitude induced by the planet, with DR4 inclination
def K(mc, sinI): return (2 * np.pi * G / P)**(1/3) * mc * sinI / (M1 + M2)**(2/3) / np.sqrt(1 - e**2)
out['K_planet_ms'] = K(M2, sini)
# A co-orbital at L4/L5 shares the planet's period. Astrometry and RVs both trace the star's reflex motion, which
# responds to the vector sum of planet and Trojan, so the Trojan is absorbed into the fitted orbit of either. It shows up
# only against the planet's own position (transit time or direct imaging): the reflex orbit is rotated by
# phi = (sqrt(3)/2) m_T / (M_p + m_T) (Ford & Gaudi 2006). On the sky this is phi * theta_a for a 10 M_E Trojan.
mT = 10 * MEARTH
phi = np.sqrt(3) / 2 * mT / (M2 + mT)
out['trojan10_offset_mas'] = phi * out.theta_a_mas
# exomoon: angular planet-moon separation at the prograde stability limit, and the planet's reflex displacement
# for an Earth-mass moon at half that limit (barycentric wobble of the planet image)
am = h.amax_moon_pro_au.values
out['theta_moon_max_mas'] = am / d * 1e3
out['planet_reflex_uas'] = 0.5 * am * (MEARTH / M2) / d * 1e6
# HWO lunar-eclipse reach: Limbach et al. (2026) find habitable Earth-like exomoons detectable out to ~12 pc
out['within_hwo_eclipse_range'] = d < 12
out.to_csv('results/detectability.csv', index=False)
pd.set_option('display.width', 200)
print(out.head(12).round(4).to_string())
print('K_planet median %.1f m/s; Trojan offset median %.3f mas; theta_a median %.1f mas; within 12pc: %d' % (
    np.median(out.K_planet_ms), np.median(out.trojan10_offset_mas), np.median(out.theta_a_mas), out.within_hwo_eclipse_range.sum()))
