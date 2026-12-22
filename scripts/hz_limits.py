"""Kopparapu et al. (2014) habitable-zone flux limits, shared by the analysis scripts."""
import numpy as np
KOPP = {
    'recent_venus':    (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15),
    'runaway_gh':      (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
    'runaway_gh_0p1':  (0.990, 1.209e-4, 1.404e-8, -7.418e-12, -1.713e-15),
    'max_greenhouse':  (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16),
    'early_mars':      (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16),
}
def seff(kind, teff):
    s, a, b, c, d = KOPP[kind]
    t = np.clip(teff, 2600, 7200) - 5780.0
    return s + a*t + b*t**2 + c*t**3 + d*t**4
