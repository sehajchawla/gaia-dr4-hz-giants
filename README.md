# Habitable-zone giant-planet candidates with astrometric masses from Gaia DR4: exomoon and Trojan targets

[![arXiv](https://img.shields.io/badge/arXiv-2612.47295-b31b1b.svg)](https://arxiv.org/abs/2612.47295)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25757461.svg)](https://doi.org/10.5281/zenodo.25757461)

Paper: Chawla & Dubey (2026), [arXiv:2612.47295](https://arxiv.org/abs/2612.47295), submitted to AJ.

Manuscript (AASTeX): `paper/ms.tex` → `paper/ms.pdf`. Every number derived from our results that the text
quotes is a macro in `paper/numbers.tex`, written by `scripts/make_numbers.py` from the files in `results/` (literature values
and fixed model parameters are typed in the text). The tables
(`paper/table_*.tex`) and figures (`figures/`) are also generated.

## Reproducing the paper

```
bash scripts/fetch.sh            # optional: re-download inputs (Gaia TAP, NASA Exoplanet Archive, VizieR)
python3 scripts/fetch_names.py   # optional: HIP/Tycho names for the HZ hosts (needs results/hz_targets.csv)
./run_all.sh                     # full analysis, ~1.5-2 h on 4 cores (N-body dominates)
```

`data/` holds the inputs used for the paper, except the 66 MB Wlodarczyk-Sroka et al. (2020) catalog, which `run_all.sh`
downloads if it is missing. The NASA Exoplanet Archive is a live table, so a fresh download can differ. Software versions are written to `results/versions.json`. All random draws use fixed seeds and all
inputs are sorted by `source_id` before use, so the output does not depend on download order.

## Input scripts (network; run by `fetch.sh`, not by `run_all.sh`)

`fetch_known.py` (NASA Exoplanet Archive parameters for known DR4 hosts, `data/nasa_known_all.csv`), `fetch_rv_calib.py`
(RV giants for the recovery calibration, `data/rv_giants_100pc.csv`), `fetch_names.py` (HIP/Tycho names) and
`fetch_bib_meta.py` (bibliography metadata) and `fetch_rvs.py` (DR4 RVS statistics of the hosts and of a control sample of stellar binaries, and the acceleration solutions; `data/rvs_*.csv`, `data/accel*.csv`). `fetch_simbad.py` is an unused alternative to `fetch_names.py`.

## Pipeline (`run_all.sh`, in run order)

| script | purpose | main output |
|---|---|---|
| `check_corr.py` | verifies the parameter order of the DR4 `correlations` vectors | `corr_check.json` |
| `analysis.py` | selection, stellar parameters, Monte Carlo masses/HZ/moon limits, tiers, ranking | `results/sample.csv`, `hz_targets.csv`, `summary.json` |
| `validate_known.py` | DR4 vs literature orbits | `validation_known.csv`, `validation_summary.json` |
| `bl_crossmatch.py` | Breakthrough Listen coverage | columns in `hz_targets.csv` |
| `rv_constrained.py` | HZ planets that also have a DR4 astrometry+RV solution | `rv_constrained.csv` |
| `archival_rv.py` | archival HARPS RVs (Trifonov et al. 2020; Perdelwitz et al. 2024 update) against the DR4 orbits (network, cached) | `archival_rv.csv` |
| `wide_companions.py` | co-moving companions within 10 000 au (El-Badry et al. 2021 criteria; network, cached) | `wide_companions.csv` |
| `trojan_nbody.py` | L4/L5 test particles, 10^4 orbits | `trojan_nbody_frac` in `hz_targets.csv` |
| `detectability.py` | angular sizes, contrast, RV amplitude, sky offset of the planet caused by a Trojan | `detectability.csv` |
| `rv_plan.py` | RV observing plan, and the RVS luminous-companion test calibrated by injecting 80 MJ companions | `rv_plan.csv`, `rvs_test.csv`, `rv_plan.json` |
| `epoch_refit.py` | refit of the DR4 epoch astrometry of the candidates with P > 1400 d: profile lower limit on P and period posterior (network on first run; ~100 MB cached in `data/epoch_astrometry/`, not committed) | `epoch_refit.csv`, `epoch_refit.json` |
| `alias_window.py` | per-source spectral-window alias check | `alias_window.csv`, `alias_window.json` |
| `nbody_extended.py` | multi-planet and 10^5-orbit Trojan runs; moon-stability check over several sets of starting phases, and a test of the moon loss criterion | `nbody_multi/long/moons.csv`, `nbody_moons_dist.csv` |
| `trojan_nbody.py` (phase seeds 1, 2) | Trojan runs with further random starting phases | `trojan_phase_1.csv`, `trojan_phase_2.csv` |
| `sensitivity.py` | analysis under alternative assumptions; Monte Carlo seeds | `sensitivity.csv`, `variants/`, `seeds.json` |
| `trojan_prior.py` | expected Trojan-stable count under the Bowler et al. (2026) eccentricity prior | `trojan_prior.json` |
| `occurrence.py` | completeness model, period slices, occurrence rates | `occurrence.json`, `rv_recovery.csv`, `completeness_grid.csv` |
| `make_table.py`, `figures.py`, `make_numbers.py` | paper tables, figures and number macros | `paper/`, `figures/` |

The machine-readable table `results/table_mrt.txt` (AAS MRT format, with a byte-by-byte header giving units and descriptions) lists every DR4 planet candidate with p_planet > 0.5, the ranked HZ sample first.

`extinction.py` (run by `run_all.sh` only if its cached output is missing) integrates the Vergely et al. (2022) 3D dust map along each sight line (network; cached in
`data/extinction_vergely.csv`). `data/harpsn_sozzetti2026.csv` is transcribed by hand from Table A.1 of Sozzetti et al. (2026).

## Citation and archive

Authors: Sehaj Hitesh Chawla (ORCID 0009-0009-6806-8566), Independent Researcher, Chicago, IL, USA; Dwaipayan Dubey (ORCID 0000-0002-7033-209X), Universitäts-Sternwarte, LMU München, and Exzellenzcluster Origins, Garching, Germany.
License: MIT. Citation metadata are in `CITATION.cff` and `.zenodo.json`. Archived on Zenodo: v1.0.0, doi:10.5281/zenodo.25757462 (all versions: doi:10.5281/zenodo.25757461).

If you use this code or catalog, please cite the paper and, for the code or catalog itself, the Zenodo archive:

```bibtex
@ARTICLE{Chawla2026,
       author = {{Chawla}, Sehaj Hitesh and {Dubey}, Dwaipayan},
        title = "{Habitable-zone Giant-planet Candidates with Astrometric Masses from Gaia DR4: Targets for Exomoon and Trojan Searches}",
      journal = {arXiv e-prints},
         year = 2026,
        month = dec,
          eid = {arXiv:2612.47295},
          doi = {10.48550/arXiv.2612.47295},
archivePrefix = {arXiv},
       eprint = {2612.47295},
 primaryClass = {astro-ph.EP},
         note = {Submitted to AJ}
}

@SOFTWARE{Chawla2026code,
       author = {{Chawla}, Sehaj Hitesh and {Dubey}, Dwaipayan},
        title = "{Code and catalog for: Habitable-zone Giant-planet Candidates with Astrometric Masses from Gaia DR4}",
         year = 2026,
    publisher = {Zenodo},
      version = {v1.0.0},
          doi = {10.5281/zenodo.25757462}
}
```

Literature last checked on 31 Dec 2026 (arXiv, GitHub, journals); related DR4 work is cited in the paper.
