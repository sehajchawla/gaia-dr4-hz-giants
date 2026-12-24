#!/bin/bash
# Full, deterministic reproduction of every number, table and figure in the paper.
# Inputs: data/ (downloaded once by `bash scripts/fetch.sh`). The copies used for the paper are committed, except the 66 MB
# Breakthrough Listen catalog data/bl_wlodarczyk2020.tsv, which is fetched below if it is missing, and the DR4 epoch astrometry
# (data/epoch_astrometry/, ~100 MB), which scripts/epoch_refit.py fetches on its first run.
# Star names (data/catalog_names.csv) come from `python3 scripts/fetch_names.py`, run after the first analysis pass.
set -euo pipefail; cd "$(dirname "$0")"
PY="python3 -W ignore"
rm -rf results/variants                                  # every variant is regenerated below
[ -s data/bl_wlodarczyk2020.tsv ] || curl -sS --fail "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/MNRAS/498/5720&-out.max=unlimited&-out=GaiaDR2,RA_ICRS,DE_ICRS,Plx,Gmag,Target,InstT,Offset-arcmin,min-detec-EIRP,Price-target?" -o data/bl_wlodarczyk2020.tsv
python3 -c "import sys,platform,numpy,pandas,scipy,rebound,astropy,matplotlib,json; json.dump({'platform':platform.platform(),'machine':platform.machine(),'python':sys.version.split()[0],'numpy':numpy.__version__,'pandas':pandas.__version__,'scipy':scipy.__version__,'rebound':rebound.__version__,'astropy':astropy.__version__,'matplotlib':matplotlib.__version__},open('results/versions.json','w'),indent=1)"
[ -s data/extinction_vergely.csv ] || $PY scripts/extinction.py   # 3D-map extinction (network, ~1 h; committed copy used)
$PY scripts/check_corr.py > /dev/null                    # verifies the parameter order of the DR4 correlation vectors
$PY scripts/analysis.py --nmc 2000 --seed 1            # baseline Monte Carlo -> results/sample.csv, hz_targets.csv, summary.json
$PY scripts/validate_known.py                           # DR4 vs literature orbits -> validation_known.csv / validation_summary.json
$PY scripts/bl_crossmatch.py > /dev/null                 # Breakthrough Listen coverage (adds columns to hz_targets.csv)
$PY scripts/rv_constrained.py > /dev/null                # HZ planets with DR4 RV-constrained solutions
$PY scripts/archival_rv.py > /dev/null                   # archival HARPS RVs (Perdelwitz et al. 2024 database, fetched once) vs DR4 orbits
$PY scripts/wide_companions.py > /dev/null               # co-moving companions within 10,000 au (cone searches out to 20,000 au, fetched once)
$PY scripts/trojan_nbody.py 10000 results/hz_targets.csv # Trojan N-body, 1e4 orbits (~10 min on 4 cores)
$PY scripts/detectability.py > /dev/null                 # -> results/detectability.csv
$PY scripts/rv_plan.py > /dev/null                       # RV follow-up plan and RVS luminous-companion test
$PY scripts/epoch_refit.py > /dev/null                   # refit of the DR4 epoch astrometry for P > 1400 d (epoch data fetched once)
$PY scripts/alias_window.py > /dev/null                  # per-source spectral-window alias check
$PY scripts/nbody_extended.py all                        # multi-planet, 1e5-orbit and moon N-body checks (~2.5 h on 4 cores)
$PY scripts/nbody_extended.py moonsdist                  # moon loss-criterion comparison (~45 min on 4 cores)
for k in 1 2; do $PY scripts/trojan_nbody.py 10000 results/hz_targets.csv $k; done   # Trojan starting-phase test (~3 min each)
$PY scripts/sensitivity.py                               # variants incl. eccentricity modes -> results/sensitivity.csv
for v in ecc_rvknown ecc_ls; do $PY scripts/trojan_nbody.py 10000 results/variants/$v/hz_targets.csv; done
$PY scripts/trojan_prior.py
$PY scripts/occurrence.py > /dev/null                    # completeness-corrected occurrence rate
$PY scripts/make_table.py; $PY scripts/figures.py; $PY scripts/make_numbers.py
(cd paper && latexmk -pdf -interaction=nonstopmode -quiet ms.tex)
# the generated LaTeX must not contain control characters (e.g. from a non-raw Python string)
! grep -lP '[\t\r\x07\x08\x0b\x0c]' paper/numbers.tex paper/table_*.tex
