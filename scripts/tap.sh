#!/bin/bash
# usage: tap.sh "ADQL" out.csv   -- Gaia archive synchronous TAP query; fails loudly on HTTP or ADQL errors
set -euo pipefail
curl -sS --fail -m 900 "https://gea.esac.esa.int/tap-server/tap/sync" --data-urlencode "REQUEST=doQuery" --data-urlencode "LANG=ADQL" \
     --data-urlencode "FORMAT=csv" --data-urlencode "QUERY=$1" -o "$2"
if head -c 200 "$2" | grep -q "VOTABLE"; then echo "TAP error for $2:"; head -c 600 "$2"; exit 1; fi
