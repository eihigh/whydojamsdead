#!/bin/sh
# Full series-frame collection, chained after whatever pull is already running.
#
# The wait uses a bracketed pattern: `pgrep -f "[p]ython3"` matches the string
# "python3" in other processes' command lines, but this script's own command
# line contains the literal "[p]ython3", which the pattern does not match. A
# plain `pgrep -f python3 ...` matches the waiting shell itself and spins
# forever -- that bug silently skipped an entire pull earlier in this project.
set -e
cd "$(dirname "$0")"

while pgrep -f "[p]ython3 -m jamdata.scrape" >/dev/null; do sleep 20; done
echo "=== prior pull finished, starting series frame $(date -u +%H:%M:%SZ) ==="

python3 -m jamdata.scrape_jam_pages \
    --slug-file data/sample_series.txt --min-submissions 0 --out data/jam_pages.csv
echo "=== jam pages resolved $(date -u +%H:%M:%SZ) ==="

python3 -m jamdata.scrape_entries --jam-pages data/jam_pages.csv
echo "=== entries pulled $(date -u +%H:%M:%SZ) ==="

python3 -m jamdata.build_series --jams data/jams.csv --snapshot 2026-08-16
python3 -m jamdata.rating_metrics
python3 -m jamdata.build_panel
echo "=== derived tables rebuilt $(date -u +%H:%M:%SZ) ==="
