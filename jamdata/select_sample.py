"""Choose which jams to pull entries for, and say what the choice costs.

A full entries pull is tens of GB and days of polite requests, so the sample
has to be picked deliberately. Two sampling frames, answering two different
questions:

  --mode series    every edition of every series with enough history.
                   This is the frame for within-series trends: does a jam's
                   own rating density fall before it dies? Only a within-
                   series comparison holds the jam's audience roughly fixed.

  --mode baseline  a stratified sample across year x size, ranked jams only.
                   This is the control the Ebitengine reading needs: if
                   rating density is drifting down platform-wide, a single
                   jam's decline is not evidence about that jam.

Selection is deterministic (sorted, then evenly spaced within each stratum),
so re-running gives the same sample and the cache stays warm.

    python3 -m jamdata.select_sample --mode series --min-editions 4 --out data/sample.txt
    python3 -m jamdata.select_sample --mode baseline --per-cell 12 --out data/baseline.txt
"""

import argparse
import csv
import datetime as dt
import sys
from collections import defaultdict


def parse_ts(s):
    try:
        return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except (ValueError, TypeError):
        return None

# Ratings only exist where the jam ran a voting round, so unranked jams
# would enter the sample as structural zeros and drag every mean down.
SIZE_BUCKETS = [(5, 15), (16, 40), (41, 100), (101, 400), (401, 10**9)]


def bucket(n):
    for lo, hi in SIZE_BUCKETS:
        if lo <= n <= hi:
            return f"{lo}-{hi if hi < 10**9 else '+'}"
    return None


def evenly(items, k):
    """Take k items spread across the list rather than the first k, so a
    stratum sorted by size is not sampled only from its small end."""
    if k >= len(items):
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["series", "baseline"], required=True)
    ap.add_argument("--jams", default="data/jams.csv")
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--series", default="data/series.csv")
    ap.add_argument("--out", default="data/sample.txt")
    ap.add_argument("--min-editions", type=int, default=4)
    ap.add_argument("--min-submissions", type=int, default=5)
    ap.add_argument("--max-submissions", type=int, default=10**9, help="cap to keep the pull small")
    ap.add_argument("--per-cell", type=int, default=12)
    ap.add_argument("--ranked-only", action="store_true", default=True)
    ap.add_argument("--min-year", type=int, default=2014)
    ap.add_argument("--max-year", type=int, default=0, help="0 = snapshot year")
    ap.add_argument(
        "--settle-days",
        type=int,
        default=60,
        help="drop jams that ended this recently: voting may still be open, so their "
        "rating counts are incomplete and would fake a decline in recent years",
    )
    ap.add_argument("--snapshot", default="", help="YYYY-MM-DD; defaults to today (UTC)")
    args = ap.parse_args(argv)

    snapshot = (
        dt.datetime.strptime(args.snapshot, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
        if args.snapshot
        else dt.datetime.now(dt.timezone.utc)
    )
    max_year = args.max_year or snapshot.year
    cutoff = snapshot - dt.timedelta(days=args.settle_days)

    jams = {r["slug"]: r for r in csv.DictReader(open(args.jams, encoding="utf-8"))}
    dropped = defaultdict(int)

    def eligible(slug):
        j = jams.get(slug)
        if not j:
            return False
        n = int(j["submissions"] or 0)
        if not (args.min_submissions <= n <= args.max_submissions):
            dropped["size"] += 1
            return False
        if args.ranked_only and j["ranked"] != "1":
            dropped["unranked"] += 1
            return False
        ended = parse_ts(j["ended_at"])
        if ended is None:
            dropped["no_date"] += 1
            return False
        # Perpetual/joke jams carry end dates decades out.
        if not (args.min_year <= ended.year <= max_year):
            dropped["out_of_range_year"] += 1
            return False
        if ended > cutoff:
            dropped["still_settling"] += 1
            return False
        return True

    if args.mode == "series":
        series = {r["series_id"]: r for r in csv.DictReader(open(args.series, encoding="utf-8"))}
        eds = defaultdict(list)
        for r in csv.DictReader(open(args.editions, encoding="utf-8")):
            eds[r["series_id"]].append(r)

        chosen, kept_series = [], 0
        for sid, rows in eds.items():
            usable = [r for r in rows if eligible(r["slug"])]
            if len(usable) < args.min_editions:
                continue
            kept_series += 1
            chosen.extend(usable)

        chosen.sort(key=lambda r: (r["series_id"], r["ended_at"]))
        slugs = [r["slug"] for r in chosen]
        status = defaultdict(int)
        for sid in {r["series_id"] for r in chosen}:
            status[series.get(sid, {}).get("status", "?")] += 1
        print(f"{kept_series} series with >={args.min_editions} usable editions", file=sys.stderr)
        for k, v in sorted(status.items(), key=lambda x: -x[1]):
            print(f"  {k}: {v} series", file=sys.stderr)

    else:
        cells = defaultdict(list)
        for slug, j in jams.items():
            if not eligible(slug) or not j["ended_at"]:
                continue
            b = bucket(int(j["submissions"] or 0))
            if b:
                cells[(j["ended_at"][:4], b)].append((int(j["submissions"] or 0), slug))

        slugs = []
        for key in sorted(cells):
            picked = evenly(sorted(cells[key]), args.per_cell)
            slugs.extend(s for _, s in picked)
        years = sorted({k[0] for k in cells})
        print(f"{len(cells)} strata across {len(years)} years ({years[0]}-{years[-1]})", file=sys.stderr)

    slugs = list(dict.fromkeys(slugs))
    if dropped:
        print("\nexcluded (per eligibility check):", file=sys.stderr)
        for k, v in sorted(dropped.items(), key=lambda x: -x[1]):
            print(f"  {k}: {v}", file=sys.stderr)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(slugs) + "\n")

    total_subs = sum(int(jams[s]["submissions"] or 0) for s in slugs)
    # Measured throughput, not the 1 req/s floor: the throttle is a *minimum*
    # interval and itch's own response time sits on top of it. Observed on
    # this crawl: ~2.5 s per jam page, ~10 s per jam for entries+results on a
    # ~650-submission jam, scaling with payload size.
    mins = (len(slugs) * 2.5 + len(slugs) * 2 * 1.6 + total_subs * 0.0065) / 60
    print(f"\n{len(slugs)} jams, {total_subs:,} submissions -> {args.out}", file=sys.stderr)
    print(f"estimated cost: ~{len(slugs)*3} requests, ~{mins/60:.1f} h at measured throughput", file=sys.stderr)
    print(f"  (the 1 req/s floor alone would suggest {len(slugs)*3/3600:.1f} h; it is not the binding cost)", file=sys.stderr)


if __name__ == "__main__":
    main()
