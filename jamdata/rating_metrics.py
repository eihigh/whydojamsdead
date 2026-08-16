"""Per-edition rating metrics, comparable across jams of different sizes.

Raw ratings-per-entry is not comparable between jams and barely comparable
between editions of the same jam. In a jam where participants mostly rate
each other, ratings-per-entry is pinned to the participant count, so it
falls when the jam shrinks whether or not anything about attention changed
-- this is exactly what Ebitengine Game Jam 2022-2024 looks like, where
ratings-per-entry halved while the share of fellow participants who rated
you actually rose.

The metrics here separate those:

  per_entry   mean ratings received.
  density     per_entry / (n_entries - 1). "What share of the other entrants
              rated you."
  given       sum(coolness) / n_entries. How many entries the average
              participant rated. This is the effort measure, and unlike the
              two above it is not mechanically tied to jam size.
  effort_ratio  given / min(n-1, TYPICAL_EFFORT). Fraction of the achievable
              rating effort actually spent, in whichever regime the jam is in.
  closure     sum(coolness) / sum(rating_count). Share of ratings that came
              from inside the jam. ~1.0 is a closed loop with no outside
              audience; low means outsiders are playing.
  zero_share  share of entries nobody rated. THE literal reading of the
              hypothesis -- a mean of 10 hides an entry with 0.
  p10         10th-percentile ratings: what the unluckiest entrants got.
  gini        concentration of attention across entries. Rises when a few
              entries soak up the ratings, even if the mean holds.

**Neither per_entry nor density is scale-free, and they fail in opposite
directions.** A participant rates on the order of 20 entries no matter how
big the jam is, so:

  - in a *small* jam (n-1 below that), per_entry is capped by the jam's own
    size. It falls when the jam shrinks even if everyone still rates
    everything. Use density, which measures the fraction of that cap reached.
  - in a *large* jam, the cap never binds and density collapses to roughly
    1/n -- GMTK 2026 has density 0.002 only because 10,365 entries exist.
    Use per_entry.

`cap_binds` flags which regime an edition is in. `effort_ratio` handles both
and is the column to use when pooling jams of different sizes.

`coolness` is itch's karma for rating others; itch documents it as rising
when you rate, not as an exact count, so `given` and `closure` are
approximations. Their sums track rating totals within a few percent on the
jams checked so far.

`coolness` is itch's karma for rating others; itch documents it as rising
when you rate, not as an exact count, so closure is an approximation. Its
sums track rating totals within a few percent on the jams checked so far.

    python3 -m jamdata.rating_metrics --out data/edition_metrics.csv
"""

import argparse
import csv
import datetime as dt
import statistics
import sys
from collections import defaultdict

csv.field_size_limit(10**9)

# Ratings the average participant gives when jam size is not the constraint.
# Measured, not guessed: median `given` across stratified-sample editions
# that actually ran participant voting and where the cap does not bind.
# Re-run `analyze ratings` and update this if the sample changes -- every
# effort_ratio scales inversely with it.
TYPICAL_EFFORT = 12.5

FIELDS = [
    "series_id",
    "edition_index",
    "jam_id",
    "slug",
    "ended_at",
    "year",
    "ranked",
    "voting_days",
    "n_entries",
    "has_voting",
    "total_ratings",
    "per_entry",
    "density",
    "given",
    "effort_ratio",
    "cap_binds",
    "cohort_ratio",
    "closure",
    "zero_share",
    "p10",
    "median_ratings",
    "gini",
]


def gini(xs):
    xs = sorted(xs)
    n = len(xs)
    total = sum(xs)
    if n == 0 or total == 0:
        return ""
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    return round((2 * cum) / (n * total) - (n + 1) / n, 4)


def percentile(xs, q):
    if not xs:
        return ""
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def parse_any(s):
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt)
        except (ValueError, TypeError):
            continue
    return None


COHORT_BUCKETS = [(5, 40), (41, 120), (121, 400), (401, 10**9)]


def cohort_key(n, year):
    for lo, hi in COHORT_BUCKETS:
        if lo <= n <= hi:
            return (year, f"{lo}-{hi if hi < 10**9 else '+'}")
    return None


def add_cohort_ratio(rows, min_cell=5):
    """given, divided by the median `given` of same-year same-size editions.

    TYPICAL_EFFORT is a single global constant, and it moved 13.6 -> 12.0 ->
    10.2 as the sample widened, dragging every effort_ratio with it. It also
    hides that the platform trend is not uniform: between 2022 and 2026 the
    5-40 entry cohort fell 16% while the 401+ cohort was flat. Benchmarking
    each edition against its own year and size cohort removes both problems,
    and turns "ratings fell" into the question that matters -- did this jam
    fall relative to comparable jams, or with them?
    """
    groups = defaultdict(list)
    for r in rows:
        k = cohort_key(r["n_entries"], r["year"])
        if k and r["has_voting"]:
            groups[k].append(r["given"])

    medians = {k: statistics.median(v) for k, v in groups.items() if len(v) >= min_cell}
    for r in rows:
        k = cohort_key(r["n_entries"], r["year"])
        m = medians.get(k)
        r["cohort_ratio"] = round(r["given"] / m, 3) if (m and r["has_voting"]) else ""
    return rows


def compute(entries_by_jam, jam_meta):
    rows = []
    for jam_id, ents in entries_by_jam.items():
        meta = jam_meta.get(jam_id, {})
        rc = [int(e["rating_count"] or 0) for e in ents]
        cool = [int(e["coolness"] or 0) for e in ents]
        n = len(rc)
        total = sum(rc)
        if n == 0:
            continue

        end = parse_any(meta.get("end_date", "")) or parse_any(meta.get("ended_at", ""))
        vote_end = parse_any(meta.get("voting_end_date", ""))

        rows.append(
            {
                "series_id": meta.get("series_id", ""),
                "edition_index": meta.get("edition_index", ""),
                "jam_id": jam_id,
                "slug": meta.get("slug", ""),
                "ended_at": meta.get("ended_at", ""),
                "year": end.year if end else "",
                "ranked": meta.get("ranked", ""),
                "voting_days": (vote_end - end).days if (vote_end and end) else "",
                "n_entries": n,
                # A jam can carry itch's "Ranked" flag while being judged by a
                # jury or the host, with no participant voting at all. Every
                # entry then has rating_count 0 -- which reads as "nobody
                # played it" and is nothing of the kind. ~6% of Ranked
                # editions in the stratified sample are like this. Always
                # filter on this column before touching any rating metric.
                "has_voting": int(total > 0),
                "total_ratings": total,
                "per_entry": round(total / n, 3),
                # Undefined for a one-entry jam: there are no peers to rate you.
                "density": round(total / n / (n - 1), 4) if n > 1 else "",
                "given": round(sum(cool) / n, 3),
                "effort_ratio": round(sum(cool) / n / min(n - 1, TYPICAL_EFFORT), 4) if n > 1 else "",
                "cap_binds": int(n - 1 < TYPICAL_EFFORT),
                "closure": round(sum(cool) / total, 4) if total else "",
                "zero_share": round(sum(1 for v in rc if v == 0) / n, 4),
                "p10": percentile(rc, 0.10),
                "median_ratings": statistics.median(rc),
                "gini": gini(rc),
            }
        )
    return rows


def load(entries_path, editions_path, jam_pages_path, jams_path):
    by_jam = defaultdict(list)
    with open(entries_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_jam[r["jam_id"]].append(r)

    slug_to_id = {}
    meta_by_id = {}
    with open(jam_pages_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["jam_id"]:
                slug_to_id[r["slug"]] = r["jam_id"]
                meta_by_id[r["jam_id"]] = dict(r)

    ranked = {}
    try:
        with open(jams_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ranked[r["slug"]] = r["ranked"]
    except FileNotFoundError:
        pass

    try:
        with open(editions_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                jid = slug_to_id.get(r["slug"])
                if jid and jid in meta_by_id:
                    meta_by_id[jid].update(
                        {
                            "series_id": r["series_id"],
                            "edition_index": r["edition_index"],
                            "ended_at": r["ended_at"],
                            "ranked": r["ranked"],
                        }
                    )
    except FileNotFoundError:
        print("no editions.csv; series columns will be blank", file=sys.stderr)

    for jid, m in meta_by_id.items():
        m.setdefault("ranked", ranked.get(m.get("slug", ""), ""))

    return by_jam, meta_by_id


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--jams", default="data/jams.csv")
    ap.add_argument("--out", default="data/edition_metrics.csv")
    args = ap.parse_args(argv)

    by_jam, meta = load(args.entries, args.editions, args.jam_pages, args.jams)
    rows = add_cohort_ratio(compute(by_jam, meta))
    rows.sort(key=lambda r: (r["series_id"], str(r["ended_at"])))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} edition metrics -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
