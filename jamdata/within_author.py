"""Within-author test: when the same person got more attention than usual,
did they come back more often?

The regression discontinuity this project originally planned is not
implementable. It assumed itch's "minimum ratings to be ranked" threshold
was in force; in the data it is not. Across the 395 jams with a clean
ranked/unranked split by rating count, 391 have the highest *unranked*
entry sitting at exactly 0 ratings, and ranked entries start at 1. The only
discontinuity is between no ratings and any ratings, and receiving zero
ratings is nothing like random assignment.

Author fixed effects are the strongest design left. Every author-invariant
explanation -- how committed they are, how sociable, how good, how much free
time -- is differenced out, because each author is compared only against
themselves. What remains is: in the years this person happened to get more
ratings than their own average, were they more likely to enter again?

That is still not an experiment. Within-author variation in ratings received
is partly variation in how good that year's entry was, and a person having a
good year may return for reasons other than the attention. Controlling on
the jam's own score absorbs some of that; the estimate should be read as an
upper bound on the attention effect, not a clean one.

    python3 -m jamdata.within_author --panel data/panel.csv
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict

csv.field_size_limit(10**9)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def demeaned_slope(pairs):
    """OLS slope through author-demeaned (x, y), i.e. the fixed-effects
    estimate. Returns slope, n, and the pooled slope for contrast."""
    by_author = defaultdict(list)
    for aid, x, y in pairs:
        by_author[aid].append((x, y))

    num = den = 0.0
    used = 0
    for aid, obs in by_author.items():
        if len(obs) < 2:
            continue  # a single observation contributes nothing after demeaning
        mx = statistics.mean(o[0] for o in obs)
        my = statistics.mean(o[1] for o in obs)
        for x, y in obs:
            dx = x - mx
            num += dx * (y - my)
            den += dx * dx
            used += 1
    return (num / den if den else float("nan")), used, len(by_author)


def two_var_within(obs):
    """Within-author OLS of y on (attention, score). Solves the 2x2 normal
    equations on author-demeaned columns."""
    by_author = defaultdict(list)
    for aid, x, y, z in obs:
        by_author[aid].append((x, y, z))

    sxx = sxz = szz = sxy = szy = 0.0
    used = 0
    for _, rows in by_author.items():
        if len(rows) < 2:
            continue
        mx = statistics.mean(r[0] for r in rows)
        my = statistics.mean(r[1] for r in rows)
        mz = statistics.mean(r[2] for r in rows)
        for x, y, z in rows:
            dx, dy, dz = x - mx, y - my, z - mz
            sxx += dx * dx
            sxz += dx * dz
            szz += dz * dz
            sxy += dx * dy
            szy += dz * dy
            used += 1
    det = sxx * szz - sxz * sxz
    if det == 0:
        return float("nan"), float("nan"), used
    return (sxy * szz - szy * sxz) / det, (szy * sxx - sxy * sxz) / det, used


def bootstrap_ci(pairs, n_boot=400, seed=0):
    """Resample whole authors, not rows: observations from one author are
    not independent, and row-level resampling would understate the interval."""
    import random

    rng = random.Random(seed)
    by_author = defaultdict(list)
    for aid, x, y in pairs:
        by_author[aid].append((x, y))
    authors = [a for a, v in by_author.items() if len(v) >= 2]
    if len(authors) < 50:
        return (float("nan"), float("nan"))

    ests = []
    for _ in range(n_boot):
        sample = []
        for i in range(len(authors)):
            a = authors[rng.randrange(len(authors))]
            # relabel so the same author drawn twice acts as two clusters
            for x, y in by_author[a]:
                sample.append((f"{a}#{i}", x, y))
        est, _, _ = demeaned_slope(sample)
        ests.append(est)
    ests.sort()
    return ests[int(0.025 * len(ests))], ests[int(0.975 * len(ests))]


def pooled_slope(pairs):
    xs = [p[1] for p in pairs]
    ys = [p[2] for p in pairs]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", default="data/panel.csv")
    ap.add_argument("--min-obs", type=int, default=2, help="author must appear this many times")
    args = ap.parse_args(argv)

    with open(args.panel, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Ratings received scale with jam size, so raw counts are not comparable
    # across an author's appearances in different jams. Use the entry's rank
    # within its own jam's rating distribution instead: 0 = fewest ratings in
    # that jam, 1 = most. Within-author variation in this is variation in
    # relative attention, which is what the hypothesis is about.
    by_jam = defaultdict(list)
    for r in rows:
        rc = _f(r["rating_count"])
        if rc is not None:
            by_jam[r["jam_id"]].append(rc)
    pct = {}
    for jid, vals in by_jam.items():
        s = sorted(vals)
        pct[jid] = s

    def percentile_of(jid, v):
        s = pct[jid]
        if len(s) < 2:
            return None
        lo = sum(1 for x in s if x < v)
        hi = sum(1 for x in s if x <= v)
        return ((lo + hi) / 2) / len(s)

    pairs = []
    for r in rows:
        rc = _f(r["rating_count"])
        if rc is None:
            continue
        p = percentile_of(r["jam_id"], rc)
        if p is None:
            continue
        pairs.append((r["author_id"], p, float(r["returned_next"])))

    if not pairs:
        print("no usable rows", file=sys.stderr)
        return 1

    fe, used, n_authors = demeaned_slope(pairs)
    pooled = pooled_slope(pairs)
    repeat = sum(1 for _, v in defaultdict(list, {}).items()) or 0

    counts = defaultdict(int)
    for aid, _, _ in pairs:
        counts[aid] += 1
    repeat = sum(1 for v in counts.values() if v >= 2)

    print(f"author-edition rows: {len(pairs)}")
    print(f"distinct authors: {n_authors}  (repeat authors contributing to FE: {repeat})")
    print(f"rows used by the fixed-effects estimate: {used}\n")

    print("effect of moving from the least- to the most-rated entry in a jam,")
    print("on the probability of entering the next edition:\n")
    print(f"  pooled (between + within authors): {pooled:+.1%}")
    print(f"  within-author (fixed effects):     {fe:+.1%}")
    print()
    if pooled != 0:
        share = fe / pooled
        print(f"  the within-author estimate is {share:.0%} of the pooled one.")
        if share < 0.35:
            print("  Most of the pooled association is between-author sorting:")
            print("  people who get attention are people who come back anyway.")
        elif share > 0.7:
            print("  The association is mostly within-person, which is what the")
            print("  hypothesis needs: the same person responds to attention.")
        else:
            print("  Roughly half the pooled association is between-author sorting.")

    ci = bootstrap_ci(pairs)
    print(f"  95% CI on the within-author estimate (author-clustered bootstrap): "
          f"{ci[0]:+.1%} to {ci[1]:+.1%}")

    # Same estimate with the jam's own score held fixed as a second regressor.
    # Residualising x on score and rerunning a one-variable fit does NOT work
    # here: it shrinks var(x) without shrinking cov(x, y) proportionally, so
    # the slope inflates for purely mechanical reasons. Fit both together.
    scored = []
    for r in rows:
        rc, sc = _f(r["rating_count"]), _f(r["score"])
        if rc is None or sc is None:
            continue
        p = percentile_of(r["jam_id"], rc)
        if p is not None:
            scored.append((r["author_id"], p, float(r["returned_next"]), sc))
    if len(scored) > 1000:
        b_att, b_score, used2 = two_var_within(scored)
        print(f"\nwith the jam's own score as a second within-author regressor (n={used2}):")
        print(f"  attention: {b_att:+.1%}    score: {b_score:+.1%} per point")


if __name__ == "__main__":
    raise SystemExit(main())
