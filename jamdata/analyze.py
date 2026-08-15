"""Descriptive checks, stdlib only.

Deliberately not a regression. The point is to see whether the association
survives the two crudest controls -- jam size and submission quality -- as
stratified cross-tabs, before anyone fits a model to it. If the signal is
not visible here, it is unlikely to be real; if it is, the modelling stage
(pip install statsmodels lifelines) has something to explain.

    python3 -m jamdata.analyze series   # organiser-exit vs jam-death
    python3 -m jamdata.analyze panel    # return rate by attention received
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict

csv.field_size_limit(10**9)


def _f(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def quantile_bins(values, n):
    """Return n-1 cut points splitting sorted values into n equal groups."""
    vs = sorted(values)
    if not vs:
        return []
    return [vs[int(len(vs) * i / n)] for i in range(1, n)]


def bin_of(v, cuts):
    b = 0
    for c in cuts:
        if v >= c:
            b += 1
    return b


def series_report(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    counts = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
    print(f"series: {len(rows)}")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:24s} {v:6d}  ({v/len(rows):.1%})")

    dead = [r for r in rows if r["status"] == "dead"]
    if not dead:
        print("\nno dead series yet")
        return

    kept = sum(1 for r in dead if int(r["host_other_jams_after"] or 0) > 0)
    print(f"\ndead series: {len(dead)}")
    print(f"  organiser ran other jams afterwards : {kept:6d} ({kept/len(dead):.1%})  <- the jam was dropped")
    print(f"  organiser ran nothing afterwards    : {len(dead)-kept:6d} ({1-kept/len(dead):.1%})  <- organiser exit")
    print("\n  If the second row dominates, the death is about the organiser,")
    print("  not about whether the games got played, and the hypothesis is in trouble.")

    sil = [_f(r["host_silence_days"]) for r in dead if _f(r["host_silence_days"]) is not None]
    if sil:
        print(f"\n  host silence since any jam (days): median {statistics.median(sil):.0f}")

    print("\n  final-edition size of dead vs surviving series:")
    for label, group in (("dead", dead), ("censored", [r for r in rows if r["status"] == "censored"])):
        subs = [_f(r["last_submissions"], 0) for r in group]
        if subs:
            print(f"    {label:10s} n={len(subs):5d}  median last submissions {statistics.median(subs):.0f}")


def panel_report(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("empty panel")
        return

    print(f"author-edition rows: {len(rows)}")
    base = sum(int(r["returned_next"]) for r in rows) / len(rows)
    print(f"baseline return rate to next edition: {base:.1%}\n")

    rc = [_f(r["rating_count"], 0) for r in rows]
    cuts = quantile_bins(rc, 5)
    print("return rate by ratings received (quintiles):")
    groups = defaultdict(list)
    for r, v in zip(rows, rc):
        groups[bin_of(v, cuts)].append(int(r["returned_next"]))
    for b in sorted(groups):
        g = groups[b]
        lo = 0 if b == 0 else cuts[b - 1]
        hi = cuts[b] if b < len(cuts) else "+"
        print(f"  Q{b+1} ratings [{lo:.0f},{hi if hi=='+' else format(hi,'.0f')})  n={len(g):6d}  return {sum(g)/len(g):.1%}")

    # The same split, holding measured quality roughly fixed. If the
    # gradient survives inside a score stratum, "attention" is doing work
    # that "quality" alone does not explain.
    scored = [r for r in rows if _f(r["score"]) is not None]
    if len(scored) > 200:
        sc = [_f(r["score"]) for r in scored]
        scuts = quantile_bins(sc, 4)
        print("\nreturn rate by ratings quintile, within score quartile:")
        cell = defaultdict(list)
        for r, s in zip(scored, sc):
            cell[(bin_of(s, scuts), bin_of(_f(r["rating_count"], 0), cuts))].append(int(r["returned_next"]))
        print("            " + "".join(f"  ratingQ{b+1}" for b in range(len(cuts) + 1)))
        for sb in range(len(scuts) + 1):
            line = f"  scoreQ{sb+1}   "
            for rb in range(len(cuts) + 1):
                g = cell.get((sb, rb), [])
                line += f"  {sum(g)/len(g):6.1%}" if len(g) >= 20 else "       ."
            print(line)
        print("  (cells with n<20 blanked)")

    new = [r for r in rows if r["is_newcomer"] == "1"]
    if new:
        nb = sum(int(r["returned_next"]) for r in new) / len(new)
        print(f"\nnewcomers: n={len(new)}  return {nb:.1%}  (vs {base:.1%} overall)")

    any_jam = [r for r in rows if r["returned_any_jam"] != ""]
    if any_jam:
        a = sum(int(r["returned_any_jam"]) for r in any_jam) / len(any_jam)
        print(f"went on to any jam in the dataset: {a:.1%}")
        print("  (only meaningful once entries are pulled broadly, not just for one series)")


def ratings_report(path, series_path="data/series.csv"):
    with open(path, encoding="utf-8") as f:
        all_rows = [r for r in csv.DictReader(f) if r["effort_ratio"] not in ("", None)]
    # Jury-judged jams have no participant voting, so every entry reads as
    # unrated. Including them fabricates evidence for the hypothesis.
    rows = [r for r in all_rows if r.get("has_voting") != "0"]
    if not rows:
        print("no edition metrics; run rating_metrics first")
        return

    excluded = len(all_rows) - len(rows)
    print(f"editions with metrics: {len(rows)}" + (f"  ({excluded} jury-judged excluded)" if excluded else ""))

    # Calibration check for TYPICAL_EFFORT: in jams too big for size to bind,
    # how many entries does a participant actually rate?
    big = [_f(r["given"]) for r in rows if r["cap_binds"] == "0"]
    if big:
        print(f"\nratings given per participant, jams where size does not bind (n={len(big)}):")
        print(f"  median {statistics.median(big):.1f}   " f"p25 {sorted(big)[len(big)//4]:.1f}   p75 {sorted(big)[3*len(big)//4]:.1f}")
        print("  (this is what TYPICAL_EFFORT in rating_metrics.py should be set near)")

    # Platform-wide drift. Without this, any single jam's decline is
    # uninterpretable -- it could just be what every jam looks like now.
    by_year = defaultdict(list)
    for r in rows:
        if r["year"]:
            by_year[r["year"]].append(r)
    print("\nplatform baseline by year (median across editions):")
    print(f"  {'year':6} {'n_eds':>6} {'effort':>8} {'given':>7} {'closure':>8} {'mean zero%':>11} {'any zero':>9} {'gini':>6}")
    for y in sorted(by_year):
        g = by_year[y]
        if len(g) < 3:
            continue

        def med(k):
            v = [_f(r[k]) for r in g if _f(r[k]) is not None]
            return statistics.median(v) if v else float("nan")

        zs = [_f(r["zero_share"], 0.0) for r in g]
        print(
            f"  {y:6} {len(g):>6} {med('effort_ratio'):>8.2f} {med('given'):>7.1f} "
            f"{med('closure'):>8.2f} {statistics.mean(zs):>11.2%} "
            f"{sum(1 for v in zs if v > 0)/len(g):>9.0%} {med('gini'):>6.2f}"
        )
    print("  A decline here is the null hypothesis for every single-jam decline.")

    # Within-series direction of travel, split by whether the series died.
    status = {}
    try:
        with open(series_path, encoding="utf-8") as f:
            status = {r["series_id"]: r["status"] for r in csv.DictReader(f)}
    except FileNotFoundError:
        pass

    by_series = defaultdict(list)
    for r in rows:
        if r["series_id"]:
            by_series[r["series_id"]].append(r)

    trends = defaultdict(list)
    for sid, eds in by_series.items():
        if len(eds) < 4:
            continue
        eds.sort(key=lambda r: r["ended_at"])
        h = len(eds) // 2
        early = statistics.median([_f(r["effort_ratio"]) for r in eds[:h]])
        late = statistics.median([_f(r["effort_ratio"]) for r in eds[h:]])
        trends[status.get(sid, "?")].append(late - early)

    if trends:
        print("\nchange in effort_ratio, first half of a series vs second half:")
        print(f"  {'status':20} {'series':>7} {'median change':>14} {'share declining':>16}")
        for st, deltas in sorted(trends.items(), key=lambda x: -len(x[1])):
            dec = sum(1 for d in deltas if d < 0) / len(deltas)
            print(f"  {st:20} {len(deltas):>7} {statistics.median(deltas):>+14.3f} {dec:>15.0%}")
        print("  The hypothesis predicts dead series decline more than surviving ones.")
        if len(trends) < 2 or all(len(v) < 5 for v in trends.values()):
            print("  NOT ENOUGH SERIES YET -- pull data/sample_series.txt before reading this.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["series", "panel", "ratings"])
    ap.add_argument("--path", default="")
    args = ap.parse_args(argv)
    default = {
        "series": "data/series.csv",
        "panel": "data/panel.csv",
        "ratings": "data/edition_metrics.csv",
    }[args.what]
    path = args.path or default
    fn = {"series": series_report, "panel": panel_report, "ratings": ratings_report}[args.what]
    try:
        fn(path)
    except FileNotFoundError:
        print(f"{path} not found -- run the build step first", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
