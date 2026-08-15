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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["series", "panel"])
    ap.add_argument("--path", default="")
    args = ap.parse_args(argv)
    path = args.path or ("data/series.csv" if args.what == "series" else "data/panel.csv")
    try:
        (series_report if args.what == "series" else panel_report)(path)
    except FileNotFoundError:
        print(f"{path} not found -- run the build step first", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
