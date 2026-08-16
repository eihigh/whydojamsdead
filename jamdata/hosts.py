"""The organizer axis: do series die one by one, or in portfolios?

Stdlib only.

Every other module kept pointing here. The hazard found deaths arriving
"cold" (no elevation of the series' own risk); the audience geometry
found same-organizer pairs as nearest neighbors; prediction found most
of death invisible to early observables. The remaining suspect is the
organizer. This module makes the organizer the unit of analysis.

Universe: series.csv rows with a decisive status (dead / censored /
alive_scheduled; insufficient_history excluded). Host = the account
prefix of series_id. A "portfolio" is a host with >= 2 decisive series.

Subcommands:

  portfolio -- three tests:
      co-death   within-host pairs agree on dead/alive more than a
                 stratified permutation null (labels shuffled within
                 cadence x size strata, so shared composition does not
                 masquerade as shared fate)
      timing     among within-host dead-dead pairs, |last edition
                 difference| vs cross-host dead-dead pairs: does a
                 portfolio die as one event?
      exit       among dead series, how many hosts stopped hosting
                 anything at all (host_other_jams_after == 0)?
  cases     -- named portfolios spelled out.
"""

import argparse
import csv
import random
import statistics
import sys
from collections import defaultdict

from .features import parse_ts, _f


def load(args):
    rows = []
    with open(args.series, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["status"] == "insufficient_history":
                continue
            t = parse_ts(r["last_ended"])
            if t is None:
                continue
            rows.append(dict(
                sid=r["series_id"],
                host=r["series_id"].split("::")[0],
                dead=1 if r["status"] == "dead" else 0,
                last=t,
                gap=_f(r["median_gap_days"]),
                subs=_f(r["total_submissions"]),
                after=_f(r["host_other_jams_after"]),
                n_eds=_f(r["n_editions"]),
            ))
    return rows


def tercile_key(rows):
    def cuts(vals):
        s = sorted(v for v in vals if v is not None)
        return s[len(s) // 3], s[2 * len(s) // 3]

    g1, g2 = cuts([r["gap"] for r in rows])
    s1, s2 = cuts([r["subs"] for r in rows])

    def key(r):
        g = 0 if (r["gap"] or 0) < g1 else (1 if (r["gap"] or 0) < g2 else 2)
        s = 0 if (r["subs"] or 0) < s1 else (1 if (r["subs"] or 0) < s2 else 2)
        return g, s

    return key


def within_host_pairs(rows):
    by_host = defaultdict(list)
    for r in rows:
        by_host[r["host"]].append(r)
    pairs = []
    for h, v in by_host.items():
        if len(v) < 2:
            continue
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                pairs.append((v[i], v[j]))
    return by_host, pairs


def cmd_portfolio(args):
    rng = random.Random(0)
    rows = load(args)
    n_dead = sum(r["dead"] for r in rows)
    print(f"decisive series: {len(rows)} (dead {n_dead}, "
          f"{n_dead / len(rows):.0%})")
    by_host, pairs = within_host_pairs(rows)
    multi = [h for h, v in by_host.items() if len(v) >= 2]
    print(f"hosts: {len(by_host)}, with >= 2 decisive series: {len(multi)} "
          f"({sum(len(by_host[h]) for h in multi)} series, "
          f"{len(pairs)} within-host pairs)")

    # ---- co-death vs stratified permutation null
    obs = statistics.mean(a["dead"] == b["dead"] for a, b in pairs)
    key = tercile_key(rows)
    strata = defaultdict(list)
    for r in rows:
        strata[key(r)].append(r)
    nulls = []
    for _ in range(2000):
        for members in strata.values():
            labs = [m["dead"] for m in members]
            rng.shuffle(labs)
            for m, l in zip(members, labs):
                m["_p"] = l
        nulls.append(statistics.mean(a["_p"] == b["_p"] for a, b in pairs))
    mu = statistics.mean(nulls)
    p = (sum(n >= obs for n in nulls) + 1) / (len(nulls) + 1)
    print(f"\nco-death: within-host status agreement {obs:.1%} vs "
          f"stratified null {mu:.1%} (p={p:.4f})")

    both_dead = statistics.mean(a["dead"] and b["dead"] for a, b in pairs)
    nulls_bd = []
    for _ in range(2000):
        for members in strata.values():
            labs = [m["dead"] for m in members]
            rng.shuffle(labs)
            for m, l in zip(members, labs):
                m["_p"] = l
        nulls_bd.append(statistics.mean(a["_p"] and b["_p"] for a, b in pairs))
    mu_bd = statistics.mean(nulls_bd)
    p_bd = (sum(n >= both_dead for n in nulls_bd) + 1) / (len(nulls_bd) + 1)
    print(f"both-dead pair share {both_dead:.1%} vs null {mu_bd:.1%} "
          f"(p={p_bd:.4f})")

    # ---- timing of within-host double deaths
    dd = [(a, b) for a, b in pairs if a["dead"] and b["dead"]]
    diffs = [abs((a["last"] - b["last"]).days) for a, b in dd]
    dead_rows = [r for r in rows if r["dead"]]
    cross = []
    for _ in range(5000):
        a, b = rng.sample(dead_rows, 2)
        if a["host"] != b["host"]:
            cross.append(abs((a["last"] - b["last"]).days))
    if diffs:
        print(f"\ntiming: within-host dead-dead pairs n={len(diffs)}, "
              f"median |last-edition gap| {statistics.median(diffs):.0f}d "
              f"(cross-host null {statistics.median(cross):.0f}d)")
        near = statistics.mean(d <= 90 for d in diffs)
        near0 = statistics.mean(d <= 90 for d in cross)
        print(f"share within 90 days of each other: {near:.0%} vs "
              f"{near0:.0%} expected")

    # ---- full exit vs pruning
    dead = [r for r in rows if r["dead"] and r["after"] is not None]
    full_exit = statistics.mean(r["after"] == 0 for r in dead)
    print(f"\nexit: of {len(dead)} dead series, {full_exit:.0%} end with the "
          f"host hosting nothing afterwards (full exit); "
          f"{1 - full_exit:.0%} are prunings by a still-active host")

    pruned = [r for r in dead if r["after"] and r["after"] > 0]
    if pruned:
        sib_alive = []
        for r in pruned:
            sibs = [s for s in by_host[r["host"]] if s["sid"] != r["sid"]]
            if sibs:
                sib_alive.append(statistics.mean(1 - s["dead"] for s in sibs))
        if sib_alive:
            print(f"when a still-active host prunes a series, "
                  f"{statistics.mean(sib_alive):.0%} of their other decisive "
                  f"series are alive (n={len(sib_alive)} hosts)")


def cmd_cases(args):
    rows = load(args)
    by_host, _ = within_host_pairs(rows)
    for h in ("scorespace", "zahranworrell", "beregon", "8bitstoinfinity",
              "mylinemedia", "caveware", "screensmith", "benbonk"):
        v = by_host.get(h)
        if not v:
            solo = [r for r in rows if r["host"] == h]
            if solo:
                r = solo[0]
                print(f"\n{h}: single decisive series "
                      f"({r['sid'].split('::')[1]}, "
                      f"{'DEAD' if r['dead'] else 'alive'}, "
                      f"host_other_jams_after={r['after']:.0f})")
            continue
        print(f"\n{h}: {len(v)} decisive series")
        for r in sorted(v, key=lambda x: x["last"]):
            print(f"  {'DEAD ' if r['dead'] else 'alive'} "
                  f"last {r['last'].date()}  after={r['after']:.0f}  "
                  f"{r['sid'].split('::', 1)[1][:44]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["portfolio", "cases"])
    ap.add_argument("--series", default="data/series.csv")
    args = ap.parse_args(argv)
    return {"portfolio": cmd_portfolio, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
