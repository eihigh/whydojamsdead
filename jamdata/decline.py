"""Is "decline" rare? A census of what venue trajectories actually do.

Stdlib only. Runs on the full listing census (every series, not the
rating sample), so the base rates are not sample-dependent.

A venue that shrinks year after year feels like a distinct condition --
something happening TO it. That intuition needs a denominator. This
module builds one, then asks where a named series sits in it.

Two trajectories per series, because they can disagree:

    size       submissions / the median submissions of all jams ending
               that year. Platform-normalised, because itch's median jam
               grew from 8 (2022) to 13 (2026) entries; raw counts would
               call standing still a decline. Available for every series.
    attention  cohort_ratio -- rating effort against same-year, same-size
               editions. The project's primary metric. Available for the
               rating sample only, and computed on SETTLED editions
               (ended >= --settle-days before the snapshot), since a jam
               still in voting fabricates a fall in its last point.

Per trajectory, two statistics that are usually conflated:

    growth     log(median of the late half / median of the early half).
               How FAR it fell.
    rho        Spearman correlation with edition order. How STEADY the
               fall looked.

Both are read against three nulls, in increasing strictness:

    census     the unconditional distribution over all series
    shuffle    the same series' own editions in random order, which
               preserves every level and every wobble and destroys only
               the trend -- 4 or 5 points produce tidy-looking slides by
               chance surprisingly often
    reversion  where a series STARTED predicts how it changes; a venue
               that opens far above its cohort has nowhere to go but
               down. The residual from that line is the part of the fall
               that starting high does not explain.

And two checks that "decline" is even the right word:

    steadiness dispersion index (var/mean per edition) and CV against
               same-size venues. A venue can lose half its signups while
               its submission count is statistically constant.
    survival   steep decliners are disproportionately dead, so the rate
               among survivors is not the rate among all series.

Subcommands:

  census -- the base rates, nulls and the target's percentiles.
  cases  -- the target edition by edition, plus every series that
            matches its pattern, named, with their fates.

    python3 -m jamdata.decline census
    python3 -m jamdata.decline cases --series "ebitengine game jam"
"""

import argparse
import collections
import csv
import datetime as dt
import math
import random
import statistics
import sys

csv.field_size_limit(10**9)


# ---------------------------------------------------------------- helpers


def _i(x, d=0):
    try:
        return int(x)
    except (TypeError, ValueError):
        return d


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def spearman(xs):
    """Rank correlation of a sequence with its own index (ties averaged)."""
    n = len(xs)
    if n < 2:
        return 0.0
    order = sorted(range(n), key=lambda i: xs[i])
    rank = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            rank[order[k]] = r
        i = j + 1
    t = list(range(1, n + 1))
    mt, mr = statistics.mean(t), statistics.mean(rank)
    num = sum((a - mt) * (b - mr) for a, b in zip(t, rank))
    den = math.sqrt(sum((a - mt) ** 2 for a in t) * sum((b - mr) ** 2 for b in rank))
    return num / den if den else 0.0


def half_log(v):
    """log(median of the late half / median of the early half)."""
    h = len(v) // 2
    a, b = statistics.median(v[:h]), statistics.median(v[h:])
    return math.log(b / a) if a > 0 and b > 0 else None


def chisq_sf(chi, df):
    """Upper tail of chi-square, regularised incomplete gamma. Stdlib only."""
    s, x = df / 2, chi / 2
    if x <= 0:
        return 1.0
    if x < s + 1:  # series expansion for the lower tail
        term = 1.0 / s
        total = term
        for n in range(1, 10000):
            term *= x / (s + n)
            total += term
            if abs(term) < 1e-14 * abs(total):
                break
        return 1 - total * math.exp(-x + s * math.log(x) - math.lgamma(s))
    tiny = 1e-300  # continued fraction for the upper tail
    b, c, d = x + 1 - s, 1 / tiny, 1 / (x + 1 - s)
    h = d
    for i in range(1, 10000):
        an = -i * (i - s)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-14:
            break
    return math.exp(-x + s * math.log(x) - math.lgamma(s)) * h


def pct(sub, pred):
    k = sum(1 for r in sub if pred(r))
    return k, len(sub), (k / len(sub) if sub else 0.0)


def line(label, sub, pred, width=44):
    k, n, f = pct(sub, pred)
    print(f"  {label:<{width}} {k:>4}/{n:<4} = {f:5.1%}")


def ols(xs, ys):
    """Slope, intercept of a simple regression. Stdlib only."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    return slope, my - slope * mx


# ------------------------------------------------------------------ frames


def year_medians(path, col):
    """Platform baseline: median of `col` over all jams ending each year."""
    acc = collections.defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            n = _i(r.get(col))
            if r["ended_at"] and n >= 1:
                acc[r["ended_at"][:4]].append(n)
    return {y: statistics.median(v) for y, v in acc.items() if len(v) >= 20}


def size_frame(args):
    """One row per series with >= --min-editions editions, from the listing.

    Full census: no entries.json needed, so every series qualifies, dead
    ones included.
    """
    medS = year_medians(args.jams, "submissions")
    medJ = year_medians(args.jams, "joined")
    status = {}
    with open(args.series_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            status[r["series_id"]] = r
    by = collections.defaultdict(list)
    with open(args.editions, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by[r["series_id"]].append(r)

    rows = []
    for sid, eds in by.items():
        eds.sort(key=lambda r: int(r["edition_index"]))
        n = [_i(e["submissions"]) for e in eds]
        yrs = [e["ended_at"][:4] for e in eds]
        if len(n) < args.min_editions or min(n) < 1:
            continue
        if any(y not in medS for y in yrs):
            continue
        sr = [a / medS[y] for a, y in zip(n, yrs)]
        joined = [(_i(e["joined"]), y) for e, y in zip(eds, yrs) if _i(e["joined"]) >= 1]
        jr = [a / medJ[y] for a, y in joined if y in medJ]
        gaps = [_i(e["gap_days_to_next"]) for e in eds if e["gap_days_to_next"]]
        s = status.get(sid, {})
        rows.append(
            dict(
                sid=sid,
                subs=n,
                joined=[a for a, _ in joined],
                sr=sr,
                growth=half_log(sr),
                rawgrowth=half_log(n),
                rho=spearman(sr),
                growth_joined=half_log(jr) if len(jr) >= args.min_editions - 1 else None,
                start=statistics.median(sr[: len(sr) // 2]),
                spike=n[0] / statistics.median(n[1:]),
                disp=(
                    sum((x - statistics.mean(n)) ** 2 for x in n)
                    / statistics.mean(n)
                    / (len(n) - 1)
                ),
                cv=statistics.pstdev(n) / statistics.mean(n),
                med_sub=statistics.median(n),
                med_gap=statistics.median(gaps) if gaps else None,
                status=s.get("status", ""),
                n=len(n),
            )
        )
    return [r for r in rows if r["growth"] is not None]


def attention_frame(args):
    """One row per series with >= --min-attention settled voting editions."""
    snap = dt.date.fromisoformat(args.snapshot)
    cutoff = (snap - dt.timedelta(days=args.settle_days)).isoformat()
    by = collections.defaultdict(list)
    with open(args.metrics, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["has_voting"] != "1" or r["ended_at"][:10] > cutoff:
                continue
            by[r["series_id"]].append(r)

    rows = []
    for sid, eds in by.items():
        eds.sort(key=lambda r: int(r["edition_index"]))
        cr = [_f(e["cohort_ratio"]) for e in eds]
        gv = [_f(e["given"]) for e in eds]
        pe = [_f(e["per_entry"]) for e in eds]
        if any(x is None or x <= 0 for x in cr) or len(cr) < args.min_attention:
            continue
        rows.append(
            dict(
                sid=sid,
                cr=cr,
                gv=gv,
                pe=pe,
                growth=half_log(cr),
                rho=spearman(cr),
                start=statistics.median(cr[: len(cr) // 2]),
                n=len(cr),
            )
        )
    return [r for r in rows if r["growth"] is not None]


def pick(rows, needle):
    hits = [r for r in rows if needle.lower() in r["sid"].lower()]
    if not hits:
        return None
    return max(hits, key=lambda r: r["n"])


# ------------------------------------------------------------------ census


def shuffle_null(rows, stat, rng, reps):
    """Distribution of `stat`'s hit rate when each series' own editions
    are re-ordered at random. Preserves levels and volatility, kills trend."""
    out = []
    for _ in range(reps):
        c = 0
        for r in rows:
            v = r["seq"][:]
            rng.shuffle(v)
            if stat(v):
                c += 1
        out.append(c / len(rows))
    return out


def report_null(name, obs, null):
    m = statistics.mean(null)
    s = sorted(null)
    lo, hi = s[int(0.025 * len(s))], s[int(0.975 * len(s))]
    p = (sum(1 for x in null if x >= obs) + 1) / (len(null) + 1)
    print(f"  {name:<44} obs {obs:5.1%}   shuffled {m:5.1%} "
          f"[{lo:.1%},{hi:.1%}]  p={p:.4f}")


def reversion(rows, target, label):
    xs = [math.log(r["start"]) for r in rows]
    ys = [r["growth"] for r in rows]
    slope, inter = ols(xs, ys)
    corr = statistics.correlation(xs, ys)
    pred = inter + slope * math.log(target["start"])
    resid = target["growth"] - pred
    allres = sorted(y - (inter + slope * x) for x, y in zip(xs, ys))
    p = sum(1 for r in allres if r <= resid) / len(allres)
    print(f"  {label}: slope {slope:+.3f} (corr {corr:+.3f}); "
          f"starting at {target['start']:.2f} predicts {pred:+.3f}, "
          f"actual {target['growth']:+.3f}, residual {resid:+.3f} -> pctile {p:.0%}")
    q = sorted(rows, key=lambda r: r["start"])
    k = len(q) // 5
    for i in range(5):
        ch = q[i * k:(i + 1) * k] if i < 4 else q[4 * k:]
        g = [r["growth"] for r in ch]
        print(f"    Q{i+1} start {ch[0]['start']:5.2f}-{ch[-1]['start']:6.2f} "
              f"(n={len(ch):3}): median growth {statistics.median(g):+.3f}, "
              f"declining {sum(1 for x in g if x < 0)/len(g):.0%}")


def cmd_census(args):
    rng = random.Random(args.seed)
    size = size_frame(args)
    att = attention_frame(args)
    t = pick(size, args.series)
    a = pick(att, args.series)
    if not t:
        print(f"no series matching {args.series!r} in the size frame", file=sys.stderr)
        return 1
    print(f"size frame: {len(size)} series with >= {args.min_editions} editions "
          f"(full listing census)")
    print(f"attention frame: {len(att)} series with >= {args.min_attention} settled "
          f"voting editions\n")

    print(f"target: {t['sid']}")
    print(f"  submissions {t['subs']}  joined {t['joined']}")
    print(f"  size growth {t['growth']:+.3f} (raw {t['rawgrowth']:+.3f})  "
          f"rho {t['rho']:+.2f}  "
          f"status {t['status']}")
    if a:
        print(f"  cohort_ratio {[round(x, 2) for x in a['cr']]}  "
              f"growth {a['growth']:+.3f}  rho {a['rho']:+.2f}")

    print("\n== 1. is decline the exception? (unconditional base rates) ==")
    line("size: shrank at all", size, lambda r: r["growth"] < 0)
    line("size: fell as far as target", size, lambda r: r["growth"] <= t["growth"])
    line("size: rose as far as target fell", size, lambda r: r["growth"] >= -t["growth"])
    line("size: rho <= target", size, lambda r: r["rho"] <= t["rho"])
    line("size: rho >= -target", size, lambda r: r["rho"] >= -t["rho"])
    line("size: shrank at all, raw counts", size, lambda r: r["rawgrowth"] < 0)
    line("size: fell as far as target, raw counts", size,
         lambda r: r["rawgrowth"] <= t["rawgrowth"])
    if a:
        line("attention: shrank at all", att, lambda r: r["growth"] < 0)
        line("attention: fell as far as target", att, lambda r: r["growth"] <= a["growth"])
        line("attention: rose as far as target fell", att,
             lambda r: r["growth"] >= -a["growth"])
        line("attention: rho <= target", att, lambda r: r["rho"] <= a["rho"])
        line("attention: every edition below the last", att,
             lambda r: all(x > y for x, y in zip(r["cr"], r["cr"][1:])))

    print("\n== 2. against the series' own editions, re-ordered ==")
    for rows, key, tgt, name in ((size, "sr", t, "size"), (att, "cr", a, "attention")):
        if not tgt:
            continue
        for r in rows:
            r["seq"] = r[key]
        g, rho = tgt["growth"], tgt["rho"]
        obs = pct(rows, lambda r: r["growth"] <= g)[2]
        report_null(f"{name}: fell as far as target",
                    obs, shuffle_null(rows, lambda v: (half_log(v) or 0) <= g, rng, args.reps))
        obs = pct(rows, lambda r: r["rho"] <= rho)[2]
        report_null(f"{name}: fell as steadily as target",
                    obs, shuffle_null(rows, lambda v: spearman(v) <= rho, rng, args.reps))

    print("\n== 3. against venues that started where the target started ==")
    reversion(size, t, "size")
    if a:
        reversion(att, a, "attention")
        hi = [r for r in att if r["start"] >= args.high_start]
        if hi:
            print(f"  attention: of the {len(hi)} venues opening >= "
                  f"{args.high_start}x their cohort, "
                  f"{sum(1 for r in hi if r['growth'] < 0)/len(hi):.0%} declined "
                  f"(median {statistics.median([r['growth'] for r in hi]):+.3f}); "
                  f"{sum(1 for r in hi if r['growth'] <= a['growth'])/len(hi):.0%} "
                  f"fell as far as the target")

    print("\n== 4. matched on cadence and size ==")
    m = [r for r in size if r["med_gap"] and abs(r["med_gap"] - (t["med_gap"] or 0)) <= 65
         and t["med_sub"] / 3 <= r["med_sub"] <= t["med_sub"] * 3]
    print(f"  stratum: gap within 65d of {t['med_gap']:.0f}, size within 3x of "
          f"{t['med_sub']:.0f} -> n={len(m)}")
    line("fell as far as target", m, lambda r: r["growth"] <= t["growth"])
    line("fell as far AND as steadily", m,
         lambda r: r["growth"] <= t["growth"] and r["rho"] <= t["rho"])

    print("\n== 5. is the level even moving? (steadiness of the counts) ==")
    band = [r for r in size if t["med_sub"] / 2 <= r["med_sub"] <= t["med_sub"] * 2]
    pd_ = sum(1 for r in band if r["disp"] < t["disp"]) / len(band)
    pc = sum(1 for r in band if r["cv"] < t["cv"]) / len(band)
    print(f"  same-size venues (n={len(band)}): median dispersion "
          f"{statistics.median([r['disp'] for r in band]):.2f}, median CV "
          f"{statistics.median([r['cv'] for r in band]):.2f}")
    print(f"  target dispersion {t['disp']:.2f} (pctile {pd_:.0%}), "
          f"CV {t['cv']:.2f} (pctile {pc:.0%}) -- lower = steadier")
    for name, v in (("submissions, all editions", t["subs"]),
                    ("submissions, after the first", t["subs"][1:]),
                    ("joined", t["joined"])):
        if len(v) < 3:
            continue
        mu = statistics.mean(v)
        chi = sum((x - mu) ** 2 for x in v) / mu
        df = len(v) - 1
        print(f"    constant-mean test, {name:<28} mean {mu:6.1f}  "
              f"chi2 {chi:6.2f} df {df}  p {chisq_sf(chi, df):.4f}")
    print("  (pure Poisson is the least noisy count model there is, so a p it "
          "cannot reject\n   is a level no weaker model can call moving)")

    print("\n== 6. decline and death are not the same event ==")
    steep = [r for r in size if r["growth"] <= t["growth"]]
    line("all series: dead", size, lambda r: r["status"] == "dead")
    line("steep decliners: dead", steep, lambda r: r["status"] == "dead")
    alive = [r for r in size if r["status"] != "dead"]
    line("survivors: fell as far as target", alive, lambda r: r["growth"] <= t["growth"])
    line("survivors: fell as far AND as steadily", alive,
         lambda r: r["growth"] <= t["growth"] and r["rho"] <= t["rho"])
    ret = {}
    with open(args.growth, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["retention"]:
                ret[r["series_id"]] = (float(r["retention"]), r["status"])
    if t["sid"] in ret:
        v = sorted(x for x, _ in ret.values())
        d = [x for x, s in ret.values() if s == "dead"]
        al = [x for x, s in ret.values() if s != "dead"]
        p = sum(1 for x in v if x <= ret[t["sid"]][0]) / len(v)
        print(f"  retention: dead median {statistics.median(d):.3f}, alive median "
              f"{statistics.median(al):.3f}, target {ret[t['sid']][0]:.3f} "
              f"-> pctile {p:.0%}")
    return 0


# ------------------------------------------------------------------- cases


def cmd_cases(args):
    size = size_frame(args)
    att = attention_frame(args)
    t = pick(size, args.series)
    a = pick(att, args.series)
    if not t:
        print(f"no series matching {args.series!r}", file=sys.stderr)
        return 1
    ametrics = {}
    with open(args.metrics, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["series_id"] == t["sid"]:
                ametrics[int(r["edition_index"])] = r

    print(f"{t['sid']} -- edition by edition\n")
    print("  ed  year  subs  joined  conv   ratings/entry  given  cohort_ratio")
    with open(args.editions, encoding="utf-8") as fh:
        eds = [r for r in csv.DictReader(fh) if r["series_id"] == t["sid"]]
    eds.sort(key=lambda r: int(r["edition_index"]))
    for e in eds:
        i = int(e["edition_index"])
        s, j = _i(e["submissions"]), _i(e["joined"])
        m = ametrics.get(i, {})
        conv = f"{s/j:5.0%}" if j else "    -"
        pe = _f(m.get("per_entry"))
        gv = _f(m.get("given"))
        cr = _f(m.get("cohort_ratio"))
        print(f"  {i:>2}  {e['ended_at'][:4]}  {s:>4}  {j if j else '-':>6}  {conv}  "
              f"{pe if pe is not None else float('nan'):>13.2f}  "
              f"{gv if gv is not None else float('nan'):>5.2f}  "
              f"{cr if cr is not None else float('nan'):>12.2f}")

    print(f"\nvenues matching the pattern (size growth <= {t['growth']:+.2f} "
          f"and rho <= {t['rho']:+.2f}):\n")
    match = sorted((r for r in size
                    if r["growth"] <= t["growth"] and r["rho"] <= t["rho"]),
                   key=lambda r: r["growth"])
    for r in match:
        mark = " <- target" if r["sid"] == t["sid"] else ""
        print(f"  growth {r['growth']:+.2f}  rho {r['rho']:+.2f}  n={r['n']:>2}  "
              f"{r['status']:<16} {r['sid'].split('::', 1)[1][:34]:<35}"
              f"{r['subs']}{mark}")

    if a:
        print(f"\nattention falling every edition (rho = -1), the whole census:\n")
        mono = [r for r in att if all(x > y for x, y in zip(r["cr"], r["cr"][1:]))]
        for r in sorted(mono, key=lambda r: r["growth"]):
            mark = " <- target" if r["sid"] == a["sid"] else ""
            print(f"  growth {r['growth']:+.2f}  n={r['n']:>2}  "
                  f"{r['sid'].split('::', 1)[1][:34]:<35}"
                  f"{[round(x, 2) for x in r['cr']]}{mark}")

    print("\nsteepest falls and steepest rises in the size census:\n")
    q = sorted(size, key=lambda r: r["growth"])
    for tag, part in (("fall", q[:6]), ("rise", q[-6:][::-1])):
        for r in part:
            print(f"  {tag}  growth {r['growth']:+.2f}  rho {r['rho']:+.2f}  "
                  f"{r['status']:<16} {r['sid'].split('::', 1)[1][:34]:<35}{r['subs']}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["census", "cases"])
    ap.add_argument("--series", default="ebitengine game jam",
                    help="substring of the series_id to place in the census")
    ap.add_argument("--jams", default="data/jams.csv")
    ap.add_argument("--series-csv", dest="series_csv", default="data/series.csv")
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--metrics", default="data/edition_metrics.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--snapshot", default="2026-08-16")
    ap.add_argument("--settle-days", type=int, default=60)
    ap.add_argument("--min-editions", type=int, default=5)
    ap.add_argument("--min-attention", type=int, default=4)
    ap.add_argument("--high-start", type=float, default=2.0)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)
    return {"census": cmd_census, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
