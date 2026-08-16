"""Second-pass analyses: what the first pass left unexamined.

The first pass established four facts: the within-author attention effect is
real (+5.2pt), dying series sit at a lower rating level from the start, no
metric predicts growth, and survival splits by mutual-rating culture. This
module interrogates the joints between those facts:

  shape      -- is the attention effect a punishment at the bottom or a
                reward at the top? (quintile dummies in the author FE)
  link       -- does an edition's floor (zero_share, p10) predict its own
                retention into the next edition, within-series?
  horserace  -- retention vs cohort_ratio as survival predictors: partial
                rank correlations and a 2x2 stratification
  diaspora   -- when a series dies, do its authors leave the ecosystem or
                just this venue?
  origins    -- what share of each series' newcomers are already active in
                other sampled jams?
  robust     -- referee pass: death-definition sensitivity (k sweep), the
                attention-shape estimate with the jam's score held fixed,
                host-exit stratification of the retention->death result,
                shared-pool statistics, and the gini effect in retention
                points per within-series standard deviation
  coolness   -- does the karma queue work (giving earns receiving), who
                sits at the zero-rating floor, and the decisive horse
                race: giving vs receiving as the within-author return
                predictor
  settlers   -- the repeat authors who never leave one series: how many,
                how deep, whether series-level exclusivity predicts
                survival, and which first-jam behavior predicts settling
  personas   -- author typology (one-shot / settler / migrant, heavy
                raters): habitat, zero-rating share, activity span,
                rating-supply concentration, and whether giving is a
                portable personal trait
  composition -- persona make-up of the case-study jams, plus the
                host-as-jammer check (does a host who jams survive?)
  typology   -- six venue types from newcomer origin x audience openness
                x absolute outside pull, with per-type survival and the
                within-type retention gradient
  clusters   -- unsupervised check on the typology: z-scored k-means
                (k-means++, 30 restarts, silhouette for k) over the
                structural features, compared to the hand types via
                adjusted Rand index

    python3 -m jamdata.deep shape
    python3 -m jamdata.deep link
    python3 -m jamdata.deep horserace
    python3 -m jamdata.deep diaspora
    python3 -m jamdata.deep origins
    python3 -m jamdata.deep robust
    python3 -m jamdata.deep coolness
    python3 -m jamdata.deep settlers
    python3 -m jamdata.deep personas
    python3 -m jamdata.deep composition
    python3 -m jamdata.deep typology
    python3 -m jamdata.deep clusters

All frames exclude jams without participant voting (`has_voting`), where
rating_count is structurally zero. Coverage caveats: `diaspora` and
`origins` can only see the sampled jams, so every cross-series rate they
print is a lower bound.
"""

import argparse
import bisect
import csv
import datetime as dt
import math
import random
import statistics
import sys
from collections import defaultdict

csv.field_size_limit(10**9)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_ts(s):
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc)
        except (ValueError, TypeError):
            continue
    return None


def spearman(xs, ys):
    def rank(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            for k in range(i, j + 1):
                rk[idx[k]] = (i + j) / 2 + 1
            i = j + 1
        return rk

    ra, rb = rank(xs), rank(ys)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((a - ma) * (b - mb) for a, b in zip(ra, rb))
    da = math.sqrt(sum((a - ma) ** 2 for a in ra))
    db = math.sqrt(sum((b - mb) ** 2 for b in rb))
    return num / (da * db) if da and db else float("nan")


def load_panel(panel_path, metrics_path):
    em = {}
    with open(metrics_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            em[r["jam_id"]] = r
    with open(panel_path, encoding="utf-8") as fh:
        panel = [r for r in csv.DictReader(fh)
                 if em.get(r["jam_id"], {}).get("has_voting") == "1"]
    return panel, em


def jam_percentiles(panel):
    by_jam = defaultdict(list)
    for r in panel:
        rc = _f(r["rating_count"])
        if rc is not None:
            by_jam[r["jam_id"]].append(rc)
    srt = {j: sorted(v) for j, v in by_jam.items()}

    def pctile(jid, v, min_n=8):
        s = srt.get(jid, ())
        if len(s) < min_n:
            return None
        lo = bisect.bisect_left(s, v)
        hi = bisect.bisect_right(s, v)
        return ((lo + hi) / 2) / len(s)

    return pctile


def two_var_within(obs):
    """Within-author OLS of y on (x, z); obs = (author, x, y, z)."""
    by_a = defaultdict(list)
    for aid, x, y, z in obs:
        by_a[aid].append((x, y, z))
    sxx = sxz = szz = sxy = szy = 0.0
    used = 0
    for rows in by_a.values():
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


# ---------------------------------------------------------------- shape

def cmd_shape(args):
    panel, _ = load_panel(args.panel, args.metrics)
    pctile = jam_percentiles(panel)

    obs = []
    for r in panel:
        rc = _f(r["rating_count"])
        if rc is None:
            continue
        p = pctile(r["jam_id"], rc, min_n=5)
        if p is None:
            continue
        obs.append((r["author_id"],
                    1.0 if p < 0.2 else 0.0,
                    float(r["returned_next"]),
                    1.0 if p >= 0.8 else 0.0))

    b_bot, b_top, used = two_var_within(obs)
    print(f"within-author FE, quintile dummies vs the middle 60% (n={used}):")
    print(f"  bottom quintile: {b_bot:+.1%}")
    print(f"  top quintile:    {b_top:+.1%}")

    rng = random.Random(1)
    by_a = defaultdict(list)
    for aid, x, y, z in obs:
        by_a[aid].append((x, y, z))
    authors = [a for a, v in by_a.items() if len(v) >= 2]
    ests = []
    for i in range(args.n_boot):
        sample = []
        for k in range(len(authors)):
            a = authors[rng.randrange(len(authors))]
            for x, y, z in by_a[a]:
                sample.append((f"{a}#{k}", x, y, z))
        e1, e2, _ = two_var_within(sample)
        ests.append((e1, e2))
    b = sorted(e[0] for e in ests)
    t = sorted(e[1] for e in ests)
    lo, hi = int(0.025 * len(b)), int(0.975 * len(b))
    print(f"  95% CI (author-clustered bootstrap, {args.n_boot} draws):")
    print(f"    bottom {b[lo]:+.1%} .. {b[hi]:+.1%}    top {t[lo]:+.1%} .. {t[hi]:+.1%}")
    print("\nIf the mechanism were neglect pushing people out, the bottom dummy")
    print("would carry the effect. If it is celebration pulling people back,")
    print("the top dummy carries it.")


# ----------------------------------------------------------------- link

def cmd_link(args):
    panel, em = load_panel(args.panel, args.metrics)

    ed = defaultdict(lambda: [0, 0])
    for r in panel:
        ed[(r["series_id"], r["jam_id"])][0] += int(r["returned_next"])
        ed[(r["series_id"], r["jam_id"])][1] += 1

    rows = []
    for (sid, jid), (s, n) in ed.items():
        if n < 8:
            continue
        m = em.get(jid)
        if not m:
            continue
        vals = [_f(m[k]) for k in ("zero_share", "p10", "cohort_ratio", "gini", "n_entries")]
        if None in vals:
            continue
        zs, p10, cr, gini, ne = vals
        rows.append((sid, s / n, zs, p10, cr, gini, math.log(ne)))

    print(f"editions with >=8 panel authors: {len(rows)}\n")
    ret = [r[1] for r in rows]
    print("pooled spearman, edition retention ~ metric:")
    for name, i in [("zero_share", 2), ("p10", 3), ("cohort_ratio", 4), ("gini", 5), ("log_n", 6)]:
        print(f"  {name:>12}: rho={spearman([r[i] for r in rows], ret):+.3f}")

    def fe_slope(rows, xi):
        by_s = defaultdict(list)
        for r in rows:
            by_s[r[0]].append((r[xi], r[1]))
        num = den = 0.0
        for obs in by_s.values():
            if len(obs) < 2:
                continue
            mx = statistics.mean(o[0] for o in obs)
            my = statistics.mean(o[1] for o in obs)
            for x, y in obs:
                num += (x - mx) * (y - my)
                den += (x - mx) ** 2
        return num / den if den else float("nan")

    print("\nseries-FE slope (same metric, within series) + permutation p:")
    rng = random.Random(3)
    by_s = defaultdict(list)
    for r in rows:
        by_s[r[0]].append(list(r))
    for name, xi in [("zero_share", 2), ("cohort_ratio", 4), ("gini", 5)]:
        obs_slope = fe_slope(rows, xi)
        cnt = 0
        for _ in range(args.n_perm):
            shuffled = []
            for obs in by_s.values():
                xs = [o[xi] for o in obs]
                rng.shuffle(xs)
                for o, x in zip(obs, xs):
                    o2 = list(o)
                    o2[xi] = x
                    shuffled.append(o2)
            if abs(fe_slope(shuffled, xi)) >= abs(obs_slope):
                cnt += 1
        print(f"  {name:>12}: slope={obs_slope:+.3f}  p={(cnt + 1) / (args.n_perm + 1):.4f}")

    # gini is the one metric that survives; check it is not just size moving
    # within the series (gini rises mechanically with n).
    def fe_two(rows):
        by = defaultdict(list)
        for r in rows:
            by[r[0]].append((r[5], r[1], r[6]))  # gini, retention, log_n
        sxx = sxz = szz = sxy = szy = 0.0
        for obs in by.values():
            if len(obs) < 2:
                continue
            mx = statistics.mean(o[0] for o in obs)
            my = statistics.mean(o[1] for o in obs)
            mz = statistics.mean(o[2] for o in obs)
            for x, y, z in obs:
                dx, dy, dz = x - mx, y - my, z - mz
                sxx += dx * dx
                sxz += dx * dz
                szz += dz * dz
                sxy += dx * dy
                szy += dz * dy
        det = sxx * szz - sxz * sxz
        return (sxy * szz - szy * sxz) / det if det else 0.0

    obs_slope = fe_two(rows)
    cnt = 0
    for _ in range(args.n_perm):
        shuffled = []
        for obs in by_s.values():
            gs = [o[5] for o in obs]
            rng.shuffle(gs)
            for o, g_ in zip(obs, gs):
                o2 = list(o)
                o2[5] = g_
                shuffled.append(o2)
        if abs(fe_two(shuffled)) >= abs(obs_slope):
            cnt += 1
    print(f"  gini with log_n held fixed: slope={obs_slope:+.3f}  "
          f"p={(cnt + 1) / (args.n_perm + 1):.4f}")

    print("\nPooled correlations that vanish under series FE are between-series")
    print("sorting -- a trait again, not a trajectory. The exception is gini:")
    print("editions where attention concentrated more than the series' own norm")
    print("retained fewer authors, and size does not explain it away.")


# ------------------------------------------------------------ horserace

def cmd_horserace(args):
    with open(args.growth, encoding="utf-8") as fh:
        growth = {r["series_id"]: r for r in csv.DictReader(fh)}
    with open(args.flows, encoding="utf-8") as fh:
        flows = list(csv.DictReader(fh))

    rr = []
    for sid, g in growth.items():
        r_, c_ = _f(g.get("retention")), _f(g.get("cohort_ratio"))
        if r_ is not None and c_ is not None:
            rr.append((sid, r_, c_, 1 if g["status"] == "dead" else 0))

    dead = [x[3] for x in rr]
    r_ret = spearman([x[1] for x in rr], dead)
    r_cr = spearman([x[2] for x in rr], dead)
    r_rc = spearman([x[1] for x in rr], [x[2] for x in rr])
    pr_ret = (r_ret - r_cr * r_rc) / math.sqrt((1 - r_cr**2) * (1 - r_rc**2))
    pr_cr = (r_cr - r_ret * r_rc) / math.sqrt((1 - r_ret**2) * (1 - r_rc**2))
    print(f"n={len(rr)} series with both retention and cohort_ratio")
    print(f"  spearman  dead~retention {r_ret:+.3f}   dead~cohort_ratio {r_cr:+.3f}")
    print(f"  partial   dead~retention|cr {pr_ret:+.3f}   dead~cohort_ratio|ret {pr_cr:+.3f}")

    def partial(which, dead):
        a = spearman([x[1] for x in rr], dead)
        b = spearman([x[2] for x in rr], dead)
        c = r_rc
        if which == "ret":
            return (a - b * c) / math.sqrt((1 - b**2) * (1 - c**2))
        return (b - a * c) / math.sqrt((1 - a**2) * (1 - c**2))

    rng = random.Random(11)
    d2 = list(dead)
    for which, obs in [("ret", pr_ret), ("cr", pr_cr)]:
        cnt = 0
        for _ in range(args.n_perm):
            rng.shuffle(d2)
            if abs(partial(which, d2)) >= abs(obs):
                cnt += 1
        print(f"  perm p, partial {which}: {(cnt + 1) / (args.n_perm + 1):.4f}")

    rv = sorted(x[1] for x in rr)
    cv = sorted(x[2] for x in rr)
    rm, cm = rv[len(rv) // 2], cv[len(cv) // 2]
    cells = defaultdict(list)
    for _, r_, c_, d in rr:
        cells[(int(r_ >= rm), int(c_ >= cm))].append(d)
    print(f"\n2x2 at median splits (retention {rm:.3f}, cohort_ratio {cm:.3f}):")
    for (hr, hc), v in sorted(cells.items()):
        print(f"  ret={'hi' if hr else 'lo'} cr={'hi' if hc else 'lo'}: "
              f"stopped {statistics.mean(v):.1%} (n={len(v)})")

    # reverse-causation check: early-half retention only
    by_s = defaultdict(list)
    for r in flows:
        v = _f(r["retention_rate"])
        if v is not None:
            by_s[r["series_id"]].append((int(r["edition_index"]), v))
    early = {}
    for sid, vals in by_s.items():
        vals.sort()
        if len(vals) >= 2:
            early[sid] = statistics.median(v for _, v in vals[: max(1, len(vals) // 2)])
    sub = [(sid, early[sid], growth[sid]["status"]) for sid in early if sid in growth]
    ev = sorted(x[1] for x in sub)
    q1, q2 = ev[len(ev) // 3], ev[2 * len(ev) // 3]
    print(f"\nstopped share by EARLY-half retention tercile (cuts {q1:.3f}/{q2:.3f}):")
    groups = defaultdict(list)
    for sid, v, st in sub:
        groups[0 if v < q1 else (1 if v < q2 else 2)].append(1 if st == "dead" else 0)
    for t, lbl in [(0, "low"), (1, "mid"), (2, "high")]:
        print(f"  {lbl:>4}: {statistics.mean(groups[t]):.1%} (n={len(groups[t])})")


# ------------------------------------------------------------- diaspora

def load_ecosystem(args):
    slug_to_id = {}
    with open(args.jam_pages, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["jam_id"]:
                slug_to_id[r["slug"]] = r["jam_id"]
    editions = []
    with open(args.editions, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            jid = slug_to_id.get(r["slug"])
            t = parse_ts(r["ended_at"])
            if jid and t:
                editions.append((r["series_id"], int(r["edition_index"]), jid, t))
    jam_series = {e[2]: e[0] for e in editions}
    jam_time = {e[2]: e[3] for e in editions}
    author_hist = defaultdict(list)
    jam_authors = defaultdict(set)
    with open(args.entries, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            aid, jid = r["author_id"], r["jam_id"]
            if not aid or jid not in jam_time:
                continue
            author_hist[aid].append((jam_time[jid], jid))
            jam_authors[jid].add(aid)
    for v in author_hist.values():
        v.sort()
    by_series = defaultdict(list)
    for e in editions:
        by_series[e[0]].append(e)
    for v in by_series.values():
        v.sort(key=lambda e: e[1])
    with open(args.growth, encoding="utf-8") as fh:
        growth = {r["series_id"]: r for r in csv.DictReader(fh)}
    return by_series, jam_series, jam_authors, author_hist, growth


def cmd_diaspora(args):
    by_series, jam_series, jam_authors, author_hist, growth = load_ecosystem(args)

    def moved_on(aid, t, sid):
        return any(j for tt, j in author_hist[aid] if tt > t and jam_series.get(j) != sid)

    rows_dead, rows_alive = [], []
    for sid, eds in by_series.items():
        g = growth.get(sid)
        if not g:
            continue
        if g["status"] == "dead":
            _, _, jid, t = eds[-1]
            if t.year > args.max_year or jid not in jam_authors:
                continue
            for aid in jam_authors[jid]:
                rows_dead.append(int(moved_on(aid, t, sid)))
        else:
            for _, _, jid, t in eds[:-1]:
                if t.year > args.max_year or jid not in jam_authors:
                    continue
                for aid in jam_authors[jid]:
                    rows_alive.append(int(moved_on(aid, t, sid)))

    print(f"share later appearing in a DIFFERENT sampled series (editions <= {args.max_year}):")
    print(f"  authors of a dead series' final edition: {statistics.mean(rows_dead):.1%} (n={len(rows_dead)})")
    print(f"  authors of continuing series' editions:  {statistics.mean(rows_alive):.1%} (n={len(rows_alive)})")
    print("\nBoth are lower bounds -- only sampled jams are visible. A dead jam's")
    print("authors keep jamming at least as much as anyone; the venue dies, the")
    print("people do not.")


# -------------------------------------------------------------- origins

def cmd_origins(args):
    by_series, jam_series, jam_authors, author_hist, growth = load_ecosystem(args)

    series_vet = {}
    for sid, eds in by_series.items():
        seen = set()
        vets = tot = 0
        for _, _, jid, t in eds:
            aus = jam_authors.get(jid, set())
            for aid in aus - seen:
                tot += 1
                vets += any(j for tt, j in author_hist[aid]
                            if tt < t and jam_series.get(j) != sid)
            seen |= aus
        if tot >= 20:
            series_vet[sid] = (vets / tot, tot)

    vals = sorted(v for v, _ in series_vet.values())
    print(f"series with >=20 newcomers: {len(series_vet)}")
    print(f"veteran share of newcomers (lower bound): median {vals[len(vals) // 2]:.1%}, "
          f"p10 {vals[len(vals) // 10]:.1%}, p90 {vals[9 * len(vals) // 10]:.1%}")

    if args.series:
        for sid, (v, n) in sorted(series_vet.items()):
            if args.series.lower() in sid.lower():
                print(f"  {sid}: {v:.1%} (n={n})")

    # island typology: outside-fed (few itch-veteran newcomers) and
    # internally closed (high closure). Retention advice inverts here.
    isl, rest = [], []
    for sid, (v, _) in series_vet.items():
        g = growth.get(sid)
        if not g:
            continue
        cl, ret = _f(g.get("closure")), _f(g.get("retention"))
        if cl is None or ret is None:
            continue
        (isl if v <= 0.20 and cl >= 0.90 else rest).append(
            (sid, ret, 1 if g["status"] == "dead" else 0))
    print(f"\nisland-type series (veteran share <=20%, closure >=0.90): "
          f"{len(isl)}/{len(isl) + len(rest)} = {len(isl) / (len(isl) + len(rest)):.1%}")
    print(f"  retention median: islands {statistics.median(r[1] for r in isl):.1%} "
          f"vs connected {statistics.median(r[1] for r in rest):.1%}")
    print(f"  stopped: islands {statistics.mean(r[2] for r in isl):.1%} "
          f"vs connected {statistics.mean(r[2] for r in rest):.1%}")
    print("  High retention does not save an island whose home channel dries up;")
    print("  retention is the wrong KPI for this 8%.")

    xs, dead = [], []
    for sid, (v, _) in series_vet.items():
        g = growth.get(sid)
        if g:
            xs.append(v)
            dead.append(1 if g["status"] == "dead" else 0)
    rho = spearman(xs, dead)
    rng = random.Random(13)
    d2 = list(dead)
    cnt = 0
    for _ in range(args.n_perm):
        rng.shuffle(d2)
        if abs(spearman(xs, d2)) >= abs(rho):
            cnt += 1
    print(f"veteran share ~ stopped: rho={rho:+.3f} p={(cnt + 1) / (args.n_perm + 1):.4f} (n={len(xs)})")


# -------------------------------------------------------------- robust

def cmd_robust(args):
    with open(args.growth, encoding="utf-8") as fh:
        growth = {r["series_id"]: r for r in csv.DictReader(fh)}
    series = {}
    with open(args.series_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            series[r["series_id"]] = r

    print("A. retention->stopped under alternative death thresholds k:")
    for k in (1.5, 2.0, 2.5, 3.0):
        rows = []
        for sid, g in growth.items():
            s = series.get(sid)
            ret, cr = _f(g.get("retention")), _f(g.get("cohort_ratio"))
            sog = _f(s["silence_over_gap"]) if s else None
            if None in (ret, cr, sog):
                continue
            rows.append((ret, cr, 1 if sog > k else 0))
        dead = [r[2] for r in rows]
        r_ret = spearman([r[0] for r in rows], dead)
        r_cr = spearman([r[1] for r in rows], dead)
        r_rc = spearman([r[0] for r in rows], [r[1] for r in rows])
        pr_ret = (r_ret - r_cr * r_rc) / math.sqrt((1 - r_cr**2) * (1 - r_rc**2))
        pr_cr = (r_cr - r_ret * r_rc) / math.sqrt((1 - r_ret**2) * (1 - r_rc**2))
        print(f"  k={k}: dead {sum(dead)}/{len(dead)}  partial ret {pr_ret:+.3f}  cr {pr_cr:+.3f}")

    panel, _ = load_panel(args.panel, args.metrics)
    pctile = jam_percentiles(panel)

    def three_var_within(obs):
        by_a = defaultdict(list)
        for aid, x1, x2, x3, y in obs:
            by_a[aid].append((x1, x2, x3, y))
        XtX = [[0.0] * 3 for _ in range(3)]
        Xty = [0.0] * 3
        used = 0
        for rows in by_a.values():
            if len(rows) < 2:
                continue
            m = [statistics.mean(r[i] for r in rows) for i in range(4)]
            for r in rows:
                d = [r[i] - m[i] for i in range(4)]
                for i in range(3):
                    for j in range(3):
                        XtX[i][j] += d[i] * d[j]
                    Xty[i] += d[i] * d[3]
                used += 1
        A = [row[:] for row in XtX]
        b = list(Xty)
        for col in range(3):
            piv = max(range(col, 3), key=lambda r_: abs(A[r_][col]))
            A[col], A[piv] = A[piv], A[col]
            b[col], b[piv] = b[piv], b[col]
            for r_ in range(col + 1, 3):
                fct = A[r_][col] / A[col][col]
                for c in range(col, 3):
                    A[r_][c] -= fct * A[col][c]
                b[r_] -= fct * b[col]
        x = [0.0] * 3
        for r_ in (2, 1, 0):
            x[r_] = (b[r_] - sum(A[r_][c] * x[c] for c in range(r_ + 1, 3))) / A[r_][r_]
        return x, used

    obs = []
    for r in panel:
        rc, sc = _f(r["rating_count"]), _f(r["score"])
        if rc is None or sc is None:
            continue
        p = pctile(r["jam_id"], rc, min_n=5)
        if p is None:
            continue
        obs.append((r["author_id"], 1.0 if p < 0.2 else 0.0, 1.0 if p >= 0.8 else 0.0,
                    sc, float(r["returned_next"])))
    coef, used = three_var_within(obs)
    print(f"\nB. attention shape with the jam's score held fixed (n={used}):")
    print(f"  bottom {coef[0]:+.1%}  top {coef[1]:+.1%}  score/pt {coef[2]:+.1%}")

    print("\nC. death type by retention tercile (abandoned = host ran nothing after):")
    rows = []
    for sid, g in growth.items():
        s = series.get(sid)
        ret = _f(g.get("retention"))
        if ret is None or not s:
            continue
        dead = g["status"] == "dead"
        host_after = _f(s.get("host_other_jams_after"))
        kind = "alive" if not dead else ("handoff" if host_after and host_after > 0 else "abandoned")
        rows.append((ret, kind))
    vals = sorted(r[0] for r in rows)
    q1, q2 = vals[len(vals) // 3], vals[2 * len(vals) // 3]
    cells = defaultdict(lambda: defaultdict(int))
    for ret, kind in rows:
        t = 0 if ret < q1 else (1 if ret < q2 else 2)
        cells[t][kind] += 1
        cells[t]["n"] += 1
    for t, lbl in [(0, "low"), (1, "mid"), (2, "high")]:
        n = cells[t]["n"]
        print(f"  {lbl:>4}: abandoned {cells[t]['abandoned'] / n:.1%}  handoff {cells[t]['handoff'] / n:.1%}  (n={n})")

    print("\nD. pool statistics:")
    _, jam_series, jam_authors, author_hist, _ = load_ecosystem(args)
    author_series = defaultdict(set)
    author_n = defaultdict(int)
    for jid, aus in jam_authors.items():
        for aid in aus:
            author_series[aid].add(jam_series.get(jid))
            author_n[aid] += 1
    multi = [a for a, n in author_n.items() if n >= 2]
    share = sum(1 for a in multi if len(author_series[a]) >= 2) / len(multi)
    print(f"  repeat authors (>=2 entries): {len(multi)}; in >=2 different series: {share:.1%}")
    print(f"  overall next-edition return rate: "
          f"{statistics.mean(int(r['returned_next']) for r in panel):.1%}")

    em = {}
    with open(args.metrics, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            em[r["jam_id"]] = r
    ed = defaultdict(lambda: [0, 0])
    for r in panel:
        ed[(r["series_id"], r["jam_id"])][1] += 1
    by_s = defaultdict(list)
    for (sid, jid), (_, n) in ed.items():
        if n < 8:
            continue
        g = _f(em.get(jid, {}).get("gini"))
        if g is not None:
            by_s[sid].append(g)
    sds = [statistics.stdev(v) for v in by_s.values() if len(v) >= 3]
    sd = statistics.median(sds)
    print(f"\nE. within-series sd of gini: {sd:.3f} "
          f"-> 1-sd calmer edition ~ {0.109 * sd * 100:.2f}pt retention")


# ------------------------------------------------------------- coolness

def _pct_of(srt, jid, v, min_n=5):
    s = srt.get(jid, ())
    if len(s) < min_n:
        return None
    return ((bisect.bisect_left(s, v) + bisect.bisect_right(s, v)) / 2) / len(s)


def cmd_coolness(args):
    panel, em = load_panel(args.panel, args.metrics)

    by_jam = defaultdict(list)
    for r in panel:
        rc, co = _f(r["rating_count"]), _f(r["coolness"])
        if rc is not None and co is not None:
            by_jam[r["jam_id"]].append((co, rc, _f(r["score"])))

    bands = [(5, 20), (21, 50), (51, 120), (121, 300), (301, 800), (801, 20000)]
    print("A. within-jam spearman(coolness given, ratings received), median across jams:")
    for lo, hi in bands:
        rhos, rhos_q = [], []
        for jid, rows in by_jam.items():
            n = int(em[jid]["n_entries"] or 0)
            if not (lo <= n <= hi) or len(rows) < 10:
                continue
            rho = spearman([x[0] for x in rows], [x[1] for x in rows])
            if not math.isnan(rho):
                rhos.append(rho)
            sc = [x for x in rows if x[2] is not None]
            if len(sc) >= 10:
                a = spearman([x[0] for x in sc], [x[1] for x in sc])
                b = spearman([x[2] for x in sc], [x[1] for x in sc])
                c = spearman([x[0] for x in sc], [x[2] for x in sc])
                den = (1 - b * b) * (1 - c * c)
                if den > 0:
                    rhos_q.append((a - b * c) / math.sqrt(den))
        if rhos:
            extra = f"  partial vs score {statistics.median(rhos_q):+.3f}" if rhos_q else ""
            print(f"  {lo}-{hi}: rho {statistics.median(rhos):+.3f} (jams={len(rhos)}){extra}")

    zr = [r for r in panel if _f(r["rating_count"]) == 0]
    gz = sum(1 for r in zr if _f(r["coolness"]) == 0)
    gz_all = sum(1 for r in panel if _f(r["coolness"]) == 0)
    print(f"\nB. floor: zero-rated entries {len(zr)}, of which gave zero themselves {gz / len(zr):.1%}")
    print(f"   entries giving zero overall: {gz_all / len(panel):.1%}")

    srt_rc = {j: sorted(x[1] for x in v) for j, v in by_jam.items()}
    srt_co = {j: sorted(x[0] for x in v) for j, v in by_jam.items()}
    obs = []
    for r in panel:
        rc, co = _f(r["rating_count"]), _f(r["coolness"])
        if rc is None or co is None:
            continue
        pr = _pct_of(srt_rc, r["jam_id"], rc)
        pc = _pct_of(srt_co, r["jam_id"], co)
        if pr is None or pc is None:
            continue
        obs.append((r["author_id"], pc, float(r["returned_next"]), pr))
    b_give, b_recv, used = two_var_within(obs)
    print(f"\nC. within-author FE, return ~ giving pct + receiving pct (n={used}):")
    print(f"  giving {b_give:+.1%}   receiving {b_recv:+.1%}")
    print("  (whichever side survives this race is the variable that actually")
    print("   moves with returning; the other was riding the karma queue's")
    print("   giving->receiving coupling)")


# ------------------------------------------------------------- settlers

def cmd_settlers(args):
    by_series, jam_series, jam_authors, author_hist, growth = load_ecosystem(args)

    author_series = defaultdict(lambda: defaultdict(int))
    for jid, aus in jam_authors.items():
        sid = jam_series.get(jid)
        for aid in aus:
            author_series[aid][sid] += 1

    one_shot = settlers = migrants = 0
    deep_s = deep_m = 0
    for aid, per_s in author_series.items():
        n = sum(per_s.values())
        if n < 2:
            one_shot += 1
            continue
        if len(per_s) == 1:
            settlers += 1
            deep_s += n >= 4
        else:
            migrants += 1
            deep_m += n >= 4
    rep = settlers + migrants
    print(f"A. one-shot {one_shot}, repeat {rep}: settlers {settlers} ({settlers / rep:.1%}), "
          f"migrants {migrants}")
    print(f"   with >=4 appearances: settlers {deep_s / settlers:.1%}, migrants {deep_m / migrants:.1%}")
    print("   depth lives with the migrants -- most settlers are two-timers")

    series_rep = defaultdict(lambda: [0, 0])
    for aid, per_s in author_series.items():
        for sid, cnt in per_s.items():
            if cnt >= 2:
                series_rep[sid][1] += 1
                if len(per_s) == 1:
                    series_rep[sid][0] += 1
    rows = [(sid, ex / tot) for sid, (ex, tot) in series_rep.items()
            if tot >= 15 and sid in growth]
    xs = [r[1] for r in rows]
    dead = [1 if growth[r[0]]["status"] == "dead" else 0 for r in rows]
    rho = spearman(xs, dead)
    rng = random.Random(41)
    d2 = list(dead)
    cnt = 0
    for _ in range(args.n_perm):
        rng.shuffle(d2)
        if abs(spearman(xs, d2)) >= abs(rho):
            cnt += 1
    vals = sorted(xs)
    print(f"\nB. series exclusivity (n={len(rows)}, >=15 repeaters): "
          f"median {vals[len(vals) // 2]:.1%}")
    print(f"   exclusivity ~ stopped: rho {rho:+.3f} p={(cnt + 1) / (args.n_perm + 1):.4f}"
          " -- not a survival factor")


# ------------------------------------------------------------- personas

def load_author_entries(args):
    """author_id -> time-sorted [(jam_id, series_id, t, coolness, rating_count)],
    plus within-jam percentile helpers over the same entry set."""
    slug_to_id = {}
    with open(args.jam_pages, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["jam_id"]:
                slug_to_id[r["slug"]] = r["jam_id"]
    jam_series, jam_time = {}, {}
    with open(args.editions, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            jid = slug_to_id.get(r["slug"])
            t = parse_ts(r["ended_at"])
            if jid and t:
                jam_series[jid] = r["series_id"]
                jam_time[jid] = t
    by_author = defaultdict(list)
    by_jam_co, by_jam_rc = defaultdict(list), defaultdict(list)
    with open(args.entries, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            jid = r["jam_id"]
            if jid not in jam_series or not r["author_id"]:
                continue
            co, rc = _f(r["coolness"]), _f(r["rating_count"])
            by_author[r["author_id"]].append((jid, jam_series[jid], jam_time[jid], co, rc))
            if co is not None:
                by_jam_co[jid].append(co)
            if rc is not None:
                by_jam_rc[jid].append(rc)
    for v in by_author.values():
        v.sort(key=lambda e: e[2])
    srt_co = {j: sorted(v) for j, v in by_jam_co.items()}
    srt_rc = {j: sorted(v) for j, v in by_jam_rc.items()}
    return by_author, srt_co, srt_rc, jam_series


def cmd_personas(args):
    by_author, srt_co, srt_rc, _ = load_author_entries(args)
    em = {}
    with open(args.metrics, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            em[r["jam_id"]] = r
    with open(args.growth, encoding="utf-8") as fh:
        gaps = {r["series_id"]: _f(r["median_gap_days"]) for r in csv.DictReader(fh)}

    groups = defaultdict(list)
    for aid, es in by_author.items():
        if len(es) < 2:
            groups["one-shot"].append(aid)
        elif len({e[1] for e in es}) == 1:
            groups["settler"].append(aid)
            if len(es) >= 4:
                groups["settler 4+"].append(aid)
        else:
            groups["migrant"].append(aid)
            if len(es) >= 4:
                groups["migrant 4+"].append(aid)

    print("A. persona profiles (medians of per-author values):")
    for label in ("one-shot", "settler", "migrant", "settler 4+", "migrant 4+"):
        aids = groups[label]
        give, size, gap, zero, span = [], [], [], [], []
        for aid in aids:
            es = by_author[aid]
            gp = [_pct_of(srt_co, e[0], e[3], 8) for e in es if e[3] is not None]
            gp = [x for x in gp if x is not None]
            if gp:
                give.append(statistics.mean(gp))
            sz = [_f(em[e[0]]["n_entries"]) for e in es if e[0] in em]
            sz = [x for x in sz if x]
            if sz:
                size.append(statistics.median(sz))
            gs = [gaps.get(e[1]) for e in es]
            gs = [x for x in gs if x]
            if gs:
                gap.append(statistics.median(gs))
            zero.append(statistics.mean(1 if (e[3] or 0) == 0 else 0 for e in es))
            if len(es) >= 2:
                span.append((es[-1][2] - es[0][2]).days)
        print(f"  {label:<11} n={len(aids):<7} giving pct {statistics.median(give):.2f}  "
              f"jam size {statistics.median(size):.0f}  gap {statistics.median(gap):.0f}d  "
              f"zero-rate {statistics.mean(zero):.1%}"
              + (f"  span {statistics.median(span):.0f}d" if span else ""))

    tot = defaultdict(float)
    for aid, es in by_author.items():
        for e in es:
            if e[3]:
                tot[aid] += e[3]
    tots = sorted(tot.values(), reverse=True)
    top10 = sum(tots[: len(by_author) // 10])
    print(f"\nB. rating supply: top 10% of authors give {top10 / sum(tots):.1%} of all ratings")

    pairs_g, pairs_gx, pairs_r = [], [], []
    for aid, es in by_author.items():
        seq = []
        for e in es:
            g = _pct_of(srt_co, e[0], e[3], 8) if e[3] is not None else None
            r_ = _pct_of(srt_rc, e[0], e[4], 8) if e[4] is not None else None
            seq.append((g, r_, e[1]))
        for i in range(len(seq) - 1):
            if seq[i][0] is not None and seq[i + 1][0] is not None:
                pairs_g.append((seq[i][0], seq[i + 1][0]))
                if seq[i][2] != seq[i + 1][2]:
                    pairs_gx.append((seq[i][0], seq[i + 1][0]))
            if seq[i][1] is not None and seq[i + 1][1] is not None:
                pairs_r.append((seq[i][1], seq[i + 1][1]))
    print("\nC. trait stability across consecutive appearances (spearman):")
    print(f"  giving:  {spearman([p[0] for p in pairs_g], [p[1] for p in pairs_g]):+.3f} "
          f"(across different series {spearman([p[0] for p in pairs_gx], [p[1] for p in pairs_gx]):+.3f})")
    print(f"  receiving: {spearman([p[0] for p in pairs_r], [p[1] for p in pairs_r]):+.3f}")
    print("  Giving travels with the person, not the venue: a series' rating")
    print("  level is largely the people it manages to keep.")

    # cell sizes behind the report's anonymized exemplar trajectories
    gmtk = "gmtk::gmtk game jam"
    gwj = "godot-wild-jam::godot wild jam"
    a1 = sum(1 for es in by_author.values()
             if len(es) == 1 and es[0][1] == gmtk and es[0][3] == 0)
    a2 = sum(1 for es in by_author.values()
             if 4 <= len(es) <= 6 and {e[1] for e in es} == {gmtk})
    a3 = sum(1 for es in by_author.values()
             if sum(1 for e in es if e[1] == gwj) >= 8)
    a4 = 0
    for es in by_author.values():
        if len({e[1] for e in es}) < 6:
            continue
        gp = [_pct_of(srt_co, e[0], e[3], 8) for e in es if e[3] is not None]
        gp = [x for x in gp if x is not None]
        if len(gp) >= 5 and statistics.mean(gp) >= 0.75:
            a4 += 1
    print("\nD. exemplar archetype cell sizes (k-anonymity check for the report):")
    print(f"  A one-shot GMTK, rated nobody: {a1}")
    print(f"  B GMTK-only settler, 4-6 appearances: {a2}")
    print(f"  C Godot Wild local, 8+ appearances: {a3}")
    print(f"  D heavy migrant (6+ series, top-quartile giving): {a4}")


def cmd_composition(args):
    by_author, srt_co, _, jam_series = load_author_entries(args)
    with open(args.growth, encoding="utf-8") as fh:
        growth = {r["series_id"]: r for r in csv.DictReader(fh)}
    hosts = {}
    with open(args.series_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            hosts[r["series_id"]] = set(s for s in r["host_ids"].split("|") if s)

    slug_series = defaultdict(set)
    with open(args.entries, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            sid = jam_series.get(r["jam_id"])
            if sid and r["contributor_ids"]:
                for slug in r["contributor_ids"].split("|"):
                    if slug:
                        slug_series[slug].add(sid)

    rows = []
    for sid, g in growth.items():
        hs = hosts.get(sid, set())
        if not hs:
            continue
        own = any(sid in slug_series.get(h, ()) for h in hs)
        other = any(len(slug_series.get(h, set()) - {sid}) > 0 for h in hs)
        rows.append((own, other, 1 if g["status"] == "dead" else 0))
    print(f"A. hosts (contributor-slug coverage is partial; all shares are lower bounds):")
    print(f"   submits to own jam: {statistics.mean(r[0] for r in rows):.1%}   "
          f"jams elsewhere: {statistics.mean(r[1] for r in rows):.1%}   (n={len(rows)})")
    for idx, label in [(0, "host-submits-own"), (1, "host-jams-elsewhere")]:
        a = [r[2] for r in rows if r[idx]]
        b = [r[2] for r in rows if not r[idx]]
        obs = statistics.mean(a) - statistics.mean(b)
        pool = a + b
        na = len(a)
        rng = random.Random(61)
        cnt = 0
        for _ in range(args.n_perm):
            rng.shuffle(pool)
            if abs(statistics.mean(pool[:na]) - statistics.mean(pool[na:])) >= abs(obs):
                cnt += 1
        print(f"   {label}: stopped {statistics.mean(a):.1%} vs {statistics.mean(b):.1%}  "
              f"diff {obs:+.3f} p={(cnt + 1) / (args.n_perm + 1):.4f}")

    aclass = {}
    for aid, es in by_author.items():
        ss = {e[1] for e in es}
        aclass[aid] = "one" if len(es) < 2 else ("settler" if len(ss) == 1 else "migrant")
    auth_gp = {}
    for aid, es in by_author.items():
        gp = [_pct_of(srt_co, e[0], e[3], 8) for e in es if e[3] is not None]
        gp = [x for x in gp if x is not None]
        if gp:
            auth_gp[aid] = statistics.mean(gp)
    gvals = sorted(auth_gp.values())
    gq3 = gvals[3 * len(gvals) // 4]

    series_authors = defaultdict(set)
    series_zero = defaultdict(lambda: [0, 0])
    for aid, es in by_author.items():
        for jid, sid, t, co, rc in es:
            series_authors[sid].add(aid)
            if co is not None:
                series_zero[sid][0] += co == 0
                series_zero[sid][1] += 1

    cases = {"GMTK": "gmtk::gmtk game jam", "Brackeys": "aquaxv::brackeys game jam",
             "Godot Wild": "godot-wild-jam::godot wild jam", "Mini Jam": "zahranworrell::mini jam",
             "ScoreSpace": "scorespace::scorespace jam",
             "Themed Horror": "beregon::themed horror game jam",
             "Ebitengine": "hajimehoshi::ebitengine game jam"}
    print("\nB. persona composition of the case jams:")
    print(f"{'jam':<14}{'authors':>8}{'one-shot':>10}{'settler':>9}{'migrant':>9}{'heavy':>8}{'zero':>7}")
    for name, sid in cases.items():
        aus = series_authors[sid]
        n = len(aus)
        z = series_zero[sid]
        print(f"{name:<14}{n:>8}"
              f"{sum(1 for a in aus if aclass[a] == 'one') / n:>10.1%}"
              f"{sum(1 for a in aus if aclass[a] == 'settler') / n:>9.1%}"
              f"{sum(1 for a in aus if aclass[a] == 'migrant') / n:>9.1%}"
              f"{sum(1 for a in aus if auth_gp.get(a, -1) >= gq3) / n:>8.1%}"
              f"{z[0] / z[1]:>7.1%}")


# ------------------------------------------------------------- typology

def cmd_typology(args):
    """Classify series into six venue types.

    Axes: where newcomers come from (share with prior itch-jam history),
    whether outsiders rate (closure), and the ABSOLUTE outside pull
    N_out = median inflow x (1 - veteran share). Thresholds are round
    numbers chosen before looking at survival, not fitted to it.
    """
    by_series, jam_series, jam_authors, author_hist, growth = load_ecosystem(args)

    series_vet = {}
    for sid, eds in by_series.items():
        seen = set()
        vets = tot = 0
        for _, _, jid, t in eds:
            aus = jam_authors.get(jid, set())
            for aid in aus - seen:
                tot += 1
                vets += any(j for tt, j in author_hist[aid]
                            if tt < t and jam_series.get(j) != sid)
            seen |= aus
        if tot >= 20:
            series_vet[sid] = vets / tot

    with open(args.flows, encoding="utf-8") as fh:
        inflow = defaultdict(list)
        for r in csv.DictReader(fh):
            v = _f(r["newcomers"])
            if v is not None and int(r["edition_index"]) > 0:
                inflow[r["series_id"]].append(v)

    rows = []
    for sid, vet in series_vet.items():
        g = growth.get(sid)
        if not g:
            continue
        cl, ret = _f(g.get("closure")), _f(g.get("retention"))
        if cl is None or ret is None:
            continue
        N = statistics.median(inflow[sid]) if inflow.get(sid) else 0
        rows.append(dict(sid=sid, vet=vet, cl=cl, ret=ret, N=N,
                         Nout=N * (1 - vet),
                         dead=1 if g["status"] == "dead" else 0))

    def typ(r):
        if r["Nout"] >= 100:
            return "megaphone"      # brand imports outsiders at scale
        if r["vet"] <= 0.25:
            return "island" if r["cl"] >= 0.90 else "dejima"
        if r["cl"] <= 0.80:
            return "theater"        # pool-fed, outside audience rates
        return "hometown" if r["ret"] >= 0.114 else "waystation"

    groups = defaultdict(list)
    for r in rows:
        groups[typ(r)].append(r)

    print(f"venue typology over {len(rows)} series:")
    for t in ("megaphone", "hometown", "theater", "dejima", "waystation", "island"):
        g = groups[t]
        print(f"  {t:<10} n={len(g):<4} stopped {statistics.mean(r['dead'] for r in g):.1%}  "
              f"ret med {statistics.median(r['ret'] for r in g):.1%}  "
              f"N_out med {statistics.median(r['Nout'] for r in g):.0f}")

    print("\nretention median-split within type (stopped share lo vs hi):")
    for t in ("megaphone", "hometown", "theater", "dejima", "waystation", "island"):
        g = groups[t]
        if len(g) < 14:
            continue
        rv = sorted(x["ret"] for x in g)
        m = rv[len(rv) // 2]
        lo = [x["dead"] for x in g if x["ret"] < m]
        hi = [x["dead"] for x in g if x["ret"] >= m]
        print(f"  {t:<10} {statistics.mean(lo):.1%} vs {statistics.mean(hi):.1%}")

    print("\nnamed assignments (the tech-restriction contrast included):")
    for frag in ("gmtk game jam", "brackeys", "gamedev tv", "game off", "kenney",
                 "gamedev js", "bevy", "olc codejam", "godot wild", "zahranworrell::mini jam",
                 "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
                 "touhou fan game"):
        for r in rows:
            if frag in r["sid"]:
                print(f"  {r['sid'][:46]:<47} {typ(r):<10} vet {r['vet']:.0%} "
                      f"cl {r['cl']:.2f} N_out {r['Nout']:.0f} ret {r['ret']:.1%}"
                      f"{'  DEAD' if r['dead'] else ''}")
                break


# ------------------------------------------------------------- clusters

def _typology_rows(args):
    """Shared feature builder for typology/clusters."""
    by_series, jam_series, jam_authors, author_hist, growth = load_ecosystem(args)
    series_vet = {}
    for sid, eds in by_series.items():
        seen = set()
        vets = tot = 0
        for _, _, jid, t in eds:
            aus = jam_authors.get(jid, set())
            for aid in aus - seen:
                tot += 1
                vets += any(j for tt, j in author_hist[aid]
                            if tt < t and jam_series.get(j) != sid)
            seen |= aus
        if tot >= 20:
            series_vet[sid] = vets / tot
    with open(args.flows, encoding="utf-8") as fh:
        inflow = defaultdict(list)
        for r in csv.DictReader(fh):
            v = _f(r["newcomers"])
            if v is not None and int(r["edition_index"]) > 0:
                inflow[r["series_id"]].append(v)
    rows = []
    for sid, vet in series_vet.items():
        g = growth.get(sid)
        if not g:
            continue
        cl, ret = _f(g.get("closure")), _f(g.get("retention"))
        size, gap = _f(g.get("median_submissions")), _f(g.get("median_gap_days"))
        if None in (cl, ret, size, gap):
            continue
        N = statistics.median(inflow[sid]) if inflow.get(sid) else 0
        Nout = N * (1 - vet)
        ext = max(0.0, min(1.0, 1 - cl))
        if Nout >= 100:
            t = "mega"
        elif vet <= 0.25:
            t = "island" if ext <= 0.10 else "dejima"
        elif ext >= 0.20:
            t = "theater"
        else:
            t = "hometown" if ret >= 0.114 else "waystation"
        rows.append(dict(sid=sid, vet=vet, ext=ext, ret=ret, Nout=Nout,
                         logNout=math.log10(1 + Nout), logSize=math.log10(size),
                         logGap=math.log10(gap), type=t,
                         dead=1 if g["status"] == "dead" else 0))
    return rows


def cmd_clusters(args):
    rows = _typology_rows(args)
    feats = ["vet", "ext", "logNout", "logSize", "logGap"]
    ms = {k: (statistics.mean([r[k] for r in rows]),
              statistics.pstdev([r[k] for r in rows])) for k in feats}
    X = [[(r[k] - ms[k][0]) / ms[k][1] for k in feats] for r in rows]
    n, d = len(X), len(feats)

    def kmeans(k, seed, iters=200):
        rng = random.Random(seed)
        cents = [X[rng.randrange(n)][:]]
        while len(cents) < k:
            d2 = [min(sum((x[j] - c[j]) ** 2 for j in range(d)) for c in cents) for x in X]
            pick = rng.random() * sum(d2)
            acc = 0.0
            for i, w in enumerate(d2):
                acc += w
                if acc >= pick:
                    cents.append(X[i][:])
                    break
            else:
                cents.append(X[-1][:])
        lab = [0] * n
        for _ in range(iters):
            changed = False
            for i, x in enumerate(X):
                best = min(range(k), key=lambda c: sum((x[j] - cents[c][j]) ** 2 for j in range(d)))
                if best != lab[i]:
                    lab[i] = best
                    changed = True
            for c in range(k):
                pts = [X[i] for i in range(n) if lab[i] == c]
                if pts:
                    cents[c] = [statistics.mean(p[j] for p in pts) for j in range(d)]
            if not changed:
                break
        inert = sum(sum((X[i][j] - cents[lab[i]][j]) ** 2 for j in range(d)) for i in range(n))
        return lab, inert

    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            D[i][j] = D[j][i] = math.sqrt(sum((X[i][t] - X[j][t]) ** 2 for t in range(d)))

    def silhouette(lab):
        ss = []
        for i in range(n):
            own = [D[i][j] for j in range(n) if j != i and lab[j] == lab[i]]
            if not own:
                continue
            a = statistics.mean(own)
            b = min(statistics.mean([D[i][j] for j in range(n) if lab[j] == c])
                    for c in set(lab) if c != lab[i])
            ss.append((b - a) / max(a, b))
        return statistics.mean(ss)

    best = {}
    print("silhouette by k (z-scored features: origin, openness, log N_out, log size, log gap):")
    for k in range(2, 9):
        bl, bi = None, float("inf")
        for seed in range(30):
            lab, inert = kmeans(k, seed)
            if inert < bi:
                bi, bl = inert, lab
        best[k] = bl
        print(f"  k={k}: {silhouette(bl):.3f}")
    print("Low everywhere (max ~0.28 at k=2-3): the venue space is a continuum,")
    print("not a set of naturally separated clusters.")

    from math import comb

    def ari(a, b):
        m = defaultdict(int)
        for x, y in zip(a, b):
            m[(x, y)] += 1
        ca, cb = sorted(set(a)), sorted(set(b))
        s_ij = sum(comb(v, 2) for v in m.values())
        s_a = sum(comb(sum(m[(x, y)] for y in cb), 2) for x in ca)
        s_b = sum(comb(sum(m[(x, y)] for x in ca), 2) for y in cb)
        exp = s_a * s_b / comb(len(a), 2)
        return (s_ij - exp) / ((s_a + s_b) / 2 - exp)

    types = [r["type"] for r in rows]
    lab = best[6]
    print(f"\nk=6 solution, ARI vs hand typology: {ari(lab, types):.3f}")
    order = sorted(set(lab), key=lambda c: statistics.mean(
        rows[i]["dead"] for i in range(n) if lab[i] == c))
    for c in order:
        rs = [rows[i] for i in range(n) if lab[i] == c]
        comp = defaultdict(int)
        for r in rs:
            comp[r["type"]] += 1
        top = ", ".join(f"{t}:{v}" for t, v in sorted(comp.items(), key=lambda kv: -kv[1])[:3])
        print(f"  n={len(rs):<3} stopped {statistics.mean(r['dead'] for r in rs):.0%}  "
              f"vet {statistics.median(r['vet'] for r in rs):.0%} "
              f"ext {statistics.median(r['ext'] for r in rs):.2f} "
              f"N_out {statistics.median(r['Nout'] for r in rs):.0f} "
              f"gap {statistics.median(10 ** r['logGap'] for r in rs):.0f}d "
              f"ret {statistics.median(r['ret'] for r in rs):.1%}  [{top}]")
    print("\nWhat k-means adds: cadence. Pool venues split into a high-frequency")
    print("small wing (gap ~28d, stopped ~63%) and a slower wing (~180d, ~38%).")
    print("Caveat: death is declared after 2x the series' own gap, so fast-cadence")
    print("series are also detected dead sooner - part of that split is exposure.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["shape", "link", "horserace", "diaspora", "origins", "robust",
                                    "coolness", "settlers", "personas", "composition", "typology",
                                    "clusters"])
    ap.add_argument("--panel", default="data/panel.csv")
    ap.add_argument("--metrics", default="data/edition_metrics.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--series-csv", default="data/series.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--max-year", type=int, default=2024,
                    help="diaspora: ignore editions after this year (right censoring)")
    ap.add_argument("--series", default="",
                    help="origins: print veteran share for series matching this substring")
    args = ap.parse_args(argv)
    return {"shape": cmd_shape, "link": cmd_link, "horserace": cmd_horserace,
            "diaspora": cmd_diaspora, "origins": cmd_origins,
            "robust": cmd_robust, "coolness": cmd_coolness,
            "settlers": cmd_settlers, "personas": cmd_personas,
            "composition": cmd_composition, "typology": cmd_typology,
            "clusters": cmd_clusters}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
