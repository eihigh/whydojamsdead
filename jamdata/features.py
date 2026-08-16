"""Shared feature construction over the derived tables. Stdlib only.

This module is measurement, not analysis: it loads the ecosystem frame
(editions, entries, per-series growth metrics) and turns it into neutral
per-series feature rows. Every analysis module builds on top of this so
that competing methods see the same inputs.
"""

import csv
import datetime as dt
import math
import statistics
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


def load_ecosystem(args):
    """Load the full frame: series -> editions, jam -> authors, author history.

    Expects args with .jam_pages, .editions, .entries, .growth paths.
    """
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


def venue_rows(args):
    """One neutral feature row per series (>=20 first-appearances).

    vet      share of a series' newcomers who had prior itch-jam history
             elsewhere (pool-fed vs outside-fed)
    ext      external-audience share of ratings, 1 - closure, clipped [0, 1]
    ret      author retention rate into the next edition
    Nout     median inflow x (1 - vet): absolute outside pull per edition
    logNout, logSize, logGap
             log10 transforms of Nout, median submissions, median gap days
    dead     1 if the series is judged stopped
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
        size, gap = _f(g.get("median_submissions")), _f(g.get("median_gap_days"))
        if None in (cl, ret, size, gap):
            continue
        N = statistics.median(inflow[sid]) if inflow.get(sid) else 0
        Nout = N * (1 - vet)
        ext = max(0.0, min(1.0, 1 - cl))
        rows.append(dict(sid=sid, vet=vet, ext=ext, ret=ret, Nout=Nout,
                         logNout=math.log10(1 + Nout), logSize=math.log10(size),
                         logGap=math.log10(gap),
                         dead=1 if g["status"] == "dead" else 0))
    return rows
