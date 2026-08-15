"""Participant-level panel: did being played predict coming back?

This is the direct test of the causal chain the hypothesis actually asserts
-- "nobody plays my game -> I don't come back -> the jam shrinks -> it dies"
-- at the only level where it can be tested cleanly: the individual.

One row per (author, edition N) for every consecutive edition pair in a
series. The treatment is how many ratings that author's entry received; the
outcome is whether they submitted to edition N+1. Quality is held fixed with
the jam's own score/rank, so what is left in `rating_count` is closer to
"how much attention did this get" than "how good was it".

Two outcomes are recorded, and they answer different questions:
  returned_next    -- came back to THIS series
  returned_any_jam -- submitted to ANY itch jam afterwards (needs a full
                      entries pull; blank when coverage is partial)
The gap between them separates "quit this jam" from "quit jamming", which
is exactly the distinction the hypothesis lives or dies on.

    python3 -m jamdata.build_panel --out data/panel.csv
"""

import argparse
import csv
import datetime as dt
import json
import sys
from collections import defaultdict

csv.field_size_limit(10**9)


def parse_ts(s):
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc)
        except (ValueError, TypeError):
            continue
    return None


def load_entries(path):
    """jam_id -> list of entries, and author_id -> sorted list of (time, jam_id)."""
    by_jam = defaultdict(list)
    by_author = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_jam[r["jam_id"]].append(r)
            if r["author_id"]:
                by_author[r["author_id"]].append(r["jam_id"])
    return by_jam, by_author


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--results", default="data/results.csv")
    ap.add_argument("--out", default="data/panel.csv")
    args = ap.parse_args(argv)

    slug_to_id, id_to_end = {}, {}
    with open(args.jam_pages, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["jam_id"]:
                slug_to_id[r["slug"]] = r["jam_id"]

    with open(args.editions, encoding="utf-8") as f:
        editions = list(csv.DictReader(f))
    for e in editions:
        jid = slug_to_id.get(e["slug"])
        if jid:
            id_to_end[jid] = parse_ts(e["ended_at"])

    by_jam, by_author = load_entries(args.entries)

    results = {}
    try:
        with open(args.results, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                results[(r["jam_id"], r["game_id"])] = r
    except FileNotFoundError:
        print("no results.csv; rank/score columns will be blank", file=sys.stderr)

    # Every jam we have entries for, per author, so "returned to any jam"
    # can be evaluated against the widest coverage available.
    author_jam_times = defaultdict(list)
    for aid, jids in by_author.items():
        for jid in jids:
            t = id_to_end.get(jid)
            if t:
                author_jam_times[aid].append((t, jid))
    for v in author_jam_times.values():
        v.sort()

    by_series = defaultdict(list)
    for e in editions:
        by_series[e["series_id"]].append(e)

    rows = []
    for sid, eds in by_series.items():
        eds.sort(key=lambda e: int(e["edition_index"]))
        for n in range(len(eds) - 1):
            cur, nxt = eds[n], eds[n + 1]
            jid, jid_next = slug_to_id.get(cur["slug"]), slug_to_id.get(nxt["slug"])
            if not jid or not jid_next or jid not in by_jam or jid_next not in by_jam:
                continue

            next_authors = {r["author_id"] for r in by_jam[jid_next] if r["author_id"]}
            prior_authors = set()
            for p in range(n):
                pj = slug_to_id.get(eds[p]["slug"])
                if pj:
                    prior_authors |= {r["author_id"] for r in by_jam[pj] if r["author_id"]}

            t_cur, t_next = id_to_end.get(jid), id_to_end.get(jid_next)
            gap_days = (t_next - t_cur).days if t_cur and t_next else ""

            n_entries = len(by_jam[jid])
            for r in by_jam[jid]:
                aid = r["author_id"]
                if not aid:
                    continue
                res = results.get((jid, r["game_id"]))
                crit = {}
                if res and res.get("criteria"):
                    try:
                        crit = json.loads(res["criteria"])
                    except json.JSONDecodeError:
                        pass

                later = [j for t, j in author_jam_times.get(aid, []) if t_cur and t > t_cur]

                rows.append(
                    {
                        "series_id": sid,
                        "edition_index": n,
                        "jam_id": jid,
                        "jam_slug": cur["slug"],
                        "author_id": aid,
                        "game_id": r["game_id"],
                        "rating_count": r["rating_count"],
                        "coolness": r["coolness"],
                        "n_contributors": r["n_contributors"],
                        "jam_n_entries": n_entries,
                        "jam_ranked": cur["ranked"],
                        "rank": res["rank"] if res else "",
                        "score": res["score"] if res else "",
                        "enjoyment": crit.get("Enjoyment", ["", ""])[1] if crit else "",
                        "is_newcomer": int(aid not in prior_authors),
                        "gap_days_to_next": gap_days,
                        "returned_next": int(aid in next_authors),
                        "returned_any_jam": int(bool(later)),
                        "n_later_jams": len(later),
                    }
                )

    if not rows:
        print("no rows: pull entries.json for at least two editions of a series first", file=sys.stderr)
        return

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ret = sum(r["returned_next"] for r in rows) / len(rows)
    print(f"wrote {len(rows)} author-edition rows -> {args.out}", file=sys.stderr)
    print(f"  overall return rate to next edition: {ret:.1%}", file=sys.stderr)


if __name__ == "__main__":
    main()
