"""Download per-submission data for jams that have a numeric id.

entries.json is the submission-level table: one row per entry with its
author(s), creation time, rating_count and coolness (itch's karma score for
how much the author rated others). results.json adds rank and per-criterion
scores for ranked jams. Both are undocumented but publicly served and
explicitly sanctioned by itch staff for scripted use; treat the schema as
unstable and fail soft.

Responses are cached by fetch.get, so this is resumable and re-running costs
nothing. Big jams are several MB -- expect the cache to reach a few GB if
you pull the full population.

    python3 -m jamdata.scrape_entries --jam-pages data/jam_pages.csv \
        --out data/entries.csv --results-out data/results.csv
"""

import argparse
import csv
import json
import os
import sys
import urllib.error

from .fetch import get

ENTRY_FIELDS = [
    "jam_id",
    "entry_id",
    "game_id",
    "title",
    "created_at",
    "author_id",
    "author_name",
    "contributor_ids",
    "n_contributors",
    "rating_count",
    "coolness",
    "platforms",
]

RESULT_FIELDS = ["jam_id", "game_id", "rank", "score", "raw_score", "rating_count", "criteria"]


def entry_rows(jam_id, payload):
    for e in payload.get("jam_games", []):
        game = e.get("game") or {}
        user = game.get("user") or {}
        contributors = e.get("contributors") or []
        yield {
            "jam_id": jam_id,
            "entry_id": e.get("id", ""),
            "game_id": game.get("id", ""),
            "title": game.get("title", ""),
            "created_at": e.get("created_at", ""),
            "author_id": user.get("id", ""),
            "author_name": user.get("name", ""),
            # entries.json gives collaborators only as profile URLs, not ids;
            # the slug is the stable part of the URL.
            "contributor_ids": "|".join(
                (c.get("url", "").split("//")[-1].split(".itch.io")[0]) for c in contributors
            ),
            "n_contributors": len(contributors),
            "rating_count": e.get("rating_count", ""),
            "coolness": e.get("coolness", ""),
            "platforms": "|".join(game.get("platforms") or []),
        }


def result_rows(jam_id, payload):
    for r in payload.get("results", []):
        yield {
            "jam_id": jam_id,
            "game_id": r.get("id", ""),
            "rank": r.get("rank", ""),
            "score": r.get("score", ""),
            "raw_score": r.get("raw_score", ""),
            "rating_count": r.get("rating_count", ""),
            "criteria": json.dumps(
                {c.get("name"): [c.get("rank"), c.get("score")] for c in (r.get("criteria") or [])},
                ensure_ascii=False,
            ),
        }


def _fetch_json(url):
    try:
        return json.loads(get(url)), "ok"
    except urllib.error.HTTPError as e:
        return None, f"http_{e.code}"
    except json.JSONDecodeError:
        return None, "bad_json"
    except Exception as e:  # noqa: BLE001
        return None, f"error_{type(e).__name__}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--out", default="data/entries.csv")
    ap.add_argument("--results-out", default="data/results.csv")
    ap.add_argument("--log", default="data/entries_log.csv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    with open(args.jam_pages, encoding="utf-8") as f:
        jams = [r for r in csv.DictReader(f) if r["jam_id"]]
    if args.limit:
        jams = jams[: args.limit]

    done = set()
    if os.path.exists(args.log):
        with open(args.log, encoding="utf-8") as f:
            done = {r["jam_id"] for r in csv.DictReader(f)}
        print(f"resuming: {len(done)} jams already pulled", file=sys.stderr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ef = open(args.out, "a", newline="", encoding="utf-8")
    rf = open(args.results_out, "a", newline="", encoding="utf-8")
    lf = open(args.log, "a", newline="", encoding="utf-8")
    ew = csv.DictWriter(ef, fieldnames=ENTRY_FIELDS)
    rw = csv.DictWriter(rf, fieldnames=RESULT_FIELDS)
    lw = csv.DictWriter(lf, fieldnames=["jam_id", "slug", "n_entries", "n_results", "entries_status", "results_status"])
    if ef.tell() == 0:
        ew.writeheader()
    if rf.tell() == 0:
        rw.writeheader()
    if lf.tell() == 0:
        lw.writeheader()

    try:
        for i, jam in enumerate(jams):
            jid = jam["jam_id"]
            if jid in done:
                continue
            ent, est = _fetch_json(f"https://itch.io/jam/{jid}/entries.json")
            n_e = 0
            if ent:
                for row in entry_rows(jid, ent):
                    ew.writerow(row)
                    n_e += 1

            res, rst = _fetch_json(f"https://itch.io/jam/{jid}/results.json")
            n_r = 0
            if res:
                for row in result_rows(jid, res):
                    rw.writerow(row)
                    n_r += 1

            lw.writerow(
                {
                    "jam_id": jid,
                    "slug": jam["slug"],
                    "n_entries": n_e,
                    "n_results": n_r,
                    "entries_status": est,
                    "results_status": rst,
                }
            )
            for h in (ef, rf, lf):
                h.flush()
            if i % 25 == 0:
                print(f"{i}/{len(jams)} {jam['slug']}: {n_e} entries, {n_r} results", file=sys.stderr)
    finally:
        ef.close()
        rf.close()
        lf.close()


if __name__ == "__main__":
    main()
