"""Resolve jam slugs to numeric ids and phase dates.

entries.json / results.json are keyed by the numeric jam id, which only
appears in the jam page's inline `new I.ViewJam(...)` bootstrap. That blob
also carries the three phase boundaries (start / submission end / voting
end), so the voting window length -- a prime confounder for how many
ratings a submission can accumulate -- comes along for free.

    python3 -m jamdata.scrape_jam_pages --jams data/jams.csv --out data/jam_pages.csv
"""

import argparse
import csv
import json
import os
import re
import sys
import urllib.error

from .fetch import get

RE_VIEWJAM = re.compile(r"new I\.ViewJam\('#view_jam_\d+',\s*(\{.*?\})\);", re.S)

FIELDS = ["slug", "jam_id", "start_date", "end_date", "voting_end_date", "status"]


def parse_jam_page(body):
    m = RE_VIEWJAM.search(body)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return {
        "jam_id": d.get("id", ""),
        "start_date": d.get("start_date", ""),
        "end_date": d.get("end_date", ""),
        "voting_end_date": d.get("voting_end_date", ""),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jams", default="data/jams.csv")
    ap.add_argument("--out", default="data/jam_pages.csv")
    ap.add_argument("--min-submissions", type=int, default=10, help="skip jams smaller than this")
    ap.add_argument("--slug-file", default="", help="restrict to these slugs, one per line")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    with open(args.jams, encoding="utf-8") as f:
        jams = [r for r in csv.DictReader(f) if int(r["submissions"] or 0) >= args.min_submissions]
    if args.slug_file:
        with open(args.slug_file, encoding="utf-8") as f:
            keep = {ln.strip() for ln in f if ln.strip()}
        jams = [j for j in jams if j["slug"] in keep]
        print(f"restricted to {len(jams)} jams from {args.slug_file}", file=sys.stderr)
    if args.limit:
        jams = jams[: args.limit]

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {r["slug"] for r in csv.DictReader(f)}
        print(f"resuming: {len(done)} already done", file=sys.stderr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, jam in enumerate(jams):
            slug = jam["slug"]
            if slug in done:
                continue
            row = {"slug": slug, "jam_id": "", "start_date": "", "end_date": "", "voting_end_date": ""}
            try:
                parsed = parse_jam_page(get(f"https://itch.io/jam/{slug}"))
                if parsed:
                    row.update(parsed)
                    row["status"] = "ok"
                else:
                    row["status"] = "no_viewjam"
            except urllib.error.HTTPError as e:
                row["status"] = f"http_{e.code}"
            except Exception as e:  # noqa: BLE001 - a dead jam must not kill the crawl
                row["status"] = f"error_{type(e).__name__}"
            w.writerow(row)
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(jams)} {slug} -> {row['status']}", file=sys.stderr)


if __name__ == "__main__":
    main()
